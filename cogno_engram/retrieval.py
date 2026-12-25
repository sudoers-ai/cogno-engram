"""cogno_engram.retrieval — one path for a search over text, and every result WITH its scores.

A result can be found by its WORDS or by its MEANING, and each engine has its own scale. This module
is what they have in common, pure and with no database:

* a :class:`Hit`: the numbers one result got, each on its own scale, ``None`` where nothing was
  measured (never 0.0: "no word in common" and "the words were not compared" are different facts);
* the two matches (:func:`by_words`, :func:`by_meaning`), their fusion (:func:`fuse`), and the three
  together over items the caller holds (:func:`search`);
* the decision (:func:`decide`): what is shown, what cut the rest, and the best result that was cut;
* the record of a search (:func:`search_record`): numbers and codes, no text of anybody;
* what a like or a dislike may reach (:func:`feedback_targets`): only what a record of THIS scope and
  session says was shown.

The stores return the same :class:`Hit` beside each row (``load_memories_scored``,
``find_nodes_scored``), so what they found goes through the same :func:`fuse` and :func:`decide`, one
source at a time: the ``score`` of a memory and the one of a node are not on one scale.

**A score is what a floor compares; a position only orders.** :func:`fuse` gives every result the same
``score`` whatever the method. By position it changes the ORDER and nothing else, so a floor means the
same thing before and after: the points of a position are at most a few hundredths, and a floor
measured on scores would refuse everything if it were compared with them.

**A score is not a probability.** 0.8 does not mean "right eight times in ten", and nothing here turns
it into that. To say it, one kind of search at a time: keep the records of about a hundred of them,
have a person mark which results were right, and count the share of right ones in each band of score.
The bands hold for that kind of search, that embedding model and those weights, and are counted again
when any of them changes. ``coverage`` is the only number here that compares between searches.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Generic, Optional, TypeVar, Union

from cogno_engram import lexical
from cogno_engram.types import HybridWeights, MemoryRecord
from cogno_engram.write_loss import scope_digest

T = TypeVar("T")

SOURCE_MEMORY = "memory"
SOURCE_GRAPH = "graph"
SOURCE_CHUNK = "chunk"          # a passage of a published document
SOURCE_MANUAL = "manual"        # a page of the caller's own closed catalogue
#: Where a result can come from: the closed alphabet of a record's ``source``.
SOURCES = (SOURCE_MEMORY, SOURCE_GRAPH, SOURCE_CHUNK, SOURCE_MANUAL)

FUSE_WEIGHTS = "weights"        # order by the score
FUSE_POSITION = "position"      # order by the places the result took in the lists
FUSIONS = (FUSE_WEIGHTS, FUSE_POSITION)

#: The constant of the reciprocal rank fusion: a result earns ``1 / (RANK_CONSTANT + place)`` in each
#: list. 60 is the value of the published method: one first place does not outweigh a result that two
#: lists brought.
RANK_CONSTANT = 60

ANSWERED = "answered"
PARTIAL = "partial"
NOTHING = "nothing"
OUTCOMES = (ANSWERED, PARTIAL, NOTHING)

CUT_FLOOR = "floor"             # no result reached the floor
CUT_EVIDENCE = "evidence"       # some did, and none of them shares enough words with the question
CUTS = (CUT_FLOOR, CUT_EVIDENCE)

#: The most results one record carries. The shown ones and the best cut one always fit.
MAX_RECORD_HITS = 20

_CODE = re.compile(r"[0-9a-f]{12}")
_LANG = re.compile(r"([a-z]{2})(?:[-_][a-z0-9]{2,8})?")


# ── one result and its numbers ───────────────────────────────────────────────────────

def _measured(value: Any) -> Optional[float]:
    """``value`` as a finite float, or ``None``: absent, NaN, infinite and unreadable are all "not
    measured"."""
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite(name: str, value: Any) -> float:
    number = _measured(value)
    if number is None:
        raise ValueError(f"{name} must be a finite number")
    return number


def _whole(name: str, value: Any, *, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}")
    return value


def result_code(result_id: Any) -> str:
    """The code of a result: the library's own digest (``write_loss.scope_digest``) of its store id,
    ``""`` for a blank one. The same id gives the same code in every scope, so a code says WHICH row
    and never WHOSE: whoever acts on one checks the scope as well (:func:`feedback_targets`). It is 48
    bits: among a hundred thousand rows of one scope, the chance that any two share a code is about two
    in a hundred thousand."""
    text = "" if result_id is None else str(result_id)
    return scope_digest(text) if text.strip() else ""


@dataclass(frozen=True)
class Hit:
    """What one search measured about one result. Every number is finite or ``None`` (not measured).

    * ``lexical`` — the word score of the engine that searched, on ITS scale (a share for one, an
      unbounded rank for another): it compares only within one search;
    * ``vector`` — the cosine similarity: it compares only within one embedding model;
    * ``coverage`` — the share of the question's content words the text carries, 0 to 1
      (:func:`coverage`): the same ruler for every source, so it compares between searches;
    * ``feedback`` — what likes and dislikes added up to when the search ran;
    * ``positions`` — its place in each list it was fused from, 1 first, ``None`` where absent;
    * ``score`` — the number a floor compares;
    * ``rerank`` — what a reranker gave it (:func:`apply_rerank`).
    """

    id: str
    source: str
    lexical: Optional[float] = None
    vector: Optional[float] = None
    coverage: Optional[float] = None
    positions: tuple[Optional[int], ...] = ()
    score: Optional[float] = None
    rerank: Optional[float] = None
    feedback: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", "" if self.id is None else str(self.id))
        for name in ("lexical", "vector", "coverage", "score", "rerank", "feedback"):
            object.__setattr__(self, name, _measured(getattr(self, name)))

    @property
    def key(self) -> tuple[str, str]:
        """What makes two hits the same result. An id alone does not: a node and a memory may share
        one."""
        return self.source, self.id

    @property
    def code(self) -> str:
        return result_code(self.id)


@dataclass(frozen=True)
class Scored(Generic[T]):
    """A stored row and what the search measured about it."""

    row: T
    hit: Hit


# ── the measurements ─────────────────────────────────────────────────────────────────

def coverage(question: Union[str, frozenset], text: str) -> Optional[float]:
    """The share of the question's content words that ``text`` carries: ``lexical.relevance`` over
    ``lexical.terms``, the tokenizer and the scale of ``lexical.RELEVANCE_FLOOR``. ``None`` when the
    question has no content word: there is nothing to have a share of. Whoever asks it about many texts
    passes ``lexical.terms(question)``, so that the question is read once and not once per text."""
    asked = question if isinstance(question, frozenset) else lexical.terms(question)
    return lexical.relevance(lexical.terms(text), [asked]) if asked else None


def cosine(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    """The cosine similarity, or ``None`` when there is none to take: a side is missing, the lengths
    differ, or one of them is all zeros and points nowhere."""
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return None
    return dot / (na * nb)


def weighted(lexical_score: Optional[float], vector_score: Optional[float],
             feedback: Optional[float] = None,
             weights: Optional[HybridWeights] = None) -> Optional[float]:
    """The linear score of ``load_memories``: ``vector * cosine + lexical * words + feedback *
    likes``. A signal that was not measured adds nothing, as it does there. ``None`` when neither the
    words nor the meaning was measured: likes alone say nothing about THIS question."""
    if lexical_score is None and vector_score is None:
        return None
    w = weights or HybridWeights()
    return (w.vector * (vector_score or 0.0) + w.lexical * (lexical_score or 0.0)
            + w.feedback * (feedback or 0.0))


def memory_hit(memory: MemoryRecord, *, position: int, question: Union[str, frozenset] = "",
               lexical_score: Optional[float] = None, vector_score: Optional[float] = None,
               score: Optional[float] = None,
               weights: Optional[HybridWeights] = None) -> Hit:
    """The :class:`Hit` of a stored memory, for a store that returns its scores: one place, so two
    stores cannot fill the same field with two meanings. ``question`` is what :func:`coverage` takes.
    ``score`` is the number the store computed; without one it is :func:`weighted`, and a NaN is not
    one: a database gives it to the whole sum when only the vector could not be measured."""
    words, meaning, score = _measured(lexical_score), _measured(vector_score), _measured(score)
    if words is None and meaning is None:
        score = None
    elif score is None:
        score = weighted(words, meaning, memory.feedback_score, weights)
    return Hit(id=str(memory.id or ""), source=SOURCE_MEMORY, lexical=words, vector=meaning,
               coverage=coverage(question, memory.content), positions=(position,), score=score,
               feedback=memory.feedback_score)


# ── the two matches ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Item:
    """One thing :func:`search` looks at, when the caller holds the text itself."""

    id: str
    text: str = ""
    embedding: Optional[Sequence[float]] = None
    source: str = SOURCE_MEMORY
    feedback: Optional[float] = None


def measure(items: Iterable[Item], *, question: str = "",
            embedding: Optional[Sequence[float]] = None) -> list[Hit]:
    """Every item with both of its numbers, in the order they came: the words (:func:`coverage`, which
    is the word score here) and the meaning (:func:`cosine`). No ranking and no score yet."""
    out, asked = [], lexical.terms(question)
    for item in items:
        share = coverage(asked, item.text)
        out.append(Hit(id=item.id, source=item.source, lexical=share, coverage=share,
                       vector=cosine(embedding, item.embedding), feedback=item.feedback))
    return out


def by_words(hits: Iterable[Hit]) -> list[Hit]:
    """The hits that share a word with the question, best ``lexical`` first. Equals keep the order they
    came in."""
    return sorted((h for h in hits if h.lexical), key=lambda h: -(h.lexical or 0.0))


def by_meaning(hits: Iterable[Hit]) -> list[Hit]:
    """The hits that have a ``vector`` score, nearest first. Equals keep the order they came in. There
    is always a nearest, so this always returns something: a floor says whether it is an answer."""
    return sorted((h for h in hits if h.vector is not None), key=lambda h: -(h.vector or 0.0))


# ── the fusion ───────────────────────────────────────────────────────────────────────

def _by_score(hit: Hit) -> tuple[bool, float]:
    """Best first, and what was not scored after everything that was."""
    return hit.score is None, -(hit.score or 0.0)


def _points(hit: Hit, k: float) -> float:
    # `fsum`: the same places in another order give the same points, to the last bit.
    return math.fsum(1.0 / (k + place) for place in hit.positions if place is not None)


def _joined(hits: list[Hit], weights: HybridWeights) -> Hit:
    """One result out of what each list says about it. A list that already SCORED it is believed: the
    best of those scores, with the numbers of the list that gave it. Otherwise the lists complete each
    other (one measured the words, another the meaning) and the weights make the score."""
    kept = min((h for h in hits if h.score is not None), key=_by_score, default=None)

    def number(name: str) -> Optional[float]:
        own = getattr(kept, name) if kept is not None else None
        if own is not None:
            return own
        return max((v for h in hits if (v := getattr(h, name)) is not None), default=None)

    words, meaning, likes = number("lexical"), number("vector"), number("feedback")
    score = kept.score if kept is not None else weighted(words, meaning, likes, weights)
    return Hit(id=hits[0].id, source=hits[0].source, lexical=words, vector=meaning,
               coverage=number("coverage"), score=score, feedback=likes)


def fuse(rankings: Iterable[Iterable[Hit]], *, method: str = FUSE_WEIGHTS,
         weights: Optional[HybridWeights] = None, k: float = RANK_CONSTANT,
         depth: Optional[int] = None,
         tie: Optional[Callable[[Hit], Any]] = None) -> list[Hit]:
    """Several lists of the same search into one, each result once, best first.

    ``rankings`` are lists that are already in order: one per engine, one per wording of the question,
    or both. ``positions`` of each result is its place in every one of them.

    * :data:`FUSE_WEIGHTS` orders by ``score``;
    * :data:`FUSE_POSITION` orders by the places (reciprocal rank fusion, constant ``k``), so a result
      two lists brought goes ahead of one that a single list put first. It needs no common scale. An
      equal place falls back to the score.

    The ``score`` is the same in both. Results still equal go by ``tie``, a sort key, or keep the order
    in which the lists brought them. ``depth`` reads only that many places of each list: a list by
    meaning holds everything that has a vector, and a two-hundredth place is not a vote. A reranker's
    number is not carried over: it was given to another list."""
    if method not in FUSIONS:
        raise ValueError(f"method must be one of {FUSIONS}")
    if _finite("k", k) <= 0:
        raise ValueError("k must be positive")
    if depth is not None:
        _whole("depth", depth, least=1)
    w = weights or HybridWeights()
    for name in ("vector", "lexical", "feedback"):
        _finite(f"weights.{name}", getattr(w, name))
    lists = [list(ranking) for ranking in rankings]
    said: dict[tuple[str, str], list[Hit]] = {}
    places: dict[tuple[str, str], list[Optional[int]]] = {}
    for n, ranking in enumerate(lists):
        taken: set[tuple[str, str]] = set()
        for hit in ranking:
            if hit.key in taken:                # twice in one list is one result, at its first place
                continue
            if len(taken) == depth:
                break
            taken.add(hit.key)
            said.setdefault(hit.key, []).append(hit)
            places.setdefault(hit.key, [None] * len(lists))[n] = len(taken)
    out = [replace(_joined(hits, w), positions=tuple(places[key])) for key, hits in said.items()]
    if tie is not None:
        out.sort(key=tie)
    if method == FUSE_POSITION:
        return sorted(out, key=lambda h: (-_points(h, k), *_by_score(h)))
    return sorted(out, key=_by_score)


def search(items: Iterable[Item], *, question: str = "",
           embedding: Optional[Sequence[float]] = None, method: str = FUSE_POSITION,
           weights: Optional[HybridWeights] = None, k: float = RANK_CONSTANT,
           depth: Optional[int] = None) -> list[Hit]:
    """The whole path over items the caller holds: words, meaning, and the two fused. ``positions`` is
    always ``(place by words, place by meaning)``. By position unless told otherwise: a share of words
    and a cosine are two scales, and weights that bring them together have to be measured first."""
    measured = measure(items, question=question, embedding=embedding)
    return fuse([by_words(measured), by_meaning(measured)], method=method, weights=weights, k=k,
                depth=depth)


def apply_rerank(hits: Sequence[Hit], scores: Iterable[Optional[float]]) -> list[Hit]:
    """``hits`` in the order of a reranker's ``scores`` (one per hit, in the same order), each
    carrying the number it got as ``rerank``. ``score`` stays what it was, because a floor was
    measured on it. What the reranker did not score goes last, in the order it had. A list of another
    length is refused: it would give a result somebody else's number."""
    given = list(scores)
    if len(given) != len(hits):
        raise ValueError("a reranker answers one score per hit, in the same order")
    ranked = [replace(hit, rerank=score) for hit, score in zip(hits, given)]
    return sorted(ranked, key=lambda h: (h.rerank is None, -(h.rerank or 0.0)))


# ── the decision ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Decision:
    """What a search answers with, and why the rest did not get in.

    ``hits`` is everything the decision looked at. ``cut_by`` is the gate that left nothing to answer
    with, ``None`` when there was an answer or no candidate at all. ``best_cut`` is the best result a
    gate refused, on an answer too: how near the next one was."""

    outcome: str
    shown: tuple[Hit, ...] = ()
    hits: tuple[Hit, ...] = ()
    cut_by: Optional[str] = None
    best_cut: Optional[Hit] = None
    floor: Optional[float] = None
    evidence: float = 0.0


def decide(hits: Iterable[Hit], *, floor: Optional[float], evidence: float = 0.0, limit: int = 5,
           about: Iterable[Hit] = ()) -> Decision:
    """Which of ``hits``, in the order they come, answer the question: the first ``limit`` that pass.

    * ``floor`` — a result whose ``score`` is below it, or that was not scored, does not pass. ``None``
      is no floor. It has no default: a floor is a number measured on the scale it is used on;
    * ``evidence`` — when positive, at least one result that reached the floor must have a ``lexical``
      score of this much, or none of them passes. A vector measures the TOPIC, and the nearest text on
      the topic of a question nothing answers is still near. Words nobody measured are not evidence;
    * ``about`` — results about who or what the question NAMES, which the caller found some other way.
      They are read only when nothing passed, and the outcome is then :data:`PARTIAL`: not an answer,
      only what is recorded about it.

    A search that FAILED is not a search that found nothing. Do not decide over what a source that
    raised did not bring."""
    if floor is not None:
        floor = _finite("floor", floor)
    evidence = _finite("evidence", evidence)
    if evidence < 0:
        raise ValueError("evidence must not be negative")
    _whole("limit", limit, least=1)
    seen = tuple(hits)
    passed = [h for h in seen if floor is None or (h.score is not None and h.score >= floor)]
    cut_by = CUT_FLOOR if seen and not passed else None
    if passed and evidence > 0 and not any(
            h.lexical is not None and h.lexical >= evidence for h in passed):
        passed, cut_by = [], CUT_EVIDENCE
    kept = {h.key for h in passed}
    best_cut = min((h for h in seen if h.key not in kept), key=_by_score, default=None)
    outcome, shown = ANSWERED if passed else NOTHING, tuple(passed[:limit])
    if not passed:
        shown = tuple(about)[:limit]
        outcome = PARTIAL if shown else NOTHING
        known = {h.key for h in seen}
        seen += tuple(h for h in shown if h.key not in known)
    return Decision(outcome=outcome, shown=shown, hits=seen, cut_by=cut_by, best_cut=best_cut,
                    floor=floor, evidence=evidence)


# ── the record ───────────────────────────────────────────────────────────────────────

def _rounded(value: Any) -> Optional[float]:
    number = _measured(value)
    return None if number is None else round(number, 6)


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _one_of(value: Any, closed: Collection[str]) -> Optional[str]:
    return value if isinstance(value, str) and value in closed else None


def _language(value: Any) -> Optional[str]:
    found = _LANG.fullmatch(value.lower()) if isinstance(value, str) else None
    return found.group(1) if found else None


def search_record(decision: Decision, *, tool: str, tools: Collection[str], scope: str,
                  session_id: Optional[str], fusion: Optional[str] = None,
                  variants: Optional[int] = None, langs: Iterable[str] = (),
                  ms: Optional[int] = None, max_hits: int = MAX_RECORD_HITS) -> dict[str, Any]:
    """One search as plain JSON, for the caller's own trace of the turn. **Never for a log.**

    Numbers, codes and closed words. There is no parameter for the question or the text of a result,
    ids become codes (:func:`result_code`), and a word outside its alphabet is written ``None``:
    ``tool`` must be one of the caller's ``tools``, ``fusion`` one of :data:`FUSIONS`, a language two
    letters.

    ``scope_sha`` and ``session_sha`` say whose search it was, and :func:`feedback_targets` refuses a
    record that is not of the scope and session it is asked about. ``session_id`` blank or ``None``
    means there was no conversation: nothing in that record can be liked. A digest is a pseudonym, not
    encryption: a short id can be guessed, so a record is kept and deleted like the trace it is in.

    At most ``max_hits`` results, in the order of the decision. The shown ones and the best cut one are
    always there; ``candidates`` is how many there were."""
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a non-empty string")
    _whole("max_hits", max_hits, least=1)
    shown = {h.key for h in decision.shown}
    kept = shown | ({decision.best_cut.key} if decision.best_cut is not None else set())
    room = max(0, max_hits - len(kept))
    for hit in decision.hits:
        if room and hit.key not in kept:
            kept.add(hit.key)
            room -= 1
    session = str(session_id) if session_id is not None else ""
    return {
        "tool": _one_of(tool, frozenset(tools)),
        "scope_sha": scope_digest(scope),
        "session_sha": scope_digest(session) if session.strip() else None,
        "variants": _count(variants),
        "langs": [_language(lang) for lang in langs],
        "candidates": len(decision.hits),
        "fusion": _one_of(fusion, FUSIONS),
        "floor": _rounded(decision.floor),
        "evidence_floor": _rounded(decision.evidence),
        "outcome": _one_of(decision.outcome, OUTCOMES),
        "cut_by": _one_of(decision.cut_by, CUTS),
        "hits": [{
            "id": hit.code or None,
            "source": _one_of(hit.source, SOURCES),
            "lexical": _rounded(hit.lexical),
            "vector": _rounded(hit.vector),
            "coverage": _rounded(hit.coverage),
            "feedback": _rounded(hit.feedback),
            "positions": [_count(place) for place in hit.positions],
            "score": _rounded(hit.score),
            "rerank": _rounded(hit.rerank),
            "shown": hit.key in shown,
        } for hit in decision.hits if hit.key in kept],
        "ms": _count(ms),
    }


# ── what a like may reach ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeedbackOutcome:
    """What a like or a dislike did, counted in codes: ``adjusted`` memories moved, ``missing`` were
    shown and are no longer stored, ``refused`` were not shown here."""

    adjusted: int = 0
    missing: int = 0
    refused: int = 0


def shown_codes(records: Iterable[Mapping[str, Any]], *, scope: str, session_id: str,
                source: str = SOURCE_MEMORY) -> frozenset[str]:
    """The codes that ``records`` (:func:`search_record`, as they were stored) say were SHOWN to this
    scope in this session. A record of another scope or session, a result that was only a candidate, a
    result of another source and anything that cannot be read give nothing. A blank scope or session is
    a ``ValueError``: it is not a wildcard."""
    session = str(session_id) if session_id is not None else ""
    if not isinstance(scope, str) or not scope.strip() or not session.strip():
        raise ValueError("scope and session_id must be non-empty: a blank one is not a wildcard")
    here = scope_digest(scope), scope_digest(session)
    out: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or (
                record.get("scope_sha"), record.get("session_sha")) != here:
            continue
        hits = record.get("hits")
        for hit in hits if isinstance(hits, (list, tuple)) else ():
            if isinstance(hit, Mapping) and hit.get("shown") is True and hit.get("source") == source \
                    and isinstance(hit.get("id"), str) and _CODE.fullmatch(hit["id"]):
                out.add(hit["id"])
    return frozenset(out)


def feedback_targets(codes: Collection[str], records: Iterable[Mapping[str, Any]], *, scope: str,
                     session_id: str) -> tuple[frozenset[str], int]:
    """Which of ``codes`` a reaction in this scope and session may move, and how many it may not. Only
    a memory that was shown here (:func:`shown_codes`); each code counts once however often it is
    given. The store still looks for the row inside the scope: a code says which row, not whose."""
    if isinstance(codes, (str, bytes)):
        raise ValueError("codes must be a collection of codes, not a single one")
    asked = {code if isinstance(code, str) else None for code in codes}
    allowed = shown_codes(records, scope=scope, session_id=session_id)
    targets = frozenset(code for code in asked if code is not None and code in allowed)
    return targets, len(asked) - len(targets)


def feedback_step(delta: Any) -> float:
    """``delta`` as a finite float, or ``ValueError``: compared with the limits of a stored score, a
    NaN would come out as the highest one."""
    return _finite("delta", delta)
