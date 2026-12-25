"""cogno_engram.names — how a NAME becomes a stable id, and when a name is only CLOSE. Pure.

A store, a directory and a list of rooms are all asked for by name, and the usual rules for it are
several and disagree: one compares the folded strings, another accepts a name whose words are a
SUBSET of the label's. The subset is the dangerous one: «Ana» is a subset of «Ana Beatriz Prado»,
so a first name reaches a stranger's record. This module is one rule for each question, and it
reads no store: the caller hands over the candidates.

**Which one was named** — :func:`resolve`:

1. A STABLE id is the authority. When the query is itself a candidate's id, that candidate wins; a
   name never overrides an id.
2. A name is matched only after that, and by token-SET EQUALITY, never a proper subset. One
   matching label is :class:`Resolved`; several are :class:`Ambiguous`, and the caller ASKS; none is
   :data:`NOT_FOUND`.

**Which ones are close** — :func:`close_matches`, and :func:`resolve_close` for a name somebody
typed. A close name is never an identity. Reading two spellings as one entity in silence is what
sends a message to the wrong person, so proximity PROPOSES a real label and a person confirms it:
nothing here returns a :class:`Resolved` from proximity.

**What separates the WORDS of a name** — :func:`name_tokens`: a hyphen, a dash or a dot typed where
a space belongs separates words («north-sales» is «North Sales»), an e-mail address is never split,
the apostrophe is kept. Not everybody reads it: a lookup of a PERSON also reads ids beside names,
and an id is never cut into pieces, so :func:`resolve` applies it only to the kinds in
:data:`PUNCTUATION_SPLIT_KINDS`.

**Which of these names did a text write** — :func:`names_written_in`, :func:`written_span`,
:func:`single_written` and :func:`said_spelling`.

Every comparison goes through one fold, :func:`cogno_engram.textfold.fold` (compatibility letters,
accents and case removed, whitespace collapsed), so «João» and «Joao» are one name by the rule every
other lexicon already follows. It is NOT the graph's key fold: ``ø`` stays ``ø`` here. For the key a
label is stored under, see :func:`cogno_engram.folding.fold_label`.
"""

from __future__ import annotations

import difflib
import enum
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, TypeVar, Union

from cogno_engram.textfold import fold

__all__ = [
    "Kind", "PUNCTUATION_SPLIT_KINDS", "Candidate", "Resolved", "Ambiguous", "NOT_FOUND",
    "Resolution", "Close", "resolve", "resolve_close",
    "fold_name", "name_tokens", "name_token_set",
    "names_written_in", "written_span", "single_written", "said_spelling",
    "CLOSE_NAME_MIN", "PREFILTER_BIGRAM_MIN", "bigram_jaccard", "token_ratio", "maybe_close",
    "close_matches", "word_diff", "MAX_NAME_WORDS", "MAX_WORD_CHARS",
]

_T = TypeVar("_T")


class Kind(enum.Enum):
    """What a query names. The matching rule is the same for every kind except where
    :data:`PUNCTUATION_SPLIT_KINDS` says otherwise; the kind is carried so a rule of one kind has
    somewhere to live without a new signature."""

    PERSON = "person"
    HOST = "host"            # a room or a place that takes bookings
    GROUP = "group"
    PROFESSIONAL = "professional"
    CLIENT = "client"
    COURSE = "course"
    POLL = "poll"


#: The kinds whose NAMES are cut into words at punctuation too (:func:`name_tokens`), in
#: :func:`resolve` and :func:`resolve_close`. A CLOSED table. A PERSON is deliberately not in it: a
#: person lookup reads ids beside names, and an id read in pieces is close to things it is not.
PUNCTUATION_SPLIT_KINDS: "frozenset[Kind]" = frozenset({Kind.GROUP})


@dataclass(frozen=True)
class Candidate:
    """One entry of the directory: a STABLE id and the label it is displayed under. The label is the
    only thing a name match reads; the id is the only thing a resolution returns as the
    authority."""

    stable_id: str
    label: str


@dataclass(frozen=True)
class Resolved:
    """Exactly one entity. ``stable_id`` is the authority; ``label`` is for display only."""

    stable_id: str
    label: str


@dataclass(frozen=True)
class Ambiguous:
    """More than one entity matched by name. The caller ASKS which; it does not pick one."""

    candidates: "tuple[Candidate, ...]"


class _NotFound:
    """No entity matched. A singleton (:data:`NOT_FOUND`): an absence is one value, not many."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NOT_FOUND"


NOT_FOUND = _NotFound()

Resolution = Union[Resolved, Ambiguous, _NotFound]


# ── a name as words ──────────────────────────────────────────────────────────────────────────

def fold_name(text: "str | None") -> str:
    """THE ONE normalisation a name is compared on: case and accents folded, whitespace collapsed.

    People type names without their accents, and with ``.lower()`` alone a missing accent weighs
    more than a typo. It is applied to BOTH sides and in EVERY comparison: a rule that folds while
    its neighbour does not is a ladder whose rungs disagree about what a name is. It strips accents
    and case-folds, nothing else: ``ł`` and ``ø`` stay, ``ß`` becomes ``ss``."""
    return fold(text, collapse_whitespace=True)


# What separates the WORDS of a name, besides whitespace: the hyphen-minus, the hyphen (U+2010), the
# non-breaking hyphen (U+2011), the en dash (U+2013), the em dash (U+2014), ``_``, ``/``, ``,``,
# parentheses, and the dot EXCEPT between two digits: there it is part of a code or a version
# («B3.12», «Release 9.1»), and cutting it would take the suggestion away from whoever mistypes one
# digit. The apostrophe is not here, on purpose.
_NAME_SEPARATORS = re.compile(
    r"(?:[\s\-\u2010\u2011\u2013\u2014_/,()]|(?<!\d)\.|\.(?!\d))+")


def name_tokens(text: Any) -> "list[str]":
    """THE ONE split of a name into its WORDS: folded (:func:`fold_name`), then cut at whitespace
    AND at the punctuation people type where a space belongs.

    «north-sales», «North–Sales» and «north.sales» are the words of «North Sales»; cut at whitespace
    alone, «north-sales» is ONE word, equal to no registered name and close to none. The one dot
    that does not separate is the dot between two digits.

    It is for NAMES, asked for by the reader that has one (:data:`PUNCTUATION_SPLIT_KINDS`; a caller
    of :func:`close_matches` that passes ``" ".join(name_tokens(name))``), never for an id. Two
    things it does not do: **an e-mail address is never split** (text with an ``@`` keeps the plain
    whitespace split), and **the apostrophe does not separate** («O'Neil» is one word). A name
    without such punctuation gives exactly ``fold_name(text).split()``."""
    f = fold_name(text)
    return f.split() if "@" in f else [t for t in _NAME_SEPARATORS.split(f) if t]


def name_token_set(text: Any) -> "frozenset[str]":
    """The folded token SET of a name, cut at whitespace only. A set, because identity by name is
    order-free («Ana Beatriz» is «Beatriz Ana» in a register) and EQUALITY of the set is the rule; a
    proper subset is not equality."""
    return frozenset(fold(text).split())


def _kind_tokens(kind: Kind, text: Any) -> "frozenset[str]":
    if kind in PUNCTUATION_SPLIT_KINDS:
        return frozenset(name_tokens(text))
    return name_token_set(text)


# ── which one was named ──────────────────────────────────────────────────────────────────────

def resolve(kind: "Kind | str", query: Any, directory: "Iterable[Candidate]",
            *, identity: Optional[Any] = None) -> Resolution:
    """The ONE entity of ``kind`` that ``query`` names in ``directory``, by the rule in the module
    docstring: a stable id is the authority, a name is matched after it by token-SET equality,
    several matches are :class:`Ambiguous`, none is :data:`NOT_FOUND`.

    ``kind`` is validated, so a typo fails loudly instead of resolving by the wrong rule.
    ``identity`` (who is asking) is accepted and not read: no rule here depends on it."""
    k = Kind(kind)
    q = str(query or "").strip()
    cands = [c for c in (directory or []) if isinstance(c, Candidate)]
    if not q:
        return NOT_FOUND
    # 1) A stable id is the authority: a name never overrides it.
    by_id = [c for c in cands if c.stable_id and c.stable_id == q]
    if by_id:
        return Resolved(by_id[0].stable_id, by_id[0].label)
    # 2) A name, by token-SET EQUALITY, never a proper subset.
    want = _kind_tokens(k, q)
    if not want:
        return NOT_FOUND
    hits = [c for c in cands if _kind_tokens(k, c.label) == want]
    # Two candidates with the SAME stable id are ONE entity listed twice, not an ambiguity. An empty
    # id is NO id, so those stay distinct.
    seen: "set[str]" = set()
    deduped: "list[Candidate]" = []
    for c in hits:
        if c.stable_id and c.stable_id in seen:
            continue
        if c.stable_id:
            seen.add(c.stable_id)
        deduped.append(c)
    if len(deduped) == 1:
        return Resolved(deduped[0].stable_id, deduped[0].label)
    if len(deduped) > 1:
        return Ambiguous(tuple(deduped))
    return NOT_FOUND


# ── which names did a text write ─────────────────────────────────────────────────────────────

#: SENTENCE punctuation: what people write around a name in a MESSAGE, which :func:`name_tokens`
#: (made for the name itself) does not cut, so «painting?» would keep the «?». It becomes a space
#: BEFORE the sentence is cut into words, so the split of a name stays the only one. The ASCII
#: apostrophe is not here: «O'Neil» is one word on both sides.
_SENTENCE_PUNCT = re.compile("[?!:;\"«»“”’…]")


def _contiguous_sublist(hay: "list[str]", needle: "list[str]") -> bool:
    """Whether ``needle`` occurs in ``hay`` as a contiguous run of whole words."""
    if not needle or len(needle) > len(hay):
        return False
    first = needle[0]
    for i in range(len(hay) - len(needle) + 1):
        if hay[i] == first and hay[i:i + len(needle)] == needle:
            return True
    return False


def names_written_in(text: Any, names: "Iterable[Any]") -> "list[str]":
    """The members of ``names`` whose words appear in ``text`` as a CONTIGUOUS run of whole words,
    in the order of ``names``.

    Both sides are cut by :func:`name_tokens`, so «north-sales» is found as «North Sales» and
    «B3.12» stays one word. A name contained in a longer name that was also found loses: with
    «Sales» and «North Sales» registered, «… North Sales …» names only the second. A lone «North» is
    not «northern».

    A match here offers a candidate; a caller that ACTS on one asks for exactly one
    (:func:`single_written`)."""
    hay = name_tokens(_SENTENCE_PUNCT.sub(" ", str(text or "")))
    found: "list[tuple[list[str], str]]" = []
    for name in names:
        toks = name_tokens(str(name or ""))
        if toks and _contiguous_sublist(hay, toks):
            found.append((toks, str(name)))
    kept: "list[str]" = []
    for i, (toks, name) in enumerate(found):
        inside_longer = any(j != i and len(other) > len(toks)
                            and _contiguous_sublist(other, toks)
                            for j, (other, _) in enumerate(found))
        if not inside_longer:
            kept.append(name)
    return kept


def written_span(text: Any, name: Any) -> "Optional[tuple[int, int]]":
    """The ``(start, end)`` characters of ``text`` where ``name`` is first written, or ``None``.

    The same match as :func:`names_written_in`, with the span in the ORIGINAL text, so a caller can
    replace exactly what was written: «João» is found where the text wrote «Joao», and «painting?»
    gives the span of the word without the «?»."""
    needle = name_tokens(name)
    if not needle:
        return None
    cleaned = _SENTENCE_PUNCT.sub(" ", str(text or ""))
    # The WORDS of the cleaned text with their original offsets: the runs BETWEEN the separators
    # `name_tokens` cuts on, so the boundaries are the ones `names_written_in` compares by.
    spans: "list[tuple[int, int]]" = []
    pos = 0
    for sep in _NAME_SEPARATORS.finditer(cleaned):
        if sep.start() > pos:
            spans.append((pos, sep.start()))
        pos = sep.end()
    if pos < len(cleaned):
        spans.append((pos, len(cleaned)))
    folded = [fold_name(cleaned[a:b]) for a, b in spans]
    n = len(needle)
    for i in range(len(folded) - n + 1):
        if folded[i] == needle[0] and folded[i:i + n] == needle:
            return spans[i][0], spans[i + n - 1][1]
    return None


def single_written(text: Any, names: "Iterable[Any]") -> "Optional[str]":
    """The ONE member of ``names`` written in ``text``; ``None`` when none or several are."""
    written = names_written_in(text, names)
    return written[0] if len(written) == 1 else None


# ── when a name is CLOSE: close enough to OFFER, never to act on ─────────────────────────────

#: Similarity at or above which a name is worth OFFERING. THE ONE cut-off, and it is readable only
#: next to the metric it cuts, which is PER TOKEN (:func:`token_ratio`). Under it «Rafael»/«Rafaela»
#: score 0.92 and «Luis»/«Luisa» 0.89: both offered, and both ordinary DISTINCT people, which is why
#: a close name never acts on its own. «Marcos»/«Marcus» (0.83) are not even offered, and the same
#: arithmetic is the declared limit for ONE short word with one wrong letter.
CLOSE_NAME_MIN = 0.85

#: The PRE-FILTER's threshold, on the SAME AXIS as the decision (per token, bigram Jaccard). Its only
#: job is to skip the expensive ratio: it may never veto a pair the decision would accept.
PREFILTER_BIGRAM_MIN = 0.20


#: The most words of a SEARCH, and the most characters of each, that proximity reads. Comparing by
#: proximity costs words times words times characters, for every entry of a directory, and what is
#: typed as a name may be a whole message. No name comes near either number, and one within both is
#: compared whole. The exact match reads everything: it is one pass over the text.
MAX_NAME_WORDS = 16
MAX_WORD_CHARS = 64


def _bigrams(token: str) -> "frozenset[str]":
    """Character bigrams of ONE token. A token of one character stands for itself."""
    if not token:
        return frozenset()
    if len(token) == 1:
        return frozenset({token})
    return frozenset(token[i:i + 2] for i in range(len(token) - 1))


def bigram_jaccard(a: str, b: str) -> float:
    """Jaccard over the bigrams of two TOKENS: set operations, no alignment."""
    sa, sb = _bigrams(a), _bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def token_ratio(wanted_tokens: "list[str]", label_tokens: "list[str]") -> float:
    """THE DECISION. Each token of the SEARCH against its best token in the label, averaged.

    Per token, because the abbreviation is the common case and a whole-string metric cannot see it:
    two names said of a person registered under four read as distance. The typo, meanwhile, lives
    INSIDE a word, which is why a Jaccard over the token set does not work either: it scores one
    pair that must match below another. ``SequenceMatcher`` per token sees both: the dropped middle
    name costs nothing and the one-letter slip costs a little.

    Asymmetric BY DESIGN: the average runs over the SEARCH's tokens, so a label is not penalised for
    the names nobody said."""
    if not wanted_tokens or not label_tokens:
        return 0.0
    return sum(max(difflib.SequenceMatcher(None, w, cand).ratio() for cand in label_tokens)
               for w in wanted_tokens) / len(wanted_tokens)


def word_diff(a: "list[str]", b: "list[str]") -> "tuple[float, list[tuple[str, int, int, int, int]]]":
    """``(ratio, the opcodes that are not «equal»)`` between two WORD lists: how far a text moved,
    and where. It decides nothing about a name; it is here so that the sequence comparison has one
    home."""
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sm.ratio(), [op for op in sm.get_opcodes() if op[0] != "equal"]


def maybe_close(wanted_tokens: "list[str]", label_tokens: "list[str]") -> bool:
    """THE PRE-FILTER, on the decision's OWN AXIS: a cheap question before the expensive ratio.

    ``SequenceMatcher`` is O(n*m) and a lookup runs over a whole directory. A pre-filter is only
    defensible if it NEVER drops a pair the decision would accept, and the way to get that is to ask
    the cheap question on the same axis as the expensive one. A gate on another axis (the length of
    the whole string, its first letter) rejects the abbreviation before any comparison runs.

    Sound by construction, and the quantifier is where that is won. The decision is a MEAN over the
    search's tokens, so a mean at or above 0.85 forces at least ONE token to score 0.85 or better:
    therefore ANY, not ALL. A pair of tokens with ``ratio >= 0.85`` never falls below 0.25 bigram
    Jaccard, and the cut sits under that floor, at 0.20. ALL looks natural and is unsound: a search
    whose surnames all match a label's and whose first name does not has a token close to nothing
    and a mean that still passes."""
    if not wanted_tokens or not label_tokens:
        return False
    return any(bigram_jaccard(w, cand) >= PREFILTER_BIGRAM_MIN
               for w in wanted_tokens for cand in label_tokens)


def close_matches(wanted_tokens: "list[str]", entries: "Iterable[_T]",
                  texts: "Callable[[_T], Iterable[str]]") -> "list[tuple[float, _T]]":
    """The entries CLOSE to a search, as ``(score, entry)``, the highest score first and, on a tie,
    in the order given.

    ``wanted_tokens`` is the search, folded and split (:func:`fold_name`). ``texts(entry)`` gives
    the FOLDED strings an entry may be named by: for a person, the label and the id. An entry is
    close when the pre-filter lets one of its texts through and its best :func:`token_ratio` reaches
    :data:`CLOSE_NAME_MIN`. A search longer than :data:`MAX_NAME_WORDS` words is compared by its first
    ones, and a word by its first :data:`MAX_WORD_CHARS` characters.

    Each text is cut at WHITESPACE only, deliberately: a text may be an id. A caller whose texts are
    NAMES and who wants punctuation to separate words passes the search as :func:`name_tokens` and
    each name as ``" ".join(name_tokens(name))``.

    It SUGGESTS. Nothing a caller builds on it may treat a close entry as the entity that was named:
    show the real label and ask."""
    wanted = [w[:MAX_WORD_CHARS] for w in wanted_tokens[:MAX_NAME_WORDS]]
    scored: "list[tuple[float, _T]]" = []
    for entry in entries:
        tokens = [str(t or "").split() for t in texts(entry)]
        if not any(maybe_close(wanted, t) for t in tokens):
            continue
        score = max(token_ratio(wanted, t) for t in tokens)
        if score >= CLOSE_NAME_MIN:
            scored.append((score, entry))
    scored.sort(key=lambda pair: -pair[0])
    return scored


@dataclass(frozen=True)
class Close:
    """No entity matched by id or by its exact name, and these are CLOSE by name, best first. NOT a
    resolution: with ONE candidate the caller PROPOSES it under its real ``label`` and acts only
    once a person confirmed that label; with several it ASKS which."""

    candidates: "tuple[Candidate, ...]"


def resolve_close(kind: "Kind | str", query: Any, directory: "Iterable[Candidate]",
                  *, identity: Optional[Any] = None) -> "Union[Resolution, Close]":
    """:func:`resolve`, and when that finds nothing, the candidates whose label is CLOSE to
    ``query``: for a lookup by a name somebody TYPED.

    The order is the rule: an id wins; then the exact name; only then proximity, which never yields
    a :class:`Resolved`. :data:`NOT_FOUND` when nothing is close either."""
    cands = [c for c in (directory or []) if isinstance(c, Candidate)]
    exact = resolve(kind, query, cands, identity=identity)
    if exact is not NOT_FOUND:
        return exact
    if Kind(kind) in PUNCTUATION_SPLIT_KINDS:
        # the search and each label as WORDS: names only, never an id
        tokens = name_tokens(str(query or ""))
        close = close_matches(tokens, cands, lambda c: (" ".join(name_tokens(c.label)),))
    else:
        tokens = fold_name(str(query or "")).split()
        close = close_matches(tokens, cands, lambda c: (fold_name(c.label),))
    if not close:
        return NOT_FOUND
    return Close(tuple(c for _score, c in close))


#: Sentence punctuation trimmed from a word before it is read as the spelling of a name: the accents
#: and the case are KEPT, only what frames the word is dropped (the ASCII apostrophe and an inner
#: hyphen stay).
_SAID_EDGE = "?!:;,.\"«»“”‘’…()[]{}"


def said_spelling(said: Any, name: Any) -> str:
    """The spelling of ``name`` as its owner WROTE it in ``said``, or ``name`` unchanged.

    A name that went through a translation arrives without its accents («João» → «Joao») or in
    another language's form («Vitória» → «Victoria»). A contiguous run of words of ``said`` whose
    fold equals the fold of ``name`` restores the accents and the case; failing that, the ONE run of
    the same number of words CLOSE to it restores the near spelling. None of these, two close runs,
    an empty ``said``, or a ``name`` past :data:`MAX_NAME_WORDS` words give ``name`` back, and one with
    a word past :data:`MAX_WORD_CHARS` characters is matched by its fold only. It changes how a name
    is stored, never which name."""
    original = str(name or "")
    want = fold_name(original)
    words = [w for w in (raw.strip(_SAID_EDGE) for raw in str(said or "").split()) if w]
    n = len(want.split())
    if not want or n == 0 or n > min(len(words), MAX_NAME_WORDS):
        return original
    want_toks = want.split()
    # 1) a contiguous run whose fold equals the argument's: the accents and case restored.
    for i in range(len(words) - n + 1):
        span = words[i:i + n]
        if fold_name(" ".join(span)) == want:
            return " ".join(span)
    if any(len(w) > MAX_WORD_CHARS for w in want_toks):
        return original
    # 2) the UNIQUE run of the same word count that is CLOSE: a near spelling restored.
    close: "list[str]" = []
    for i in range(len(words) - n + 1):
        span = words[i:i + n]
        span_toks = fold_name(" ".join(span)).split()
        if (len(span_toks) == n and maybe_close(want_toks, span_toks)
                and token_ratio(want_toks, span_toks) >= CLOSE_NAME_MIN):
            close.append(" ".join(span))
    uniq = list(dict.fromkeys(close))
    return uniq[0] if len(uniq) == 1 else original
