"""One paragraph about who a person is related to, and the check that decides whether it may be shown. Pure.

A model is good at writing the paragraph and may put in it a name or a relation that is not in the graph.
So the alphabet of the paragraph is CLOSED, and it is closed by code, after the model wrote and before
anybody reads: the names are the ones of the facts it was sent, and the relations are the ones those facts
hold. What is outside is refused, never mended, and the paragraph is then written by code from the same
facts (:func:`facts_paragraph`).

* :func:`edge_facts`: the edges around a person, grouped by relation → a flat list of facts, in order;
* :func:`prompt_data`: the same facts as sentences, which is all the model is sent. No code of a relation, no
  number, and nothing the person said;
* :func:`vocabulary` and :func:`closure`: the alphabet, and what of a paragraph is outside it;
* :func:`read_paragraph`: the answer of a model → a paragraph, or the reason it is not one;
* :func:`facts_paragraph`: the paragraph nobody has to check;
* :func:`facts_digest`: which facts these were. Nothing is written again while they are the same.

**Which words.** The words of a language are the caller's (:class:`RelationWords`, :class:`FactsWording`). A
relation the table does not have is told as a link and nothing more."""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Optional

from cogno_engram.portraits import reply
from cogno_engram.portraits._common import (EMPTY, FLAGGED, NOT_PROSE, NOT_READABLE, PII_UNREADABLE, TOO_LONG,
                                            UNKNOWN_NAME, UNKNOWN_RELATION, FindPii, Prompt, is_number, number,
                                            personal_data, switch, whole)
from cogno_engram.relations_grouping import group_edges
from cogno_engram.textfold import fold

__all__ = [
    "Closure", "EdgeFact", "FactsWording", "Paragraph", "RelationRows", "RelationRules", "RelationTexts",
    "RelationWords", "Vocabulary", "capitalised_runs", "closure", "data_echo", "edge_facts", "facts_digest",
    "facts_paragraph", "personal_refusal", "prompt_data", "read_paragraph", "refusal_counts", "relation_claims",
    "restore_sentence_case", "vocabulary", "worded_claims",
]

#: A label longer than this is a text and not a name: its edge is not told.
MAX_LABEL_CHARS = 300

# A word: letters and digits, with the apostrophes and hyphens inside it («D'Orval», «Sá-Vale», «Room7»).
# The digits count on both sides: without them «Person1» and «Person2» would be one name.
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
_CUT = re.compile(r"[-_'’]")
# What a relation written as its code is replaced by, before the names are read. Not a space: a space would
# leave the names on its two sides as one longer name.
_TAKEN_OUT = "\x00"
_SENTENCE_START = re.compile(r"(^|[.!?]\s+)([^\W\d_])", re.UNICODE)
_OPENER = re.compile(r"(?:^|[.!?;:]\s+)([^\W\d_]+(?:['’-][^\W\d_]+)*)(?=\s|,)", re.UNICODE)
#: The shape of a code of the graph, a relation or a type of node: capitals, with or without underscores.
_CODE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*\b")


# ── the words of a language ──────────────────────────────────────────────────────────────

def _table(phrases: "Mapping[str, Any]", name: str) -> None:
    if not phrases or not all(isinstance(code, str) and _CODE.fullmatch(code) for code in phrases):
        raise ValueError(f"{name}: each relation is named by its code, in capitals")


def _filled(text: str, name: str, *fields: str) -> None:
    if sorted(f for _, f, _, _ in string.Formatter().parse(text) if f is not None) != sorted(fields):
        raise ValueError(f"{name} holds " + " and ".join(f"{{{f}}}" for f in fields) + ", once each")


@dataclass(frozen=True)
class RelationWords:
    """The words one language has for the relations of the graph, for the facts and for the check.

    ``phrases`` is ``{relation: forms}`` read as «source FORM target». The first form is the one a fact is
    told with; the others are the ways a writer may put the same relation. A form of a relation the facts do
    not hold is a claim nobody can support, and refuses the paragraph."""

    phrases: "Mapping[str, Sequence[str]]"
    #: A fact with no sense, or of a relation the table does not have: ``"{one} and {other} are linked"``.
    pair: str
    #: What a person with no label is called.
    contact: str
    #: The forms that say no more than ``pair`` does. A fact told with ``pair`` allows them.
    loose: "Sequence[str]" = ()
    #: Relations that are one fact under two codes: ``{"MARRIED_TO": "SPOUSE_OF"}``.
    same: "Mapping[str, str]" = field(default_factory=dict)
    #: Ordinary words that may open a sentence with a capital and are then no name («The», «Also»). The first
    #: word of every form is one too. A word that is not here and opens a sentence is read as a name.
    openers: "Iterable[str]" = ()
    #: The openers somebody may also be called («May»): before another capital they stay a name. ``None`` is
    #: all of them.
    names_too: "Optional[Iterable[str]]" = None
    #: The openers that are never the first half of a name, even when a label begins with one.
    articles: "Iterable[str]" = ()
    #: The words inside a name that are dropped when it is said short («Ana de Vale», «Ana Vale»).
    particles: "Iterable[str]" = ()

    def __post_init__(self) -> None:
        _table(self.phrases, "phrases")
        if not all(not isinstance(forms, str) and forms and all(isinstance(f, str) and f.strip() for f in forms)
                   for forms in self.phrases.values()):
            raise ValueError("phrases: each relation has at least one form")
        _filled(self.pair, "pair", "one", "other")
        if not self.contact.strip():
            raise ValueError("contact says what a person with no label is called")

    def phrase(self, relation: str) -> "Optional[str]":
        """The words a fact is told with, or ``None`` when the table does not have the relation."""
        forms = self.phrases.get(relation.strip().upper())
        return forms[0] if forms else None

    def family(self, relation: str) -> str:
        return self.same.get(relation, relation)

    @cached_property
    def folded(self) -> "Mapping[str, tuple[str, ...]]":
        return {relation: tuple(fold(form) for form in forms) for relation, forms in self.phrases.items()}

    @cached_property
    def loose_forms(self) -> "frozenset[str]":
        return frozenset(fold(form) for form in self.loose)

    @cached_property
    def opening(self) -> "frozenset[str]":
        return frozenset({fold(word) for word in self.openers}
                         | {form.split()[0] for forms in self.folded.values() for form in forms})

    @cached_property
    def called(self) -> "frozenset[str]":
        return self.opening if self.names_too is None else frozenset(fold(word) for word in self.names_too)

    @cached_property
    def leading(self) -> "frozenset[str]":
        return frozenset(fold(word) for word in self.articles)

    @cached_property
    def inside(self) -> "frozenset[str]":
        return frozenset(fold(word) for word in self.particles)


@dataclass(frozen=True)
class FactsWording:
    """The words of the paragraph that code writes, in one language."""

    #: Its code, as the portrait says it.
    language: str
    #: ``{relation: words}``, read as «source WORDS target».
    phrases: "Mapping[str, str]"
    contact: str
    #: «one LINK other», for a fact with no sense or of a relation that is not in ``phrases``.
    link: str
    #: What joins the last two names of a list, with its spaces: ``" and "``.
    joined: str
    #: What stands before a fact the graph is not sure of.
    uncertain: str
    #: How many facts did not fit: one, and ``{n}`` of them.
    one_more: str
    more: str

    def __post_init__(self) -> None:
        _table(self.phrases, "phrases")
        _filled(self.more, "more", "n")


@dataclass(frozen=True)
class RelationTexts:
    """Everything one language needs. ``language`` is its name, as the prompt says it."""

    prompt: Prompt
    language: str
    words: RelationWords
    wording: FactsWording

    def __post_init__(self) -> None:
        self.prompt.check("contact", "data")


@dataclass(frozen=True)
class RelationRules:
    """The numbers. ``cut_long_text`` keeps the start of an answer that is too long instead of refusing it.
    That is unsafe: a sentence cut in the middle may say the opposite of the whole one."""

    max_edges: int = 100
    #: Below this the graph is not sure, and the fact is told as uncertain.
    low_confidence: float = 0.6
    max_chars: int = 1200
    #: How many times a model may be asked: once more when its answer was refused.
    attempts: int = 1
    cut_long_text: bool = False

    def __post_init__(self) -> None:
        whole(self.max_edges, "max_edges", 1, 1000)
        number(self.low_confidence, "low_confidence", 0, 1)
        whole(self.max_chars, "max_chars", 100, 10_000)
        whole(self.attempts, "attempts", 1, 3)
        switch(self.cut_long_text, "cut_long_text")


# ── the facts ────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RelationRows:
    """What a reader of the graph hands over: whose edges these are, and the edges, grouped by relation as
    ``{"relation": …, "edges": [{"other": …, "other_type": …, "confidence": …, "direction": "in"|"out",
    "self": …, "self_is_contact": …}]}``.

    ``company`` and ``person`` are the ones the graph was ASKED about. They are compared with the ones the
    portrait was asked for. ``total`` is how many edges there are, when these are not all of them."""

    company: str
    person: str = field(repr=False)
    label: str = field(repr=False)
    groups: "Sequence[Mapping[str, Any]]" = field(repr=False)
    total: "Optional[int]" = None


@dataclass(frozen=True)
class EdgeFact:
    """One edge, with only what a paragraph may be made of. What somebody wrote about the edge is not here."""

    relation: str = field(repr=False)
    other: str = field(repr=False)
    other_type: str = field(repr=False)
    confidence: float
    #: ``out`` when the person's side is the source, ``in`` when it is the target, ``""`` when nobody said.
    direction: str = ""
    #: The label on the person's side, and whether it IS the person. ``None`` when nobody said: then the fact
    #: names them and asserts no sense.
    self_label: str = field(default="", repr=False)
    self_is_contact: "Optional[bool]" = None


def _confidence(value: object) -> float:
    """From 0 to 1. What is no such number is 0: a fact nobody can vouch for is told as uncertain."""
    return float(value) if is_number(value) and 0 <= value <= 1 else 0.0   # type: ignore[operator,arg-type]


def edge_facts(groups: "Sequence[Mapping[str, Any]]", *, max_edges: int) -> "tuple[list[EdgeFact], int]":
    """``(facts, dropped)``: the groups in their order and, inside one, the edges by name and confidence, so
    that one graph is always one list. The cap takes from the end. An edge that names nobody, or whose label
    is no name (:data:`MAX_LABEL_CHARS`), is no fact; the second kind counts as dropped."""
    facts: "list[EdgeFact]" = []
    dropped = 0
    for group in groups or ():
        relation = str(group.get("relation", "") or "").strip()
        rows = sorted(group.get("edges", ()) or (),
                      key=lambda e: (str(e.get("other", "") or ""), _confidence(e.get("confidence"))))
        for edge in rows:
            other, own = (str(edge.get(key, "") or "").strip() for key in ("other", "self"))
            if not other:
                continue
            if len(other) > MAX_LABEL_CHARS or len(own) > MAX_LABEL_CHARS:
                dropped += 1
                continue
            direction = str(edge.get("direction", "") or "").strip().lower()
            is_contact = edge.get("self_is_contact")
            facts.append(EdgeFact(
                relation=relation, other=other, other_type=str(edge.get("other_type", "") or "").strip(),
                confidence=_confidence(edge.get("confidence")),
                direction=direction if direction in ("in", "out") else "", self_label=own,
                self_is_contact=is_contact if isinstance(is_contact, bool) else None))
    return facts[:max_edges], dropped + max(0, len(facts) - max_edges)


def _subject(contact: str, self_label: str, self_is_contact: "Optional[bool]") -> "tuple[str, bool]":
    """``(the name on the person's side, whether the graph says so)``. The rows around a person also hold
    the edges of nodes they only mentioned. Then the subject is that node, and never the person."""
    if self_is_contact is True:
        return contact, True
    if self_is_contact is False and self_label:
        return self_label, True
    return contact, False


def _sentence(words: RelationWords, contact: str, relation: str, line: Any) -> str:
    phrase = words.phrase(relation)
    me, known = _subject(contact, line.self_label, line.self_is_contact)
    if not known or phrase is None or line.direction not in ("in", "out"):
        return words.pair.format(one=me, other=line.other)
    source, target = (me, line.other) if line.direction == "out" else (line.other, me)
    return f"{source} {phrase} {target}"


def prompt_data(facts: "Sequence[EdgeFact]", contact_label: str, words: RelationWords, *,
                low_confidence: float) -> "list[dict[str, Any]]":
    """What the model is sent, and all of it: one sentence for each relation, sense and name, and whether the
    graph is sure of it. A sentence and not a code, because a model asked about a code writes the code; and
    already in its sense, because who teaches whom is not for a model to decide."""
    contact = contact_label.strip() or words.contact
    return [{"fact": _sentence(words, contact, group.relation, line),
             "certain": line.confidence >= low_confidence}
            for group in group_edges(facts) for line in group.others]


def facts_digest(facts: "Iterable[EdgeFact]") -> str:
    """Which facts these are, whatever order they came in. Any change of a name, a sense, a confidence or a
    count of edges is another digest."""
    lines = [(group.relation, line.direction, "@contact" if line.self_is_contact else line.self_label,
              line.other, line.other_type, round(line.confidence, 4), line.count)
             for group in group_edges(list(facts)) for line in group.others]
    payload = json.dumps(sorted(lines), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def _plain(name: str) -> str:
    """A name a page or a mail program makes nothing live of, or ``""``."""
    return "" if reply.live_marks(name) else name


def facts_paragraph(facts: "Sequence[EdgeFact]", contact_label: str, wording: FactsWording, *,
                    low_confidence: float, max_chars: int, dropped: int) -> str:
    """The same facts as a paragraph written by code.

    One sentence for each subject, relation and certainty, with its objects joined, the certain ones first. A
    relation the wording does not have, or one with no sense, is a link. It stops at a whole fact under
    ``max_chars`` and says how many are missing, ``dropped`` included. The first fact is always told. A name that
    holds an address, a link or a tag is not: its fact is one of the missing, as no portrait holds one."""
    contact = _plain(contact_label.strip()) or wording.contact
    told = [fact for fact in facts if _plain(fact.other)]
    dropped = max(0, dropped) + len(facts) - len(told)
    lines: "list[tuple[tuple[bool, str, str], str]]" = []          # ((certain, subject, verb), object)
    seen: "set[tuple[tuple[bool, str, str], str]]" = set()
    for group in group_edges(told):
        phrase = wording.phrases.get(group.relation.strip().upper())
        for o in group.others:
            me, known = _subject(contact, _plain(" ".join(o.self_label.split())), o.self_is_contact)
            other, certain = " ".join(o.other.split()), o.confidence >= low_confidence
            if phrase is None or not known or o.direction not in ("in", "out"):
                line = ((certain, me, wording.link), other)
            elif o.direction == "out":
                line = ((certain, me, phrase), other)
            else:
                line = ((certain, other, phrase), me)
            if line not in seen:
                seen.add(line)
                lines.append(line)
    lines.sort(key=lambda line: not line[0][0])                    # the certain ones first, in their order

    def render(kept: int) -> str:
        grouped: "dict[tuple[bool, str, str], list[str]]" = {}
        for key, obj in lines[:kept]:
            grouped.setdefault(key, []).append(obj)
        out = []
        for (certain, subject, verb), objects in grouped.items():
            joined = wording.joined.join(
                [", ".join(objects[:-1]), objects[-1]] if len(objects) > 1 else objects)
            sentence = f"{subject} {verb} {joined}."
            out.append(sentence[:1].upper() + sentence[1:] if certain else wording.uncertain + sentence)
        missing = len(lines) - kept + dropped
        if missing:
            out.append(wording.one_more if missing == 1 else wording.more.format(n=missing))
        return " ".join(out)

    # Every object is written whole, so no paragraph is shorter than its objects: start where they fit.
    kept, room = 0, max_chars
    for _, obj in lines:
        room -= len(obj)
        if room < 0:
            break
        kept += 1
    kept = max(kept, min(1, len(lines)))
    while kept > 1 and len(render(kept)) > max_chars:
        kept -= 1
    return render(kept)


# ── the closed alphabet ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Vocabulary:
    """What a paragraph may hold. A name is allowed when it is a run of words INSIDE one label: a set of all
    the words would allow «Ana Vale» out of «Ana Prado» and «Rui Vale», a person who does not exist."""

    #: Each label as its folded pieces between spaces, whole and without its particles.
    names: "frozenset[str]" = field(repr=False)
    relations: "frozenset[str]" = field(repr=False)
    types: "frozenset[str]" = field(repr=False)
    #: The folded forms of the relations the facts hold.
    forms: "frozenset[str]" = field(default=frozenset(), repr=False)

    def allows(self, run: "Iterable[str]") -> bool:
        """Is this run of folded pieces inside one label?"""
        wanted = _between_spaces(run)
        return any(wanted in name for name in self.names)


def _pieces(words: "Iterable[str]") -> "tuple[str, ...]":
    """Words cut at their hyphens, underscores and apostrophes, on both sides of the comparison: a label
    copied as it is written has to pass."""
    return tuple(piece for word in words for piece in _CUT.split(word) if piece)


def _between_spaces(pieces: "Iterable[str]") -> str:
    return " " + " ".join(pieces) + " "


def _names_of(label: str, particles: "frozenset[str]") -> "set[str]":
    words = _WORD.findall(fold(label))
    short = [word for word in words if word not in particles]
    return {_between_spaces(_pieces(some)) for some in (words, short) if some}


def vocabulary(facts: "Sequence[EdgeFact]", contact_label: str, words: RelationWords) -> Vocabulary:
    """The alphabet of these facts: the person's label, every name the facts say, and their relations."""
    names = _names_of(contact_label, words.inside)
    for fact in facts:
        names |= _names_of(fact.other, words.inside)
        if fact.self_is_contact is False:
            names |= _names_of(fact.self_label, words.inside)      # the facts name it as a subject
    relations = {fact.relation.upper() for fact in facts if fact.relation}
    families = {words.family(relation) for relation in relations}
    forms = {form for row, row_forms in words.folded.items() if words.family(row) in families
             for form in row_forms}
    if not relations <= set(words.phrases) or any(
            fact.direction not in ("in", "out") or fact.self_is_contact is None for fact in facts):
        forms |= words.loose_forms                                 # some fact was told as a pair
    return Vocabulary(names=frozenset(names), relations=frozenset(relations),
                      types=frozenset(fact.other_type.upper() for fact in facts if fact.other_type),
                      forms=frozenset(forms))


# ── the closure ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Closure:
    """What of a paragraph is outside the alphabet. ``names`` and ``relations`` are the words themselves:
    they are for the caller that is a test, and go to no log and no message."""

    reasons: "tuple[str, ...]" = ()
    names: "tuple[str, ...]" = field(default=(), repr=False)
    relations: "tuple[str, ...]" = field(default=(), repr=False)

    @property
    def ok(self) -> bool:
        return not self.reasons


def capitalised_runs(text: str) -> "list[tuple[str, ...]]":
    """The runs of capitalised words with nothing but spaces between them, folded, in order. «Rui Vale» is
    one run; a comma or a word in lower case ends it. A capital anywhere in a word makes it one: «ex-Rui» says
    a name as much as «Rui» does."""
    runs: "list[tuple[str, ...]]" = []
    current: "list[str]" = []
    end = -1
    for match in _WORD.finditer(text):
        word = match.group()
        capital = any(letter.isupper() for letter in word)
        if current and not (capital and not text[end:match.start()].strip()):
            runs.append(tuple(current))
            current = []
        if capital:
            current.append(fold(word))
        end = match.end()
    if current:
        runs.append(tuple(current))
    return runs


def restore_sentence_case(paragraph: str) -> str:
    """The first letter of the paragraph and of each sentence, back in a capital. A prompt that asks for
    lower case makes every capital of the answer a name to be checked. This puts the ordinary ones back BEFORE
    the check: a name nobody knows that opens a sentence in lower case would get its capital from here."""
    return _SENTENCE_START.sub(lambda m: m.group(1) + m.group(2).upper(), paragraph)


def relation_claims(paragraph: str, vocab: Vocabulary) -> "tuple[list[str], str]":
    """``(the codes in capitals that are nobody's, the paragraph without any code)``.

    A term in capitals that is a relation or a type of the facts is settled, and taken out so that it is not
    read as a name. One that is inside a label is an acronym, and stays for the names to decide. Any other is
    a relation nobody holds."""
    allowed = vocab.relations | vocab.types
    unknown: "list[str]" = []
    taken: "list[str]" = []
    for term in dict.fromkeys(_CODE.findall(paragraph)):
        if len(term) < 2:
            continue                                               # an article that opens a sentence
        if term in allowed:
            taken.append(term)
        elif not vocab.allows(_pieces((fold(term),))):
            unknown.append(term)
    stripped = paragraph
    for term in taken + unknown:
        stripped = re.sub(rf"\b{term}\b", _TAKEN_OUT, stripped)
    return unknown, stripped


def worded_claims(paragraph: str, vocab: Vocabulary, words: RelationWords) -> "list[str]":
    """The relations the paragraph claims in WORDS that the facts do not hold, each by its code."""
    text = _between_spaces(_WORD.findall(fold(paragraph)))
    claimed: "list[str]" = []
    for relation, forms in words.folded.items():
        if any(form not in vocab.forms and _between_spaces(_WORD.findall(form)) in text for form in forms) \
                and words.family(relation) not in claimed:
            claimed.append(words.family(relation))
    return claimed


def _lower_openers(text: str, vocab: Vocabulary, words: RelationWords) -> str:
    """The text with the capital of an ordinary opening word undone, for the names only: «The Institute» is
    not a run of the label «Institute». The capital stays when the word is in a label, an article apart, or
    when somebody may be called that and another capital follows."""
    in_a_label = {piece for name in vocab.names for piece in name.split()} - words.leading

    def undo(match: "re.Match[str]") -> str:
        word = fold(match.group(1))
        glued = text[match.end(1):].lstrip()[:1].isupper()
        if word not in words.opening or word in in_a_label or (glued and word in words.called):
            return match.group()
        return match.group()[:match.start(1) - match.start()] + match.group(1).lower()
    return _OPENER.sub(undo, text)


def closure(paragraph: str, vocab: Vocabulary, words: RelationWords) -> Closure:
    """What of ``paragraph`` is outside the alphabet.

    A run of capitals is a NAME, and has to be a run inside one label. A relation, in its code or in words of
    the table, has to be one the facts hold. Text in lower case is not read as a name, and what the sentence
    says with other words is not read at all: a prompt that wants its names checked asks for them in capitals
    and for the rest in lower case."""
    unknown, without_codes = relation_claims(paragraph, vocab)
    unknown += [claim for claim in worded_claims(paragraph, vocab, words) if claim not in unknown]
    runs = dict.fromkeys(capitalised_runs(_lower_openers(without_codes, vocab, words)))
    names = tuple(dict.fromkeys(" ".join(run) for run in runs if not vocab.allows(_pieces(run))))
    reasons = ((UNKNOWN_NAME,) if names else ()) + ((UNKNOWN_RELATION,) if unknown else ())
    return Closure(reasons=reasons, names=names, relations=tuple(unknown))


def refusal_counts(found: Closure, vocab: Vocabulary, words: RelationWords) -> str:
    """What a log line may say of a refusal: how many names, and WHICH relations, those of the caller's table
    by their code and the others by how many they are. A term the model wrote is never spelled."""
    def told(relations: "Iterable[str]") -> "tuple[str, int]":
        known = sorted({r for r in relations if r in words.phrases})
        return ",".join(known) or "-", len({r for r in relations if r not in words.phrases})
    claimed, other = told(found.relations)
    present, present_other = told(vocab.relations)
    return (f"names={len(found.names)} relations={len(found.relations)} claimed={claimed} "
            f"claimed_other={other} present={present} present_other={present_other}")


# ── the answer of the model ──────────────────────────────────────────────────────────────

#: The keys of :func:`prompt_data`, and of a row of the graph in JSON. A paragraph has none of them.
_DATA_KEYS = ("fact", "certain", "relation", "count", "edges", "other", "other_type", "confidence")
_DATA_KEY = re.compile(r'"(?:' + "|".join(_DATA_KEYS) + r')"\s*:')


def data_echo(text: str) -> bool:
    """Does the answer carry the data back, as JSON, instead of telling it? The closure cannot say: every name
    of an echo is in the alphabet, because it was copied from it."""
    return _DATA_KEY.search(text) is not None


@dataclass(frozen=True)
class Paragraph:
    """A paragraph that may be shown, or why there is none: ``reason`` and, in counts, ``detail``."""

    text: str = field(default="", repr=False)
    flags: "tuple[str, ...]" = ()
    reason: str = ""
    detail: str = ""


def read_paragraph(answer: str, vocab: Vocabulary, words: RelationWords, find_pii: FindPii, *, max_chars: int,
                   cut_long_text: bool = False) -> Paragraph:
    """The answer of a model as a paragraph, or the reason it is not one. In this order: no longer than an
    answer may be, no thinking, not the data sent back, out of its JSON envelope and the same two again, not
    empty, no longer than ``max_chars``, with no address, link or tag, inside the alphabet, and with no personal
    data. The last two are asked about the text as it will be read, with the capital of each sentence back in
    its place."""
    if len(answer) > reply.MAX_REPLY_CHARS:
        return Paragraph(reason=TOO_LONG)
    text, thought = reply.strip_thinking(answer)
    if reply.unfinished_thinking(text):
        return Paragraph(reason=NOT_READABLE)
    if data_echo(text):                           # before the envelope: {"fact": "…"} looks like one
        return Paragraph(reason=NOT_PROSE)
    inside = _only_text(reply.json_object(text)) if text.startswith("{") else None
    if inside is not None:                        # what was escaped in the JSON can be read only now
        text, hidden = reply.strip_thinking(inside)
        thought = thought or hidden
        if reply.unfinished_thinking(text):
            return Paragraph(reason=NOT_READABLE)
        if data_echo(text):
            return Paragraph(reason=NOT_PROSE)
    text = " ".join(text.split())
    if not text:
        return Paragraph(reason=EMPTY)
    if text[0] in "{[" or "```" in text:          # JSON, or a block of it: nobody reads that as a paragraph
        return Paragraph(reason=NOT_PROSE)
    if len(text) > max_chars:
        if cut_long_text is not True:
            return Paragraph(reason=TOO_LONG)
        text = cut_at_a_word(text, max_chars)
    if reply.live_marks(text):
        return Paragraph(reason=NOT_PROSE)
    text = restore_sentence_case(text)
    found = closure(text, vocab, words)
    if not found.ok:
        return Paragraph(reason=found.reasons[0], detail=refusal_counts(found, vocab, words))
    if refused := personal_refusal(text, find_pii):
        return Paragraph(reason=refused, detail="pii=1" if refused == FLAGGED else "")
    flags = (("cot_stripped",) if thought else ()) + (("json_unwrapped",) if inside is not None else ())
    return Paragraph(text=text, flags=flags)


def personal_refusal(text: str, find_pii: FindPii) -> str:
    """Why this text is shown to nobody: it holds personal data, or nobody could check it. ``""`` is neither."""
    personal = personal_data(text, find_pii)
    return PII_UNREADABLE if personal is None else FLAGGED if personal else ""


def _only_text(found: "Optional[Mapping[str, Any]]") -> "Optional[str]":
    """The text of an object that holds one key and one text. Of two keys, which one is the paragraph would be a
    guess, and a wrong guess shows somebody the wrong text."""
    value = next(iter(found.values())) if found is not None and len(found) == 1 else None
    return value if isinstance(value, str) else None


def cut_at_a_word(text: str, most: int) -> str:
    """The start of ``text`` in ``most`` characters, cut at a space: half of a figure is another figure."""
    if len(text) <= most:
        return text
    head = text[:most]
    at = head.rfind(" ")
    return (head[:at] if at > 0 else head).rstrip()
