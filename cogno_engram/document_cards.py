"""cogno_engram.document_cards: the card of ONE version of a document, and finding a document by its card.

A search of the text answers with passages. It does not say what took the place of what, or whom a document
names, and a question that only gives a document its name is about none of its passages.

Here every version that came into use has a card (:mod:`cogno_engram.cards`): what the document store knows of
it, what the caller says of it, a link to the version it took the place of, and one to each person it names.
:func:`describe` makes the card, :func:`write` keeps it, and :func:`find` finds the last version by its words.
A version is for whoever may read the document now AND could read it then (:func:`could_read`).

Who is asking, whose name is written and what a model guessed are the caller's to know. Here there is no
model, no clock, no call to the document store and no log line. ``docs/DOCUMENT_CARDS.md`` is the contract."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Optional, Union

from cogno_engram import lexical
from cogno_engram.adapters.in_memory import InMemoryCardStore
from cogno_engram.cards import (BREAKS, READ_ROWS, Card, CardField, CardKey, CardRelation, CardState,
                                CardVocabulary, Erased, Found, LinkedCard, MayRead, Value, _asking, _bounded,
                                _moment, must, was_erased)
from cogno_engram.documents import KbDocument, KbPublishedText, KbVersion, profile_can_read, sanitize_profiles
from cogno_engram.ports import CardStore

DOCUMENT, PERSON = "document", "person"
TITLE, MEDIA_TYPE, PROFILES, SENT_AT, IN_USE_AT = "title", "media_type", "profiles", "sent_at", "in_use_at"
#: What the document store knows of a version: :func:`describe` says these five, and the caller the rest.
STORED = TITLE, MEDIA_TYPE, PROFILES, SENT_AT, IN_USE_AT
#: The day the document itself declares, and three fields to find it by.
DOCUMENT_DATE, DOCUMENT_TYPE, SUMMARY, ALIASES = "document_date", "document_type", "summary", "aliases"
REPLACES, CITES = "replaces", "cites"
#: What proves a link: the store gave the next number, somebody answered so, a full name is written.
NEW_VERSION, ANSWER, FULL_NAME = "new_version", "answer", "full_name"
CODE, SENDER, MODEL = "code", "sender", "model"

#: The words of these cards, for a store that keeps no others. A caller with more words makes a vocabulary of
#: its own out of ``VOCABULARY.fields``, ``.relations`` and ``.authors``. A person is a key and has no field.
VOCABULARY = CardVocabulary(
    fields={DOCUMENT: (*STORED, DOCUMENT_DATE, DOCUMENT_TYPE, SUMMARY, ALIASES), PERSON: ()},
    relations=(CardRelation(REPLACES, (DOCUMENT,), (DOCUMENT,), (NEW_VERSION, ANSWER)),
               CardRelation(CITES, (DOCUMENT,), (PERSON,), (FULL_NAME,))),
    authors=(CODE, SENDER, MODEL), guesses=(MODEL,))

#: What :func:`find` says of its answer: one document is ahead of all the others, another one is named as well as
#: the first, none has enough of the words, or there was more than one read looks at.
VERDICTS = ONE, TIED, NONE, CUT = "one", "tied", "none", "cut"

_NUMBER = re.compile(r"[1-9][0-9]*")
_DAY = re.compile(r"[0-9]{4}(-[0-9]{2}){0,2}")
_STARTS = 100                                  # the most cards that one walk may begin at


# ── the key ─────────────────────────────────────────────────────────────────────────────────

def scope_of(owner: str, document: str) -> str:
    """Whose the cards of a document are: its own, under its ``owner``. The erasure of the document takes them
    all with ``purge_subtree(scope_of(owner, document))``, and the one of its owner takes them too."""
    whole = CardKey(owner, DOCUMENT, document)          # what no key takes is refused here
    return f"{whole.scope}/{whole.ref}"


def version_key(owner: str, document: str, number: int) -> CardKey:
    """The key of the card of ONE version."""
    if not _is_number(number):
        raise ValueError("the number of a version is a whole number, from 1")
    return CardKey(scope_of(owner, document), DOCUMENT, f"{document}:{number}")


def document_of(key: CardKey) -> "Optional[tuple[str, int]]":
    """The document and the number of the version whose card ``key`` is, or ``None`` when it is of none."""
    document, _, number = key.ref.rpartition(":")
    mine = key.kind == DOCUMENT and document and document == key.scope.rpartition("/")[2]
    return (document, int(number)) if mine and _NUMBER.fullmatch(number) else None


# ── the card ────────────────────────────────────────────────────────────────────────────────

def one_line(text: str, most: int = 600) -> str:
    """``text`` as a field takes it: on one line, with at most ``most`` characters. A longer one ends with a
    whole word, and then «…»."""
    _bounded(most, 600, "most")
    line = " ".join("".join(" " if unicodedata.category(char) in BREAKS else char for char in text).split())
    if len(line) <= most:
        return line
    return (line[:most].rpartition(" ")[0] or line[:most - 1]) + "…"


def _is_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_day(value: object) -> bool:
    """A year, a month or a day that there is: ``2031``, ``2031-03`` or ``2031-03-01``. The first and the last
    year are not: they are how some write «never»."""
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        return False
    try:
        return 1 < date.fromisoformat(value + "-01-01"[len(value) - 4:]).year < 9999
    except ValueError:
        return False


def _says(one: CardField) -> bool:
    """Whether a field says something. ``None``, a blank text and an empty list are how nobody knows."""
    must(isinstance(one, CardField), "bad_value")
    if isinstance(one.value, tuple):
        return any(item.strip() for item in one.value)
    return bool(one.value.strip()) if isinstance(one.value, str) else one.value is not None


@dataclass(frozen=True)
class DocumentVersion:
    """What a document store knows of ONE version while it is in use. :meth:`of` takes it from there.

    ``profiles`` are the labels that may read the document, and with none of them it is open to nobody.
    ``sent_at`` is when the file was sent, and ``in_use_at`` when the version came into use. ``previous`` is
    the number it took the place of. ``reindex_of`` is the number that the same file had before it was indexed
    again: that is no other version, so the card moves. ``None`` is what nobody knows: a moment is then never
    today, and the labels are never everybody's."""
    owner: str
    document: str
    number: int
    title: str = field(repr=False)
    media_type: str
    profiles: "Optional[tuple[str, ...]]" = None
    sent_at: Optional[datetime] = None
    in_use_at: Optional[datetime] = None
    previous: Optional[int] = None
    reindex_of: Optional[int] = None

    def __post_init__(self) -> None:
        version_key(self.owner, self.document, self.number)              # what makes no key is refused here
        above = self.number
        for one in (self.reindex_of, self.previous):
            if one is None:
                continue
            if not _is_number(one) or one >= above:
                raise ValueError("a version comes after the one before it, and after the number it had")
            above = one
        if self.profiles is not None:
            object.__setattr__(self, "profiles", sanitize_profiles(self.profiles))
        if self.sent_at is None and self.in_use_at is None:
            raise ValueError("a card is about a moment: say when the version was sent, or came into use")
        for name in (SENT_AT, IN_USE_AT):
            at = getattr(self, name)
            object.__setattr__(self, name, None if at is None else _moment(at))

    @property
    def scope(self) -> str:
        return scope_of(self.owner, self.document)

    @property
    def key(self) -> CardKey:
        return version_key(self.owner, self.document, self.number)

    @classmethod
    def of(cls, document: KbDocument, text: "Optional[KbPublishedText]" = None, *,
           before: "Optional[KbVersion]" = None, owner: "Optional[str]" = None) -> "DocumentVersion":
        """The version in use of ``document``. ``text`` is what ``read_version`` gave for it, in a store that
        keeps old versions: from there comes the number of the one behind it.

        ``before`` is the version that was in use right before this one came. When the file is the same and
        the store kept no such version, the document was indexed again: this is that version under another
        number, with the moments it had. Otherwise this took its place. ``owner`` is whose the cards are, when
        they are not of the owner of the document."""
        now = document.active
        if now is None:
            raise ValueError("the document has no version in use")
        if text is not None and (text.document_id, text.version) != (document.id, now.version):
            raise ValueError("the text is not of the version in use")
        first, again, previous = now, None, None if text is None else text.previous
        if before is not None and before.version != now.version:
            if before.sha256 == now.sha256 and (previous or 0) < before.version:
                first, again = before, before.version
            elif previous is None:
                previous = before.version
        return cls(document.owner_key if owner is None else owner, document.id, now.version, document.title,
                   document.media_type, document.profiles, sent_at=first.created_at,
                   in_use_at=first.finished_at, previous=previous, reindex_of=again)


@dataclass(frozen=True)
class Cited:
    """A person whose full name is written in a version: the key that the caller has for her, and the id of
    the passage where it is. Without that id nobody is cited, and a name that two people have is neither's."""
    person: CardKey
    proof_ref: str
    proof: str = FULL_NAME


@dataclass(frozen=True)
class CardLink:
    """One link that starts at the card, in the words of ``CardStore.link``."""
    relation: str
    target: CardKey
    proof: str
    proof_ref: str


@dataclass(frozen=True)
class DocumentCard:
    """The card of one version, before it is written. ``at`` is the moment that it and its links are about."""
    key: CardKey
    fields: "Mapping[str, CardField]"
    at: datetime
    links: "tuple[CardLink, ...]"


def describe(version: DocumentVersion, *, said: "Optional[Mapping[str, Optional[CardField]]]" = None,
             cites: "Iterable[Cited]" = (), by: str = CODE) -> DocumentCard:
    """The card of ``version``: what the document store knows, ``derived`` and written ``by`` the caller's
    code, and what the caller ``said``. What says nothing is left out, and ``document_date`` has to be a day,
    a month or a year."""
    said = said or {}
    if not set(said).isdisjoint(STORED):
        raise ValueError("the title, the media type, the labels and the two moments are the document store's")
    moments = ((SENT_AT, version.sent_at), (IN_USE_AT, version.in_use_at))
    known: "dict[str, Value]" = {
        TITLE: one_line(version.title), MEDIA_TYPE: one_line(version.media_type), PROFILES: version.profiles,
        **{name: at.isoformat() for name, at in moments if at is not None}}
    fields = {name: CardField(value, "derived", by) for name, value in known.items() if value}
    fields.update({name: one for name, one in said.items() if one is not None and _says(one)})
    must(DOCUMENT_DATE not in fields or _is_day(fields[DOCUMENT_DATE].value), "bad_value")
    links = []
    if version.previous is not None:
        old = version_key(version.owner, version.document, version.previous)
        links.append(CardLink(REPLACES, old, NEW_VERSION, old.ref))
    people: "dict[CardKey, Cited]" = {}
    for one in cites:
        people.setdefault(one.person, one)
    links += [CardLink(CITES, one.person, one.proof, one.proof_ref) for one in people.values()]
    at = version.in_use_at or version.sent_at
    assert at is not None
    return DocumentCard(version.key, fields, at, tuple(links))


# ── writing it ──────────────────────────────────────────────────────────────────────────────

async def _tell(store: CardStore, realm: str, card: DocumentCard, keep: "Sequence[str]", by: str) -> int:
    number = await store.put(realm, card.key, card.fields, at=card.at, keep=keep)
    for link in card.links:
        await store.link(realm, card.key, link.relation, link.target, proof=link.proof,
                         proof_ref=link.proof_ref, by=by, at=card.at)
    return number


async def write(store: CardStore, realm: str, version: DocumentVersion, *, erased: Erased,
                said: "Optional[Mapping[str, Optional[CardField]]]" = None, cites: "Iterable[Cited]" = (),
                by: str = CODE) -> "Optional[int]":
    """Write the card of ``version`` with its links, and answer with the number of its last state.

    The same call is for a new version, for one that was indexed again and for a change of the labels, and to
    repeat it writes nothing more. A field that ``said`` does not name stays as it was, and one named with
    ``None`` goes out. The two moments stay as they were first written, and so does a link.

    ``erased`` is asked about this version, about the one before it and about each person, before the writing
    and after it, and nothing is left of whatever is gone. The answer is ``None`` when that is this version.
    When it raises, or gives no answer (:func:`cogno_engram.cards.was_erased`), so does this call: nothing is
    written if that was before the writing, and after it a card that was not there before goes out again, as long
    as the store answers; a link that another call made to its key stays. The same call is to be made again.

    What a store refuses is refused before anything is written, but for ``scope_moved``, which only that store
    can tell."""
    async def gone(*others: CardKey) -> "set[CardKey]":
        """Which cards, this one and those it points at, are of something that was erased by now. They go."""
        lost: "list[CardKey]" = []
        for key in (card.key, *(link.target for link in card.links), *others):
            if await was_erased(erased, key):
                lost += mine if key == card.key else [key]
        if lost:
            await store.remove(realm, lost)
        return set(lost)

    async def take_back() -> None:
        """The card goes when it is here by this call alone: it is new, or a purge took what there was of it. Nobody
        knows whether it may stay, and nobody erases a document twice. What others linked to its key stays."""
        there = [state for key in mine for state in (
            await store.history(realm, key, may_read=lambda _: True, limit=100)).items]
        if any(one.state in there for one in was):
            return
        told = {(one.relation, one.target) for one in card.links}
        tied = [one for one in (await store.linked(realm, mine, may_read=lambda _: True, limit=100)).items
                if one.direction == "forward" or (one.relation, one.card.key) not in told]
        await store.remove(realm, mine)
        for one in tied:                       # a key may be linked before it has a card, by the answer of a person too
            ends = (one.reached_from, one.card.key) if one.direction == "back" else (one.card.key, one.reached_from)
            await store.link(realm, ends[0], one.relation, ends[1], proof=one.proof, proof_ref=one.proof_ref,
                             by=one.by, at=one.at)
        if tied:                               # an erasure in the middle of this did not see them come back
            await gone(*(one.card.key for one in tied))

    card, said = describe(version, said=said, cites=cites, by=by), said or {}
    mine = [version_key(version.owner, version.document, number)           # under the number it had, as well
            for number in (version.number, version.reindex_of) if number is not None]
    now = (TITLE, MEDIA_TYPE) if version.profiles is None else (TITLE, MEDIA_TYPE, PROFILES)
    listed = store.vocabulary.fields.get(DOCUMENT, ())
    keep = [name for name in listed if name not in (*now, *said)]
    # On paper first: what the words or the wall do not let through is refused with nothing written.
    await _tell(InMemoryCardStore(store.vocabulary), realm, card, keep, by)
    must(set(said) <= set(listed), "unknown_field")
    lost = await gone()
    if card.key in lost:
        return None
    card = replace(card, links=tuple(link for link in card.links if link.target not in lost))
    was = (await store.last(realm, mine, may_read=lambda _: True)).items
    try:
        for old in mine[1:]:
            await store.rename(realm, old, card.key)
        number = await _tell(store, realm, card, keep, by)
        # Once more: an erasure in the middle of this did not see what was written after it.
        return None if card.key in await gone() else number
    except BaseException:                      # one that failed, or was cut short, may have written all the same
        with suppress(Exception):
            await take_back()
        raise


# ── finding it ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FoundDocument:
    """A document in its last version, and how well its card answers: ``score`` is the share of the words of
    the question that the card has, and ``named`` the share that its title, aliases and type have.
    ``previous`` is the version it took the place of, when :func:`find` was asked to compare."""
    card: Card
    score: float
    named: float
    previous: Optional[LinkedCard] = None


@dataclass(frozen=True)
class FoundDocuments(Found[FoundDocument]):
    """The documents, the best first, and one of :data:`VERDICTS`. When the cards do not separate them, what
    is here is no answer yet: search the text."""
    verdict: str

    @property
    def separates(self) -> bool:
        return self.verdict == ONE


def could_read(state: "Optional[CardState]", profile: "Union[str, Iterable[str]]") -> bool:
    """Whether a version was open to ``profile``, a label of the reader or several, while it was in use.

    The document store knows only the labels of today. So when a document is opened to one more, what it used
    to say would be open to it as well, and this is what keeps that closed. ``state`` is the last one of the
    card: with no labels on it, the version was open to nobody, and labels that are not ``derived``, which a
    person said or a model guessed, open nothing. Whether the reader may read the document NOW is the other
    question, and the document store answers it (``may_read``)."""
    return _was_open(state, _labels(profile))


def _labels(profile: "Union[str, Iterable[str]]") -> "tuple[str, ...]":
    """The labels of a reader. As in the document store, a reader has one, and nothing stands for «any»."""
    labels = sanitize_profiles((profile,) if isinstance(profile, str) else tuple(profile))
    if not labels:
        raise ValueError("profile must be a label of the reader, or several: there is no wildcard reader")
    return labels


def _was_open(state: "Optional[CardState]", labels: "tuple[str, ...]") -> bool:
    then = None if state is None else state.fields.get(PROFILES)
    return then is not None and then.origin == "derived" and isinstance(then.value, tuple) and any(
        profile_can_read(label, then.value) for label in labels)


def _split(words: "Callable[[str], Iterable[str]]", text: str) -> "frozenset[str]":
    found = words(text)
    if isinstance(found, str):
        raise TypeError("words must answer with the words of a text, and not with a text")
    return frozenset(found)


def _state(card: Card) -> CardState:
    assert card.state is not None              # ``last`` gives no card that says nothing
    return card.state


def _written(card: Card, *names: str) -> str:
    """What the card says in these fields, each thing on a line of its own."""
    values = [one.value for name, one in _state(card).fields.items() if name in names]
    return "\n".join(str(item) for one in values for item in (one if isinstance(one, tuple) else (one,)))


def _since(card: Card) -> str:
    """When the version came into use, or else when it was sent. The day of the last state may be another one:
    that of an index made again, or of other labels. Both are in UTC, so the texts go in the order of time."""
    said = _state(card).fields
    return next((str(said[name].value) for name in (IN_USE_AT, SENT_AT) if name in said), "")


def _last_ones(keys: "Iterable[CardKey]") -> "list[CardKey]":
    """Of each document, the key with the highest number."""
    newest: "dict[str, tuple[int, CardKey]]" = {}
    for key in keys:
        one = document_of(key)
        if one is not None and one[1] > newest.get(key.scope, (0, key))[0]:
            newest[key.scope] = one[1], key
    return [key for _, key in newest.values()]


def _nearest(link: LinkedCard) -> "tuple[bool, int]":
    """Of what a version took the place of, the same document comes first, and the highest number of it."""
    about = document_of(link.card.key)
    return link.card.key.scope != link.reached_from.scope, -about[1] if about else 0


def _as_good(one: FoundDocument, first: FoundDocument) -> bool:
    """Whether ``first`` is not ahead of ``one``: as many of the words are in the names of ``one``, so only a word of
    a summary, which a model may have guessed, would choose between them. Or none is in a name, and they are alike."""
    return one.named >= first.named and (one.named > 0 or one.score == first.score)


def _ranked(cards: "Iterable[Card]", wordings: "Sequence[frozenset[str]]",
            words: "Callable[[str], Iterable[str]]") -> "list[FoundDocument]":
    """The cards that have any of the words: by the score, then by what the names have, then the newest.
    Those that are alike in all three stay in the order they came in, which is the one of their ``ref``."""
    rows = []
    for card in cards:
        names = _split(words, _written(card, TITLE, ALIASES, DOCUMENT_TYPE))
        score = lexical.relevance(names | _split(words, _written(card, SUMMARY)), wordings)
        if score > 0:
            rows.append(FoundDocument(card, score, lexical.relevance(names, wordings)))
    return sorted(rows, key=lambda one: (one.score, one.named, _since(one.card)), reverse=True)


async def find(store: CardStore, realm: str, question: "Union[str, Sequence[str]]", *, may_read: MayRead,
               profile: "Union[str, Iterable[str]]", compare: bool = False, scope: Optional[str] = None,
               words: "Callable[[str], Iterable[str]]" = lexical.terms,
               floor: float = lexical.RELEVANCE_FLOOR, limit: int = lexical.TOP_K) -> FoundDocuments:
    """The documents whose card has the words of ``question``, each in its LAST version. No model is asked.

    A version is for whoever passes two questions: ``may_read`` says whether she may read the document now,
    and ``profile``, a label of hers or several, whether she could read that version then
    (:func:`could_read`). What she may not see is left out first, so it changes neither the order nor the
    verdict.

    ``question`` may be several wordings of one: the best of them counts. ``words`` cuts a text into words,
    and it is what folds accents and capitals. A card with less than ``floor`` of the words is left out, and
    so is a document that another one took the place of. ``compare`` brings with each document the version
    before it."""
    _bounded(limit, _STARTS, "limit")
    if isinstance(floor, bool) or not 0 <= floor <= 1:
        raise ValueError("floor is a share, from 0 to 1")
    asked, labels = _asking(may_read), _labels(profile)
    wordings = [_split(words, one) for one in ([question] if isinstance(question, str) else question)]
    keys = await store.keys(realm, DOCUMENT, may_read=asked, scope=scope)
    near = _last_ones(keys.items)
    cards = (await store.last(realm, near[:READ_ROWS], may_read=asked)).items if near else ()
    ranked = _ranked([card for card in cards if _was_open(card.state, labels)], wordings, words)
    rows = [one for one in ranked if one.score >= floor]
    best = ranked[:_STARTS] if rows else []                # one below ``floor`` may have the name all the same
    later = await store.linked(realm, [one.card.key for one in best], may_read=asked, relations=[REPLACES],
                               direction="forward", limit=100) if best else Found((), False)
    # Of one document the number says which is the last, so only another one is asked about here. What this
    # reader does not see takes nobody's place, and neither does a bare key: it says nothing yet.
    replaced = {one.reached_from for one in later.items
                if _was_open(one.card.state, labels) and one.card.key.scope != one.reached_from.scope}
    stay = [one for one in best if one.card.key not in replaced]
    left = [one for one in stay if one.score >= floor]
    if keys.truncated or later.truncated or len(near) > READ_ROWS or (len(rows) > _STARTS and not left):
        verdict = CUT
    elif not left:
        verdict = NONE
    elif any(_as_good(one, left[0]) for one in (*stay[1:], *ranked[_STARTS:])):
        verdict = TIED                                     # nobody asked what took the place of the last ones
    else:
        verdict = ONE
    items, more = left[:limit], verdict == CUT or len(rows) > _STARTS or len(left) > limit
    if compare and items:
        back = await store.linked(realm, [one.card.key for one in items], may_read=asked,
                                  relations=[REPLACES], direction="back", limit=100)
        before: "dict[CardKey, LinkedCard]" = {}
        for link in sorted(back.items, key=_nearest):
            if _was_open(link.card.state, labels):
                before.setdefault(link.reached_from, link)
        items = [replace(one, previous=before.get(one.card.key)) for one in items]
        more = more or back.truncated
    return FoundDocuments(tuple(items), more, verdict)
