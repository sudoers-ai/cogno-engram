"""cogno_engram.cards: cards that point at each other, each link with its proof.

Memories hold what one person said, the graph what is related to what, and documents what somebody wrote to
be read. None of them keeps where a THING comes from: which notice replaced which, or the message that told
us a fact. In the graph a node is known by its label, so two notices called «Summer times» would be merged.

Here a thing has a key, dated states, and links to other cards, which exist only with a proof. Every refusal,
who may read, the order and the cut are written once, in :class:`CardStoreBase`, the body of every store. No
model and no log line. ``docs/CARDS.md`` is the contract."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Generic, Optional, TypeVar, Union

from cogno_engram.documents import owner_in_subtree
from cogno_engram.relations import RelationType

#: Why a card was refused. A closed list, and all that the exception says.
REASONS = ("other_realm", "scope_moved", "unknown_kind", "unknown_field", "unknown_relation",
           "unknown_author", "wrong_kinds", "wrong_proof", "guessed", "itself", "bad_ref", "bad_value",
           "bad_moment")
#: How a field is known: somebody said it, code worked it out from what is there, or somebody guessed it.
ORIGINS = ("stated", "derived", "predicted")
#: Where a walk goes. ``back`` is where the pointer goes, from the new card to the old one.
DIRECTIONS = ("both", "back", "forward")
#: The most rows that one statement of a read looks at.
READ_ROWS = 1000
#: The most keys that ``keys`` gives: a key is small, and no state is read to give it.
KEY_ROWS = 10_000

T = TypeVar("T")
Value = Union[None, bool, int, float, str, Sequence[str]]
MayRead = Callable[["CardKey"], bool]
#: ``async (key) -> bool``: was what the card ``key`` stands for erased since this work began? See :func:`was_erased`.
Erased = Callable[["CardKey"], Awaitable[bool]]
Said = tuple[str, str, str, datetime]          #: of a link: its proof, the id of the proof, its author, its moment

_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,127}")
#: What no store can hold on one line: a control character, half of a surrogate pair, a break of a line.
BREAKS = ("Cc", "Cs", "Zl", "Zp")
_FIRST, _LAST = (datetime(year, 1, 1, tzinfo=timezone.utc) for year in (2, 9999))


class CardRefused(ValueError):
    """Nothing was written. ``reason`` is one of :data:`REASONS`, and the message is that word alone: never
    the value, the id or the scope that was refused."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def must(good: bool, reason: str) -> None:
    if not good:
        raise CardRefused(reason)


def _text(value: object, most: int) -> bool:
    """Whether ``value`` is a text of at most ``most`` characters, with none of :data:`BREAKS`."""
    return isinstance(value, str) and len(value) <= most and not any(
        unicodedata.category(char) in BREAKS for char in value)


def _words(raw: "Iterable[str]") -> "tuple[str, ...]":
    """One closed list. A bare string is refused: it would be read as the list of its letters."""
    words = () if isinstance(raw, str) else tuple(dict.fromkeys(raw))
    if isinstance(raw, str) or not all(_text(word, 64) and word.strip() for word in words):
        raise ValueError("a closed list holds words of 1 to 64 characters, and is not one string")
    return words


def _place(value: str, what: str = "scope") -> str:
    """A realm, a scope or a prefix. A blank one is refused: it would stand for everybody's."""
    if not _text(value, 512) or not value.strip():        # a longer one fits no index of Postgres
        raise ValueError(f"{what} must be a text of 1 to 512 characters on one line, and not blank")
    return value


def _ref(value: str) -> str:
    must(isinstance(value, str) and _REF.fullmatch(value) is not None, "bad_ref")
    return value


def _moment(at: datetime) -> datetime:
    """``at`` in UTC. With no zone it would be another instant for each reader. The first and the last year
    there are, which not every zone can show, are how some write «never»: leave the field out instead."""
    must(isinstance(at, datetime) and at.utcoffset() is not None and _FIRST <= at < _LAST, "bad_moment")
    return at.astimezone(timezone.utc)


def _bounded(value: int, most: int, what: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= most:
        raise ValueError(f"{what} must be a whole number from 1 to {most}")


# ── the words ────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CardKey:
    """What a card is known by. ``scope`` says whose it is, and an erasure goes by it. ``ref`` is the caller's
    own id of the thing. It takes no space, so neither a full name nor a sentence goes in as one."""
    scope: str
    kind: str
    ref: str

    def __post_init__(self) -> None:
        _place(self.scope)
        must(_text(self.kind, 64), "unknown_kind")
        _ref(self.ref)


@dataclass(frozen=True)
class CardField:
    """One thing a state says, how it is known (:data:`ORIGINS`) and who wrote it. The value may be ``None``, a
    bool, a number (neither ``nan`` nor ``inf``), a text on one line (600 characters), or a list of such texts
    (200 of them, 120 characters each). A whole number is kept as an ``int`` and a list as a ``tuple``, so every
    store gives back the same. When nobody knows it, leave the field out."""
    value: Value = field(repr=False)           # what a person wrote goes into no log by way of a repr
    origin: str
    by: str

    def __post_init__(self) -> None:
        value: Any = self.value
        if isinstance(value, (list, tuple)):
            value = tuple(value)
            good = len(value) <= 200 and all(_text(item, 120) for item in value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            good = abs(value) <= sys.float_info.max          # NaN is not, nor an int no float can hold
            value = int(value) if good and value == int(value) else value
        else:
            good = value is None or isinstance(value, bool) or _text(value, 600)
        must(good and self.origin in ORIGINS, "bad_value")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True)
class CardState:
    """The ``n``-th state of a card, from 1. ``at`` is the moment it is ABOUT, and ``recorded_at`` the one it
    was written. The fields come in the order of their names, whatever the order a store keeps them in."""
    n: int
    fields: "Mapping[str, CardField]"
    at: datetime
    recorded_at: datetime

    def __post_init__(self) -> None:
        must(isinstance(self.fields, Mapping) and len(self.fields) > 0
             and all(isinstance(one, CardField) for one in self.fields.values()), "bad_value")
        object.__setattr__(self, "fields", MappingProxyType(
            dict(sorted(self.fields.items(), key=lambda one: str(one[0])))))
        object.__setattr__(self, "at", _moment(self.at))
        object.__setattr__(self, "recorded_at", _moment(self.recorded_at))

    def text(self) -> str:
        """The fields as ONE text. Two states say the same when theirs are equal: the moment is not in it."""
        return json.dumps({name: {"value": one.value, "origin": one.origin, "by": one.by}
                           for name, one in self.fields.items()}, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class Card:
    """A card in its last state, or with ``None`` when nothing was ever said of it: it is one end of a link."""
    key: CardKey
    state: Optional[CardState] = None


@dataclass(frozen=True)
class LinkedCard:
    """One link that a walk found: the card it led to, and the key that card was reached from."""
    card: Card
    reached_from: CardKey
    relation: str
    direction: str                             #: ``back`` or ``forward``
    depth: int
    proof: str
    proof_ref: str
    by: str
    at: datetime


@dataclass(frozen=True)
class Found(Generic[T]):
    """What a read gives. ``truncated`` is ``True`` when there was more: past ``limit``, or past the
    :data:`READ_ROWS` rows that a statement looks at. Whoever shows the items should show that too."""
    items: "tuple[T, ...]"
    truncated: bool


@dataclass(frozen=True)
class CardRelation(RelationType):
    """One relation of the closed list: the kinds of the NEW card (``sources``), the kinds of the old one it
    points at (``targets``), and what may prove it (``proofs``)."""
    proofs: "Collection[str]"


@dataclass(frozen=True)
class CardVocabulary:
    """The closed lists of one caller: every kind with the names of its fields, the relations, the authors,
    and in ``guesses`` the authors whose word is only a guess. There is no default one, and a mistake in them
    is a ``ValueError`` here, before there is a store."""
    fields: "Mapping[str, Collection[str]]"
    relations: "Collection[CardRelation]"
    authors: "Collection[str]"
    guesses: "Collection[str]" = ()

    def __post_init__(self) -> None:
        kinds = {kind: _words(names) for kind, names in self.fields.items()}
        authors, guesses = _words(self.authors), _words(self.guesses)
        relations = tuple(CardRelation(one.name, _words(one.sources), _words(one.targets), _words(one.proofs))
                          for one in self.relations)
        if not _words(kinds) or not set(guesses) <= set(authors):
            raise ValueError("a vocabulary has a kind at least, and whoever guesses is one of its authors")
        if len(_words(one.name for one in relations)) < len(relations) or not all(
                one.proofs and {*one.sources, *one.targets} <= kinds.keys() for one in relations):
            raise ValueError("a relation is there twice, or nothing proves it, or it joins an unlisted kind")
        for name, value in (("fields", MappingProxyType(kinds)), ("relations", relations),
                            ("authors", authors), ("guesses", guesses)):
            object.__setattr__(self, name, value)


# ── the body of every store ─────────────────────────────────────────────────────────────────

def _in_realm(realm: str, keys: "Iterable[CardKey]") -> "list[CardKey]":
    """THE WALL: ``keys``, if each scope is ``realm`` or under it: «acme» and «acme/…», and not «acme-2»."""
    _place(realm, "realm")
    keys = list(keys)
    for key in keys:
        if not isinstance(key, CardKey):
            raise TypeError("a card is named by a CardKey")
        must(owner_in_subtree(key.scope, realm), "other_realm")
    return keys


def _asking(may_read: MayRead) -> MayRead:
    """``may_read``, never asked twice about one card. Only ``True`` lets one be read. An answer that is not a
    bool is refused: a text, a 1 or the promise of an ``async`` function would all pass for a yes."""
    if not callable(may_read):
        raise TypeError("may_read must be a function that takes a CardKey")

    @lru_cache(maxsize=None)
    def asked(key: CardKey) -> bool:
        answer = may_read(key)
        if not isinstance(answer, bool):
            raise TypeError(f"may_read must answer True or False, not {type(answer).__name__}")
        return answer

    return asked


async def was_erased(erased: Erased, key: CardKey) -> bool:
    """What ``erased`` says of ``key``, for whoever writes a card long after the work began. An answer that is not a
    bool is refused, as in ``may_read``: nobody is known to be here because a question came back with nothing."""
    answer = await erased(key)
    if not isinstance(answer, bool):
        raise TypeError(f"erased must answer True or False, not {type(answer).__name__}")
    return answer


def _first(items: "Sequence[T]", limit: int, more: bool = False) -> "Found[T]":
    return Found(tuple(items[:limit]), more or len(items) > limit)


def keeping(state: CardState, last: "Optional[CardState]", names: "Collection[str]") -> CardState:
    """``state``, and in it the fields of ``names`` that ``last`` says, as ``last`` says them."""
    stay = {name: one for name, one in last.fields.items() if name in names} if last is not None else {}
    return replace(state, fields={**state.fields, **stay})


def joined(state: CardState, other: "Optional[CardState]") -> CardState:
    """``state``, and with it the fields that only ``other`` says."""
    return state if other is None else replace(state, fields={**other.fields, **state.fields})


class CardStoreBase:
    """What every store does alike: an input that one refuses is refused by all, with the same word, and with
    nothing written. :class:`cogno_engram.ports.CardStore` says what each call is for. A store writes the ten
    below: they are given only what passed here, and never decide who may read."""

    vocabulary: CardVocabulary
    _put: "Callable[[str, CardKey, CardState, tuple[str, ...]], Awaitable[int]]"
    _link: "Callable[[str, CardKey, str, CardKey, Said], Awaitable[bool]]"
    _rename: "Callable[[str, CardKey, CardKey], Awaitable[bool]]"
    _remove: "Callable[[str, list[CardKey]], Awaitable[int]]"
    _purge: "Callable[[str], Awaitable[int]]"
    _cards: "Callable[[str, str, str], Awaitable[list[Card]]]"
    _keys: "Callable[[str, str, str], Awaitable[list[CardKey]]]"
    _last: "Callable[[str, list[CardKey]], Awaitable[list[Card]]]"
    _states: "Callable[[str, CardKey, int], Awaitable[list[CardState]]]"
    _level: "Callable[[str, list[CardKey], list[str], tuple[str, ...], int], Awaitable[list[LinkedCard]]]"

    def _known(self, realm: str, keys: "Iterable[CardKey]") -> "list[CardKey]":
        keys = _in_realm(realm, keys)
        must(all(key.kind in self.vocabulary.fields for key in keys), "unknown_kind")
        return keys

    def _under(self, realm: str, kind: str, scope: Optional[str]) -> str:
        """Where a read of one kind looks: in the realm, or in the ``scope`` of it that was asked for."""
        under = _place(realm, "realm") if scope is None else _place(scope)
        must(owner_in_subtree(under, _place(realm, "realm")), "other_realm")
        must(kind in tuple(self.vocabulary.fields), "unknown_kind")
        return under

    async def put(self, realm: str, key: CardKey, fields: "Mapping[str, CardField]", *, at: datetime,
                  keep: "Iterable[str]" = ()) -> int:
        self._known(realm, (key,))
        state, words = CardState(0, fields, at, at), self.vocabulary
        for name, one in state.fields.items():
            must(name in words.fields[key.kind], "unknown_field")
            must(one.by in words.authors, "unknown_author")
            must((one.by in words.guesses) == (one.origin == "predicted"), "guessed")
        stay = _words(keep)
        must(set(stay) <= set(words.fields[key.kind]), "unknown_field")
        return await self._put(realm, key, state, stay)

    async def link(self, realm: str, source: CardKey, relation: str, target: CardKey, *, proof: str,
                   proof_ref: str, by: str, at: datetime) -> bool:
        self._known(realm, (source, target))
        words = self.vocabulary
        rule = next((one for one in words.relations if one.name == relation), None)
        if rule is None:
            raise CardRefused("unknown_relation")
        must(source.kind in rule.sources and target.kind in rule.targets, "wrong_kinds")
        must((source.kind, source.ref) != (target.kind, target.ref), "itself")
        must(by in words.authors, "unknown_author")
        must(by not in words.guesses, "guessed")
        must(proof in rule.proofs, "wrong_proof")
        return await self._link(realm, source, relation, target, (proof, _ref(proof_ref), by, _moment(at)))

    async def rename(self, realm: str, old: CardKey, new: CardKey) -> bool:
        self._known(realm, (old, new))
        must(old.kind == new.kind, "wrong_kinds")
        must(old.ref != new.ref, "itself")
        must(old.scope == new.scope, "scope_moved")
        return await self._rename(realm, old, new)

    async def remove(self, realm: str, keys: "Iterable[CardKey]") -> int:
        return await self._remove(realm, _in_realm(realm, keys))

    async def purge_subtree(self, prefix: str) -> int:
        return await self._purge(_place(prefix, "prefix"))

    async def cards(self, realm: str, kind: str, *, may_read: MayRead, scope: Optional[str] = None,
                    limit: int = 100) -> "Found[Card]":
        under = self._under(realm, kind, scope)
        _bounded(limit, 100, "limit")
        asked = _asking(may_read)
        # Not a bare key: to whoever may read it, and not the card that points at it, it tells that there is one.
        rows = [(card.state.at, card) for card in await self._cards(realm, kind, under) if card.state]
        rows.sort(key=lambda row: row[1].key.ref)
        rows.sort(key=lambda row: row[0], reverse=True)
        return _first([card for _, card in rows[:READ_ROWS] if asked(card.key)], limit, len(rows) > READ_ROWS)

    async def keys(self, realm: str, kind: str, *, may_read: MayRead,
                   scope: Optional[str] = None) -> "Found[CardKey]":
        under, asked = self._under(realm, kind, scope), _asking(may_read)
        rows = sorted(await self._keys(realm, kind, under), key=lambda key: key.ref)
        return Found(tuple(key for key in rows[:KEY_ROWS] if asked(key)), len(rows) > KEY_ROWS)

    async def last(self, realm: str, keys: "Iterable[CardKey]", *, may_read: MayRead) -> "Found[Card]":
        near = list(dict.fromkeys(self._known(realm, keys)))
        _bounded(len(near), READ_ROWS, "the number of keys")
        asked = _asking(may_read)
        near = [key for key in near if asked(key)]
        said = {card.key: card for card in await self._last(realm, near)} if near else {}
        return Found(tuple(said[key] for key in near if key in said), False)

    async def history(self, realm: str, key: CardKey, *, may_read: MayRead,
                      limit: int = 20) -> "Found[CardState]":
        self._known(realm, (key,))
        _bounded(limit, 100, "limit")
        return _first(await self._states(realm, key, limit + 1) if _asking(may_read)(key) else [], limit)

    async def linked(self, realm: str, starts: "Iterable[CardKey]", *, may_read: MayRead,
                     relations: "Optional[Iterable[str]]" = None, direction: str = "both", depth: int = 1,
                     limit: int = 20) -> "Found[LinkedCard]":
        near = list(dict.fromkeys(self._known(realm, starts)))
        listed = [one.name for one in self.vocabulary.relations]
        names = listed if relations is None else list(relations)
        must(all(name in listed for name in names), "unknown_relation")
        _bounded(len(near), 100, "the number of starts")
        _bounded(depth, 20, "depth")
        _bounded(limit, 100, "limit")
        if direction not in DIRECTIONS:
            raise ValueError("direction must be both, back or forward")
        ways, asked = DIRECTIONS[1:] if direction == "both" else (direction,), _asking(may_read)
        near = [key for key in near if asked(key)]
        walked, seen, more = set(near), set(), False
        found: "list[LinkedCard]" = []
        for step in range(1, depth + 1):
            if not near or len(found) > limit:
                break
            rows = await self._level(realm, near, names, ways, step)
            rows.sort(key=lambda row: (row.card.key.kind, row.card.key.ref, row.relation, row.direction,
                                       row.reached_from.kind, row.reached_from.ref))
            rows.sort(key=lambda row: row.at, reverse=True)
            more, near = more or len(rows) > READ_ROWS, []
            for row in rows[:READ_ROWS]:
                far, ends = row.card.key, (row.reached_from, row.card.key)
                link = (row.relation, ends if row.direction == "back" else ends[::-1])
                if link in seen or not asked(far):
                    continue
                seen.add(link)
                found.append(row)
                if far not in walked:          # reached by two links, a card is given twice and walked once
                    walked.add(far)
                    near.append(far)
        return _first(found, limit, more)


async def cards_probe(store: Any) -> None:
    """Send EVERY read of a card store, about an empty realm: a table or a column that was never created fails
    whatever rows there are. It writes nothing, and raises what the store raised."""
    realm, kind = "__cards_probe__", next(iter(store.vocabulary.fields))
    key = CardKey(realm, kind, "probe")
    await store.cards(realm, kind, may_read=lambda _: True, limit=1)
    await store.keys(realm, kind, may_read=lambda _: True)
    await store.last(realm, [key], may_read=lambda _: True)
    await store.history(realm, key, may_read=lambda _: True, limit=1)
    await store.linked(realm, [key], may_read=lambda _: True, limit=1)
