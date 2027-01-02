"""cogno_engram.origins: what was read to make each memory, and the last message known to have said it.

A memory has the day it was recorded, and not the messages it was made of. When the same sentence is said again
its row stays as it was, so what somebody said once looks like what they say every week. Here the card of a
memory points at the card of a message (:mod:`cogno_engram.cards`), and a memory that is said again gets one
link more. **The message is the last one that was read**: with one turn read, the memory came from it, and with
several it was said in one of them, so by then (:attr:`Said.exact`).

The cards have keys and no text, and nothing is written in the rows of the memories or of the turns. What
proves a link is which turns the code had read. The model that wrote the memory is never asked where it is
from. ``docs/ORIGINS.md`` is the contract, and says what a link does not know."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from cogno_engram.cards import (REASONS, CardKey, CardRefused, CardRelation, CardVocabulary, Erased,
                                LinkedCard, MayRead, was_erased)
from cogno_engram.hypnos import only_counts
from cogno_engram.ports import CardStore, MemoryStore
from cogno_engram.types import MemoryRecord, TurnRecord
from cogno_engram.write_loss import scope_digest

logger = logging.getLogger("cogno_engram.origins")

FACT, MESSAGE, DERIVED_FROM, CONSOLIDATION = "fact", "message", "derived_from", "consolidation"
#: What proves a link. The memory was made of this one turn; a pass read these turns; or a pass read them and
#: was also handed notes of what came before (a summary, or what is recorded), and may have copied from those.
PROOFS = THIS_TURN, READ_SET, READ_WITH_NOTES = "this_turn", "read_set", "read_with_notes"

#: The words of these cards, for a store that keeps no others. A caller with more of them makes a vocabulary of
#: its own out of ``VOCABULARY.fields``, ``.relations`` and ``.authors``. Both kinds are keys, with no field.
VOCABULARY = CardVocabulary(fields={FACT: (), MESSAGE: ()}, authors=(CONSOLIDATION,),
                            relations=(CardRelation(DERIVED_FROM, (FACT,), (MESSAGE,), PROOFS),))

#: What became of one memory: it was recorded now, and has its first link; it was there, was said again, and has
#: one link more; there was nothing to add; or it has no link and should have, which the log says.
OUTCOMES = ORIGIN, AGAIN, KNOWN, UNLINKED = "origin", "again", "known", "unlinked"

_READ = re.compile(r".+:([0-9]+)-([0-9]+):([0-9]+)")


class _NotLinked(Exception):
    """There is no link, and the message is why: one word of this module."""


def _why(exc: Exception) -> str:
    """What the log says of it: a word of this module, one of the card store, or the class of an error. What
    an error says of itself may quote a person."""
    if isinstance(exc, CardRefused) and exc.reason in REASONS:
        return exc.reason
    return str(exc) if isinstance(exc, _NotLinked) else type(exc).__name__


def _utc(at: Optional[datetime]) -> Optional[datetime]:
    """A time with no zone is UTC, as in the rest of the library."""
    return at.replace(tzinfo=timezone.utc) if at is not None and at.tzinfo is None else at


# ── the keys ────────────────────────────────────────────────────────────────────────────────

def fact_key(memory: MemoryRecord) -> CardKey:
    """The key of the card of ONE memory: whose it is, and its own id."""
    return CardKey(memory.scope, FACT, memory.id or "")


def message_key(scope: str, session_id: str, turn_n: int) -> CardKey:
    """The key of the card of ONE message. Two people may have a conversation of the same id, and one card is
    of one person, so the digest of the scope is in it too."""
    return CardKey(scope, MESSAGE, f"{session_id}:{turn_n}:{scope_digest(scope)}")


def message_of(key: CardKey) -> "Optional[tuple[str, int]]":
    """The session and the number of the turn whose card ``key`` is, or ``None`` when it is no such key."""
    session_id, number, digest = (["", ""] + key.ref.rsplit(":", 2))[-3:]
    mine = key.kind == MESSAGE and session_id and number.isdigit() and digest == scope_digest(key.scope)
    return (session_id, int(number)) if mine else None


# ── what was read ───────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TurnsRead:
    """The turns that were read to make a memory: of one person, in one conversation. ``count`` is how many
    were read, so the ones that were left out are missing from it. ``began`` and ``at`` are when the first of
    them was said, and the last."""
    scope: str
    session_id: str
    first: int
    last: int
    count: int
    began: datetime
    at: datetime
    proof: str

    @classmethod
    def of(cls, turns: "Iterable[TurnRecord]", proof: str = READ_SET, *,
           at: Optional[datetime] = None) -> "Optional[TurnsRead]":
        """``turns`` as what proves a link, or ``None`` when nothing can point at them: there is none, they are
        of two people or of two conversations, or one of them has no number or no date. ``at`` is the date of
        those that bring none, such as the turn you are recording right now."""
        turns = list(turns)
        whose = {(one.scope, one.session_id) for one in turns}
        numbers = [one.turn_n for one in turns if isinstance(one.turn_n, int) and one.turn_n >= 0]
        days = [day for day in (_utc(one.created_at or at) for one in turns) if day is not None]
        if len(whose) != 1 or not len(turns) == len(numbers) == len(days):
            return None
        scope, session_id = whose.pop()
        return cls(scope, session_id, min(numbers), max(numbers), len(turns), min(days), max(days), proof)

    @property
    def message(self) -> CardKey:
        """The last of them: by then the memory had been said, and in which of them nobody can tell."""
        return message_key(self.scope, self.session_id, self.last)

    @property
    def proof_ref(self) -> str:
        """Which they were, as an id: «session:3-12:9», nine turns from the third to the twelfth."""
        return f"{self.session_id}:{self.first}-{self.last}:{self.count}"


# ── writing it ──────────────────────────────────────────────────────────────────────────────

class Origins:
    """Links the memories of ONE pass over ONE conversation. Make another for the next pass.

    ``erased`` has no default. It is asked about the card of the memory, before a link is written and after it,
    and nothing is left of somebody who was erased in between. When it cannot say, there is no link either.

    A memory is saved exactly as it is without this, and a link that cannot be written never costs it. The log
    says why, once (``event=origin_not_linked``), and the other memories of the pass are saved with no link:
    a store that is down is not asked again and again. ``patience`` is how many seconds one link may take, and
    each of the two calls that take back one that was cut short. ``outcomes`` counts what became of each memory,
    in the words of :data:`OUTCOMES`."""

    def __init__(self, cards: CardStore, realm: str, *, erased: Erased, patience: float = 5.0) -> None:
        self._cards, self._realm, self._erased, self._patience = cards, realm, erased, patience
        self._gave_up = False
        self.outcomes: "Counter[str]" = Counter()

    async def keep(self, store: MemoryStore, memory: MemoryRecord, read: "Optional[TurnsRead]") -> str:
        """Save ``memory`` and link it to what was ``read``. To link later, call the two parts yourself."""
        return await self.link(memory, read, new=await self.save(store, memory))

    async def save(self, store: MemoryStore, memory: MemoryRecord) -> bool:
        """Save ``memory``, and say whether it is new: recorded now, and not there before. It leaves with the
        id of its row, or with none when the store does not say which row that is. One that comes with an id of
        its own is never called new."""
        mine = None if memory.id else str(uuid4())
        memory.id = memory.id or mine
        memory.id = await store.save_memory(memory) or None
        return mine is not None and memory.id == mine

    async def link(self, memory: MemoryRecord, read: "Optional[TurnsRead]", *, new: bool) -> str:
        """Link a memory that was saved, and answer with one of :data:`OUTCOMES`. It never raises."""
        if new or not only_counts(memory.content):
            outcome = UNLINKED if self._gave_up else await self._try(memory, read, new)
        else:                                  # every turn writes that sentence again, and its own row says it
            outcome = KNOWN
        self.outcomes[outcome] += 1
        return outcome

    async def _try(self, memory: MemoryRecord, read: "Optional[TurnsRead]", new: bool) -> str:
        try:
            return await asyncio.wait_for(self._write(memory, read, new), self._patience)
        except Exception as exc:  # noqa: BLE001 — the memory is saved: what is lost is its link
            self._gave_up, why = True, _why(exc)
            logger.warning("stage=origins event=origin_not_linked scope_sha=%s reason=%s",
                           scope_digest(memory.scope), why)
            return UNLINKED

    async def _write(self, memory: MemoryRecord, read: "Optional[TurnsRead]", new: bool) -> str:
        if memory.id is None or read is None:
            raise _NotLinked("no_id" if memory.id is None else "no_message")
        if memory.scope != read.scope:
            raise _NotLinked("other_scope")
        fact, recorded, at = fact_key(memory), _utc(memory.created_at), read.at
        if await was_erased(self._erased, fact):
            raise _NotLinked("erased")
        if not new and not await self._said_again(fact, recorded, read):
            return KNOWN
        if new and recorded is not None:       # two clocks: nobody said it after it was recorded
            at = min(at, recorded)
        keys = (fact, read.message)
        try:
            written = await self._cards.link(self._realm, fact, DERIVED_FROM, read.message, proof=read.proof,
                                             proof_ref=read.proof_ref, by=CONSOLIDATION, at=at)
            if gone := await was_erased(self._erased, fact):
                await self._cards.remove(self._realm, keys)
        except BaseException:                  # a write that failed, or was cut short, may be there all the same
            with suppress(Exception):
                await self._take_back(keys)
            raise
        if gone:
            raise _NotLinked("erased")
        return KNOWN if not written else ORIGIN if new else AGAIN

    async def _take_back(self, keys: "tuple[CardKey, CardKey]") -> None:
        """The two cards go unless somebody says that the person is still here: an erasure in the middle of a write
        did not see what was written after it, and nobody erases a person twice."""
        gone = True
        with suppress(Exception):
            gone = await asyncio.wait_for(was_erased(self._erased, keys[0]), self._patience)
        if gone:
            await asyncio.wait_for(self._cards.remove(self._realm, keys), self._patience)

    async def _said_again(self, fact: CardKey, recorded: Optional[datetime], read: TurnsRead) -> bool:
        """Whether a memory that was there was SAID again in these turns, and not only read again.

        Two passes may read one turn: the periodic one, and the one at the end of the conversation. So when the
        memory points at a turn of this conversation that is not before the first one read, nobody can tell, and
        nothing is added. A memory with no link was recorded before there were links. It was said again when it
        is older than every turn that was read."""
        links = await self._cards.linked(self._realm, [fact], may_read=lambda _: True,
                                         relations=[DERIVED_FROM], direction="back", limit=100)
        if not links.items:
            return recorded is not None and recorded < read.began
        there = [message_of(one.card.key) for one in links.items]
        return not any(one is not None and one[0] == read.session_id and one[1] >= read.first for one in there)


# ── reading it ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Said:
    """A message that a memory points at, and what proves it (:data:`PROOFS`). ``read`` is the turns that were
    read: the first, the last and how many. This message is the last of them, and ``at`` is when it was said."""
    session_id: str
    turn_n: int
    at: datetime
    proof: str
    read: "tuple[int, int, int]"

    @property
    def exact(self) -> bool:
        """Whether this is THE message: one turn was read and nothing else, so ``at`` is the day the memory was
        said. When it is ``False`` that day is only one by which it had been said, a year before perhaps."""
        return self.read[2] == 1 and self.proof != READ_WITH_NOTES


@dataclass(frozen=True)
class Origin:
    """``first`` is the last message of those the memory was made of, and the very one only when it is ``exact``.
    It is ``None`` when that is not known: the memory was recorded before the oldest message that it points at.
    ``said`` has all of those messages, the oldest first."""
    first: Optional[Said]
    said: "tuple[Said, ...]"

    @property
    def last(self) -> Said:
        """The last message that is known to have said it, or the last of several that did."""
        return self.said[-1]


def _said(link: LinkedCard) -> Optional[Said]:
    there, read = message_of(link.card.key), _READ.fullmatch(link.proof_ref)
    if there is None or read is None or link.card.key.scope != link.reached_from.scope:
        return None                            # somebody else's link, or one to the message of somebody else
    first, last, count = (int(number) for number in read.groups())
    return Said(*there, link.at, link.proof, (first, last, count))


async def origins_of(cards: CardStore, realm: str, memories: "Iterable[MemoryRecord]", *,
                     may_read: MayRead) -> "dict[str, Origin]":
    """The :class:`Origin` of each memory, by its id. One with no link that this reader may see is not there.

    ``may_read`` is the one of the card store: it is asked about the memory and about every message. Of a memory
    with more than a hundred links the newest hundred are given, and ``first`` is then not known."""
    found: "dict[str, Origin]" = {}
    for memory in memories:
        if memory.id is None:
            continue
        links = await cards.linked(realm, [fact_key(memory)], may_read=may_read, relations=[DERIVED_FROM],
                                   direction="back", limit=100)
        said = sorted((one for one in map(_said, links.items) if one is not None),
                      key=lambda one: (one.at, one.turn_n))
        recorded = _utc(memory.created_at)
        if said:
            whole = not links.truncated and recorded is not None and said[0].at <= recorded
            found[memory.id] = Origin(said[0] if whole else None, tuple(said))
    return found
