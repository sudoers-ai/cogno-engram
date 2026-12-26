"""Where a portrait is kept for a while, so that opening a page twice does not pay for it twice.

It is memory of ONE process, and on purpose nothing here writes a portrait to a database: it is the most
personal thing a company can keep about somebody, and what is not stored has not to be found again when that
person asks to be forgotten. Another process pays for its own."""

from __future__ import annotations

import asyncio
import copy
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from cogno_engram.portraits._common import (COMPANY_MISSING, PERSON_MISSING, Portrait, number, required, whole)

__all__ = ["MAX_KEPT_SECONDS", "Going", "Kept", "PortraitShelf", "Refusal"]

#: No portrait is kept for longer than a day, whatever the caller asks for.
MAX_KEPT_SECONDS = 86_400.0


@dataclass(frozen=True)
class Refusal:
    """There was no portrait, and why: a reason of :data:`~cogno_engram.portraits.REFUSALS` and its detail, which
    is counts and words of closed lists. What the model wrote is not here."""

    company: str
    person: str = field(repr=False)
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class Kept:
    """What was kept, a portrait or why there was none, and for how many seconds."""

    portrait: "Portrait | Refusal"
    age: float


class Going(Protocol):
    """A request that is being answered, as the shelf sees it."""

    #: It was stopped. Nothing it still finds may be kept or handed out.
    void: bool
    #: Set when nothing of it is left.
    ended: asyncio.Event

    def stop(self) -> None:
        """Make it void, and stop the step it is in."""
        ...


class PortraitShelf:
    """At most ``max_entries`` portraits, the ones nobody asked for leaving first, each for ``ttl_s`` seconds.

    A key is a company, a person and what the portrait was made of. The first two are arguments of every read
    and write, so that one person's portrait has no name in another company. What is handed out is a copy.

    Every call lets go of what is too old. A process that nobody asks anything keeps it until it is asked:
    :meth:`sweep` is for its timer. ``clock`` is a count of seconds that never goes back.

    The requests that are GOING are here too, of every engine over this shelf (:meth:`enter`): what one of them
    is about to write was read before the person was forgotten, and would come back. So :meth:`forget` reaches
    them whichever engine was asked to forget, and :meth:`held` counts them until they have ended."""

    def __init__(self, *, ttl_s: float, max_entries: int = 128,
                 clock: "Callable[[], float]" = time.monotonic) -> None:
        self._ttl = number(ttl_s, "ttl_s", 1, MAX_KEPT_SECONDS)
        self._most = whole(max_entries, "max_entries", 1, 10_000)
        self._clock = clock
        #: ``{(company, person, key): (since when, for how long, what)}``
        self._kept: "OrderedDict[tuple[str, str, tuple[Any, ...]], tuple[float, float, Portrait | Refusal]]" = (
            OrderedDict())
        self._going: "dict[tuple[str, str], list[Going]]" = {}

    def sweep(self) -> int:
        """Let go of what is too old, and answer how many went. A clock that went back keeps nothing."""
        now = self._clock()
        old = [key for key, (at, for_s, _) in self._kept.items() if not 0 <= now - at < for_s]
        for key in old:
            del self._kept[key]
        return len(old)

    def get(self, company: str, person: str, key: "tuple[Any, ...]") -> "Optional[Kept]":
        whose = _whose(company, person)
        self.sweep()
        held = self._kept.get((*whose, key))
        if held is None:
            return None
        self._kept.move_to_end((*whose, key))
        return Kept(copy.deepcopy(held[2]), self._clock() - held[0])

    def put(self, company: str, person: str, key: "tuple[Any, ...]", portrait: "Portrait | Refusal", *,
            for_s: "Optional[float]" = None) -> None:
        """``for_s`` keeps it for less than ``ttl_s``, and never for more."""
        whose = _whose(company, person)
        if (portrait.company, portrait.person) != whose:
            raise ValueError("a portrait is kept under the company and the person it is of")
        self.sweep()
        lasts = self._ttl if for_s is None else min(for_s, self._ttl)
        slot = (*whose, key)
        self._kept[slot] = (self._clock(), lasts, copy.deepcopy(portrait))
        self._kept.move_to_end(slot)
        while len(self._kept) > self._most:
            self._kept.popitem(last=False)

    def enter(self, company: str, person: str, request: Going) -> None:
        """``request`` begins. It has to be here before it reads a row."""
        self._going.setdefault(_whose(company, person), []).append(request)

    def leave(self, company: str, person: str, request: Going) -> None:
        """``request`` ended, and holds nothing any more."""
        whose = _whose(company, person)
        self._going[whose].remove(request)
        if not self._going[whose]:
            del self._going[whose]

    def forget(self, company: str, person: str) -> int:
        """Take every portrait of this person of this company out, stop every request that is writing one, and
        answer how many there were of both. A request that was stopped keeps nothing and is handed nothing, and
        :meth:`held` counts it until it has ended: :meth:`settled` waits for that."""
        gone = self._of(company, person)
        for key in gone:
            del self._kept[key]
        self.sweep()
        going = [request for request in self._going.get(_whose(company, person), ()) if not request.void]
        for request in going:
            request.stop()
        return len(gone) + len(going)

    async def settled(self, company: str, person: str, *, wait_s: float) -> None:
        """Wait, for ``wait_s`` seconds at the most, until the requests that are going now have ended."""
        ends = [asyncio.ensure_future(request.ended.wait())
                for request in self._going.get(_whose(company, person), ())]
        if ends:
            _, late = await asyncio.wait(ends, timeout=wait_s)
            for end in late:
                end.cancel()

    def held(self, company: str, person: str) -> int:
        """How much of this person of this company is here: portraits, and requests that did not end yet."""
        self.sweep()
        return len(self._of(company, person)) + len(self._going.get(_whose(company, person), ()))

    def _of(self, company: str, person: str) -> "list[tuple[str, str, tuple[Any, ...]]]":
        whose = _whose(company, person)
        return [key for key in self._kept if key[:2] == whose]

    def __len__(self) -> int:
        return len(self._kept)

    def __repr__(self) -> str:
        return f"<PortraitShelf of {len(self._kept)}>"


def _whose(company: str, person: str) -> "tuple[str, str]":
    return required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
