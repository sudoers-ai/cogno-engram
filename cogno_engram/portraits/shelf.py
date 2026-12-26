"""Where a portrait is kept for a while, so that opening a page twice does not pay for it twice.

It is memory of ONE process, and on purpose nothing here writes a portrait to a database: it is the most
personal thing a company can keep about somebody, and what is not stored has not to be found again when that
person asks to be forgotten. Another process pays for its own."""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from cogno_engram.portraits._common import (COMPANY_MISSING, PERSON_MISSING, Portrait, number, required, whole)

__all__ = ["MAX_KEPT_SECONDS", "Kept", "PortraitShelf"]

#: No portrait is kept for longer than a day, whatever the caller asks for.
MAX_KEPT_SECONDS = 86_400.0


@dataclass(frozen=True)
class Kept:
    """A portrait that was kept, and for how many seconds."""

    portrait: Portrait
    age: float


class PortraitShelf:
    """At most ``max_entries`` portraits, the ones nobody asked for leaving first, each for ``ttl_s`` seconds.

    A key is a company, a person and what the portrait was made of. The first two are arguments of every read
    and write, so that one person's portrait has no name in another company. What is handed out is a copy.

    Every call lets go of what is too old. A process that nobody asks anything keeps it until it is asked:
    :meth:`sweep` is for its timer. ``clock`` is a count of seconds that never goes back."""

    def __init__(self, *, ttl_s: float, max_entries: int = 128,
                 clock: "Callable[[], float]" = time.monotonic) -> None:
        self._ttl = number(ttl_s, "ttl_s", 1, MAX_KEPT_SECONDS)
        self._most = whole(max_entries, "max_entries", 1, 10_000)
        self._clock = clock
        self._kept: "OrderedDict[tuple[str, str, tuple[Any, ...]], tuple[float, Portrait]]" = OrderedDict()

    def sweep(self) -> int:
        """Let go of what is too old, and answer how many went. A clock that went back keeps nothing."""
        now = self._clock()
        old = [key for key, (at, _) in self._kept.items() if not 0 <= now - at < self._ttl]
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
        return Kept(copy.deepcopy(held[1]), self._clock() - held[0])

    def put(self, company: str, person: str, key: "tuple[Any, ...]", portrait: Portrait) -> None:
        whose = _whose(company, person)
        if (portrait.company, portrait.person) != whose:
            raise ValueError("a portrait is kept under the company and the person it is of")
        self.sweep()
        self._kept[(*whose, key)] = (self._clock(), copy.deepcopy(portrait))
        self._kept.move_to_end((*whose, key))
        while len(self._kept) > self._most:
            self._kept.popitem(last=False)

    def forget(self, company: str, person: str) -> int:
        """Take every portrait of this person of this company out, and answer how many there were."""
        gone = self._of(company, person)
        for key in gone:
            del self._kept[key]
        self.sweep()
        return len(gone)

    def held(self, company: str, person: str) -> int:
        """How many portraits of this person of this company are here."""
        self.sweep()
        return len(self._of(company, person))

    def _of(self, company: str, person: str) -> "list[tuple[str, str, tuple[Any, ...]]]":
        whose = _whose(company, person)
        return [key for key in self._kept if key[:2] == whose]

    def __len__(self) -> int:
        return len(self._kept)

    def __repr__(self) -> str:
        return f"<PortraitShelf of {len(self._kept)}>"


def _whose(company: str, person: str) -> "tuple[str, str]":
    return required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
