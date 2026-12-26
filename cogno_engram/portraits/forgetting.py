"""Forgetting a person: every portrait of them, everywhere one is held, and an answer that cannot be misread."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from cogno_engram.portraits._common import (COMPANY_MISSING, PERSON_MISSING, answer_of, gate_failed, is_whole,
                                            logger, required)

__all__ = ["COMPLETE", "FAILED", "PARTLY", "STATES", "Forgotten", "PortraitHolder", "forget_person"]

COMPLETE, PARTLY, FAILED = "complete", "partly", "failed"
#: Every holder says it has nothing; something went and something may be left; nothing is known to have gone.
STATES = (COMPLETE, PARTLY, FAILED)

_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")


@dataclass(frozen=True)
class Forgotten:
    """What an erasure did. It is true ONLY when it is ``complete``: «partly» is not done, and has to be asked
    again until it is.

    ``left`` are the holders, by the caller's own names, that did not confirm that they hold nothing."""

    state: str
    removed: int = 0
    left: "tuple[str, ...]" = ()

    def __post_init__(self) -> None:
        if self.state not in STATES or (self.state == COMPLETE) == bool(self.left):
            raise ValueError("complete is with nothing left, and the other states say what may be")

    def __bool__(self) -> bool:
        return self.state == COMPLETE


class PortraitHolder(Protocol):
    """What holds portraits: a :class:`~cogno_engram.portraits.shelf.PortraitShelf`, a
    :class:`~cogno_engram.portraits.service.RelationPortraits`, a
    :class:`~cogno_engram.portraits.service.ProfilePortraits`, or what reaches the ones of another process.
    Either method may be a coroutine."""

    def forget(self, company: str, person: str) -> Any:
        """Take out all that is held of this person of this company, and answer how many there were."""
        ...

    def held(self, company: str, person: str) -> Any:
        """How many are held now. It is asked after :meth:`forget`, and only the number 0 confirms it."""
        ...


async def forget_person(*, company: str, person: str, holders: "Mapping[str, PortraitHolder]") -> Forgotten:
    """Take every portrait of ``person``, of ``company``, out of every one of ``holders``.

    Each is asked to forget and then how many it still holds, and the next is asked even when one fails. What
    raises, what answers no number and what still holds something are ``left``. The names are the caller's own
    words, never a person's.

    Call it AFTER the rows a portrait is written from are gone: a portrait that is asked for between the two
    would be written from them. No holder at all is a mistake and not an erasure: ``ValueError``."""
    company, person = required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
    if not holders or not all(isinstance(name, str) and _NAME.fullmatch(name) for name in holders):
        raise ValueError("name what holds portraits, each in one word of lower case")
    removed, left = 0, []
    for name, holder in holders.items():
        gone: Any = None
        still: Any = None
        try:
            gone = await answer_of(holder.forget, company, person)
            still = await answer_of(holder.held, company, person)
        except Exception as exc:                  # noqa: BLE001 — whatever it was, they may still be there
            gate_failed("holder", exc)
        counted = is_whole(gone, 0, 2 ** 63 - 1)
        removed += gone if counted else 0
        if not counted or not is_whole(still, 0, 0):
            left.append(name)
    if not left:
        return Forgotten(COMPLETE, removed)
    logger.warning("stage=portraits event=portrait_forget_incomplete holders=%d left=%d removed=%d",
                   len(holders), len(left), removed)
    return Forgotten(PARTLY if removed or len(left) < len(holders) else FAILED, removed, tuple(left))
