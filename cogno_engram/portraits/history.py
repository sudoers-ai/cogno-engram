"""The rows of a profile, read from this library's own store."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Protocol

from cogno_engram.portraits._common import (COMPANY_MISSING, PERSON_MISSING, ROWS_UNREADABLE, PortraitRefused,
                                            Read, answer_of, gate_failed, required, whole)
from cogno_engram.portraits.profile import History

__all__ = ["HistoryStore", "ScopeOf", "scope_for", "stored_history"]

#: ``(company, person) -> the scope their conversations are kept under``. Two people never have one scope.
ScopeOf = Callable[[str, str], str]


class HistoryStore(Protocol):
    """The two reads of a :class:`~cogno_engram.ports.MemoryStore` a profile is written from."""

    async def admin_traces(self, scope_prefix: str, *, limit: int = ...) -> "tuple[list[Any], int]": ...

    async def recent_sessions(self, scope: str, *, limit: int = ...) -> "list[Any]": ...


def scope_for(scope_of: ScopeOf, company: str, person: str) -> str:
    """The person's scope, or a refusal: a blank one would be everybody's."""
    scope: Any = None
    try:
        scope = scope_of(company, person)
    except Exception as exc:                      # noqa: BLE001 — a scope nobody can tell is no scope
        gate_failed("scope", exc)
    if not isinstance(scope, str) or not scope.strip():
        raise PortraitRefused(ROWS_UNREADABLE, "the person has no scope")
    return scope


def stored_history(store: HistoryStore, *, scope_of: ScopeOf, turns: int, sessions: int = 0,
                   baseline_of: "Optional[Callable[[str, str], Any]]" = None) -> Read:
    """A ``read`` over a :class:`~cogno_engram.ports.MemoryStore`: the last ``turns`` noted turns, and the last
    ``sessions`` sessions, for their recaps. How many recaps are told is :attr:`ProfileRules.recaps`: an open
    session has none yet, so read a few more.

    The store reads the traces at a scope AND under it. The ones under it are somebody else's, or another
    thing's, and are left out here. ``baseline_of`` gives the person's own neutral, when it is kept."""
    whole(turns, "turns", 1, 1000)
    whole(sessions, "sessions", 0, 100)

    async def read(company: str, person: str) -> History:
        company, person = required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
        scope = scope_for(scope_of, company, person)
        rows, _ = await store.admin_traces(scope, limit=turns)
        recaps = await store.recent_sessions(scope, limit=sessions) if sessions else []
        baseline = await answer_of(baseline_of, company, person) if baseline_of is not None else None
        return History(company=company, person=person, turns=[row for row in rows if row.scope == scope],
                       recaps=recaps, asked=turns, baseline=baseline)
    return read
