"""The rows of a profile, read from this library's own store."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Protocol

from cogno_engram.portraits._common import (COMPANY_MISSING, PERSON_MISSING, ROWS_UNREADABLE, PortraitRefused,
                                            Read, answer_of, gate_failed, required, whole)
from cogno_engram.portraits.profile import History

__all__ = ["MAX_TRACES_READ", "HistoryStore", "ScopeOf", "scope_for", "stored_history"]

#: How many traces are read, at the most, to find the person's own among the ones under their scope.
MAX_TRACES_READ = 10_000
_PAGE = 1000

#: ``(company, person) -> the scope their conversations are kept under``. Two people never have one scope.
ScopeOf = Callable[[str, str], str]


class HistoryStore(Protocol):
    """The two reads of a :class:`~cogno_engram.ports.MemoryStore` a profile is written from."""

    async def admin_traces(self, scope_prefix: str, *, limit: int = ...,
                           offset: int = ...) -> "tuple[list[Any], int]": ...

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


async def _own_turns(store: HistoryStore, scope: str, most: int) -> "tuple[list[Any], bool]":
    """The last ``most`` turns AT the scope, and whether the reading stopped before it had seen them all.

    The store answers the traces at a scope and under it, the newest first. The ones under it are left out before
    they are counted: a busy one would otherwise take the place of every turn of the person. A turn that arrives
    between two pages moves the others down, and one that was seen already is not counted twice."""
    own: "dict[tuple[Any, Any], Any]" = {}
    seen, size = 0, most
    while True:
        rows, _ = await (store.admin_traces(scope, limit=size, offset=seen) if seen
                         else store.admin_traces(scope, limit=size))
        for row in rows:
            if row.scope == scope:
                own.setdefault((row.session_id, row.turn_n), row)
        seen += len(rows)
        if len(own) >= most or len(rows) < size:
            return list(own.values())[:most], False
        if seen >= MAX_TRACES_READ:
            return list(own.values()), True
        size = min(_PAGE, MAX_TRACES_READ - seen)


def stored_history(store: HistoryStore, *, scope_of: ScopeOf, turns: int, sessions: int = 0,
                   baseline_of: "Optional[Callable[[str, str], Any]]" = None) -> Read:
    """A ``read`` over a :class:`~cogno_engram.ports.MemoryStore`: the last ``turns`` noted turns, and the last
    ``sessions`` sessions, for their recaps. How many recaps are told is :attr:`ProfileRules.recaps`: an open
    session has none yet, so read a few more.

    The store reads the traces at a scope AND under it. The ones under it are somebody else's, or another
    thing's: they are left out, and do not count for ``turns``. After :data:`MAX_TRACES_READ` traces it stops, and
    :attr:`History.cut` says that turns of the person may be missing. ``baseline_of`` gives the person's own
    neutral, when it is kept."""
    whole(turns, "turns", 1, 1000)
    whole(sessions, "sessions", 0, 100)

    async def read(company: str, person: str) -> History:
        company, person = required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
        scope = scope_for(scope_of, company, person)
        own, cut = await _own_turns(store, scope, turns)
        recaps = await store.recent_sessions(scope, limit=sessions) if sessions else []
        baseline = await answer_of(baseline_of, company, person) if baseline_of is not None else None
        return History(company=company, person=person, turns=own, recaps=recaps, asked=turns, baseline=baseline,
                       cut=cut)
    return read
