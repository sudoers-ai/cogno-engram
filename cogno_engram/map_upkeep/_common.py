"""What every step of the upkeep shares: the refusals, the carriers it writes through, and the order in
which a deletion happens."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Collection, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, ParamSpec, Protocol, TypeVar, runtime_checkable

logger = logging.getLogger("cogno_engram.map_upkeep")

_P = ParamSpec("_P")
_T = TypeVar("_T")

NODES, EDGES = "knowledge_nodes", "knowledge_edges"
TABLES = (NODES, EDGES)

# ── the refusals ─────────────────────────────────────────────────────────────────────────

TENANT_MISSING, CONTACT_MISSING = "tenant_missing", "contact_missing"
PLAN_MISSING, PLAN_EXPIRED, PLAN_CHANGED = "plan_missing", "plan_expired", "plan_changed"
NOTHING_TO_UNDO, BUSY = "nothing_to_undo", "busy"
EDGE_MISSING, EDGE_CHANGED, UNKNOWN_VERDICT = "edge_missing", "edge_changed", "unknown_verdict"
COPY_MISSING, COPY_FAILED = "copy_missing", "copy_failed"
TRAIL_MISSING, TRAIL_FAILED = "trail_missing", "trail_failed"
UNREADABLE, FOREIGN_ROWS = "unreadable", "foreign_rows"
BAD_CLOCK, BAD_LIMIT, BAD_LIST, BAD_PATTERN = "bad_clock", "bad_limit", "bad_list", "bad_pattern"

#: The closed list of reasons a step is refused for.
REFUSALS = (TENANT_MISSING, CONTACT_MISSING, PLAN_MISSING, PLAN_EXPIRED, PLAN_CHANGED, NOTHING_TO_UNDO,
            BUSY, EDGE_MISSING, EDGE_CHANGED, UNKNOWN_VERDICT, COPY_MISSING, COPY_FAILED, TRAIL_MISSING,
            TRAIL_FAILED, UNREADABLE, FOREIGN_ROWS, BAD_CLOCK, BAD_LIMIT, BAD_LIST, BAD_PATTERN)


class UpkeepRefused(RuntimeError):
    """Nothing was changed. ``reason`` is one of :data:`REFUSALS` and nothing else; the text says it in
    words when the reason alone is not enough. Neither ever quotes a label, a name, an id or a message."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REFUSALS:
            raise ValueError("not a reason of the list")
        super().__init__(detail or reason)
        self.reason = reason

    def __reduce__(self) -> "tuple[Any, ...]":
        """It travels between processes with both: the text alone is not a reason."""
        return type(self), (self.reason, str(self))


# ── the carriers ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TrailEntry:
    """What the trail keeps of one change. ``detail`` holds counts and words of closed lists, never a
    label, a name or an id of a person."""
    scope: str
    action: str
    actor: str
    target: str
    detail: "Mapping[str, Any]" = field(default_factory=dict)


@runtime_checkable
class Trail(Protocol):
    """Where the caller keeps who changed the graph, and what a person said of its relations.

    It is asked BEFORE anything is deleted, inside the transaction of the change: write on ``conn``, so
    that the line and the change commit together or not at all."""

    async def record(self, conn: Any, entry: TrailEntry) -> bool:
        """Write ``entry``. Only the literal ``True`` means it is written: any other answer, and any
        exception, stops the change."""
        ...

    async def marked_right(self, conn: Any, scope: str) -> "Collection[int]":
        """The ids of the relations whose LAST verdict (:mod:`cogno_engram.map_upkeep.verdict`) was
        «right». None of them leaves for not having been said, nor by a persona's limit: a person decided."""
        ...


@runtime_checkable
class UndoCopy(Protocol):
    """Where the rows are kept before they leave. :class:`~cogno_engram.map_upkeep.undo_rows.UndoRows` is
    the one over a table beside the graph."""

    async def prepare(self, conn: Any) -> None:
        """Create what the copy is kept in, when it is not there. Asked before anything is read from it or
        written to it: before the transaction of a change, and inside the one of an erasure."""
        ...

    async def keep(self, conn: Any, scope: str, run: str, table: str, gone: "Mapping[int, bool]") -> None:
        """Copy the rows of ``table`` with these ids AS THEY ARE NOW, under ``run``. The value says
        whether the row is about to be deleted (``True``) or only changed (``False``)."""
        ...

    async def held(self, conn: Any, scope: str, run: str, table: str) -> "Mapping[int, bool]":
        """Read back what ``run`` holds of ``table``: only the rows whose copy is, column by column, the
        row that is still in the graph. This is what confirms :meth:`keep`."""
        ...

    async def last_run(self, conn: Any, scope: str, family: str, days: int) -> "Optional[str]":
        """The last run of ``family`` kept for ``scope`` in the last ``days`` days, or ``None``."""
        ...

    async def rows(self, conn: Any, scope: str, run: str, table: str
                   ) -> "Sequence[tuple[bool, Mapping[str, Any]]]":
        """``(was it deleted, the row)`` of a run, the changed ones first, each group by id."""
        ...

    async def drop(self, conn: Any, scope: str, run: str) -> int:
        """Forget one run, and answer how many rows it had."""
        ...

    async def forget_contact(self, conn: Any, scope: str, contacts: "Sequence[str]", *, name: str = "",
                             id_pattern: "Optional[str]" = None, search_name: Any = None) -> int:
        """Forget every row that names ONE contact, and answer how many went. What keeps a copy of what
        people told has to be able to."""
        ...


#: Opens ONE connection for a call and closes it: ``async with connect() as conn``. It has to be in
#: autocommit (each step opens its own transaction) and to answer rows as tuples.
Connect = Callable[[], "AbstractAsyncContextManager[Any]"]

#: ``{table: {row id: is it deleted}}``.
Touched = dict[str, dict[int, bool]]


# ── what is asked of a value before anything acts on it ──────────────────────────────────

def required_scope(scope: object) -> str:
    """The scope of ONE company's graph, or a refusal. A blank one names nobody, and in a statement it
    could only mean «all of them» or somebody else's."""
    text = scope.strip() if isinstance(scope, str) else ""
    if not text or not text.isprintable():
        raise UpkeepRefused(TENANT_MISSING, "a graph is named by its scope, and this one is blank")
    return text


def is_whole(value: object, low: int, high: int) -> bool:
    """A whole number from ``low`` to ``high``. ``True`` is not 1 here."""
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def epoch(now: "Optional[float]") -> float:
    """``now``, or the clock's when it is ``None``. What is not a moment is refused."""
    if now is None:
        return time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)) or not 0 <= now < 1e11:
        raise UpkeepRefused(BAD_CLOCK, "now is not a number of seconds since 1970")
    return float(now)


def needs_copy(copy: "Optional[UndoCopy]") -> UndoCopy:
    if copy is None:
        raise UpkeepRefused(COPY_MISSING, "nothing leaves the graph with nowhere to keep a copy")
    return copy


def needs_trail(trail: "Optional[Trail]") -> Trail:
    if trail is None:
        raise UpkeepRefused(TRAIL_MISSING, "nothing leaves the graph with no trail to write it in")
    return trail


# ── the statements every step runs ───────────────────────────────────────────────────────

async def fetch(conn: Any, sql: str, params: "tuple[Any, ...]" = ()) -> "list[Any]":
    return list(await (await conn.execute(sql, params)).fetchall())


#: How long a step waits for a lock before it is ``busy``, in seconds.
LOCK_SECONDS = 5


async def wait_at_most(conn: Any, seconds: int = LOCK_SECONDS) -> None:
    """For the rest of this transaction, a lock that does not come in time is an error, which :func:`or_busy`
    answers as ``busy``. ``seconds`` is a whole number: it goes into the statement."""
    await conn.execute(f"SET LOCAL lock_timeout = '{seconds:d}s'")


#: The two locks every change of a stored graph begins with. Both name the tables in ONE order.
_ALONE = "LOCK TABLE knowledge_nodes, knowledge_edges IN SHARE ROW EXCLUSIVE MODE"
_ONE_ROW = "LOCK TABLE knowledge_nodes, knowledge_edges IN ROW EXCLUSIVE MODE"


async def lock_graph(conn: Any, *, one_row: bool = False) -> None:
    """Nobody writes the graph meanwhile; readers go on. Gives up as ``busy`` instead of queueing.

    It is the FIRST statement of every transaction here, before any row is read to be changed. A step that
    held a row and then waited for the table would wait for the one that holds the table and waits for that
    row. ``one_row`` is for a change of one relation: it waits for the steps that need the graph alone, and
    they for it, but not for another of its kind. The ``lock_timeout`` it sets lasts as long as the
    caller's transaction."""
    await wait_at_most(conn)
    await conn.execute(_ONE_ROW if one_row else _ALONE)


#: Relations of ANOTHER scope that hang on a node of this one. The two ends of a relation and the
#: relation itself are always written in one scope, so there are none; if there were, deleting the node
#: would take them with it, uncopied.
_FOREIGN = (
    "SELECT count(*) FROM knowledge_nodes n JOIN knowledge_edges e ON e.source_id = n.id "
    "WHERE n.scope = %s AND e.scope <> %s UNION ALL "
    "SELECT count(*) FROM knowledge_nodes n JOIN knowledge_edges e ON e.target_id = n.id "
    "WHERE n.scope = %s AND e.scope <> %s")


#: The label of a node that an erasure emptied (:func:`~cogno_engram.map_upkeep.purge.erase_contact`): its own
#: id, and nothing of whom it was about.
EMPTIED = "'#' || id::text"


async def refuse_foreign(conn: Any, scope: str) -> None:
    if any(count for count, in await fetch(conn, _FOREIGN, (scope,) * 4)):
        raise UpkeepRefused(FOREIGN_ROWS, "a relation of another scope hangs on a node of this one")


#: ``lock_not_available`` and ``deadlock_detected``: somebody else was writing, and nothing is wrong.
_BUSY_STATES = frozenset({"55P03", "40P01"})
#: ``in_failed_sql_transaction``: an earlier error lost this one, and nothing more is done in it.
_LOST = "25P02"


def is_busy(exc: BaseException) -> bool:
    """Did a lock not come, or did the server break a deadlock by giving this one up? Read off the SQLSTATE,
    so that this module needs no driver."""
    return getattr(exc, "sqlstate", None) in _BUSY_STATES


def or_busy(step: "Callable[_P, Coroutine[Any, Any, _T]]") -> "Callable[_P, Coroutine[Any, Any, _T]]":
    """``step``, where a lock that did not come is the refusal ``busy``, whichever statement waited for it.
    It goes AROUND the transaction of the step, which is undone by then. Any other exception is itself."""
    @functools.wraps(step)
    async def answered(*args: "_P.args", **kw: "_P.kwargs") -> _T:
        try:
            return await step(*args, **kw)
        except Exception as exc:
            if is_busy(exc):
                raise UpkeepRefused(BUSY) from None
            raise
    return answered


# ── the order of a deletion: copied, confirmed, written down, and only then done ─────────

def carrier_failed(carrier: str, reason: str, exc: BaseException) -> UpkeepRefused:
    """The refusal for an exception that came out of a carrier: ``reason``, or ``busy`` when what it met is a
    lock, which is no failure of the carrier and is worth asking again."""
    if is_busy(exc):
        return UpkeepRefused(BUSY)
    logger.warning("stage=map_upkeep event=graph_upkeep_carrier_failed carrier=%s error=%s", carrier,
                   type(exc).__name__)
    return UpkeepRefused(reason)


async def still_open(conn: Any, carrier: str, reason: str) -> None:
    """Refuse when the server has given this transaction up. A carrier writes on the connection of the change,
    and one that met an error there and kept it to itself leaves a transaction that can no longer commit: its
    COMMIT is a ROLLBACK that raises nothing, and a change that did not happen would be answered as done. Any
    statement tells; this one asks for nothing else. It is asked after each carrier, the last one included."""
    try:
        await conn.execute("SELECT 1")
    except Exception as exc:
        if getattr(exc, "sqlstate", None) != _LOST:
            raise                                 # it is not of the carrier
        raise carrier_failed(carrier, reason, exc) from None


async def keep_first(copy: UndoCopy, conn: Any, scope: str, run: str, touched: Touched) -> None:
    """Write the copy of every row about to leave or change, and READ IT BACK. It has to hold those rows
    and no other, each equal to the one in the graph; anything else is ``copy_failed``."""
    try:
        for table, gone in touched.items():
            if gone:
                await copy.keep(conn, scope, run, table, gone)
        held = {table: dict(await copy.held(conn, scope, run, table)) for table in touched}
    except Exception as exc:                      # noqa: BLE001 — whatever it was, there is no copy
        raise carrier_failed("copy", COPY_FAILED, exc) from None
    if held != touched:
        raise UpkeepRefused(COPY_FAILED, "the copy does not hold the rows that were about to leave")
    await still_open(conn, "copy", COPY_FAILED)


async def forget_in(copy: UndoCopy, conn: Any, scope: str, contacts: "Sequence[str]", *, name: str,
                    id_pattern: "Optional[str]", search_name: Any) -> int:
    """Take ONE contact out of the copy, or refuse: an erasure that leaves them there is not one."""
    try:
        await copy.prepare(conn)
        gone = await copy.forget_contact(conn, scope, contacts, name=name, id_pattern=id_pattern,
                                         search_name=search_name)
    except UpkeepRefused:
        raise
    except Exception as exc:                      # noqa: BLE001 — whatever it was, they are still there
        raise carrier_failed("copy", COPY_FAILED, exc) from None
    if not is_whole(gone, 0, 2 ** 63 - 1):
        raise UpkeepRefused(COPY_FAILED, "the copy did not say how many rows of the contact it had")
    await still_open(conn, "copy", COPY_FAILED)
    return gone


async def record_first(trail: Trail, conn: Any, entry: TrailEntry) -> None:
    """Write the line of the trail, or refuse with ``trail_failed``."""
    try:
        written = await trail.record(conn, entry)
    except Exception as exc:                      # noqa: BLE001 — whatever it was, nothing was written
        raise carrier_failed("trail", TRAIL_FAILED, exc) from None
    if written is not True:
        raise UpkeepRefused(TRAIL_FAILED, "the trail did not say that it wrote the line")
    await still_open(conn, "trail", TRAIL_FAILED)


async def marked_right(trail: Trail, conn: Any, scope: str) -> "set[int]":
    """What a person marked right, or a refusal: read as «nobody marked anything», an answer that did
    not come would let a rule delete what somebody decided to keep."""
    try:
        marked = await trail.marked_right(conn, scope)
        ids = None if isinstance(marked, (str, bytes)) else set(marked)
    except Exception as exc:                      # noqa: BLE001
        raise carrier_failed("trail", UNREADABLE, exc) from None
    if ids is None or not all(is_whole(i, 0, 2 ** 63 - 1) for i in ids):
        raise UpkeepRefused(UNREADABLE, "the verdicts of the trail are not ids of relations")
    await still_open(conn, "trail", UNREADABLE)
    return ids


async def still_marked(trail: Trail, conn: Any, scope: str, right: "set[int]") -> None:
    """Asked after the change and before it commits: a verdict given meanwhile stops it. One given on a row
    already deleted waits for the commit and finds no row."""
    if await marked_right(trail, conn, scope) != right:
        raise UpkeepRefused(PLAN_CHANGED, "somebody judged a relation while the graph was being changed")


def numbers_only(out: "Mapping[str, Any]") -> "dict[str, Any]":
    """The part of an answer that a trail may keep: its counts and its yes or no."""
    return {k: v for k, v in out.items() if isinstance(v, (int, bool))}
