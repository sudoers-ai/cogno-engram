"""The undo copy, in one table beside the graph: what left or changed, as it was, so it can be put back.

One row per row of the graph, with the run it belongs to, whether it was deleted or only changed, and the
row itself as JSON, embedding included. It lives in the database of the graph on purpose: written on the
connection of the change, it commits with it or not at all.

The copy forgets too. :meth:`UndoRows.forget_contact` takes out of it what names ONE person, for the
erasure of that person, and :meth:`UndoRows.expire` what is past its days."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, Callable, Optional

from cogno_engram.map_upkeep._common import (BAD_PATTERN, COPY_FAILED, CONTACT_MISSING, LOCK_SECONDS, NODES,
                                             TABLES, Connect, UpkeepRefused, epoch, fetch, is_whole, or_busy,
                                             required_scope, wait_at_most)
from cogno_engram.map_upkeep.said import SearchName, name_is
from cogno_engram.types import audience_for

_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,62}")

#: The longest a copy may be kept, in days.
MAX_DAYS = 3650


def identifier(name: object) -> str:
    """``name`` when it can stand in a statement as the name of a table or a column; else a ``ValueError``."""
    if not isinstance(name, str) or _IDENTIFIER.fullmatch(name) is None:
        raise ValueError("not a plain name of a table or a column")
    return name


def family_of(run: str) -> str:
    """What kind of change a run was: the word before its ``:``, ``""`` for a clean-up."""
    return run.partition(":")[0] if ":" in run else ""


class UndoRows:
    """:class:`~cogno_engram.map_upkeep.UndoCopy` over ``table``.

    ``scope_column`` is the column that says whose row it is, and ``index`` the name of the index
    :meth:`prepare` creates, both for a table that is already there under other names. ``lock_seconds`` is
    how long the ones asked outside a change (:meth:`prepare`, :meth:`forget_contact`, :meth:`expire`) wait
    for the table, which all the companies share, before they are ``busy``."""

    def __init__(self, table: str, *, scope_column: str = "scope", index: str = "",
                 lock_seconds: int = LOCK_SECONDS) -> None:
        self._table, self._owner = identifier(table), identifier(scope_column)
        self._index = identifier(index or f"idx_{table}_run"[:63])
        if not is_whole(lock_seconds, 1, 3600):       # zero is «for ever» to the server
            raise ValueError("lock_seconds is a whole number from 1 to 3600")
        self._lock_seconds = lock_seconds

    @asynccontextmanager
    async def _in_time(self, conn: Any) -> "AsyncIterator[None]":
        """One transaction, or a savepoint of the caller's, where no lock is waited for longer than that."""
        async with conn.transaction():
            await wait_at_most(conn, self._lock_seconds)
            yield

    @or_busy
    async def prepare(self, conn: Any) -> None:
        """Create the table and its index when they are not there. It waits for whoever is writing the table
        also when they are."""
        async with self._in_time(conn):
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self._table} ({self._owner} text NOT NULL, run text NOT NULL, "
                "kind text NOT NULL, gone boolean NOT NULL, stored jsonb NOT NULL, "
                "created_at timestamptz NOT NULL DEFAULT now())")
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {self._index} ON {self._table} "
                               f"({self._owner}, run)")

    async def keep(self, conn: Any, scope: str, run: str, table: str, gone: "Mapping[int, bool]") -> None:
        graph = _graph_table(table)
        await conn.execute(
            f"INSERT INTO {self._table} ({self._owner}, run, kind, gone, stored) "
            f"SELECT r.scope, %s, %s, r.id = ANY(%s), to_jsonb(r) FROM {graph} r "
            "WHERE r.scope = %s AND r.id = ANY(%s)",
            (run, graph, sorted(i for i, deleted in gone.items() if deleted), scope, sorted(gone)))

    async def held(self, conn: Any, scope: str, run: str, table: str) -> "dict[int, bool]":
        graph = _graph_table(table)
        return {int(i): bool(gone) for i, gone in await fetch(
            conn, f"SELECT r.id, c.gone FROM {self._table} c JOIN {graph} r "
                  "ON r.id = (c.stored->>'id')::bigint "
                  f"WHERE c.{self._owner} = %s AND c.run = %s AND c.kind = %s AND r.scope = %s "
                  "AND c.stored = to_jsonb(r)", (scope, run, graph, scope))}

    async def last_run(self, conn: Any, scope: str, family: str, days: int) -> "Optional[str]":
        found = await fetch(
            conn, f"SELECT max(run) FROM {self._table} WHERE {self._owner} = %s "
                  "AND created_at > now() - make_interval(days => %s) "
                  "AND CASE WHEN strpos(run, ':') > 0 THEN split_part(run, ':', 1) ELSE '' END = %s",
            (scope, days, family))
        return found[0][0] if found else None

    async def rows(self, conn: Any, scope: str, run: str, table: str) -> "list[tuple[bool, dict[str, Any]]]":
        return [(bool(gone), dict(stored)) for gone, stored in await fetch(
            conn, f"SELECT gone, stored FROM {self._table} WHERE {self._owner} = %s AND run = %s "
                  "AND kind = %s ORDER BY gone, (stored->>'id')::bigint",
            (scope, run, _graph_table(table)))]

    async def drop(self, conn: Any, scope: str, run: str) -> int:
        cur = await conn.execute(f"DELETE FROM {self._table} WHERE {self._owner} = %s AND run = %s",
                                 (scope, run))
        return int(cur.rowcount or 0)

    @or_busy
    async def forget_contact(self, conn: Any, scope: str, contacts: "Sequence[str]", *, name: str = "",
                             id_pattern: "Optional[str]" = None,
                             search_name: "Optional[SearchName]" = None) -> int:
        """Take out of the copy every row that names ONE contact, and answer how many went: a row they
        stamped (``attributes.identity_id``) or that only they may read (its audience), and a node called
        ``name``. Part of erasing a person, on the caller's connection and in its transaction.

        ``contacts`` are the spellings of their one id. ``id_pattern`` is a regular expression that also
        finds the id inside the rest of a row; the database runs it, so it is written as both Python and
        Postgres read it. One that finds something in an empty text would take every row of the company,
        and is refused. ``search_name`` says which labels are ``name``
        (:class:`~cogno_engram.map_upkeep.said.SearchName`); without it only the same label is."""
        owner, ids = required_scope(scope), contact_ids(contacts)
        finds_something_only(id_pattern)
        async with self._in_time(conn):
            labels = await self._labels_of(conn, owner, name, search_name)
            cur = await conn.execute(
                f"DELETE FROM {self._table} WHERE {self._owner} = %s AND ("
                "stored->'attributes'->>'identity_id' = ANY(%s) OR stored->>'audience' = ANY(%s) "
                "OR (%s::text IS NOT NULL AND (stored - 'embedding')::text ~ %s::text) "
                "OR (kind = %s AND stored->>'label' = ANY(%s)))",
                (owner, ids, [audience_for(u) for u in ids], id_pattern, id_pattern, NODES, labels))
        return int(cur.rowcount or 0)

    async def _labels_of(self, conn: Any, scope: str, name: str,
                         search_name: "Optional[SearchName]") -> "list[str]":
        wanted = " ".join(name.split()) if isinstance(name, str) else ""
        if len(wanted) < 2:                       # one letter is not somebody's name
            return []
        labels = [str(label) for label, in await fetch(
            conn, f"SELECT DISTINCT stored->>'label' FROM {self._table} WHERE {self._owner} = %s "
                  "AND kind = %s", (scope, NODES)) if label]
        return await asyncio.to_thread(
            lambda: [label for label in labels if name_is(search_name, wanted, label) is True])

    @or_busy
    async def expire(self, conn: Any, *, now: float, days: int) -> int:
        """Delete the copies older than ``days``, whoever they belong to, and answer how many went. The
        one statement here with no scope: it asks for a date alone. The cut is the EARLIER of what
        ``now`` gives and what the database's own clock gives, so a clock that runs ahead takes nothing."""
        if not is_whole(days, 1, MAX_DAYS):
            raise ValueError("days is a whole number from 1 up")
        cut = epoch(now) - days * 86400
        async with self._in_time(conn):
            cur = await conn.execute(
                f"DELETE FROM {self._table} WHERE created_at < to_timestamp(%s) "
                "AND created_at < now() - make_interval(secs => %s)", (cut, float(days * 86400)))
        return int(cur.rowcount or 0)


def expiry_rider(connect: Connect, copy: UndoRows, *, days: int) -> "Callable[[float], Awaitable[int]]":
    """:meth:`UndoRows.expire` as a rider of ``tombstones.sweep_forever``."""
    if not is_whole(days, 1, MAX_DAYS):
        raise ValueError("days is a whole number from 1 up")

    async def undo_copy_expiry(now: float) -> int:
        async with connect() as conn:
            await copy.prepare(conn)
            return await copy.expire(conn, now=now, days=days)

    return undo_copy_expiry


def _graph_table(table: str) -> str:
    if table not in TABLES:
        raise UpkeepRefused(COPY_FAILED, "only the rows of the graph are copied")
    return table


def contact_ids(contacts: object) -> "list[str]":
    """The spellings of ONE contact's id, or a refusal: a blank one names nobody, and its audience is every
    relation the company has not classified. The spaces around an id are not a part of it («ada » pasted
    from a list is «ada»), and what was typed stays a spelling too."""
    given = [u for u in contacts if isinstance(u, str) and u.strip()] \
        if isinstance(contacts, Iterable) and not isinstance(contacts, (str, bytes)) else []
    ids = list(dict.fromkeys(spelling for u in given for spelling in (u.strip(), u)))
    if not ids:
        raise UpkeepRefused(CONTACT_MISSING, "a contact is named by the list of their ids")
    return ids


def finds_something_only(pattern: "Optional[str]") -> None:
    """Refuse the pattern of an id that cannot be read, or that finds the id in a text with nothing in it."""
    if pattern is None:
        return
    try:
        empty = not isinstance(pattern, str) or re.search(pattern, "") is not None
    except re.error:
        empty = True
    if empty:
        raise UpkeepRefused(BAD_PATTERN, "the pattern of an id cannot be read, or finds it everywhere")
