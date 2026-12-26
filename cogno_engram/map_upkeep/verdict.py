"""«This relation is wrong»: one person's verdict on one relation of the knowledge graph.

**Rejecting, not deleting.** The store's upsert never moves a rejected row, so the next extraction that
says the same thing does not bring it back; a deleted row would be written again. ``right=True`` is the
way back.

**By the row's id, not by name.** Two nodes may share a label, which is the case of the twins a clean-up
exists for. The status vocabulary is the library's (``types.require_edge_status``).

**Only a JSON boolean is a verdict.** ``True`` accepts and ``False`` rejects. A word, a number and
``None`` are neither, and are refused.

A door where a model typed what the person confirmed sends the relation as well (``expect=(source,
relation, target)``): when it is not the one stored under that id, nothing changes.

**The line of the trail is the mark.** A clean-up spares a relation whose last verdict was «right», and
that line is the only place it is written. So it is written in the verdict's own transaction: when it
cannot be, nothing changes and the person is not told it did."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

from cogno_engram.map_upkeep._common import (EDGE_CHANGED, EDGE_MISSING, UNKNOWN_VERDICT, UNREADABLE, Connect,
                                             Trail, TrailEntry, UpkeepRefused, fetch, is_whole, lock_graph,
                                             needs_trail, or_busy, record_first, required_scope)
from cogno_engram.map_upkeep.said import SearchName, name_is, words
from cogno_engram.types import EDGE_ACCEPTED, EDGE_REJECTED, require_edge_status
from cogno_engram.write_loss import scope_digest

logger = logging.getLogger("cogno_engram.map_upkeep")

ACTION_VERDICT = "graph.edge_verdict"

#: How many names of a graph a search is given to choose from, the oldest first.
MAX_NAMES = 20_000
_MAX_ID = 2 ** 63 - 1
_ID = re.compile(r"[0-9]{1,19}")

_EDGE = ("SELECT s.label, e.relation, t.label, e.status FROM knowledge_edges e "
         "JOIN knowledge_nodes s ON s.id = e.source_id JOIN knowledge_nodes t ON t.id = e.target_id "
         "WHERE e.scope = %s AND e.id = %s FOR UPDATE OF e")
_FIND = ("SELECT e.id, s.label, e.relation, t.label, e.status FROM knowledge_edges e "
         "JOIN knowledge_nodes s ON s.id = e.source_id JOIN knowledge_nodes t ON t.id = e.target_id "
         "WHERE e.scope = %s AND (e.source_id = ANY(%s) OR e.target_id = ANY(%s)) "
         "ORDER BY e.id DESC LIMIT %s")


def _edge_number(edge_id: object) -> int:
    """The id of a row, as a number or as its digits, or a refusal. ``True`` is not 1 and 7.9 is not 7."""
    if isinstance(edge_id, str) and _ID.fullmatch(edge_id.strip()):
        edge_id = int(edge_id)
    if not isinstance(edge_id, int) or not is_whole(edge_id, 1, _MAX_ID):
        raise UpkeepRefused(EDGE_MISSING)
    return edge_id


def _expected(expect: "tuple[str, str, str]", row: Any, search_name: "Optional[SearchName]") -> bool:
    if not isinstance(expect, (tuple, list)) or len(expect) != 3 \
            or not all(isinstance(x, str) for x in expect):
        return False
    return words(expect[1]) == words(row[1]) and all(
        name_is(search_name, expect[i], row[i]) is True for i in (0, 2))


@or_busy
async def set_verdict(conn: Any, scope: str, edge_id: Any, right: bool, *, trail: "Optional[Trail]",
                      actor: str, expect: "Optional[tuple[str, str, str]]" = None,
                      search_name: "Optional[SearchName]" = None) -> "dict[str, Any]":
    """Say that one relation of this company is right (``True``) or wrong (``False``). ``search_name``
    says when a name of ``expect`` is the one stored
    (:class:`~cogno_engram.map_upkeep.said.SearchName`); without it only the same name is."""
    scope, written = required_scope(scope), needs_trail(trail)
    if right is not True and right is not False:
        raise UpkeepRefused(UNKNOWN_VERDICT)
    status = require_edge_status(EDGE_ACCEPTED if right is True else EDGE_REJECTED)
    number = _edge_number(edge_id)
    async with conn.transaction():
        await lock_graph(conn, one_row=True)      # before the row: a clean-up takes them in this order too
        found = await fetch(conn, _EDGE, (scope, number))
        if not found:
            raise UpkeepRefused(EDGE_MISSING)
        if expect is not None and not _expected(expect, found[0], search_name):
            raise UpkeepRefused(EDGE_CHANGED)
        changed = found[0][3] != status
        await record_first(written, conn, TrailEntry(scope, ACTION_VERDICT, actor, f"knowledge_edge:{number}",
                                                     {"status": status, "changed": changed}))
        if changed:
            await conn.execute("UPDATE knowledge_edges SET status = %s WHERE scope = %s AND id = %s",
                               (status, scope, number))
    return {"edge_id": number, "status": status, "changed": changed}


@or_busy
async def find(conn: Any, scope: str, name: str, *, limit: int,
               search_name: "Optional[SearchName]" = None) -> "dict[str, Any]":
    """The relations with ``name`` at one of the ends, rejected ones included: the ids a verdict takes,
    and the way back to a rejected one. At most ``limit``, the newest first, and ``more`` when there are
    others.

    ``search_name`` is given every name of this company's graph and says which are ``name`` or may be:
    this only reads, so what it is not sure of is shown too. Without it only the same name is found."""
    scope, asked = required_scope(scope), " ".join(name.split()) if isinstance(name, str) else ""
    if not is_whole(limit, 1, 1000):
        raise ValueError("limit is a whole number from 1 to 1000")
    if len(asked) < 2:
        return {"relations": [], "more": False}
    if search_name is None:
        nodes = [i for i, in await fetch(
            conn, "SELECT id FROM knowledge_nodes WHERE scope = %s AND label = %s", (scope, asked))]
        unread = False
    else:
        names = await fetch(
            conn, "SELECT id, label FROM knowledge_nodes WHERE scope = %s ORDER BY id LIMIT %s",
            (scope, MAX_NAMES + 1))
        unread = len(names) > MAX_NAMES
        nodes = await asyncio.to_thread(_named, search_name, asked, names[:MAX_NAMES])
    rows = await fetch(conn, _FIND, (scope, nodes, nodes, limit + 1)) if nodes else []
    return {"relations": [{"edge_id": r[0], "source": r[1], "relation": r[2], "target": r[3], "status": r[4]}
                          for r in rows[:limit]],
            "more": unread or len(rows) > limit}


def _named(search_name: SearchName, asked: str, names: "list[Any]") -> "list[int]":
    """The nodes the search is sure of, or offers. Only an id it was given counts."""
    given = {str(i): i for i, _ in names}
    try:
        found = search_name(asked, [(str(i), label) for i, label in names], said="")
        ids = [option.id for option in ([found.chosen] if found.chosen is not None else found.options)]
        return sorted({given[i] for i in ids if i in given})
    except Exception:                             # noqa: BLE001 — an exception could quote the name
        raise UpkeepRefused(UNREADABLE, "the search by name gave no answer") from None


class GraphVerdicts:
    """The verdict and the search on the graph's database, one connection per call. Every door of an
    application calls THIS, so the refusals, the line of the trail and the log line are one."""

    def __init__(self, connect: Connect, *, trail: "Optional[Trail]", max_found: int,
                 search_name: "Optional[SearchName]" = None) -> None:
        self._connect, self._trail, self._max = connect, trail, max_found
        self._search = search_name

    async def set(self, scope: str, edge_id: Any, right: bool, *, actor: str,
                  expect: "Optional[tuple[str, str, str]]" = None) -> "dict[str, Any]":
        try:
            graph = required_scope(scope)
            needs_trail(self._trail)
            async with self._connect() as conn:
                out = await set_verdict(conn, graph, edge_id, right, trail=self._trail, actor=actor,
                                        expect=expect, search_name=self._search)
        except UpkeepRefused as refusal:
            logger.info("stage=map_upkeep event=graph_verdict_refused scope_sha=%s reason=%s",
                        scope_digest(scope if isinstance(scope, str) else ""), refusal.reason)
            raise
        logger.info("stage=map_upkeep event=graph_verdict scope_sha=%s edge=%d status=%s changed=%s",
                    scope_digest(graph), out["edge_id"], out["status"], out["changed"])
        return out

    async def find(self, scope: str, name: str) -> "dict[str, Any]":
        graph = required_scope(scope)
        async with self._connect() as conn:
            return await find(conn, graph, name, limit=self._max, search_name=self._search)
