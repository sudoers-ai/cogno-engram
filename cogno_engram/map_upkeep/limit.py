"""How many SUBJECTS a persona keeps in the company's knowledge graph, and what leaves past that.

A subject is a node of the types the caller names (:class:`LimitRules`). A person or an animal is never
one. A subject is a persona's while one of its relations carries that persona's mark (:class:`Marks`)
and is not rejected; one that two personas learned counts for both. Two kinds of relation are nobody's
excess, so they are not counted and do not leave: the company's (no persona signed it, or it was there
before one did) and one whose last verdict was «right»: a person decided.

:func:`trim` brings each persona back to its limit:

1. first the subjects nobody mentioned for ``stale_days`` days, the longest untouched first;
2. then the least used: the fewest relations of that persona, then the longest untouched.

Leaving means losing that persona's mark. A relation with no mark left is deleted, and so is a subject
with no relation left: what another persona learned, the company's, and a rejection stay. :func:`plan`
decides it over plain rows; :func:`trim` reads, copies, writes down and only then changes.

**The copy** is the clean-up's, in the same transaction, under runs of its own family, so that the undo
of a clean-up never takes one for its own: ``cleanup.undo(…, family=LIMIT)`` puts the last one back. The
next night trims again: raise the limit before undoing.

**Never in a turn.** :class:`NightlyLimit` is one step of a loop the caller runs, once a night per company."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from cogno_engram.map_upkeep._common import (BAD_CLOCK, BAD_LIMIT, EDGES, NODES, PLAN_CHANGED, Connect,
                                             Touched, Trail, TrailEntry, UndoCopy, UpkeepRefused, fetch,
                                             is_whole, keep_first, lock_graph, marked_right, needs_copy,
                                             needs_trail, or_busy, record_first, refuse_foreign,
                                             required_scope, still_marked)
from cogno_engram.map_upkeep.cleanup import LIMIT, new_run
from cogno_engram.map_upkeep.undo_rows import MAX_DAYS
from cogno_engram.types import EDGE_REJECTED, NODE_TYPES_KEPT_APART
from cogno_engram.write_loss import scope_digest

logger = logging.getLogger("cogno_engram.map_upkeep")

ACTION_LIMIT = "graph.limit"

#: The largest limit there may be. Past it a number is a mistake, and not a persona that keeps everything.
MAX_LIMIT = 1_000_000

_KEY = re.compile(r"_[A-Za-z0-9_]{1,40}")


@dataclass(frozen=True)
class Marks:
    """How a relation says who learned it, in its attributes: the key ``prefix`` + the persona's id.
    ``company`` is the key that makes a relation the company's, whoever repeats it afterwards. Both
    begin with ``_``, so neither is ever rendered into a prompt (``types.rendered_attributes``)."""
    prefix: str
    company: str

    def __post_init__(self) -> None:
        if not all(isinstance(key, str) and _KEY.fullmatch(key) for key in (self.prefix, self.company)) \
                or self.company.startswith(self.prefix):
            raise ValueError("a mark is a key that begins with _, and the company's is not a persona's")

    def of(self, attributes: Any) -> "frozenset[str]":
        """The personas a relation answers to. NOBODY for the company's own, whatever marks it gained
        since."""
        if not isinstance(attributes, Mapping) or attributes.get(self.company):
            return frozenset()
        return frozenset(str(k)[len(self.prefix):] for k in attributes if str(k).startswith(self.prefix))

    def key(self, persona: str) -> str:
        return self.prefix + persona


@dataclass(frozen=True)
class LimitRules:
    """What a subject is and when it is untouched. No default: both say what may be deleted."""
    marks: Marks
    #: The node types that count. A person or an animal cannot be one.
    subject_types: "tuple[str, ...]"
    #: A subject nobody mentioned for longer than this leaves before any other.
    stale_days: int

    def __post_init__(self) -> None:
        types = self.subject_types
        if not isinstance(types, tuple) or not types or not all(isinstance(t, str) and t for t in types) \
                or set(types) & set(NODE_TYPES_KEPT_APART):
            raise ValueError("subject_types is a tuple of node types with no person and no animal in it")
        if not is_whole(self.stale_days, 1, MAX_DAYS):
            raise ValueError(f"stale_days is a whole number from 1 to {MAX_DAYS}")


@dataclass(frozen=True)
class Plan:
    """What a trim does. ``unmark``: the personas each relation loses; ``gone``: the relations with no
    mark left; ``subjects``: the nodes that lost a relation; ``held`` and ``left``: how many subjects
    each persona has and gives up."""
    unmark: "dict[int, frozenset[str]]"
    gone: "tuple[int, ...]"
    subjects: "tuple[int, ...]"
    held: "dict[str, int]"
    left: "dict[str, int]"


def checked_limits(limits: "Mapping[str, int]") -> "dict[str, int]":
    """``persona → limit``, or a refusal. A limit is a whole number from 1 up: zero or less would take
    everything a persona learned, and what is not a number is neither «none» nor «no limit»."""
    if not isinstance(limits, Mapping) or not all(
            isinstance(p, str) and p.strip() and is_whole(n, 1, MAX_LIMIT) for p, n in limits.items()):
        raise UpkeepRefused(BAD_LIMIT, "a limit is a whole number from 1 up, for a persona with an id")
    return dict(limits)


def plan(subjects: "Mapping[int, datetime]", edges: "Iterable[tuple[int, int, int, Iterable[str]]]",
         limits: "Mapping[str, int]", *, stale_days: int, now: datetime) -> Plan:
    """``subjects``: node id → when it was last mentioned. ``edges``: ``(id, source, target, personas)``. A
    persona that is not in ``limits`` loses nothing. ``now`` carries its zone."""
    limits = checked_limits(limits)
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise UpkeepRefused(BAD_CLOCK, "now is a moment with its zone")
    ends: "dict[int, list[int]]" = {}
    marks: "dict[int, set[str]]" = {}
    for edge, source, target, personas in edges:
        ends[edge] = [n for n in {source, target} if n in subjects]
        marks[edge] = set(personas)
    cut = now - timedelta(days=stale_days)
    unmark: "dict[int, set[str]]" = defaultdict(set)
    held: "dict[str, int]" = {}
    left: "dict[str, int]" = {}
    for persona, limit in limits.items():
        mine: "dict[int, set[int]]" = defaultdict(set)
        for edge, nodes in ends.items():
            if persona in marks[edge]:
                for node in nodes:
                    mine[node].add(edge)
        held[persona] = len(mine)

        def order(node: int) -> "tuple[Any, ...]":
            when = subjects[node]
            return (0, 0, when, node) if when < cut else (1, len(mine[node]), when, node)

        for node in sorted(mine, key=order) if len(mine) > limit else ():
            if len(mine) <= limit:
                break
            for edge in mine.pop(node, ()):       # empty: it left with a relation of another one
                marks[edge].discard(persona)
                unmark[edge].add(persona)
                for other in ends[edge]:
                    if other in mine:
                        mine[other].discard(edge)
                        if not mine[other]:
                            del mine[other]
        left[persona] = held[persona] - len(mine)
    return Plan({e: frozenset(p) for e, p in unmark.items()},
                tuple(sorted(e for e in unmark if not marks[e])),
                tuple(sorted({n for e in unmark for n in ends[e]})), held, left)


# ── over the rows ────────────────────────────────────────────────────────────────────────

_NODES = ("SELECT id, updated_at FROM knowledge_nodes WHERE scope = %s AND node_type = ANY(%s) "
          "ORDER BY id")
_EDGES = ("SELECT id, source_id, target_id, attributes FROM knowledge_edges WHERE scope = %s "
          f"AND status <> '{EDGE_REJECTED}' AND strpos(attributes::text, %s) > 0 ORDER BY id")
#: Of the subjects that lose a relation, the ones left with none.
_BARE = ("SELECT n.id FROM knowledge_nodes n WHERE n.scope = %s AND n.id = ANY(%s) AND NOT EXISTS "
         "(SELECT 1 FROM knowledge_edges e WHERE (e.source_id = n.id OR e.target_id = n.id) "
         "AND e.id <> ALL(%s)) ORDER BY n.id")


async def _read_plan(conn: Any, scope: str, limits: "Mapping[str, int]", rules: LimitRules,
                     right: "set[int]", now: datetime) -> Plan:
    subjects = {i: when for i, when in await fetch(conn, _NODES, (scope, list(rules.subject_types)))}
    edges = [(i, s, t, rules.marks.of(a))
             for i, s, t, a in await fetch(conn, _EDGES, (scope, f'"{rules.marks.prefix}')) if i not in right]
    return plan(subjects, edges, limits, stale_days=rules.stale_days, now=now)


@or_busy
async def trim(conn: Any, scope: str, limits: "Mapping[str, int]", *, rules: LimitRules,
               copy: "Optional[UndoCopy]", trail: "Optional[Trail]", actor: str,
               now: "Optional[datetime]" = None) -> "dict[str, int]":
    """Bring the personas of one company back to their limits. Returns counts, zeros when nobody is
    over. The graph is locked only when there is something to do, and nothing leaves it before the copy
    is confirmed and the trail is written."""
    scope, kept, written = required_scope(scope), needs_copy(copy), needs_trail(trail)
    limits, now = checked_limits(limits), now or datetime.now(timezone.utc)
    right = await marked_right(written, conn, scope)
    if not (await _read_plan(conn, scope, limits, rules, right, now)).unmark:
        return {"personas": 0, "subjects": 0, "nodes": 0, "edges": 0}
    async with conn.transaction():
        await lock_graph(conn)
        await refuse_foreign(conn, scope)
        right = await marked_right(written, conn, scope)
        todo = await _read_plan(conn, scope, limits, rules, right, now)
        gone, touched = set(todo.gone), {n for n in todo.subjects}
        bare = [i for i, in await fetch(conn, _BARE, (scope, sorted(touched), sorted(gone)))]
        leaving: Touched = {NODES: {i: True for i in bare}, EDGES: {i: i in gone for i in todo.unmark}}
        out = {"personas": sum(1 for n in todo.left.values() if n), "subjects": sum(todo.left.values()),
               "nodes": len(bare), "edges": len(gone)}
        await keep_first(kept, conn, scope, new_run(LIMIT), leaving)
        await record_first(written, conn, TrailEntry(scope, ACTION_LIMIT, actor, "knowledge_graph", out))
        done = 0
        for edge, personas in todo.unmark.items():
            cur = await conn.execute(
                "UPDATE knowledge_edges SET attributes = attributes - %s::text[] "
                "WHERE scope = %s AND id = %s",
                ([rules.marks.key(p) for p in sorted(personas)], scope, edge))
            done += int(cur.rowcount or 0)
        edges = {i for i, in await fetch(
            conn, "DELETE FROM knowledge_edges WHERE scope = %s AND id = ANY(%s) RETURNING id",
            (scope, sorted(gone)))}
        nodes = {i for i, in await fetch(
            conn, "DELETE FROM knowledge_nodes n WHERE n.scope = %s AND n.id = ANY(%s) AND NOT EXISTS "
                  "(SELECT 1 FROM knowledge_edges e WHERE e.source_id = n.id OR e.target_id = n.id) "
                  "RETURNING n.id", (scope, sorted(touched)))}
        if (done, edges, nodes) != (len(todo.unmark), gone, set(bare)):
            raise UpkeepRefused(PLAN_CHANGED, "what left is not what was copied")
        await still_marked(written, conn, scope, right)
    return out


# ── when it runs ─────────────────────────────────────────────────────────────────────────

class NightlyLimit:
    """:func:`trim` over every company, for a loop of the caller's: :meth:`step` is one round.

    ``armed`` is asked on every round, and only the literal ``True`` lets it run. ``window`` is ``(first
    hour, the hour it ends)`` of the clock ``now`` reads. ``companies`` answers the scopes to visit and
    ``limits_of`` the limit of each persona of one of them. ``actor`` is what the trail calls a change
    that nobody asked for."""

    def __init__(self, connect: Connect, *, rules: LimitRules, copy: "Optional[UndoCopy]",
                 trail: "Optional[Trail]", companies: "Callable[[], Awaitable[Iterable[str]]]",
                 limits_of: "Callable[[str], Awaitable[Mapping[str, int]]]", armed: "Callable[[], bool]",
                 window: "tuple[int, int]", now: "Callable[[], datetime]", actor: str) -> None:
        if not (isinstance(window, tuple) and len(window) == 2 and all(is_whole(h, 0, 24) for h in window)
                and window[0] < window[1]):
            raise ValueError("window is two whole hours from 0 to 24, the first before the second")
        self._connect, self._rules, self._copy, self._trail = connect, rules, copy, trail
        self._companies, self._limits_of, self._armed = companies, limits_of, armed
        self._window, self._now, self._actor = window, now, actor
        self._done: "set[tuple[str, str]]" = set()       # (company, day)

    @or_busy
    async def _trim(self, scope: str) -> "dict[str, int]":
        copy = needs_copy(self._copy)
        needs_trail(self._trail)
        limits = checked_limits(await self._limits_of(scope))
        async with self._connect() as conn:
            await copy.prepare(conn)
            return await trim(conn, scope, limits, rules=self._rules, copy=copy, trail=self._trail,
                              actor=self._actor)

    async def step(self) -> int:
        """One round; returns how many subjects left. A company that fails (its limits cannot be read,
        the graph is busy, there is no copy) keeps everything and is tried again on the next round."""
        now = self._now()
        if self._armed() is not True or not self._window[0] <= now.hour < self._window[1]:
            return 0
        day, total = now.date().isoformat(), 0
        self._done = {k for k in self._done if k[1] == day}
        for scope in await self._companies():
            if not isinstance(scope, str) or not scope.strip() or (scope, day) in self._done:
                continue
            why = ""
            try:
                out = await self._trim(scope)
            except UpkeepRefused as refusal:
                why = refusal.reason
            except Exception as exc:              # noqa: BLE001 — one company never costs the others
                why = type(exc).__name__
            if why:
                logger.warning("stage=map_upkeep event=graph_limit_failed scope_sha=%s error=%s",
                               scope_digest(scope), why)
                continue
            self._done.add((scope, day))
            if out["subjects"]:
                total += out["subjects"]
                logger.info("stage=map_upkeep event=graph_limit scope_sha=%s personas=%d subjects=%d "
                            "nodes=%d edges=%d", scope_digest(scope), out["personas"], out["subjects"],
                            out["nodes"], out["edges"])
        return total
