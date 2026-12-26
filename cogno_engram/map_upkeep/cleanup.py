"""One clean-up of a company's knowledge graph: simulate, apply, undo. Nothing here runs by itself.

What it removes, in one transaction and in this order:

1. relations between two PEOPLE: one that says they are the same person goes, and so does one that no
   stored message of the contact it came from says (:mod:`~cogno_engram.map_upkeep.said`, the rule an
   extraction enters by). When it cannot be told (the conversation is not stored, nobody can say what
   the contact is called) it is NOT judged: it stays, and is counted. One whose last verdict was «right»
   stays too, and is counted as said. A rejected one stays: the row is what keeps a later extraction
   from writing it again;
2. the list of LOOSE nodes is fixed next: no edge, not a person or an animal, untouched for ``loose_days``
   days. Merging renews a node's date, so asking later would miss some;
3. nodes that are a VALUE (a price, a date, an hour, a duration) or a bare GENERIC word
   (``graph_durability.is_non_entity``), with or without edges, their edges with them. Never a person or
   an animal;
4. edges from a node to itself;
5. TWINS, one label under several types, merged by the library's own rule
   (``fold_migration.merge_fold_collisions(across_types=True)``): a person takes a bare CONCEPT of the
   same name and stays apart from any other type. When two contacts of the company share a full name, or
   nobody can say whether they do, a label that names a person is left alone (``people_merged: false``).
   A first name is never merged into a full name: they are two labels;
6. the nodes of the loose list, except one that absorbed a recent twin or gained an edge.

**Simulate is the real run, rolled back**, so its numbers are the ones applying gives. It returns a
``code`` (:func:`make_code`) with the two totals, the minute it was issued and a digest of what the run
does. :func:`apply` runs on the same clock and refuses when the code is missing (``plan_missing``),
older than ``plan_minutes`` (``plan_expired``) or no longer what the run does (``plan_changed``):
simulate again.

**Nothing leaves before it is copied and written down.** Under the lock, :func:`apply` first REHEARSES
the run and rolls it back, which says exactly which rows leave or change. Those rows are copied, the
copy is read back and compared with the graph, the trail writes its line, and only then the run is made.
It has to do what the rehearsal did, row by row, or all of it is rolled back. With no copy, with no
trail, or when either fails, nothing is deleted.

What the contacts wrote is read and compared with the relations BEFORE the lock on the two tables of the
graph (:func:`hear`), one page of messages at a time and off the event loop; under it only the rows and
the marks are read again. So is what the personas' rules would count
(:mod:`~cogno_engram.map_upkeep.preview`).

**Undo** puts back, by id, the rows of the last run kept in the copy. What the graph learned about OTHER
rows in between stays. A node that was only changed goes back to what it was, an edge to its two ends (a
rejection made since stays); a node whose label was written again lends its edges to the new row. The
run then leaves the copy, with the rows that could not be put back: they are counted (``not_restored``).

Every statement carries the company's scope. The trail and the log carry numbers, never a label; the
``sample`` of a simulation is made of this library's own closed words, of shapes (``99/99/9999``) and of
type counts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional, Protocol

from cogno_engram.fold_migration import merge_fold_collisions
from cogno_engram.graph_durability import is_non_entity, is_value_label
from cogno_engram.map_upkeep._common import (BUSY, COPY_FAILED, EDGES, EMPTIED, NODES, NOTHING_TO_UNDO,
                                             PLAN_CHANGED, PLAN_EXPIRED, PLAN_MISSING, TABLES, UNREADABLE,
                                             Connect, Touched, Trail, TrailEntry, UndoCopy, UpkeepRefused,
                                             carrier_failed, epoch, fetch, is_whole, keep_first, lock_graph,
                                             marked_right, needs_copy, needs_trail, numbers_only, or_busy,
                                             record_first, refuse_foreign, required_scope, still_marked,
                                             still_open)
from cogno_engram.map_upkeep.said import Ends, ProofRules, is_sameness
from cogno_engram.map_upkeep.undo_rows import MAX_DAYS, identifier
from cogno_engram.textfold import fold
from cogno_engram.types import EDGE_REJECTED, NODE_TYPES_KEPT_APART, audience_for
from cogno_engram.write_loss import scope_digest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from cogno_engram.map_upkeep.preview import Preview

logger = logging.getLogger("cogno_engram.map_upkeep")

#: The families of runs in the copy. The undo of one never picks a run of another.
CLEANUP, LIMIT, PURGE = "", "limit", "purge"
FAMILIES = (CLEANUP, LIMIT, PURGE)

ACTION_CLEANUP, ACTION_UNDO = "graph.cleanup", "graph.undo"

#: The categories of a simulation, in the order they are reported.
CATEGORIES = ("unsaid_edges", "same_person_edges", "value_nodes", "value_edges", "generic_nodes",
              "generic_edges", "self_edges", "merged_nodes", "merged_edges", "loose_nodes")

#: Messages read at a time.
PAGE = 500


# ── what the caller says ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CleanupRules:
    """The numbers of a clean-up. None has a default: how long a node may sit untouched, and for how long a
    deletion can be undone, are decisions of whoever owns the data."""
    #: A node with no edge, untouched for longer than this, is loose.
    loose_days: int
    #: For how long :func:`undo` may still pick a run. The copies past it are for ``UndoRows.expire``.
    undo_days: int
    #: For how long the code of a simulation may be applied.
    plan_minutes: int
    #: How many examples of each kind a simulation shows.
    sample: int

    def __post_init__(self) -> None:
        for name, high in (("loose_days", MAX_DAYS), ("undo_days", MAX_DAYS), ("plan_minutes", 1440),
                           ("sample", 100)):
            if not is_whole(getattr(self, name), 1, high):
                raise ValueError(f"{name} is a whole number from 1 to {high}")


@dataclass(frozen=True)
class ContactScopes:
    """How the caller writes the scope of ONE contact's conversations, which this library never parses.

    ``prefix(scope)`` is what the scope of every contact of the company begins with and no other company's
    does (``"acme"`` → ``"acme/"``); what follows it is the contact's id. ``contact_of(scope)`` is that id."""
    prefix: "Callable[[str], str]"
    contact_of: "Callable[[str], str]"

    def of(self, scope: str) -> str:
        """The prefix for ``scope``, or a refusal: the bare scope would also read the conversations of a
        company whose name begins with it."""
        prefix = self.prefix(scope)
        if not isinstance(prefix, str) or not prefix.startswith(scope) or prefix == scope \
                or prefix[-1].isalnum():
            raise UpkeepRefused(UNREADABLE, "the prefix does not single out the contacts of one company")
        return prefix


class Directory(Protocol):
    """What the caller knows of the contacts of a company. Both are read on ``conn``."""

    async def names(self, conn: Any, scope: str) -> "Mapping[str, str]":
        """Contact id → the name of their own, for the contacts that have one."""
        ...

    async def shared_names(self, conn: Any, scope: str) -> int:
        """How many full names more than one contact has: then a label does not say which person it is."""
        ...


@dataclass(frozen=True)
class CleanupParts:
    """What a clean-up works with. No run goes without a ``trail``, a simulation included: it says what a
    person marked right. No ``copy``: nothing is applied and nothing undone. No ``directory``, ``scopes``
    or ``proof``: no relation between people leaves for not having been said. No ``directory``: no person
    is merged either."""
    rules: CleanupRules
    copy: "Optional[UndoCopy]" = None
    trail: "Optional[Trail]" = None
    directory: "Optional[Directory]" = None
    scopes: "Optional[ContactScopes]" = None
    proof: "Optional[ProofRules]" = None


# ── the code of a simulation ─────────────────────────────────────────────────────────────

#: Letters only, so no detector reads a run of digits as a phone number or a document.
_LETTERS = str.maketrans("0123456789abcdef", "bcdfghjklmnpqrst")
_DIGITS = str.maketrans("bcdfghjklmnpqrst", "0123456789abcdef")
_CODE = re.compile(r"([0-9]{1,18})n-([0-9]{1,18})e-([b-df-hj-np-t]{1,15})-([b-df-hj-np-t]{12})")


def make_code(nodes: int, edges: int, minute: int, digest: str) -> str:
    """``<nodes that leave>n-<edges that leave>e-<the minute>-<what the run does>``."""
    return f"{nodes}n-{edges}e-{f'{minute:x}'.translate(_LETTERS)}-{digest[:12].translate(_LETTERS)}"


def read_code(code: Any) -> "Optional[tuple[int, int, int]]":
    """``(nodes, edges, minute)`` of a code, or ``None``. What a confirmation shows is read here."""
    found = _CODE.fullmatch(code.strip()) if isinstance(code, str) else None
    return None if found is None else (int(found[1]), int(found[2]),
                                       int(found[3].translate(_DIGITS), 16))


def check_code(code: Any, now: float, *, minutes: int) -> int:
    """The minute the code was issued at, or a refusal."""
    plan = read_code(code)
    if plan is None:
        raise UpkeepRefused(PLAN_MISSING)
    if not is_whole(minutes, 1, 1440) or not 0 <= int(epoch(now) // 60) - plan[2] <= minutes:
        raise UpkeepRefused(PLAN_EXPIRED)
    return plan[2]


# ── what a simulation shows ──────────────────────────────────────────────────────────────

def classify(label: str) -> str:
    """``"value"``, ``"generic"`` or ``""`` (an entity)."""
    if is_value_label(label):
        return "value"
    return "generic" if is_non_entity(label) else ""


def value_shape(label: str) -> str:
    """A value label without its value: every digit becomes a 9."""
    return re.sub(r"\d", "9", fold(str(label), collapse_whitespace=True))


def build_sample(nodes: "list[tuple[str, str, str]]", loose_types: "list[str]", *,
                 size: int) -> "dict[str, Any]":
    """Examples with nobody in them. ``nodes`` is ``(category, label, node_type)`` of the values and generic
    words. A loose or merged label may be anything somebody said, so only types are shown."""
    def top(items: "list[str]") -> "list[str]":
        return [text for text, _ in sorted(Counter(items).items(), key=lambda i: (-i[1], i[0]))][:size]

    return {"values": top([value_shape(label) for cat, label, _ in nodes if cat == "value"]),
            "generic": top([fold(label, collapse_whitespace=True) for cat, label, _ in nodes
                            if cat == "generic"]),
            "loose_by_type": dict(sorted(Counter(loose_types).items()))}


# ── what the messages say of the relations between people ────────────────────────────────

def _is_person(node: str) -> str:
    """A PERSON, or the bare CONCEPT of a person's name the merge is about to join to her."""
    return (f"({node}.node_type = 'PERSON' OR ({node}.node_type = 'CONCEPT' AND EXISTS (SELECT 1 FROM "
            f"knowledge_nodes p WHERE p.scope = {node}.scope AND p.node_type = 'PERSON' "
            f"AND engram_fold(p.label) = engram_fold({node}.label))))")


_PEOPLE_EDGES = (
    "SELECT e.id, s.label, t.label, e.relation, e.source_session, e.audience FROM knowledge_edges e "
    "JOIN knowledge_nodes s ON s.id = e.source_id JOIN knowledge_nodes t ON t.id = e.target_id "
    f"WHERE e.scope = %s AND e.status <> '{EDGE_REJECTED}' AND e.source_id <> e.target_id "
    f"AND {_is_person('s')} AND {_is_person('t')} ORDER BY e.id")
#: Which contact each conversation is, and that the person wrote something in it.
_SESSION_SCOPES = ("SELECT DISTINCT session_id::text, scope FROM turns WHERE session_id = ANY(%s::uuid[]) "
                   "AND starts_with(scope, %s) AND btrim(user_input) <> ''")
_MESSAGES = "SELECT id, user_input FROM turns WHERE scope = %s AND id > %s ORDER BY id LIMIT %s"


def _uuids(values: "list[str]") -> "list[str]":
    out = set()
    for value in values:
        try:
            out.add(str(uuid.UUID(value)))
        except ValueError:                        # no conversation of the store has such an id
            continue
    return sorted(out)


async def contact_names(conn: Any, scope: str, directory: Directory) -> "dict[str, str]":
    """Contact id → name, or a refusal: read as «nobody has a name», an answer that did not come would excuse
    nobody, and what people said of themselves would leave as if it had not been said."""
    try:
        names = await directory.names(conn, scope)
        out = {who: name for who, name in names.items()}
    except Exception as exc:                      # noqa: BLE001
        raise carrier_failed("directory", UNREADABLE, exc) from None
    if not all(isinstance(name, str) for name in out.values()):
        raise UpkeepRefused(UNREADABLE, "the directory answered something that is not a name")
    return out


async def contacts_of(conn: Any, prefix: str, edges: "dict[int, tuple[Any, Any]]") -> "dict[int, set[str]]":
    """Edge id → the scopes whose messages may say it: the conversation it came from, and the contact it
    was first heard from. ``edges``: id → ``(source_session, audience)``. One whose conversation has no
    stored message is absent: it cannot be judged."""
    if not edges:
        return {}
    own = audience_for("x")[:-1]
    scopes_of: "dict[str, set[str]]" = {}
    for session, contact_scope in await fetch(
            conn, _SESSION_SCOPES, (_uuids([str(s or "") for s, _ in edges.values()]), prefix)):
        scopes_of.setdefault(session, set()).add(contact_scope)
    return {i: scopes_of[session] | ({prefix + str(heard)[len(own):]} if str(heard or "").startswith(own)
                                     else set())
            for i, (session, heard) in edges.items() if session in scopes_of}


async def messages_of(conn: Any, contact_scope: str, sql: str = _MESSAGES) -> "AsyncIterator[list[Any]]":
    """The stored turns of one contact, a page at a time, the oldest first. The first column is their id."""
    after = -1
    while True:
        page = await fetch(conn, sql, (contact_scope, after, PAGE))
        if page:
            yield page
        if len(page) < PAGE:
            return
        after = page[-1][0]


async def hear(conn: Any, scope: str, parts: CleanupParts) -> "dict[Any, bool]":
    """What the stored messages say of the relations between people: the row of the edge → was it said. An
    edge that is absent is not judged.

    BEFORE the lock, on purpose. It reads every message of the contacts it judges and compares them word
    by word: under the lock nobody could write the graph meanwhile, and on the event loop nobody would
    be answered. The turns, the directory and the graph are one database."""
    directory, scopes, proof = parts.directory, parts.scopes, parts.proof
    if directory is None or scopes is None or proof is None:
        return {}
    right = await marked_right(needs_trail(parts.trail), conn, scope)
    rest = [e for e in await fetch(conn, _PEOPLE_EDGES, (scope,))
            if e[0] not in right and not is_sameness(e[3])]
    if not rest:
        return {}
    contacts = await contacts_of(conn, scopes.of(scope), {e[0]: (e[4], e[5]) for e in rest})
    judged = [e for e in rest if e[0] in contacts]
    names = await contact_names(conn, scope, directory) if judged else {}
    by_scope: "dict[str, list[Any]]" = {}
    for edge in judged:
        for contact_scope in contacts[edge[0]]:
            by_scope.setdefault(contact_scope, []).append(edge)
    said: "dict[int, list[Optional[bool]]]" = {e[0]: [] for e in judged}
    for contact_scope, edges in sorted(by_scope.items()):
        name = names.get(scopes.contact_of(contact_scope)) or ""
        for edge_id, answer in (await _said_by(conn, contact_scope, edges, name, proof)).items():
            said[edge_id].append(answer)
    # Said by one of them, or by none: what cannot be told of any one of them is not judged.
    return {tuple(e): True in said[e[0]] for e in judged if True in said[e[0]] or None not in said[e[0]]}


async def _said_by(conn: Any, contact_scope: str, edges: "list[Any]", name: str, proof: ProofRules
                   ) -> "dict[int, Optional[bool]]":
    def compare() -> "dict[int, Ends]":
        return {e[0]: Ends(e[1], e[2], name, proof) for e in edges}

    ends = await asyncio.to_thread(compare)
    answers: "dict[int, Optional[bool]]" = {i: e.nothing_said for i, e in ends.items()}

    def read(page: "list[Any]") -> None:
        lines = [Ends.message(row[1], proof) for row in page]
        for i, answer in answers.items():
            answers[i] = ends[i].said_in_any(lines, answer)

    async for page in messages_of(conn, contact_scope):
        await asyncio.to_thread(read, page)
    return answers


# ── the run ──────────────────────────────────────────────────────────────────────────────

_LINKED = "EXISTS (SELECT 1 FROM knowledge_edges e WHERE e.source_id = n.id OR e.target_id = n.id)"


async def snapshot(conn: Any, scope: str) -> None:
    """The company's rows as they are, for the caller's transaction: what :func:`touched` compares."""
    for table in TABLES:
        await conn.execute(f"CREATE TEMP TABLE before_{table} (LIKE {table}) ON COMMIT DROP")
        await conn.execute(f"INSERT INTO before_{table} SELECT * FROM {table} WHERE scope = %s", (scope,))


def _changed(table: str) -> str:
    """The rows of ``table`` (a literal here) that the run deleted or changed."""
    return (f"FROM before_{table} b LEFT JOIN {table} n ON n.id = b.id "
            "WHERE to_jsonb(n) IS DISTINCT FROM to_jsonb(b)")


async def touched(conn: Any) -> Touched:
    """The rows the transaction deleted or changed since :func:`snapshot`."""
    return {table: {int(i): bool(gone) for i, gone in await fetch(
        conn, f"SELECT b.id, n.id IS NULL {_changed(table)}")} for table in TABLES}


async def _digest(conn: Any, scope: str, minute: int) -> str:
    """Over what the run does, not over dates and stamps: a mere mention does not change it."""
    out: "list[Any]" = [scope, minute]
    for table, keys in ((NODES, ("label", "node_type")),
                        (EDGES, ("source_id", "target_id", "relation", "audience", "status"))):
        cols = ", ".join(f"{side}.{k}" for side in ("b", "n") for k in ("id", *keys))
        out.append([list(r) for r in await fetch(conn, f"SELECT {cols} {_changed(table)} ORDER BY b.id")])
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


async def _delete_nodes(conn: Any, scope: str, ids: "list[int]") -> int:
    """Delete the nodes and their edges; returns the EDGES."""
    edges = len(await fetch(
        conn, "DELETE FROM knowledge_edges WHERE scope = %s AND (source_id = ANY(%s) OR "
              "target_id = ANY(%s)) RETURNING id", (scope, ids, ids)))
    await conn.execute("DELETE FROM knowledge_nodes WHERE scope = %s AND id = ANY(%s)", (scope, ids))
    return edges


async def _people_edges(conn: Any, scope: str, heard: "dict[Any, bool]", right: "set[int]"
                        ) -> "dict[str, Any]":
    """Step 1: delete, and count, the relations between people that nobody said. The rows are read again
    here, under the lock, and so were the marks: ``heard`` (:func:`hear`) counts only for a row that is
    still the one it judged, and one marked right since stays."""
    edges = await fetch(conn, _PEOPLE_EDGES, (scope,))
    asked = [e for e in edges if e[0] not in right]
    same = [e for e in asked if is_sameness(e[3])]
    rest = [e for e in asked if not is_sameness(e[3])]
    judged = [e for e in rest if isinstance(heard.get(tuple(e)), bool)]
    unsaid = [e for e in judged if heard[tuple(e)] is False]
    await conn.execute("DELETE FROM knowledge_edges WHERE scope = %s AND id = ANY(%s)",
                       (scope, [e[0] for e in same + unsaid]))
    return {"people_edges": len(edges),
            "people_edges_said": len(edges) - len(asked) + len(judged) - len(unsaid),
            "people_edges_unjudged": len(rest) - len(judged),
            "unsaid_edges": len(unsaid), "same_person_edges": len(same)}


async def _shared_names(conn: Any, scope: str, directory: "Optional[Directory]") -> "Optional[int]":
    """How many full names are shared; ``None`` = nobody can say, and then no person is merged."""
    if directory is None:
        return None
    try:
        shared = await directory.shared_names(conn, scope)
    except Exception as exc:                      # noqa: BLE001
        raise carrier_failed("directory", UNREADABLE, exc) from None
    if not is_whole(shared, 0, 2 ** 63 - 1):
        raise UpkeepRefused(UNREADABLE, "the directory answered something that is not a count")
    await still_open(conn, "directory", UNREADABLE)
    return shared


async def _clean(conn: Any, scope: str, minute: int, heard: "dict[Any, bool]", right: "set[int]",
                 shared: "Optional[int]", rules: CleanupRules) -> "dict[str, Any]":
    """The six steps, inside the caller's transaction and after its :func:`snapshot`."""
    people = await _people_edges(conn, scope, heard, right)
    cut = datetime.fromtimestamp(minute * 60, timezone.utc) - timedelta(days=rules.loose_days)
    nodes = await fetch(conn, f"SELECT n.id, n.label, n.node_type, n.updated_at < %s AND NOT {_LINKED} "
                              "FROM knowledge_nodes n WHERE n.scope = %s AND n.node_type <> ALL(%s) "
                              "ORDER BY n.id", (cut, scope, sorted(NODE_TYPES_KEPT_APART)))
    loose = {r[0] for r in nodes if r[3]}
    types = {r[0]: r[2] for r in nodes}
    refused = [(classify(r[1]), r[1], r[2], r[0]) for r in nodes]
    values = [r[3] for r in refused if r[0] == "value"]
    generic = [r[3] for r in refused if r[0] == "generic"]
    value_edges = await _delete_nodes(conn, scope, values)
    generic_edges = await _delete_nodes(conn, scope, generic)
    loose -= {*values, *generic}
    self_edges = len(await fetch(conn, "DELETE FROM knowledge_edges WHERE scope = %s "
                                       "AND source_id = target_id RETURNING id", (scope,)))

    merges = [m for m in await merge_fold_collisions(
        conn, dry_run=False, scope=scope, across_types=True, merge_people_and_animals=shared == 0)
        if not m.report_only]
    for m in merges:
        ids = {n.id for n in m.collision.nodes}
        if not ids <= loose:                      # it absorbed a recent twin: it is recent
            loose -= ids
    gone = [r[0] for r in await fetch(
        conn, "DELETE FROM knowledge_nodes n WHERE n.scope = %s AND n.id = ANY(%s) "
              f"AND NOT {_LINKED} RETURNING n.id", (scope, sorted(loose)))]

    before_n, after_n, before_e, after_e = (await fetch(
        conn, "SELECT (SELECT count(*) FROM before_knowledge_nodes), "
              "(SELECT count(*) FROM knowledge_nodes WHERE scope = %s), "
              "(SELECT count(*) FROM before_knowledge_edges), "
              "(SELECT count(*) FROM knowledge_edges WHERE scope = %s)", (scope, scope)))[0]
    return {
        "code": make_code(before_n - after_n, before_e - after_e, minute, await _digest(conn, scope, minute)),
        "nodes_before": before_n, "nodes_after": after_n,
        "edges_before": before_e, "edges_after": after_e,
        **people,
        "value_nodes": len(values), "value_edges": value_edges,
        "generic_nodes": len(generic), "generic_edges": generic_edges,
        "self_edges": self_edges,
        "merged_nodes": sum(m.nodes_deleted for m in merges),
        "merged_edges": sum(m.duplicate_edges_removed + m.self_loops_removed for m in merges),
        "loose_nodes": len(gone),
        "people_merged": shared == 0, "shared_full_names": shared,
        "sample": build_sample([r[:3] for r in refused if r[0]], [types[i] for i in gone],
                               size=rules.sample)}


async def _locked(conn: Any, scope: str, parts: CleanupParts) -> "tuple[set[int], Optional[int]]":
    """Lock the graph and read, under the lock, what decides what may leave."""
    await lock_graph(conn)
    await refuse_foreign(conn, scope)
    right = await marked_right(needs_trail(parts.trail), conn, scope)
    return right, await _shared_names(conn, scope, parts.directory)


@or_busy
async def simulate(conn: Any, scope: str, parts: CleanupParts, *, now: "Optional[float]" = None,
                   preview: "Optional[Preview]" = None) -> "dict[str, Any]":
    """What :func:`apply` would do, undone. With ``preview``, also ``new_rules``: what the personas' own rules
    would take out of what is left (:mod:`~cogno_engram.map_upkeep.preview`). Applying does not do that.

    It needs the trail, which says what a person marked right, and writes nothing in it."""
    from cogno_engram.map_upkeep import preview as counted
    scope, clock = required_scope(scope), epoch(now)
    needs_trail(parts.trail)
    heard = await hear(conn, scope, parts)
    said = await counted.hear(conn, scope, parts) if preview is not None else None
    stored = None
    async with conn.transaction(force_rollback=True):
        right, shared = await _locked(conn, scope, parts)
        await snapshot(conn, scope)
        report = await _clean(conn, scope, int(clock // 60), heard, right, shared, parts.rules)
        if said is not None:
            stored = await counted.read(conn, scope, right)
    if preview is not None:                       # the graph is no longer locked, nor the loop
        report["new_rules"] = None if stored is None or said is None else await asyncio.to_thread(
            counted.count, stored, said, preview, now=datetime.fromtimestamp(clock, timezone.utc))
    return report


def new_run(family: str = CLEANUP) -> str:
    """The name of a run in the copy: its family and the instant, so that the last one sorts last."""
    if family not in FAMILIES:
        raise ValueError(f"not a family of runs; expected one of {FAMILIES}")
    stamp = f"{time.time_ns():020d}"
    return f"{family}:{stamp}" if family else stamp


@or_busy
async def apply(conn: Any, scope: str, code: str, parts: CleanupParts, *, actor: str,
                now: "Optional[float]" = None) -> "dict[str, Any]":
    """Run what :func:`simulate` showed, or refuse. The rows are copied, the copy is confirmed and the
    trail is written before the first of them leaves, and the three commit together."""
    scope, copy, trail = required_scope(scope), needs_copy(parts.copy), needs_trail(parts.trail)
    minute = check_code(code, epoch(now), minutes=parts.rules.plan_minutes)
    heard = await hear(conn, scope, parts)
    async with conn.transaction():
        right, shared = await _locked(conn, scope, parts)
        await snapshot(conn, scope)

        async def run() -> "tuple[dict[str, Any], Touched]":
            return (await _clean(conn, scope, minute, heard, right, shared, parts.rules),
                    await touched(conn))

        async with conn.transaction(force_rollback=True):
            rehearsed, leaving = await run()
        if rehearsed["code"] != code.strip():
            raise UpkeepRefused(PLAN_CHANGED)
        await keep_first(copy, conn, scope, new_run(), leaving)
        await record_first(trail, conn, TrailEntry(scope, ACTION_CLEANUP, actor, "knowledge_graph",
                                                   numbers_only(rehearsed)))
        if await run() != (rehearsed, leaving):
            raise UpkeepRefused(PLAN_CHANGED, "the run did not do what it had rehearsed")
        await still_marked(trail, conn, scope, right)
    return rehearsed


# ── putting it back ──────────────────────────────────────────────────────────────────────

async def _put(conn: Any, table: str, row: "Mapping[str, Any]", *, insert: bool, marks: bool = False) -> int:
    """Write one copied row over its id. The columns are the ones the row was read with: one the table
    gained since keeps its value. ``marks``: a relation also gets back the attributes it lost."""
    source, text = f"jsonb_populate_record(NULL::{table}, %s::jsonb)", json.dumps(row)
    if insert:
        names = ", ".join(row)
        cur = await conn.execute(f"INSERT INTO {table} ({names}) SELECT {names} FROM {source} "
                                 "ON CONFLICT DO NOTHING", (text,))
    else:
        # An edge gets only its ends back: a rejection made since the clean-up is not undone.
        back = ["source_id", "target_id"] if table == EDGES else [c for c in row if c != "id"]
        sets = ", ".join(f"{c} = r.{c}" for c in back)
        if marks:
            sets += ", attributes = r.attributes || t.attributes"
        cur = await conn.execute(f"UPDATE {table} t SET {sets} FROM {source} r "
                                 "WHERE t.id = r.id AND t.scope = r.scope", (text,))
    return int(cur.rowcount or 0)


async def _kept(copy: UndoCopy, conn: Any, scope: str, run: str, table: str
                ) -> "list[tuple[bool, dict[str, Any]]]":
    """The rows of one run, each a row of THIS company with plain column names: they are about to be written
    over the graph, and the name of a column goes into the statement."""
    out = [(gone, dict(row)) for gone, row in await copy.rows(conn, scope, run, table)]
    needed = {"id", "label", "node_type"} if table == NODES else {"id", "source_id", "target_id", "relation"}
    for gone, row in out:
        try:
            whole = isinstance(gone, bool) and needed <= set(row) and row["scope"] == scope \
                and bool([identifier(name) for name in row])
        except (KeyError, ValueError):
            whole = False
        if not whole:
            raise UpkeepRefused(COPY_FAILED, "the copy holds a row that is not one of this graph")
    return out


@or_busy
async def undo(conn: Any, scope: str, parts: CleanupParts, *, actor: str,
               family: str = CLEANUP) -> "dict[str, Any]":
    """Put back the rows of the LAST run of ``family`` kept for this company: a clean-up, a night of the
    personas' limit (:data:`LIMIT`) or a purge that kept a copy (:data:`PURGE`). None undoes
    another's. A node that an erasure emptied is a node that is gone: neither what it was called nor a
    relation of it comes back."""
    scope, copy, trail = required_scope(scope), needs_copy(parts.copy), needs_trail(parts.trail)
    if family not in FAMILIES:
        raise ValueError(f"not a family of runs; expected one of {FAMILIES}")
    done = {"nodes": 0, "edges": 0}
    same: "dict[int, int]" = {}                   # a deleted node → the one that holds its label now
    async with conn.transaction():
        await lock_graph(conn)
        run = await copy.last_run(conn, scope, family, parts.rules.undo_days)
        if run is None:
            raise UpkeepRefused(NOTHING_TO_UNDO)
        # The rows that were only changed go first: they give back the type a deleted one needs.
        nodes, edges = [await _kept(copy, conn, scope, run, table) for table in TABLES]
        emptied = {i for i, in await fetch(
            conn, f"SELECT id FROM knowledge_nodes WHERE scope = %s AND label = {EMPTIED}", (scope,))}
        for gone, row in nodes:
            taken = await fetch(
                conn, "SELECT id FROM knowledge_nodes WHERE scope = %s AND id <> %s "
                      "AND engram_fold(label) = engram_fold(%s) AND node_type = %s",
                (scope, row["id"], row["label"], row["node_type"]))
            if taken:
                if gone:
                    same[row["id"]] = taken[0][0]
                continue
            if row["id"] in emptied:
                continue
            done["nodes"] += await _put(conn, NODES, row, insert=gone)
        for gone, row in edges:
            row = {**row, **{k: same.get(row[k], row[k]) for k in ("source_id", "target_id")}}
            ends = sorted({row["source_id"], row["target_id"]})
            stored = await fetch(conn, "SELECT id FROM knowledge_nodes WHERE scope = %s AND id = ANY(%s)",
                                 (scope, ends))
            taken = await fetch(
                conn, "SELECT id FROM knowledge_edges WHERE scope = %s AND source_id = %s "
                      "AND target_id = %s AND relation = %s AND id <> %s",
                (scope, row["source_id"], row["target_id"], row["relation"], row["id"]))
            if len(stored) == len(ends) and not taken and not emptied & set(ends):
                done["edges"] += await _put(conn, EDGES, row, insert=gone, marks=family == LIMIT)
        out = {**done, "not_restored": len(nodes) + len(edges) - done["nodes"] - done["edges"]}
        await record_first(trail, conn, TrailEntry(scope, ACTION_UNDO, actor, "knowledge_graph", out))
        if await copy.drop(conn, scope, run) != len(nodes) + len(edges):
            raise UpkeepRefused(COPY_FAILED, "the run that left the copy is not the one that was put back")
        await still_open(conn, "copy", COPY_FAILED)
    return out


# ── what every door calls ────────────────────────────────────────────────────────────────

class GraphCleanup:
    """The three modes on the graph's database. Every door of an application calls THIS, so the refusals, the
    line of the trail and the log line are one."""

    #: The scopes with a run going, in this process: the table lock is what two processes share.
    _running: "set[str]" = set()

    def __init__(self, connect: Connect, parts: CleanupParts) -> None:
        self._connect, self._parts = connect, parts

    @asynccontextmanager
    async def _alone(self, scope: str) -> "AsyncIterator[None]":
        """One run at a time per company, whoever asks and whatever the mode: the second is refused as
        ``busy`` before it opens a connection."""
        if scope in self._running:
            raise UpkeepRefused(BUSY)
        self._running.add(scope)
        try:
            yield
        finally:
            self._running.discard(scope)

    async def _run(self, mode: str, scope: str, step: "Callable[[Any, str], Any]", *,
                   writes: bool) -> "dict[str, Any]":
        @or_busy
        async def run(scope: str, copy: "Optional[UndoCopy]") -> "dict[str, Any]":
            async with self._alone(scope), self._connect() as conn:
                if copy is not None:
                    await copy.prepare(conn)
                return await step(conn, scope)

        try:
            scope = required_scope(scope)
            needs_trail(self._parts.trail)
            out = await run(scope, needs_copy(self._parts.copy) if writes else None)
        except UpkeepRefused as refusal:
            logger.info("stage=map_upkeep event=graph_cleanup_refused scope_sha=%s mode=%s reason=%s",
                        scope_digest(scope if isinstance(scope, str) else ""), mode, refusal.reason)
            raise
        nodes, edges = totals(out)
        logger.info("stage=map_upkeep event=graph_cleanup scope_sha=%s mode=%s nodes=%d edges=%d",
                    scope_digest(scope), mode, nodes, edges)
        return out

    async def simulate(self, scope: str, *, preview: "Optional[Preview]" = None) -> "dict[str, Any]":
        return await self._run("simulate", scope, lambda conn, graph: simulate(
            conn, graph, self._parts, preview=preview), writes=False)

    async def apply(self, scope: str, code: str, *, actor: str) -> "dict[str, Any]":
        return await self._run("apply", scope, lambda conn, graph: apply(
            conn, graph, code, self._parts, actor=actor), writes=True)

    async def undo(self, scope: str, *, actor: str, family: str = CLEANUP) -> "dict[str, Any]":
        return await self._run("undo", scope, lambda conn, graph: undo(
            conn, graph, self._parts, actor=actor, family=family), writes=True)


def totals(out: "Mapping[str, Any]") -> "tuple[int, int]":
    """``(nodes, edges)`` that a report took out, or that an undo put back."""
    if "nodes" in out:
        return out["nodes"], out["edges"]
    return out["nodes_before"] - out["nodes_after"], out["edges_before"] - out["edges_after"]
