"""Relations purged by AUDIENCE, and the nodes one contact leaves: the graph's part of erasing a person,
and the tool for what earlier erasures left behind.

A relation of the graph carries an ``audience``: who may read it, ``identity:<id>`` for one contact's
own life (``types.audience_for`` is the only producer of that value). Erasing a person by their node is
not enough. What was learned from them mostly hangs between the company's OWN nodes (a course and a
place), so it cascades with nothing.

* :func:`purge_contact_edges`: ONE audience, the contact's, in one company.
* :func:`purge_contact_nodes`, after it: the node with the contact's name and the nodes stamped with them.
* :func:`list_audiences` finds what is left by a prefix (a read) and :func:`write_list` writes it, one
  audience per line; :func:`purge_listed` deletes the audiences ON THAT LIST and nothing else, and
  counts before and after.

The prefix is how candidates are FOUND; it never reaches the deletion, which names every row by its id.

**A copy, or the word that there is none.** Every deletion here writes the trail first and commits with
it. It also keeps an undo copy, like every other one of this package, unless the caller says
``erasure=True``: a person asked to be forgotten, and a copy would keep what they asked to have deleted.
It is an answer the caller gives, never a default: with neither a copy nor that word, nothing is
deleted. The trail gets counts, never an audience: a list of people does not belong in a record of
having erased them."""

from __future__ import annotations

import os
import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from cogno_engram.map_upkeep._common import (BAD_LIST, CONTACT_MISSING, COPY_MISSING, EDGES, NODES,
                                             PLAN_CHANGED, UNREADABLE, Touched, Trail, TrailEntry, UndoCopy,
                                             UpkeepRefused, fetch, keep_first, lock_graph, needs_copy,
                                             needs_trail, record_first, refuse_foreign, required_scope)
from cogno_engram.map_upkeep.cleanup import PURGE, new_run
from cogno_engram.map_upkeep.said import SearchName, name_is
from cogno_engram.types import audience_for, sanitize_audience

ACTION_CONTACT_EDGES, ACTION_CONTACT_NODES = "graph.purge_contact_edges", "graph.purge_contact_nodes"
ACTION_LISTED = "graph.purge_listed"

#: ``identity:``, derived from the producer so that the two cannot drift apart.
_CONTACT_PREFIX = audience_for("x")[:-1]


# ── vocabulary: a prefix → a pattern, a list → a checked list ────────────────────────────

def audience_pattern(prefix: str) -> str:
    """``'7702'`` → ``'identity:7702%'``: how candidates are FOUND. A blank prefix is refused (it reads
    as «every contact of the company»), and so is one with a character that ``LIKE`` reads: what is
    typed is what matches."""
    text = prefix.strip() if isinstance(prefix, str) else ""
    if not text:
        raise UpkeepRefused(BAD_LIST, "a blank prefix selects every contact of the company. Say it with an "
                                      "explicit prefix: this will not infer it")
    if any(c in text for c in "%_\\"):
        raise UpkeepRefused(BAD_LIST, "the prefix carries a wildcard of LIKE. Prefixes are literal here")
    return f"{audience_for(text)}%"


def _is_contact_audience(value: object) -> bool:
    """A storable ``identity:<id>`` and nothing else: never ``tenant``, never ``''``."""
    return isinstance(value, str) and value == sanitize_audience(value) and value.startswith(_CONTACT_PREFIX)


def check_list(audiences: "Sequence[str]", prefix: str) -> "list[str]":
    """The list as it will be deleted, or a refusal. Not empty; every entry a CONTACT'S audience, never
    the company's own or an unclassified one; every entry under the prefix asked for: a list and a
    prefix that disagree are a list nobody read against the prefix, and the whole of it is refused. An
    entry is named by its place in the list, because its text is somebody's id."""
    head = audience_pattern(prefix)[:-1]
    out: "list[str]" = []
    for place, raw in enumerate([] if isinstance(audiences, str) else audiences, 1):
        value = raw.strip() if isinstance(raw, str) else raw
        if value == "":
            continue
        if not _is_contact_audience(value):
            raise UpkeepRefused(BAD_LIST, f"entry {place} is not a contact's audience (identity:<id>). "
                                          "Nothing was deleted")
        if not value.startswith(head):
            raise UpkeepRefused(BAD_LIST, f"entry {place} is not under the prefix asked for. Nothing was "
                                          "deleted: a list and a prefix that disagree are a list nobody "
                                          "checked")
        out.append(value)
    if not out:
        raise UpkeepRefused(BAD_LIST, "the list names no audience; there is nothing to apply")
    return list(dict.fromkeys(out))


def read_list(path: str) -> "list[str]":
    """One audience per line; blank lines skipped, duplicates folded, order kept."""
    if not os.path.isfile(path):
        raise UpkeepRefused(BAD_LIST, "the list is not a file. It is the one write_list wrote")
    with open(path, encoding="utf-8") as fh:
        return [value for value in dict.fromkeys(line.strip() for line in fh) if value]


def write_list(path: str, audiences: "Sequence[str]") -> None:
    """Mode 600 before the first byte: the file names people, by their ids, and it is the authorisation
    that the deletion reads. A symbolic link in its place is not followed, and an entry that
    would read back as more than one line is refused."""
    for place, audience in enumerate(audiences, 1):
        if not audience.isprintable():
            raise UpkeepRefused(BAD_LIST, f"entry {place} does not fit in one line")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        os.chmod(fd if os.chmod in os.supports_fd else path, 0o600)
        fh.truncate(0)
        fh.writelines(f"{audience}\n" for audience in audiences)


async def list_audiences(conn: Any, scope: str, prefix: str) -> "list[tuple[str, int]]":
    """Relations per audience that matches the prefix, in this company: the READ, and the only place the
    prefix is used."""
    found = await fetch(
        conn, "SELECT audience, count(*) FROM knowledge_edges WHERE scope = %s AND audience LIKE %s "
              "GROUP BY audience ORDER BY audience", (required_scope(scope), audience_pattern(prefix)))
    return [(str(audience), int(n)) for audience, n in found]


# ── the deletion ─────────────────────────────────────────────────────────────────────────

def _copy_or_erasure(copy: "Optional[UndoCopy]", erasure: bool) -> "Optional[UndoCopy]":
    """The copy to write, or ``None`` for an erasure that was SAID. Only the literal ``True`` says it."""
    if erasure is not True:
        return needs_copy(copy)
    if copy is not None:
        raise UpkeepRefused(COPY_MISSING, "an erasure keeps no copy: give a copy, or say erasure, not both")
    return None


async def _leave(conn: Any, scope: str, leaving: Touched, *, copy: "Optional[UndoCopy]", trail: Trail,
                 entry: TrailEntry) -> None:
    """Copied, confirmed, written down, and only then deleted: exactly the rows of ``leaving``."""
    if copy is not None and any(leaving.values()):
        await keep_first(copy, conn, scope, new_run(PURGE), leaving)
    await record_first(trail, conn, entry)
    for table in (EDGES, NODES):                  # the relations first: a node would take its own in silence
        ids = sorted(i for i, gone in leaving.get(table, {}).items() if gone)
        if ids and {i for i, in await fetch(
                conn, f"DELETE FROM {table} WHERE scope = %s AND id = ANY(%s) RETURNING id",
                (scope, ids))} != set(ids):
            raise UpkeepRefused(PLAN_CHANGED, "what left is not what was going to")


async def _edges_of(conn: Any, scope: str, audiences: "list[str]") -> "list[int]":
    return [i for i, in await fetch(
        conn, "SELECT id FROM knowledge_edges WHERE scope = %s AND audience = ANY(%s) ORDER BY id FOR UPDATE",
        (scope, audiences))]


def _contact(contact: object) -> str:
    """The id of ONE contact, or a refusal: the audience of a blank one is ``''``, which is every relation the
    company has not classified."""
    if not isinstance(contact, str) or not _is_contact_audience(audience_for(contact)):
        raise UpkeepRefused(CONTACT_MISSING, "a contact is named by their id, and this one is blank")
    return contact


async def purge_contact_edges(conn: Any, scope: str, contact: str, *, trail: "Optional[Trail]", actor: str,
                              copy: "Optional[UndoCopy]" = None, erasure: bool = False) -> int:
    """Delete the relations only ``contact`` may read, in this company, and answer how many."""
    scope, written, kept = required_scope(scope), needs_trail(trail), _copy_or_erasure(copy, erasure)
    audience = audience_for(_contact(contact))
    async with conn.transaction():
        ids = await _edges_of(conn, scope, [audience])
        await _leave(conn, scope, {EDGES: {i: True for i in ids}}, copy=kept, trail=written,
                     entry=TrailEntry(scope, ACTION_CONTACT_EDGES, actor, EDGES, {"edges": len(ids)}))
    return len(ids)


async def purge_contact_nodes(conn: Any, scope: str, contact: str, *, trail: "Optional[Trail]", actor: str,
                              name: str = "", copy: "Optional[UndoCopy]" = None, erasure: bool = False,
                              same_contact: "Optional[Callable[[str], bool]]" = None,
                              search_name: "Optional[SearchName]" = None) -> int:
    """The person's own node and the nodes stamped with them (``attributes.identity_id``), AFTER
    :func:`purge_contact_edges`. Returns the nodes deleted.

    The stamp says whose turn wrote the node last, never whom the node is ABOUT: the node with their
    name mostly wears the stamp of whoever spoke of them, and most of the nodes they stamped are the
    company's vocabulary. Three outcomes: the person's OWN node (one of this company called ``name``,
    whatever its stamp, or none) goes, and its relations with it; a stamped node left without relations
    goes; every other stamped one stays and loses the stamp. An extraction sometimes types a person as a
    concept, an object or an organization: a ``name`` of two words or more is theirs under any type, a
    single word («Rosa») only as a ``PERSON``. Two contacts may share a name: the caller passes
    ``name=""`` when somebody else in the directory has it, alone or inside a longer one, and then no
    node is «their own». Any other node without their stamp is not touched, with or without relations.

    ``same_contact`` also takes another spelling of the id in a stamp for theirs, when it answers the
    literal ``True``; without it only the same id is. ``search_name`` says which label is ``name``
    (:class:`~cogno_engram.map_upkeep.said.SearchName`); without it only the same label is. It is asked
    of one label at a time and what it is sure of is DELETED, so give it a rule that is sure of a whole
    name only."""
    scope, written, kept = required_scope(scope), needs_trail(trail), _copy_or_erasure(copy, erasure)
    contact, called = _contact(contact), name if isinstance(name, str) else ""
    full = len(called.split()) > 1
    named = len(called.strip()) >= 2              # one letter is not somebody's name
    async with conn.transaction():
        await lock_graph(conn)                    # a relation written meanwhile would leave with its node
        await refuse_foreign(conn, scope)
        rows = await fetch(
            conn, "SELECT n.id, n.label, n.node_type, n.attributes->>'identity_id' FROM knowledge_nodes n "
                  "WHERE n.scope = %s AND (n.attributes->>'identity_id' IS NOT NULL "
                  "OR (%s AND (%s OR n.node_type = 'PERSON'))) ORDER BY n.id", (scope, named, full))

        def decide() -> "tuple[set[int], set[int]]":
            theirs = {label: name_is(search_name, called, label) is True
                      for label in {r[1] for r in rows if named and (full or r[2] == "PERSON")}}
            stamps = {who: _is_theirs(who, contact, same_contact)
                      for who in {r[3] for r in rows if r[3] is not None}}
            own = {r[0] for r in rows if (full or r[2] == "PERSON") and theirs.get(r[1])}
            return own, {r[0] for r in rows if r[3] is not None and stamps[r[3]]} - own

        own, stamped = await asyncio.to_thread(decide)
        touching = await fetch(
            conn, "SELECT id, source_id, target_id FROM knowledge_edges WHERE scope = %s "
                  "AND (source_id = ANY(%s) OR target_id = ANY(%s)) ORDER BY id",
            (scope, sorted(own | stamped), sorted(own | stamped)))
        unstamp = stamped & {node for _, *ends in touching for node in ends}
        gone = own | (stamped - unstamp)
        edges = [i for i, *ends in touching if own & set(ends)]
        leaving: Touched = {NODES: {**{i: True for i in gone}, **{i: False for i in unstamp}},
                            EDGES: {i: True for i in edges}}
        await _leave(conn, scope, leaving, copy=kept, trail=written, entry=TrailEntry(
            scope, ACTION_CONTACT_NODES, actor, NODES,
            {"nodes": len(gone), "edges": len(edges), "unstamped": len(unstamp)}))
        if unstamp:
            await conn.execute("UPDATE knowledge_nodes SET attributes = attributes - 'identity_id' "
                               "WHERE scope = %s AND id = ANY(%s)", (scope, sorted(unstamp)))
    return len(gone)


def _is_theirs(stamp: str, contact: str, same_contact: "Optional[Callable[[str], bool]]") -> bool:
    if stamp == contact:
        return True
    if same_contact is None:
        return False
    try:
        answer = same_contact(stamp)
    except Exception:                             # noqa: BLE001 — an exception could quote the id
        answer = None
    if not isinstance(answer, bool):
        raise UpkeepRefused(UNREADABLE, "whose stamp it is was not answered with yes or no")
    return answer


# ── what earlier erasures left: a list that somebody read, and nothing else ──────────────

@dataclass(frozen=True)
class PurgeOutcome:
    """What :func:`purge_listed` did, in counts. ``nodes_without_edges`` is the company's nodes that no
    relation touches afterwards. They are NOT deleted: they are its vocabulary."""
    scope: str
    audiences: int
    before_matching: int
    before_other: int
    deleted: int
    after_matching: int
    after_other: int
    nodes: int
    nodes_without_edges: int


async def _counts(conn: Any, scope: str, audiences: "list[str]") -> "tuple[int, int]":
    """``(relations of these audiences, every other one)`` of the company."""
    matching, every = (await fetch(
        conn, "SELECT (SELECT count(*) FROM knowledge_edges WHERE scope = %s AND audience = ANY(%s)), "
              "(SELECT count(*) FROM knowledge_edges WHERE scope = %s)", (scope, audiences, scope)))[0]
    return int(matching), int(every) - int(matching)


async def purge_listed(conn: Any, scope: str, audiences: "Sequence[str]", *, prefix: str,
                       trail: "Optional[Trail]", actor: str, copy: "Optional[UndoCopy]" = None,
                       erasure: bool = False) -> PurgeOutcome:
    """Delete the relations of the audiences on the list, after :func:`check_list`, and count before and
    after."""
    scope, written, kept = required_scope(scope), needs_trail(trail), _copy_or_erasure(copy, erasure)
    values = check_list(audiences, prefix)
    async with conn.transaction():
        ids = await _edges_of(conn, scope, values)
        before = await _counts(conn, scope, values)
        await _leave(conn, scope, {EDGES: {i: True for i in ids}}, copy=kept, trail=written,
                     entry=TrailEntry(scope, ACTION_LISTED, actor, EDGES,
                                      {"audiences": len(values), "edges": len(ids)}))
        after = await _counts(conn, scope, values)
        nodes, bare = (await fetch(
            conn, "SELECT count(*), count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM knowledge_edges e "
                  "WHERE e.source_id = n.id OR e.target_id = n.id)) FROM knowledge_nodes n "
                  "WHERE n.scope = %s",
            (scope,)))[0]
    return PurgeOutcome(scope, len(values), *before, len(ids), *after, int(nodes), int(bare))
