"""The graph's part of erasing a person, and the tool for what earlier erasures left behind.

A relation of the graph carries an ``audience``: who may read it, ``identity:<id>`` for one contact's
own life (``types.audience_for`` is the only producer of that value). Erasing a person by their node is
not enough. What was learned from them mostly hangs between the company's OWN nodes (a course and a
place), so it cascades with nothing.

* :func:`erase_contact`: everything ONE contact left in one company, in ONE transaction: the relations
  only they may read, the node with their name, their id in the nodes they stamped and the rows of the undo
  copy that name them. All of it leaves or none of it does, and the answer (:class:`Erasure`) says which. A
  node of theirs that a relation of ANOTHER company hangs on is emptied instead of deleted.
* :func:`list_audiences` finds what is left by a prefix (a read) and :func:`write_list` writes it, one
  audience per line; :func:`purge_listed` deletes the audiences ON THAT LIST and nothing else, and
  counts before and after.

The prefix is how candidates are FOUND; it never reaches the deletion, which names every row by its id.

**A copy, or the word that there is none.** Every deletion here writes the trail first and commits with
it. :func:`purge_listed` also keeps an undo copy, like every other one of this package, unless the
caller says ``erasure=True``: people asked to be forgotten, and a copy would keep what they asked to have
deleted. It is an answer the caller gives, never a default: with neither a copy nor that word, nothing is
deleted. :func:`erase_contact` IS an erasure: it keeps none, and takes the person out of the one there is.
The trail gets counts, never an audience: a list of people does not belong in a record of having erased
them."""

from __future__ import annotations

import os
import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

from cogno_engram.map_upkeep._common import (BAD_LIST, BUSY, COPY_MISSING, EDGES, EMPTIED, NODES,
                                             PLAN_CHANGED, Touched, Trail, TrailEntry, UndoCopy,
                                             UpkeepRefused, fetch, forget_in, keep_first, lock_graph,
                                             needs_copy, needs_trail, or_busy, record_first, required_scope)
from cogno_engram.map_upkeep.cleanup import PURGE, new_run
from cogno_engram.map_upkeep.said import SearchName, name_is
from cogno_engram.map_upkeep.undo_rows import contact_ids, finds_something_only
from cogno_engram.textfold import fold
from cogno_engram.types import audience_for, sanitize_audience

ACTION_CONTACT, ACTION_LISTED = "graph.erase_contact", "graph.purge_listed"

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


@or_busy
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
    """The relations of these audiences. The caller holds :func:`lock_graph` already."""
    return [i for i, in await fetch(
        conn, "SELECT id FROM knowledge_edges WHERE scope = %s AND audience = ANY(%s) ORDER BY id FOR UPDATE",
        (scope, audiences))]


# ── everything one contact left ──────────────────────────────────────────────────────────

COMPLETE = "complete"
#: The closed list of what an erasure answers.
STATES = (COMPLETE, BUSY)

#: The relations of ANOTHER scope that hang on these nodes of this one, each with the node it hangs on.
_FOREIGN_ON = (
    "SELECT n.id, e.id FROM knowledge_nodes n JOIN knowledge_edges e ON e.source_id = n.id "
    "WHERE n.scope = %s AND n.id = ANY(%s) AND e.scope <> %s UNION "
    "SELECT n.id, e.id FROM knowledge_nodes n JOIN knowledge_edges e ON e.target_id = n.id "
    "WHERE n.scope = %s AND n.id = ANY(%s) AND e.scope <> %s")


@dataclass(frozen=True)
class Erasure:
    """What :func:`erase_contact` did. ``state`` is the answer, one of :data:`STATES`:

    * ``complete``: nothing the call was told to look for can be read in this company, also when there was
      nothing. ``kept_nodes`` of their nodes may still be there, EMPTIED, because relations of ANOTHER company
      hang on them: a node takes its relations with it, and those are not this company's to delete. Such a
      shell is called ``#`` and its own id, has no attribute, no vector and no relation of this company, and
      keeps its id, its type and its dates. Asking again does not find it;
    * ``busy``: somebody was writing the graph. NOTHING left, and all of it has to be asked again.

    The counts describe what left and are never the answer: zero relations is a person who told nothing, or
    a person who is all still there. So the value itself is true only when it is complete:
    ``if not await erase_contact(…)`` is the person who has to be tried again."""
    state: str
    #: Relations that left: the ones only they may read, and the ones of their own node.
    relations: int = 0
    #: Nodes that left: their own, and the ones that had nothing but their stamp.
    nodes: int = 0
    #: Nodes of the company that stay, without their stamp.
    unstamped: int = 0
    #: Rows of the undo copy that named them.
    copies: int = 0
    #: The shells: nodes of theirs that were emptied, and the relations of others that hold them there.
    kept_nodes: int = 0
    foreign_relations: int = 0

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError("not a state of the list")

    @property
    def complete(self) -> bool:
        return self.state == COMPLETE

    def __bool__(self) -> bool:
        return self.complete


async def erase_contact(conn: Any, scope: str, contacts: "Sequence[str]", *, name: str,
                        copy: "Optional[UndoCopy]", trail: "Optional[Trail]", actor: str,
                        id_pattern: "Optional[str]" = None,
                        search_name: "Optional[SearchName]" = None) -> Erasure:
    """Take ONE person out of the graph of one company and out of its undo copy, in ONE transaction. Read
    the answer: only a :class:`Erasure` that is ``complete`` is a person erased. ``busy`` is RETURNED here and
    not raised, unlike in every other step: look at the ``state`` and ask again. Any other refusal is an
    exception (:class:`~cogno_engram.map_upkeep.UpkeepRefused`), and it too means that nothing left.

    ``contacts`` are the spellings of their one id. What leaves:

    * the relations only they may read (``types.audience_for`` of each spelling);
    * the person's OWN node, the one of this company called ``name``, whatever its stamp or with none,
      and its relations with it. An extraction sometimes types a person as a concept, an object or an
      organization: a ``name`` of two words or more is theirs under any type, a single word («Rosa», and
      «Rosa ´», whose accent landed on no letter) only as a ``PERSON``;
    * the nodes stamped with them (``attributes.identity_id``) that are left without relations. The stamp
      says whose turn wrote the node last, never whom the node is ABOUT, so one that has relations is the
      company's vocabulary: it stays, and loses the stamp;
    * of a node of either kind that a relation of ANOTHER company hangs on, everything but the row: it is
      emptied, and counted in ``kept_nodes``;
    * the rows of ``copy`` that name them (``UndoCopy.forget_contact``): a clean-up made last week has a
      copy of what they told. The table of the copy is created when it is not there yet.

    Any other node is not touched, with or without relations. Two contacts may share a name: the caller
    passes ``name=""`` when somebody else in the directory has it, alone or inside a longer one, and then
    no node is «their own».

    ``id_pattern`` is a regular expression that finds the id inside a longer text, as Python and Postgres
    both read it: a stamp it finds something in is theirs, and so is a row of the copy. Without it only the
    same id is. ``search_name`` says which label is ``name``
    (:class:`~cogno_engram.map_upkeep.said.SearchName`); without it only the same label is. It is asked of
    one label at a time and what it is sure of is DELETED, so give it a rule that is sure of a whole name
    only. **Without the two, a node written with other accents and a copied row that quotes the id stay,
    and nothing here can know it.**

    Inside a transaction of the caller's it is a savepoint of it: call it before anything else of that
    transaction touches the graph, so that two of them never wait for each other."""
    scope, written, kept = required_scope(scope), needs_trail(trail), needs_copy(copy)
    ids, called = contact_ids(contacts), name if isinstance(name, str) else ""
    finds_something_only(id_pattern)
    try:
        return await _erase(conn, scope, ids, called, kept, written, actor, id_pattern, search_name)
    except UpkeepRefused as refusal:
        if refusal.reason != BUSY:
            raise
        return Erasure(BUSY)


@or_busy
async def _erase(conn: Any, scope: str, ids: "list[str]", called: str, copy: UndoCopy, trail: Trail,
                 actor: str, id_pattern: "Optional[str]", search_name: "Optional[SearchName]") -> Erasure:
    full = len(fold(called).split()) > 1          # the accent typed after a space is not a second word
    named = len(called.strip()) >= 2              # one letter is not somebody's name
    async with conn.transaction():
        await lock_graph(conn)                    # a relation written meanwhile would leave with its node
        told = set(await _edges_of(conn, scope, [audience_for(i) for i in ids]))
        rows = await fetch(
            conn, "SELECT n.id, n.label, n.node_type, n.attributes->>'identity_id' FROM knowledge_nodes n "
                  "WHERE n.scope = %s AND (n.attributes->>'identity_id' IS NOT NULL "
                  "OR (%s AND (%s OR n.node_type = 'PERSON'))) ORDER BY n.id", (scope, named, full))

        def decide() -> "tuple[set[int], set[int]]":
            theirs = {label: name_is(search_name, called, label) is True
                      for label in {r[1] for r in rows if named and (full or r[2] == "PERSON")}}
            own = {r[0] for r in rows if (full or r[2] == "PERSON") and theirs.get(r[1])}
            return own, {r[0] for r in rows if r[3] is not None and _is_theirs(r[3], ids, id_pattern)}

        own, stamped = await asyncio.to_thread(decide)
        nodes = sorted(own | stamped)
        touching = [r for r in await fetch(
            conn, "SELECT id, source_id, target_id FROM knowledge_edges WHERE scope = %s "
                  "AND (source_id = ANY(%s) OR target_id = ANY(%s)) ORDER BY id",
            (scope, nodes, nodes)) if r[0] not in told]
        foreign = await fetch(conn, _FOREIGN_ON, (scope, nodes, scope) * 2)
        held = {node for node, _ in foreign}      # they would take a row of another company with them
        linked = {node for _, *ends in touching for node in ends}
        leaving = own | (stamped - linked)
        gone, shells, unstamp = leaving - held, leaving & held, stamped - leaving
        edges = told | {i for i, *ends in touching if own & set(ends)}
        await _leave(conn, scope, {NODES: {i: True for i in gone}, EDGES: {i: True for i in edges}}, copy=None,
                     trail=trail, entry=TrailEntry(scope, ACTION_CONTACT, actor, "knowledge_graph", {
                         "nodes": len(gone), "edges": len(edges), "unstamped": len(unstamp),
                         "kept_nodes": len(shells)}))
        if shells:
            await conn.execute(f"UPDATE knowledge_nodes SET label = {EMPTIED}, attributes = '{{}}'::jsonb, "
                               "embedding = NULL WHERE scope = %s AND id = ANY(%s)", (scope, sorted(shells)))
        if unstamp:
            await conn.execute("UPDATE knowledge_nodes SET attributes = attributes - 'identity_id' "
                               "WHERE scope = %s AND id = ANY(%s)", (scope, sorted(unstamp)))
        copies = await forget_in(copy, conn, scope, ids, name=called, id_pattern=id_pattern,
                                 search_name=search_name)
    return Erasure(COMPLETE, len(edges), len(gone), len(unstamp), copies, len(shells),
                   len({edge for node, edge in foreign if node in shells}))


def _is_theirs(stamp: str, ids: "list[str]", id_pattern: "Optional[str]") -> bool:
    return stamp in ids or (id_pattern is not None and re.search(id_pattern, stamp) is not None)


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


@or_busy
async def purge_listed(conn: Any, scope: str, audiences: "Sequence[str]", *, prefix: str,
                       trail: "Optional[Trail]", actor: str, copy: "Optional[UndoCopy]" = None,
                       erasure: bool = False) -> PurgeOutcome:
    """Delete the relations of the audiences on the list, after :func:`check_list`, and count before and
    after."""
    scope, written, kept = required_scope(scope), needs_trail(trail), _copy_or_erasure(copy, erasure)
    values = check_list(audiences, prefix)
    async with conn.transaction():
        await lock_graph(conn)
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
