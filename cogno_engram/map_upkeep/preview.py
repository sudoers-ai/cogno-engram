"""What the personas' own rules would do to the graph a company ALREADY has: counts, and nothing else.

Part of a simulation of the clean-up (``cleanup.simulate(…, preview=…)``), and only when it is asked
for. It is measured on what the clean-up would leave, and **no code applies it**: it reads, and every
statement here is a ``SELECT``.

Each stored relation is asked the question of the entry (:attr:`Preview.judge`, the caller's) with the
messages of the contact it came from. It is out of the list, or out of the profile of the persona that
heard it, or a relation between two people with no message that proves it, or signed by who heard it, or
the company's (no message proves it, or its conversation is not stored: it stays, and is nobody's). One
a person marked right stays and is asked nothing.

``subjects`` is what each persona would have learned of what is stored. ``over_limit`` is what the
nightly limit would take, by its own rule (``limit.plan``): only of what a persona already signed, since
what the graph had before stays the company's.

The contacts' messages are read and compared before the graph is locked (:func:`hear`); under the lock
only the graph is read (:func:`read`), and the count itself comes after it. ``None`` instead of the
counts means «not measured»."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from cogno_engram.map_upkeep._common import UNREADABLE, UpkeepRefused, fetch
from cogno_engram.map_upkeep.cleanup import CleanupParts, contact_names, contacts_of, messages_of
from cogno_engram.map_upkeep.limit import LimitRules, checked_limits, plan
from cogno_engram.map_upkeep.said import Ends, ProofRules
from cogno_engram.relations import EdgeCandidate
from cogno_engram.types import EDGE_REJECTED, TurnRecord

# ── why nobody signs a relation: what the caller's judge answers ─────────────────────────
OUT_OF_PROFILE = "out_of_profile"        # the persona that heard it does not learn that
WITHOUT_PROOF = "without_proof"          # between two people, and no message proves it
OUT_OF_LIST = "out_of_list"              # the relation, between those types, is not one of the graph's
NOT_SAID = "not_said"                    # no message says it: it is the company's

#: The closed list, from the furthest a relation got to the nearest: over several conversations the
#: first counts.
WHY_NOT = (OUT_OF_PROFILE, WITHOUT_PROOF, OUT_OF_LIST, NOT_SAID)

_COUNTED = {OUT_OF_PROFILE: "relations_out_of_profile", WITHOUT_PROOF: "people_relations_without_proof",
            OUT_OF_LIST: "relations_out_of_list"}

#: ``judge(edge, contact)`` → ``(the personas that sign it, "")`` or ``((), one of WHY_NOT)``.
#: ``contact`` is the name of who may have said it, and ``edge.turns`` their messages that write both
#: ends.
Judge = Callable[[EdgeCandidate, str], "tuple[Collection[str], str]"]


@dataclass(frozen=True)
class Preview:
    """What the count works with: the caller's rule of entry, the limit of each persona, in the order they are
    reported, and what a subject is."""
    judge: Judge
    limits: "Mapping[str, int]"
    rules: LimitRules


@dataclass
class Stored:
    """The company's rows after the clean-up's steps, and the relations a person marked right."""
    edges: "list[Any]"
    nodes: "list[Any]"
    right: "set[int]"


#: Relation id → per contact who may have said it, ``(their name, their turns that write both ends)``.
Heard = dict[int, list[tuple[str, list[TurnRecord]]]]

_EDGES = ("SELECT e.id, s.id, s.label, s.node_type, e.relation, t.id, t.label, t.node_type, "
          "e.source_session, e.audience, e.attributes FROM knowledge_edges e "
          "JOIN knowledge_nodes s ON s.id = e.source_id JOIN knowledge_nodes t ON t.id = e.target_id "
          f"WHERE e.scope = %s AND e.status <> '{EDGE_REJECTED}' ORDER BY e.id")
_NODES = "SELECT id, label, node_type, updated_at FROM knowledge_nodes WHERE scope = %s ORDER BY id"
_TURNS = ("SELECT id, user_input, turn_n, created_at, voiced_by, session_id::text FROM turns "
          "WHERE scope = %s AND id > %s ORDER BY id LIMIT %s")


async def hear(conn: Any, scope: str, parts: CleanupParts) -> "Optional[Heard]":
    """The messages that may prove each stored relation; ``None`` = not measured: there is no directory,
    no way to tell a contact's scope or no rule of proof.

    BEFORE the clean-up's lock, as ``cleanup.hear`` and for its reason. A relation keeps its id when the
    clean-up joins two twins, so what is heard here is asked again, by :func:`count`, of the relation as
    it is left."""
    directory, scopes, proof = parts.directory, parts.scopes, parts.proof
    if directory is None or scopes is None or proof is None:
        return None
    edges = await fetch(conn, _EDGES, (scope,))
    contacts = await contacts_of(conn, scopes.of(scope), {e[0]: (e[8], e[9]) for e in edges})
    names = await contact_names(conn, scope, directory) if contacts else {}
    by_scope: "dict[str, list[Any]]" = {}
    for edge in edges:
        for contact_scope in contacts.get(edge[0], ()):
            by_scope.setdefault(contact_scope, []).append(edge)
    heard: "Heard" = {}
    for contact_scope, mine in sorted(by_scope.items()):
        name = names.get(scopes.contact_of(contact_scope)) or ""
        for edge_id, turns in (await _turns_by(conn, contact_scope, mine, name, proof)).items():
            heard.setdefault(edge_id, []).append((name, turns))
    return heard


async def _turns_by(conn: Any, contact_scope: str, edges: "list[Any]", name: str, proof: ProofRules
                    ) -> "dict[int, list[TurnRecord]]":
    """Of one contact's messages, those that write both ends of each relation."""
    ends = await asyncio.to_thread(lambda: {e[0]: Ends(e[2], e[6], name, proof) for e in edges})
    out: "dict[int, list[TurnRecord]]" = {i: [] for i in ends}

    def read(page: "list[Any]") -> None:
        for _, text, turn_n, created_at, voiced_by, session in page:
            line = Ends.message(text, proof)
            for i, pair in ends.items():
                if pair.said_in(line) is True:
                    out[i].append(TurnRecord(session, contact_scope, turn_n, text, created_at=created_at,
                                             voiced_by=voiced_by))

    async for page in messages_of(conn, contact_scope, _TURNS):
        await asyncio.to_thread(read, page)
    return out


async def read(conn: Any, scope: str, right: "set[int]") -> Stored:
    """Inside the simulation's transaction, after its steps: the graph alone, never a message."""
    return Stored(await fetch(conn, _EDGES, (scope,)), await fetch(conn, _NODES, (scope,)), right)


def _heard_by(edge: Any, heard: Heard, judge: Judge, declared: "list[tuple[str, str]]"
              ) -> "tuple[frozenset[str], str]":
    """``(the personas that sign it, why none does)``."""
    signed: "set[str]" = set()
    reasons = {NOT_SAID}
    for contact, turns in heard.get(edge[0]) or [("", [])]:
        personas, why = judge(EdgeCandidate(edge[2], edge[6], edge[4], source_type=edge[3],
                                            target_type=edge[7], turns=turns, declared=declared), contact)
        if personas:
            signed.update(personas)
        elif why in WHY_NOT:
            reasons.add(why)
        else:
            raise UpkeepRefused(UNREADABLE, "the rule of entry answered a reason that is not of the list")
    if signed:
        return frozenset(signed), ""
    return frozenset(), next(why for why in WHY_NOT if why in reasons)


def count(stored: Stored, heard: Heard, preview: Preview, *, now: datetime) -> "dict[str, Any]":
    """Numbers and persona ids only."""
    rules, limits = preview.rules, checked_limits(preview.limits)
    subjects = {i: when for i, _, kind, when in stored.nodes if kind in rules.subject_types}
    declared = [(label, kind) for _, label, kind, _ in stored.nodes if kind == "PERSON"]
    tally: "Counter[str]" = Counter()
    kept: "list[tuple[int, int, int, frozenset[str]]]" = []
    tonight: "list[tuple[int, int, int, frozenset[str]]]" = []
    company: "set[int]" = set()
    for edge in stored.edges:
        signed, why = rules.marks.of(edge[10]), ""
        ends = {n for n in (edge[1], edge[5]) if n in subjects}
        if edge[0] in stored.right:               # a person decided: it stays, and is nobody's excess
            tally["relations_of_a_persona" if signed else "relations_of_the_company"] += 1
            company |= set() if signed else ends
            continue
        if signed:
            tonight.append((edge[0], edge[1], edge[5], signed))
        else:
            signed, why = _heard_by(edge, heard, preview.judge, declared)
        if why in _COUNTED:
            tally[_COUNTED[why]] += 1
        else:
            tally["relations_of_a_persona" if signed else "relations_of_the_company"] += 1
            kept.append((edge[0], edge[1], edge[5], signed))
            company |= set() if signed else ends
    held = plan(subjects, kept, limits, stale_days=rules.stale_days, now=now).held
    left = plan(subjects, tonight, limits, stale_days=rules.stale_days, now=now).left
    owned = {n for _, s, t, signed in kept if signed for n in (s, t)}
    return {**{k: tally[k] for k in ("relations_out_of_list", "relations_out_of_profile",
                                     "people_relations_without_proof", "relations_of_a_persona",
                                     "relations_of_the_company")},
            "subjects_over_limit": sum(left.values()),
            "subjects_of_the_company": len(company - owned),
            "personas": [{"persona_id": p, "subjects": held[p], "limit": limits[p], "over_limit": left[p]}
                         for p in limits]}
