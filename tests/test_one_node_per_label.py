"""One node per label: the pure rule, the in-memory adapter, the consolidation's node filter and
the merge plan. No database here; the Postgres half is in ``test_one_node_per_label_postgres.py``.
"""

from __future__ import annotations

import json

import pytest

from cogno_engram import hypnos
from cogno_engram.adapters.in_memory import InMemoryGraph, InMemoryStore
from cogno_engram.fold_migration import CollidingNode, _EdgePlan, group_across_types
from cogno_engram.folding import squeeze_label
from cogno_engram.types import (
    AUDIENCE_STAFF,
    AUDIENCE_TENANT,
    GraphEdge,
    GraphNode,
    TurnRecord,
    reuse_stored_node,
)

SCOPE = "acme"


# ── the rule ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("incoming, stored, expected", [
    ("OBJECT", [], None),
    # 1. the same type is updated, even when an older node of another type exists
    ("OBJECT", ["OBJECT"], (0, "OBJECT")),
    ("CONCEPT", ["OBJECT", "CONCEPT"], (1, "CONCEPT")),
    ("PERSON", ["ORG", "PERSON"], (1, "PERSON")),
    # 2. CONCEPT lands on whatever is stored, people included
    ("CONCEPT", ["OBJECT"], (0, "OBJECT")),
    ("CONCEPT", ["PERSON"], (0, "PERSON")),
    ("CONCEPT", ["PERSON", "ORG"], (0, "PERSON")),
    # 3. a specific type promotes a lone CONCEPT, people included
    ("EVENT", ["CONCEPT"], (0, "EVENT")),
    ("PERSON", ["CONCEPT"], (0, "PERSON")),
    # 4. two specific types: the stored one wins...
    ("EVENT", ["OBJECT"], (0, "OBJECT")),
    ("EVENT", ["CONCEPT", "OBJECT"], (1, "OBJECT")),
    # ...unless a PERSON or an ANIMAL is involved
    ("PERSON", ["ORG"], None),
    ("ORG", ["PERSON"], None),
    ("ANIMAL", ["OBJECT"], None),
    ("PERSON", ["ANIMAL"], None),
    ("PERSON", ["CONCEPT", "ORG"], None),
    ("ORG", ["CONCEPT", "PERSON"], None),
    ("ORG", ["PERSON", "OBJECT"], (1, "OBJECT")),
])
def test_the_rule(incoming, stored, expected):
    assert reuse_stored_node(incoming, stored) == expected


def test_squeeze_label_touches_whitespace_only():
    assert squeeze_label("  Casa \t Azul\n") == "Casa Azul"
    assert squeeze_label("Casas") == "Casas"          # a plural is another label


# ── the in-memory adapter ─────────────────────────────────────────────────

async def _nodes(graph, scope=SCOPE):
    return [(n.label, n.node_type) for n in await graph.list_nodes(scope, audience=AUDIENCE_STAFF)]


async def test_memory_off_is_the_historical_behaviour():
    graph = InMemoryGraph()
    first = await graph.upsert_node(GraphNode(SCOPE, "Lume", "CONCEPT", {"a": 1}))
    second = await graph.upsert_node(GraphNode(SCOPE, "Lume", "PERSON", {"a": 2}))
    await graph.upsert_node(GraphNode(SCOPE, "Casa  Azul", "PLACE"))
    await graph.upsert_node(GraphNode(SCOPE, "Casa Azul", "PLACE"))
    assert first == second
    assert await _nodes(graph) == [("Lume", "CONCEPT"), ("Casa  Azul", "PLACE"),
                                   ("Casa Azul", "PLACE")]
    lume = await graph.find_node(SCOPE, "Lume", audience=AUDIENCE_STAFF)
    assert lume.attributes == {"a": 2}


@pytest.mark.parametrize("types, expected", [
    (["OBJECT", "CONCEPT"], ["OBJECT"]),
    (["CONCEPT", "OBJECT"], ["OBJECT"]),
    (["OBJECT", "EVENT"], ["OBJECT"]),
    (["PERSON", "CONCEPT"], ["PERSON"]),
    (["PERSON", "ORG"], ["PERSON", "ORG"]),
    (["ORG", "ANIMAL", "CONCEPT"], ["ORG", "ANIMAL"]),
])
async def test_memory_on_follows_the_rule(types, expected):
    graph = InMemoryGraph(one_node_per_label=True)
    for kind in types:
        await graph.upsert_node(GraphNode(SCOPE, "Lume", kind))
    assert [kind for _, kind in await _nodes(graph)] == expected
    assert await graph.count_nodes(SCOPE, label="lume", audience=AUDIENCE_STAFF) == len(expected)


async def test_memory_attributes_of_another_type_only_fill_gaps():
    graph = InMemoryGraph(one_node_per_label=True)
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "PERSON", {"identity_id": "id-1"}))
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "CONCEPT", {"identity_id": "id-2", "b": 2}))
    node = await graph.find_node(SCOPE, "Lume", audience=AUDIENCE_STAFF)
    assert node.attributes == {"identity_id": "id-1", "b": 2}
    # the SAME type still overwrites, as it always did
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "PERSON", {"b": 3}))
    assert node.attributes == {"identity_id": "id-1", "b": 3}


async def test_memory_collapses_whitespace_in_nodes_and_edges():
    graph = InMemoryGraph(one_node_per_label=True)
    await graph.upsert_node(GraphNode(SCOPE, "Casa Azul", "PLACE"))
    await graph.upsert_node(GraphNode(SCOPE, " Casa   Azul ", "CONCEPT"))
    await graph.upsert_edge(GraphEdge(SCOPE, "Casa  Azul", "Lume", "NEAR"))
    assert await _nodes(graph) == [("Casa Azul", "PLACE"), ("Lume", "CONCEPT")]


async def test_memory_nodes_kept_apart_are_counted_and_deleted_one_at_a_time():
    graph = InMemoryGraph(one_node_per_label=True)
    await graph.upsert_node(GraphNode(SCOPE, "Lúme", "PERSON", embedding=[1.0]))
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "ORG", embedding=[1.0]))
    await graph.upsert_edge(GraphEdge(SCOPE, "Lúme", "Vela", "OWNS", audience=AUDIENCE_TENANT))

    stats = await graph.graph_stats(SCOPE, audience=AUDIENCE_STAFF)
    assert stats.by_type == {"PERSON": 1, "ORG": 1, "CONCEPT": 1}
    assert [(n.label, d) for n, d in stats.top_connected] == [("Lúme", 1), ("Vela", 1), ("Lume", 0)]
    assert len(await graph.scan_nodes(SCOPE, audience=AUDIENCE_STAFF)) == 3
    # the edge belongs to the first node: a reader who is not staff never sees the other one
    assert [n.node_type for n in await graph.list_nodes(SCOPE, audience="identity:x")] == [
        "PERSON", "CONCEPT"]
    linked = await graph.find_nodes_by_embedding(SCOPE, [1.0], audience=AUDIENCE_STAFF,
                                                 related_only=True)
    assert [n.node_type for n in linked] == ["PERSON"]

    assert await graph.delete_node(SCOPE, "LUME") is False          # names neither of the two
    assert await graph.delete_node(SCOPE, "Lume") is True
    assert await _nodes(graph) == [("Lúme", "PERSON"), ("Vela", "CONCEPT")]
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "ORG"))
    assert await graph.delete_node(SCOPE, "Lúme") is True           # takes its edge with it
    assert await _nodes(graph) == [("Vela", "CONCEPT"), ("Lume", "ORG")]
    assert await graph.has_edges(SCOPE, "Vela") is False
    await graph.upsert_node(GraphNode(SCOPE, "Lume", "PERSON"))
    assert await graph.purge_scope(SCOPE) == 3
    assert await _nodes(graph) == []


# ── the consolidation's node filter ───────────────────────────────────────

class _Backend:
    def __init__(self, relations: dict) -> None:
        self._replies = [json.dumps({"fact": []}), json.dumps(relations)]

    async def generate(self, system, prompt):
        return self._replies.pop(0), 0, 0


_RELATIONS = {
    "nodes": [{"label": "Ana", "type": "PERSON"}, {"label": "Lume", "type": "ORG"},
              {"label": "R$ 50", "type": "OBJECT"}, {"label": "Vela", "type": "OBJECT"},
              {"label": "Farol", "type": "PLACE"}],
    "edges": [{"source": "Ana", "target": "Lume", "relation": "WORKS_AT"},
              {"source": "Lume", "target": "R$ 50", "relation": "COSTS"},
              {"source": "Ana", "target": "Vela", "relation": "HAS_STATUS"}],
}


async def _consolidate(**kw):
    store, kg = InMemoryStore(), InMemoryGraph()
    await store.save_turn(TurnRecord("s1", SCOPE, 1, "a turn"))
    await hypnos.periodic_consolidate(store, _Backend(_RELATIONS), scope=SCOPE, session_id="s1",
                                      kg=kg, edge_filter=lambda s, t, r: r != "HAS_STATUS", **kw)
    return kg


async def test_without_a_node_filter_every_listed_node_is_written():
    kg = await _consolidate()
    assert [label for label, _ in await _nodes(kg)] == ["Ana", "Lume", "R$ 50", "Vela", "Farol"]


async def test_the_node_filter_vetoes_the_label_its_edges_and_every_unlinked_node():
    kg = await _consolidate(node_filter=lambda label: not label.startswith("R$"))
    # "R$ 50" is vetoed (and its edge does not bring it back), "Vela" lost its only edge to the
    # edge filter, "Farol" never had one
    assert await _nodes(kg) == [("Ana", "PERSON"), ("Lume", "ORG")]
    assert [e.relation for e in await kg.walk(SCOPE, "Ana", audience=AUDIENCE_STAFF)] == ["WORKS_AT"]


# ── the merge across types: grouping and dry-run arithmetic ───────────────

@pytest.mark.parametrize("types, expected", [
    (["CONCEPT", "OBJECT", "EVENT"], [("OBJECT", 3)]),
    (["ORG", "PERSON"], [("ORG", 1), ("PERSON", 1)]),
    (["CONCEPT", "PERSON", "ORG"], [("PERSON", 2), ("ORG", 1)]),
])
def test_grouping_replays_the_rule(types, expected):
    rows = [CollidingNode(i, "Lume", 0, node_type=kind) for i, kind in enumerate(types)]
    assert [(kind, len(members)) for kind, members in group_across_types(rows)] == expected


def test_the_plan_counts_repointed_and_duplicate_edges_apart():
    # survivor 1, losers 2 and 3, neighbours 8 and 9
    plan = _EdgePlan({10: (1, 9, "R"), 11: (2, 9, "R"), 12: (2, 8, "R"), 13: (3, 8, "R"),
                      14: (2, 1, "R")})
    assert plan.absorb(1, 2) == (1, 1, 1)       # 11 duplicates 10, 14 is a loop, 12 moves
    assert plan.absorb(1, 3) == (1, 0, 0)       # 13 duplicates 12 where 12 NOW is
    assert plan.edges == {10: (1, 9, "R"), 12: (1, 8, "R")}
