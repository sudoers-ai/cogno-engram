"""``one_node_per_label`` and the merge across types, against a real Postgres.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the graph tables, so the
database name must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

import asyncio

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram import maintenance                                           # noqa: E402
from cogno_engram.adapters.postgres import (                                   # noqa: E402
    PostgresKnowledgeGraph,
    ensure_schema,
)
from cogno_engram.fold_migration import fold_collisions, merge_fold_collisions  # noqa: E402
from cogno_engram.types import AUDIENCE_STAFF, GraphEdge, GraphNode            # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
SCOPE = "acme"


@pytest.fixture
async def conn():
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    c = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await c.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(c, embedding_dim=8)
    yield c
    # One test drops the unique index: leave the next file an empty, migrated graph.
    await c.execute("DELETE FROM knowledge_nodes")
    await ensure_schema(c, embedding_dim=8)
    await c.close()


@pytest.fixture
def one(conn):
    return PostgresKnowledgeGraph(dsn=DSN, one_node_per_label=True)


@pytest.fixture
def per_type(conn):
    return PostgresKnowledgeGraph(dsn=DSN)


async def _rows(conn) -> list:
    cur = await conn.execute("SELECT label, node_type FROM knowledge_nodes ORDER BY id")
    return [tuple(r) for r in await cur.fetchall()]


async def _edges(conn) -> list:
    cur = await conn.execute(
        "SELECT s.label, e.relation, t.label FROM knowledge_edges e "
        "  JOIN knowledge_nodes s ON s.id = e.source_id "
        "  JOIN knowledge_nodes t ON t.id = e.target_id ORDER BY 1, 2, 3")
    return [tuple(r) for r in await cur.fetchall()]


@pytest.mark.parametrize("types, expected", [
    (["OBJECT", "CONCEPT"], ["OBJECT"]),
    (["CONCEPT", "OBJECT"], ["OBJECT"]),
    (["OBJECT", "EVENT"], ["OBJECT"]),
    (["PERSON", "CONCEPT"], ["PERSON"]),
    (["PERSON", "ORG"], ["PERSON", "ORG"]),
    (["ORG", "ANIMAL", "CONCEPT"], ["ORG", "ANIMAL"]),
])
async def test_on_follows_the_rule(conn, one, types, expected):
    for kind in types:
        await one.upsert_node(GraphNode(SCOPE, "Lume", kind))
    assert [kind for _, kind in await _rows(conn)] == expected


async def test_off_keeps_one_row_per_type_and_the_spelling_as_given(conn, per_type):
    assert PostgresKnowledgeGraph.one_node_per_label is False
    for label, kind in (("Lume", "OBJECT"), ("Lume", "CONCEPT"), ("Casa  Azul", "PLACE"),
                        ("Casa Azul", "PLACE")):
        await per_type.upsert_node(GraphNode(SCOPE, label, kind))
    assert await _rows(conn) == [("Lume", "OBJECT"), ("Lume", "CONCEPT"),
                                 ("Casa  Azul", "PLACE"), ("Casa Azul", "PLACE")]


async def test_attributes_of_another_type_only_fill_gaps(conn, one):
    first = await one.upsert_node(GraphNode(SCOPE, "Lume", "PERSON", {"identity_id": "id-1"}))
    again = await one.upsert_node(
        GraphNode(SCOPE, "Lúme", "CONCEPT", {"identity_id": "id-2", "b": 2}, [1.0] + [0.0] * 7))
    assert first == again
    node = await one.find_node(SCOPE, "lume", audience=AUDIENCE_STAFF)
    assert node.attributes == {"identity_id": "id-1", "b": 2}
    assert (node.label, node.node_type) == ("Lúme", "PERSON")       # the accent still wins
    cur = await conn.execute("SELECT embedding IS NOT NULL FROM knowledge_nodes")
    assert (await cur.fetchone())[0]


async def test_whitespace_is_one_label_for_nodes_and_edges(conn, one):
    await one.upsert_node(GraphNode(SCOPE, " Casa   Azul ", "PLACE"))
    await one.upsert_node(GraphNode(SCOPE, "casa azul", "CONCEPT"))
    await one.upsert_edge(GraphEdge(SCOPE, "Casa  Azul", "Lume", "NEAR"))
    await one.upsert_node(GraphNode(SCOPE, "Lume", "ORG"))          # promotes the bare endpoint
    assert await _rows(conn) == [("Casa Azul", "PLACE"), ("Lume", "ORG")]
    assert await _edges(conn) == [("Casa Azul", "NEAR", "Lume")]


async def test_simultaneous_writers_leave_one_node(conn, one):
    """Without the lock each writer reads "no such label" and the index, which includes the type,
    accepts them all. The edges name the same pair in both directions: the deadlock shape."""
    for i in range(8):
        a, b = f"Lume {i}", f"Vela {i}"
        await asyncio.wait_for(asyncio.gather(
            *(one.upsert_node(GraphNode(SCOPE, a, kind))
              for kind in ("OBJECT", "CONCEPT", "EVENT", "PLACE")),
            one.upsert_edge(GraphEdge(SCOPE, a, b, "NEAR")),
            one.upsert_edge(GraphEdge(SCOPE, b, a, "NEAR"))), 20)
    rows = await _rows(conn)
    assert len(rows) == 16 and len({label for label, _ in rows}) == 16, rows


class _Embedder:
    async def embed(self, text):
        return [1.0] + [0.0] * 7


async def test_reembedding_updates_both_twins_stored_before_the_option(conn, one, per_type):
    for label, kind in (("Lume", "OBJECT"), ("Lume", "CONCEPT"), ("Casa  Azul", "PLACE"),
                        ("Casa Azul", "PLACE")):
        await per_type.upsert_node(GraphNode(SCOPE, label, kind))
    before = await _rows(conn)
    assert await maintenance.reembed_knowledge_nodes(one, _Embedder(), SCOPE) == 4
    assert await _rows(conn) == before
    cur = await conn.execute("SELECT count(*) FROM knowledge_nodes WHERE embedding IS NOT NULL")
    assert (await cur.fetchone())[0] == 4


# ── the merge across types ────────────────────────────────────────────────

async def _twins(conn) -> None:
    ids = {}
    for key, label, kind, attributes in (
            ("concept", "Lume", "CONCEPT", '{"identity_id": "id-1"}'),
            ("object", "lume", "OBJECT", '{"identity_id": "id-2", "b": 2, "aliases": ["LUME"]}'),
            ("spaced", "Lume ", "EVENT", "{}"),
            ("person", "Ana", "PERSON", "{}"), ("org", "Ana", "ORG", "{}"),
            ("vela", "Vela", "PLACE", "{}"), ("vela2", "Vela", "CONCEPT", "{}"),
            ("farol", "Farol", "PLACE", "{}")):
        cur = await conn.execute(
            "INSERT INTO knowledge_nodes (scope, label, node_type, attributes) "
            "VALUES (%s, %s, %s, %s::jsonb) RETURNING id", (SCOPE, label, kind, attributes))
        ids[key] = (await cur.fetchone())[0]
    for source, target, relation in (
            ("concept", "vela", "NEAR"), ("concept", "farol", "NEAR"), ("concept", "person", "OF"),
            ("object", "farol", "NEAR"),        # duplicates the survivor's
            ("object", "person", "SOLD_BY"),    # moves
            ("spaced", "person", "SOLD_BY"),    # duplicates it, once it has moved
            ("object", "concept", "IS"),        # would be a self-loop
            ("object", "vela2", "NEAR")):       # duplicates only after BOTH groups merge
        await conn.execute(
            "INSERT INTO knowledge_edges (scope, source_id, target_id, relation) "
            "VALUES (%s, %s, %s, %s)", (SCOPE, ids[source], ids[target], relation))


def _numbers(merges) -> list:
    return [(m.collision.folded, m.collision.node_type, m.edges_repointed,
             m.duplicate_edges_removed, m.self_loops_removed, m.nodes_deleted, m.aliases)
            for m in merges]


async def test_the_merge_across_types_and_its_dry_run(conn):
    await _twins(conn)
    assert await fold_collisions(conn) == []                        # the default sees none of it
    rows, edges = await _rows(conn), await _edges(conn)

    planned = _numbers(await merge_fold_collisions(conn, across_types=True))
    assert (await _rows(conn), await _edges(conn)) == (rows, edges)
    assert planned == [("lume", "OBJECT", 2, 2, 1, 2, ["lume", "Lume "]),
                       ("vela", "PLACE", 0, 1, 0, 1, [])]

    applied = _numbers(await merge_fold_collisions(conn, dry_run=False, across_types=True))
    assert applied == planned
    assert await _rows(conn) == [("Lume", "OBJECT"), ("Ana", "PERSON"), ("Ana", "ORG"),
                                 ("Vela", "PLACE"), ("Farol", "PLACE")]
    assert await _edges(conn) == [("Lume", "NEAR", "Farol"), ("Lume", "NEAR", "Vela"),
                                  ("Lume", "OF", "Ana"), ("Lume", "SOLD_BY", "Ana")]
    cur = await conn.execute("SELECT attributes FROM knowledge_nodes WHERE label = 'Lume'")
    attributes = (await cur.fetchone())[0]
    assert attributes.pop("aliases") == ["LUME", "lume", "Lume "]
    assert attributes == {"identity_id": "id-1", "b": 2}
    assert await merge_fold_collisions(conn, dry_run=False, across_types=True) == []


async def test_the_default_dry_run_no_longer_counts_a_dropped_edge_as_repointed(conn):
    await conn.execute("DROP INDEX uq_nodes_scope_fold_type")
    ids = []
    for label in ("Lúme", "Lume", "Vela", "Farol"):
        cur = await conn.execute("INSERT INTO knowledge_nodes (scope, label) VALUES (%s, %s) "
                                 "RETURNING id", (SCOPE, label))
        ids.append((await cur.fetchone())[0])
    for source, target in ((0, 2), (0, 3), (1, 2)):
        await conn.execute("INSERT INTO knowledge_edges (scope, source_id, target_id, relation) "
                           "VALUES (%s, %s, %s, 'NEAR')", (SCOPE, ids[source], ids[target]))
    planned = _numbers(await merge_fold_collisions(conn))
    assert planned == [("lume", "CONCEPT", 0, 1, 0, 1, ["Lume"])]
    assert _numbers(await merge_fold_collisions(conn, dry_run=False)) == planned


async def test_a_label_that_names_a_person_or_an_animal_is_only_reported(conn):
    async def seed(label, *types):
        for kind in types:
            await conn.execute("INSERT INTO knowledge_nodes (scope, label, node_type) "
                               "VALUES (%s, %s, %s)", (SCOPE, label, kind))
    await seed("Ana", "PERSON", "CONCEPT")
    await seed("Lume", "CONCEPT", "OBJECT")
    await seed("Rex", "ORG", "ANIMAL", "CONCEPT")    # the concept lands on ORG, beside the animal

    def summary(merges):
        return [(m.collision.folded, m.report_only, m.nodes_deleted) for m in merges]

    expected = [("ana", True, 0), ("lume", False, 1), ("rex", True, 0)]
    assert summary(await merge_fold_collisions(conn, across_types=True)) == expected
    assert summary(await merge_fold_collisions(conn, dry_run=False, across_types=True)) == expected
    people = [("Ana", "PERSON"), ("Ana", "CONCEPT")]
    animals = [("Rex", "ORG"), ("Rex", "ANIMAL"), ("Rex", "CONCEPT")]
    assert await _rows(conn) == [*people, ("Lume", "OBJECT"), *animals]

    merged = await merge_fold_collisions(conn, dry_run=False, across_types=True,
                                         merge_people_and_animals=True)
    assert summary(merged) == [("ana", False, 1), ("rex", False, 1)]
    assert await _rows(conn) == [("Ana", "PERSON"), ("Lume", "OBJECT"), ("Rex", "ORG"),
                                 ("Rex", "ANIMAL")]
