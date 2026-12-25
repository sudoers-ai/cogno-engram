"""``schema_probe`` against a real Postgres: a schema in date passes, and a missing column is found.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so the database
name must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.postgres import (                                   # noqa: E402
    PostgresKnowledgeGraph, PostgresStore, ensure_schema)
from cogno_engram.schema_probe import probe_graph_schema, probe_store_schema   # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
DIM = 8


async def _connect():
    return await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)


@pytest.fixture
async def pg():
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=DIM)
    await conn.close()
    return DSN


async def _both(dsn, *, dim=DIM):
    return (await probe_graph_schema(PostgresKnowledgeGraph(dsn=dsn), embedding_dim=dim),
            await probe_store_schema(PostgresStore(dsn=dsn), embedding_dim=dim))


async def _rows() -> int:
    conn = await _connect()
    try:
        cur = await conn.execute(
            "SELECT (SELECT count(*) FROM turns) + (SELECT count(*) FROM memories) + "
            "(SELECT count(*) FROM knowledge_nodes) + (SELECT count(*) FROM knowledge_edges)")
        return (await cur.fetchone())[0]
    finally:
        await conn.close()


@pytest.mark.parametrize("dim", [DIM, None])
async def test_a_schema_in_date_is_ok_and_the_probe_leaves_no_row(pg, dim):
    graph, store = await _both(pg, dim=dim)
    assert (graph.status, store.status) == ("ok", "ok")
    assert await _rows() == 0


@pytest.mark.parametrize("table, column, read", [
    ("knowledge_edges", "status", "walk"),
    ("knowledge_edges", "audience", "walk"),
    ("knowledge_nodes", "embedding", "find_nodes_by_embedding"),
    ("turns", "voiced_by", "recent_turns"),
    ("memories", "first_heard_by", "load_memories"),
    ("memories", "embedding", "load_memories"),
])
async def test_a_column_a_migration_never_added_is_found_by_the_read_that_needs_it(pg, table, column, read):
    conn = await _connect()
    await conn.execute(f"ALTER TABLE {table} DROP COLUMN {column} CASCADE")
    await conn.close()
    graph, store = await _both(pg)
    broken, healthy = (graph, store) if table.startswith("knowledge") else (store, graph)
    assert (broken.status, broken.public) == ("stale", f"{read}: unmigrated")
    assert column in broken.detail, "the server's own words name the column, for the operator"
    assert healthy.status == "ok"


async def test_a_server_that_is_not_there_is_unverified_and_its_password_is_not_repeated(pg):
    nowhere = psycopg.conninfo.make_conninfo(pg, port=1, password="hunter2")
    for verdict in await _both(nowhere):
        assert verdict.status == "unverified" and verdict.public.endswith(": unreachable")
        read = verdict.public.split(":")[0]
        assert verdict.detail == f"{read}: OperationalError"


async def test_a_password_with_an_at_sign_is_not_repeated_in_part_by_any_redaction(pg):
    tail = "ter2"
    dsn = f"postgresql://app:hun@{tail}@127.0.0.1:1/engram_test"
    for redact in (None, lambda text: text):
        store = await probe_store_schema(PostgresStore(dsn=dsn), redact=redact)
        assert store.status == "unverified" and tail not in store.detail + store.public
