"""``retention`` against a real Postgres: the count and the deletion agree, and the guards hold in SQL.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so the database
name must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.postgres import PostgresStore, ensure_schema        # noqa: E402
from cogno_engram.retention import RETENTION_DAYS, retention_scopes, sweep_once  # noqa: E402
from cogno_engram.types import MemoryRecord                                    # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
A, B = "acme/u1", "acme/u2"


@pytest.fixture
async def store():
    """In each scope: an old guess, an old confirmed fact and a new guess."""
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8)
    store = PostgresStore(dsn=DSN)
    for scope in (A, B):
        for content, confidence in (("an old guess", 0.4), ("an old fact", 1.0), ("a new guess", 0.4)):
            await store.save_memory(MemoryRecord(scope, "fact", content, confidence=confidence))
    # `save_memory` stamps the row with now(): the age is written by hand.
    await conn.execute("UPDATE memories SET created_at = now() - make_interval(days => %s) "
                       "WHERE content LIKE 'an old%%'", (RETENTION_DAYS + 1,))
    await conn.close()
    return store


async def _held(store, scope) -> "set[str]":
    return {m.content for m in await store.load_memories(scope, limit=50)}


async def test_the_dry_number_is_the_armed_one_and_the_confirmed_fact_stays(store):
    scopes = await retention_scopes(store)
    assert scopes == [A, B]
    assert await sweep_once(store, scopes=scopes) == (2, 2)
    assert len(await _held(store, A)) == 3, "a dry pass deletes nothing"
    assert await sweep_once(store, scopes=scopes, dry_run=False) == (2, 2)
    assert await _held(store, A) == await _held(store, B) == {"an old fact", "a new guess"}
    assert await sweep_once(store, scopes=scopes, dry_run=False) == (0, 2)


async def test_the_cap_and_the_scope_hold(store):
    assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=1) == (1, 2)
    assert len(await _held(store, B)) == 3
    assert await sweep_once(store, scopes=[], dry_run=False) == (0, 0)
    with pytest.raises(ValueError):
        await sweep_once(store, scopes=[""], dry_run=False)
    assert len(await _held(store, B)) == 3
