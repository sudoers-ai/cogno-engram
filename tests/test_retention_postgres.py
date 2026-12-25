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


async def test_a_scope_larger_than_the_cap_leaves_in_three_passes_the_oldest_first(store):
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for i in range(7):                                       # with «an old guess», eight; «0» the oldest
        await store.save_memory(MemoryRecord(A, "fact", str(i), confidence=0.4))
        await conn.execute("UPDATE memories SET created_at = now() - make_interval(days => %s) "
                           "WHERE scope = %s AND content = %s", (RETENTION_DAYS + 90 - i, A, str(i)))
    await conn.close()
    kept = {"an old fact", "a new guess"}
    assert await sweep_once(store, scopes=[A], max_per_pass=3) == (3, 1), "dry, the same number"
    for removed, left in ((3, {"3", "4", "5", "6", "an old guess"}), (3, {"6", "an old guess"}),
                          (2, set()), (0, set())):
        assert await sweep_once(store, scopes=[A], dry_run=False, max_per_pass=3) == (removed, 1)
        assert await _held(store, A) == left | kept
    assert len(await _held(store, B)) == 3, "another scope is not touched"


async def test_the_limit_of_the_store_counts_what_it_would_take(store):
    async def ask(**kw):
        return await store.delete_memories(A, max_confidence=0.75, **kw)
    assert [await ask(dry_run=True, limit=n) for n in (0, 1, 2, 9)] == [0, 1, 2, 2]
    assert await ask(limit=0) == 0 and len(await _held(store, A)) == 3
    with pytest.raises(ValueError):
        await ask(limit=-1)
    assert await ask(limit=1) == 1
    assert await _held(store, A) == {"an old fact", "a new guess"}, "the older of the two went"


@pytest.mark.parametrize("blank", [None, 0, ""])
async def test_only_the_literal_false_deletes(store, blank):
    assert await sweep_once(store, scopes=[A, B], dry_run=blank) == (2, 2)
    assert len(await _held(store, A)) == len(await _held(store, B)) == 3


async def test_the_cap_and_the_scope_hold(store):
    assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=1) == (1, 2)
    assert len(await _held(store, B)) == 3
    assert await sweep_once(store, scopes=[], dry_run=False) == (0, 0)
    with pytest.raises(ValueError):
        await sweep_once(store, scopes=[""], dry_run=False)
    assert len(await _held(store, B)) == 3
