"""A database with the retired indexes loses them at its next start, and answers as before.

Against a real Postgres + pgvector, on a schema that has the indexes an older version created (their
DDL is copied below as it was), once with plain tables and once with ``memories`` partitioned:

* ``ensure_schema`` drops exactly those, children of a partitioned one included, and a second run
  finds nothing to do;
* the same searches return the same rows, in the same order, before and after;
* the premise: with every other plan made expensive, the planner answers a bare-distance query
  from the vector index and still cannot use it for what ``load_memories`` sends;
* a reader that holds the table does not fail the start or hold it up: the index stays, the
  log says so, and the next start drops it;
* the caller's ``lock_timeout`` is what it was.

Gated like the rest of the Postgres suite: it aims at ``engram_test`` by itself and skips when
nothing is listening. It DROPs and recreates the tables. Every scope and text here is invented.
"""

from __future__ import annotations

import logging
import math
import re
from contextlib import asynccontextmanager

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg.rows import dict_row  # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

from cogno_engram.adapters import postgres as pg  # noqa: E402
from cogno_engram.types import MemoryRecord, RetrievalQuery  # noqa: E402

DSN = resolve_test_dsn()
EMB_DIM, PARTITIONS = 8, 4
SCOPE, OTHER = "t-one/ana", "t-two/bia"
QUERY = [1.0] + [0.0] * (EMB_DIM - 1)

#: What an older version ran, word for word.
OLD_DDL = {
    "idx_memories_embedding":
        "CREATE INDEX IF NOT EXISTS idx_memories_embedding ON memories "
        "USING hnsw (embedding vector_cosine_ops)",
}


def _at(step: int) -> "list[float]":
    """A unit vector whose distance to ``QUERY`` grows with ``step``."""
    return [math.cos(step * 0.05), math.sin(step * 0.05)] + [0.0] * (EMB_DIM - 2)


async def _connect(**kwargs):
    return await psycopg.AsyncConnection.connect(DSN, connect_timeout=3, row_factory=dict_row,
                                                 **{"autocommit": True, **kwargs})


async def _start(conn, partitioned: bool) -> None:
    await pg.ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=partitioned,
                           partitions=PARTITIONS)


async def _indexes(conn) -> "dict[str, str]":
    cur = await conn.execute(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()")
    return {r["indexname"]: r["indexdef"] for r in await cur.fetchall()}


def _vector_indexes(indexes: "dict[str, str]") -> "set[str]":
    """The vector indexes of ``memories``: the declared one and, partitioned, one per child."""
    return {name for name, ddl in indexes.items()
            if re.search(r"\bmemories(_p\d+)? USING hnsw", ddl)}


async def _age(conn) -> None:
    """Give the schema back the indexes an older version created."""
    for ddl in OLD_DDL.values():
        await conn.execute(ddl)
    assert set(OLD_DDL) <= set(await _indexes(conn)), "fixture: the old indexes must exist"


@pytest.fixture(params=[False, True], ids=["flat", "partitioned"])
async def old(request):
    """``(connection, partitioned)`` on a database an older version left, with memories in it."""
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to a reachable Postgres+pgvector to run")
    try:
        conn = await _connect()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"test Postgres unreachable ({type(exc).__name__})")
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await _start(conn, request.param)
    await _age(conn)
    store = pg.PostgresStore(dsn=DSN)
    for scope, count in ((SCOPE, 12), (OTHER, 30)):
        for i in range(count):
            await store.save_memory(MemoryRecord(scope, "fact", f"note {i} about the boat",
                                                 embedding=_at(i)))
            await conn.execute("UPDATE memories SET feedback_score = %s "
                               "WHERE scope = %s AND content = %s",
                               (i % 3, scope, f"note {i} about the boat"))
    await conn.execute("ANALYZE memories")
    yield conn, request.param
    await conn.close()


async def _searches() -> "dict[str, list[str]]":
    """The ids every shape of the memory search returns, in order."""
    default = pg.PostgresStore(dsn=DSN)
    any_term = pg.PostgresStore(dsn=DSN, memory_any_term=True)
    vector, both = RetrievalQuery(embedding=QUERY), RetrievalQuery(text="boat", embedding=QUERY)
    found = {
        "vector": await default.load_memories(SCOPE, query=vector, limit=5),
        "hybrid": await default.load_memories(SCOPE, query=both, limit=5),
        "vector, min_score": await default.load_memories(SCOPE, query=vector, limit=5,
                                                         min_score=0.01),
        "hybrid, any term": await any_term.load_memories(SCOPE, query=both, limit=5),
        "recent": await default.load_memories(SCOPE, limit=5),
    }
    return {name: [m.id for m in rows] for name, rows in found.items()}


async def test_the_start_drops_the_old_indexes_and_ONLY_them(old):
    conn, partitioned = old
    before = await _indexes(conn)
    vector = _vector_indexes(before)
    assert len(vector) == (1 + PARTITIONS if partitioned else 1), "fixture: parent and children"

    await _start(conn, partitioned)
    after = await _indexes(conn)
    assert set(before) - set(after) == vector | set(OLD_DDL)
    assert set(after) <= set(before)

    await _start(conn, partitioned)
    assert await _indexes(conn) == after, "a second start changes nothing"


async def test_the_memory_search_returns_the_SAME_rows(old):
    conn, partitioned = old
    before = await _searches()
    assert all(len(ids) == 5 for ids in before.values()), before
    await _start(conn, partitioned)
    assert "idx_memories_embedding" not in await _indexes(conn)
    assert await _searches() == before


async def _plan(conn, sql: str, params) -> str:
    """The plan, with the ones that do not come sorted from an index made expensive."""
    async with conn.transaction():
        for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
            await conn.execute(f"SET LOCAL {setting} = off")
        cur = await conn.execute("EXPLAIN " + sql, params)
        return "\n".join(r["QUERY PLAN"] for r in await cur.fetchall())


async def test_PREMISE_the_planner_cannot_use_the_vector_index_for_what_the_store_sends(old):
    conn, _ = old
    vector_indexes = _vector_indexes(await _indexes(conn))
    bare = await _plan(conn, "SELECT id FROM memories WHERE scope = %s AND embedding IS NOT NULL "
                             "ORDER BY embedding <=> %s::vector LIMIT 5",
                       (SCOPE, pg._vec(QUERY)))
    assert any(name in bare for name in vector_indexes), f"the control: the index answers\n{bare}"

    sent: list = []

    class _Records:
        async def execute(self, sql, params=None):
            sent.append((sql, params))
            return await conn.execute(sql, params)

    @asynccontextmanager
    async def lend():
        yield _Records()

    for store in (pg.PostgresStore(dsn=DSN), pg.PostgresStore(dsn=DSN, memory_any_term=True)):
        store._conn = lend
        for text in ("", "boat"):
            for min_score in (None, 0.01):
                await store.load_memories(
                    SCOPE, query=RetrievalQuery(text=text, embedding=QUERY), min_score=min_score)
    assert len(sent) == 8
    for sql, params in sent:
        plan = await _plan(conn, sql, params)
        assert not [name for name in vector_indexes if name in plan], plan


@pytest.mark.parametrize("index,table", [("idx_memories_embedding", "memories")])
async def test_a_reader_that_holds_the_table_does_not_fail_the_start(old, index, table, caplog,
                                                                     monkeypatch):
    conn, partitioned = old
    monkeypatch.setattr(pg, "RETIRED_INDEX_LOCK_TIMEOUT", "200ms")
    reader = await _connect()
    try:
        with caplog.at_level(logging.INFO, logger="cogno_engram"):
            async with reader.transaction():
                await reader.execute(f"SELECT count(*) FROM {table}")
                await _start(conn, partitioned)                              # does not raise
        kept = [r.getMessage() for r in caplog.records if "retired_index_kept" in r.getMessage()]
        assert len(kept) == 1 and f"index={index} " in kept[0] and "LockNotAvailable" in kept[0]
        assert index in await _indexes(conn)

        await _start(conn, partitioned)                                      # nobody holds it now
        assert index not in await _indexes(conn)
    finally:
        await reader.close()


@pytest.mark.parametrize("autocommit", [True, False])
async def test_the_callers_lock_timeout_is_what_it_was(old, autocommit):
    _, partitioned = old
    caller = await _connect(autocommit=autocommit)
    try:
        await caller.execute("SET lock_timeout = '7s'")
        await _start(caller, partitioned)
        row = await (await caller.execute("SHOW lock_timeout")).fetchone()
        assert row["lock_timeout"] == "7s"
        if not autocommit:
            await caller.commit()
        assert not set(OLD_DDL) & set(await _indexes(caller))
    finally:
        await caller.close()
