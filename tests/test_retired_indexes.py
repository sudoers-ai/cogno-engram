"""The indexes no read of this library uses: ``ensure_schema`` creates none and drops the old ones.

No database here. ``ensure_schema`` runs over a connection that records every statement, so what is
pinned is the DDL a real one would receive, and ``load_memories`` runs over the same kind of
connection, so the reason to retire the vector index (no query can use it) is read from the
statements the library sends. What Postgres does with them is
``test_retired_indexes_postgres.py``.
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters import postgres as pg  # noqa: E402
from cogno_engram.types import AUDIENCE_STAFF, RetrievalQuery  # noqa: E402

IDLE, INTRANS = psycopg.pq.TransactionStatus.IDLE, psycopg.pq.TransactionStatus.INTRANS
RETIRED = {"idx_memories_embedding": "memories", "idx_edges_source": "knowledge_edges"}


class _Cursor:
    def __init__(self, row):
        self._row = row

    async def fetchone(self):
        return self._row

    async def fetchall(self):
        return []


class _Conn:
    """Records what it is asked to run. ``present`` maps an index it "has" to "is it partitioned";
    ``refuse`` maps one to the error its DROP answers with."""

    def __init__(self, present=None, refuse=None, *, autocommit=True, status=IDLE, dict_rows=False):
        self.present, self.refuse = dict(present or {}), dict(refuse or {})
        self.autocommit = autocommit
        self.info = SimpleNamespace(transaction_status=status)
        self.dict_rows = dict_rows
        self.ran: "list[tuple[str, tuple]]" = []

    async def execute(self, sql, params=None):
        self.ran.append((" ".join(sql.split()), tuple(params or ())))
        if "FROM pg_index" in sql:
            index, table = params
            if index not in self.present or RETIRED[index] != table:
                return _Cursor(None)
            row = {"partitioned": self.present[index], "lock_timeout": "7s"}
            return _Cursor(row if self.dict_rows else tuple(row.values()))
        for index, error in self.refuse.items():
            if sql.startswith("DROP INDEX") and sql.endswith(f" {index}"):
                raise error("the message of the server")
        if "information_schema.columns" in sql:
            return _Cursor((1,))                       # every column is already there
        return _Cursor(None)

    @asynccontextmanager
    async def transaction(self):
        self.ran.append(("BEGIN", ()))
        try:
            yield
        except BaseException:
            self.ran.append(("ROLLBACK", ()))
            raise
        self.ran.append(("COMMIT", ()))

    @property
    def sql(self) -> "list[str]":
        return [sql for sql, _ in self.ran]

    def after(self, index: str) -> "list[tuple[str, tuple]]":
        """What ran from the question about ``index`` on, up to the next one."""
        asked = [i for i, (sql, _) in enumerate(self.ran) if "FROM pg_index" in sql]
        start = next(i for i in asked if self.ran[i][1][0] == index)
        end = next((i for i in asked if i > start), len(self.ran))
        return self.ran[start + 1:end]


async def _schema(conn=None, **kwargs) -> _Conn:
    conn = conn or _Conn()
    await pg.ensure_schema(conn, embedding_dim=8, **kwargs)
    return conn


def _created(conn: _Conn) -> "dict[str, str]":
    """``{index name: its table and columns}`` of every index the schema creates."""
    found = {}
    for sql in conn.sql:
        m = re.match(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS (\w+) ON (.+)", sql)
        if m:
            found[m.group(1)] = m.group(2)
    return found


# ── what the DDL creates ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("partitioned", [False, True])
async def test_the_MEMORIES_have_no_vector_index_and_keep_the_others(partitioned):
    created = _created(await _schema(partition_by_scope=partitioned))
    on_memories = {name: on for name, on in created.items() if on.startswith("memories ")}
    assert on_memories == {
        "idx_memories_scope_time": "memories (scope, created_at DESC)",
        "idx_memories_tsv": "memories USING gin (tsv)",
    }


async def test_CONTROL_the_NODES_keep_theirs_because_their_search_orders_by_the_bare_distance():
    created = _created(await _schema())
    assert created["idx_nodes_embedding"] == \
        "knowledge_nodes USING hnsw (embedding vector_cosine_ops)"


async def test_the_EDGES_have_no_index_on_the_source_alone_and_keep_the_others():
    created = _created(await _schema())
    on_edges = {name: on for name, on in created.items() if on.startswith("knowledge_edges ")}
    assert on_edges == {
        "idx_edges_scope_status": "knowledge_edges (scope, status)",
        "idx_edges_session": "knowledge_edges (scope, source_session)",
        "idx_edges_audience": "knowledge_edges (scope, audience)",
        "idx_edges_target": "knowledge_edges (target_id)",
    }


async def test_CONTROL_the_UNIQUE_that_serves_a_lookup_by_source_still_BEGINS_with_it():
    """What the plain index was a copy of. Reorder these columns and the edges that leave a node
    are found by reading the whole table."""
    (table,) = [sql for sql in (await _schema()).sql
                if sql.startswith("CREATE TABLE IF NOT EXISTS knowledge_edges ")]
    assert "UNIQUE (source_id, target_id, relation)" in table


async def test_no_retired_name_is_created():
    assert set(dict(pg._RETIRED_INDEXES)) == set(RETIRED)
    assert not set(_created(await _schema())) & set(RETIRED)


# ── how the old ones go ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("index,table", RETIRED.items())
async def test_a_database_that_never_had_the_index_is_asked_ONE_question(index, table):
    conn = await _schema()
    assert conn.after(index) == []
    assert not [sql for sql in conn.sql if "lock_timeout'" in sql and "set_config" in sql]


@pytest.mark.parametrize("dict_rows", [False, True])
@pytest.mark.parametrize("index", RETIRED)
async def test_a_plain_index_goes_CONCURRENTLY_and_the_sessions_timeout_comes_back(index, dict_rows):
    conn = await _schema(_Conn({index: False}, dict_rows=dict_rows))
    assert conn.after(index) == [
        ("SELECT set_config('lock_timeout', %s, %s)", (pg.RETIRED_INDEX_LOCK_TIMEOUT, False)),
        (f"DROP INDEX CONCURRENTLY IF EXISTS {index}", ()),
        ("SELECT set_config('lock_timeout', %s, %s)", ("7s", False)),
    ]


@pytest.mark.parametrize("index", RETIRED)
@pytest.mark.parametrize("partitioned,autocommit,status", [
    (True, True, IDLE),             # Postgres refuses CONCURRENTLY on a partitioned index
    (False, True, INTRANS),         # the caller opened a transaction by hand
    (False, False, INTRANS),        # a connection without autocommit is always inside one
])
async def test_otherwise_it_goes_inside_a_transaction_of_its_own(index, partitioned, autocommit,
                                                                 status):
    conn = await _schema(_Conn({index: partitioned}, autocommit=autocommit, status=status))
    assert conn.after(index) == [
        ("BEGIN", ()),
        ("SELECT set_config('lock_timeout', %s, %s)", (pg.RETIRED_INDEX_LOCK_TIMEOUT, True)),
        (f"DROP INDEX IF EXISTS {index}", ()),
        ("SELECT set_config('lock_timeout', %s, %s)", ("7s", True)),
        ("COMMIT", ()),
    ]


@pytest.mark.parametrize("index", RETIRED)
@pytest.mark.parametrize("partitioned", [False, True])
async def test_the_drop_waits_THREE_SECONDS_for_each_lock_and_never_without_a_limit(index,
                                                                                    partitioned):
    """The value itself, spelled out: ``"0"`` means "wait for ever" to Postgres, and whoever comes
    after a waiting ``ACCESS EXCLUSIVE`` waits behind it."""
    ran = (await _schema(_Conn({index: partitioned}))).after(index)
    drop = next(i for i, (sql, _) in enumerate(ran) if sql.startswith("DROP INDEX"))
    assert ran[drop - 1] == ("SELECT set_config('lock_timeout', %s, %s)", ("3s", partitioned))


async def test_the_drops_are_the_LAST_step_of_the_schema():
    conn = await _schema(_Conn({index: False for index in RETIRED}))
    first = next(i for i, sql in enumerate(conn.sql) if "FROM pg_index" in sql)
    assert not [sql for sql in conn.sql[first:] if sql.startswith(("CREATE", "ALTER"))]


@pytest.mark.parametrize("error", [
    "LockNotAvailable", "QueryCanceled", "DeadlockDetected",          # the lock did not come
    "DiskFull", "DependentObjectsStillExist", "InsufficientPrivilege", "InternalError_"])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("index,table", RETIRED.items())
async def test_a_drop_the_database_REFUSES_is_LOGGED_and_the_next_start_tries_again(
        index, table, partitioned, error, caplog):
    conn = _Conn({i: partitioned for i in RETIRED}, {index: getattr(psycopg.errors, error)})
    with caplog.at_level(logging.INFO, logger="cogno_engram"):
        await _schema(conn)                                           # does not raise
    lines = [r.getMessage() for r in caplog.records if "retired_index_kept" in r.getMessage()]
    assert lines == [f"stage=schema event=retired_index_kept index={index} table={table} "
                     f"error={error} remedy=retried_at_the_next_start"]
    # The session is not left with our timeout: put back by hand, or undone by the rollback.
    last = conn.after(index)[-1]
    assert last == (("ROLLBACK", ()) if partitioned
                    else ("SELECT set_config('lock_timeout', %s, %s)", ("7s", False)))
    # One index that has to wait does not keep the others.
    dropped = [r.getMessage() for r in caplog.records if "retired_index_dropped" in r.getMessage()]
    assert len(dropped) == len(RETIRED) - 1

    conn.refuse.clear()
    conn.ran.clear()
    await _schema(conn)
    assert [sql for sql in conn.sql if sql.startswith("DROP INDEX") and sql.endswith(index)]


async def test_CONTROL_an_error_that_is_NOT_the_databases_still_stops_the_start():
    index = next(iter(RETIRED))
    with pytest.raises(TypeError):
        await _schema(_Conn({index: False}, {index: TypeError}))


# ── why the vector index could go: what `load_memories` orders by ───────────────────────────────

_VECTOR = [1.0] + [0.0] * 7


def _order_by(sql: str) -> str:
    """The expression a statement orders by, with a name the statement defines read through."""
    order = re.search(r"ORDER BY (.+?) (?:DESC|ASC)", sql.rsplit(" FROM ", 1)[1]
                      if "s.rank" not in sql else sql[sql.rindex("ORDER BY"):]).group(1)
    if order == "score":
        return re.search(r"created_at, (\(.+\)) AS score FROM", sql).group(1)
    if order == "s.rank":
        return re.search(r"m\.created_at, (.+?) AS rank,", sql).group(1)
    return order


@pytest.mark.parametrize("any_term", [False, True])
@pytest.mark.parametrize("min_score", [None, 0.1])
@pytest.mark.parametrize("text", ["", "blue car"])
async def test_no_memory_search_orders_by_the_BARE_distance(any_term, min_score, text):
    """A vector index answers ``ORDER BY embedding <=> $1`` and nothing else. The day one of these
    does order by it, the index has a reader again and comes back, under a new name."""
    conn, store = _Conn(), pg.PostgresStore(dsn="unused", memory_any_term=any_term)

    @asynccontextmanager
    async def lend():
        yield conn

    store._conn = lend
    await store.load_memories("t/one", query=RetrievalQuery(text=text, embedding=_VECTOR),
                              min_score=min_score)
    (sql, _), = conn.ran
    order = _order_by(sql)
    assert "<=>" in order and "feedback_score" in order, order


async def test_CONTROL_the_node_search_DOES_order_by_the_bare_distance():
    conn, graph = _Conn(), pg.PostgresKnowledgeGraph(dsn="unused")

    @asynccontextmanager
    async def lend():
        yield conn

    graph._conn = lend
    await graph.find_nodes_by_embedding("t/one", _VECTOR, audience=AUDIENCE_STAFF)
    assert [sql for sql in conn.sql
            if sql.endswith("ORDER BY n.embedding <=> %s::vector LIMIT %s")]
