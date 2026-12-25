"""
Integration tests for the Postgres + pgvector adapter.

Gated: they need a real Postgres with the ``vector`` extension. They aim at ``engram_test``
by themselves — on the server ``COGNO_PG_DSN`` already names, else on libpq's defaults — and
auto-skip when nothing is listening there. The fixture DROPs and recreates the engram tables
(with a tiny embedding dim) so runs are deterministic, which is why the destination is chosen
for you rather than typed.

**The connection must end in ``engram_test`` (or CI's ``engram_ctest``) on this machine**, as the
driver reads it, or ``tests/conftest.py`` aborts the run: these tests do not just delete rows, they leave the schema with a ``vector(8)`` embedding column
that a real 768-dimension embedder cannot write to. The example below used to say
``/postgres`` — a database that exists on every server, production ones included.

    docker run -d --rm --name engram-pg -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=engram_test -p 5432:5432 pgvector/pgvector:pg16
    python3 -m pytest tests/test_postgres_integration.py     # ← no DSN to type

``ENGRAM_TEST_DSN`` still overrides, for another server on this machine.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg.rows import dict_row  # noqa: E402

from cogno_engram.adapters.postgres import (  # noqa: E402
    _partition_existing_table,
    PostgresKnowledgeGraph,
    PostgresStore,
    ensure_schema,
)
from cogno_engram.types import (  # noqa: E402
    AUDIENCE_STAFF,
    AUDIENCE_TENANT,
    EDGE_ACCEPTED,
    EDGE_PROPOSED,
    audience_for,
    GraphEdge,
    GraphNode,
    HybridWeights,
    MemoryRecord,
    RetrievalQuery,
    TurnRecord,
)

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
EMB_DIM = 8

# (asyncio_mode=auto in pyproject handles the async marker — no module pytestmark)


async def _connect():
    return await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)


async def _pg_available() -> bool:
    if not DSN:
        return False
    try:
        conn = await _connect()
        await conn.close()
        return True
    except Exception:
        return False


@pytest.fixture
async def pg():
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to a reachable Postgres+pgvector to run")
    conn = await _connect()
    for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
    await ensure_schema(conn, embedding_dim=EMB_DIM)
    await conn.close()
    yield DSN


@pytest.fixture
def store(pg):
    return PostgresStore(dsn=pg, mask_pii=True)


@pytest.fixture
def graph(pg):
    return PostgresKnowledgeGraph(dsn=pg)


def _emb(*head):
    """Build an EMB_DIM-wide vector from a few leading values (rest zeros)."""
    v = list(head) + [0.0] * (EMB_DIM - len(head))
    return v[:EMB_DIM]


# ── sessions / turns ──────────────────────────────────────────────────────

async def test_session_and_turn_roundtrip(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.save_turn(TurnRecord(s.id, scope, 2, "second"))
    await store.save_turn(TurnRecord(s.id, scope, 1, "first"))
    turns = await store.load_turns(s.id)
    assert [t.turn_n for t in turns] == [1, 2]
    assert (await store.get_session(s.id)).scope == scope


@pytest.mark.asyncio
async def test_turn_trace_jsonb_roundtrip_and_upsert(store):
    from cogno_engram.types import TurnTrace
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    aristo = {"ner": {"aristotelian": {"QUANTITY": {"tag": "45 REAIS", "desc": "amount"}}}}
    await store.save_turn_trace(TurnTrace(s.id, scope, 1, aristo))
    got = await store.traces_for_session(s.id)
    assert len(got) == 1
    assert got[0].trace["ner"]["aristotelian"]["QUANTITY"]["tag"] == "45 REAIS"   # jsonb → dict
    # UPSERT replaces, not duplicates
    await store.save_turn_trace(TurnTrace(s.id, scope, 1, {"ner": {"intent": "SOCIAL"}}))
    got = await store.traces_for_session(s.id)
    assert len(got) == 1 and got[0].trace["ner"]["intent"] == "SOCIAL"


async def test_admin_traces_subtree_since_and_pagination(store):
    """Mirror of the in-memory contract on the real adapter: subtree (not prefix) match,
    newest-first, inclusive ``since``, total independent of the page."""
    from datetime import datetime, timedelta, timezone

    from cogno_engram.types import TurnTrace

    tenant = f"t{uuid4().hex[:8]}"
    t0 = datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc)
    sids = [str(uuid4()) for _ in range(4)]
    for i, (scope, sid) in enumerate([(f"{tenant}/u1", sids[0]), (f"{tenant}/u1", sids[0]),
                                      (f"{tenant}/u2", sids[1]), (f"{tenant}x/u9", sids[2]),
                                      (f"other/{tenant}", sids[3])]):
        await store.save_turn_trace(TurnTrace(sid, scope, i, {"i": i},
                                              created_at=t0 + timedelta(hours=i)))
    rows, total = await store.admin_traces(tenant)
    assert total == 3 and [r.trace["i"] for r in rows] == [2, 1, 0]
    rows, total = await store.admin_traces(tenant, since=t0 + timedelta(hours=1))
    assert total == 2 and [r.trace["i"] for r in rows] == [2, 1]
    rows, total = await store.admin_traces(tenant, limit=1, offset=2)
    assert total == 3 and [r.trace["i"] for r in rows] == [0]


async def test_admin_turns_subtree_pagination_and_scopes(store):
    # a unique tenant prefix so the assertion is isolated from other tests' rows
    tenant = f"adm{uuid4().hex[:8]}"
    s1 = await store.create_session(f"{tenant}/u1")
    s2 = await store.create_session(f"{tenant}/u2")
    await store.save_turn(TurnRecord(s1.id, f"{tenant}/u1", 0, "a"))
    await store.save_turn(TurnRecord(s2.id, f"{tenant}/u2", 0, "b"))
    await store.save_turn(TurnRecord(s1.id, f"{tenant}/u1", 1, "c"))
    # a different tenant must NOT leak in
    other = await store.create_session(f"oth{uuid4().hex[:8]}/u9")
    await store.save_turn(TurnRecord(other.id, other.scope, 0, "x"))

    turns, total = await store.admin_turns(tenant)
    assert total == 3 and {t.scope for t in turns} == {f"{tenant}/u1", f"{tenant}/u2"}
    assert await store.admin_scopes(tenant) == [f"{tenant}/u1", f"{tenant}/u2"]
    # exact identity subtree
    _t, total_u1 = await store.admin_turns(f"{tenant}/u1")
    assert total_u1 == 2
    # pagination keeps the running total
    page, total = await store.admin_turns(tenant, limit=2, offset=0)
    assert len(page) == 2 and total == 3


async def test_close_session_and_recent(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.close_session(s.id, summary="done")
    assert (await store.get_session(s.id)).summary == "done"
    recent = await store.recent_sessions(scope)
    assert recent and recent[0].id == s.id


async def test_idle_sessions_and_close_upsert(store):
    # turn-derived sessions (the host save_turn()s without create_session): idle scan groups the
    # turns table, keeps those past the cutoff and not-yet-closed, and close_session(scope=) upserts
    # a closed row so the next scan skips it. Backdate created_at via a raw conn (save_turn defaults
    # created_at to now()).
    scope = f"jan{uuid4().hex[:8]}/u"
    idle_id, fresh_id = str(uuid4()), str(uuid4())
    await store.save_turn(TurnRecord(idle_id, scope, 0, "q0"))
    await store.save_turn(TurnRecord(idle_id, scope, 1, "q1"))
    await store.save_turn(TurnRecord(fresh_id, scope, 0, "hi"))
    conn = await _connect()
    await conn.execute("UPDATE turns SET created_at = now() - interval '45 min' WHERE session_id = %s",
                       (idle_id,))

    idle = await store.idle_sessions(idle_seconds=1800)
    ids = [s.id for s in idle]
    assert idle_id in ids and fresh_id not in ids

    await store.close_session(idle_id, summary="consolidated", scope=scope)
    closed = await store.get_session(idle_id)
    assert closed is not None and closed.ended_at is not None and closed.summary == "consolidated"
    assert idle_id not in [s.id for s in await store.idle_sessions(idle_seconds=1800)]
    await conn.close()


async def test_a_session_that_GREW_after_closing_comes_back_for_consolidation(store):
    """The SQL half of the frozen-memory fix — the in-memory adapter cannot prove this one,
    because the `t.created_at > s.ended_at` comparison is the query.

    A host that derives `session_id` from (tenant, channel, sender), as a messaging gateway
    must so an out-of-band message lands in the contact's own thread, never mints a second
    session for a contact. Excluding every closed session therefore froze Tier 3 at the first
    quiet spell, permanently. Measured live (2026-08): 20 of 22, 10 of 13 and 8 of 10 turns
    arrived after their session had been declared over.

    Mutation: drop `OR t.created_at > s.ended_at` from the WHERE and this dies."""
    scope = f"grow{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, scope, 0, "oi"))
        await conn.execute("UPDATE turns SET created_at = now() - interval '3 h' "
                           "WHERE session_id = %s", (sid,))
        await store.close_session(sid, summary="turno 1", scope=scope)
        await conn.execute("UPDATE sessions SET ended_at = now() - interval '3 h' WHERE id = %s",
                           (sid,))
        assert sid not in [s.id for s in await store.idle_sessions(idle_seconds=1800)]

        # the contact comes back later — SAME session id, because it never rotates
        await store.save_turn(TurnRecord(sid, scope, 1, "voltei"))
        await conn.execute("UPDATE turns SET created_at = now() - interval '45 min' "
                           "WHERE session_id = %s AND turn_n = 1", (sid,))
        assert sid in [s.id for s in await store.idle_sessions(idle_seconds=1800)], (
            "turns after the close must bring the session back")

        # …and re-closing quiets it again: once per new burst, not once per tick
        await store.close_session(sid, summary="turnos 1-2", scope=scope)
        assert sid not in [s.id for s in await store.idle_sessions(idle_seconds=1800)]
    finally:
        await conn.close()


async def test_pg_a_cleanup_that_deletes_sessions_and_spares_turns_does_not_re_arm_the_janitor(store):
    """THE defect, against the real query — the in-memory adapter cannot prove this one,
    because the ``s.id IS NULL`` that fired for ever IS the LEFT JOIN.

    An authorised enumerated cleanup deletes a scope's memories, traces and ``sessions`` rows
    and deliberately spares its ``turns``, obeying ``cogno-host``'s
    ``test_the_purge_never_deletes_the_measurement`` to the letter. Measured live 2026-09-09:
    nine minutes later one janitor tick re-consolidated all 10 surviving scopes (5,258 tokens,
    one of them a scope whose identity had been gone 90 minutes, writing four fresh memories).
    Replayed read-only over that box: wipe ``sessions``, keep ``turns``, and the old predicate
    returned **311** pickable sessions on EVERY tick.

    Mutation: drop ``AND t.consolidated_at IS NULL`` from ``idle_sessions`` and this dies —
    the ten ticks below hand the session back ten times.
    """
    scope = f"purge{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, scope, 0, "oi"))
        await conn.execute("UPDATE turns SET created_at = now() - interval '3 h' "
                           "WHERE session_id = %s", (sid,))
        assert sid in [x.id for x in await store.idle_sessions(idle_seconds=1800)]
        await store.close_session(sid, summary="consolidado", scope=scope)

        # the cleanup: sessions goes, turns stay (the measurement the host rule protects)
        await conn.execute("DELETE FROM sessions WHERE id = %s", (sid,))
        cur = await conn.execute("SELECT count(*) FROM turns WHERE session_id = %s", (sid,))
        assert (await cur.fetchone())[0] == 1, "premise: the turns were spared"

        for tick in range(10):
            assert sid not in [x.id for x in await store.idle_sessions(idle_seconds=1800)], (
                f"tick {tick}: the scope came back after its sessions row was deleted")
    finally:
        await conn.close()


async def test_pg_close_session_stamps_only_the_turns_that_close_covered(store):
    """The watermark, in SQL. ``close_session`` stamps ``created_at <= ended_at`` using the
    ``ended_at`` it just wrote — not a second ``now()`` — so the mark and the old
    ``t.created_at > s.ended_at`` disjunct select the same turns, row for row, and the new
    conjunct can be ANDed on without changing one verdict.

    Mutation: drop ``AND created_at <= %s`` from the stamp UPDATE and this dies; replace the
    bound ``ended_at`` with a fresh ``now()`` and the equivalence stops being exact.
    """
    scope = f"mark{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, scope, 0, "coberto"))
        await store.save_turn(TurnRecord(sid, scope, 1, "datado depois do fecho"))
        await conn.execute("UPDATE turns SET created_at = now() - interval '2 h' "
                           "WHERE session_id = %s AND turn_n = 0", (sid,))
        await conn.execute("UPDATE turns SET created_at = now() + interval '2 h' "
                           "WHERE session_id = %s AND turn_n = 1", (sid,))

        await store.close_session(sid, summary="um turno", scope=scope)

        cur = await conn.execute(
            "SELECT turn_n, consolidated_at, (SELECT ended_at FROM sessions WHERE id = %s) "
            "FROM turns WHERE session_id = %s ORDER BY turn_n", (sid, sid))
        rows = await cur.fetchall()          # tuple rows: (turn_n, consolidated_at, ended_at)
        assert rows[0][1] is not None, "the covered turn was not stamped"
        assert rows[0][1] == rows[0][2], (
            "the stamp must carry the session's own ended_at, not a second now()")
        assert rows[1][1] is None, (
            "a turn dated after the close was declared consolidated by a read that never saw it")
    finally:
        await conn.close()


async def test_pg_a_close_the_scope_guard_REFUSED_stamps_nothing(store):
    """``RETURNING`` is why the stamp can be trusted, and only Postgres has this branch.

    ``sessions`` is keyed by id alone and ids DO collide across scopes — one does on the live
    box today (311 ``(session_id, scope)`` groups over 310 distinct ids). When the conflict
    guard refuses a close because the row belongs to another scope, no row comes back and
    nothing may be stamped: marking the asking scope's turns consolidated would end its Tier-3
    memory over a consolidation that never happened.

    Mutation: bind the ``scope`` argument and ``now()`` into the stamp instead of the values
    ``RETURNING`` handed back (i.e. drop the ``row is None`` return) and this dies.
    """
    mine, neighbour = f"mine{uuid4().hex[:8]}/u", f"other{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, mine, 0, "meu"))
        await store.save_turn(TurnRecord(sid, neighbour, 0, "alheio"))
        await store.close_session(sid, summary="mine only", scope=mine)

        cur = await conn.execute(
            "SELECT scope, consolidated_at FROM turns WHERE session_id = %s", (sid,))
        marks = {r[0]: r[1] for r in await cur.fetchall()}
        assert marks[mine] is not None
        assert marks[neighbour] is None, "the close stamped a colliding scope's turns"

        # …and the refused close writes nothing at all — not the summary, not a mark.
        await store.close_session(sid, summary="hijack", scope=neighbour)
        cur = await conn.execute("SELECT summary FROM sessions WHERE id = %s", (sid,))
        assert (await cur.fetchone())[0] == "mine only"
        cur = await conn.execute(
            "SELECT consolidated_at FROM turns WHERE session_id = %s AND scope = %s",
            (sid, neighbour))
        assert (await cur.fetchone())[0] is None, (
            "a close the scope guard refused still declared that scope's turns consolidated")
    finally:
        await conn.close()


async def test_pg_purge_scope_takes_the_turns_and_therefore_leaves_nothing_to_re_arm(store):
    """The supported RTBF path, unchanged — and the reason it never had this defect.

    ``delete_identity`` → ``purge_scope`` deletes ``turns`` alongside ``sessions``, so the mark
    dies as a column of the row it was stamped on and no consolidation bookkeeping outlives the
    contact it describes. This is the twin that says the fix costs the working path nothing.

    Mutation: remove ``"turns"`` from ``purge_scope``'s table tuple and this dies — the scope
    becomes permanently re-pickable, which is exactly the incident.
    """
    scope = f"rtbf{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, scope, 0, "oi"))
        await conn.execute("UPDATE turns SET created_at = now() - interval '3 h' "
                           "WHERE session_id = %s", (sid,))
        await store.close_session(sid, summary="consolidado", scope=scope)

        removed = await store.purge_scope(scope)
        assert removed >= 2                                  # the turn and the session
        for table in ("turns", "sessions"):
            cur = await conn.execute(
                f"SELECT count(*) FROM {table} WHERE scope = %s", (scope,))
            assert (await cur.fetchone())[0] == 0, f"{table} survived purge_scope"
        for _ in range(3):
            assert sid not in [x.id for x in await store.idle_sessions(idle_seconds=1800)]
    finally:
        await conn.close()


async def test_pg_an_unstamped_backlog_is_not_a_thundering_herd(store):
    """Deploy day, in SQL: the mark is ANDed onto the old disjunction, never substituted for it.

    Every turn written before the column existed reads NULL — "not yet consolidated" — so if
    the mark had REPLACED the disjunction the entire history would have become pickable on the
    first tick after the upgrade, one LLM read per session the box had already read. The old
    clause still does that work; the mark only ever REMOVES a session from the result.

    The fresh-schema fixture cannot produce this shape on its own (every turn it writes is
    stamped when its session closes), so the pre-migration world is written here by hand: a
    closed session whose turns carry no mark.

    Mutation: replace the WHERE's disjunction with ``t.consolidated_at IS NULL`` — i.e. make
    the mark the only test — and this dies.
    """
    scope = f"herd{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    conn = await _connect()
    try:
        await store.save_turn(TurnRecord(sid, scope, 0, "oi"))
        await store.close_session(sid, summary="consolidado", scope=scope)
        # …and now un-stamp it: the rows an upgrade inherits, closed but never marked.
        await conn.execute("UPDATE turns SET created_at = now() - interval '3 h', "
                           "consolidated_at = NULL WHERE session_id = %s", (sid,))
        cur = await conn.execute(
            "SELECT count(*) FROM turns WHERE session_id = %s AND consolidated_at IS NULL",
            (sid,))
        assert (await cur.fetchone())[0] == 1, "premise: the backlog carries no mark"

        for tick in range(3):
            assert sid not in [x.id for x in await store.idle_sessions(idle_seconds=1800)], (
                f"tick {tick}: an already-closed session with no newer turns was re-picked — "
                f"the upgrade would re-read the whole history")
    finally:
        await conn.close()


async def test_pg_a_turn_written_before_the_column_existed_reads_NOT_consolidated(pg):
    """The migration story, on the shape the adapter's own writes never produce.

    ``consolidated_at`` is NULLABLE with no DEFAULT and no backfill, and both halves matter.
    Every row that predates the column reads "not yet consolidated" — exactly what the old
    predicate already assumed about it — so the upgrade re-consolidates nothing that was not
    already due. A ``DEFAULT now()`` would be the opposite mistake: it would declare the whole
    history consolidated and freeze Tier-3 for every session that had not been.

    Mutation: give the column a ``DEFAULT now()`` in either the DDL or the ALTER and this dies.
    """
    assert pg, "refusing to write into a database without a resolved test DSN"
    scope = f"premig{uuid4().hex[:8]}/u"
    sid = str(uuid4())
    async with await psycopg.AsyncConnection.connect(
            pg, row_factory=dict_row, autocommit=True) as conn:
        # every column EXCEPT the marker — the shape a writer that predates it produces
        await conn.execute(
            "INSERT INTO turns (scope, session_id, turn_n, user_input) VALUES (%s, %s, 0, 'oi')",
            (scope, sid))
        cur = await conn.execute(
            "SELECT consolidated_at FROM turns WHERE scope = %s", (scope,))
        assert (await cur.fetchone())["consolidated_at"] is None, (
            "a pre-migration turn came back already consolidated — the whole backlog would "
            "have been declared read by a consolidation that never ran")


async def test_pg_ensure_schema_adds_the_marker_to_a_table_that_predates_it(pg):
    """The ALTER leg: ``CREATE TABLE IF NOT EXISTS`` is a NO-OP against a live table, so a
    deployment that already has ``turns`` gets the new code and none of the column unless the
    additive migration runs. Drops the column and asks ``ensure_schema`` to put it back.

    Mutation: remove the ``("turns", "consolidated_at", …)`` row from the ALTER table in
    ``ensure_schema`` and this dies — on a fresh database everything still passes, which is
    precisely how an upgrade ships inert.
    """
    assert pg, "refusing to write into a database without a resolved test DSN"
    async with await psycopg.AsyncConnection.connect(
            pg, row_factory=dict_row, autocommit=True) as conn:
        await conn.execute("DROP INDEX IF EXISTS idx_turns_unconsolidated")
        await conn.execute("ALTER TABLE turns DROP COLUMN IF EXISTS consolidated_at")
        cur = await conn.execute(
            "SELECT 1 AS present FROM information_schema.columns "
            "WHERE table_name = 'turns' AND column_name = 'consolidated_at'")
        assert await cur.fetchone() is None, "premise: the column is gone"

        await ensure_schema(conn, embedding_dim=EMB_DIM)

        cur = await conn.execute(
            "SELECT is_nullable, column_default FROM information_schema.columns "
            "WHERE table_name = 'turns' AND column_name = 'consolidated_at'")
        row = await cur.fetchone()
        assert row is not None, "ensure_schema did not add the marker to an existing table"
        assert row["is_nullable"] == "YES" and row["column_default"] is None, (
            "the marker must arrive nullable and unbackfilled — see the test above")


async def test_pii_masking_on_write(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.save_turn(TurnRecord(s.id, scope, 1, "meu email é joao@x.com", pii_types=["EMAIL"]))
    [t] = await store.load_turns(s.id)
    assert "joao@x.com" not in t.user_input and "[EMAIL MASKED]" in t.user_input


async def test_set_feedback(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.save_turn(TurnRecord(s.id, scope, 1, "hi"))
    await store.set_feedback(scope, s.id, 1, -1)
    assert (await store.load_turns(s.id))[0].feedback == -1


# ── memories / hybrid retrieval ───────────────────────────────────────────

async def test_memory_upsert_and_scope_isolation(store):
    a, b = f"t/{uuid4()}", f"t/{uuid4()}"
    await store.save_memory(MemoryRecord(a, "fact", "A secret"))
    await store.save_memory(MemoryRecord(b, "fact", "B secret"))
    await store.save_memory(MemoryRecord(a, "fact", "A secret", confidence=0.5))  # upsert
    got = await store.load_memories(a)
    assert [m.content for m in got] == ["A secret"]
    assert got[0].confidence == 0.5


async def test_bm25_retrieval(store):
    scope = f"t/{uuid4()}"
    await store.save_memory(MemoryRecord(scope, "fact", "o usuário mora em Berlim"))
    await store.save_memory(MemoryRecord(scope, "fact", "o usuário gosta de jazz"))
    # plainto_tsquery ANDs all terms, so every term must be present in the match.
    out = await store.load_memories(scope, query=RetrievalQuery(text="usuário mora"))
    assert [m.content for m in out] == ["o usuário mora em Berlim"]


async def test_vector_retrieval(store):
    scope = f"t/{uuid4()}"
    await store.save_memory(MemoryRecord(scope, "fact", "alpha", embedding=_emb(1.0, 0.0)))
    await store.save_memory(MemoryRecord(scope, "fact", "beta", embedding=_emb(0.0, 1.0)))
    out = await store.load_memories(scope, query=RetrievalQuery(embedding=_emb(0.9, 0.1)))
    assert out and out[0].content == "alpha"


async def test_hybrid_and_feedback_boost(store):
    scope = f"t/{uuid4()}"
    await store.save_memory(MemoryRecord(scope, "fact", "pagamento via pix", embedding=_emb(1.0)))
    await store.save_memory(MemoryRecord(scope, "fact", "pagamento via boleto", embedding=_emb(0.9, 0.4)))
    n = await store.adjust_feedback_score(scope, "boleto", delta=8.0)
    assert n == 1
    out = await store.load_memories(
        scope, query=RetrievalQuery(text="pagamento boleto", embedding=_emb(1.0)),
        weights=HybridWeights(vector=0.1, lexical=0.4, feedback=0.05))
    assert out[0].content == "pagamento via boleto"


async def test_category_filter(store):
    scope = f"t/{uuid4()}"
    await store.save_memory(MemoryRecord(scope, "fact", "f"))
    await store.save_memory(MemoryRecord(scope, "preference", "p"))
    out = await store.load_memories(scope, query=RetrievalQuery(categories=["preference"]))
    assert [m.category for m in out] == ["preference"]


async def test_session_lock(pg):
    """Two stores, two connections: the second waits for the first to leave, and no longer."""
    scope = f"t/{uuid4()}"
    first, second = PostgresStore(dsn=pg), PostgresStore(dsn=pg)
    order: list[str] = []

    async def enter(session_id: str) -> None:
        async with second.session_lock(scope, session_id):
            order.append(f"second in {session_id}")

    async with first.session_lock(scope, "sess"):
        waiting = asyncio.create_task(enter("sess"))
        # another session is not held back: the lock is the conversation's, not the table's
        await asyncio.wait_for(enter("other"), timeout=10)
        # the SERVER says somebody is waiting for a lock, so nothing here rests on a delay
        watcher = await _connect()
        try:
            for _ in range(200):
                row = await (await watcher.execute(
                    "SELECT count(*) FROM pg_locks l JOIN pg_database d ON d.oid = l.database "
                    "WHERE d.datname = current_database() AND l.locktype = 'advisory' "
                    "AND NOT l.granted")).fetchone()
                if row[0]:
                    break
                await asyncio.sleep(0.05)
        finally:
            await watcher.close()
        assert row[0] == 1, "nobody is waiting: the second did not ask for the held lock"
        assert not waiting.done() and order == ["second in other"]
        order.append("first out")
    await asyncio.wait_for(waiting, timeout=10)              # released: it goes in by itself
    assert order == ["second in other", "first out", "second in sess"]


class _KeptOpen:
    """A pool of one connection, which stays open between borrowers as a pool's do."""

    def __init__(self, conn) -> None:
        self._conn = conn

    @asynccontextmanager
    async def connection(self):
        yield self._conn


async def test_session_lock_is_released_when_its_holder_fails(pg):
    """The connection outlives the turn, so the lock has to be given back and not merely dropped with
    it: the next turn of the conversation goes in from another connection."""
    scope = f"t/{uuid4()}"
    kept = await _connect()
    try:
        with pytest.raises(RuntimeError, match="the turn failed"):
            async with PostgresStore(pool=_KeptOpen(kept)).session_lock(scope, "sess"):
                raise RuntimeError("the turn failed")

        async def enter() -> bool:
            async with PostgresStore(dsn=pg).session_lock(scope, "sess"):
                return True
        assert await asyncio.wait_for(enter(), timeout=10)
    finally:
        await kept.close()


# ── knowledge graph ───────────────────────────────────────────────────────

async def _build_jose_rex(graph, scope):
    await graph.upsert_node(GraphNode(scope, "José", "PERSON"))
    await graph.upsert_node(GraphNode(scope, "Rex", "ANIMAL"))
    await graph.upsert_node(GraphNode(scope, "Pastor Alemão", "CONCEPT"))
    await graph.upsert_edge(GraphEdge(scope, "José", "Rex", "OWNS", source_session="sess1"))
    await graph.upsert_edge(GraphEdge(scope, "Rex", "Pastor Alemão", "BREED", source_session="sess1"))


async def test_node_upsert_and_find(graph):
    scope = f"t/{uuid4()}"
    a = await graph.upsert_node(GraphNode(scope, "José", "PERSON"))
    b = await graph.upsert_node(GraphNode(scope, "josé", "PERSON", attributes={"age": 40}))
    assert a == b
    node = await graph.find_node(scope, "JOSÉ", audience=AUDIENCE_STAFF)
    assert node is not None and node.attributes == {"age": 40}


async def test_node_label_matched_literally_not_as_like_pattern(graph):
    # Node labels with SQL wildcard chars (_ and %) must match LITERALLY (exact, case-insensitive),
    # like the in-memory adapter — not as ILIKE patterns, or find/delete would hit the wrong nodes.
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "conta_corrente", "CONCEPT"))
    await graph.upsert_node(GraphNode(scope, "contaXcorrente", "CONCEPT"))   # matches _ as wildcard
    await graph.upsert_node(GraphNode(scope, "100%", "CONCEPT"))
    await graph.upsert_node(GraphNode(scope, "100pct", "CONCEPT"))

    found = await graph.find_node(scope, "conta_corrente", audience=AUDIENCE_STAFF)
    assert found is not None and found.label == "conta_corrente"            # not contaXcorrente
    # delete by a %-bearing label must remove ONLY that node, never everything matching "100%"
    assert await graph.delete_node(scope, "100%") is True
    assert await graph.find_node(scope, "100pct", audience=AUDIENCE_STAFF) is not None               # survived


async def test_walk_terminates_on_a_cycle(graph):
    # A cyclic subgraph must not re-expand nodes (path guard) — bounded, terminating result.
    scope = f"t/{uuid4()}"
    for a, b in (("A", "B"), ("B", "C"), ("C", "A")):
        await graph.upsert_edge(GraphEdge(scope, a, b, "LINK"))
    edges = await graph.walk(scope, "A", max_depth=5, audience=AUDIENCE_STAFF)
    assert {e.relation for e in edges} == {"LINK"} and len(edges) == 3      # each edge once


async def test_multi_hop_walk(graph):
    scope = f"t/{uuid4()}"
    await _build_jose_rex(graph, scope)
    edges = await graph.walk(scope, "José", max_depth=2, audience=AUDIENCE_STAFF)
    assert {e.relation for e in edges} == {"OWNS", "BREED"}


async def test_walk_depth_limit(graph):
    scope = f"t/{uuid4()}"
    await _build_jose_rex(graph, scope)
    edges = await graph.walk(scope, "José", max_depth=1, audience=AUDIENCE_STAFF)
    assert {e.relation for e in edges} == {"OWNS"}


async def test_neighbors(graph):
    scope = f"t/{uuid4()}"
    await _build_jose_rex(graph, scope)
    assert {n.label for n in await graph.neighbors(scope, "Rex", audience=AUDIENCE_STAFF)} == {"José", "Pastor Alemão"}


async def test_node_embedding_search(graph):
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "alpha", "CONCEPT", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "beta", "CONCEPT", embedding=_emb(0.0, 1.0)))
    out = await graph.find_nodes_by_embedding(scope, _emb(0.95, 0.05), limit=1, audience=AUDIENCE_STAFF)
    assert out and out[0].label == "alpha"


async def test_node_embedding_search_default_keeps_isolated(graph):
    """The DEFAULT must not filter — see ``tests/test_graph_related_only.py`` for why.

    Duplicated against the real SQL on purpose: the in-memory twin cannot catch a typo in the
    ``EXISTS`` subquery, and the SQL is where the whole change lives.
    """
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "lonely", "CONCEPT", embedding=_emb(1.0, 0.0)))
    out = await graph.find_nodes_by_embedding(scope, _emb(1.0, 0.0), limit=5,
                                              audience=AUDIENCE_STAFF)
    assert {n.label for n in out} == {"lonely"}


async def test_node_embedding_search_related_only(graph):
    """Both ENDS of an edge count — ``source_id`` alone would pass ``joined`` and drop ``rex``."""
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "lonely", "CONCEPT", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "joined", "CONCEPT", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "rex", "ANIMAL", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "other", "CONCEPT", embedding=_emb(0.0, 1.0)))
    await graph.upsert_edge(GraphEdge(scope, "joined", "other", "KNOWS"))
    await graph.upsert_edge(GraphEdge(scope, "other", "rex", "OWNS"))
    out = await graph.find_nodes_by_embedding(scope, _emb(1.0, 0.0), limit=5,
                                              audience=AUDIENCE_STAFF, related_only=True)
    labels = {n.label for n in out}
    # The filter selects on RELATEDNESS, not on distance: ``other`` is far from the probe but
    # has edges, and with limit=5 over 4 nodes nothing is dropped for being far. The first
    # draft of this test asserted ``== {"joined", "rex"}`` and failed for that reason.
    assert "lonely" not in labels
    assert {"joined", "rex"} <= labels


async def test_related_only_ignores_an_UNREVIEWED_edge(graph):
    """`walk` traverses ACCEPTED edges only — an unreviewed edge must not look walkable.

    Against the real SQL because the twin cannot catch a missing clause in the EXISTS.
    """
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "jose", "PERSON", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "pedro", "PERSON", embedding=_emb(0.9, 0.1)))
    await graph.upsert_edge(GraphEdge(scope, "jose", "pedro", "PARENT_OF",
                                      status=EDGE_PROPOSED))
    out = await graph.find_nodes_by_embedding(scope, _emb(1.0, 0.0), limit=5,
                                              audience=AUDIENCE_STAFF, related_only=True)
    assert out == []


async def test_the_filter_runs_BEFORE_the_slice(graph):
    """The slot competition IS the feature: three isolated nodes NEARER than the connected one.

    The original cut used `limit=5` against <= 4 nodes everywhere, so a filter applied after
    the slice passed the whole suite. The real caller asks for `limit=2`.
    """
    scope = f"t/{uuid4()}"
    for i in range(3):
        await graph.upsert_node(GraphNode(scope, f"iso-{i}", "CONCEPT",
                                          embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(scope, "joined", "CONCEPT", embedding=_emb(0.7, 0.3)))
    await graph.upsert_node(GraphNode(scope, "friend", "CONCEPT", embedding=_emb(0.0, 1.0)))
    await graph.upsert_edge(GraphEdge(scope, "joined", "friend", "KNOWS"))
    out = await graph.find_nodes_by_embedding(scope, _emb(1.0, 0.0), limit=2,
                                              audience=AUDIENCE_STAFF, related_only=True)
    assert {n.label for n in out} == {"joined", "friend"}


async def test_related_only_does_not_cross_scopes(graph):
    """An edge in another tenant's scope must not rescue this tenant's isolated node.

    The ``EXISTS`` joins on node IDs, which are globally unique, so this passes by
    construction — it is here so a future rewrite that matches on LABEL fails loudly.
    """
    a, b = f"t/{uuid4()}", f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(a, "shared-name", "CONCEPT", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(b, "shared-name", "CONCEPT", embedding=_emb(1.0, 0.0)))
    await graph.upsert_node(GraphNode(b, "friend", "CONCEPT", embedding=_emb(0.0, 1.0)))
    await graph.upsert_edge(GraphEdge(b, "shared-name", "friend", "KNOWS"))
    out = await graph.find_nodes_by_embedding(a, _emb(1.0, 0.0), limit=5,
                                              audience=AUDIENCE_STAFF, related_only=True)
    assert out == []


async def test_delete_edges_by_session_prunes(graph):
    scope = f"t/{uuid4()}"
    await _build_jose_rex(graph, scope)
    await graph.upsert_edge(GraphEdge(scope, "José", "Maria", "KNOWS", source_session="sess2"))
    deleted = await graph.delete_edges_by_session(scope, "sess1")
    assert deleted == 2
    assert {e.relation for e in await graph.walk(scope, "José", max_depth=3, audience=AUDIENCE_STAFF)} == {"KNOWS"}


# ── parent-parity surface (added for completeness) ─────────────────────────

async def test_get_active_session_and_ttl(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    assert (await store.get_active_session(scope)).id == s.id
    assert await store.get_active_session(scope, within_seconds=0) is None  # outside TTL
    await store.close_session(s.id)
    assert await store.get_active_session(scope) is None                    # closed


async def test_update_turn_response_and_counts(store):
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.save_turn(TurnRecord(s.id, scope, 1, "oi"))
    await store.save_turn(TurnRecord(s.id, scope, 2, "tudo bem?"))
    await store.update_turn_response(scope, s.id, 1, "olá!")
    turns = await store.load_turns(s.id)
    assert turns[0].response == "olá!"
    assert await store.turn_count(s.id) == 2
    await store.save_memory(MemoryRecord(scope, "fact", "x"))
    assert await store.memory_count(scope) == 1


async def test_graph_node_context_list_delete(graph):
    scope = f"t/{uuid4()}"
    await _build_jose_rex(graph, scope)
    ctx = await graph.get_node_context(scope, "José", audience=AUDIENCE_STAFF)
    assert ctx is not None and {e.relation for e in ctx.edges} == {"OWNS"}
    assert {n.label for n in ctx.neighbors} == {"Rex"}
    assert {n.label for n in await graph.list_nodes(scope, audience=AUDIENCE_STAFF)} == {"José", "Rex", "Pastor Alemão"}
    assert [n.label for n in await graph.list_nodes(scope, node_type="ANIMAL", audience=AUDIENCE_STAFF)] == ["Rex"]
    assert await graph.delete_node(scope, "Rex") is True
    assert await graph.find_node(scope, "Rex", audience=AUDIENCE_STAFF) is None
    assert await graph.walk(scope, "José", max_depth=2, audience=AUDIENCE_STAFF) == []   # edges cascaded


# ── maintenance + partitioning ─────────────────────────────────────────────

class _Embedder:
    async def embed(self, text):
        return [float(len(text) % 7)] + [0.0] * (EMB_DIM - 1)


async def test_maintenance_prune_and_reembed(store):
    from datetime import timedelta
    from cogno_engram import maintenance
    scope = f"t/{uuid4()}"
    # an old low-confidence memory (force created_at into the past) + a durable fact
    await store.save_memory(MemoryRecord(scope, "fact", "stale", confidence=0.6))
    await store.save_memory(MemoryRecord(scope, "fact", "durable", confidence=1.0))
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as c:
        await c.execute("UPDATE memories SET created_at = now() - interval '400 days' WHERE scope = %s",
                        (scope,))
    n = await maintenance.prune_memories(store, scope, older_than=timedelta(days=180),
                                         max_confidence=0.75)
    assert n == 1
    remaining = await store.load_memories(scope)
    assert [m.content for m in remaining] == ["durable"]
    # reembed the survivor
    assert await maintenance.reembed_memories(store, _Embedder(), scope) == 1


async def test_maintenance_prune_orphan_nodes(graph):
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "A", "CONCEPT"))
    await graph.upsert_node(GraphNode(scope, "B", "CONCEPT"))
    await graph.upsert_edge(GraphEdge(scope, "A", "B", "REL"))
    await graph.upsert_node(GraphNode(scope, "Lonely", "CONCEPT"))
    from cogno_engram import maintenance
    assert await maintenance.prune_orphan_nodes(graph, scope) == 1
    assert await graph.find_node(scope, "Lonely", audience=AUDIENCE_STAFF) is None
    assert await graph.find_node(scope, "A", audience=AUDIENCE_STAFF) is not None


async def test_hash_partitioning_roundtrip():
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True)
    for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
    await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)
    # partitions were created
    cur = await conn.execute(
        "SELECT count(*) FROM pg_inherits i "
        "JOIN pg_class p ON p.oid = i.inhparent WHERE p.relname = 'turns'")
    assert (await cur.fetchone())[0] == 4   # 4 hash partitions of turns
    await conn.close()

    store = PostgresStore(dsn=DSN)
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    await store.save_turn(TurnRecord(s.id, scope, 1, "particionado"))
    await store.save_turn(TurnRecord(s.id, scope, 1, "dup ignored"))   # ON CONFLICT (scope,sess,turn)
    assert [t.user_input for t in await store.load_turns(s.id)] == ["particionado"]
    await store.save_memory(MemoryRecord(scope, "fact", "x", embedding=[1.0] + [0.0] * (EMB_DIM - 1)))
    out = await store.load_memories(scope, query=RetrievalQuery(text="x"))
    assert out and out[0].content == "x"


async def test_the_subtree_index_reaches_every_PARTITION():
    """O modo que a produção corre — e o único em que o teste de plano acima não vale.

    `cogno_host/migrate.py::init_db` chama `ensure_schema(..., partition_by_scope=True)`. Nesse
    modo o índice declarado no pai é propagado a cada filho sob nome AUTO-GERADO
    (`turn_traces_p0_scope_created_at_idx`, …), portanto o nome do pai nunca aparece num plano —
    e uma asserção sobre plano exigiria linhas suficientes para CADA partição passar o limiar de
    Seq Scan (medido: 2000 linhas por 8 partições ficam todas abaixo), o que é um teste de
    minutos para verificar uma coisa que o Postgres garante.

    Por isso esta é, deliberadamente, uma asserção de DDL — a forma que critiquei no teste acima
    e que aqui é a garantia honesta disponível. O que ela apanha é real e já aconteceu noutras
    tabelas: um índice declarado no pai que NÃO chega aos filhos deixa a produção inteira sem
    ele, com a suíte verde porque o modo não particionado é o que os testes exercitam.

    TECTO, dito em voz alta: isto prova que o índice EXISTE em cada partição, não que o
    planeador o escolhe lá. Essa continua por medir."""
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True)
    for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
    await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)

    cur = await conn.execute(
        "SELECT c.relname FROM pg_inherits i "
        "  JOIN pg_class p ON p.oid = i.inhparent "
        "  JOIN pg_class c ON c.oid = i.inhrelid "
        "WHERE p.relname = 'turn_traces' ORDER BY c.relname")
    filhas = [r[0] for r in await cur.fetchall()]
    assert len(filhas) == 4, f"esperava 4 partições de turn_traces, achei {filhas}"

    # `scope` sob uma opclass de padrão em cada filha — é o que serve o ramo do LIKE, e é a
    # metade que um btree comum não faz (ver o comentário do índice em `postgres.py`)
    sem_indice = []
    for filha in filhas:
        c = await conn.execute(
            "SELECT count(*) FROM pg_index x "
            "  JOIN pg_class t ON t.oid = x.indrelid "
            "  JOIN pg_opclass o ON o.oid = x.indclass[0] "
            "WHERE t.relname = %s AND o.opcname IN ('text_pattern_ops', 'varchar_pattern_ops')",
            (filha,))
        if (await c.fetchone())[0] == 0:
            sem_indice.append(filha)
    await conn.close()

    assert not sem_indice, (
        f"o índice da subárvore não chegou a {sem_indice} — em produção, que corre "
        f"particionada, essas partições ficam sem ele e a suíte não notaria")


@pytest.mark.asyncio
@pytest.mark.parametrize("leitor", ["admin_turns", "admin_scopes"])
async def test_the_turns_subtree_readers_do_not_seq_scan(store, leitor):
    """Os dois irmãos que o índice dos traços deixou para trás.

    `idx_turns_scope_time` era btree COMUM, e este ficheiro citava-o como o irmão que "já tinha"
    o índice — ao contrário: pelo mesmo argumento, num collation que não seja `C` um btree comum
    não serve `LIKE 'prefixo/%'`. Medido a 200k COM esse índice presente, ambos os leitores davam
    `Parallel Seq Scan on turns`.

    Como no teste gémeo do `turn_traces`: o SQL é CAPTURADO do próprio método, não copiado à mão
    (uma garantia sobre uma consulta que ninguém emite não é garantia), e a asserção é a ausência
    de `Seq Scan` e não o nome do índice (o nome falha sob collation `C`, onde a UNIQUE já serve
    ambos os ramos e não há varrimento nenhum)."""
    import contextlib

    marca = uuid4().hex[:8]
    # muitos escopos, um alvo raro: é a forma da produção, e a única em que um índice ganha
    for i in range(2000):
        escopo = f"{marca}{i % 400:03d}/u{i % 7}"
        sess = await store.create_session(escopo)
        await store.save_turn(TurnRecord(sess.id, escopo, i % 30, f"in{i}", f"out{i}"))

    emitido: "list[tuple]" = []

    class _Espiao:
        """Regista o SQL e delega o resto — `__getattr__`, não uma lista de métodos à mão."""

        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, nome):
            return getattr(self._conn, nome)

        async def execute(self, sql, params=None, *a, **kw):
            emitido.append((sql, params))
            return await self._conn.execute(sql, params, *a, **kw)

    real = store._conn                                             # type: ignore[attr-defined]

    @contextlib.asynccontextmanager
    async def _espiado():
        async with real() as c:
            yield _Espiao(c)

    store._conn = _espiado                                         # type: ignore[attr-defined]
    try:
        if leitor == "admin_scopes":
            await store.admin_scopes(f"{marca}007")
        else:
            await store.admin_turns(f"{marca}007")
    finally:
        store._conn = real                                         # type: ignore[attr-defined]

    sql, params = emitido[0]
    assert "FROM turns" in sql, f"não capturei a consulta de {leitor}: {sql!r}"

    async with real() as conn:
        await conn.execute("ANALYZE turns")
        async with conn.cursor() as cur:
            await cur.execute("EXPLAIN " + sql, params)
            plano = "\n".join(
                (r["QUERY PLAN"] if isinstance(r, dict) else r[0])
                for r in await cur.fetchall())

    # Não-vacuidade primeiro: uma asserção NEGATIVA sobre uma string passa trivialmente se a
    # string vier vazia. Igual ao gémeo do `turn_traces`.
    assert "on turns" in plano, f"o EXPLAIN não falou de turns:\n{plano}"
    assert "Seq Scan on turns" not in plano, (
        f"{leitor} varreu a tabela inteira — o plano foi:\n{plano}")


@pytest.mark.asyncio
async def test_the_OLD_turns_index_is_gone_and_the_new_one_is_there():
    """A migração, e é a metade que quase subiu inerte.

    `CREATE INDEX IF NOT EXISTS idx_turns_scope_time` com definição NOVA e nome ANTIGO é um
    no-op silencioso — o nome existe, nada acontece, e o conserto ficaria a não fazer nada em
    toda a instalação já criada, com a suíte verde porque um banco de teste nasce do zero. Por
    isso o nome mudou e o antigo é derrubado.

    Este teste corre `ensure_schema` DUAS vezes sobre um banco que já tinha o índice antigo — que
    é o estado real de qualquer instalação existente — e afirma os dois lados: o novo está lá com
    a opclass de padrão, e o antigo saiu. A segunda passagem prova a idempotência."""
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True)
    for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
    await ensure_schema(conn, embedding_dim=EMB_DIM)

    # o estado de uma instalação ANTIGA: recria à mão o índice que este commit aposenta
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_turns_scope_time "
        "ON turns (scope, created_at DESC, id DESC)")

    for _ in range(2):                                     # idempotência: correr duas vezes
        await ensure_schema(conn, embedding_dim=EMB_DIM)

    cur = await conn.execute(
        "SELECT x.indexrelid::regclass::text, o.opcname FROM pg_index x "
        "  JOIN pg_class t ON t.oid = x.indrelid "
        "  JOIN pg_opclass o ON o.oid = x.indclass[0] "
        "WHERE t.relname = 'turns'")
    indices = {nome: opc for nome, opc in await cur.fetchall()}
    await conn.close()

    assert "idx_turns_scope_time" not in indices, (
        "o índice antigo (btree comum) sobreviveu — a instalação fica a pagar escrita por um "
        "índice que o novo supersede em todas as formas medidas")
    assert indices.get("idx_turns_scope_pattern") in ("text_pattern_ops", "varchar_pattern_ops"), (
        f"o índice novo não está lá, ou não tem a opclass de padrão: {indices}")


async def test_the_turns_subtree_index_reaches_every_PARTITION():
    """O mesmo para `turns` — e aqui pesa mais do que nos traços.

    `turns` é uma das DUAS tabelas que o `partition_by_scope` activa (a outra é `memories`); os
    traços não são particionados de todo. Portanto em produção o índice desta correcção vive
    inteiramente nas filhas, e um índice declarado no pai que não chegue lá deixa TODA a
    instalação sem ele, com a suíte verde porque o modo não particionado é o que os testes
    exercitam por omissão.

    A segunda metade é o `DROP` do índice antigo, que nesta correcção é o que faz o novo valer a
    pena: um `DROP INDEX` do pai tem de levar as filhas consigo, senão cada partição fica a pagar
    escrita por um índice que o novo supersede.

    Asserção de DDL, pela mesma razão do teste gémeo acima: uma asserção de plano exigiria linhas
    suficientes para CADA partição passar o limiar de Seq Scan."""
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True)
    for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
    await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)

    # O estado de uma instalação PARTICIONADA já existente — e sem isto a asserção do índice
    # antigo era VÁCUA: numa base nova ele nunca chega a existir, portanto tirar o `DROP` do
    # `ensure_schema` não mudava nada aqui e a mutação sobrevivia (medido). Criá-lo à mão é o que
    # torna a segunda metade deste teste capaz de falhar.
    await conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_scope_time "
                       "ON turns (scope, created_at DESC, id DESC)")
    for _ in range(2):                                     # e a idempotência, como no gémeo
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)

    cur = await conn.execute(
        "SELECT c.relname FROM pg_inherits i "
        "  JOIN pg_class p ON p.oid = i.inhparent "
        "  JOIN pg_class c ON c.oid = i.inhrelid "
        "WHERE p.relname = 'turns' ORDER BY c.relname")
    filhas = [r[0] for r in await cur.fetchall()]
    assert len(filhas) == 4, f"esperava 4 partições de turns, achei {filhas}"

    sem_padrao = []
    for filha in filhas:
        c = await conn.execute(
            "SELECT count(*) FROM pg_index x "
            "  JOIN pg_class t ON t.oid = x.indrelid "
            "  JOIN pg_opclass o ON o.oid = x.indclass[0] "
            "WHERE t.relname = %s AND o.opcname IN ('text_pattern_ops', 'varchar_pattern_ops')",
            (filha,))
        if (await c.fetchone())[0] == 0:
            sem_padrao.append(filha)
    # e o antigo não pode ter sobrevivido em partição nenhuma — é o `DROP` que faz o índice
    # novo valer a pena, e em modo particionado ele tem de levar as 4 filhas consigo
    c = await conn.execute(
        "SELECT x.indexrelid::regclass::text FROM pg_index x "
        "  JOIN pg_class t ON t.oid = x.indrelid "
        "WHERE t.relname LIKE %s AND x.indexrelid::regclass::text LIKE %s",
        ("turns%", "%scope_time%"))
    com_antigo = [r[0] for r in await c.fetchall()]
    await conn.close()

    assert not sem_padrao, (
        f"o índice novo não chegou a {sem_padrao} — em produção, que corre particionada, essas "
        f"partições varrem a tabela inteira e a suíte não notaria")
    assert not com_antigo, (
        f"o índice antigo sobreviveu em {com_antigo} — cada partição paga escrita por um índice "
        f"que o novo supersede em todas as formas medidas")


# ── edge curation: the two adapters must agree ────────────────────────────
#
# Every behaviour below is pinned against the in-memory adapter in `test_edge_curation.py`.
# Repeated here because the invariant lives in two implementations — an in-Python `continue`
# and a SQL predicate inside a recursive CTE — and "the prompt never carries an unreviewed
# claim about a person" is not a guarantee one of them may hold alone.

async def test_pg_walk_excludes_a_proposal_and_the_hop_behind_it(graph):
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Rex", "OWNS_PET", status="proposed"))
    await graph.upsert_edge(GraphEdge(scope, "Rex", "Pastor Alemão", "BREED"))

    assert await graph.walk(scope, "José", max_depth=3, audience=AUDIENCE_STAFF) == []

    assert await graph.set_edge_status(scope, "José", "Rex", "OWNS_PET", "accepted")
    reached = {e.target for e in await graph.walk(scope, "José", max_depth=3, audience=AUDIENCE_STAFF)}
    assert reached == {"Rex", "Pastor Alemão"}


async def test_pg_queue_holds_only_proposals_and_carries_the_detail(graph):
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"age": 8}))
    await graph.upsert_edge(GraphEdge(scope, "José", "Rex", "OWNS_PET",
                                      attributes={"note": "vira-lata caramelo"},
                                      status="proposed"))

    queued = await graph.pending_edges(scope, audience=AUDIENCE_STAFF)
    assert [e.target for e in queued] == ["Rex"]
    assert queued[0].attributes == {"note": "vira-lata caramelo"}   # the jsonb round-trips


async def test_pg_reassertion_merges_and_promotes_but_never_demotes(graph):
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"note": "joga futebol"}, status="proposed"))
    # a human asserts the same edge: merge the detail, promote the status
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"age": 8}))
    edge = (await graph.walk(scope, "José", audience=AUDIENCE_STAFF))[0]
    assert edge.attributes == {"note": "joga futebol", "age": 8} and edge.status == "accepted"

    # the next extraction proposes it again — a verdict does not expire on its own
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF", status="proposed"))
    assert (await graph.walk(scope, "José", audience=AUDIENCE_STAFF))[0].status == "accepted"
    assert await graph.pending_edges(scope, audience=AUDIENCE_STAFF) == []


async def test_pg_a_proposal_re_proposed_still_MERGES_what_it_learned(graph):
    """The half of the attributes gate that no test held, found by mutation.

    The gate reads *"a PROPOSAL may not modify a VERDICT"*: when the stored edge is `accepted`
    and the incoming one is `proposed`, the stored attributes stand. Every branch around it was
    covered except the one where **both** sides are proposals — and there the answer must be the
    opposite: two extractions of the same unreviewed edge are peers, so the second one's detail
    must MERGE. Nothing asserted that, so widening the gate's left side to hold on any stored
    status passed the whole suite while silently discarding what a re-extraction learned.

    It matters because `proposed` is where an edge waits to be reviewed: a human curating this
    edge would see the first extraction's note and never the second's.
    """
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"note": "joga futebol"}, status="proposed"))
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"age": 8}, status="proposed"))
    pending = await graph.pending_edges(scope, audience=AUDIENCE_STAFF)
    assert len(pending) == 1
    assert pending[0].attributes == {"note": "joga futebol", "age": 8}
    assert pending[0].status == "proposed"        # peers merge; neither promotes the other


async def test_pg_an_edge_written_without_a_status_column_is_ACCEPTED(pg):
    """The DDL default, which the adapter's own writes never exercise.

    `upsert_edge` always sends a sanitized status, so the `DEFAULT` on `knowledge_edges.status`
    is dead code from this package's point of view — and a mutation of it passed all 440 tests.
    It is not dead from the DATABASE's: a host backfill, an admin SQL statement or a restore
    that omits the column gets whatever that default says. If it ever drifted out of the
    vocabulary, `sanitize_edge_status` would map the value to `proposed` on the way back out and
    those edges would leave the walk — a graph that quietly forgets rows nobody touched.

    The migration path (`ALTER TABLE … DEFAULT`) is covered by the test above; this is the
    fresh-table twin, and the two are separate statements that can drift apart.
    """
    assert pg, "refusing to write into a database without a resolved test DSN"
    scope = "tenant:acme|identity:default-status"
    async with await psycopg.AsyncConnection.connect(
            pg, row_factory=dict_row, autocommit=True) as conn:
        await conn.execute("DELETE FROM knowledge_nodes WHERE scope = %s", (scope,))
        cur = await conn.execute(
            "INSERT INTO knowledge_nodes (scope, label) VALUES (%s, 'Ana'), (%s, 'Rita') "
            "RETURNING id", (scope, scope))
        ids = [r["id"] for r in await cur.fetchall()]
        # every column EXCEPT status — the shape a writer that predates curation produces
        await conn.execute(
            "INSERT INTO knowledge_edges (scope, source_id, target_id, relation) "
            "VALUES (%s, %s, %s, 'FRIEND_OF')", (scope, ids[0], ids[1]))
        cur = await conn.execute(
            "SELECT status FROM knowledge_edges WHERE scope = %s", (scope,))
        assert (await cur.fetchone())["status"] == EDGE_ACCEPTED

        # and the consequence, which is the reason the value matters: it is SPOKEN
        kg = PostgresKnowledgeGraph(dsn=pg)
        assert [e.target for e in await kg.walk(scope, "Ana", audience=AUDIENCE_STAFF)] == ["Rita"]
        await conn.execute("DELETE FROM knowledge_nodes WHERE scope = %s", (scope,))


async def test_pg_verdict_on_an_absent_edge_is_reported(graph):
    scope = "tenant:acme|identity:jose"
    assert await graph.set_edge_status(scope, "José", "Ninguém", "OWNS_PET", "accepted") is False


async def test_an_existing_database_GETS_the_new_columns_and_keeps_its_edges(pg):
    """The half that only breaks in production, and only once.

    Takes ``pg`` — which it does not otherwise need — because that fixture is what carries the
    module's skip. Without it this test never reaches the skip path: with ``ENGRAM_TEST_DSN``
    unset, ``psycopg.connect("")`` falls back to libpq's own defaults (``PGHOST``/``PGDATABASE``,
    then the OS user's database) and the FIRST statement below is ``DROP SCHEMA public CASCADE``.
    A review caught it; on a box with a local Postgres it would have connected. `conftest`'s
    2026-08-04 guard does not cover this path — it returns early precisely when the DSN is empty,
    on the reasoning that "those modules skip on their own", which this test did not.

    `CREATE TABLE IF NOT EXISTS` is a NO-OP against a live table, so without the `ALTER TABLE`
    statements the new code would ship to a deployment that already has a graph and find the
    columns missing — a 500 on the first walk. And the backfill direction is load-bearing: the
    DEFAULT is `accepted`, so an edge the host asserted before curation existed keeps being
    spoken. Backfilling to `proposed` would mute every existing graph until someone reviewed it
    one by one, which is the same outage wearing a policy's clothes.

    Manages its own connection and schema: the shared fixture creates the CURRENT tables, which
    is precisely the state this test must not start from.
    """
    # Belt AND braces: the fixture already skips, and this refuses to aim a DROP at whatever
    # libpq would pick. A destructive test may not depend on one guard.
    assert DSN, "refusing to run a schema-dropping test without a resolved test DSN"

    old_schema = """
        DROP SCHEMA public CASCADE; CREATE SCHEMA public;
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE knowledge_nodes (
            id bigserial PRIMARY KEY, scope text NOT NULL, label text NOT NULL,
            node_type text NOT NULL DEFAULT 'CONCEPT', attributes jsonb NOT NULL DEFAULT '{}',
            embedding vector(8), created_at timestamptz DEFAULT now(),
            updated_at timestamptz DEFAULT now());
        CREATE UNIQUE INDEX uq_nodes_scope_label_type
            ON knowledge_nodes (scope, lower(label), node_type);
        CREATE TABLE knowledge_edges (
            id bigserial PRIMARY KEY, scope text NOT NULL,
            source_id bigint NOT NULL REFERENCES knowledge_nodes(id) ON DELETE CASCADE,
            target_id bigint NOT NULL REFERENCES knowledge_nodes(id) ON DELETE CASCADE,
            relation text NOT NULL, confidence real NOT NULL DEFAULT 1.0,
            source_session text NOT NULL DEFAULT '', created_at timestamptz DEFAULT now(),
            UNIQUE (source_id, target_id, relation));
        INSERT INTO knowledge_nodes (scope, label) VALUES ('t:mig', 'Jose'), ('t:mig', 'Pedro');
        INSERT INTO knowledge_edges (scope, source_id, target_id, relation)
            VALUES ('t:mig', 1, 2, 'PARENT_OF');
    """

    async def columns(conn) -> set:
        cur = await conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'knowledge_edges'")
        return {r["column_name"] for r in await cur.fetchall()}

    async with await psycopg.AsyncConnection.connect(
            pg, row_factory=dict_row, autocommit=True) as conn:
        await conn.execute(old_schema)
        assert not {"attributes", "status"} & await columns(conn)     # the pre-curation world

        await ensure_schema(conn, embedding_dim=EMB_DIM)
        assert {"attributes", "status"} <= await columns(conn)

        cur = await conn.execute("SELECT status, attributes FROM knowledge_edges")
        row = await cur.fetchone()
        assert row["status"] == "accepted" and row["attributes"] == {}

    # ...and it is still spoken
    kg = PostgresKnowledgeGraph(dsn=pg)
    assert [(e.relation, e.status) for e in await kg.walk("t:mig", "Jose", audience=AUDIENCE_STAFF)] == \
        [("PARENT_OF", "accepted")]


async def test_pg_a_proposal_leaks_through_neither_neighbors_nor_node_context(graph):
    """Both were unfiltered — `neighbors` in both adapters, `get_node_context` in the in-memory
    one only. `NodeContext` hands edges and neighbors to the same caller, so filtering one and
    not the other leaks the association through the other field."""
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF", status="proposed"))

    assert await graph.neighbors(scope, "José", audience=AUDIENCE_STAFF) == []
    ctx = await graph.get_node_context(scope, "José", audience=AUDIENCE_STAFF)
    assert ctx is not None and ctx.edges == [] and ctx.neighbors == []


async def test_pg_queue_drains_oldest_first(graph):
    """The two adapters disagreed on ordering and the disagreement was invisible: newest-first
    plus a `limit` makes the oldest proposals permanently unreachable."""
    scope = "tenant:acme|identity:jose"
    for i in range(5):
        await graph.upsert_edge(GraphEdge(scope, "José", f"Contato {i}", "FRIEND_OF",
                                          status="proposed"))
    assert [e.target for e in await graph.pending_edges(scope, limit=2, audience=AUDIENCE_STAFF)] == \
        ["Contato 0", "Contato 1"]


async def test_pg_a_value_json_cannot_serialise_does_not_take_the_turn_down(graph):
    """A host stamping a `datetime`/`UUID` wrote fine in memory and raised `TypeError` here —
    a divergence that only surfaces in production."""
    from datetime import datetime
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF",
                                      attributes={"since": datetime(2020, 1, 1)}))
    edge = (await graph.walk(scope, "José", audience=AUDIENCE_STAFF))[0]
    assert "2020-01-01" in str(edge.attributes["since"])


async def test_pg_an_explicit_None_attributes_does_not_poison_the_next_merge(graph):
    """`json.dumps(None)` → `'null'::jsonb` passes NOT NULL, and then the NEXT upsert's `||`
    fails on concatenating an object with a scalar."""
    scope = "tenant:acme|identity:jose"
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF", attributes=None))
    await graph.upsert_edge(GraphEdge(scope, "José", "Pedro", "PARENT_OF", attributes={"age": 8}))
    assert (await graph.walk(scope, "José", audience=AUDIENCE_STAFF))[0].attributes == {"age": 8}


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", ["_", "%", "\\"])
async def test_admin_traces_a_scope_with_LIKE_metacharacters_does_not_leak(store, meta):
    """O comportamento que os testes puros só conseguem provar pela FORMA.

    O scope é opaco: pode conter `%`, `_` e `\\`, e cada um vira curinga dentro de um `LIKE`. Sem
    o escaping, prefixo `_` puxa todo scope de um caractere e prefixo `%` puxa TUDO — e o que
    volta aqui é o traço COMPLETO do turno de outro tenant.

    Este caso corre contra Postgres a sério; `tests/test_subtree_escaping.py` cobre o mesmo pelo
    padrão, sem banco, para a rede existir também na máquina de quem desenvolve."""
    from cogno_engram.types import TurnTrace

    marca = uuid4().hex[:8]
    prefixo = f"t{marca}{meta}a"
    # Os três metacaracteres do LIKE, e são exactamente três — um censo contra o banco sobre os
    # 31 caracteres de pontuação/espaço não encontra mais nenhum. Antes só o `_` chegava ao
    # banco: medido, uma mutação que escapasse `\\` e `_` mas NÃO `%` sobrevivia a este nível
    # inteiro (40 verdes), porque o único caso que aqui corria não continha `%`.
    #   `_`  puxa um caractere qualquer   →  `tXa` entra
    #   `%`  puxa TUDO                    →  toda a tabela entra
    #   `\\`  escapa o seguinte             →  desarma o escaping do vizinho
    intrusos = [f"t{marca}Xa/u1", f"t{marca}za/u1", f"t{marca}-a/u1"]

    # `turn_traces.session_id` é UUID no schema — string livre rebenta com
    # InvalidTextRepresentation. O in-memory aceita qualquer string, e foi por isso que a
    # primeira versão passou 196 verdes sem nunca tocar o banco.
    await store.save_turn_trace(TurnTrace(str(uuid4()), prefixo, 0, {"quem": "dono"}))
    await store.save_turn_trace(TurnTrace(str(uuid4()), f"{prefixo}/filho", 1,
                                          {"quem": "filho"}))
    for i, alheio in enumerate(intrusos):
        await store.save_turn_trace(TurnTrace(str(uuid4()), alheio, 2 + i, {"quem": alheio}))

    rows, total = await store.admin_traces(prefixo)
    voltaram = {r.scope for r in rows}

    assert voltaram == {prefixo, f"{prefixo}/filho"}, (
        f"vazou para fora da subárvore: {sorted(voltaram - {prefixo, f'{prefixo}/filho'})}"
    )
    assert total == 2, "o total tem de respeitar a mesma fronteira que a página"


@pytest.mark.asyncio
@pytest.mark.parametrize("leitor", ["admin_turns", "admin_scopes"])
async def test_the_OTHER_subtree_readers_do_not_leak_either(store, leitor):
    """Os irmãos do `admin_traces`, e a razão pela qual eles precisam de caso PRÓPRIO.

    `_subtree_like` e `_SUBTREE` são partilhados pelos três leitores, portanto qualquer mutação
    DENTRO do helper morre pelos testes do `admin_traces` acima — o que dava a impressão de que
    o padrão inteiro estava coberto. Não estava: nada fixava que os irmãos continuassem a CHAMAR
    o helper. Medido, trocar `like = self._subtree_like(scope_prefix)` por
    `like = scope_prefix + "/%"` dentro do `admin_turns` (ou do `admin_scopes`) sobrevivia à
    suíte inteira — 236 verdes — e devolvia isto:

        admin_turns('t_a')  ANTES  ['t_a', 't_a/u1']
        admin_turns('t_a')  DEPOIS ['tXa/u1', 'tZa/u9', 't_a', 't_a/u1']
                                   com o `user_input` de outros tenants dentro

    É a forma "conserto nascendo inerte" na sua versão mais cara: a regra vive num sítio, está
    correcta, e nada prova que os sítios de consumo a usam. Uma regra que cada chamador pode
    deixar de aplicar sozinho é uma regra que cada chamador esquece sozinho."""
    marca = uuid4().hex[:8]
    prefixo = f"t{marca}_a"                       # `_` é curinga de UM caractere no LIKE
    intrusos = [f"t{marca}Xa/u1", f"t{marca}za/u1"]
    meus = {prefixo, f"{prefixo}/filho"}

    for i, escopo in enumerate([*meus, *intrusos]):
        sess = await store.create_session(escopo)
        await store.save_turn(TurnRecord(sess.id, escopo, i, f"segredo de {escopo}"))

    if leitor == "admin_scopes":
        voltaram = set(await store.admin_scopes(prefixo))
    else:
        rows, total = await store.admin_turns(prefixo)
        voltaram = {r.scope for r in rows}
        assert total == len(meus), "o total tem de respeitar a mesma fronteira que a página"

    assert voltaram == meus, (
        f"{leitor} vazou para fora da subárvore: {sorted(voltaram - meus)} — o escaping do LIKE "
        f"vive no helper e este chamador deixou de o usar")


@pytest.mark.asyncio
async def test_admin_traces_the_since_window_applies_to_the_PREFIX_row_too(store):
    """O `since` tem de valer para a linha que está NO prefixo, não só para as descendentes.

    O teste vizinho semeia apenas descendentes, então o ramo `scope = %s` nunca chega a ter linha
    — e a mutação que tira os parênteses do `_SUBTREE` (fazendo o `AND created_at >= %s` ligar-se
    só ao ramo do LIKE) passava despercebida. É preciso semear o PRÓPRIO prefixo."""
    from datetime import datetime, timedelta, timezone

    from cogno_engram.types import TurnTrace

    tenant = f"t{uuid4().hex[:8]}"
    t0 = datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc)
    await store.save_turn_trace(TurnTrace(str(uuid4()), tenant, 0, {"quando": "velho"},
                                          created_at=t0))
    await store.save_turn_trace(TurnTrace(str(uuid4()), f"{tenant}/u1", 1, {"quando": "novo"},
                                          created_at=t0 + timedelta(hours=2)))

    rows, total = await store.admin_traces(tenant, since=t0 + timedelta(hours=1))
    assert [r.trace["quando"] for r in rows] == ["novo"], (
        "a linha NO prefixo atravessou a janela do `since`"
    )
    assert total == 1


# ── count_nodes: the query the uniqueness question needed ─────────────────

async def test_pg_count_nodes_answers_beyond_the_page(graph):
    """`list_nodes` is `ORDER BY id LIMIT n` with no label filter — the host had to refuse to
    answer whenever that page came back full, because a homonym past the cut is invisible."""
    scope = f"t/{uuid4()}"
    for i in range(120):
        await graph.upsert_node(GraphNode(scope, f"Contato {i}", "PERSON"))
    await graph.upsert_node(GraphNode(scope, "Maria", "PERSON"))

    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF) == 121
    assert await graph.count_nodes(scope, label="maria", audience=AUDIENCE_STAFF) == 1        # case-insensitive
    assert len(await graph.list_nodes(scope, limit=50, audience=AUDIENCE_STAFF)) == 50        # the page, for contrast


async def test_pg_count_nodes_SEES_the_homonym_the_double_collapses(graph):
    """The case the whole feature exists for, and the one the in-memory double gets wrong.

    The unique index is `(scope, lower(label), node_type)`, so `José/PERSON` and `José/CONCEPT`
    are two rows — and `walk` seeds on the LABEL, so it expands from both. A Tier-2 extraction
    creating "José" as a CONCEPT while the contact is a PERSON is exactly how a tenant gets
    there. See `test_count_nodes.py::test_the_DOUBLE_collapses_a_homonym_the_real_store_keeps`."""
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "José", "PERSON"))
    await graph.upsert_node(GraphNode(scope, "José", "CONCEPT"))

    assert await graph.count_nodes(scope, label="José", audience=AUDIENCE_STAFF) == 2


async def test_pg_count_nodes_by_type(graph):
    """O parâmetro NOVO, contra o armazém real — e não contra o duplo.

    O duplo em memória e o Postgres **discordam** sobre esta função (ver
    `test_pg_count_nodes_SEES_the_homonym_the_double_collapses`, logo acima): a chave real é
    `(scope, engram_fold(label), node_type)` e o duplo colapsa homónimos que o armazém guarda.
    **Testar só o duplo é exactamente a escolha que aquele teste existe para desaconselhar** —
    e é a lacuna que este ficheiro fecha.
    """
    scope = f"t/{uuid4()}"
    for i in range(3):
        await graph.upsert_node(GraphNode(scope, f"p{i}", "PERSON"))
    for i in range(5):
        await graph.upsert_node(GraphNode(scope, f"c{i}", "CONCEPT"))

    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF) == 8
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF, node_type="PERSON") == 3
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF, node_type="ANIMAL") == 0

    # label E tipo estreitam JUNTOS — nenhum pode ganhar em silêncio
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF,
                                   label="p0", node_type="PERSON") == 1
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF,
                                   label="p0", node_type="CONCEPT") == 0

    # A INVARIANTE: o count e o list respondem sobre o MESMO conjunto.
    for tp in ("PERSON", "CONCEPT", "ANIMAL", None):
        listed = await graph.list_nodes(scope, audience=AUDIENCE_STAFF,
                                        node_type=tp, limit=1000)
        counted = await graph.count_nodes(scope, audience=AUDIENCE_STAFF, node_type=tp)
        assert counted == len(listed), f"count e list divergem para {tp!r}"


async def test_pg_count_nodes_by_type_is_EXACT_not_folded(graph):
    """A correspondência do TIPO é exacta, enquanto a do LABEL é dobrada — e a diferença é
    deliberada. Uma dobra aqui faria o `count` responder sobre um conjunto **mais largo** do
    que o `list` devolve, que é a única coisa que este parâmetro promete.

    **A linha em caixa diferente é escrita por baixo do construtor de propósito.** A main
    normaliza `node_type` na fronteira desde hoje, portanto este caso já não é alcançável por
    `GraphNode(...)` — mas **as linhas gravadas ANTES dessa normalização continuam na base**, e
    uma migração ou um `INSERT` cru entram pelo mesmo sítio. É por elas que a exactidão importa.

    O duplo em memória não pode provar isto: a chave dele não tem `node_type`.
    """
    scope = f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(scope, "canonical", "PERSON"))
    antiga = GraphNode(scope, "legada", "PERSON")
    antiga.node_type = "person"                     # como a linha ficou antes da normalização
    await graph.upsert_node(antiga)

    # Duas LINHAS (a chave única inclui `node_type`), e a contagem por tipo vê só a exacta.
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF) == 2
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF, node_type="PERSON") == 1
    assert await graph.count_nodes(scope, audience=AUDIENCE_STAFF, node_type="person") == 1

    # E o `list` concorda com o `count` nas duas caixas — a invariante, no armazém real.
    for tp in ("PERSON", "person"):
        listed = await graph.list_nodes(scope, audience=AUDIENCE_STAFF, node_type=tp, limit=100)
        assert len(listed) == await graph.count_nodes(scope, audience=AUDIENCE_STAFF,
                                                      node_type=tp), tp


async def test_pg_count_nodes_scopes_and_zeroes(graph):
    mine, theirs = f"t/{uuid4()}", f"t/{uuid4()}"
    await graph.upsert_node(GraphNode(theirs, "José", "PERSON"))
    assert await graph.count_nodes(mine, audience=AUDIENCE_STAFF) == 0
    assert await graph.count_nodes(mine, label="José", audience=AUDIENCE_STAFF) == 0


@pytest.mark.asyncio
async def test_admin_traces_does_not_seq_scan_the_whole_table(store):
    """O índice da subárvore é USADO — medido pelo plano do SQL que o `admin_traces` emite.

    Duas coisas que a primeira versão deste teste fazia mal, ambas medidas em review:

    **Afirmava o NOME do índice, não a propriedade do próprio título.** Numa base com collation
    `C` — `initdb --locale=C`, `postgres:alpine`, qualquer cluster criado `LC_COLLATE 'C'`, que é
    uma escolha comum por desempenho — a UNIQUE pré-existente já serve os DOIS ramos do OR, não
    há Seq Scan nenhum, e o teste ficava VERMELHO em código correcto com uma mensagem a dizer o
    contrário do que o plano mostrava. A asserção passou a ser a ausência de Seq Scan: verdadeira
    sob `C`, sob `en_US.utf8`, sob ICU, e sobrevive a alguém renomear o índice.

    **Copiava à mão uma aproximação do SQL** — outra ordem de colunas, e `ORDER BY created_at
    DESC` onde o real é `created_at DESC, session_id DESC, turn_n DESC`. Uma garantia de
    desempenho sobre uma consulta que ninguém emite não é garantia: medido, trocar o predicado do
    `admin_traces` por um `LIKE '%' || %s` (curinga à cabeça, que nenhum índice pode servir)
    deixava este teste VERDE. Agora o SQL é capturado do próprio método e é esse que vai ao
    EXPLAIN — o que este teste passa a apanhar é deriva do PREDICADO (medido: a mutação do
    curinga, que sobrevivia, agora mata).

    **O que ele continua a NÃO apanhar, medido e não presumido:** deriva do ORDER BY. Trocar
    `created_at DESC, session_id DESC, turn_n DESC` por `turn_n ASC` sobrevive — e sobrevive com
    razão, porque um `BitmapOr` nunca preserva ordem de índice e o plano acaba num `Sort`
    explícito seja qual for o ORDER BY. A propriedade sob teste é "não varreu a tabela", e essa é
    insensível à ordenação. Dizer o contrário na docstring seria a mesma sobre-afirmação que este
    conserto veio remover.

    A asserção continua a ser sobre o plano e não sobre a DDL, e essa parte estava certa: um
    índice que o planeador nunca escolhe passa em qualquer teste de DDL — foi exactamente o que
    a correcção "óbvia" (btree comum) produziu."""
    import contextlib
    from datetime import datetime, timedelta, timezone

    from cogno_engram.types import TurnTrace

    marca = uuid4().hex[:8]
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # muitos escopos, um alvo raro: é a forma da produção, e a única em que um índice ganha
    for i in range(2000):
        await store.save_turn_trace(TurnTrace(str(uuid4()), f"{marca}{i % 400:03d}/u{i % 7}",
                                              i % 30, {"i": i},
                                              created_at=t0 + timedelta(minutes=i)))

    emitido: "list[tuple]" = []

    class _Espiao:
        """Regista o SQL que passa e delega TUDO o resto.

        `__getattr__` e não uma lista de métodos à mão: um wrapper que enumera o que reencaminha
        cala-se sobre o que esqueceu e mente ao `isinstance` — defeito já pago noutro sítio deste
        ecossistema."""

        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, nome):
            return getattr(self._conn, nome)

        async def execute(self, sql, params=None, *a, **kw):
            emitido.append((sql, params))
            return await self._conn.execute(sql, params, *a, **kw)

    real = store._conn                                             # type: ignore[attr-defined]

    @contextlib.asynccontextmanager
    async def _espiado():
        async with real() as c:
            yield _Espiao(c)

    store._conn = _espiado                                         # type: ignore[attr-defined]
    try:
        await store.admin_traces(f"{marca}007", since=t0, limit=30)
    finally:
        store._conn = real                                         # type: ignore[attr-defined]

    sql, params = emitido[0]                                       # o SELECT; o [1] é o count
    assert "FROM turn_traces" in sql and "ORDER BY" in sql, f"não capturei o SELECT: {sql!r}"

    async with real() as conn:
        await conn.execute("ANALYZE turn_traces")
        async with conn.cursor() as cur:
            await cur.execute("EXPLAIN " + sql, params)
            # a conexão usa row_factory de dict — a coluna do EXPLAIN chama-se "QUERY PLAN"
            plano = "\n".join(
                (r["QUERY PLAN"] if isinstance(r, dict) else r[0])
                for r in await cur.fetchall())

    # A não-vacuidade primeiro: uma asserção NEGATIVA sobre uma string passa trivialmente se a
    # string vier vazia — inalcançável aqui na prática, mas é barato tornar isso explícito em vez
    # de confiar que continua inalcançável.
    assert "on turn_traces" in plano, f"o EXPLAIN não falou de turn_traces:\n{plano}"
    assert "Seq Scan on turn_traces" not in plano, (
        f"a leitura de subárvore varreu a tabela inteira — o plano foi:\n{plano}")

# ── audience: the leak boundary, on the store that actually runs in production ──

async def test_the_POSTGRES_reads_do_not_leak_one_contact_to_another(graph):
    """The "0/9" of this feature was first measured on the IN-MEMORY adapter — the one that
    does not run in production. The SQL is a separate implementation of the same rule, and the
    first cut of it bound the caller's audience raw: `audience=""` (what `audience_for(None)`
    returns before a contact registers) read as `e.audience = ''` and matched **every
    unclassified row** — the whole legacy graph. In memory the same input said no.

    A/B/staff, through the reads the turn and the dashboard actually use.
    """
    from cogno_engram.types import (AUDIENCE_STAFF, AUDIENCE_TENANT, AUDIENCE_UNCLASSIFIED,
                                    audience_for)

    scope = f"aud-{uuid4().hex[:8]}"
    A, B = audience_for("aaa"), audience_for("bbb")
    for label in ("Ana", "Maria", "Bruno", "Carlos", "Clinica", "Unimed"):
        await graph.upsert_node(GraphNode(scope, label, "PERSON"))
    await graph.upsert_edge(GraphEdge(scope, "Ana", "Maria", "SPOUSE_OF", audience=A))
    await graph.upsert_edge(GraphEdge(scope, "Bruno", "Carlos", "PARENT_OF", audience=B))
    await graph.upsert_edge(GraphEdge(scope, "Clinica", "Unimed", "ACCEPTS",
                                      audience=AUDIENCE_TENANT))
    await graph.upsert_edge(GraphEdge(scope, "Ana", "Carlos", "FRIEND_OF"))   # unclassified

    async def _reads(who):
        return {
            "walk": await graph.walk(scope, "Bruno", audience=who, max_depth=3),
            "neighbors": await graph.neighbors(scope, "Bruno", audience=who),
            "node_context": await graph.get_node_context(scope, "Bruno", audience=who),
            "list_nodes": await graph.list_nodes(scope, audience=who, limit=100),
            "find_node": await graph.find_node(scope, "Carlos", audience=who),
            "count_nodes": await graph.count_nodes(scope, audience=who),
            "scan_nodes": await graph.scan_nodes(scope, audience=who, limit=100),
            "pending": await graph.pending_edges(scope, audience=who, limit=100),
        }

    for who, name in ((A, "A"), (AUDIENCE_UNCLASSIFIED, "no-identity")):
        got = await _reads(who)
        for read, value in got.items():
            assert "PARENT_OF" not in repr(value), f"{read} leaked B's relation to {name}"
            assert "Carlos" not in repr(value), f"{read} leaked B's node to {name}"
        # ...and the unclassified edge is staff-only, for BOTH of them
        assert "FRIEND_OF" not in repr(got["walk"])

    staff = await _reads(AUDIENCE_STAFF)
    assert "PARENT_OF" in repr(staff["walk"]), "the filter blinded staff — that is deletion"
    assert "Carlos" in repr(staff["list_nodes"])
    # A count carries no name to look for, so it is the NUMBER that is compared: staff counts the
    # six nodes, a contact its own two and the two of the tenant's fact, nobody those two alone.
    counts = {who: await graph.count_nodes(scope, audience=who)
              for who in (AUDIENCE_STAFF, A, B, AUDIENCE_UNCLASSIFIED)}
    assert counts == {AUDIENCE_STAFF: 6, A: 4, B: 4, AUDIENCE_UNCLASSIFIED: 2}

    # the owner still hears its own life, and everyone hears a tenant fact
    assert "Maria" in repr(await graph.walk(scope, "Ana", audience=A, max_depth=2))
    for who in (A, B):
        assert "ACCEPTS" in repr(await graph.walk(scope, "Clinica", audience=who, max_depth=2))


async def test_a_FLAT_legacy_table_does_not_abort_the_rest_of_the_schema():
    """One legacy shape must not cost every statement written after it.

    `CREATE TABLE IF NOT EXISTS turns (...) PARTITION BY HASH (scope)` is a NO-OP when `turns`
    already exists — Postgres does not check the definition matches — so a database created flat
    (an older host, or a run with `partition_by_scope=False`) reaches the partition loop with a
    plain table, and `PARTITION OF` raises `InvalidObjectDefinition: "turns" is not partitioned`.

    That used to abort the WHOLE call, and the knowledge graph is created ELEVEN statements
    later. Measured on a real box 2026-08-25: `sessions`/`turns`/`memories`/`turn_traces` existed
    and `knowledge_edges` did NOT, so the host ran with no graph, `/health` said `stale`, and the
    only clue in the log was a Postgres error about partitioning. The documented remedy
    (`python -m cogno_host.migrate`, advertised as idempotent) could never fix it, because it is
    the very call that died.

    Partitioning is THROUGHPUT; the tables and columns after it are CORRECTNESS.
    """
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        # The box's history: born FLAT.
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=False)
        kind = await (await conn.execute(
            "SELECT relkind FROM pg_class WHERE relname = 'turns' "
            "AND relnamespace = 'public'::regnamespace")).fetchone()
        assert kind[0] == "r", "fixture is wrong: `turns` must start UNPARTITIONED"
        await conn.execute("DROP TABLE knowledge_edges CASCADE")   # the statement after the loop

        # Now the run a deployer makes: partitioned. It must not die on the legacy shape.
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)

        got = await (await conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name = 'knowledge_edges'")).fetchone()
        assert got[0] == 1, "the schema after the partition loop was never created"
        # …and `turns` is untouched: skipping is not converting. Moving the data is the
        # operator's call, never a side effect of asking for a schema.
        kind = await (await conn.execute(
            "SELECT relkind FROM pg_class WHERE relname = 'turns' "
            "AND relnamespace = 'public'::regnamespace")).fetchone()
        assert kind[0] == "r"
    finally:
        await conn.close()


async def test_a_PARTITIONED_table_still_gets_its_partitions():
    """The other half: the skip must be about the legacy shape, not about giving up on
    partitioning. Without this, deleting the whole loop passes the test above."""
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)
        got = await (await conn.execute(
            # `relkind='r'` matters: without it this counts the partitions' INDEXES too and
            # answers 21 for four partitions — a number that looks like a bug in the code
            # instead of one in the question.
            "SELECT count(*) FROM pg_class WHERE relname LIKE 'turns\\_p%' "
            "AND relkind = 'r' AND relnamespace = 'public'::regnamespace")).fetchone()
        assert got[0] == 4, f"expected 4 partitions of `turns`, found {got[0]}"
    finally:
        await conn.close()


async def test_a_MIXED_database_only_skips_the_flat_table(caplog):
    """Skipping is per TABLE, and the loop must not stop at the first flat one.

    `continue` vs `break` is one word and both leave the two tests above green: there every
    table is flat, or none is. The loop runs `turns, memories, turn_traces`, so the fixture puts
    the flat tables FIRST and the one that still needs partitions LAST — with `break`,
    `turn_traces` would come out with zero partitions and nothing would say so.

    Also pins the LEVEL. `logger.error -> logger.debug` is another one-word change no behavioural
    assertion can see, and the whole point of the line is that an operator finds it: a skipped
    partition is a real divergence between what was asked for and what exists.
    """
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        # Both shapes come from engram's OWN DDL — never hand-written columns. The first cut of
        # these tests invented a flat `turns` and died on a column that does not exist, which
        # measured the fixture instead of the code.
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=False)
        await conn.execute("DROP TABLE turn_traces CASCADE")     # this one will be created fresh

        with caplog.at_level("DEBUG", logger="cogno_engram.postgres"):
            await ensure_schema(conn, embedding_dim=EMB_DIM,
                                partition_by_scope=True, partitions=4)

        got = await (await conn.execute(
            "SELECT count(*) FROM pg_class WHERE relname LIKE 'turn\\_traces\\_p%' "
            "AND relkind = 'r' AND relnamespace = 'public'::regnamespace")).fetchone()
        assert got[0] == 4, (
            f"`turn_traces` came out with {got[0]} partitions — the loop stopped at a flat "
            "sibling instead of skipping only it")
        for tbl in ("turns", "memories"):
            kind = await (await conn.execute(
                "SELECT relkind FROM pg_class WHERE relname = %s "
                "AND relnamespace = 'public'::regnamespace", (tbl,))).fetchone()
            assert kind[0] == "r", f"`{tbl}` was converted — skipping must not move data"

        skipped = [r for r in caplog.records if "partitioning_skipped" in r.getMessage()]
        assert {r.levelname for r in skipped} == {"ERROR"}, (
            "the skip must be findable by an operator grepping for errors")
        assert len(skipped) == 2, f"expected turns + memories, got {len(skipped)}"
    finally:
        await conn.close()


async def test_the_partition_probe_works_on_a_DICT_ROW_connection():
    """`ensure_schema` runs on both row factories and must not read a value out of either.

    `migrate.py` hands it tuples; `PostgresStore._conn` hands it `dict_row`. The first cut of the
    probe read `kind[0]` — a `KeyError: 0` under dict_row — and measured on a FRESH database it
    produced zero partitions and no knowledge graph. That is the guard breaking the healthy path
    worse than the bug it came to fix, and no existing test saw it: the dict_row test in this
    file runs with `partition_by_scope=False`, so the probe never executed over a dict.
    """
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3,
                                                 row_factory=dict_row)
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)
        got = await (await conn.execute(
            "SELECT count(*) AS n FROM pg_class WHERE relname LIKE 'turns\\_p%' "
            "AND relkind = 'r' AND relnamespace = 'public'::regnamespace")).fetchone()
        assert got["n"] == 4
        got = await (await conn.execute(
            "SELECT count(*) AS n FROM information_schema.tables "
            "WHERE table_name = 'knowledge_edges'")).fetchone()
        assert got["n"] == 1, "the schema after the partition loop was never created"
    finally:
        await conn.close()


async def test_a_DIFFERENT_modulus_does_not_abort_the_rest_of_the_schema(caplog):
    """`relkind` says PARTITIONED; it does not say WITH WHAT.

    Measured on the demo box 2026-08-26, immediately after the flat-table fix shipped: the box's
    `turn_traces` had four children and the host asks for eight, so `turn_traces_p0..p3` were
    no-ops and `turn_traces_p4` raised `would overlap partition "turn_traces_p0"`. Same class as
    the flat table, same consequence — the knowledge graph is created after this loop — and the
    first fix could not see it, because it only asked whether the table was partitioned AT ALL.

    The counts belong in the log: "has 4, asked for 8" is actionable; "would overlap" is not.
    """
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=4)
        await conn.execute("DROP TABLE knowledge_edges CASCADE")   # after the loop

        with caplog.at_level("DEBUG", logger="cogno_engram.postgres"):
            await ensure_schema(conn, embedding_dim=EMB_DIM,
                                partition_by_scope=True, partitions=8)

        got = await (await conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name = 'knowledge_edges'")).fetchone()
        assert got[0] == 1, "the schema after the partition loop was never created"
        got = await (await conn.execute(
            "SELECT count(*) FROM pg_inherits WHERE inhparent = to_regclass('turns')")).fetchone()
        assert got[0] == 4, "the existing partitioning was changed — skipping must not convert"
        # `caplog.at_level("DEBUG")` captura TUDO, portanto filtrar pela mensagem não diz nada
        # sobre o nível: `logger.error -> logger.debug` sobrevivia. O nível É o contrato aqui —
        # uma partição saltada é divergência real, e o operador encontra-a a grepar erros.
        records = [r for r in caplog.records if "partitioning_skipped" in r.getMessage()]
        assert records and all(r.levelno == logging.ERROR for r in records), (
            f"skips must be ERROR; got {[(r.levelname, r.getMessage()[:40]) for r in records]}")
        skipped = [r.getMessage() for r in records]
        # ONE line per table, carrying the PRECISE reason. Dropping the early return still
        # completes the schema — the defensive DDL below catches the overlap — so without this
        # the return reads as dead code. It is not: falling through runs eight statements that
        # are all going to be refused and then logs `incompatible_shape` on top of the accurate
        # `exists_with_4_partitions`, which is the reason an operator would act on buried under
        # one they cannot.
        for tbl in ("turns", "memories", "turn_traces"):
            lines = [m for m in skipped if f"table={tbl} " in m]
            assert len(lines) == 1, f"expected one skip line for `{tbl}`, got {lines}"
            assert "reason=exists_with_4_partitions requested=8" in lines[0], (
                f"the log must carry both counts, and the precise reason; got {lines[0]}")


    finally:
        await conn.close()


async def test_an_UNASKABLE_shape_is_caught_by_the_DDL_itself(caplog):
    """The probes cannot name every shape, so the DDL runs defensively too.

    A table partitioned by LIST with exactly as many children as we ask for passes BOTH probes —
    it is partitioned, and the count matches — and only the `PARTITION OF ... MODULUS` statement
    can discover that the strategy is wrong. Without the nested transaction and the downgrade,
    that raises and the knowledge graph is lost again, for a third distinct shape.

    The fixture's columns come from engram's own `turn_traces` (`LIKE`), never hand-written: an
    invented table dies on a column that does not exist and measures the fixture.
    """
    if not await _pg_available():
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await _connect()
    try:
        for tbl in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories",
                    "turns", "sessions"):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        await ensure_schema(conn, embedding_dim=EMB_DIM, partition_by_scope=True, partitions=2)
        await conn.execute(
            "CREATE TABLE tt_list (LIKE turn_traces INCLUDING DEFAULTS) PARTITION BY LIST (scope)")
        await conn.execute("DROP TABLE turn_traces CASCADE")
        await conn.execute("ALTER TABLE tt_list RENAME TO turn_traces")
        for name in ("a", "b"):                       # exactly `partitions` children: both probes pass
            await conn.execute(
                f"CREATE TABLE turn_traces_{name} PARTITION OF turn_traces FOR VALUES IN ('{name}')")
        await conn.execute("DROP TABLE knowledge_edges CASCADE")

        with caplog.at_level("DEBUG", logger="cogno_engram.postgres"):
            await ensure_schema(conn, embedding_dim=EMB_DIM,
                                partition_by_scope=True, partitions=2)

        got = await (await conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name = 'knowledge_edges'")).fetchone()
        assert got[0] == 1, "a LIST-partitioned legacy table still aborted the schema"
        recs = [r for r in caplog.records
                if "partitioning_skipped" in r.getMessage() and "turn_traces" in r.getMessage()]
        # UMA linha, e a ERROR. Sem o `len == 1`, trocar o `return` do `except` por `pass`
        # sobrevive: as oito instruções seguintes falham todas e logam oito vezes a mesma coisa,
        # e um `any(...)` fica contente com isso.
        assert len(recs) == 1, f"expected ONE skip line for `turn_traces`, got {len(recs)}"
        assert recs[0].levelno == logging.ERROR, f"got {recs[0].levelname}"
        assert "reason=incompatible_shape" in recs[0].getMessage(), (
            f"the DDL's own refusal must be downgraded to the same event; got {recs[0].getMessage()}")
    finally:
        await conn.close()

class _NetProbe:
    """A connection just real enough to drive `_partition_existing_table`'s two probes and then
    fail the `PARTITION OF` with whatever error the test names."""

    def __init__(self, boom: BaseException, *, children: int = 2) -> None:
        self._boom, self._children, self.attempts = boom, children, 0

    async def execute(self, sql, params=None):          # noqa: ANN001 — a stand-in, not a port
        outer = self

        class _Cur:
            async def fetchone(self):
                return None if "relkind <> 'p'" in sql else (1,)

            async def fetchall(self):
                return [(1,)] * outer._children

        if "PARTITION OF" in sql:
            outer.attempts += 1
            raise outer._boom
        return _Cur()

    def transaction(self):
        class _Tx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False
        return _Tx()


@pytest.mark.parametrize("exc, swallowed", [
    (psycopg.errors.InvalidObjectDefinition("would overlap"), True),
    (psycopg.errors.InvalidTableDefinition("wrong strategy"), True),
    (psycopg.errors.InsufficientPrivilege("permission denied"), False),
    (psycopg.errors.DiskFull("no space left"), False),
    (RuntimeError("a real bug"), False),
])
async def test_the_net_catches_legacy_shapes_and_NOTHING_else(exc, swallowed, caplog):
    """The net must stay narrow, and only a test of the net itself can say so.

    `InvalidObjectDefinition` and `InvalidTableDefinition` mean "this table has a history". A
    permission error, a full disk or a genuine bug are not that, and swallowing them turns a
    schema call into a best-effort no-op that reports success over a database it never fixed.

    Driven through a stand-in rather than a restricted Postgres role, because that recipe cannot
    reach the loop: measured, `CREATE TABLE IF NOT EXISTS sessions` — well before the partitions
    — already needs CREATE on the schema, so a restricted role dies there. The first version of
    this test was written that way and passed while proving nothing: `pytest.raises` was
    satisfied by a LATER statement, and widening the `except` to `Exception` left it green.
    """
    caplog.set_level("DEBUG", logger="cogno_engram.postgres")
    conn = _NetProbe(exc)
    if swallowed:
        await _partition_existing_table(conn, "turns", 2)
        assert conn.attempts == 1, "the loop must stop at the refused statement, not retry it"
        msgs = [r.getMessage() for r in caplog.records if "partitioning_skipped" in r.getMessage()]
        assert len(msgs) == 1 and "reason=incompatible_shape" in msgs[0]
        assert all(r.levelno == logging.ERROR for r in caplog.records
                   if "partitioning_skipped" in r.getMessage())
    else:
        with pytest.raises(type(exc)):
            await _partition_existing_table(conn, "turns", 2)
        assert not [r for r in caplog.records if "partitioning_skipped" in r.getMessage()], (
            "a non-legacy failure was reported as a legacy shape — the net is too wide")


async def test_the_edge_carries_the_date_the_STORE_stamped(pg):
    """The Postgres half of the parity above: the value must come from the COLUMN, not from a
    clock on this side. `_edge_from_row` is the one constructor — the place a new column
    silently stops being carried, as its own docstring says."""
    from datetime import datetime, timezone

    from cogno_engram.adapters.postgres import PostgresKnowledgeGraph
    from cogno_engram.types import AUDIENCE_STAFF, GraphEdge

    kg = PostgresKnowledgeGraph(dsn=pg)
    antes = datetime.now(timezone.utc)
    await kg.upsert_edge(GraphEdge("s", "José", "Rex", "OWNS_PET", audience=AUDIENCE_STAFF))
    lida = (await kg.walk("s", "José", audience=AUDIENCE_STAFF))[0]
    assert lida.created_at is not None, "a coluna existe e a aresta veio sem ela"
    assert abs((lida.created_at - antes).total_seconds()) < 300, (
        f"a data não parece a do servidor: {lida.created_at} vs {antes}")
    # e a mesma data chega pela outra porta, senão as duas leituras discordam sobre o mesmo facto
    ctx = await kg.get_node_context("s", "José", audience=AUDIENCE_STAFF)
    assert ctx.edges[0].created_at == lida.created_at


# ── graph_stats: same answer, and the QUERY COUNT is the point ────────────


async def _stats_shape(graph, scope, audience):
    """The four numbers the dashboard asks for, recomputed the way the caller used to."""
    nodes = await graph.list_nodes(scope, audience=audience, limit=100000)
    by_type: dict = {}
    for n in nodes:
        by_type[n.node_type] = by_type.get(n.node_type, 0) + 1
    edge_keys: set = set()
    degree: dict = {}
    for n in nodes:
        ctx = await graph.get_node_context(scope, n.label, audience=audience)
        es = ctx.edges if ctx else []
        degree[n.label] = len(es)
        for e in es:
            edge_keys.add((e.source, e.target, e.relation))
    ranked = sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return len(nodes), len(edge_keys), by_type, ranked


class _CountingGraph(PostgresKnowledgeGraph):
    """Counts the round trips. The claim of this change is a COUNT, so the test asserts a count.

    Wrapping ``_conn`` and not the cursor is deliberate: the old cost was one connection-and-query
    per node, and counting connections is what makes ``1 + 3N`` visible as a number instead of a
    story about SQL.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.trips = 0

    def _conn(self):
        self.trips += 1
        return super()._conn()


@pytest.mark.asyncio
async def test_graph_stats_says_what_the_node_by_node_version_said(graph):
    """Equivalence against the OLD algorithm, on real SQL — not against constants."""
    scope = f"t/{uuid4().hex[:8]}"
    for label, ntype in [("Acme", "ORG"), ("Ana", "PERSON"), ("Bruno", "PERSON"),
                         ("Solo", "CONCEPT")]:
        await graph.upsert_node(GraphNode(scope, label, ntype, embedding=_emb(1.0)))
    await graph.upsert_edge(GraphEdge(scope, "Ana", "Acme", "WORKS_AT", audience=AUDIENCE_TENANT))
    await graph.upsert_edge(GraphEdge(scope, "Bruno", "Acme", "WORKS_AT", audience=AUDIENCE_TENANT))
    await graph.upsert_edge(GraphEdge(scope, "Ana", "Bruno", "KNOWS",
                                      status=EDGE_PROPOSED, audience=AUDIENCE_TENANT))
    for audience in (AUDIENCE_STAFF, AUDIENCE_TENANT):
        want_n, want_e, want_by_type, want_top = await _stats_shape(graph, scope, audience)
        got = await graph.graph_stats(scope, audience=audience)
        assert got.total_nodes == want_n, audience
        assert got.total_edges == want_e, audience
        assert got.by_type == want_by_type, audience
        assert [(n.label, d) for n, d in got.top_connected] == want_top, audience


@pytest.mark.asyncio
async def test_the_cost_stops_growing_with_the_graph(pg):
    """THE CLAIM, asserted as a number: the old shape is ``1 + 3N``, the new one is constant.

    Without this the PR would be "we rewrote it and the tests still pass" — which is exactly what
    a rewrite that kept the N+1 would also report. The two node counts exist so the test can see
    the SLOPE: a constant that happens to equal one graph's cost proves nothing.
    """
    counting = _CountingGraph(dsn=pg)
    scope = f"t/{uuid4().hex[:8]}"
    await counting.upsert_node(GraphNode(scope, "Hub", "ORG", embedding=_emb(1.0)))
    trips_by_size = {}
    for size in (4, 12):
        while len([n for n in await counting.list_nodes(scope, audience=AUDIENCE_STAFF,
                                                        limit=1000)]) < size:
            i = len(await counting.list_nodes(scope, audience=AUDIENCE_STAFF, limit=1000))
            await counting.upsert_node(GraphNode(scope, f"n{i}", "PERSON", embedding=_emb(1.0)))
            await counting.upsert_edge(GraphEdge(scope, f"n{i}", "Hub", "AT",
                                                 audience=AUDIENCE_TENANT))
        counting.trips = 0
        await counting.graph_stats(scope, audience=AUDIENCE_STAFF)
        trips_by_size[size] = counting.trips

        counting.trips = 0
        await _stats_shape(counting, scope, AUDIENCE_STAFF)
        old = counting.trips
        assert old > trips_by_size[size], (
            f"com {size} nós o caminho antigo custou {old} viagens e o novo "
            f"{trips_by_size[size]} — se não for maior, o oráculo deixou de medir o defeito")

    assert trips_by_size[4] == trips_by_size[12], (
        f"o custo tem de ser CONSTANTE: {trips_by_size} — se cresce com o grafo, "
        f"o N+1 mudou de sítio em vez de desaparecer")


@pytest.mark.asyncio
async def test_no_visible_node_means_no_visible_edge(graph):
    """The INVARIANT that lets `graph_stats` return 0 edges without asking a third query.

    Named because a branch covered by accident is not covered: the first cut of this method ran
    an extra query "not to report a zero we did not measure" — and the zero IS measured, by the
    structure. Every accepted, visible edge has endpoints that are nodes of this scope, and for a
    non-staff reader a visible edge is exactly what MAKES its endpoints visible; for staff every
    node of the scope is visible. So an empty ranking cannot hide a non-empty edge set.

    The three ways to reach an empty ranking, all asserted rather than argued.
    """
    empty = f"t/{uuid4().hex[:8]}"
    st = await graph.graph_stats(empty, audience=AUDIENCE_STAFF)
    assert (st.total_nodes, st.total_edges, st.top_connected) == (0, 0, [])

    orphans = f"t/{uuid4().hex[:8]}"
    for label in ("A", "B"):
        await graph.upsert_node(GraphNode(orphans, label, "PERSON", embedding=_emb(1.0)))
    st = await graph.graph_stats(orphans, audience=audience_for("x"))
    assert (st.total_nodes, st.total_edges) == (0, 0), "órfãos não são visíveis a um contacto"
    st = await graph.graph_stats(orphans, audience=AUDIENCE_STAFF)
    assert (st.total_nodes, st.total_edges) == (2, 0), "mas são nós reais para o staff"

    other = f"t/{uuid4().hex[:8]}"
    for label in ("C", "D"):
        await graph.upsert_node(GraphNode(other, label, "PERSON", embedding=_emb(1.0)))
    await graph.upsert_edge(GraphEdge(other, "C", "D", "KNOWS", audience=audience_for("outro")))
    st = await graph.graph_stats(other, audience=audience_for("x"))
    assert (st.total_nodes, st.total_edges) == (0, 0), (
        "a aresta de OUTRO contacto não pode aparecer no total deste — é o mesmo total "
        "que divulgaria que o outro existe")
    st = await graph.graph_stats(other, audience=AUDIENCE_STAFF)
    assert (st.total_nodes, st.total_edges) == (2, 1)


@pytest.mark.asyncio
async def test_the_total_does_not_count_ANOTHER_contacts_edge(graph):
    """The mixed case, and the only one that discriminates — found because a mutation survived.

    Removing `_EDGE_VISIBLE` from the edge count passed the WHOLE integration suite (206 tests).
    Not because the filter is useless: because no test had a scope where the reader can see SOME
    node and there is ALSO an edge they may not see. `test_no_visible_node_means_no_visible_edge`
    tried, but with nothing visible the invariant path returns 0 without ever reading the count —
    the assertion was true for the wrong reason, which is the same defect it was written to stop.

    Here Ana sees her own edge (so she is a visible node and the ranking is non-empty) while
    Bruno's edge sits in the same scope. A total that counted it would disclose that Bruno
    exists — the aggregate's own way of leaking, with no row of his ever leaving the database.
    """
    scope = f"t/{uuid4().hex[:8]}"
    for label in ("Ana", "Acme", "Bruno"):
        await graph.upsert_node(GraphNode(scope, label, "PERSON", embedding=_emb(1.0)))
    await graph.upsert_edge(GraphEdge(scope, "Ana", "Acme", "WORKS_AT", audience=audience_for("ana")))
    await graph.upsert_edge(GraphEdge(scope, "Bruno", "Acme", "WORKS_AT", audience=audience_for("bruno")))

    ana = await graph.graph_stats(scope, audience=audience_for("ana"), top=10)
    assert ana.total_nodes > 0, "sem nó visível o invariante curto-circuita e o teste não mede"
    assert ana.total_edges == 1, "a aresta do Bruno não é da Ana e não entra no total dela"
    assert "Bruno" not in [n.label for n, _ in ana.top_connected]

    staff = await graph.graph_stats(scope, audience=AUDIENCE_STAFF, top=10)
    assert staff.total_edges == 2, "o staff vê as duas — senão o teste passaria por não contar nada"


# ── the turn coordinate: allocation, the race, and the two losses ─────────────
#
# These are the Postgres halves of `test_a_turn_is_never_lost_in_silence.py`. The
# race twin can only live here: a race needs two real connections contending for a
# real unique index, and an in-memory list cannot fake the one thing under test.

async def test_two_concurrent_writers_on_one_session_get_two_rows(store):
    """The twin that proves the fix is not just a nicer way to lose a turn.

    ``max(turn_n) + 1`` read by the application and then INSERTed is
    time-of-check/time-of-use: two workers serving the same session read the same
    maximum, and the ``ON CONFLICT DO NOTHING`` eats the loser. The deploy is
    multi-worker by construction — it is why the ID stage keeps its state in
    ``ctx.metadata`` rather than in an instance — so this is the ordinary case,
    not the exotic one.

    Allocating inside the statement and RETRYING on the conflict is what turns the
    race into two rows. Ten writers, one session, no coordination: ten rows,
    numbered 1..10, nothing discarded.
    """
    import asyncio

    from cogno_engram import write_loss
    from cogno_engram.types import ALLOCATE_TURN_N

    write_loss.reset()
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    writers = 10

    results = await asyncio.gather(*[
        store.save_turn(TurnRecord(s.id, scope, ALLOCATE_TURN_N, f"concurrent {i}"))
        for i in range(writers)])

    assert sorted(results) == list(range(1, writers + 1)), \
        f"every writer must get its own coordinate, got {sorted(results)}"
    assert await store.turn_count(s.id) == writers, "no writer may be silently dropped"
    assert write_loss.counts()[write_loss.TURN_DISCARDED] == 0
    assert write_loss.counts()[write_loss.TURN_ALLOCATION_EXHAUSTED] == 0
    stored = sorted(t.turn_n for t in await store.load_turns(s.id, scope=scope))
    assert stored == list(range(1, writers + 1))
    write_loss.reset()


async def test_the_counter_is_monotonic_across_a_restart_pg(store, pg):
    """The coordinate comes from the rows, so nothing that forgets can rewind it.

    In production the next ``turn_n`` was kept in a per-contact row OUTSIDE this
    table; it regressed from 119 into the single digits and every turn after that
    replayed an occupied coordinate. With the number derived here, "the counter
    restarted" is not a state the system can be in.
    """
    from cogno_engram import write_loss
    from cogno_engram.types import ALLOCATE_TURN_N

    write_loss.reset()
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    for expected in (1, 2, 3):
        assert await store.save_turn(
            TurnRecord(s.id, scope, ALLOCATE_TURN_N, f"turn {expected}")) == expected

    # A brand-new store object: a different worker, a redeploy, a wiped cache.
    fresh = PostgresStore(dsn=pg, mask_pii=True)
    assert await fresh.save_turn(TurnRecord(s.id, scope, ALLOCATE_TURN_N, "after")) == 4
    assert write_loss.counts()[write_loss.TURN_DISCARDED] == 0
    write_loss.reset()


async def test_a_discarded_turn_is_counted_pg(store):
    """The ``DO NOTHING`` still absorbs — it must, this runs after the reply is
    delivered — but it now says so."""
    from cogno_engram import write_loss

    write_loss.reset()
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    assert await store.save_turn(TurnRecord(s.id, scope, 7, "first")) == 7
    assert await store.save_turn(TurnRecord(s.id, scope, 7, "lands on a taken seat")) == 0
    assert write_loss.counts()[write_loss.TURN_DISCARDED] == 1
    assert await store.turn_count(s.id) == 1
    write_loss.reset()


async def test_an_old_trace_is_not_overwritten_and_created_at_does_not_lie(store):
    """The trace half, on the real table.

    The stored trace claims August; a turn wearing the same number arrives today.
    Before the guard, the content was replaced and ``created_at`` kept advertising
    August — the column did not go stale, it lied, and every time-window read over
    it inherited the lie. Real ages had to be recovered from ``xmin``.
    """
    from datetime import datetime, timedelta, timezone

    from cogno_engram import write_loss
    from cogno_engram.types import TurnTrace

    write_loss.reset()
    scope = f"t/{uuid4()}"
    s = await store.create_session(scope)
    august = datetime(2026, 8, 28, 5, 52, tzinfo=timezone.utc)
    assert await store.save_turn_trace(
        TurnTrace(s.id, scope, 76, {"who": "august"}, created_at=august)) is True

    assert await store.save_turn_trace(
        TurnTrace(s.id, scope, 76, {"who": "september"},
                  created_at=august + timedelta(days=10))) is False

    got = await store.traces_for_session(s.id, scope=scope)
    assert len(got) == 1
    assert got[0].trace == {"who": "august"}, "the older trace must survive"
    assert got[0].created_at == august, "created_at must not lie about the row it labels"
    assert write_loss.counts()[write_loss.TRACE_OVERWRITE_REFUSED] == 1

    # …while the same turn revising its own trace still lands.
    assert await store.save_turn_trace(
        TurnTrace(s.id, scope, 76, {"who": "august, corrected"},
                  created_at=august + timedelta(seconds=30))) is True
    got = await store.traces_for_session(s.id, scope=scope)
    assert got[0].trace == {"who": "august, corrected"} and got[0].created_at == august
    write_loss.reset()
