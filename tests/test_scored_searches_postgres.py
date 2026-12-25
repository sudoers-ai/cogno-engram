"""The scored searches and the feedback by code against a real Postgres.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so the database name
must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

from uuid import UUID, uuid5

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.postgres import (                                   # noqa: E402
    PostgresKnowledgeGraph,
    PostgresStore,
    ensure_schema,
)
from cogno_engram.retrieval import (                                           # noqa: E402
    FeedbackOutcome,
    decide,
    result_code,
    search_record,
    weighted,
)
from cogno_engram.types import (                                               # noqa: E402
    AUDIENCE_STAFF,
    GraphEdge,
    GraphNode,
    HybridWeights,
    MemoryRecord,
    RetrievalQuery,
)

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
ANA, BIA = "acme/ana", "acme/bia"


def _vec(*head):
    return [*head, *([0.0] * (8 - len(head)))]


def _id(name):
    return str(uuid5(UUID(int=0), name))


@pytest.fixture(params=[False, True], ids=["plain", "partitioned"])
async def pg(request):
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8, partition_by_scope=request.param, partitions=2)
    await conn.close()
    return request.param


MEMORIES = [("o usuário toca bem o alaúde de cobre", _vec(0.8, 0.6)),
            ("o usuário, alaúde e canto", _vec(0.6, 0.8)),
            ("jazz no porto", _vec(1.0)), ("The user studies the lute", _vec(0.0, 1.0)),
            ("um tambor", None)]


async def _fill(store, scope=ANA):
    for n, (content, vector) in enumerate(MEMORIES):
        await store.save_memory(MemoryRecord(scope, "fact", content, embedding=vector,
                                             id=_id(f"{scope}-{n}")))
    await store.adjust_feedback_score(scope, "jazz", -3.0)


@pytest.mark.parametrize("min_score", [None, 0.001])
@pytest.mark.parametrize("any_term", [False, True])
@pytest.mark.parametrize("query", [
    None, RetrievalQuery(categories=["fact"]), RetrievalQuery(text="alaúde usuário"),
    RetrievalQuery(embedding=_vec(1.0, 0.1)),
    RetrievalQuery(text="alaúde usuário", embedding=_vec(1.0, 0.1), categories=["fact"]),
], ids=["none", "category", "words", "meaning", "both"])
async def test_the_scored_search_brings_the_same_rows_in_the_same_order(pg, query, any_term, min_score):
    store = PostgresStore(dsn=DSN, memory_any_term=any_term)
    await _fill(store)
    kw = {"query": query, "min_score": min_score, "limit": 4}
    plain, scored = await store.load_memories(ANA, **kw), await store.load_memories_scored(ANA, **kw)
    assert plain and [m.id for m in plain] == [s.row.id for s in scored]
    assert [s.row for s in scored] == plain
    listing = query is None or not (query.text or query.embedding)
    for place, (memory, hit) in enumerate(((s.row, s.hit) for s in scored), start=1):
        assert (hit.id, hit.positions, hit.feedback) == (memory.id, (place,), memory.feedback_score)
        assert (hit.vector is None) == (listing or not query.embedding)
        assert (hit.lexical is None) == (listing or not query.text)
        assert hit.score == (None if listing else pytest.approx(
            weighted(hit.lexical, hit.vector, hit.feedback), abs=1e-6))
        assert listing or min_score is None or hit.score >= min_score


async def test_the_signals_are_the_ones_the_database_ranked_by(pg):
    store = PostgresStore(dsn=DSN)
    await _fill(store)
    only_meaning = HybridWeights(vector=1.0, lexical=0.0, feedback=0.0)
    query = RetrievalQuery(text="alaúde usuário", embedding=_vec(1.0))
    found = await store.load_memories_scored(ANA, query=query, weights=only_meaning)
    assert [s.row.content for s in found][:3] == [MEMORIES[2][0], MEMORIES[0][0], MEMORIES[1][0]]
    assert [s.hit.vector for s in found] == pytest.approx([1.0, 0.8, 0.6, 0.0], abs=1e-6)
    words = {s.row.content: s.hit.lexical for s in found}
    assert words[MEMORIES[2][0]] == 0.0 < words[MEMORIES[0][0]]          # measured, and none there


@pytest.mark.parametrize("any_term", [False, True])
async def test_a_question_of_function_words_has_no_word_score(pg, any_term):
    store = PostgresStore(dsn=DSN, memory_any_term=any_term)
    await _fill(store)
    for min_score in (None, -9.0):
        found = await store.load_memories_scored(
            ANA, query=RetrievalQuery(text="de o a", embedding=_vec(1.0)), min_score=min_score)
        assert len(found) == 4 and {s.hit.lexical for s in found} == {None}
        assert all(s.hit.vector is not None and s.hit.score is not None for s in found)


async def test_a_vector_that_points_nowhere_is_not_a_measurement(pg):
    store = PostgresStore(dsn=DSN)
    await store.save_memory(MemoryRecord(ANA, "fact", "um tambor", embedding=_vec(0.0)))
    (found,) = await store.load_memories_scored(ANA, query=RetrievalQuery(embedding=_vec(1.0)))
    assert (found.hit.vector, found.hit.score) == (None, None)


async def test_the_nodes_and_how_near_each_one_was(pg):
    graph = PostgresKnowledgeGraph(dsn=DSN)
    for label, vector in (("Pier", _vec(0.6, 0.8)), ("Orchard", _vec(1.0)), ("Mill", None),
                          ("Gate", _vec(0.0, 1.0))):
        await graph.upsert_node(GraphNode("acme", label, "PLACE", embedding=vector))
    await graph.upsert_edge(GraphEdge("acme", "Pier", "Gate", "NEAR", audience="identity:x"))
    for kw in ({"audience": AUDIENCE_STAFF}, {"audience": AUDIENCE_STAFF, "limit": 2},
               {"audience": "identity:x"}, {"audience": "identity:y"},
               {"audience": AUDIENCE_STAFF, "related_only": True}):
        plain = await graph.find_nodes_by_embedding("acme", _vec(1.0), **kw)
        scored = await graph.find_nodes_scored("acme", _vec(1.0), **kw)
        assert [s.row for s in scored] == plain
    every = await graph.find_nodes_scored("acme", _vec(1.0), audience=AUDIENCE_STAFF)
    assert [s.row.label for s in every] == ["Orchard", "Pier", "Gate"]
    assert [s.hit.score for s in every] == pytest.approx([1.0, 0.6, 0.0], abs=1e-6)
    assert [s.hit.id for s in every] == [str(s.row.id) for s in every]


async def _likes(store, scope):
    return {m.id: m.feedback_score for m in await store.scan_memories(scope) if m.feedback_score}


def _record(found, scope, session="session-1"):
    return search_record(decide([s.hit for s in found], floor=None, limit=1), tool="recall",
                         tools={"recall"}, scope=scope, session_id=session)


async def test_a_like_reaches_the_shown_row_of_its_own_scope(pg):
    """In a partitioned table the key is ``(id, scope)``, so two scopes can hold the SAME id: the code
    is then the same too, and the scope is what tells them apart."""
    store = PostgresStore(dsn=DSN)
    shared = _id("shared")
    scopes = (ANA, BIA) if pg else (ANA,)
    for scope in scopes:
        await store.save_memory(MemoryRecord(scope, "fact", "toca alaúde", id=shared))
        await store.save_memory(MemoryRecord(scope, "fact", "um tambor", id=_id(f"{scope}-other")))
    query = RetrievalQuery(text="alaúde")
    record = _record(await store.load_memories_scored(ANA, query=query), ANA)
    code = result_code(shared)                          # and the database computes the same one
    kw = {"session_id": "session-1", "shown": [record]}
    out = await store.adjust_feedback_by_codes(ANA, [code, result_code(_id(f"{ANA}-other"))], 1.5, **kw)
    assert out == FeedbackOutcome(adjusted=1, refused=1)
    assert await _likes(store, ANA) == {shared: 1.5} and await _likes(store, BIA) == {}
    assert await store.adjust_feedback_by_codes(BIA, [code], 9.0, **kw) == FeedbackOutcome(refused=1)
    if pg:
        theirs = _record(await store.load_memories_scored(BIA, query=query), BIA)
        out = await store.adjust_feedback_by_codes(BIA, [code], -40.0, session_id="session-1",
                                                   shown=[record, theirs])
        assert out == FeedbackOutcome(adjusted=1)
        assert await _likes(store, BIA) == {shared: -10.0}
    assert await _likes(store, ANA) == {shared: 1.5}
    await store.purge_scope(ANA)
    assert await store.adjust_feedback_by_codes(ANA, [code], 1.0, **kw) == FeedbackOutcome(missing=1)
