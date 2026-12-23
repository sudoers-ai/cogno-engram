"""``memory_any_term`` and ``min_score`` against a real Postgres, and the in-memory store beside it.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so the database
name must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.in_memory import InMemoryStore                      # noqa: E402
from cogno_engram.adapters.postgres import PostgresStore, ensure_schema        # noqa: E402
from cogno_engram.types import HybridWeights, MemoryRecord, RetrievalQuery     # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
SCOPE = "acme/p"


def _vec(*head):
    return [*head, *([0.0] * (8 - len(head)))]


@pytest.fixture
async def pg():
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8)
    await conn.close()
    return DSN


async def _fill(store, *contents, scope=SCOPE):
    for content in contents:
        text, vector = content if isinstance(content, tuple) else (content, None)
        await store.save_memory(MemoryRecord(scope, "fact", text, embedding=vector))


async def _found(store, *, weights=None, min_score=None, **query):
    return [m.content for m in await store.load_memories(
        SCOPE, query=RetrievalQuery(**query), weights=weights, min_score=min_score)]


async def test_two_of_three_words_are_found_only_with_the_option(pg):
    off, on = PostgresStore(dsn=pg), PostgresStore(dsn=pg, memory_any_term=True)
    await _fill(off, "o usuário toca violão em Lisboa", "o usuário gosta de jazz")
    await _fill(off, "violão de outra pessoa em Lisboa", scope="other/p")
    query = {"text": "aulas de violão em Lisboa"}
    assert await _found(off, **query) == []
    assert await _found(on, **query) == ["o usuário toca violão em Lisboa"]


async def test_english_memories_answer_an_english_question(pg):
    off, on = PostgresStore(dsn=pg), PostgresStore(dsn=pg, memory_any_term=True)
    await _fill(off, "The user studies the guitar", "The user lives in Lisbon",
                "Usuário estudou piano")
    query = {"text": "What is the user studying?"}
    assert await _found(off, **query) == []
    # "studying" and "studies" share an ENGLISH stem; "the" and "is" find nothing by themselves
    assert await _found(on, **query) == ["The user studies the guitar", "The user lives in Lisbon"]
    assert await _found(on, text="what is the") == []
    # the configured language keeps its own stems beside it
    assert await _found(on, text="estudar piano") == ["Usuário estudou piano"]
    only = PostgresStore(dsn=pg, memory_any_term=True, memory_extra_ts_configs=("simple",))
    assert await _found(only, text="Lisbon studying") == ["The user lives in Lisbon"]


@pytest.mark.parametrize("extra", [("english",), ("simple",)])
async def test_function_words_match_nothing_and_one_content_word_only_its_memories(pg, extra):
    """`simple` has no stopwords of its own: there it is `lexical.STOPWORDS` that drops them."""
    store = PostgresStore(dsn=pg, memory_any_term=True, memory_extra_ts_configs=extra)
    await _fill(store, "the user is going to Lisbon", "the plan is to learn guitar",
                "this is for the user")
    assert await _found(store, text="what is the, and to for") == []
    assert await _found(store, text="is the guitar for the") == ["the plan is to learn guitar"]


async def test_the_word_score_never_passes_one(pg):
    store = PostgresStore(dsn=pg, memory_any_term=True)
    await _fill(store, "guitar guitar guitar Lisbon guitar Lisbon")
    only_words = HybridWeights(vector=0.0, lexical=1.0, feedback=0.0)
    query = {"text": "guitar guitar Lisbon", "weights": only_words}
    assert len(await _found(store, min_score=1.0, **query)) == 1
    assert await _found(store, min_score=1.0001, **query) == []


async def test_hybrid_fuses_the_coverage_with_the_vector(pg):
    on = PostgresStore(dsn=pg, memory_any_term=True)
    await _fill(on, ("jazz", _vec(1.0)), ("guitar in Lisbon", _vec(0.8, 0.6)), "guitar, no vector")
    query = {"text": "guitar Lisbon", "embedding": _vec(1.0)}
    # 0.6*0.8 + 0.4*1 = 0.88 against 0.6*1 + 0 = 0.60
    assert await _found(on, **query) == ["guitar in Lisbon", "jazz"]
    assert await _found(on, min_score=0.61, **query) == ["guitar in Lisbon"]
    assert await _found(on, text="the of", embedding=_vec(1.0)) == ["jazz", "guitar in Lisbon"]


@pytest.mark.parametrize("query", [
    {"text": "usuário mora"}, {"embedding": _vec(1.0)},
    {"text": "usuário mora", "embedding": _vec(1.0)}])
async def test_a_floor_without_the_option_keeps_the_historical_order(pg, query):
    store = PostgresStore(dsn=pg)
    await _fill(store, ("o usuário mora em Lisboa", _vec(0.8, 0.6)),
                ("o usuário mora longe; o usuário mora só", _vec(0.6, 0.8)),
                ("jazz", _vec(1.0)))
    await store.adjust_feedback_score(SCOPE, "jazz", delta=-3.0)
    plain = await _found(store, **query)
    assert plain and await _found(store, min_score=-100.0, **query) == plain
    assert await _found(store, min_score=100.0, **query) == []


async def test_both_stores_return_the_same_lists(pg):
    memories = [("guitar lessons in Lisbon", _vec(0.6, 0.8)), ("guitar, sold.", _vec(1.0)),
                ("jazz in Lisbon", _vec(0.8, 0.6)), ("piano", _vec(0.0, 1.0))]
    stores = [PostgresStore(dsn=pg, memory_any_term=True), InMemoryStore(memory_any_term=True)]
    for store in stores:
        await _fill(store, *memories)
        await store.adjust_feedback_score(SCOPE, "jazz", delta=1.0)
    for text in ("", "guitar lessons Lisbon", "the Lisbon guitar", "drums", "the"):
        for embedding in (None, _vec(1.0)):
            for floor in (None, 0.0, 0.3, 0.7):
                for weights in (None, HybridWeights(0.2, 0.7, 0.05)):
                    found = [await _found(s, text=text, embedding=embedding, min_score=floor,
                                          weights=weights) for s in stores]
                    if not text and embedding:
                        found = [sorted(f) for f in found]    # Postgres weighs feedback differently
                    assert found[0] == found[1], (text, embedding, floor, weights)
