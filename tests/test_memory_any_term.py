"""``memory_any_term`` and ``min_score`` without a database: the shared query terms, the in-memory
store, and the statements the Postgres store sends when neither is used.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager

import pytest

from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.lexical import query_terms
from cogno_engram.types import HybridWeights, MemoryRecord, RetrievalQuery

SCOPE = "acme/p"
VEC = [1.0, 0.0]


def test_query_terms_keep_accents_and_drop_function_words():
    assert query_terms("Qual é o horário do Sábado? O horário!") == ["horário", "sábado"]
    assert query_terms("the user and a room 2") == ["user", "room", "2"]
    assert query_terms("de o a") == []


# ── the in-memory store ───────────────────────────────────────────────────

async def _store(*contents, **kw):
    store = InMemoryStore(**kw)
    for content in contents:
        await store.save_memory(MemoryRecord(SCOPE, "fact", content, embedding=[0.0, 1.0]))
    return store


async def _found(store, **kw):
    limits = {k: kw.pop(k) for k in ("min_score", "weights") if k in kw}
    return [m.content for m in await store.load_memories(SCOPE, query=RetrievalQuery(**kw), **limits)]


async def test_memory_any_term_scores_by_coverage_and_needs_one_match():
    contents = ("likes jazz", "plays guitar in Lisbon.", "plays guitar")
    query = {"text": "guitar lessons in Lisbon"}
    on = await _store(*contents, memory_any_term=True)
    # "Lisbon." is the word "lisbon", and a memory that shares no word is not an answer
    assert await _found(on, **query) == ["plays guitar in Lisbon.", "plays guitar"]
    off = await _store(*contents)
    assert len(await _found(off, **query)) == 3                       # unchanged: it ranks them all


async def test_memory_min_score_uses_the_fused_score():
    store = await _store("plays guitar in Lisbon", "plays guitar", memory_any_term=True)
    text = "guitar Lisbon"                                            # coverage 1 and 1/2, times 0.40
    assert len(await _found(store, text=text, min_score=0.2)) == 2
    assert await _found(store, text=text, min_score=0.3) == ["plays guitar in Lisbon"]
    assert await _found(store, embedding=[0.0, 1.0], min_score=0.61) == []
    # no text and no vector: a chronological list, which has no score to compare
    assert len(await store.load_memories(SCOPE, min_score=9.0)) == 2


# ── Postgres: what is sent when the options are off ───────────────────────

class _Cursor:
    rowcount = 0

    async def fetchall(self):
        return []


class _Recorder:
    def __init__(self):
        self.sent = []

    async def execute(self, sql, params=None):
        self.sent.append([sql, params])
        return _Cursor()


QUERIES = [
    None,
    RetrievalQuery(),
    RetrievalQuery(text="  "),
    RetrievalQuery(categories=["fact", "goal"]),
    RetrievalQuery(text="o usuário mora"),
    RetrievalQuery(text="o usuário mora", categories=["fact"]),
    RetrievalQuery(embedding=VEC),
    RetrievalQuery(embedding=VEC, categories=["fact"]),
    RetrievalQuery(text="o usuário mora", embedding=VEC),
    RetrievalQuery(text="o usuário mora", embedding=VEC, categories=["fact"]),
]

#: sha256 of every statement and its parameters, taken on the tree BEFORE the options existed.
#: Regenerate only when a default statement is changed on purpose.
BEFORE = "9cc476d4bb1f5f6deaa9b43585dcd3de9ec929c6fd8c7ff3a4974b357f695f09"


#: The same, for the one statement `adjust_feedback_score` sends.
FEEDBACK_BEFORE = "9480b23b7390efc9b58a579c11e102561ccb17234bec42c81eac9039f0bf46c9"


def _recording_store(monkeypatch, **options):
    pytest.importorskip("psycopg")
    from cogno_engram.adapters.postgres import PostgresStore

    recorder = _Recorder()

    @asynccontextmanager
    async def conn(self):
        yield recorder

    monkeypatch.setattr(PostgresStore, "_conn", conn)
    return PostgresStore(dsn="postgresql:///unused_test", **options), recorder


async def _statements(monkeypatch, **options):
    store, recorder = _recording_store(monkeypatch, **options)
    for query in QUERIES:
        await store.load_memories(SCOPE, query=query, limit=7)
        await store.load_memories(SCOPE, query=query, weights=HybridWeights(0.1, 0.7, 0.2))
    return recorder.sent


async def test_the_default_statements_are_the_historical_ones(monkeypatch):
    sent = await _statements(monkeypatch)
    assert len(sent) == 2 * len(QUERIES)
    assert hashlib.sha256(json.dumps(sent).encode()).hexdigest() == BEFORE


async def test_the_option_changes_only_the_statements_that_carry_text(monkeypatch):
    off, on = await _statements(monkeypatch), await _statements(monkeypatch, memory_any_term=True)
    changed = {i // 2 for i, (a, b) in enumerate(zip(off, on)) if a != b}
    assert changed == {i for i, q in enumerate(QUERIES) if q and q.text.strip()}


@pytest.mark.parametrize("any_term", [None, False, True])
async def test_feedback_still_reaches_only_the_memories_with_every_word(monkeypatch, any_term):
    """`adjust_feedback_score` WRITES to what it matches: any-term there would spread one reply's
    feedback over every memory that shares a word with it."""
    store, recorder = _recording_store(
        monkeypatch, **({} if any_term is None else {"memory_any_term": any_term}))
    await store.adjust_feedback_score(SCOPE, "o usuário mora", 1.5, limit=3)
    assert len(recorder.sent) == 1
    assert hashlib.sha256(json.dumps(recorder.sent).encode()).hexdigest() == FEEDBACK_BEFORE


def test_an_extra_configuration_is_validated_like_the_main_one():
    pytest.importorskip("psycopg")
    from cogno_engram.adapters.postgres import PostgresStore

    with pytest.raises(ValueError):
        PostgresStore(dsn="postgresql:///unused_test", memory_extra_ts_configs=("english'; --",))
