"""The searches that return their scores: the rows and the order of the ones that do not, plus the
numbers. In memory, and for Postgres the statement it sends and what it makes of a row (what the
database itself answers is ``test_scored_searches_postgres.py``).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram import (
    InMemoryGraph,
    InMemoryStore,
    RerankConfig,
    SupportsScoredNodes,
    SupportsScoredSearch,
    lexical,
    rerank,
    rerank_scores,
)
from cogno_engram.retrieval import Hit, Item, apply_rerank, decide, fuse, measure
from cogno_engram.types import (
    AUDIENCE_STAFF,
    GraphEdge,
    GraphNode,
    HybridWeights,
    MemoryRecord,
    RetrievalQuery,
)

SCOPE = "acme/p"
NOW = datetime(2026, 3, 9, tzinfo=timezone.utc)
WORDS = "lute drum harbour Verdania orchard the of plays keeps copper gate relógio amanhã".split()


async def _store(*rows, **options):
    store = InMemoryStore(**options)
    for n, (content, vector, likes) in enumerate(rows):
        await store.save_memory(MemoryRecord(SCOPE, "fact", content, embedding=vector, id=f"m{n}",
                                             feedback_score=likes, created_at=NOW - timedelta(days=n)))
    return store


ROWS = [("keeps a copper lute", [0.0, 1.0], 0.0), ("plays the lute", [1.0, 0.0], 2.0),
        ("copper pans", None, 0.0), ("a wooden drum", [0.0, 0.0], -1.0)]


# ── in memory ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("any_term", [False, True])
async def test_the_scored_search_is_the_search(any_term):
    rng = random.Random(5)

    def text(most):
        return " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, most)))

    def vector():
        return rng.choice((None, [0.0, 0.0], [1.0], [rng.random(), rng.random()]))

    for _ in range(150):
        store = await _store(*[(f"{text(6)} {n}", vector(), rng.choice((0.0, 4.0, -9.0)))
                               for n in range(rng.randint(0, 9))], memory_any_term=any_term)
        query = rng.choice((None, RetrievalQuery(text=text(3), embedding=vector()),
                            RetrievalQuery(text=text(2), categories=["fact"])))
        kw = {"query": query, "limit": rng.choice((50, 2, 0)), "min_score": rng.choice((None, 0.2)),
              "weights": rng.choice((None, HybridWeights(0.1, 0.8, 0.1)))}
        plain, scored = await store.load_memories(SCOPE, **kw), await store.load_memories_scored(SCOPE, **kw)
        assert [m.id for m in plain] == [s.row.id for s in scored] == [s.hit.id for s in scored]
        assert [s.hit.positions for s in scored] == [(n + 1,) for n in range(len(scored))]
        got = [s.hit.score for s in scored if s.hit.score is not None]
        assert got == sorted(got, reverse=True)
        assert kw["min_score"] is None or query is None or all(x >= 0.2 for x in got)


async def test_each_memory_carries_what_was_measured_about_it():
    store = await _store(*ROWS)
    query = RetrievalQuery(text="copper lute", embedding=[1.0, 0.0])
    hits = {s.row.content: s.hit for s in await store.load_memories_scored(SCOPE, query=query)}
    played, kept, pans, drum = (hits[c] for c in (
        "plays the lute", "keeps a copper lute", "copper pans", "a wooden drum"))
    assert (played.lexical, played.vector, played.coverage, played.feedback) == (0.5, 1.0, 0.5, 2.0)
    assert played.score == pytest.approx(0.6 + 0.4 * 0.5 + 0.05 * 2)
    assert (kept.lexical, kept.vector) == (1.0, 0.0)                    # compared, and unrelated
    assert (pans.lexical, pans.vector) == (0.5, None)                   # it has no vector to compare
    assert (drum.lexical, drum.vector, drum.source) == (0.0, None, "memory")   # nor a direction


@pytest.mark.parametrize("any_term", [False, True])
@pytest.mark.parametrize("query", [None, RetrievalQuery(), RetrievalQuery(categories=["fact"])],
                         ids=["none", "empty", "category"])
async def test_a_listing_by_date_has_no_score(query, any_term):
    store = await _store(*ROWS, memory_any_term=any_term)
    scored = await store.load_memories_scored(SCOPE, query=query)
    assert [s.row.id for s in scored] == ["m0", "m1", "m2", "m3"]
    assert {(s.hit.score, s.hit.lexical, s.hit.vector, s.hit.coverage) for s in scored} == {(None,) * 4}


async def test_the_word_score_is_the_one_of_the_option_that_ranked():
    """The two rules read the same question differently: punctuation, and a function word."""
    query = RetrievalQuery(text="the lute!")
    for any_term, words in ((False, 0.5), (True, 1.0)):
        store = await _store(("the lute", None, 0.0), memory_any_term=any_term)
        (found,) = await store.load_memories_scored(SCOPE, query=query)
        assert found.hit.lexical == words
        assert found.hit.score == pytest.approx(0.4 * words)            # and it is the one in the score


@pytest.mark.parametrize("cls", ["InMemoryStore", "PostgresStore"])
def test_the_two_searches_take_the_same_arguments_with_the_same_defaults(cls):
    from cogno_engram.adapters import in_memory

    kind = in_memory.InMemoryStore if cls == "InMemoryStore" else getattr(
        pytest.importorskip("cogno_engram.adapters.postgres"), cls)
    plain, scored = (inspect.signature(f).parameters for f in (kind.load_memories, kind.load_memories_scored))
    assert {n: (p.default, p.kind) for n, p in plain.items()} == {
        n: (p.default, p.kind) for n, p in scored.items()}


@pytest.mark.parametrize("cls", ["InMemoryGraph", "PostgresKnowledgeGraph"])
def test_the_two_node_searches_take_the_same_arguments_with_the_same_defaults(cls):
    from cogno_engram.adapters import in_memory

    kind = in_memory.InMemoryGraph if cls == "InMemoryGraph" else getattr(
        pytest.importorskip("cogno_engram.adapters.postgres"), cls)
    plain, scored = (inspect.signature(f).parameters
                     for f in (kind.find_nodes_by_embedding, kind.find_nodes_scored))
    assert {n: (p.default, p.kind) for n, p in plain.items()} == {
        n: (p.default, p.kind) for n, p in scored.items()}


async def test_a_question_with_no_word_to_look_for_has_no_word_score():
    store = await _store(*ROWS, memory_any_term=True)
    query = RetrievalQuery(text="of the", embedding=[1.0, 0.0])
    scored = await store.load_memories_scored(SCOPE, query=query)
    assert len(scored) == 4 and {s.hit.lexical for s in scored} == {None}
    assert scored[0].hit.score == pytest.approx(0.6 + 0.05 * 2)         # what the vector and likes gave
    blank = await (await _store(*ROWS)).load_memories_scored(SCOPE, query=RetrievalQuery(text="  "))
    assert {(s.hit.lexical, s.hit.score) for s in blank} == {(None, None)}
    # a caller that leaves the text out altogether is served as it is by the search with no scores
    query = RetrievalQuery(text=None, embedding=[1.0, 0.0])
    store = await _store(*ROWS)
    scored = await store.load_memories_scored(SCOPE, query=query)
    assert [s.row for s in scored] == await store.load_memories(SCOPE, query=query)
    assert {s.hit.lexical for s in scored} == {None}


async def test_two_wordings_of_one_question_are_one_list():
    """What was stored in one language and asked in another is found by the wording that fits it."""
    store = await _store(*ROWS)
    asked = [await store.load_memories_scored(SCOPE, query=RetrievalQuery(text=t))
             for t in ("alaúde de cobre", "copper lute")]
    rows = {s.hit.key: s.row for found in asked for s in found}
    found = decide(fuse([[s.hit for s in one] for one in asked]), floor=0.35)
    assert [rows[h.key].content for h in found.shown] == ["keeps a copper lute"]
    assert found.shown[0].score == pytest.approx(0.4)


async def test_the_reranker_gets_the_score_and_gives_back_its_own():
    store = await _store(*ROWS)
    found = await store.load_memories_scored(
        SCOPE, query=RetrievalQuery(text="copper lute", embedding=[1.0, 0.0]))
    rows, base = [s.row for s in found], [s.hit.score for s in found]
    scores = rerank_scores(rows, now=NOW, base_scores=base)
    assert scores[0] == pytest.approx(0.6 * base[0] + 0.25 * 0.5 ** (1 / 7) + 0.15 * 0.95)
    hits = apply_rerank([s.hit for s in found], scores)
    assert [h.id for h in hits] == [m.id for m in rerank(rows, now=NOW, base_scores=base)]
    assert [h.rerank for h in hits] == sorted(scores, reverse=True)
    # a list with no score falls back to the place, as it did with no scores at all
    assert rerank_scores(rows, now=NOW, base_scores=[None] * 4) == rerank_scores(rows, now=NOW)
    assert rerank_scores(rows, now=NOW, base_scores=[]) == rerank_scores(rows, now=NOW)
    # one that is only shorter measured what it holds, and nothing of the rest
    assert rerank_scores(rows, now=NOW, base_scores=base[:1]) == [scores[0], None, None, None]
    assert rerank_scores([]) == []


def test_with_no_score_the_place_is_the_base_and_it_ends_at_zero():
    rows = [MemoryRecord(SCOPE, "fact", f"n{i}", created_at=NOW) for i in range(23)]
    only_place = RerankConfig(w_sim=1.0, w_recency=0.0, w_category=0.0)
    got = rerank_scores(rows, now=NOW, config=only_place)
    assert (got[0], got[1], got[19], got[20:]) == (1.0, 0.95, pytest.approx(0.05), [0.0] * 3)
    assert rerank_scores(rows[:1], now=NOW) == pytest.approx([0.6 + 0.25 + 0.15 * 0.95])


def test_what_was_not_measured_has_no_rerank_number_and_goes_last():
    """The place in the list is not a measurement: it would put the third one first."""
    rows = [MemoryRecord(SCOPE, "fact", c, id=c, created_at=NOW) for c in ("near", "far", "unmeasured")]
    scores = rerank_scores(rows, now=NOW, base_scores=[0.6, 0.36, None])
    assert scores == [pytest.approx(0.6 * 0.6 + 0.3925), pytest.approx(0.6 * 0.36 + 0.3925), None]
    for order in ([0, 1, 2], [2, 0, 1], [0, 2, 1]):
        base = [(0.6, 0.36, None)[n] for n in order]
        found = rerank([rows[n] for n in order], now=NOW, base_scores=base)
        assert [m.id for m in found] == ["near", "far", "unmeasured"]
    # an entry past the end of a shorter list was not measured either, whatever the list says
    assert rerank_scores(rows, now=NOW, base_scores=[0.6, None]) == [scores[0], None, None]
    assert rerank_scores(rows, now=NOW, base_scores=[0.6, 0.36]) == scores


def test_two_scores_for_three_memories_leave_the_third_one_last():
    rows = [MemoryRecord(SCOPE, "fact", c, id=c, created_at=NOW) for c in ("far", "near", "unmeasured")]
    found = rerank(rows, now=NOW, base_scores=[0.1, 0.2])
    assert [m.id for m in found] == ["near", "far", "unmeasured"]


def test_no_entry_past_the_end_of_a_shorter_list_outranks_a_measured_one():
    rng = random.Random(17)
    for _ in range(2000):
        size = rng.randint(2, 12)
        base = [rng.uniform(-1, 1) for _ in range(rng.randint(1, size - 1))]
        rows = [MemoryRecord(SCOPE, rng.choice(("fact", "preference", "sentiment", "x")), "c", id=str(n),
                             created_at=rng.choice((None, NOW - timedelta(days=rng.randint(0, 40)))))
                for n in range(size)]
        found = [int(m.id) for m in rerank(rows, now=NOW, base_scores=base, top_k=size)]
        assert set(found[:len(base)]) == set(range(len(base)))
        assert found[len(base):] == list(range(len(base), size))


def test_nothing_unmeasured_ever_outranks_what_was_measured():
    rng = random.Random(11)
    absent = (None, math.nan, math.inf, -math.inf)
    mixed = 0
    for _ in range(2000):
        base = [rng.choice((rng.random(), rng.uniform(-1, 1), 0.0, *absent)) for _ in range(rng.randint(1, 12))]
        rows = [MemoryRecord(SCOPE, rng.choice(("fact", "preference", "sentiment", "x")), "c", id=str(n),
                             created_at=rng.choice((None, NOW - timedelta(days=rng.randint(0, 40)))))
                for n in range(len(base))]
        scores = rerank_scores(rows, now=NOW, base_scores=base)
        found = [int(m.id) for m in rerank(rows, now=NOW, base_scores=base, top_k=len(rows))]
        measured = {n for n, b in enumerate(base) if b is not None and math.isfinite(b)}
        if not measured:                            # nothing to compare with: the place, as with no scores
            assert scores == rerank_scores(rows, now=NOW)
            assert found == [int(m.id) for m in rerank(rows, now=NOW, top_k=len(rows))]
            continue
        mixed += len(measured) < len(base)
        assert {n for n, score in enumerate(scores) if score is not None} == measured
        assert set(found[:len(measured)]) == measured
        assert found[len(measured):] == [n for n in range(len(base)) if n not in measured]
        hits = [Hit(id=m.id, source="memory", score=b) for m, b in zip(rows, base)]
        assert [int(h.id) for h in apply_rerank(hits, scores)] == found
    assert mixed > 1000


async def test_a_scored_search_needs_a_scope():
    with pytest.raises(ValueError):
        await InMemoryStore().load_memories_scored(" ")
    with pytest.raises(ValueError):
        await InMemoryGraph().find_nodes_scored("", [1.0], audience=AUDIENCE_STAFF)


async def test_the_nodes_and_how_near_each_one_was():
    graph = InMemoryGraph()
    for label, vector in (("Harbour", [0.6, 0.8]), ("Orchard", [1.0, 0.0]), ("Mill", None),
                          ("Gate", [0.0, 0.0]), ("Pier", [-1.0, 0.0])):
        await graph.upsert_node(GraphNode("acme", label, "PLACE", embedding=vector))
    await graph.upsert_edge(GraphEdge("acme", "Harbour", "Pier", "NEAR", audience="identity:x"))
    for kw in ({"audience": AUDIENCE_STAFF}, {"audience": AUDIENCE_STAFF, "limit": 2},
               {"audience": "identity:x"}, {"audience": "identity:y"},
               {"audience": AUDIENCE_STAFF, "related_only": True}):
        plain = await graph.find_nodes_by_embedding("acme", [1.0, 0.0], **kw)
        scored = await graph.find_nodes_scored("acme", [1.0, 0.0], **kw)
        assert [n.label for n in plain] == [s.row.label for s in scored]
    everything = await graph.find_nodes_scored("acme", [1.0, 0.0], audience=AUDIENCE_STAFF)
    assert [(s.row.label, s.hit.vector, s.hit.score) for s in everything] == [
        ("Orchard", 1.0, 1.0), ("Harbour", 0.6, 0.6), ("Gate", None, None), ("Pier", -1.0, -1.0)]
    first = everything[0]
    assert (first.hit.id, first.hit.source, first.hit.positions, first.hit.lexical) == (
        str(first.row.id), "graph", (1,), None)
    assert not await graph.find_nodes_scored("other", [1.0, 0.0], audience=AUDIENCE_STAFF)


def test_the_scored_searches_are_a_capability_of_their_own():
    """A store written before them still is a ``MemoryStore``."""
    from cogno_engram import KnowledgeGraph, MemoryStore

    assert isinstance(InMemoryStore(), SupportsScoredSearch)
    assert isinstance(InMemoryGraph(), SupportsScoredNodes)
    assert not hasattr(MemoryStore, "load_memories_scored")
    assert not hasattr(MemoryStore, "adjust_feedback_by_codes")
    assert not hasattr(KnowledgeGraph, "find_nodes_scored")


NOT_YET = ("not safe to expose to readers of mixed audiences until it takes an ``audiences`` filter "
           "applied in the WHERE before the LIMIT")


@pytest.mark.parametrize("cls", ["SupportsScoredNodes", "InMemoryGraph", "PostgresKnowledgeGraph"])
def test_the_scored_node_search_says_what_it_is_not_ready_for(cls):
    """The day it takes that filter, the warning goes with it."""
    import cogno_engram

    kind = getattr(cogno_engram, cls, None) or getattr(
        pytest.importorskip("cogno_engram.adapters.postgres"), cls)
    said = kind if cls == "SupportsScoredNodes" else kind.find_nodes_scored
    assert NOT_YET in " ".join(inspect.getdoc(said).split())
    assert "audiences" not in inspect.signature(kind.find_nodes_scored).parameters
    assert not hasattr(cogno_engram, "find_nodes_scored")


# ── Postgres: what is sent, and what is made of a row ────────────────────────────────

class _Cursor:
    rowcount = 0

    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return self._rows


class _Database:
    """Answers every statement with ``rows`` and keeps what was sent."""

    def __init__(self, rows=()):
        self.sent, self.rows = [], list(rows)

    async def execute(self, sql, params=None):
        self.sent.append((sql, params))
        return _Cursor(self.rows)

    @asynccontextmanager
    async def transaction(self):
        yield


def _postgres(monkeypatch, cls, rows=(), **options):
    postgres = pytest.importorskip("cogno_engram.adapters.postgres")
    database, kind = _Database(rows), getattr(postgres, cls)

    @asynccontextmanager
    async def conn(self):
        yield database

    monkeypatch.setattr(kind, "_conn", conn)
    return kind(dsn="postgresql:///unused_test", **options), database


VEC = [1.0, 0.0]
QUERIES = [None, RetrievalQuery(text=" "), RetrievalQuery(categories=["fact"]),
           RetrievalQuery(text="copper lute"), RetrievalQuery(text="copper lute", categories=["fact"]),
           RetrievalQuery(embedding=VEC), RetrievalQuery(embedding=VEC, categories=["fact"]),
           RetrievalQuery(text="copper lute", embedding=VEC),
           RetrievalQuery(text="copper lute", embedding=VEC, categories=["fact"])]
#: What a scored statement selects beyond the plain one.
_ADDED = re.compile(r", (?:\(1\.0 - \([mn]?\.?embedding <=> %(?:\(embedding\))?s::vector\)\)|NULL) AS vector_score"
                    r"|, (?:CASE WHEN .*? END|NULL) AS lexical_score")


@pytest.mark.parametrize("min_score", [None, 0.3])
@pytest.mark.parametrize("any_term", [False, True])
async def test_the_scored_statement_is_the_plain_one_that_also_selects_the_signals(
        monkeypatch, any_term, min_score):
    """The rows, the order and the limit are decided by the same text, so they are the same rows."""
    store, database = _postgres(monkeypatch, "PostgresStore", memory_any_term=any_term)
    for query in QUERIES:
        database.sent.clear()
        kw = {"query": query, "limit": 7, "min_score": min_score}
        await store.load_memories(SCOPE, **kw)
        await store.load_memories_scored(SCOPE, **kw)
        (plain, before), (scored, after) = database.sent
        assert _ADDED.sub("", scored) == plain
        has_text = bool(query and query.text.strip())
        has_vector = bool(query and query.embedding)
        if not has_text and not has_vector:
            assert scored == plain and after == before
            continue
        # NULL is "not measured": never a 0 the statement made up
        assert ("AS vector_score" in scored and "NULL AS vector_score" not in scored) == has_vector
        assert ("END AS lexical_score" in scored) == has_text
        if isinstance(before, dict):
            assert after == before                                     # named: the same parameters
        else:
            assert scored.count("%s") == len(after) == len(before) + has_vector + 2 * has_text


async def test_a_row_of_the_database_becomes_a_hit(monkeypatch):
    row = {"id": "5e1f", "scope": SCOPE, "category": "fact", "content": "keeps a copper lute",
           "confidence": 1.0, "feedback_score": 2.0, "first_heard_by": "", "created_at": NOW}
    rows = [{**row, "vector_score": 0.5, "lexical_score": 0.25, "score": 0.77},
            {**row, "vector_score": 0.5, "lexical_score": None},
            {**row, "vector_score": float("nan"), "lexical_score": None}]
    store, _ = _postgres(monkeypatch, "PostgresStore", rows)
    query = RetrievalQuery(text="copper gates", embedding=VEC)
    scored = await store.load_memories_scored(SCOPE, query=query)
    assert [s.row for s in scored] == await store.load_memories(SCOPE, query=query)
    first, second, third = (s.hit for s in scored)
    assert (first.id, first.lexical, first.vector, first.score, first.coverage, first.feedback) == (
        "5e1f", 0.25, 0.5, 0.77, 0.5, 2.0)
    assert (second.lexical, second.score, second.positions) == (None, pytest.approx(0.4), (2,))
    assert (third.vector, third.score) == (None, None)


@pytest.mark.parametrize("weights", [None, HybridWeights(0.2, 0.7, 0.1)], ids=["default", "own"])
@pytest.mark.parametrize("vector", [[0.0, 0.0], [math.nan, 1.0]], ids=["zeros", "nan"])
async def test_a_vector_that_measures_nothing_leaves_the_words_to_score_in_both_stores(
        monkeypatch, vector, weights):
    """The database answers NaN for a vector of zeros, and for the whole sum it is in. The words were
    measured, and a floor must not cut in one store what it shows in the other."""
    row = {"id": "m0", "scope": SCOPE, "category": "fact", "content": "keeps a copper lute",
           "confidence": 1.0, "feedback_score": 1.0, "first_heard_by": "", "created_at": NOW}
    database, _ = _postgres(monkeypatch, "PostgresStore", [
        {**row, "vector_score": math.nan, "lexical_score": 1.0, "score": math.nan}])
    memory = await _store(("keeps a copper lute", vector, 1.0))
    query = RetrievalQuery(text="copper lute", embedding=VEC)
    w = weights or HybridWeights()
    for store in (memory, database):
        (found,) = await store.load_memories_scored(SCOPE, query=query, weights=weights)
        assert found.hit == Hit(id="m0", source="memory", lexical=1.0, coverage=1.0, positions=(1,),
                                score=w.lexical + w.feedback, feedback=1.0)
        assert decide([found.hit], floor=0.4).shown == (found.hit,)


@pytest.mark.parametrize("any_term", [False, True])
async def test_the_question_is_read_once_however_many_rows_there_are(monkeypatch, any_term):
    """A long question over many rows holds the event loop for as long as it takes to read it again
    for each of them."""
    question, read = "copper lute of Verdania", []
    row = {"id": "5e1f", "scope": SCOPE, "category": "fact", "content": "a copper gate",
           "confidence": 1.0, "feedback_score": 0.0, "first_heard_by": "", "created_at": NOW,
           "vector_score": 0.5, "lexical_score": 0.5, "score": 0.5}
    for name in ("tokens", "words"):
        def counted(text, name=name, real=getattr(lexical, name)):
            read.append((name, text))
            return real(text)
        monkeypatch.setattr(lexical, name, counted)
    query, times = RetrievalQuery(text=question, embedding=VEC), []
    for rows in (1, 50):
        memory = await _store(*[(f"a copper gate {n}", VEC, 0.0) for n in range(rows)],
                              memory_any_term=any_term)
        database, _ = _postgres(monkeypatch, "PostgresStore", [row] * rows, memory_any_term=any_term)
        for store in (memory, database):
            read.clear()
            assert len(await store.load_memories_scored(SCOPE, query=query)) == rows
            assert read.count(("tokens", question)) == 1
            times.append(read.count(("words", question)))
        read.clear()
        assert len(measure([Item(id=str(n), text="a copper gate") for n in range(rows)],
                           question=question)) == rows
        assert read.count(("tokens", question)) == 1
    assert times[:2] == times[2:]                       # nor does the any-term reading grow with them


async def test_the_node_statement_is_the_plain_one_that_also_selects_the_similarity(monkeypatch):
    node = {"id": 4, "scope": "acme", "label": "Orchard", "node_type": "PLACE", "attributes": {}}
    graph, database = _postgres(monkeypatch, "PostgresKnowledgeGraph", [{**node, "vector_score": 0.75}])
    for related in (False, True):
        database.sent.clear()
        kw = {"audience": "identity:x", "limit": 3, "related_only": related}
        plain = await graph.find_nodes_by_embedding("acme", VEC, **kw)
        scored = await graph.find_nodes_scored("acme", VEC, **kw)
        (_, (sql, params), _, (more, more_params)) = database.sent
        assert _ADDED.sub("", more) == sql != more
        assert more_params == ("[1.0,0.0]", *params) and more.count("%s") == len(more_params)
        assert [s.row for s in scored] == plain
        assert scored[0].hit == Hit(id="4", source="graph", vector=0.75, score=0.75, positions=(1,))


#: sha256 of every statement (and its parameters) that the searches with no scores send, over
#: ``QUERIES`` and both options, and that the node search sends. Taken on the tree BEFORE the scores
#: existed; regenerate only when one of those statements is changed on purpose. The default ones are
#: pinned in ``test_memory_any_term.py`` too.
MEMORIES_BEFORE = "7d14ec8d0b3fc054d91bf0061f49a5b4cf99373c85458c5770736ed08d9cf9e0"
NODES_BEFORE = "5ca0b33982f17bdef017b0d8ce3023c75757f4a8de8415363b283f11a5422d01"


def _digest(sent):
    return hashlib.sha256(json.dumps(sent).encode()).hexdigest()


async def test_the_searches_with_no_scores_send_what_they_always_sent(monkeypatch):
    sent = []
    for any_term in (False, True):
        store, database = _postgres(monkeypatch, "PostgresStore", memory_any_term=any_term)
        for query in QUERIES:
            for kw in ({}, {"min_score": 0.3}, {"min_score": 0.0, "weights": HybridWeights(0.1, 0.7, 0.2)}):
                await store.load_memories(SCOPE, query=query, limit=7, **kw)
        sent += database.sent
    assert len(sent) == 2 * 3 * len(QUERIES) and _digest(sent) == MEMORIES_BEFORE
    graph, database = _postgres(monkeypatch, "PostgresKnowledgeGraph")
    for audience in (AUDIENCE_STAFF, "identity:x"):
        for related in (False, True):
            await graph.find_nodes_by_embedding("acme", VEC, audience=audience, limit=3,
                                                related_only=related)
    assert len(database.sent) == 8 and _digest(database.sent) == NODES_BEFORE
