"""A like or a dislike reaches what the person SAW: the memories a search record of this scope and this
session says were shown, addressed by their code.

``adjust_feedback_score`` finds memories again by the words of a text, so it moves memories nobody
showed and misses the ones that were. This is the other way in, and here is what it refuses.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest

from cogno_engram import InMemoryStore
from cogno_engram.retrieval import (
    FeedbackOutcome,
    Hit,
    decide,
    feedback_step,
    feedback_targets,
    result_code,
    search_record,
    shown_codes,
)
from cogno_engram.types import MemoryRecord, RetrievalQuery

ANA, BIA = "acme/ana", "acme/bia"          # two people of one company
OTHER = "globex/ana"                       # and one of another
SESSION = "session-1"


async def _store():
    """The same three ids in every scope: a code names a row, and here three rows answer to it."""
    store = InMemoryStore()
    for scope in (ANA, BIA, OTHER):
        for n, content in enumerate(("keeps a copper lute", "plays the drum", "likes the harbour")):
            await store.save_memory(MemoryRecord(scope, "fact", content, id=f"m{n}"))
    return store


def _likes(store):
    return {(m.scope, m.id): m.feedback_score for m in store._memories if m.feedback_score}


async def _shown(store, scope=ANA, session=SESSION, text="copper lute", limit=1):
    """What a search of ``scope`` shows, as its record comes back from storage."""
    found = await store.load_memories_scored(scope, query=RetrievalQuery(text=text))
    decision = decide([s.hit for s in found], floor=0.1, limit=limit)
    assert len(found) == 3 and decision.shown
    return json.loads(json.dumps(search_record(
        decision, tool="recall", tools={"recall"}, scope=scope, session_id=session)))


# ── what it reaches ──────────────────────────────────────────────────────────────────

async def test_a_like_reaches_the_memory_that_was_shown_and_no_other():
    store = await _store()
    record = await _shown(store)
    codes = shown_codes([record], scope=ANA, session_id=SESSION)
    assert codes == {result_code("m0")}
    out = await store.adjust_feedback_by_codes(ANA, codes, 1.0, session_id=SESSION, shown=[record])
    assert out == FeedbackOutcome(adjusted=1)
    assert _likes(store) == {(ANA, "m0"): 1.0}


async def test_two_scopes_that_share_a_code_never_reach_each_other():
    store = await _store()
    ana, bia, other = [await _shown(store, scope=s) for s in (ANA, BIA, OTHER)]
    code = result_code("m0")
    assert all([code] == [h["id"] for h in r["hits"] if h["shown"]] for r in (ana, bia, other))
    # shown to another person, or to a person of another company: refused, and nothing moves
    for scope, record in ((BIA, ana), (OTHER, ana), (ANA, other), (ANA, bia)):
        out = await store.adjust_feedback_by_codes(scope, [code], 5.0, session_id=SESSION, shown=[record])
        assert out == FeedbackOutcome(refused=1)
    assert _likes(store) == {}
    # each in its own scope moves its own row, with the records of all three at hand
    for scope, step in ((BIA, -2.0), (OTHER, 3.0)):
        out = await store.adjust_feedback_by_codes(
            scope, [code], step, session_id=SESSION, shown=[ana, bia, other])
        assert out == FeedbackOutcome(adjusted=1)
    assert _likes(store) == {(BIA, "m0"): -2.0, (OTHER, "m0"): 3.0}


async def test_a_code_of_another_session_is_refused():
    store = await _store()
    record = await _shown(store, session="session-2")
    code = result_code("m0")
    out = await store.adjust_feedback_by_codes(ANA, [code], 1.0, session_id=SESSION, shown=[record])
    assert out == FeedbackOutcome(refused=1) and _likes(store) == {}
    out = await store.adjust_feedback_by_codes(ANA, [code], 1.0, session_id="session-2", shown=[record])
    assert out == FeedbackOutcome(adjusted=1)


async def test_a_candidate_that_was_not_shown_is_refused_and_the_rest_goes_on():
    store = await _store()
    record = await _shown(store)
    assert result_code("m1") in [h["id"] for h in record["hits"]]        # looked at, cut
    codes = [result_code("m1"), result_code("m0"), result_code("m0"), "0" * 12, "m0", None, 7]
    out = await store.adjust_feedback_by_codes(ANA, codes, 1.0, session_id=SESSION, shown=[record])
    # m1, the unknown code, the raw id, and what is not a code at all
    assert out == FeedbackOutcome(adjusted=1, refused=4)
    assert _likes(store) == {(ANA, "m0"): 1.0}


async def test_a_shown_memory_that_is_gone_is_missing_not_refused():
    store = await _store()
    record = await _shown(store)
    await store.purge_scope(ANA)
    out = await store.adjust_feedback_by_codes(
        ANA, [result_code("m0")], 1.0, session_id=SESSION, shown=[record])
    assert out == FeedbackOutcome(missing=1)
    assert _likes(store) == {}


async def test_a_like_moves_and_stops_at_the_limits_of_a_stored_score():
    store = await _store()
    record = await _shown(store, text="copper lute drum", limit=5)
    codes = shown_codes([record], scope=ANA, session_id=SESSION)
    assert codes == {result_code("m0"), result_code("m1")}
    for delta, stands in ((4, 4.0), (40.0, 10.0), (-1.5, 8.5), (-500.0, -10.0)):
        out = await store.adjust_feedback_by_codes(ANA, codes, delta, session_id=SESSION, shown=[record])
        assert out == FeedbackOutcome(adjusted=2)
        assert _likes(store) == {(ANA, "m0"): stands, (ANA, "m1"): stands}


# ── the check, record by record ──────────────────────────────────────────────────────

CODE = result_code("m0")


def _record(**kw):
    hit = Hit(id="m0", source=kw.pop("source", "memory"), score=0.9)
    record = search_record(decide([hit], floor=0.5), tool="recall", tools={"recall"}, scope=ANA,
                           session_id=SESSION)
    record["hits"][0].update(kw.pop("hit", {}))
    return {**record, **kw}


def _allowed(*records):
    return feedback_targets([CODE], records, scope=ANA, session_id=SESSION)


def test_the_check_lets_through_a_shown_memory():
    assert _allowed(_record()) == (frozenset({CODE}), 0)
    assert _allowed({"hits": "torn"}, "torn", _record()) == (frozenset({CODE}), 0)


@pytest.mark.parametrize("record", [
    _record(hit={"shown": False}), _record(hit={"shown": None}), _record(hit={"shown": 1}),
    _record(hit={"shown": "true"}), _record(hit={"id": None}), _record(hit={"id": CODE.upper()}),
    _record(source="graph"), _record(hit={"source": None}),
    _record(scope_sha=None), _record(session_sha=None), _record(scope_sha=""), _record(hits=None),
    _record(hits={"id": CODE, "shown": True, "source": "memory"}), _record(hits=[CODE]), {}, None, CODE,
], ids=["cut", "unsaid", "one", "text", "no-id", "upper", "a-node", "no-source", "no-scope",
        "no-session", "blank-scope", "no-hits", "one-hit", "bare-code", "empty", "none", "a-code"])
def test_anything_that_does_not_say_it_was_shown_here_is_a_refusal(record):
    assert _allowed(record) == (frozenset(), 1)


@pytest.mark.parametrize("text", ["m0", CODE + "0", CODE + "\n", CODE[:-1], "g" * 12])
def test_a_record_that_carries_something_other_than_a_code_gives_no_code(text):
    """A caller that wrote a raw id in the record, and asks with it, is refused all the same."""
    record = _record(hit={"id": text})
    assert shown_codes([record], scope=ANA, session_id=SESSION) == frozenset()
    assert feedback_targets([text], [record], scope=ANA, session_id=SESSION) == (frozenset(), 1)


def test_a_search_outside_any_conversation_can_never_be_liked():
    record = search_record(decide([Hit(id="m0", source="memory", score=0.9)], floor=0.5), tool="recall",
                           tools={"recall"}, scope=ANA, session_id=None)
    assert _allowed(record) == (frozenset(), 1)


@pytest.mark.parametrize("scope,session", [("", SESSION), ("  ", SESSION), (None, SESSION),
                                           (ANA, ""), (ANA, " "), (ANA, None)])
def test_a_blank_scope_or_session_is_not_a_wildcard(scope, session):
    with pytest.raises(ValueError):
        shown_codes([_record()], scope=scope, session_id=session)


def test_one_code_is_not_a_collection_of_them():
    for one in (CODE, CODE.encode()):
        with pytest.raises(ValueError):
            feedback_targets(one, [_record()], scope=ANA, session_id=SESSION)


@pytest.mark.parametrize("delta", [float("nan"), float("inf"), None, "1", True, 10 ** 400],
                         ids=["nan", "inf", "none", "text", "bool", "huge"])
async def test_a_step_that_is_not_a_number_moves_nothing(delta):
    """A NaN compared with the limits comes out as the highest one."""
    with pytest.raises(ValueError):
        feedback_step(delta)
    store = await _store()
    record = await _shown(store)
    with pytest.raises(ValueError):
        await store.adjust_feedback_by_codes(ANA, [CODE], delta, session_id=SESSION, shown=[record])
    assert _likes(store) == {}


# ── Postgres: what is sent ───────────────────────────────────────────────────────────

class _Database:
    def __init__(self):
        self.sent = []

    async def execute(self, sql, params=None):
        self.sent.append((" ".join(sql.split()), params))
        return self

    async def fetchall(self):
        return [{"id": "m0"}]


async def test_the_statement_is_held_to_the_scope_and_a_refusal_sends_none(monkeypatch):
    postgres = pytest.importorskip("cogno_engram.adapters.postgres")
    database = _Database()

    @asynccontextmanager
    async def conn(self):
        yield database

    monkeypatch.setattr(postgres.PostgresStore, "_conn", conn)
    store = postgres.PostgresStore(dsn="postgresql:///unused_test")
    kw = {"session_id": SESSION, "shown": [_record(), {**_record(), "hits": [
        {"id": result_code("m1"), "source": "memory", "shown": True}]}]}
    assert await store.adjust_feedback_by_codes(BIA, [CODE], 1.0, **kw) == FeedbackOutcome(refused=1)
    assert await store.adjust_feedback_by_codes(ANA, [], 1.0, **kw) == FeedbackOutcome()
    with pytest.raises(ValueError):
        await store.adjust_feedback_by_codes(ANA, [CODE], float("nan"), **kw)
    assert database.sent == []
    out = await store.adjust_feedback_by_codes(ANA, [CODE, result_code("m2"), result_code("m1")], 1, **kw)
    assert out == FeedbackOutcome(adjusted=1, missing=1, refused=1)
    ((sql, params),) = database.sent
    assert sql.startswith("UPDATE memories SET feedback_score = GREATEST(-10, LEAST(10, ")
    assert "WHERE scope = %s AND left(encode(sha256(convert_to(id::text, 'UTF8')), 'hex'), 12) = ANY(%s)" in sql
    assert params == (1.0, ANA, sorted([CODE, result_code("m1")]))      # the refused one is not sent
