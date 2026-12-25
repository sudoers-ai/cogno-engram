"""``cogno_engram.retrieval``: the measurements, the fusion, the decision and the record of a search.

Pure: no store and no database. Every text here is invented.
"""

from __future__ import annotations

import json
import random

import pytest

from cogno_engram import lexical
from cogno_engram.retrieval import (
    ANSWERED,
    CUT_EVIDENCE,
    CUT_FLOOR,
    FUSE_POSITION,
    FUSE_WEIGHTS,
    FUSIONS,
    MAX_RECORD_HITS,
    NOTHING,
    PARTIAL,
    RANK_CONSTANT,
    Decision,
    Hit,
    Item,
    apply_rerank,
    by_meaning,
    by_words,
    cosine,
    coverage,
    decide,
    fuse,
    measure,
    memory_hit,
    result_code,
    search,
    search_record,
    weighted,
)
from cogno_engram.types import HybridWeights, MemoryRecord
from cogno_engram.write_loss import scope_digest

NOT_NUMBERS = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf"), "text": "0.5",
               "bool": True, "huge": 10 ** 400, "none": None}
bad_numbers = pytest.mark.parametrize("bad", list(NOT_NUMBERS.values()), ids=list(NOT_NUMBERS))


def _hit(name, score=None, **kw):
    return Hit(id=name, source=kw.pop("source", "memory"), score=score, **kw)


def _ids(hits):
    return [h.id for h in hits]


# ── the numbers of one result ────────────────────────────────────────────────────────

@bad_numbers
def test_what_is_not_a_finite_number_was_not_measured(bad):
    hit = Hit(id=7, source="graph", lexical=bad, vector=bad, coverage=bad, score=bad, rerank=bad,
              feedback=bad)
    assert hit == Hit(id="7", source="graph")
    assert (hit.lexical, hit.vector, hit.coverage, hit.score, hit.rerank, hit.feedback) == (None,) * 6


def test_a_measured_zero_stays_a_zero():
    assert Hit(id="a", source="memory", lexical=0, vector=0.0, score=0).lexical == 0.0
    assert Hit(id="a", source="memory", score=0).score is not None


def test_coverage_is_the_librarys_one_word_ruler_and_none_without_a_word_to_look_for():
    assert coverage("copper gates of Verdania", "the copper gate") == pytest.approx(2 / 3)
    assert coverage("copper gates", "the copper gate") == 1.0        # the plural is one word
    assert coverage("copper gates", "a wooden door") == 0.0
    for nothing_asked in ("", "  ", "of the", "??"):
        assert coverage(nothing_asked, "the copper gate") is None
    asked, text = "relógio de bronze", "um relogio parado"
    assert coverage(asked, text) == lexical.relevance(lexical.terms(text), [lexical.terms(asked)])


def test_cosine_is_none_where_there_is_nothing_to_compare():
    assert cosine([1.0, 0.0], [1.0, 1.0]) == pytest.approx(0.7071067811865475)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    for a, b in ((None, [1.0]), ([1.0], None), ([], [1.0]), ([1.0], [1.0, 0.0]), ([0.0], [1.0]),
                 ([1.0], [0.0])):
        assert cosine(a, b) is None


def test_a_signal_nobody_measured_adds_nothing_and_likes_alone_are_not_a_score():
    w = HybridWeights(vector=0.5, lexical=0.25, feedback=0.1)
    assert weighted(1.0, 1.0, 2.0, w) == pytest.approx(0.95)
    assert weighted(1.0, None, 2.0, w) == pytest.approx(0.45)
    assert weighted(None, 1.0, None, w) == 0.5
    assert weighted(0.0, None, None, w) == 0.0
    assert weighted(None, None, 9.0, w) is None
    assert weighted(1.0, 1.0) == 1.0                                 # the library's own weights


def test_a_memory_hit_keeps_the_stores_score_and_drops_it_when_nothing_was_measured():
    memory = MemoryRecord("acme/p", "fact", "keeps a copper lute", id="m1", feedback_score=3.0)
    hit = memory_hit(memory, position=2, question="copper lutes", lexical_score=0.2, vector_score=0.5,
                     score=0.123)
    assert hit == Hit(id="m1", source="memory", lexical=0.2, vector=0.5, coverage=1.0, positions=(2,),
                      score=0.123, feedback=3.0)
    assert memory_hit(memory, position=1, vector_score=0.5).score == pytest.approx(0.45)
    unmeasured = memory_hit(memory, position=1, score=0.15, vector_score=float("nan"))
    assert (unmeasured.score, unmeasured.vector, unmeasured.coverage) == (None, None, None)
    unsaved = memory_hit(MemoryRecord("acme/p", "fact", "a drum"), position=1)
    assert (unsaved.id, unsaved.code) == ("", "")                    # not the word "None", nor its code


# ── words, meaning, and the two together ─────────────────────────────────────────────

ITEMS = [
    Item("both", "a copper lute from Verdania", [0.9, 0.1]),
    Item("words", "copper lute", [0.0, 1.0]),
    Item("meaning", "an old string instrument", [1.0, 0.0]),
    Item("neither", "bread at dawn", None),
    Item("half", "copper pans"),
]


def test_each_match_ranks_by_its_own_number_and_leaves_out_what_it_did_not_find():
    measured = measure(ITEMS, question="copper lute", embedding=[1.0, 0.0])
    assert _ids(by_words(measured)) == ["both", "words", "half"]       # equals: the order they came
    assert [h.lexical for h in by_words(measured)] == [1.0, 1.0, 0.5]
    assert _ids(by_words(measured[::-1])) == ["words", "both", "half"]
    assert _ids(by_meaning(measured)) == ["meaning", "both", "words"]
    assert measured[4].vector is None and measured[3].lexical == 0.0   # not compared, and compared


def test_the_path_returns_each_result_once_with_both_measurements_and_both_places():
    found = {h.id: h for h in search(ITEMS, question="copper lute", embedding=[1.0, 0.0])}
    assert set(found) == {"both", "words", "meaning", "half"}
    assert found["both"].positions == (1, 2)
    assert found["meaning"].positions == (None, 1)
    assert found["meaning"].coverage == 0.0            # it was compared and shares no word
    assert found["half"].positions == (3, None) and found["half"].vector is None
    assert found["both"].score == pytest.approx(0.6 * found["both"].vector + 0.4)


def test_words_alone_and_meaning_alone_are_the_same_path():
    by_word = search(ITEMS, question="copper lute")
    assert _ids(by_word) == ["both", "words", "half"]
    assert all(h.vector is None and h.positions[1] is None for h in by_word)
    near = search(ITEMS, embedding=[1.0, 0.0])
    assert _ids(near) == ["meaning", "both", "words"]
    assert all(h.lexical is None and h.coverage is None for h in near)
    assert search(ITEMS) == [] and search([], question="lute") == []


def test_feedback_counts_in_the_score_of_the_path():
    liked = [Item("plain", "lute"), Item("liked", "lute", feedback=2.0)]
    found = search(liked, question="lute", method=FUSE_WEIGHTS)
    assert _ids(found) == ["liked", "plain"]
    assert [h.score for h in found] == [pytest.approx(0.5), pytest.approx(0.4)]


# ── the fusion ───────────────────────────────────────────────────────────────────────

def test_by_position_two_lists_outweigh_one_first_place():
    words = [_hit("a"), _hit("b"), _hit("c")]
    meaning = [_hit("d"), _hit("c"), _hit("b")]
    fused = fuse([words, meaning], method=FUSE_POSITION)
    assert _ids(fused) == ["b", "c", "a", "d"]        # 1/62+1/63 twice, then 1/61 twice
    assert {h.id: h.positions for h in fused} == {
        "a": (1, None), "b": (2, 3), "c": (3, 2), "d": (None, 1)}


def test_the_constant_decides_how_much_a_first_place_is_worth():
    lists = [[_hit("first"), _hit("x"), _hit("twice")], [_hit("y"), _hit("z"), _hit("twice")]]
    assert _ids(fuse(lists, method=FUSE_POSITION, k=60))[0] == "twice"     # 2/63 > 1/61
    assert _ids(fuse(lists, method=FUSE_POSITION, k=0.5))[0] == "first"    # 2/3.5 < 1/1.5
    assert RANK_CONSTANT == 60


def test_the_method_changes_the_order_and_never_the_score():
    lists = [[_hit("a", 0.2), _hit("b", 0.9)], [_hit("a", 0.1), _hit("c", 0.5)]]
    by_weight, by_place = (fuse(lists, method=m) for m in FUSIONS)
    assert (_ids(by_weight), _ids(by_place)) == (["b", "c", "a"], ["a", "b", "c"])
    assert {h.id: h for h in by_weight} == {h.id: h for h in by_place}
    # so a floor lets the same results through
    assert {h.id for h in decide(by_place, floor=0.5).shown} == {"b", "c"}


def test_an_equal_place_goes_by_the_score_then_by_who_was_brought_first():
    lists = [[_hit("low", 0.1), _hit("same", 0.4)], [_hit("high", 0.8), _hit("also", 0.4)]]
    assert _ids(fuse(lists, method=FUSE_POSITION)) == ["high", "low", "same", "also"]
    assert _ids(fuse(lists)) == ["high", "same", "also", "low"]
    assert _ids(fuse(lists, tie=lambda h: h.id)) == ["high", "also", "same", "low"]
    assert _ids(fuse(lists, method=FUSE_POSITION, tie=lambda h: h.id)) == ["high", "low", "also", "same"]


#: Three places whose parts do not add up to the same float in every order.
PLACES = (1, 2, 7)


def test_the_same_places_in_another_order_are_worth_exactly_the_same():
    """Added one after the other, the three parts of (A, B, C) come to more than those of (C, A, B)
    in the last bit, and that bit would beat the score."""
    A, B, C = PLACES

    def one_after_the_other(places):
        # an explicit loop: the built-in ``sum`` compensates the rounding from Python 3.12 on
        total = 0.0
        for place in places:
            total += 1 / (60 + place)
        return total

    assert one_after_the_other((A, B, C)) > one_after_the_other((C, A, B))
    lists = []
    for n, (worse, better) in enumerate(zip((A, B, C), (C, A, B))):
        ranking = [_hit(f"filler-{n}-{i}") for i in range(max(PLACES))]
        ranking[worse - 1], ranking[better - 1] = _hit("worse", 0.1), _hit("better", 0.9)
        lists.append(ranking)
    fused = fuse(lists, method=FUSE_POSITION)
    assert [(h.id, h.positions) for h in fused[:2]] == [("better", (C, A, B)), ("worse", (A, B, C))]


def test_a_list_that_already_scored_is_believed_and_its_numbers_kept():
    """Two wordings of one question, each answered by a store: the better score, and what made it."""
    first = [_hit("m", 0.31, lexical=0.0, vector=0.5, feedback=1.0)]
    second = [_hit("m", 0.70, lexical=0.4, vector=0.9)]
    for lists in ([first, second], [second, first]):
        (hit,) = fuse(lists, weights=HybridWeights(9.0, 9.0, 9.0))
        assert (hit.score, hit.lexical, hit.vector, hit.feedback) == (0.70, 0.4, 0.9, 1.0)
        assert hit.positions == (1, 1)


def test_lists_that_measured_one_thing_each_complete_each_other():
    words = [Hit(id="m", source="memory", lexical=0.5, coverage=0.5)]
    meaning = [Hit(id="m", source="memory", vector=0.8)]
    (hit,) = fuse([words, meaning], weights=HybridWeights(vector=0.5, lexical=0.2))
    assert (hit.lexical, hit.vector, hit.coverage) == (0.5, 0.8, 0.5)
    assert hit.score == pytest.approx(0.5)
    # two wordings by words: the better one
    (hit,) = fuse([words, [Hit(id="m", source="memory", lexical=0.9)]])
    assert hit.lexical == 0.9 and hit.vector is None


def test_an_unscored_result_goes_after_every_scored_one_and_is_not_given_a_zero():
    found = fuse([[_hit("listed"), _hit("worst", -0.4)]])
    assert _ids(found) == ["worst", "listed"] and found[1].score is None


def test_an_id_shared_by_two_sources_is_two_results():
    fused = fuse([[_hit("7", 0.5)], [_hit("7", 0.4, source="graph")]])
    assert [(h.source, h.positions) for h in fused] == [("memory", (1, None)), ("graph", (None, 1))]


def test_a_result_twice_in_one_list_takes_its_first_place_and_no_other():
    fused = fuse([[_hit("a", 0.1), _hit("a", 0.9), _hit("b", 0.5)]], method=FUSE_POSITION)
    assert [(h.id, h.score, h.positions) for h in fused] == [("a", 0.1, (1,)), ("b", 0.5, (2,))]


def test_a_reranker_that_gives_a_zero_gave_the_lowest_number_and_not_none():
    ranked = apply_rerank([_hit("unscored"), _hit("zero"), _hit("half")], [None, 0.0, 0.5])
    assert [(h.id, h.rerank) for h in ranked] == [("half", 0.5), ("zero", 0.0), ("unscored", None)]


def test_a_rerankers_number_does_not_survive_a_new_fusion():
    """It was given to another list, and next to results that never met that reranker it would order."""
    seen = apply_rerank([_hit("a", 0.4)], [7.0])
    assert [(h.score, h.rerank) for h in fuse([seen])] == [(0.4, None)]


def test_depth_reads_that_many_places_of_each_list():
    lists = [[_hit("a"), _hit("a"), _hit("b"), _hit("c")], [_hit("c"), _hit("d"), _hit("a")]]
    fused = fuse(lists, method=FUSE_POSITION, depth=2)
    assert {h.id: h.positions for h in fused} == {
        "a": (1, None), "b": (2, None), "c": (None, 1), "d": (None, 2)}
    assert {h.id for h in fuse(lists, depth=1)} == {"a", "c"}


def test_a_fusion_is_deterministic_and_loses_no_result():
    rng = random.Random(11)
    for _ in range(300):
        lists = [[_hit(str(i), rng.choice((None, round(rng.random(), 1))))
                  for i in rng.sample(range(12), rng.randint(0, 9))] for _ in range(rng.randint(0, 4))]
        for method in FUSIONS:
            fused = fuse(lists, method=method)
            assert fused == fuse(lists, method=method)
            assert sorted(_ids(fused)) == sorted({h.id for ranking in lists for h in ranking})
            for hit in fused:
                assert hit.positions == tuple(
                    _ids(ranking).index(hit.id) + 1 if hit.id in _ids(ranking) else None
                    for ranking in lists)


@pytest.mark.parametrize("kw", [
    {"method": "votes"}, {"method": None}, {"k": 0}, {"k": -1}, {"k": float("nan")}, {"k": True},
    {"k": 10 ** 400}, {"depth": 0}, {"depth": True}, {"depth": 2.0},
    {"weights": HybridWeights(vector=float("nan"))}, {"weights": HybridWeights(lexical=float("inf"))},
    {"weights": HybridWeights(feedback=None)},
], ids=lambda kw: "-".join(kw) + str(len(str(kw))))
def test_a_fusion_refuses_what_it_cannot_compute_with(kw):
    with pytest.raises(ValueError):
        fuse([[_hit("a", 0.5)]], **kw)


# ── the reranker's number ────────────────────────────────────────────────────────────

def test_a_reranker_orders_and_the_score_stays():
    hits = [_hit("a", 0.9), _hit("b", 0.8), _hit("c", 0.7), _hit("d", 0.6)]
    out = apply_rerank(hits, [0.1, None, 3.5, float("nan")])
    assert [(h.id, h.rerank, h.score) for h in out] == [
        ("c", 3.5, 0.7), ("a", 0.1, 0.9), ("b", None, 0.8), ("d", None, 0.6)]
    assert _ids(apply_rerank(hits, [-1.0, 0.0, -2.0, 0.0])) == ["b", "d", "a", "c"]
    assert decide(out, floor=0.75).shown == (out[1], out[2])


@pytest.mark.parametrize("scores", [[], [1.0], [1.0, 2.0, 3.0]], ids=len)
def test_a_reranker_that_answers_another_number_of_scores_is_refused(scores):
    with pytest.raises(ValueError):
        apply_rerank([_hit("a"), _hit("b")], scores)


# ── the decision ─────────────────────────────────────────────────────────────────────

def test_the_floor_lets_through_in_the_order_given_and_keeps_the_best_it_cut():
    hits = [_hit("b", 0.5), _hit("low", 0.2), _hit("a", 0.9), _hit("near", 0.49), _hit("none")]
    found = decide(hits, floor=0.5)
    assert (found.outcome, _ids(found.shown), found.cut_by) == (ANSWERED, ["b", "a"], None)
    assert found.best_cut.id == "near" and found.hits == tuple(hits)
    assert _ids(decide(hits, floor=0.1, limit=2).shown) == ["b", "low"]
    assert decide(hits, floor=0.1, limit=2).best_cut.id == "none"        # past `limit` is not a cut


def test_an_answer_shows_five_unless_told_otherwise():
    hits = [_hit(f"h{i}", 0.9) for i in range(8)]
    assert [len(decide(hits, floor=0.5, **kw).shown) for kw in ({}, {"limit": 1}, {"limit": 9})] == [5, 1, 8]


def test_nothing_says_which_gate_cut_and_how_near_the_best_was():
    found = decide([_hit("far", 0.1), _hit("near", 0.39)], floor=0.4)
    assert (found.outcome, found.shown, found.cut_by, found.best_cut.score) == (
        NOTHING, (), CUT_FLOOR, 0.39)
    empty = decide([], floor=0.4)
    assert (empty.outcome, empty.cut_by, empty.best_cut) == (NOTHING, None, None)


def test_the_evidence_is_of_the_set_that_reached_the_floor():
    topic = [_hit("near", 0.8, lexical=0.05), _hit("words", 0.3, lexical=0.9)]
    found = decide(topic, floor=0.4, evidence=0.1)
    assert (found.outcome, found.cut_by, found.best_cut.id) == (NOTHING, CUT_EVIDENCE, "near")
    assert _ids(decide([*topic, _hit("c", 0.5, lexical=0.1)], floor=0.4, evidence=0.1).shown) == [
        "near", "c"]
    # words nobody measured are not evidence, and without the gate nothing is asked of them
    unmeasured = [_hit("near", 0.8)]
    assert decide(unmeasured, floor=0.4, evidence=0.1).cut_by == CUT_EVIDENCE
    assert decide(unmeasured, floor=0.4).outcome == ANSWERED


def test_a_result_with_no_score_passes_only_when_there_is_no_floor():
    assert decide([_hit("a")], floor=0.0).outcome == NOTHING
    assert decide([_hit("a")], floor=-5.0).outcome == NOTHING
    assert _ids(decide([_hit("a"), _hit("b", 0.1)], floor=None).shown) == ["a", "b"]


def test_what_is_about_the_question_is_offered_only_when_nothing_answers_it():
    about = [_hit("e1", source="graph"), _hit("e2", source="graph"), _hit("low", 0.1)]
    found = decide([_hit("low", 0.1)], floor=0.5, about=about, limit=3)
    assert (found.outcome, _ids(found.shown), found.cut_by) == (PARTIAL, ["e1", "e2", "low"], CUT_FLOOR)
    assert _ids(found.hits) == ["low", "e1", "e2"]                     # once each
    assert _ids(decide([], floor=0.5, about=about, limit=1).shown) == ["e1"]
    answered = decide([_hit("ok", 0.9)], floor=0.5, about=about)
    assert (answered.outcome, _ids(answered.hits)) == (ANSWERED, ["ok"])


@pytest.mark.parametrize("kw", [
    {"floor": float("nan")}, {"floor": "0.4"}, {"floor": True}, {"floor": 0.4, "evidence": -0.1},
    {"floor": 0.4, "evidence": None}, {"floor": 0.4, "evidence": float("nan")},
    {"floor": 0.4, "limit": 0}, {"floor": 0.4, "limit": -1}, {"floor": 0.4, "limit": True},
    {"floor": 0.4, "limit": 2.5},
], ids=lambda kw: "-".join(f"{k}{v}" for k, v in kw.items()))
def test_a_decision_refuses_a_gate_that_is_not_one(kw):
    with pytest.raises(ValueError):
        decide([_hit("a", 0.5)], **kw)
    with pytest.raises(TypeError):
        decide([_hit("a", 0.5)])                                       # a floor is never assumed


# ── the record ───────────────────────────────────────────────────────────────────────

TOOLS = frozenset({"recall", "documents"})


def _record(decision, **kw):
    kw = {"tool": "recall", "tools": TOOLS, "scope": "acme/p", "session_id": "s-1", **kw}
    return search_record(decision, **kw)


def test_the_record_of_a_search():
    hits = [Hit(id="m1", source="memory", lexical=0.07, vector=0.58123456789, coverage=1 / 3,
                positions=(1, None), score=0.27, feedback=-1.0),
            Hit(id="9", source="graph", vector=0.2, positions=(2,), score=0.12, rerank=1.5)]
    record = _record(decide(hits, floor=0.4, evidence=0.22), fusion=FUSE_WEIGHTS, variants=2,
                     langs=["pt", "en-GB", "PT_br"], ms=41)
    assert record == {
        "tool": "recall", "scope_sha": scope_digest("acme/p"), "session_sha": scope_digest("s-1"),
        "variants": 2, "langs": ["pt", "en", "pt"], "candidates": 2, "fusion": "weights",
        "floor": 0.4, "evidence_floor": 0.22, "outcome": "nothing", "cut_by": "floor",
        "hits": [
            {"id": scope_digest("m1"), "source": "memory", "lexical": 0.07, "vector": 0.581235,
             "coverage": 0.333333, "feedback": -1.0, "positions": [1, None], "score": 0.27,
             "rerank": None, "shown": False},
            {"id": scope_digest("9"), "source": "graph", "lexical": None, "vector": 0.2,
             "coverage": None, "feedback": None, "positions": [2], "score": 0.12, "rerank": 1.5,
             "shown": False}],
        "ms": 41}
    assert json.loads(json.dumps(record)) == record


def test_no_text_of_anybody_reaches_the_record():
    """Every field that could carry a word is given one, and none of them comes out."""
    bait = "Quorvane"
    hits = (Hit(id=bait, source=bait, positions=(bait, 1), score=0.9, lexical=bait),
            Hit(id="m2", source="memory", score=0.1))
    forged = Decision(outcome=bait, shown=hits[:1], hits=hits, cut_by=bait, best_cut=hits[1],
                      floor=bait, evidence=bait)
    for decision in (forged, decide(hits, floor=0.5)):
        record = _record(decision, tool=bait, tools=TOOLS, scope=f"acme/{bait}", session_id=bait,
                         fusion=bait, variants=bait, langs=[bait, "english", None, 7], ms=bait)
        assert bait.lower() not in json.dumps(record).lower()
        assert (record["tool"], record["fusion"], record["variants"], record["ms"]) == (None,) * 4
        assert record["langs"] == [None] * 4
        assert (record["hits"][0]["source"], record["hits"][0]["positions"]) == (None, [None, 1])
        assert record["hits"][0]["id"] == result_code(bait) != ""


def test_the_record_keeps_the_shown_and_the_best_cut_and_says_how_many_there_were():
    hits = [_hit(f"c{i}", 0.1) for i in range(60)] + [_hit("best", 0.4), _hit("in", 0.9)]
    record = _record(decide(hits, floor=0.5))
    assert (record["candidates"], len(record["hits"])) == (62, MAX_RECORD_HITS)
    assert [h["shown"] for h in record["hits"]] == [False] * (MAX_RECORD_HITS - 1) + [True]
    assert [h["id"] for h in record["hits"][-2:]] == [result_code("best"), result_code("in")]
    # the same with the shown one first: it is already in, and takes no other's room
    turned = _record(decide(hits[::-1], floor=0.5))
    assert len(turned["hits"]) == MAX_RECORD_HITS and turned["hits"][0]["shown"]
    assert len(_record(decide(hits[:3], floor=0.05, limit=1), max_hits=1)["hits"]) == 1
    with pytest.raises(ValueError):
        _record(decide(hits, floor=0.5), max_hits=0)
    many = _record(decide(hits, floor=0.05, limit=30), max_hits=3)
    assert sum(h["shown"] for h in many["hits"]) == len(many["hits"]) == 30


def test_a_negative_count_or_a_blank_id_is_not_written():
    record = _record(decide([_hit("", 0.9)], floor=0.5), variants=-1, ms=-5, session_id="  ")
    assert (record["variants"], record["ms"], record["session_sha"]) == (None, None, None)
    assert record["hits"][0]["id"] is None
    instant = _record(decide([], floor=None), variants=True, ms=0)
    assert (instant["variants"], instant["ms"]) == (None, 0)         # a flag is no count, and 0 is one
    assert _record(decide([], floor=None), tool=["recall"])["tool"] is None
    assert _record(decide([], floor=None), session_id=None)["session_sha"] is None


@pytest.mark.parametrize("scope", ["", "  ", None], ids=["empty", "blank", "none"])
def test_a_record_belongs_to_a_scope(scope):
    with pytest.raises(ValueError):
        _record(decide([], floor=None), scope=scope)
