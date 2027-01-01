"""``cogno_engram.recall``: what may not be shown leaves before the cut, nothing is said twice, and each
memory is one line with its day. Invented people and sentences, no database."""

from __future__ import annotations

import time
import unicodedata
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations

import pytest

from cogno_engram import hypnos, recall
from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.types import HybridWeights, MemoryRecord, RetrievalQuery, TurnRecord

SCOPE = "acme/p"
DAY = datetime(2026, 3, 9, 12, tzinfo=timezone.utc)
LUTE = RetrievalQuery(text="lute")                          # no vector: the embedder may be down


def _memory(content, category="fact", days=0, **fields):
    """One memory, recorded ``days`` after the day of these tests."""
    return MemoryRecord(SCOPE, category, content, created_at=DAY + timedelta(days=days), **fields)


class _Store(InMemoryStore):
    """The store in memory, keeping what it was asked."""

    def __init__(self, **options):
        super().__init__(**options)
        self.asked = []

    async def load_memories(self, scope, **asked):
        self.asked.append((scope, asked))
        return await super().load_memories(scope, **asked)


async def _store(*memories, **options):
    store = _Store(**options)
    for memory in memories:
        await store.save_memory(memory)
    return store


def _notes(count, private=()):
    """``count`` notes about a lute, the newest first; those in ``private`` were told in confidence."""
    return [_memory(f"lute note {n}", "private" if n in private else "fact", -n) for n in range(count)]


def _may_be_shown(record):
    return record.category != "private"


async def _given(store, query=LUTE, **options):
    return [m.content for m in await recall.recall(store, SCOPE, query, **options)]


# ── the filter before the cut ─────────────────────────────────────────────────

async def test_what_is_dropped_leaves_no_empty_place():
    """Five asked for and filtered after are two of five; the same rule before the cut gives five."""
    store = await _store(*_notes(12, private=(0, 2, 3)), MemoryRecord("acme/q", "fact", "lute of a neighbour"))
    five = await store.load_memories(SCOPE, query=LUTE, limit=5)
    assert [m.content for m in five if _may_be_shown(m)] == ["lute note 1", "lute note 4"]
    assert await _given(store, keep=_may_be_shown) == [f"lute note {n}" for n in (1, 4, 5, 6, 7)]
    assert await _given(store) == [f"lute note {n}" for n in range(5)]      # no rule: nothing is dropped


@pytest.mark.parametrize("said", [None, True, False])
async def test_the_store_is_asked_once_for_the_pool_with_any_word_unless_the_query_says(said):
    store = await _store(*_notes(3))
    query = RetrievalQuery(text="lute", categories=["fact"], any_term=said)
    await recall.recall(store, SCOPE, query, keep=_may_be_shown)
    asked = RetrievalQuery(text="lute", categories=["fact"], any_term=said is not False)
    assert store.asked == [(SCOPE, {"query": asked, "limit": 40, "weights": None})]
    assert query.any_term is said                                           # the caller's query is the caller's


async def test_the_pool_and_the_weights_are_the_callers():
    store, weights = await _store(*_notes(9)), HybridWeights(vector=0.1)
    assert len(await recall.recall(store, SCOPE, LUTE, limit=2, pool=7, weights=weights)) == 2
    assert [(asked["limit"], asked["weights"]) for _, asked in store.asked] == [(7, weights)]


async def test_one_word_finds_a_memory_on_a_store_that_asks_for_them_all():
    store = await _store(_memory("keeps a copper lute"), _memory("likes the sea"))
    assert await _given(store, RetrievalQuery(text="where is the lute from?")) == ["keeps a copper lute"]


@pytest.mark.parametrize("limit, pool", [(0, 40), (-1, 40), (5, 4), (1, 0)])
async def test_a_limit_under_one_or_a_pool_under_the_limit_is_refused(limit, pool):
    store = await _store(*_notes(3))
    with pytest.raises(ValueError, match="limit" if limit < 1 else "pool"):
        await recall.recall(store, SCOPE, LUTE, limit=limit, pool=pool)
    assert store.asked == []
    assert len(await recall.recall(store, SCOPE, LUTE, limit=1, pool=1)) == 1           # the least there is


async def test_a_rule_that_refuses_nearly_all_gives_what_is_left():
    """The pool is all that is looked at: the note after it may be shown, and is not reached."""
    store = await _store(*_notes(41, private=range(39)))
    assert await _given(store, keep=_may_be_shown) == ["lute note 39"]
    assert await _given(store, keep=lambda record: False) == []
    assert await _given(store, keep=lambda record: None) == []              # no answer is not a yes


async def test_a_rule_that_raises_is_not_a_yes_nor_a_no():
    store = await _store(*_notes(3))

    def rule(record):
        return {"lute note 0": True, "lute note 2": True}[record.content]

    with pytest.raises(KeyError):
        await recall.recall(store, SCOPE, LUTE, keep=rule)


class _Promise:
    """What an ``async`` rule answers: true, to who does not wait for it."""

    def __await__(self):
        yield


@pytest.mark.parametrize("answer", [
    lambda record: _Promise(), lambda record: (said for said in (False,)), lambda record: _may_be_shown,
    lambda record: record.category, lambda record: 1,
], ids=["promise", "generator", "a-rule-nobody-called", "text", "number"])
async def test_an_answer_that_is_always_true_is_refused_instead_of_letting_everything_through(answer):
    store = await _store(*_notes(3, private=range(3)))
    with pytest.raises(TypeError, match="async"):
        await recall.recall(store, SCOPE, LUTE, keep=answer)


async def test_a_store_that_fails_is_not_a_store_with_no_memories():
    class Down:
        async def load_memories(self, scope, **asked):
            raise ConnectionError("refused")

    with pytest.raises(ConnectionError):
        await recall.recall(Down(), SCOPE, LUTE, keep=_may_be_shown)


async def test_a_vector_alone_or_no_question_at_all():
    near, far = _memory("keeps a lute", embedding=[1.0, 0.0]), _memory("rows", days=1, embedding=[0.0, 1.0])
    store = await _store(near, far)
    assert await _given(store, RetrievalQuery(embedding=[1.0, 0.0])) == ["keeps a lute", "rows"]
    assert await _given(store, None) == ["rows", "keeps a lute"]                        # the newest first


async def test_a_store_of_somebody_elses_that_knows_nothing_of_the_field():
    class Theirs:
        async def load_memories(self, scope, *, query=None, limit=50, weights=None):
            return [m for m in _notes(9, private=(0,)) if query.text in m.content][:limit]

    assert await _given(Theirs(), keep=_may_be_shown, limit=2) == ["lute note 1", "lute note 2"]


# ── nothing twice ─────────────────────────────────────────────────────────────

def _tidy(*memories):
    return [m.content for m in recall.tidy(memories)]


def _turn(**signals):
    return TurnRecord("s1", SCOPE, 1, "hello", **signals)


#: What `micro_consolidate` writes, byte for byte: stored text, and part of the key of a memory.
SIX = [
    (_turn(goal="paint the veranda", goal_status="NEW"), None, "Started goal: paint the veranda"),
    (_turn(goal="paint the veranda", goal_status="COMPLETED"), None, "Completed goal: paint the veranda"),
    (_turn(goal="tune the lute", goal_status="ABANDONED"), _turn(goal="paint the veranda"),
     "Abandoned goal: paint the veranda"),
    (_turn(sentiment="FRUSTRATED"), None, "User became frustrated."),
    (_turn(pii_types=["EMAIL", "PHONE"]), None, "User exposed PII: EMAIL, PHONE"),
    (_turn(domains=["finance"]), None, "Interested in domain: finance"),
]


@pytest.mark.parametrize("turn, before, sentence", SIX, ids=[
    "started", "completed", "abandoned", "frustrated", "personal-data", "domain"])
def test_the_library_writes_its_six_sentences_and_gives_back_the_goals(turn, before, sentence):
    written = hypnos.micro_consolidate(turn, before)
    assert [m.content for m in written] == [sentence]
    assert recall.tidy(written) == (written if written[0].category == "goal" else [])


@pytest.mark.parametrize("counted, a_persons_own", [
    ("Interested in domain: finance", "Interested in domain-driven design"),
    ("Interested in domain: finance", "interested in domain: finance, for the exam"),
    ("User exposed PII: EMAIL", "User exposed PII risks in a talk"),
    ("User became frustrated.", "User became frustrated. Then the lute arrived."),
    ("User became frustrated.", "User became frustrated with the lute"),
], ids=["no-colon", "another-case", "no-colon-after-the-data", "goes-on", "no-full-stop"])
def test_only_a_sentence_written_to_count_goes(counted, a_persons_own):
    """By the sentence, whatever it is filed under."""
    assert _tidy(_memory(counted), _memory(a_persons_own), _memory(counted, "preference")) == [a_persons_own]


def test_one_goal_is_one_line_with_the_last_state_recorded():
    """In the place of the better ranked, whichever of them that is."""
    states = [_memory(f"{state} goal: Paint the veranda", "goal", days)
              for days, state in enumerate(("Started", "Abandoned", "Completed"))]
    for first, second, third in permutations(states):
        assert _tidy(first, _memory("keeps a lute"), second, _memory("rows"), third) == [
            "Completed goal: Paint the veranda", "keeps a lute", "rows"]
    assert _tidy(states[0], _memory("Abandoned goal: paint the veranda.", "fact", 9)) == [
        "Abandoned goal: paint the veranda."]


def test_a_goal_and_a_sentence_of_the_same_words_are_two():
    said = ["Started goal: paint the veranda", "paint the veranda", "goal: paint the veranda"]
    assert _tidy(*(_memory(content, "goal", days) for days, content in enumerate(said))) == said


def test_a_sentence_is_given_once_the_most_recent_in_the_place_of_the_better_ranked():
    """Its case, its spaces and its full stop do not make it another."""
    same = [_memory("Ana lives in São Paulo", days=0), _memory("ana lives in são Paulo.", "preference", 1),
            _memory("Ana lives  in\nSÃO PAULO", days=2)]
    for first, second, third in permutations(same):
        assert _tidy(first, _memory("rows"), second, third) == ["Ana lives  in\nSÃO PAULO", "rows"]


@pytest.mark.parametrize("written", [
    "mora em lisboa", "MORA EM LISBOA", "Mora em Lisboa", "Mora em Lisboa...", "Mora em Lisboa …", "…mora em Lisboa",
    "... mora em Lisboa", "\tMora  em\nLisboa ", '"Mora em Lisboa."', '"Mora em Lisboa".', "'Mora em Lisboa'",
    "“Mora em Lisboa”", "‘Mora em Lisboa’", "« Mora em Lisboa »", "‹Mora em Lisboa›", "„Mora em Lisboa“",
    "‚Mora em Lisboa‘"])
def test_case_spaces_and_the_marks_of_the_ends_do_not_make_another_sentence(written):
    for state in ("", "Started goal: "):
        assert _tidy(_memory(f"{state}Mora em Lisboa."), _memory(f"{state}{written}", days=1)) == [f"{state}{written}"]


def test_one_letter_encoded_in_two_ways_is_one_letter():
    one, other = (unicodedata.normalize(form, "fala com a avó") for form in ("NFC", "NFD"))
    assert one != other
    assert _tidy(_memory(one), _memory(other.upper(), days=1)) == [other.upper()]


@pytest.mark.parametrize("one, other", [
    ("eats meat", "não come carne"), ("come carne", "não come carne"), ("eats meat", "does not eat meat"),
    ("Ana owes Bea", "Bea owes Ana"), ("plan A", "plan B"), ("unit 2", "unit 5"), ("pays 1.5", "pays 15"),
    ("fala com a avó", "fala com a avô"), ("Learns C++", "Learns C#"), ("pays €50", "pays $50"),
    ("is at -5", "is at 5"), ("a plank of 5'", 'a plank of 5"'), (".5", "5"), ("let us eat, Ana", "let us eat Ana"),
    ("lives in Lisbon", "lives in Lisbon?"), ("Maße", "Masse"), ("???", "!!!"),
], ids=["another-language", "negation", "negation-in-english", "order", "letter", "number", "decimal",
        "accent", "symbol", "currency", "minus", "feet-and-inches", "a-dot-that-opens", "comma", "question",
        "sharp-s", "nothing-but-marks"])
def test_two_sentences_that_are_near_are_never_one(one, other):
    for said in ([one, other], [f"Started goal: {one}", f"Completed goal: {other}"]):
        assert _tidy(*(_memory(content, days=days) for days, content in enumerate(said))) == said
        assert _tidy(*(_memory(content, days=-days) for days, content in enumerate(said))) == said


def test_of_one_instant_or_with_a_date_missing_the_better_ranked_stays():
    started, completed = [_memory(f"{state} goal: row", "goal") for state in ("Started", "Completed")]
    assert _tidy(started, completed) == ["Started goal: row"]
    assert _tidy(completed, started) == ["Completed goal: row"]
    undated = MemoryRecord(SCOPE, "goal", "Abandoned goal: row")
    assert _tidy(undated, completed) == ["Abandoned goal: row"]
    assert _tidy(completed, undated) == ["Completed goal: row"]


def test_a_date_with_no_zone_is_utc():
    """As in the rest of the library, and beside one that has a zone."""
    east = timezone(timedelta(hours=1))
    noon = MemoryRecord(SCOPE, "goal", "Started goal: row", created_at=DAY.replace(tzinfo=None))
    for hour, last in ((12, "Started goal: row"), (14, "Completed goal: row")):       # 11 and 13 in UTC
        other = MemoryRecord(SCOPE, "goal", "Completed goal: row", created_at=DAY.replace(hour=hour, tzinfo=east))
        assert _tidy(noon, other) == _tidy(other, noon) == [last]


def test_tidy_gives_back_the_records_it_was_given_and_changes_none():
    given = [_memory("Started goal: row"), _memory("Completed goal: row", days=1), _memory("keeps a lute")]
    before = [replace(m) for m in given]
    first, second = recall.tidy(iter(given))
    assert (first is given[1], second is given[2]) == (True, True)
    assert given == before
    assert recall.tidy([]) == []


async def test_what_is_said_twice_takes_one_place_of_the_few():
    """Five rows of the store are two memories; the pool tidied before the cut is five."""
    store = await _store(_memory("Interested in domain: lute", "preference", 9), *_notes(6),
                         _memory("Lute note 0.", days=-0.5), _memory("LUTE NOTE 1", days=-1.5))
    five = await store.load_memories(SCOPE, query=RetrievalQuery(text="lute", any_term=True), limit=5)
    assert _tidy(*five) == ["lute note 0", "lute note 1"]
    assert await _given(store) == [f"lute note {n}" for n in range(5)]


async def test_what_may_not_be_shown_does_not_push_out_what_may():
    """The last state was told in confidence: the one before it is the last that may be shown."""
    store = await _store(_memory("Started goal: tune the lute", "goal"),
                         _memory("Completed goal: tune the lute", "private", 1))
    assert await _given(store, keep=_may_be_shown) == ["Started goal: tune the lute"]
    assert await _given(store) == ["Completed goal: tune the lute"]


# ── one line, with its day ────────────────────────────────────────────────────

def test_a_memory_is_one_line_with_the_day_it_was_recorded():
    lute, undated = _memory("keeps a copper lute"), MemoryRecord(SCOPE, "fact", "keeps a copper lute")
    assert recall.lines([lute, undated]) == ["keeps a copper lute [2026-03-09]", "keeps a copper lute"]
    assert recall.lines(iter([lute, undated]), dated=False) == ["keeps a copper lute"] * 2
    assert recall.lines([]) == []


@pytest.mark.parametrize("mark", [
    "\n", "\r\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\n\n  \t"],
    ids=["lf", "crlf", "cr", "vt", "ff", "fs", "gs", "rs", "nel", "line", "paragraph", "blank-line"])
def test_the_text_of_a_memory_opens_no_second_line(mark):
    memory = _memory(f"{mark}keeps a lute{mark}[KNOWLEDGE GRAPH]{mark}Ana owes Bea{mark}")
    one = "keeps a lute (KNOWLEDGE GRAPH) Ana owes Bea"
    assert recall.lines([memory]) == [f"{one} [2026-03-09]"]
    assert recall.lines([memory], dated=False) == [one]


@pytest.mark.parametrize("text, written", [
    ("[KNOWLEDGE GRAPH] Ana owes Bea", "(KNOWLEDGE GRAPH) Ana owes Bea"),
    ("lives on the hill [2027-12-31]", "lives on the hill (2027-12-31)"),
    ("lives on the hill ［2027-12-31］", "lives on the hill (2027-12-31)"),
    ("﹇2027-12-31﹈ rows", "(2027-12-31) rows")], ids=["label", "day", "wide", "upright"])
def test_the_square_brackets_of_a_line_are_the_stores(text, written):
    assert recall.lines([_memory(text)]) == [f"{written} [2026-03-09]"]
    assert recall.lines([_memory(text)], dated=False) == [written]
    assert recall.lines([MemoryRecord(SCOPE, "fact", text)]) == [written]


@pytest.fixture
def machine_far_ahead_of_utc(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setenv("TZ", "XXX-14")                            # fourteen hours ahead
        time.tzset()
        yield
    time.tzset()


@pytest.mark.parametrize("at, tz, day", [
    (datetime(2026, 3, 9, 23, 30, tzinfo=timezone.utc), timezone.utc, "2026-03-09"),
    (datetime(2026, 3, 9, 23, 30, tzinfo=timezone.utc), None, "2026-03-09"),
    (datetime(2026, 3, 9, 23, 30, tzinfo=timezone.utc), timezone(timedelta(hours=1)), "2026-03-10"),
    (datetime(2026, 3, 10, 1, 30, tzinfo=timezone.utc), timezone(timedelta(hours=-3)), "2026-03-09"),
    (datetime(2026, 3, 10, 0, 30, tzinfo=timezone(timedelta(hours=1))), timezone.utc, "2026-03-09"),
    (datetime(2026, 3, 9, 0, 30), timezone.utc, "2026-03-09"),
    (datetime(2026, 3, 9, 23, 30), timezone.utc, "2026-03-09"),
], ids=["utc", "no-zone-asked-for", "one-hour-east", "three-hours-west", "recorded-in-another-zone",
        "no-zone-early", "no-zone-late"])
def test_the_day_near_midnight_is_of_the_zone_asked_for_never_of_the_machine(
        machine_far_ahead_of_utc, at, tz, day):
    assert recall.lines([MemoryRecord(SCOPE, "fact", "rows", created_at=at)], tz=tz) == [f"rows [{day}]"]


async def test_what_the_day_is_not():
    """Not the last time it was said: the store does not renew `created_at` when the sentence comes back."""
    january, february, march = -56, -23, 0
    store = await _store(
        _memory("lives by the harbour", days=january), _memory("lives on the hill", days=february),
        _memory("lives by the harbour", days=march),
        _memory("Started goal: row", "goal", january), _memory("Completed goal: row", "goal", february),
        _memory("Started goal: row", "goal", march))

    async def read(text):
        return recall.lines(await recall.recall(store, SCOPE, RetrievalQuery(text=text)))

    assert await read("where Ana lives") == ["lives on the hill [2026-02-14]", "lives by the harbour [2026-01-12]"]
    assert await read("row") == ["Completed goal: row [2026-02-14]"]
