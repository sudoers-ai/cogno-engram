"""``retention``: old inferences leave, and every guard between a mistake and a loss holds.

Age is fabricated: a rule of months cannot be proved by watching it run. The table of what leaves
and what stays is ``retention_cases.py``, and ``test_retention_postgres.py`` follows the same one over
a real database.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram import InMemoryStore, MemoryRecord
from cogno_engram.retention import (
    FAILURES_BEFORE_ERROR, MAX_REMOVED_PER_PASS, RETENTION_DAYS, RETENTION_MAX_CONFIDENCE,
    SWEEP_INTERVAL_S, Companion, retention_scopes, sweep_forever, sweep_once)

from retention_cases import (  # a sibling module, on pytest's path
    BLANK_SCOPES, CASES, Row, follow, loop_over_what_the_store_lists, refuse_a_blank_scope)

A, B = "acme/u1", "acme/u2"
KEPT = ["an old fact", "a new guess"]


async def _store(*scopes, now=None) -> InMemoryStore:
    """In each scope: an old guess, an old confirmed fact and a new guess."""
    store = InMemoryStore()
    now = now or datetime.now(timezone.utc)
    old, new = now - timedelta(days=RETENTION_DAYS + 1), now - timedelta(days=RETENTION_DAYS - 1)
    for scope in scopes or (A, B):
        for content, confidence, at in (("an old guess", 0.4, old), ("an old fact", 1.0, old),
                                        ("a new guess", 0.4, new)):
            await store.save_memory(MemoryRecord(scope=scope, category="fact", content=content,
                                                 confidence=confidence, created_at=at))
    return store


async def _held(store, scope) -> "list[str]":
    order = ["an old guess", *KEPT]
    return sorted((m.content for m in await store.load_memories(scope, limit=50)), key=order.index)


class _Stop(BaseException):
    """Ends the loop from its sleep: not an Exception, so the loop cannot take it for a failure."""


def _naps(passes, slept=None):
    left = iter(range(passes - 1))

    async def sleep(seconds):
        if slept is not None:
            slept.append(seconds)
        if next(left, None) is None:
            raise _Stop
    return sleep


async def _loop(store, *, passes=1, slept=None, **kw):
    kw.setdefault("list_scopes", lambda: [A, B])
    with pytest.raises(_Stop):
        await sweep_forever(store, sleep=_naps(passes, slept), **kw)


# ── the table, the same one the Postgres suite follows ──────────────────────────────────

async def _seed(store: InMemoryStore, rows: "list[Row]") -> None:
    for r in rows:
        await store.save_memory(MemoryRecord(r.scope, r.category, r.content, confidence=r.confidence,
                                             created_at=r.created_at))


@pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))
async def test_what_leaves_and_what_stays_is_what_the_table_says(case):
    await follow(InMemoryStore(), _seed, case)


@pytest.mark.parametrize("blank", BLANK_SCOPES)
async def test_a_blank_scope_is_refused_dry_and_armed(blank):
    await refuse_a_blank_scope(InMemoryStore(), _seed, blank)


async def test_the_loop_sweeps_the_scopes_the_store_lists():
    await loop_over_what_the_store_lists(InMemoryStore(), _seed)


# ── the pass ─────────────────────────────────────────────────────────────────────────────

async def test_a_dry_pass_counts_and_touches_nothing_and_it_is_the_default():
    store = await _store()
    assert await sweep_once(store, scopes=[A, B]) == (2, 2)
    assert await _held(store, A) == await _held(store, B) == ["an old guess", *KEPT]


async def test_an_armed_pass_removes_what_the_dry_one_counted_and_the_fact_stays():
    store = await _store()
    assert await sweep_once(store, scopes=[A, B], dry_run=False) == (2, 2)
    assert await _held(store, A) == await _held(store, B) == KEPT
    assert await sweep_once(store, scopes=[A, B], dry_run=False) == (0, 2)


async def test_the_ceiling_is_what_protects_the_fact():
    """The twin: with the ceiling under it the guess stays, and over it an almost certain one leaves."""
    store = await _store()
    old = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS + 1)
    await store.save_memory(MemoryRecord(A, "fact", "almost certain", confidence=0.98, created_at=old))
    assert await sweep_once(store, scopes=[A]) == (1, 2)
    assert await sweep_once(store, scopes=[A], max_confidence=0.99) == (2, 1)
    assert await sweep_once(store, scopes=[A], max_confidence=0.1) == (0, 3)


# ── what arms it, and which rules it follows ─────────────────────────────────────────────

@pytest.mark.parametrize("blank", [None, 0, "", "0", "False", 0.0, [], 1])
async def test_only_the_literal_false_deletes(blank, caplog):
    store, handed = await _store(), []

    async def run(*, dry_run):
        handed.append(dry_run)
        return 0
    assert await sweep_once(store, scopes=[A, B], dry_run=blank) == (2, 2)
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(store, dry_run=blank, companions=[Companion("receipts", run)])
    assert "mode=DRY" in caplog.text and "mode=ARMED" not in caplog.text
    assert "would_remove=2" in caplog.text
    assert await _held(store, A) == await _held(store, B) == ["an old guess", *KEPT]
    assert handed == [True] and handed[0] is True, "a companion never has to guess the mode"


@pytest.mark.parametrize("wrong", [
    {"days": 0}, {"days": -1}, {"days": None}, {"days": ""}, {"days": "120"}, {"days": True},
    {"days": float("nan")}, {"days": float("inf")}, {"days": 1e-12},
    {"max_confidence": None}, {"max_confidence": ""}, {"max_confidence": "0.75"},
    {"max_confidence": True}, {"max_confidence": 1.0}, {"max_confidence": 75},
    {"max_confidence": -0.1}, {"max_confidence": float("nan")},
    {"max_per_pass": -1}, {"max_per_pass": 1.5}, {"max_per_pass": float("nan")},
    {"max_per_pass": True}, {"max_per_pass": "500"}], ids=str)
@pytest.mark.parametrize("dry", [True, False])
async def test_a_rule_that_is_not_one_is_refused_before_anything_is_read(wrong, dry, caplog):
    store = await _store()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            await sweep_once(store, scopes=[A, B], dry_run=dry, **wrong)
        with pytest.raises(ValueError, match=next(iter(wrong))):
            await sweep_forever(store, list_scopes=lambda: [A, B], sleep=_naps(1), dry_run=dry, **wrong)
    assert not caplog.records, "no count was made, and the loop said no rule"
    assert await _held(store, A) == await _held(store, B) == ["an old guess", *KEPT]


async def test_the_numbers_at_the_edge_of_a_rule_are_followed():
    store = await _store()
    assert await sweep_once(store, scopes=[A], days=0.5, max_confidence=0.4) == (2, 1)
    assert await sweep_once(store, scopes=[A], days=1, max_confidence=0, max_per_pass=0) == (0, 3)


# ── the cap ──────────────────────────────────────────────────────────────────────────────


async def test_only_the_scopes_named_are_visited():
    store = await _store()
    assert await sweep_once(store, scopes=[A], dry_run=False) == (1, 1)
    assert await _held(store, B) == ["an old guess", *KEPT]
    assert await sweep_once(store, scopes=[], dry_run=False) == (0, 0)
    assert await _held(store, B) == ["an old guess", *KEPT]


@pytest.mark.parametrize("blank", ["", "  "])
async def test_a_blank_scope_is_refused_and_never_means_every_scope(blank):
    store = await _store()
    with pytest.raises(ValueError):
        await sweep_once(store, scopes=[blank], dry_run=False)
    assert await _held(store, A) == await _held(store, B) == ["an old guess", *KEPT]


async def test_the_window_and_the_clock_are_the_callers():
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    store = await _store(now=now)
    assert await sweep_once(store, scopes=[A], now=now - timedelta(days=2)) == (0, 0)
    assert await sweep_once(store, scopes=[A], now=now) == (1, 1)
    assert await sweep_once(store, scopes=[A], now=now, days=30) == (2, 1)


async def test_the_cap_is_never_passed_and_the_rest_waits_for_the_next_pass(caplog):
    store = await _store()
    with caplog.at_level(logging.WARNING):
        assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=1) == (1, 2)
    assert "event=memory_retention_capped cap=1 acted=1 left=1 " in caplog.text
    assert await _held(store, A) == KEPT and await _held(store, B) == ["an old guess", *KEPT]
    assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=1) == (1, 2)
    assert await _held(store, B) == KEPT


async def _many(**rows) -> InMemoryStore:
    """In each scope that many old guesses, «0» the oldest, saved newest first, and one old fact."""
    store = InMemoryStore()
    now = datetime.now(timezone.utc)
    for name, many in rows.items():
        for i in reversed(range(many)):
            await store.save_memory(MemoryRecord(
                f"acme/{name}", "fact", str(i), confidence=0.4,
                created_at=now - timedelta(days=RETENTION_DAYS + 1 + many - i)))
        await store.save_memory(MemoryRecord(f"acme/{name}", "fact", "an old fact", confidence=1.0,
                                             created_at=now - timedelta(days=9 * RETENTION_DAYS)))
    return store


async def _left(store, scope) -> "list[str]":
    return sorted(m.content for m in await store.load_memories(scope, limit=50))


def _notices(caplog) -> "list[str]":
    said = [r.getMessage() for r in caplog.records if "memory_retention_capped" in r.getMessage()]
    caplog.clear()
    return said


async def test_a_scope_larger_than_the_cap_leaves_in_three_passes_the_oldest_first(caplog):
    store = await _many(u1=8)
    kept = ["an old fact"]
    seen = []
    for _ in range(4):
        with caplog.at_level(logging.WARNING):
            acted = await sweep_once(store, scopes=[A], dry_run=False, max_per_pass=3)
        seen.append((acted, await _left(store, A), _notices(caplog)))
    assert [(acted, left) for acted, left, _ in seen] == [
        ((3, 1), ["3", "4", "5", "6", "7", *kept]), ((3, 1), ["6", "7", *kept]),
        ((2, 1), kept), ((0, 1), kept)]
    said = [notices for _, _, notices in seen]
    assert [len(notices) for notices in said] == [1, 1, 0, 0], "the pass that finishes says nothing"
    assert said[0][0].startswith("event=memory_retention_capped cap=3 acted=3 left=5 ")
    assert said[1][0].startswith("event=memory_retention_capped cap=3 acted=3 left=2 ")
    assert "the next one goes on with what is left" in said[0][0]


async def test_what_fits_goes_whole_and_the_rest_of_the_budget_goes_to_what_does_not(caplog):
    store = await _many(u1=8, u2=2)
    with caplog.at_level(logging.WARNING):
        assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=5) == (5, 2)
    assert await _left(store, B) == ["an old fact"]
    assert await _left(store, A) == ["3", "4", "5", "6", "7", "an old fact"]
    assert [n.split(" — ")[0] for n in _notices(caplog)] == [
        "event=memory_retention_capped cap=5 acted=5 left=5"]


@pytest.mark.parametrize("dry, cap, acted", [(True, 5, 5), (False, 0, 0), (True, 0, 0)])
async def test_a_pass_that_removes_nothing_counts_the_same_and_promises_nothing(dry, cap, acted, caplog):
    store = await _many(u1=8, u2=2)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert await sweep_once(store, scopes=[A, B], dry_run=dry, max_per_pass=cap) == (acted, 2)
    notices = _notices(caplog)
    assert len(notices) == 2 and notices[0] == notices[1]
    assert notices[0].startswith(f"event=memory_retention_capped cap={cap} acted={acted} left={10 - acted} ")
    assert "goes on" not in notices[0]
    assert len(await _left(store, A)) == 9 and len(await _left(store, B)) == 3


async def test_the_loop_goes_through_a_scope_larger_than_the_cap(caplog):
    store = await _many(u1=8)
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(store, passes=3, list_scopes=lambda: [A], dry_run=False, max_per_pass=3)
    said = [r.getMessage() for r in caplog.records if "_swept" in r.getMessage()]
    assert [s.split("scopes=1 ")[1] for s in said] == [
        "removed=3 protected=1", "removed=3 protected=1", "removed=2 protected=1"]
    assert await _left(store, A) == ["an old fact"]


async def test_the_store_is_handed_a_limit_only_for_a_scope_larger_than_the_cap():
    class Older(InMemoryStore):
        """A store of the caller's, written before `limit`."""
        async def delete_memories(self, scope, *, older_than=None, category=None, max_confidence=None,
                                  dry_run=False):
            return await super().delete_memories(scope, older_than=older_than, category=category,
                                                 max_confidence=max_confidence, dry_run=dry_run)
    store = Older()
    old = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS + 1)
    for i in range(3):
        await store.save_memory(MemoryRecord(A, "fact", str(i), confidence=0.4, created_at=old))
    with pytest.raises(TypeError):
        await sweep_once(store, scopes=[A], dry_run=False, max_per_pass=2)
    assert await sweep_once(store, scopes=[A], dry_run=False, max_per_pass=3) == (3, 0)


async def test_under_a_wrong_clock_the_cap_stands_and_without_one_it_takes_it_all(caplog):
    """A clock far in the future: everything is old. The cap is what stands."""
    store = await _store()
    far = datetime.now(timezone.utc) + timedelta(days=9999)
    assert await sweep_once(store, scopes=[A], dry_run=False, now=far, max_per_pass=1) == (1, 1)
    assert await _held(store, A) == KEPT, "the oldest is the one that went"
    store = await _store()
    caplog.clear()
    assert await sweep_once(store, scopes=[A, B], dry_run=False, now=far, max_per_pass=None) == (4, 2)
    assert "capped" not in caplog.text


async def test_every_scope_with_a_memory_is_listed_and_only_counted_in_the_log(caplog):
    store = await _store(A, B, "gone/visitor")
    with caplog.at_level(logging.INFO):
        assert sorted(await retention_scopes(store)) == [A, B, "gone/visitor"]
    assert "event=memory_retention_scopes scopes=3 source=memories_table" in caplog.text
    assert "visitor" not in caplog.text and A not in caplog.text


# ── the loop ─────────────────────────────────────────────────────────────────────────────

async def test_the_loop_is_dry_unless_told_and_says_the_rule_even_when_nothing_leaves(caplog):
    store, slept = await _store(), []
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(store, slept=slept)
        await _loop(InMemoryStore(), list_scopes=lambda: [])
    said = [r.getMessage() for r in caplog.records]
    assert said == [
        f"event=memory_retention_started mode=DRY applies_to=memories days={RETENTION_DAYS} "
        f"max_confidence={RETENTION_MAX_CONFIDENCE} interval_s={SWEEP_INTERVAL_S}",
        "event=memory_retention_swept mode=DRY scopes=2 would_remove=2 protected=2",
        said[0],
        "event=memory_retention_swept mode=DRY scopes=0 would_remove=0 protected=0"]
    assert await _held(store, A) == ["an old guess", *KEPT]
    assert slept == [SWEEP_INTERVAL_S]


async def test_armed_it_removes_with_the_numbers_it_was_given_and_says_them(caplog):
    store = await _store()
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(store, dry_run=False, days=30, max_confidence=0.5, interval_s=7.0)
    assert "mode=ARMED applies_to=memories days=30 max_confidence=0.5 interval_s=7.0" in caplog.text
    assert "mode=ARMED scopes=2 removed=4 protected=2" in caplog.text
    assert await _held(store, A) == ["an old fact"]


async def test_the_cap_holds_in_the_loop_too():
    store = await _store()
    await _loop(store, dry_run=False, max_per_pass=0)
    assert await _held(store, A) == ["an old guess", *KEPT]
    assert MAX_REMOVED_PER_PASS == 500


async def test_the_scopes_may_come_from_a_coroutine_and_are_asked_again_every_pass():
    store, asked = await _store(), []

    async def scopes():
        asked.append(1)
        return [A]
    await _loop(store, passes=3, list_scopes=scopes, dry_run=False)
    assert len(asked) == 3
    assert await _held(store, A) == KEPT and await _held(store, B) == ["an old guess", *KEPT]


@pytest.mark.parametrize("dry", [True, False])
async def test_a_companion_follows_the_same_mode_and_is_named_in_both_lines(caplog, dry):
    modes = []

    def companion(name, rows, rule=""):
        async def run(*, dry_run):
            modes.append((name, dry_run))
            return rows
        return Companion(name, run, rule)
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(await _store(), dry_run=dry, companions=[
            companion("receipts", 5, "receipt_hours=24"), companion("links", 0)])
    assert modes == [("receipts", dry), ("links", dry)]
    started, swept = [r.getMessage() for r in caplog.records]
    assert "applies_to=memories+receipts+links " in started
    assert f"max_confidence={RETENTION_MAX_CONFIDENCE} receipt_hours=24 interval_s=" in started
    verb = "would_remove" if dry else "removed"
    assert swept.endswith(f"protected=2 receipts_{verb}=5 links_{verb}=0")


async def test_a_companion_has_no_window_no_ceiling_and_no_cap_but_its_own():
    """It runs in a pass that stopped at its cap too, and is handed the mode and nothing else."""
    handed = []

    async def run(**kw):
        handed.append(kw)
        return 9_999
    store = await _many(u1=8)
    await _loop(store, dry_run=False, max_per_pass=3, companions=[Companion("receipts", run)])
    assert handed == [{"dry_run": False}]
    assert len(await _left(store, A)) == 6


async def test_a_pass_that_fails_does_not_end_the_loop_and_a_fault_that_stays_becomes_an_error(caplog):
    failing, ticks = [True] * (FAILURES_BEFORE_ERROR + 1) + [False, True], []

    def scopes():
        if failing.pop(0):
            raise RuntimeError("the words of acme/u1")
        return [A]
    with caplog.at_level(logging.WARNING, logger="cogno_engram.retention"):
        await _loop(await _store(), passes=len(failing), list_scopes=scopes, on_tick=ticks.append)
    failed = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert [level for level, _ in failed] == ["WARNING"] * (FAILURES_BEFORE_ERROR - 1) + \
        ["ERROR", "ERROR", "WARNING"], "one pass that completes starts the count over"
    assert failed[0][1] == ("event=memory_retention_failed consecutive=1 "
                            f"threshold={FAILURES_BEFORE_ERROR} error=RuntimeError")
    assert "acme/u1" not in caplog.text, "an error is named by its class, never by its words"
    assert [t is None for t in ticks] == [False] * (FAILURES_BEFORE_ERROR + 1) + [True, False]


async def test_a_companion_that_fails_fails_the_pass_after_the_memories_went(caplog):
    async def run(*, dry_run):
        raise OSError("x")
    store = await _store()
    with caplog.at_level(logging.INFO, logger="cogno_engram.retention"):
        await _loop(store, dry_run=False, companions=[Companion("receipts", run)],
                    error_class=lambda exc: f"mine:{type(exc).__name__}")
    assert await _held(store, A) == KEPT
    assert "error=mine:OSError" in caplog.text and "memory_retention_swept" not in caplog.text


async def test_a_cancelled_loop_ends():
    task = asyncio.ensure_future(sweep_forever(await _store(), list_scopes=lambda: [A]))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
