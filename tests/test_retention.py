"""``retention``: old inferences leave, and every guard between a mistake and a loss holds.

Age is fabricated: a rule of months cannot be proved by watching it run. The Postgres half is in
``test_retention_postgres.py``.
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
    """The twin: with a ceiling nothing passes, the confirmed fact would leave."""
    store = await _store()
    assert await sweep_once(store, scopes=[A], max_confidence=1.0) == (2, 0)
    assert await sweep_once(store, scopes=[A], max_confidence=0.1) == (0, 2)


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
    assert "event=memory_retention_capped cap=1 acted=1" in caplog.text
    assert await _held(store, A) == KEPT and await _held(store, B) == ["an old guess", *KEPT]
    assert await sweep_once(store, scopes=[A, B], dry_run=False, max_per_pass=1) == (1, 2)
    assert await _held(store, B) == KEPT


async def test_a_scope_that_alone_passes_the_cap_is_left_whole_and_no_cap_takes_it_all(caplog):
    """A clock far in the future: everything is old. The cap is what stands."""
    store = await _store()
    far = datetime.now(timezone.utc) + timedelta(days=9999)
    assert await sweep_once(store, scopes=[A], dry_run=False, now=far, max_per_pass=1) == (0, 1)
    assert await _held(store, A) == ["an old guess", *KEPT]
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
