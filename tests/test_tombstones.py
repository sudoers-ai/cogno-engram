"""``tombstones``: a write whose work began before an erasure does not land after it, a conversation
that begins later writes normally, and a mark is deleted by name and never by accident.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram import tombstones as tb
from cogno_engram.tombstones import (
    DEFAULT_TTL_DAYS, SWEEP_INTERVAL_S, InMemoryScopeTombstones, ScopeTombstones, Tombstone, as_epoch,
    purged_during_turn, purged_since, refuses, sweep_forever, ttl_seconds, turn_began, turn_began_at)
from cogno_engram.write_loss import scope_digest

A, B = "acme/u1", "acme/u2"
DAY = 86400.0
TTL = DEFAULT_TTL_DAYS * DAY
PATHS = frozenset({"registration", "profile"})


@pytest.fixture(autouse=True)
def _nobody_said_it_yet(monkeypatch):
    monkeypatch.setattr(tb, "UNARMED_SAID", set())


async def _marks(**at) -> InMemoryScopeTombstones:
    marks = InMemoryScopeTombstones()
    for name, when in at.items():
        await marks.mark(f"acme/{name}", purged_at=when)
    return marks


class _Down:
    """Marks nobody can read. Its error quotes the scope, as a driver does."""

    async def get(self, scope):
        raise RuntimeError(f"no row for {scope}")

    async def expired(self, *, older_than):
        raise RuntimeError(f"down since {older_than}")


# ── the decision ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("purged_at, since, now, refused", [
    (100.0, 90.0, 101.0, True),                  # the purge landed inside the writer's work
    (100.0, 100.0, 101.0, True),                 # a tie is refused: a ghost row is permanent
    (100.0, 100.001, 101.0, False),              # a conversation that begins after the purge
    (100.0, 0.0, 100.0 + TTL, True),             # the last instant the mark speaks
    (100.0, 0.0, 100.0 + TTL + 0.01, False),     # past its time it stops, swept or not
])
def test_what_a_mark_refuses(purged_at, since, now, refused):
    assert refuses(Tombstone(A, purged_at), since=since, now=now, ttl_s=TTL) is refused


def test_no_mark_refuses_nothing():
    assert refuses(None, since=0.0, now=0.0, ttl_s=TTL) is False


async def test_a_writer_that_began_before_the_purge_is_refused_and_a_new_conversation_is_not():
    marks = await _marks(u1=100.0)
    assert await purged_since(marks, A, since=90.0, now=101.0) is True
    assert await purged_since(marks, A, since=110.0, now=111.0) is False
    assert await purged_since(marks, B, since=90.0, now=101.0) is False, "one scope, never its neighbours"
    assert await purged_since(marks, "acme", since=90.0, now=101.0) is False


async def test_the_time_a_mark_speaks_and_the_clock_have_defaults():
    now = time.time()
    marks = await _marks(u1=now - 2 * DAY, u2=now - TTL - 60)
    assert await purged_since(marks, A, since=0.0) is True
    assert await purged_since(marks, B, since=0.0) is False, "a mark whose sweeper died goes quiet anyway"
    assert await purged_since(marks, A, since=0.0, ttl_s=DAY) is False


async def test_a_deployment_that_wired_nothing_writes_as_before():
    assert await purged_since(None, A, since=0.0) is False


@pytest.mark.parametrize("days, expected", [
    ("3", 3.0), (" 0.5 ", 0.5), (2, 2.0),
    (None, DEFAULT_TTL_DAYS), ("", DEFAULT_TTL_DAYS), ("a week", DEFAULT_TTL_DAYS),
    ("0", DEFAULT_TTL_DAYS), ("-1", DEFAULT_TTL_DAYS), ("nan", DEFAULT_TTL_DAYS)])
def test_a_broken_number_of_days_never_disarms_the_marks(days, expected):
    assert ttl_seconds(days) == expected * DAY


def test_an_instant_is_read_as_utc_when_it_names_no_zone():
    at = datetime(2026, 1, 2, 3, 4, 5)
    aware = at.replace(tzinfo=timezone.utc)
    assert as_epoch(at) == as_epoch(aware) == aware.timestamp()
    assert as_epoch(aware.astimezone(timezone(timedelta(hours=-3)))) == aware.timestamp()
    assert (as_epoch(5), as_epoch("6.5"), as_epoch(None), as_epoch("yesterday")) == (5.0, 6.5, None, None)


@pytest.mark.parametrize("blank", ["", "  ", "\n", None])
async def test_a_mark_names_whom_it_protects(blank):
    marks = InMemoryScopeTombstones()
    with pytest.raises(ValueError, match="scope"):
        await marks.mark(blank, purged_at=100.0)
    assert await marks.expired(older_than=1e12) == []


# ── marks nobody can read ────────────────────────────────────────────────────────────────

async def test_marks_that_cannot_be_read_do_not_stop_the_write_and_the_line_names_the_class(caplog):
    with caplog.at_level(logging.DEBUG):
        assert await purged_since(_Down(), A, since=0.0) is False
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("WARNING", "event=purge_mark_read_failed error=RuntimeError")]


async def test_a_caller_that_counts_its_degradations_is_told_instead_of_the_line(caplog):
    told = []
    with caplog.at_level(logging.DEBUG):
        assert await purged_since(_Down(), A, since=0.0, on_unavailable=told.append) is False
    assert [type(e) for e in told] == [RuntimeError] and not caplog.records


async def test_a_listener_that_fails_does_not_make_the_guard_raise(caplog):
    def listener(exc):
        raise ValueError(A)
    with caplog.at_level(logging.DEBUG):
        assert await purged_since(_Down(), A, since=0.0, on_unavailable=listener) is False
    assert "event=purge_mark_read_failed error=RuntimeError" in caplog.text and A not in caplog.text


# ── the instant of the turn ──────────────────────────────────────────────────────────────

async def test_the_instant_lasts_as_long_as_the_turn_and_each_task_has_its_own():
    assert turn_began_at() is None
    with turn_began(5) as at:
        assert at == turn_began_at() == 5.0
        with turn_began(9):
            assert turn_began_at() == 9.0
        assert turn_began_at() == 5.0
    assert turn_began_at() is None
    with pytest.raises(KeyError), turn_began(5):
        raise KeyError
    assert turn_began_at() is None

    async def turn(at):
        with turn_began(at):
            await asyncio.sleep(0.001)
            return turn_began_at()
    assert await asyncio.gather(turn(1.0), turn(2.0)) == [1.0, 2.0]


async def test_a_purge_inside_the_turn_withholds_the_write_and_the_line_names_no_scope(caplog):
    now = time.time()
    marks = await _marks(u1=now)
    with caplog.at_level(logging.DEBUG), turn_began(now - 5):
        assert await purged_during_turn(marks, A, path="profile", paths=PATHS) is True
        assert await purged_during_turn(marks, B, path="profile", paths=PATHS) is False
    with turn_began(now + 5):
        assert await purged_during_turn(marks, A, path="profile", paths=PATHS) is False
    assert [r.getMessage() for r in caplog.records] == [
        f"event=write_withheld_after_purge path=profile scope_sha={scope_digest(A)}"]


async def test_the_tenant_and_the_digest_are_what_the_callers_functions_say(caplog):
    marks = await _marks(u1=time.time())

    def broken(scope):
        raise ValueError(scope)
    with caplog.at_level(logging.DEBUG), turn_began(0.0):
        for tenant_of, sha in ((lambda s: s.split("/")[0], lambda s: "abc"), (broken, broken)):
            assert await purged_during_turn(marks, A, path="profile", paths=PATHS,
                                            tenant_of=tenant_of, scope_sha=sha) is True
    assert [r.getMessage() for r in caplog.records] == [
        "event=write_withheld_after_purge path=profile tenant=acme scope_sha=abc",
        "event=write_withheld_after_purge path=profile tenant=? scope_sha=?"]


async def test_without_an_instant_it_refuses_nothing_and_says_so_once_for_each_path(caplog):
    marks = await _marks(u1=time.time())
    with caplog.at_level(logging.DEBUG):
        for path in ("profile", "profile", "registration", "what u1 typed", "what u2 typed"):
            assert await purged_during_turn(marks, A, path=path, paths=PATHS) is False
    assert [r.getMessage() for r in caplog.records] == [
        f"event=purge_guard_unarmed path={path}" for path in ("profile", "registration", "unknown")]


async def test_the_turns_question_passes_on_the_time_and_the_listener():
    marks, told = await _marks(u1=time.time() - 2 * DAY), []
    with turn_began(0.0):
        assert await purged_during_turn(marks, A, path="profile", paths=PATHS) is True
        assert await purged_during_turn(marks, A, path="profile", paths=PATHS, ttl_s=DAY) is False
        assert await purged_during_turn(_Down(), A, path="profile", paths=PATHS,
                                        on_unavailable=told.append) is False
    assert len(told) == 1


# ── the marks ────────────────────────────────────────────────────────────────────────────

async def test_a_scope_purged_twice_keeps_the_later_instant_whatever_the_order():
    marks = await _marks(u1=100.0)
    for at in (200.0, 150.0):
        await marks.mark(A, purged_at=at)
        assert await marks.get(A) == Tombstone(A, 200.0)
    assert await marks.get(B) is None and isinstance(marks, ScopeTombstones)


async def test_the_sweep_finds_with_a_cut_and_forgets_only_the_names_it_was_given():
    marks = await _marks(u1=1.0, u2=2.0, u3=9.0)
    assert await marks.expired(older_than=2.0) == [A], "strictly older"
    assert await marks.expired(older_than=5.0) == [A, B]
    assert await marks.forget([A], older_than=5.0) == 1
    assert await marks.get(B) is not None, "B was as old, and nobody named it"
    assert await marks.forget([A, "acme/nobody"], older_than=5.0) == 0


async def test_no_list_and_no_prefix_ever_means_all():
    marks = await _marks(u1=1.0, u2=2.0)
    for names in ([], [""], ["acme"], ["acme/"], ["acme/%"]):
        assert await marks.forget(names, older_than=1e12) == 0
    assert await marks.expired(older_than=1e12) == [A, B]


async def test_a_mark_rewritten_between_the_finding_and_the_deleting_survives():
    marks = await _marks(u1=1.0, u2=1.0)
    stale = await marks.expired(older_than=5.0)
    await marks.mark(A, purged_at=9.0)
    assert await marks.forget(stale, older_than=5.0) == 1
    assert await marks.get(A) == Tombstone(A, 9.0) and await marks.get(B) is None


def test_the_port_offers_no_way_to_delete_but_by_name_and_with_the_cut():
    methods = {n for n in vars(ScopeTombstones) if not n.startswith("_")}
    assert methods == {"mark", "get", "expired", "forget"}
    forget = inspect.signature(ScopeTombstones.forget).parameters
    assert all(forget[n].default is inspect.Parameter.empty for n in ("scopes", "older_than"))


# ── the sweep ────────────────────────────────────────────────────────────────────────────

class _Stop(BaseException):
    """Ends the loop from its sleep: not an Exception, so the loop cannot take it for a failure."""


async def _loop(marks, *, ticks=1, **kw) -> "tuple[list, list]":
    told, slept = [], []

    async def sleep(seconds):
        slept.append(seconds)
        if len(slept) == ticks:
            raise _Stop
    with pytest.raises(_Stop):
        await sweep_forever(marks, sleep=sleep, on_tick=told.append, **kw)
    return told, slept


async def test_the_sweep_removes_the_marks_past_their_time_and_no_other(caplog):
    now = time.time()
    marks = await _marks(u1=now - TTL - 60, u2=now - TTL + 60)
    with caplog.at_level(logging.INFO):
        assert await _loop(marks, ticks=2) == ([None, None], [SWEEP_INTERVAL_S] * 2)
    assert await marks.get(A) is None and await marks.get(B) is not None
    assert [r.getMessage() for r in caplog.records] == [
        "event=purge_tombstone_sweep_started ttl_days=7.00 interval_s=21600 riders=-",
        "event=purge_tombstones_swept removed=1"], "a pass that removes nothing says nothing"
    await _loop(marks, ttl_s=60.0)
    assert await marks.get(B) is None


async def test_the_sweep_forgets_with_the_cut_it_found_with():
    """A purge that lands between the two calls rewrites a mark whose name is already in the list."""
    class Race(InMemoryScopeTombstones):
        async def expired(self, *, older_than):
            stale = await super().expired(older_than=older_than)
            self.cuts = [older_than]
            await self.mark(A, purged_at=time.time())
            return stale

        async def forget(self, scopes, *, older_than):
            self.cuts.append(older_than)
            return await super().forget(scopes, older_than=older_than)
    marks = Race()
    await marks.mark(A, purged_at=1.0)
    await _loop(marks)
    assert marks.cuts[0] == marks.cuts[1]
    assert await marks.get(A) is not None, "the mark of somebody who has just asked to be forgotten"


async def test_a_pass_that_fails_is_tried_again_and_the_tick_says_so(caplog):
    with caplog.at_level(logging.WARNING):
        told, _ = await _loop(_Down(), ticks=2)
    assert [type(e) for e in told] == [RuntimeError] * 2
    assert [r.getMessage() for r in caplog.records] == [
        "event=purge_tombstone_sweep_failed error=RuntimeError"] * 2


async def test_riders_run_on_the_same_tick_and_one_that_fails_costs_nobody_else(caplog):
    marks, ran = await _marks(u1=1.0), []

    async def broken(now):
        raise KeyError("x")

    async def receipts(now):
        ran.append(now)
        return 3

    async def idle(now):
        return 0
    with caplog.at_level(logging.INFO):
        told, _ = await _loop(marks, riders=[broken, receipts, idle])
    assert await marks.get(A) is None and abs(ran[0] - time.time()) < 60
    assert [type(e) for e in told] == [KeyError], "a rider that always fails is not hidden"
    said = [r.getMessage() for r in caplog.records]
    assert said[0].endswith("riders=broken,receipts,idle")
    assert said[1:] == ["event=housekeeping_rider_failed rider=broken error=KeyError",
                        "event=housekeeping_rider_swept rider=receipts removed=3",
                        "event=purge_tombstones_swept removed=1"]


async def test_the_first_error_of_a_tick_is_the_one_told():
    async def broken(now):
        raise KeyError("x")
    told, _ = await _loop(_Down(), riders=[broken])
    assert [type(e) for e in told] == [KeyError]


async def test_with_nothing_to_sweep_it_returns_and_with_only_riders_it_runs():
    await asyncio.wait_for(sweep_forever(None), 1)

    async def receipts(now):
        return 0
    assert (await _loop(None, riders=[receipts]))[0] == [None]


async def test_nobody_has_to_listen_to_the_ticks():
    async def sleep(seconds):
        raise _Stop
    with pytest.raises(_Stop):
        await sweep_forever(InMemoryScopeTombstones(), sleep=sleep)


@pytest.mark.parametrize("where", ["marks", "rider", "sleep"])
async def test_a_cancelled_sweep_ends_wherever_it_is(where):
    class Waits(InMemoryScopeTombstones):
        async def expired(self, *, older_than):
            await asyncio.sleep(3600)

    async def waits(now):
        await asyncio.sleep(3600)
    task = asyncio.ensure_future(sweep_forever(
        Waits() if where == "marks" else InMemoryScopeTombstones(),
        riders=[waits] if where == "rider" else []))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
