"""cogno_engram.retention — inferences older than the window leave, on a tick of their own.

``maintenance.prune_memories`` is the deletion; this is what calls it: which scopes, how much in one
pass, and a loop that says what it is about to do. The caller starts the loop and owns its cadence;
nothing runs because this module was imported.

**Dry by default, everywhere.** Retention is irreversible, and whoever approves it should approve a
NUMBER, not learn it by watching rows go. Dry, a pass counts with the same predicate that would
delete. Arming is ``dry_run=False``, written by the caller; no environment variable is read here.
Only the literal ``False`` arms: ``None``, ``0``, an empty string and anything else are a dry run,
because a setting that came out blank is not a decision to delete.

**Five things stand between a mistake and a loss**, and each has a test:

* *A scope is named, always.* A pass visits the scopes it is given and no other; an empty list deletes
  nothing, and a blank scope is refused by the store, never read as "every scope".
* *A rule that is one.* A window that is not a positive number, or a ceiling that would let a
  confirmed fact through, is a ``ValueError`` before anything is counted.
* *The confidence ceiling.* Without it this deletes a CONFIRMED fact because it is old, which is data
  loss wearing the word "cleanup". A pass answers how many the ceiling protected, because "would
  remove 400" does not tell a guard that works from one that never engaged.
* *The cap per pass.* The window is computed from a clock that comes from outside. A wrong clock, or a
  subtraction inverted in a refactor, makes it cover everything, and an unbounded delete obeys. The
  cap turns that into a visible incident: the pass stops, says how many rows are left, and the next
  one goes on with them. A scope larger than the cap leaves in as many passes as it takes, the oldest
  rows first.
* *One predicate.* The count and the deletion are one call of the store with one flag between them, so
  they cannot disagree.

**A schedule of its own.** Hung on a consolidation loop that a deployment may leave off, a retention
promise depends on a switch that has nothing to do with it, and is quietly not kept.

**It says the rule when it starts, and every pass, even at zero.** A window of months removes nothing
for months, and a silent sweep cannot be told from one that never ran.

Other tables of the caller's may leave on the same tick (:class:`Companion`). They share when it runs
and the one mode, DRY or ARMED. The window, the ceiling and the cap are the memories' alone.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Protocol, Sequence

from cogno_engram.maintenance import memory_scopes, prune_memories

logger = logging.getLogger("cogno_engram.retention")

__all__ = [
    "RETENTION_DAYS", "RETENTION_MAX_CONFIDENCE", "SWEEP_INTERVAL_S", "FAILURES_BEFORE_ERROR",
    "MAX_REMOVED_PER_PASS", "Companion", "retention_scopes", "sweep_once", "sweep_forever",
]

#: The default window. Long enough that somebody who comes back is still remembered.
RETENTION_DAYS = 120

#: The default ceiling: only what is held at or below this confidence may leave by age.
RETENTION_MAX_CONFIDENCE = 0.75

#: Daily. The window is months: finer buys nothing, coarser lets an expired row outlive its promise.
SWEEP_INTERVAL_S = 24 * 60 * 60.0

#: After this many failed passes in a row the line is an ERROR: a fault that never heals must stop
#: looking like a blip. One pass that completes resets the count.
FAILURES_BEFORE_ERROR = 3

#: The most one pass removes. Meeting it in steady state is itself a signal: the rule is catching more
#: than it should.
MAX_REMOVED_PER_PASS = 500


class _Run(Protocol):
    def __call__(self, *, dry_run: bool) -> "Awaitable[int]": ...


@dataclass(frozen=True)
class Companion:
    """Rows of the caller's that leave on the same tick, under the same DRY or ARMED.

    One mode for all of them on purpose: what waits for approval is the DECISION to delete, and with
    two switches somebody arms one and reads ``mode=ARMED`` over a half that deletes nothing.

    **The mode is all it shares with the memories.** ``days``, ``max_confidence`` and
    ``max_per_pass`` do not reach it: it runs once per pass, also in a pass that stopped at its cap,
    and what it removes is not counted against that cap. A companion that needs a window or a limit
    of its own keeps it inside ``run``, and says it in ``rule``."""

    #: Names it in both lines: ``applies_to=memories+<name>`` and ``<name>_removed=``. A word, never
    #: text somebody wrote.
    name: str
    #: ``await run(dry_run=...)`` answers how many rows went, or would go. It is always handed the
    #: literal ``True`` or ``False``. The count has to come from the predicate that deletes.
    run: _Run
    #: What the start line says of its rule, as ``key=value`` words (``"media_hours=24"``). A companion
    #: with no confidence ceiling should say that here: a reader who sees ``protected=`` beside it
    #: would otherwise read a guard that failed.
    rule: str = ""


async def retention_scopes(store: Any) -> "list[str]":
    """EVERY scope that holds a memory, including the ones no account owns any more.

    Asked of the memories and not of a list of accounts: a scope whose account is gone is the one
    nobody else will ever visit, and visitors who never registered have the least reason to be kept.

    The line COUNTS. The keys name who exists, across every account, so the list is never logged."""
    out = list(await memory_scopes(store))
    logger.info("event=memory_retention_scopes scopes=%d source=memories_table", len(out))
    return out


def _window(days: Any, max_confidence: Any, max_per_pass: Any) -> timedelta:
    """The window of a rule that can be followed, or ``ValueError``.

    A blank setting read as zero days, or as no ceiling, is not a wide rule: it is another rule, under
    which this week's memories or the confirmed facts leave. A ceiling of 1 is refused with them,
    because it protects nothing."""
    try:
        window = timedelta(days=days)
    except (TypeError, ValueError, OverflowError):
        window = timedelta(0)
    if isinstance(days, bool) or window <= timedelta(0):
        raise ValueError("days must be a positive number of days")
    if (isinstance(max_confidence, bool) or not isinstance(max_confidence, (int, float))
            or not 0 <= max_confidence < 1):
        raise ValueError("max_confidence must be a number from 0 up to, and not including, 1")
    if max_per_pass is not None and (isinstance(max_per_pass, bool)
                                     or not isinstance(max_per_pass, int) or max_per_pass < 0):
        raise ValueError("max_per_pass must be a whole number, or None for no cap")
    return window


async def sweep_once(store: Any, *, scopes: "Sequence[str]", dry_run: bool = True,
                     days: int = RETENTION_DAYS,
                     max_confidence: float = RETENTION_MAX_CONFIDENCE,
                     max_per_pass: "Optional[int]" = MAX_REMOVED_PER_PASS,
                     now: "Optional[datetime]" = None) -> "tuple[int, int]":
    """One pass over ``scopes``: ``(removed or would be, protected by the ceiling)``.

    It deletes only when ``dry_run`` is the literal ``False``. ``days`` is a positive number and
    ``max_confidence`` a number from 0 up to, and not including, 1; anything else is a
    ``ValueError``.

    The second number is the same predicate asked WITHOUT the ceiling, minus the first: what the
    ceiling saved, and the only way to tell a live guard from a decorative one.

    ``max_per_pass`` is honoured exactly. The size of a scope is asked before acting: the ones that
    fit in the budget go whole, in the order given, and what is left of it is then spent on the ones
    that do not, the oldest rows first (the store's ``limit``). So a scope larger than the cap leaves
    in parts, each pass going on from where the last one stopped. What a pass left is counted in a
    WARNING, ``event=memory_retention_capped``; a ``left=`` that grows says that more falls due in one
    interval than the cap lets go. ``None`` takes the cap off."""
    older_than = _window(days, max_confidence, max_per_pass)
    dry = dry_run is not False
    when = now or datetime.now(timezone.utc)
    acted = 0
    protected = 0
    waiting: "list[tuple[str, int]]" = []
    for scope in scopes:
        # Always dry: this is the "what would go without the ceiling" half, and it must never be the
        # call that deletes.
        without_ceiling = await prune_memories(store, scope, older_than=older_than, now=when,
                                               dry_run=True)
        would = await prune_memories(store, scope, older_than=older_than,
                                     max_confidence=max_confidence, now=when, dry_run=True)
        protected += max(0, without_ceiling - would)
        if max_per_pass is not None and acted + would > max_per_pass:
            waiting.append((scope, would))
            continue
        if dry:
            acted += would
            continue
        acted += await prune_memories(store, scope, older_than=older_than,
                                      max_confidence=max_confidence, now=when, dry_run=False)
    cap = max_per_pass or 0             # `waiting` holds something only under a cap
    left = 0
    for scope, would in waiting:
        went = max(0, min(would, cap - acted))
        if went > 0 and not dry:
            went = await prune_memories(store, scope, older_than=older_than, dry_run=False,
                                        max_confidence=max_confidence, now=when, limit=went)
        acted += went
        left += max(0, would - went)
    if left:
        logger.warning("event=memory_retention_capped cap=%d acted=%d left=%d — the pass stopped at "
                       "its cap%s; in steady state this should NOT happen", cap, acted, left,
                       " and the next one goes on with what is left" if acted and not dry else "")
    return acted, protected


def _class_name(exc: BaseException) -> str:
    return type(exc).__name__


async def sweep_forever(store: Any, *, list_scopes: "Callable[[], Any]",
                        dry_run: bool = True,
                        days: int = RETENTION_DAYS,
                        max_confidence: float = RETENTION_MAX_CONFIDENCE,
                        max_per_pass: "Optional[int]" = MAX_REMOVED_PER_PASS,
                        interval_s: float = SWEEP_INTERVAL_S,
                        companions: "Sequence[Companion]" = (),
                        sleep: "Optional[Callable[[float], Any]]" = None,
                        on_tick: "Optional[Callable[[Optional[BaseException]], None]]" = None,
                        error_class: "Callable[[BaseException], str]" = _class_name) -> None:
    """Run :func:`sweep_once` forever, and SAY THE RULE when it starts: the mode, the window, the
    ceiling, and every companion's own words.

    ``list_scopes`` is asked on every pass and may be sync or async; ``lambda:
    retention_scopes(store)`` is the whole store. ``on_tick(error)`` is told how each pass ended
    (``None`` = well). ``error_class`` names an exception in the log: a class, never its message.

    A pass that fails does not stop the loop. The companions run after the memories, in order, and one
    that fails fails the pass. A rule :func:`sweep_once` would refuse is refused here before the first
    line, so the loop never says a rule it cannot follow."""
    _window(days, max_confidence, max_per_pass)
    dry = dry_run is not False

    async def _scopes() -> "list[str]":
        got = list_scopes()
        return list(await got) if inspect.isawaitable(got) else list(got)

    mode = "DRY" if dry else "ARMED"
    verb = "would_remove" if dry else "removed"
    names = "".join(f"+{c.name}" for c in companions)
    rules = "".join(f" {c.rule}" for c in companions if c.rule)
    logger.info("event=memory_retention_started mode=%s applies_to=memories%s days=%s "
                "max_confidence=%s%s interval_s=%s",
                mode, names, days, max_confidence, rules, interval_s)
    nap = sleep or asyncio.sleep
    failures = 0
    while True:
        try:
            scopes = await _scopes()
            acted, protected = await sweep_once(store, scopes=scopes, dry_run=dry, days=days,
                                                max_confidence=max_confidence,
                                                max_per_pass=max_per_pass)
            # Each companion under its OWN name and outside the pair: `protected` is the ceiling of
            # the memories, and a zero there for a table that has no ceiling would look like a guard
            # that failed.
            others = "".join([f" {c.name}_{verb}={await c.run(dry_run=dry)}" for c in companions])
            logger.info("event=memory_retention_swept mode=%s scopes=%d %s=%d protected=%d%s",
                        mode, len(scopes), verb, acted, protected, others)
            failures = 0
            if on_tick is not None:
                on_tick(None)
        except Exception as exc:  # noqa: BLE001 — retention must not take the process down
            failures += 1
            if on_tick is not None:
                on_tick(exc)
            named = error_class(exc)
            level = logging.ERROR if failures >= FAILURES_BEFORE_ERROR else logging.WARNING
            logger.log(level, "event=memory_retention_failed consecutive=%d threshold=%d error=%s",
                       failures, FAILURES_BEFORE_ERROR, named)
        await nap(interval_s)
