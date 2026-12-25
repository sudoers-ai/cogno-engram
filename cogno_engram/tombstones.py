"""cogno_engram.tombstones — the mark a purge leaves, so a writer that arrives later writes nothing.

Erasing somebody is instantaneous. The WRITERS into the same tables are not: each finishes its work
after the moment it writes about. A turn's record commits after its reply is out, a periodic pass
writes when its model calls end, and an idle session is consolidated half an hour after its last turn.
A purge that lands in between reads a table that is truthfully empty, and the row lands a moment later
with nothing left to attach it to. It does not look broken. It looks like data, and it belongs to
somebody who asked to be forgotten.

**The rule.** A purge marks the scope. A writer asks, before it commits, whether the scope was purged
at a moment LATER than the one its own work began at (:func:`purged_since`). If it was, it does not
write.

``since`` is the writer's own start, and it is what makes the mark clear itself: a conversation that
begins after the purge has a later ``since`` and writes normally, with no un-marking step for anybody
to forget. The mark is not a ban on a scope, it is a statement about one instant. Work that starts
other work and does not wait for it must hand its OWN start down: a ``since`` taken when the second
part begins is later than any purge that landed between the two, and refuses nothing.

A tie is refused. The two errors are not symmetric: a memory not written is rebuilt by the next turn,
and a row written past an erasure is permanent and is the very thing being erased.

**Why not write before the reply, or purge twice.** The first buys the race with the time of every
reply and does not reach a writer that has no turn. The second narrows the window, and a narrowed
window counts as closed: a row that lands after the second pass is as orphaned, inside something
marked as fixed.

**A mark speaks for a limited time** (``ttl_s``), applied when it is READ and not only by the sweep: a
sweeper that stopped must not silence a scope for ever. The floor is the latest legitimate writer (the
idle time of a session plus the interval of the pass that consolidates it).

**Marks are read by key and deleted by name.** :class:`ScopeTombstones` answers about ONE scope and
offers no prefix, range or predicate that deletes. The sweep FINDS with a cut and DELETES the list it
got, giving :meth:`ScopeTombstones.forget` the SAME cut: between the two calls a new purge may rewrite
a mark whose scope is still in the list, and that fresh mark protects somebody who has just asked to
be forgotten. The cut can only spare.

**It fails open, and says so.** Marks that cannot be read answer "not purged". This is the opposite of
the tie, because the reach is the opposite: a tie is one row of one person, an outage decides for
everybody at once, and a guard that failed closed would switch memory off for a rare race.

**What it does not reach.** A writer with no prior work to anchor a ``since`` to can only pass "now",
which no mark refuses. Guarding it would be a call that always answers the same.

The store that keeps the marks is the caller's: the port is :class:`ScopeTombstones`, and
:class:`InMemoryScopeTombstones` is the one for tests and development.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (Any, Awaitable, Callable, Collection, Iterator, Optional, Protocol, Sequence,
                    runtime_checkable)

from cogno_engram.write_loss import scope_digest

logger = logging.getLogger("cogno_engram.tombstones")

__all__ = [
    "DEFAULT_TTL_DAYS", "SWEEP_INTERVAL_S", "Tombstone", "ScopeTombstones", "InMemoryScopeTombstones",
    "ttl_seconds", "refuses", "as_epoch", "purged_since",
    "turn_began", "turn_began_at", "purged_during_turn", "sweep_forever",
]

#: Days a mark speaks for, when the caller says nothing.
DEFAULT_TTL_DAYS = 7.0

#: How often :func:`sweep_forever` runs. Loose on purpose: a mark past its TTL already refuses nothing.
SWEEP_INTERVAL_S = 6 * 3600.0


def ttl_seconds(days: Any = None) -> float:
    """How long a mark speaks, in seconds, from a configured number of days (a string will do).

    It never raises: a blank, a typo or a number that is not positive gives :data:`DEFAULT_TTL_DAYS`.
    A zero taken literally would disarm every mark and look exactly like the feature working."""
    try:
        value = float(str(days).strip())
    except (TypeError, ValueError):
        return DEFAULT_TTL_DAYS * 86400.0
    return (value if value > 0 else DEFAULT_TTL_DAYS) * 86400.0


@dataclass(frozen=True)
class Tombstone:
    """One scope, and the instant it was purged: wall clock (``time.time()``), the clock a turn's
    start is taken from, because the two are compared."""

    scope: str
    purged_at: float


@runtime_checkable
class ScopeTombstones(Protocol):
    """Where the marks are kept. ``mark`` is the purge's, ``get`` is every writer's, ``expired`` and
    ``forget`` are the sweep's. There is no other way to delete one."""

    async def mark(self, scope: str, *, purged_at: float) -> None:
        """Record that ``scope`` was purged at ``purged_at``. A scope purged twice keeps the LATER
        instant: that is the one a writer has to clear. A blank scope is a ``ValueError``: it names
        nobody, so a purge that reached here with one has marked nothing and must not think it did."""
        ...

    async def get(self, scope: str) -> "Optional[Tombstone]":
        """The mark of exactly this scope, or ``None``. It is on the write path of every turn, so it
        has to be ONE row by primary key."""
        ...

    async def expired(self, *, older_than: float) -> "list[str]":
        """The scopes whose mark is older than ``older_than``. A READ, and the only predicate."""
        ...

    async def forget(self, scopes: "Sequence[str]", *, older_than: float) -> int:
        """Delete, of these marks named one by one, the ones that are STILL older than
        ``older_than`` (the cut :meth:`expired` used), and answer how many. An empty list touches
        nothing, whatever the cut: it never means "all"."""
        ...


def refuses(mark: "Optional[Tombstone]", *, since: float, now: float, ttl_s: float) -> bool:
    """Does ``mark`` refuse a write whose work began at ``since``? Pure, and the whole decision.

    No mark, a mark past its TTL and a mark OLDER than the writer's start do not refuse. Otherwise the
    purge landed inside this writer's work, which is the race."""
    if mark is None:
        return False
    if now - mark.purged_at > ttl_s:
        return False
    return mark.purged_at >= since


def as_epoch(value: Any) -> "Optional[float]":
    """A ``datetime`` or a number as the wall-clock float a mark uses. A naive ``datetime`` is read as
    UTC, the one reading that does not depend on the machine's zone.

    ``None`` when the value cannot be dated. The CALLER decides what that means, because no default is
    safe for all: a background writer that cannot date its session should take the earliest moment (a
    live mark refuses), and a turn that cannot date itself should take now."""
    if isinstance(value, datetime):
        at = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return at.timestamp()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


#: Told when a mark could not be read. See :func:`purged_since`.
OnUnavailable = Callable[[BaseException], None]


def _unavailable(exc: BaseException, told: "Optional[OnUnavailable]") -> None:
    if told is not None:
        try:
            told(exc)
            return
        except Exception:  # noqa: BLE001 — the guard answers whatever its listener does
            pass
    logger.warning("event=purge_mark_read_failed error=%s", type(exc).__name__)


async def purged_since(tombstones: "Optional[ScopeTombstones]", scope: str, *, since: float,
                       now: "Optional[float]" = None, ttl_s: "Optional[float]" = None,
                       on_unavailable: "Optional[OnUnavailable]" = None) -> bool:
    """*Was ``scope`` purged after ``since``?* The one call every writer makes. It never raises.

    ``tombstones=None`` (nobody wired this) answers ``False``. A store that raises also answers
    ``False``, and the exception goes to ``on_unavailable``, for a caller that counts its
    degradations; without one it is a WARNING, ``event=purge_mark_read_failed``. ``ttl_s=None`` is
    :data:`DEFAULT_TTL_DAYS`."""
    if tombstones is None:
        return False
    try:
        mark = await tombstones.get(scope)
    except Exception as exc:  # noqa: BLE001 — a guard must never be the reason a turn dies
        _unavailable(exc, on_unavailable)
        return False
    return refuses(mark, since=since, now=(time.time() if now is None else now),
                   ttl_s=(ttl_seconds() if ttl_s is None else ttl_s))


# ── the instant this turn began, for a writer too deep to be handed it ───────────────────────
# Some writers are several calls away from whoever knows when the turn began, and are shared by every
# concurrent turn. The instant reaches them through a context variable: one copy per task, set around
# the turn and put back when it ends.

_turn_began: "contextvars.ContextVar[Optional[float]]" = contextvars.ContextVar(
    "cogno_engram_turn_began", default=None)

#: The paths that already said, in THIS process, that they ran without the instant. Once and not per
#: turn: the line states a fact about the path, and repeating it teaches people not to read it. A test
#: that expects the line empties it first.
UNARMED_SAID: "set[str]" = set()


@contextmanager
def turn_began(at: float) -> "Iterator[float]":
    """Set the instant THIS turn began, for as long as it lasts. Always put back: an instant that
    outlived its turn would make the next one answer for it."""
    token = _turn_began.set(float(at))
    try:
        yield float(at)
    finally:
        _turn_began.reset(token)


def turn_began_at() -> "Optional[float]":
    """The instant :func:`turn_began` set, or ``None``."""
    return _turn_began.get()


def _word(name_of: "Callable[[str], str]", scope: str) -> str:
    """What the caller's function says of a scope. A guard never raises, and a scope is never logged
    in the place of the word that was to stand for it."""
    try:
        return name_of(scope)
    except Exception:  # noqa: BLE001
        return "?"


async def purged_during_turn(tombstones: "Optional[ScopeTombstones]", scope: str, *, path: str,
                             paths: "Collection[str]", ttl_s: "Optional[float]" = None,
                             tenant_of: "Optional[Callable[[str], str]]" = None,
                             scope_sha: "Callable[[str], str]" = scope_digest,
                             on_unavailable: "Optional[OnUnavailable]" = None) -> bool:
    """*Was the scope purged after THIS turn began?* :func:`purged_since` with the instant of
    :func:`turn_began`. It never raises.

    ``path`` says which writer is asking and ``paths`` is the closed set of them: anything else is
    logged as ``unknown``, so no text of a person reaches the line through it.

    **With no instant it refuses nothing, and says so** (``event=purge_guard_unarmed``, once per
    process and path): answering "no" in silence would make a guard that is not armed look like one
    that passed. When it refuses it logs ``event=write_withheld_after_purge`` with the path and the
    digest of the scope, and with the tenant when ``tenant_of`` says how to read one out of a scope,
    which this library never parses."""
    name = path if path in paths else "unknown"
    began = turn_began_at()
    if began is None:
        if name not in UNARMED_SAID:
            UNARMED_SAID.add(name)
            logger.warning("event=purge_guard_unarmed path=%s", name)
        return False
    if not await purged_since(tombstones, scope, since=began, ttl_s=ttl_s,
                              on_unavailable=on_unavailable):
        return False
    tenant = "" if tenant_of is None else f" tenant={_word(tenant_of, scope)}"
    digest = _word(scope_sha, scope)
    logger.warning("event=write_withheld_after_purge path=%s%s scope_sha=%s", name, tenant, digest)
    return True


# ── the sweep ────────────────────────────────────────────────────────────────────────────────

async def sweep_forever(tombstones: "Optional[ScopeTombstones]", *,
                        interval_s: float = SWEEP_INTERVAL_S,
                        ttl_s: "Optional[float]" = None,
                        sleep: "Optional[Callable[[float], Awaitable[Any]]]" = None,
                        riders: "Sequence[Callable[[float], Awaitable[int]]]" = (),
                        on_tick: "Optional[Callable[[Optional[BaseException]], None]]" = None,
                        ) -> None:
    """Delete the marks past their TTL, forever. A pass that fails is tried again on the next tick.

    There is no dry run and no switch, unlike ``retention.sweep_forever``: a mark is a timestamp about
    an erasure that already happened, so there is no decision to approve, and a table of marks nobody
    cleans is the cost. With no store and no riders there is nothing to sweep and it returns.

    ``riders`` are other housekeeping of the SAME kind on the same tick: async functions ``(now) ->
    rows removed``, each deleting rows whose lifetime is over. One that fails stops neither the marks
    nor the others. ``on_tick(error)`` is told how each tick ended: ``None`` when every part did well,
    else the FIRST error, so a rider that always fails is not hidden behind a sweep that works."""
    if tombstones is None and not riders:
        return

    def _told(error: "Optional[BaseException]") -> None:
        if on_tick is not None:
            on_tick(error)
    nap = sleep or asyncio.sleep
    window = ttl_seconds() if ttl_s is None else ttl_s
    # The window is in the start line because the passes are silent for a week.
    logger.info("event=purge_tombstone_sweep_started ttl_days=%.2f interval_s=%.0f riders=%s",
                window / 86400.0, interval_s,
                ",".join(getattr(r, "__name__", "?") for r in riders) or "-")
    while True:
        first_error: "Optional[BaseException]" = None
        for ride in riders:
            try:
                removed = await ride(time.time())
                if removed:
                    logger.info("event=housekeeping_rider_swept rider=%s removed=%d",
                                getattr(ride, "__name__", "?"), removed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — one rider must not cost the tick
                first_error = first_error or exc
                logger.warning("event=housekeeping_rider_failed rider=%s error=%s",
                               getattr(ride, "__name__", "?"), type(exc).__name__)
        if tombstones is not None:
            try:
                # ONE cut for the finding and the deleting (see the module docstring): taken again for
                # `forget`, it would reopen the window it closes.
                cut = time.time() - window
                stale = await tombstones.expired(older_than=cut)
                gone = await tombstones.forget(stale, older_than=cut) if stale else 0
                if gone:
                    logger.info("event=purge_tombstones_swept removed=%d", gone)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — a housekeeping loop must not die on one pass
                first_error = first_error or exc
                logger.warning("event=purge_tombstone_sweep_failed error=%s", type(exc).__name__)
        _told(first_error)
        await nap(interval_s)


class InMemoryScopeTombstones:
    """The marks in a dict, for tests and development."""

    def __init__(self) -> None:
        self._marks: "dict[str, float]" = {}

    async def mark(self, scope: str, *, purged_at: float) -> None:
        if not scope or not scope.strip():
            raise ValueError("scope must be a non-empty string (a mark names whom it protects)")
        self._marks[scope] = max(self._marks.get(scope, 0.0), float(purged_at))

    async def get(self, scope: str) -> "Optional[Tombstone]":
        at = self._marks.get(scope)
        return None if at is None else Tombstone(scope=scope, purged_at=at)

    async def expired(self, *, older_than: float) -> "list[str]":
        return [s for s, at in self._marks.items() if at < older_than]

    async def forget(self, scopes: "Sequence[str]", *, older_than: float) -> int:
        gone = 0
        for scope in scopes:
            at = self._marks.get(scope)
            if at is not None and at < older_than:
                del self._marks[scope]
                gone += 1
        return gone
