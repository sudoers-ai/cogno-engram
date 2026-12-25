"""One table of what leaves by age and what stays, read by every store that keeps memories.

``test_retention.py`` follows it over the in-memory store and ``test_retention_postgres.py`` over a
real PostgreSQL. A rule tested on one of them with its own numbers says nothing about the other: here
the rows, the call and the expected answer are the same object, and only the way a row gets its age
differs (:data:`Seed`).

The clock is fixed, so the edge of the window is an instant and not a race. The confidences are exact
in every width of floating point, so a comparison at the ceiling is about the rule and not about the
column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

from cogno_engram.retention import RETENTION_DAYS, retention_scopes, sweep_forever, sweep_once

NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)
A, B = "acme/u1", "acme/u2"
W = RETENTION_DAYS
SECOND = 1 / 86_400


@dataclass(frozen=True)
class Row:
    """A memory, by what the rule reads of it. ``age`` is in days before :data:`NOW`."""

    scope: str
    content: str
    age: float
    confidence: float = 0.25
    category: str = "fact"

    @property
    def created_at(self) -> datetime:
        return NOW - timedelta(days=self.age)


#: How a store is given its rows, age included.
Seed = Callable[[Any, Sequence[Row]], Awaitable[None]]


@dataclass(frozen=True)
class Case:
    rows: "tuple[Row, ...]"
    #: Each armed pass, in order: ``(removed, protected)`` and what every scope holds after it. The
    #: dry pass before them has to give the numbers of the first.
    passes: "tuple[tuple[tuple[int, int], dict[str, set[str]]], ...]"
    scopes: "tuple[str, ...]" = (A,)
    call: "dict[str, Any]" = field(default_factory=dict)


def _guesses(scope: str, many: int) -> "tuple[Row, ...]":
    """That many expired guesses, written newest first; «0» is the oldest."""
    return tuple(Row(scope, str(i), W + 1 + many - i) for i in reversed(range(many)))


CASES: "dict[str, Case]" = {
    "the rule as it ships": Case(
        (Row(A, "old guess", W + 1), Row(A, "old fact", W + 1, 1.0), Row(A, "new guess", W - 1)),
        (((1, 1), {A: {"old fact", "new guess"}}), ((0, 1), {A: {"old fact", "new guess"}}))),
    "the edge of the window": Case(
        (Row(A, "a second over", W + SECOND), Row(A, "to the instant", W),
         Row(A, "a second under", W - SECOND)),
        (((1, 0), {A: {"to the instant", "a second under"}}),)),
    "the edge of the ceiling": Case(
        (Row(A, "under", W + 1, 0.5), Row(A, "at it", W + 1, 0.75), Row(A, "over", W + 1, 0.8125)),
        (((2, 1), {A: {"over"}}),)),
    "a ceiling of zero": Case(
        (Row(A, "worthless", W + 1, 0.0), Row(A, "a guess", W + 1)),
        (((1, 1), {A: {"a guess"}}),), call={"max_confidence": 0}),
    "a window of the caller's": Case(
        (Row(A, "a month and a day", 31), Row(A, "three weeks", 21)),
        (((1, 0), {A: {"three weeks"}}),), call={"days": 30}),
    "a window of half a day": Case(
        (Row(A, "this morning", 0.75), Row(A, "just now", 0.25)),
        (((1, 0), {A: {"just now"}}),), call={"days": 0.5}),
    "every category": Case(
        (Row(A, "a fact", W + 1), Row(A, "a taste", W + 1, category="preference")),
        (((2, 0), {A: set()}),)),
    "a memory from the future": Case(
        (Row(A, "tomorrow", -1), Row(A, "old guess", W + 1)),
        (((1, 0), {A: {"tomorrow"}}),)),
    "only the scopes named": Case(
        (Row(A, "old guess", W + 1), Row(B, "old guess", W + 1)),
        (((1, 0), {A: set(), B: {"old guess"}}),)),
    "no scope named": Case(
        (Row(A, "old guess", W + 1),), (((0, 0), {A: {"old guess"}}),), scopes=()),
    "a scope nobody has": Case(
        (Row(A, "old guess", W + 1),), (((0, 0), {A: {"old guess"}}),), scopes=("acme/nobody",)),
    "a scope is a whole name": Case(
        (Row(A, "x", W + 1), Row("acme/u10", "x", W + 1), Row("acme", "x", W + 1),
         Row("ACME/u1", "x", W + 1), Row("acme/u1/x", "x", W + 1)),
        (((1, 0), {A: set()}),)),
    "a scope is not a pattern": Case(
        (Row(A, "x", W + 1), Row("acme/%", "x", W + 1), Row("acme/_1", "x", W + 1)),
        (((2, 0), {"acme/%": set(), "acme/_1": set()}),), scopes=("acme/%", "acme/_1")),
    "a scope larger than the cap": Case(
        (*_guesses(A, 5), Row(A, "old fact", 9 * W, 1.0)),
        (((2, 1), {A: {"2", "3", "4", "old fact"}}), ((2, 1), {A: {"4", "old fact"}}),
         ((1, 1), {A: {"old fact"}}), ((0, 1), {A: {"old fact"}})), call={"max_per_pass": 2}),
    "what fits goes whole, and the rest of the cap to what does not": Case(
        (*_guesses(A, 4), *_guesses(B, 1)),
        (((3, 0), {A: {"2", "3"}, B: set()}), ((2, 0), {A: set(), B: set()})),
        scopes=(A, B), call={"max_per_pass": 3}),
    "a cap of zero": Case(
        _guesses(A, 2), (((0, 0), {A: {"0", "1"}}),), call={"max_per_pass": 0}),
    "no cap": Case(
        _guesses(A, 5), (((5, 0), {A: set()}),), call={"max_per_pass": None}),
}

#: No list of scopes holds one of these: it is refused, and never read as «every scope».
BLANK_SCOPES = ("", "  ")


async def held(store: Any, scopes: "Sequence[str]") -> "dict[str, set[str]]":
    return {s: {m.content for m in await store.load_memories(s, limit=50)} for s in scopes}


async def follow(store: Any, seed: Seed, case: Case) -> None:
    """The dry number is the armed one, each pass leaves what the table says, and the enumeration
    names exactly the scopes that still hold something."""
    await seed(store, case.rows)
    names = sorted({row.scope for row in case.rows})
    before = {s: {r.content for r in case.rows if r.scope == s} for s in names}
    assert await held(store, names) == before
    assert sorted(await retention_scopes(store)) == names
    assert await sweep_once(store, scopes=case.scopes, now=NOW, **case.call) == case.passes[0][0], "dry"
    assert await held(store, names) == before, "a dry pass touched a row"
    for number, (counted, left) in enumerate(case.passes, 1):
        assert await sweep_once(store, scopes=case.scopes, now=NOW, dry_run=False,
                                **case.call) == counted, f"pass {number}"
        now_held = await held(store, names)
        assert now_held == {**{s: before[s] for s in names if s not in left}, **left}, f"pass {number}"
        assert sorted(await retention_scopes(store)) == sorted(s for s in names if now_held[s])


async def refuse_a_blank_scope(store: Any, seed: Seed, blank: str) -> None:
    await seed(store, _guesses(A, 2))
    for dry in (True, False):
        try:
            await sweep_once(store, scopes=[blank], now=NOW, dry_run=dry)
        except ValueError:
            continue
        raise AssertionError(f"scope {blank!r} was swept")
    assert await held(store, [A]) == {A: {"0", "1"}}


class _Stop(BaseException):
    """Ends the loop from its sleep: not an Exception, so the loop cannot take it for a failure."""


async def loop_over_what_the_store_lists(store: Any, seed: Seed) -> None:
    """The loop a host starts, over the scopes the store itself names, an account that is gone
    included: dry first, which moves nothing, then armed until a scope over the cap is empty."""
    now = datetime.now(timezone.utc)               # the loop reads the clock by itself
    shift = (now - NOW).days                       # so the table's ages are counted from today
    gone = "gone/visitor"
    rows = [Row(r.scope, r.content, r.age - shift, r.confidence)
            for r in (*_guesses(A, 3), Row(A, "old fact", W + 1, 1.0), *_guesses(gone, 1))]
    await seed(store, rows)
    before = await held(store, [A, gone])

    async def passes(many: int, dry_run: Optional[bool]) -> None:
        left = iter(range(many - 1))

        async def sleep(_seconds: float) -> None:
            if next(left, None) is None:
                raise _Stop
        try:
            await sweep_forever(store, list_scopes=lambda: retention_scopes(store), sleep=sleep,
                                dry_run=dry_run, max_per_pass=2)
        except _Stop:
            return
        raise AssertionError("the loop ended by itself")

    await passes(2, None)
    assert await held(store, [A, gone]) == before
    await passes(2, False)
    assert await held(store, [A, gone]) == {A: {"old fact"}, gone: set()}
    assert await retention_scopes(store) == [A]
