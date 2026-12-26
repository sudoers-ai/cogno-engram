"""The rows of a profile, out of the library's own store in memory."""

from __future__ import annotations

import pytest

from cogno_engram import portraits as p
from cogno_engram.adapters.in_memory import InMemoryStore

from portraits_support import scope_of, turn


async def store_of(*scopes):
    store = InMemoryStore()
    for scope in scopes:
        for n in (1, 2, 3):
            await store.save_turn_trace(turn(n, scope=scope, session=f"s-{scope}"))
        await store.close_session(f"s-{scope}", summary=f"spoke to {scope}", scope=scope)
    return store


async def test_a_history_is_of_one_scope_and_not_of_what_is_under_it_or_beside_it():
    store = await store_of("acme/p-17", "acme/p-17/notes", "acme/p-170", "acme-2/p-17", "acme")
    history = await p.stored_history(store, scope_of=scope_of, turns=50, sessions=5)("acme", "p-17")
    assert (history.company, history.person, history.asked, history.baseline) == ("acme", "p-17", 50, None)
    assert {row.scope for row in history.turns} == {row.scope for row in history.recaps} == {"acme/p-17"}
    assert sorted(row.turn_n for row in history.turns) == [1, 2, 3]
    assert [row.summary for row in history.recaps] == ["spoke to acme/p-17"]


async def test_it_asks_for_no_more_than_it_was_told_to():
    class Store:
        asked = []

        async def admin_traces(self, scope, *, limit):
            self.asked.append(("traces", scope, limit))
            return [], 0

        async def recent_sessions(self, scope, *, limit):
            self.asked.append(("sessions", scope, limit))
            return []

    async def neutral(company, person):
        return {"valence_ema": 0.5, "n": 9, "of": (company, person)}
    history = await p.stored_history(Store(), scope_of=scope_of, turns=7)("acme", "p-17")
    assert Store.asked == [("traces", "acme/p-17", 7)] and list(history.recaps) == []
    history = await p.stored_history(Store(), scope_of=scope_of, turns=7, sessions=2, baseline_of=neutral)(
        "acme", "p-17")
    assert Store.asked[1:] == [("traces", "acme/p-17", 7), ("sessions", "acme/p-17", 2)]
    assert history.baseline["of"] == ("acme", "p-17")


@pytest.mark.parametrize("scope", [lambda *a: "", lambda *a: " ", lambda *a: None, lambda *a: 1 / 0],
                         ids=["empty", "blanks", "none", "it fails"])
async def test_a_person_with_no_scope_is_not_everybody(scope):
    store = await store_of("acme/p-17")
    with pytest.raises(p.PortraitRefused) as refused:
        await p.stored_history(store, scope_of=scope, turns=5)("acme", "p-17")
    assert refused.value.reason == "rows_unreadable" and refused.value.__context__ is None


@pytest.mark.parametrize("over", [{"turns": 0}, {"turns": 1001}, {"turns": True}, {"sessions": -1}, {"sessions": 101}],
                         ids=["no turn", "too many turns", "a yes", "less than none", "too many sessions"])
async def test_how_much_is_read_has_an_end(over):
    p.stored_history(InMemoryStore(), scope_of=scope_of, turns=1000, sessions=100)
    p.stored_history(InMemoryStore(), scope_of=scope_of, turns=1, sessions=0)
    with pytest.raises(ValueError):
        p.stored_history(InMemoryStore(), scope_of=scope_of, **{"turns": 5, **over})
    for whose in (("", "p-17"), ("acme", "")):
        with pytest.raises(p.PortraitRefused):
            await p.stored_history(InMemoryStore(), scope_of=scope_of, turns=5)(*whose)
