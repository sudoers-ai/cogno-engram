"""The rows of a profile, out of the library's own store in memory."""

from __future__ import annotations

import pytest

from cogno_engram import portraits as p
from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.portraits import history as reader

from portraits_support import Desk, profile_answer, scope_of, turn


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


async def busy_store(own: int, under: int) -> InMemoryStore:
    """``own`` turns of the person, and ``under`` newer ones under their scope."""
    store = InMemoryStore()
    store._traces = [turn(n, scope="acme/p-17") for n in range(1, own + 1)]
    store._traces += [turn(own + n, scope="acme/p-17/notes", session="s2") for n in range(1, under + 1)]
    return store


@pytest.mark.parametrize("own, under, turns, found", [
    (5, 50, 50, [1, 2, 3, 4, 5]), (5, 50, 2, [4, 5]), (5, 2500, 3, [3, 4, 5]), (0, 50, 50, []), (3, 0, 3, [1, 2, 3]),
], ids=["they fill the first page", "fewer were asked for", "many pages", "none of their own", "a page that ends just there"])
async def test_what_is_under_the_scope_does_not_take_the_place_of_the_person_s_turns(own, under, turns, found):
    history = await p.stored_history(await busy_store(own, under), scope_of=scope_of, turns=turns)("acme", "p-17")
    assert sorted(row.turn_n for row in history.turns) == found and history.cut is False
    assert {row.scope for row in history.turns} <= {"acme/p-17"}


async def test_it_reads_no_more_when_it_has_what_it_was_asked_for():
    store, asked = await busy_store(9, 2), []

    class Counted:
        async def admin_traces(self, scope, **page):
            asked.append(page)
            return await store.admin_traces(scope, **page)
    for turns, pages in ((3, [{"limit": 3}, {"limit": 1000, "offset": 3}]), (20, [{"limit": 20}])):
        assert len((await p.stored_history(Counted(), scope_of=scope_of, turns=turns)("acme", "p-17")).turns) == min(turns, 9)
        assert asked == pages
        asked.clear()
    store._traces = [row for row in store._traces if row.scope == "acme/p-17"]
    assert len((await p.stored_history(Counted(), scope_of=scope_of, turns=3)("acme", "p-17")).turns) == 3
    assert asked == [{"limit": 3}]                    # a full page of the person's own: there may be more, and none is wanted


async def test_a_reading_that_stops_before_the_end_says_so_and_so_does_the_portrait(monkeypatch):
    monkeypatch.setattr(reader, "MAX_TRACES_READ", 60)
    answers = {}
    for under in (40, 54, 56, 60, 200):               # with these many the five of the person are read, or not
        read = p.stored_history(await busy_store(5, under), scope_of=scope_of, turns=10)
        desk = Desk(profile_answer(), kind=p.PROFILE)
        history, out = await read("acme", "p-17"), await desk.write(read)
        answers[under] = len(history.turns), history.cut, out.withheld, bool(out)
        assert out.counts["turns"] == len(history.turns)
    said = ("turns:cut",)
    assert answers == {40: (5, False, (), True), 54: (5, False, (), True), 56: (4, True, said, True),
                       60: (0, True, said, False), 200: (0, True, said, False)}


async def test_a_portrait_of_all_the_turns_is_not_served_for_one_of_some():
    desk = Desk(profile_answer(), profile_answer(), kind=p.PROFILE)

    def read(cut):
        async def history(company, person):
            return p.History(company, person, [turn(1)], cut=cut)
        return history
    assert [(out.cached, out.withheld) for out in [await desk.write(read(cut)) for cut in (True, True, False)]] == [
        (False, ("turns:cut",)), (True, ("turns:cut",)), (False, ())]


async def test_a_turn_that_arrives_between_two_pages_is_not_read_twice():
    store, asked = await busy_store(3, 12), []

    class Moving:
        async def admin_traces(self, scope, *, limit, offset=0):
            asked.append((limit, offset))
            found = await store.admin_traces(scope, limit=limit, offset=offset)
            store._traces.append(turn(100 + len(asked), scope="acme/p-17/notes", session="s2"))
            return found
    history = await p.stored_history(Moving(), scope_of=scope_of, turns=13)("acme", "p-17")
    assert asked == [(13, 0), (1000, 13)]             # the last one of the first page is the first one of the second
    assert sorted(row.turn_n for row in history.turns) == [1, 2, 3]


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
