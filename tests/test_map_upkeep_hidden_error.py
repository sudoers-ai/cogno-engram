"""``map_upkeep`` and a carrier that hides an error of the server.

The copy, the trail and the directory are the caller's, and they run on the connection of the change. One that meets an
error there and answers as if nothing had happened leaves a transaction the server has given up: its COMMIT undoes
everything and raises nothing. No step may call that done."""

from __future__ import annotations

import pytest

from cogno_engram.map_upkeep import LimitRules, Marks, UndoRows, UpkeepRefused, cleanup, erase_contact, purge_listed
from cogno_engram.map_upkeep import set_verdict, trim

from map_upkeep_support import COPY_TABLE, NOW, Book, LinesTrail, LostTransaction, parts
from test_map_upkeep_locks import busy_graph

CLOCK, ACTOR = NOW.timestamp(), {"actor": "kim"}
LIMITS = LimitRules(marks=Marks(prefix="_heard_by_", company="_everyone"), subject_types=("CONCEPT",), stale_days=20)


class Hides:
    """``carrier``, which does all it is asked to. The ``at``-th time ``method`` is asked, one more statement of its own
    fails, and it says nothing of it."""

    def __init__(self, carrier, method, at):
        self.carrier, self.method, self.at, self.asked, self.lost = carrier, method, at, 0, False

    def __getattr__(self, name):
        real = getattr(self.carrier, name)
        if name != self.method:
            return real

        async def hiding(conn, *args, **kw):
            answer = await real(conn, *args, **kw)
            self.asked += 1
            if self.asked == self.at:
                with pytest.raises(Exception, match="nowhere"):
                    await conn.execute("SELECT label FROM nowhere")
                self.lost = conn.lost                      # a statement of its own, before the change, loses nothing
            return answer
        return hiding


def run(step, graph, code, copy, trail, directory):
    p, by = parts(trail, copy=copy, directory=directory), {"trail": trail, **ACTOR}
    return {
        "apply": lambda: cleanup.apply(graph, "acme", code, p, now=CLOCK, **ACTOR),
        "simulate": lambda: cleanup.simulate(graph, "acme", p, now=CLOCK),
        "undo": lambda: cleanup.undo(graph, "acme", p, **ACTOR),
        "limit": lambda: trim(graph, "acme", {"a": 1}, rules=LIMITS, copy=copy, now=NOW, **by),
        "listed": lambda: purge_listed(graph, "acme", ["identity:ada"], prefix="ada", copy=copy, **by),
        "erase": lambda: erase_contact(graph, "acme", ["ada"], name="Ada Quill", copy=copy, **by),
        "wrong": lambda: set_verdict(graph, "acme", graph.edges[0], False, **by),
        "right": lambda: set_verdict(graph, "acme", graph.edges[0], True, **by),       # it already is: only the trail says it
    }[step]()


@pytest.mark.parametrize("step, carrier, method, reason", [
    ("simulate", "trail", "marked_right", "unreadable"), ("simulate", "directory", "shared_names", "unreadable"),
    ("apply", "trail", "marked_right", "unreadable"), ("apply", "directory", "shared_names", "unreadable"),
    ("apply", "copy", "keep", "copy_failed"), ("apply", "copy", "held", "copy_failed"),
    ("apply", "trail", "record", "trail_failed"),
    ("undo", "trail", "record", "trail_failed"), ("undo", "copy", "drop", "copy_failed"),
    ("limit", "trail", "marked_right", "unreadable"), ("limit", "copy", "held", "copy_failed"),
    ("limit", "trail", "record", "trail_failed"),
    ("listed", "copy", "held", "copy_failed"), ("listed", "trail", "record", "trail_failed"),
    ("erase", "trail", "record", "trail_failed"), ("erase", "copy", "forget_contact", "copy_failed"),
    ("wrong", "trail", "record", "trail_failed"), ("right", "trail", "record", "trail_failed")])
async def test_a_change_the_server_gave_up_is_never_answered_as_done(step, carrier, method, reason):
    at, refused = 0, 0
    while True:
        at += 1
        graph, code = await busy_graph()
        carriers = {"copy": UndoRows(COPY_TABLE), "trail": LinesTrail(),
                    "directory": Book({"acme": {"ada": "Ada Quill", "ben": "Ben Osei"}})}
        hides = carriers[carrier] = Hides(carriers[carrier], method, at)
        before, answer = graph.everything(), None
        try:
            answer = await run(step, graph, code, **carriers)
        except UpkeepRefused as refusal:
            assert refusal.reason == reason and hides.lost
            refused += 1
        if hides.lost:
            assert answer is None and graph.everything() == before
        elif hides.asked < at:
            break                                          # it was not asked that many times: every one was tried
    assert refused and answer is not None


async def test_an_error_kept_inside_a_savepoint_of_the_carrier_costs_nothing():
    """The way for a carrier to go on without what failed."""
    class Forgiving(LinesTrail):
        async def record(self, conn, entry):
            with pytest.raises(Exception, match="nowhere"):
                async with conn.transaction():
                    await conn.execute("SELECT label FROM nowhere")
            return await super().record(conn, entry)

    graph, _ = await busy_graph()
    out = await run("erase", graph, "", UndoRows(COPY_TABLE), Forgiving(), None)
    assert out.complete and out.relations and graph.one("SELECT count(*) FROM trail_lines") == (2,)


async def test_the_graph_in_memory_loses_a_transaction_as_the_server_does():
    graph, _ = await busy_graph()
    before = graph.everything()
    async with graph.transaction():
        graph.node("Pottery")
        with pytest.raises(Exception, match="nowhere"):
            await graph.execute("SELECT label FROM nowhere")
        with pytest.raises(LostTransaction):
            await graph.execute("SELECT 1")
    assert graph.everything() == before and await (await graph.execute("SELECT 1")).fetchall() == [(1,)]
