"""``map_upkeep`` and somebody else writing the graph: every step takes its locks in one order. The locks
themselves are asked of a real server, in ``test_map_upkeep_postgres.py``."""

from __future__ import annotations

import pytest

from cogno_engram.map_upkeep import (LimitRules, Marks, UndoRows, cleanup, erase_contact, purge_listed, set_verdict,
                                     trim)

from map_upkeep_support import COPY_TABLE, NOW, Graph, LinesTrail, parts

COPY, CLOCK, ACTOR = UndoRows(COPY_TABLE), NOW.timestamp(), {"actor": "kim"}
LIMITS = LimitRules(marks=Marks(prefix="_heard_by_", company="_everyone"), subject_types=("CONCEPT",), stale_days=20)


async def busy_graph():
    """A company with something to do for every step, and a clean-up that can be put back."""
    graph = Graph()
    ada, chess, judo = graph.node("Ada Quill", "PERSON", identity_id="ada"), graph.node("Chess"), graph.node("Judo")
    await COPY.prepare(graph)
    graph.edge(ada, "AT", graph.node("14:30"))
    code = (await cleanup.simulate(graph, "acme", parts(), now=CLOCK))["code"]
    await cleanup.apply(graph, "acme", code, parts(), now=CLOCK, **ACTOR)
    graph.edge(ada, "AT", graph.node("15:45"))
    graph.edge(chess, "NEAR", judo, audience="identity:ada", _heard_by_a=1)
    graph.edge(judo, "NEAR", graph.node("Yoga"), _heard_by_a=1)
    return graph, (await cleanup.simulate(graph, "acme", parts(), now=CLOCK))["code"]


STEPS = {
    "simulate": lambda graph, code: cleanup.simulate(graph, "acme", parts(), now=CLOCK),
    "apply": lambda graph, code: cleanup.apply(graph, "acme", code, parts(), now=CLOCK, **ACTOR),
    "undo": lambda graph, code: cleanup.undo(graph, "acme", parts(), **ACTOR),
    "trim": lambda graph, code: trim(graph, "acme", {"a": 1}, rules=LIMITS, copy=COPY, trail=LinesTrail(), now=NOW,
                                     **ACTOR),
    "erase": lambda graph, code: erase_contact(graph, "acme", ["ada"], name="Ada Quill", copy=COPY,
                                               trail=LinesTrail(), **ACTOR),
    "listed": lambda graph, code: purge_listed(graph, "acme", ["identity:ada"], prefix="ada", copy=COPY,
                                               trail=LinesTrail(), **ACTOR),
    "verdict": lambda graph, code: set_verdict(graph, "acme", graph.edges[0], False, trail=LinesTrail(), **ACTOR),
}


@pytest.mark.parametrize("step", STEPS)
async def test_the_first_thing_every_change_asks_for_is_the_lock_of_the_two_tables(step):
    """A row held first, and the table after it, is one half of a deadlock with a step that does the opposite."""
    graph, code = await busy_graph()
    before = graph.rows_of_the_graph()
    graph.log.clear()
    await STEPS[step](graph, code)
    assert step == "simulate" or graph.rows_of_the_graph() != before
    begin = graph.log.index("BEGIN")
    assert graph.log[begin + 1].startswith("SET LOCAL lock_timeout")
    assert graph.log[begin + 2].startswith("LOCK TABLE knowledge_nodes, knowledge_edges IN ")
    assert not [s for s in graph.log[:begin] if "FOR UPDATE" in s or s.startswith(("DELETE", "UPDATE", "INSERT"))]


async def test_a_verdict_locks_for_one_row_and_the_others_for_the_whole_graph():
    modes = {}
    for step, run in STEPS.items():
        graph, code = await busy_graph()
        graph.log.clear()
        await run(graph, code)
        modes[step] = {s.partition(" IN ")[2] for s in graph.log if s.startswith("LOCK TABLE")}
    assert modes.pop("verdict") == {"ROW EXCLUSIVE MODE"}
    assert set(map(frozenset, modes.values())) == {frozenset({"SHARE ROW EXCLUSIVE MODE"})}
