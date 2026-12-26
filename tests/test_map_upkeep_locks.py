"""``map_upkeep`` and somebody else writing the graph: every step takes its locks in one order, and a lock that
does not come is ``busy``. The locks themselves are asked of a real server, in ``test_map_upkeep_postgres.py``."""

from __future__ import annotations

import pytest

from cogno_engram.map_upkeep import (Erasure, GraphCleanup, LimitRules, Marks, NightlyLimit, UndoRows, UpkeepRefused,
                                     cleanup, erase_contact, purge_listed, set_verdict, trim, verdict)
from cogno_engram.map_upkeep.purge import list_audiences

from map_upkeep_support import COPY_TABLE, NOW, Graph, LinesTrail, LockNotAvailable, parts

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


async def test_a_scope_that_is_purged_whole_takes_its_locks_in_the_same_order():
    """The store's own writer that empties both tables, over a pooled connection, where the first statement begins the
    transaction: it deletes the relations first, so it has to hold the nodes by then."""
    pytest.importorskip("psycopg")
    from cogno_engram.adapters.postgres import PostgresKnowledgeGraph

    graph, _ = await busy_graph()
    graph.node("Ada Quill", "PERSON", scope="acme-2"), graph.edge(
        graph.node("Tea", scope="acme-2"), "NEAR", graph.node("Mate", scope="acme-2"), scope="acme-2")
    nodes, edges, theirs = graph.nodes, graph.edges, (graph.ids("knowledge_nodes", "acme-2"), graph.ids("knowledge_edges", "acme-2"))
    graph.row_factory, graph.connection = None, graph.connect              # what a pool is asked for
    graph.log.clear()
    assert await PostgresKnowledgeGraph(pool=graph).purge_scope("acme") == len(nodes) + len(edges) > 5
    assert graph.nodes == [] == graph.edges
    assert (graph.ids("knowledge_nodes", "acme-2"), graph.ids("knowledge_edges", "acme-2")) == theirs
    begin, tables, rows, *deletes, commit = graph.log
    assert (begin, commit) == ("BEGIN", "COMMIT") and tables.startswith("LOCK TABLE knowledge_nodes, knowledge_edges IN ")
    assert rows.endswith("FROM knowledge_nodes WHERE scope = %s ORDER BY id FOR UPDATE")
    assert [s.split()[2] for s in deletes] == ["knowledge_edges", "knowledge_nodes"]


class DeadlockDetected(Exception):
    """What the driver raises in the one the server gave up, found by its SQLSTATE."""
    sqlstate = "40P01"


#: What only reads, or only touches the copy, waits for a lock too: a table that is being altered.
READS = {
    "find": lambda graph, code: verdict.find(graph, "acme", "Chess", limit=5),
    "audiences": lambda graph, code: list_audiences(graph, "acme", "ada"),
    "forget": lambda graph, code: COPY.forget_contact(graph, "acme", ["ada"], name="Ada Quill"),
    "expire": lambda graph, code: COPY.expire(graph, now=CLOCK, days=30),
    "prepare": lambda graph, code: COPY.prepare(graph),
}


@pytest.mark.parametrize("fault", [LockNotAvailable, DeadlockDetected], ids=["no-lock", "deadlock"])
@pytest.mark.parametrize("step", [*STEPS, *READS])
async def test_a_lock_that_does_not_come_is_busy_at_whatever_statement_it_was(step, fault):
    """And what the driver said of it, which may quote a row, does not come out."""
    run = {**STEPS, **READS}[step]
    graph, code = await busy_graph()
    graph.log.clear()
    await run(graph, code)
    statements = [s for s in graph.log if not s.startswith(("BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE",
                                                            "TRAIL"))]
    assert statements
    for at in range(1, len(statements) + 1):
        graph, code = await busy_graph()
        before, graph.fault = graph.everything(), (at, fault("Ada Quill"))
        try:
            answer = await run(graph, code)
        except UpkeepRefused as refusal:
            answer = (refusal.reason, str(refusal))
        assert answer == (Erasure("busy") if step == "erase" else ("busy", "busy")), statements[at - 1]
        assert graph.fault is None and graph.everything() == before, statements[at - 1]


@pytest.mark.parametrize("fault", [LockNotAvailable, DeadlockDetected], ids=["no-lock", "deadlock"])
async def test_a_carrier_that_met_a_lock_has_not_failed(fault, caplog):
    class Held(LinesTrail):
        def __init__(self, method):
            super().__init__()
            self.method = method

        async def record(self, conn, entry):
            if self.method == "record":
                raise fault("Ada Quill")
            return await super().record(conn, entry)

        async def marked_right(self, conn, scope):
            if self.method == "marked_right":
                raise fault("Ada Quill")
            return await super().marked_right(conn, scope)

    for method in ("record", "marked_right"):
        graph, code = await busy_graph()
        before = graph.everything()
        with pytest.raises(UpkeepRefused) as found:
            await cleanup.apply(graph, "acme", code, parts(Held(method)), now=CLOCK, **ACTOR)
        assert found.value.reason == "busy" and graph.everything() == before
    assert "carrier_failed" not in caplog.text and "Ada" not in caplog.text


async def test_any_other_error_is_itself():
    for step, run in {**STEPS, **READS}.items():
        graph, code = await busy_graph()
        before, graph.fault = graph.everything(), (1, MemoryError("a full disk"))
        with pytest.raises(MemoryError):
            await run(graph, code)
        assert graph.everything() == before, step


async def test_the_table_of_the_copy_that_is_being_altered_is_busy_too(caplog):
    graph, code = await busy_graph()
    before = graph.everything()
    graph.before.append(("CREATE INDEX", DeadlockDetected()))
    with pytest.raises(UpkeepRefused) as found:
        await GraphCleanup(graph.connect, parts()).undo("acme", **ACTOR)
    assert found.value.reason == "busy" and not GraphCleanup._running

    async def companies():
        return ["acme"]

    async def limits_of(scope):
        return {"a": 1}

    night = NightlyLimit(graph.connect, rules=LIMITS, copy=COPY, trail=LinesTrail(), companies=companies,
                         limits_of=limits_of, armed=lambda: True, window=(0, 24), now=lambda: NOW, **ACTOR)
    graph.before.append(("CREATE INDEX", DeadlockDetected()))
    assert await night.step() == 0 and "error=busy" in caplog.text and graph.everything() == before
    assert await night.step() == 3                         # tried again on the next round
