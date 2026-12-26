"""``map_upkeep`` against a real Postgres, where the server says no: a row, a table or a COMMIT that does not come, a
caller that goes away, a carrier that hides an error, and everybody writing at once.

``test_map_upkeep_postgres.py`` asks what every step answers and whether two of them take turns; its server, its steps
and its connections are used here. The last part takes the fixes of the locks back, one at a time and in this process
only, and asks that a test of the package turns red: a test that passes with and without the lock proves no lock.

Gated like that one: it DROPs and recreates the tables, so it runs only in the databases ``conftest.py`` names.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from contextlib import asynccontextmanager

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.postgres import PostgresKnowledgeGraph              # noqa: E402
from cogno_engram.map_upkeep import (                                          # noqa: E402
    LIMIT,
    Erasure,
    GraphCleanup,
    UndoRows,
    UpkeepRefused,
    _common,
    cleanup,
    erase_contact,
    limit,
    purge,
    trim,
    verdict,
)
from cogno_engram.types import GraphEdge                                       # noqa: E402

import test_map_upkeep_postgres as pg                                          # noqa: E402

server = pg.server                                                             # the fixture: empty tables for each test
IDLE = psycopg.pq.TransactionStatus.IDLE


def locks(world, conn, tables=pg.TABLES):
    """How many locks of these tables this connection holds or waits for."""
    return world.db.execute("SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation WHERE l.pid = %s "
                            "AND c.relname = ANY(%s)", (conn.pid, list(tables))).fetchone()[0]


def nothing_open(world):
    """No connection of the package is inside a transaction, or holds a lock."""
    return all(one.conn.info.transaction_status == IDLE and locks(world, one) == 0 for one in world.opened)


# ── ``busy`` wherever a lock is waited for ───────────────────────────────────────────────

async def test_the_table_of_the_copy_held_by_another_company_is_busy_too(server):
    """A clean-up of one company has written its copy and is still going. The door of ANOTHER company first asks for the
    table of the copy, which ``CREATE INDEX IF NOT EXISTS`` waits for whoever writes it."""
    edge = pg.one_row(server)
    task, trail = await pg.begin(server, "clean-up", edge)
    door = GraphCleanup(server.connect, pg.parts(pg.ServerTrail(), directory=pg.BOOK))
    other = asyncio.ensure_future(pg.answer(door.undo("acme-2", **pg.ACTOR)))
    done, _ = await asyncio.wait({other}, timeout=_common.LOCK_SECONDS * 3)
    trail.go.set()
    assert await pg.answer(task) == "done"
    assert await other == "busy" and done, "it waited until the other one let go"


@pytest.mark.parametrize("step", ["simulate", "apply", "limit", "purge", "erase", "verdict"])
async def test_a_row_somebody_holds_is_busy_at_the_row_and_inside_the_rehearsal(server, step):
    """The two tables are free and one row is not: the lock that does not come is the one of the row, for a clean-up
    inside the savepoint of its rehearsal."""
    edge, conn = pg.one_row(server), await server.connection()
    code = (await cleanup.simulate(conn, "acme", pg.parts(pg.ServerTrail()), now=pg.CLOCK))["code"]
    run = {**pg.STEPS,
           "simulate": lambda c, e, t: cleanup.simulate(c, "acme", pg.parts(t), now=pg.CLOCK),
           "apply": lambda c, e, t: cleanup.apply(c, "acme", code, pg.parts(t), now=pg.CLOCK, **pg.ACTOR)}[step]
    before, conn.log = server.everything(), []
    with psycopg.connect(pg.DSN, connect_timeout=3) as holder:
        assert holder.execute("SELECT id FROM knowledge_edges WHERE id = %s FOR UPDATE", (edge,)).fetchall()
        assert await pg.answer(run(conn, edge, pg.ServerTrail())) == "busy"
        assert conn.refused == ["55P03"] and not conn.log[-1].startswith("LOCK TABLE"), conn.log[-1]
        assert server.everything() == before and nothing_open(server)
        holder.rollback()
    assert await pg.answer(run(conn, edge, pg.ServerTrail())) in ("done", "complete")


@pytest.mark.parametrize("state", ["40P01", "55P03"])
@pytest.mark.parametrize("step", list(pg.STEPS))
async def test_a_commit_the_server_gives_up_is_busy(server, step, state):
    """The error comes with the answer of COMMIT, after the last statement of the step."""
    edge, conn = pg.one_row(server), await server.connection()
    before = server.everything()
    server.db.execute(f"CREATE OR REPLACE FUNCTION gives_up() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                      f"RAISE EXCEPTION 'Ada Quill' USING ERRCODE = '{state}'; END $$")
    server.db.execute("CREATE CONSTRAINT TRIGGER at_the_commit AFTER INSERT ON trail_lines DEFERRABLE INITIALLY DEFERRED "
                      "FOR EACH ROW EXECUTE FUNCTION gives_up()")
    try:
        assert await pg.answer(pg.STEPS[step](conn, edge, pg.ServerTrail())) == "busy"
        assert conn.refused == [] and server.everything() == before and nothing_open(server)
    finally:
        server.db.execute("DROP FUNCTION gives_up() CASCADE")
    assert await pg.answer(pg.STEPS[step](conn, edge, pg.ServerTrail())) in ("done", "complete")


# ── nothing stays open ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("where", ["holding its locks", "waiting for one"])
async def test_an_erasure_that_is_cancelled_leaves_no_lock_and_the_whole_person(server, where):
    edge, before, first = pg.one_row(server), None, None
    if where == "holding its locks":
        before = server.everything()
        task, _ = await pg.begin(server, "erase", edge)
    else:
        first, trail = await pg.begin(server, "clean-up", edge)
        task = await pg.waits(server, "erase", edge)
    gone = server.opened[-1]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gone.conn.info.transaction_status == IDLE and locks(server, gone) == 0
    if first is not None:
        trail.go.set()
        assert await pg.answer(first) == "done"
    else:
        assert server.everything() == before
    assert await pg.answer(pg.STEPS["erase"](await server.connection(), edge, pg.ServerTrail())) == "complete"


async def test_busy_inside_a_transaction_of_the_caller_undoes_itself_and_nothing_else(server):
    conn = await pg.person(server)
    before = server.everything()
    with psycopg.connect(pg.DSN, connect_timeout=3) as holder:
        holder.execute(f"LOCK TABLE {pg.COPY_TABLE} IN ACCESS EXCLUSIVE MODE")
        async with conn.transaction():
            await conn.execute("INSERT INTO trail_lines (scope, action) VALUES ('acme', 'a line of the caller')")
            assert await pg.erase(conn) == Erasure("busy")
            graph = locks(server, conn, ("knowledge_nodes", "knowledge_edges"))
            waits_for = (await (await conn.execute("SHOW lock_timeout")).fetchone())[0]
        holder.rollback()
    after = server.everything()
    assert (graph, waits_for) == (0, "0") and nothing_open(server)
    assert len(after.pop("trail_lines")) == len(before.pop("trail_lines")) + 1 and after == before


# ── an answer that is not true ───────────────────────────────────────────────────────────

class QuietCopy(UndoRows):
    """A copy that met an error of the server, kept it to itself and answered «none»."""

    async def forget_contact(self, conn, *args, **kw):
        with pytest.raises(psycopg.Error):
            await conn.execute("SELECT 1 / 0")
        return 0


class QuietTrail(pg.ServerTrail):
    """A trail that does the same the third time it is asked for the verdicts, which is the last thing before COMMIT."""
    asked = 0

    async def marked_right(self, conn, scope):
        self.asked += 1
        if self.asked < 3:
            return await super().marked_right(conn, scope)
        with pytest.raises(psycopg.Error):
            await conn.execute("SELECT 1 / 0")
        return set()


async def test_an_erasure_that_the_server_rolled_back_is_not_complete(server):
    """The COMMIT of a transaction that is already lost answers ROLLBACK, and no error: nobody would know."""
    conn = await pg.person(server)
    before = server.everything()
    with pytest.raises(UpkeepRefused) as refused:
        await erase_contact(conn, "acme", ["ada-01"], name="Ada Quill", copy=QuietCopy(pg.COPY_TABLE), id_pattern=pg.WHO,
                            trail=pg.ServerTrail(), search_name=pg.same_folded, **pg.ACTOR)
    assert refused.value.reason == "copy_failed" and server.everything() == before and nothing_open(server)


@pytest.mark.parametrize("step", ["clean-up", "limit"])
async def test_a_change_that_the_server_rolled_back_is_not_done(server, step):
    edge, conn, trail = pg.one_row(server), await server.connection(), QuietTrail()
    code = (await cleanup.simulate(conn, "acme", pg.parts(pg.ServerTrail()), now=pg.CLOCK))["code"]
    before = server.everything()
    with pytest.raises(UpkeepRefused) as refused:
        await (cleanup.apply(conn, "acme", code, pg.parts(trail), now=pg.CLOCK, **pg.ACTOR) if step == "clean-up"
               else pg.STEPS["limit"](conn, edge, trail))
    assert trail.asked == 3 and refused.value.reason == "unreadable"
    assert server.everything() == before and nothing_open(server)


# ── what is left of a person whom another company still points at ─────────────────────────

async def test_a_node_that_another_company_uses_keeps_nothing_of_the_person(server):
    """Read from every column of the server: the vector is not in what the two graphs are compared by."""
    conn = await pg.person(server)
    ada = server.db.execute("SELECT id FROM knowledge_nodes WHERE scope = 'acme' AND label = 'Ada Quill'").fetchone()[0]
    server.db.execute("UPDATE knowledge_nodes SET attributes = %s WHERE id = %s",
                      (json.dumps({"identity_id": "ada-01", "phone": "555-0100"}), ada))
    foreign = server.edge(server.node("Tea", scope="acme-2"), "NEAR", ada, scope="acme-2")
    out = await pg.erase(conn)
    assert out.complete and (out.kept_nodes, out.foreign_relations) == (1, 1)
    assert server.db.execute("SELECT label, node_type, attributes, embedding IS NULL FROM knowledge_nodes WHERE id = %s",
                             (ada,)).fetchone() == (f"#{ada}", "PERSON", {}, True)
    assert server.db.execute("SELECT target_id FROM knowledge_edges WHERE id = %s", (foreign,)).fetchone() == (ada,)
    assert server.db.execute("SELECT count(*) FROM knowledge_edges WHERE scope = 'acme' AND %s IN (source_id, target_id)",
                             (ada,)).fetchone() == (0,)
    after = server.everything()
    left = json.dumps([after["knowledge_nodes"], after["knowledge_edges"], after[pg.COPY_TABLE]]).lower()
    assert "ada-01" not in left and "ada quill" not in left and "555-0100" not in left


# ── statements that no other test runs on a server ───────────────────────────────────────

async def test_an_undo_of_the_limit_gives_a_relation_of_two_personas_its_mark_back(server):
    """The relation stays for the second persona, so it is changed and not deleted."""
    edge, conn, by = pg.one_row(server), await server.connection(), {"trail": pg.ServerTrail(), **pg.ACTOR}

    def write(**attributes):
        server.db.execute("UPDATE knowledge_edges SET attributes = %s WHERE id = %s", (json.dumps(attributes), edge))

    def marks():
        return server.db.execute("SELECT attributes FROM knowledge_edges WHERE id = %s", (edge,)).fetchone()[0]

    def rows():
        return server.everything()["knowledge_nodes"], server.everything()["knowledge_edges"]

    write(_heard_by_a=1, _heard_by_b=1)
    before = rows()
    out = await trim(conn, "acme", {"a": 1}, rules=pg.LIMITS, copy=pg.COPY, now=pg.NOW, **by)
    assert out["subjects"] == 1 and marks() == {"_heard_by_b": 1}
    write(_heard_by_b=2)
    assert (await cleanup.undo(conn, "acme", pg.parts(by["trail"]), family=LIMIT, **pg.ACTOR))["not_restored"] == 0
    assert marks() == {"_heard_by_a": 1, "_heard_by_b": 2}                      # what was written since stays
    assert [s for s in conn.log if "attributes = r.attributes || t.attributes" in s]
    write(_heard_by_a=1, _heard_by_b=1)
    assert rows() == before


async def test_an_erasure_makes_the_table_of_the_copy_when_there_is_none(server):
    pg.company(server, "acme", 1)
    server.db.execute(f"DROP TABLE {pg.COPY_TABLE}")
    conn = await server.connection()
    out = await pg.erase(conn)
    assert out.complete and out.nodes and out.copies == 0 and conn.refused == []
    assert server.db.execute("SELECT to_regclass(%s) IS NOT NULL", (pg.COPY_TABLE,)).fetchone()[0]


async def test_two_verdicts_on_one_relation_take_turns(server):
    edge = pg.one_row(server)
    task, trail = await pg.begin(server, "verdict", edge)
    other = await pg.waits(server, "verdict", edge)
    trail.go.set()
    assert ((await task)["changed"], (await other)["changed"]) == (True, False)
    assert all(not one.refused for one in server.opened) and nothing_open(server)


class BetweenTheDeletes(pg.Connection):
    """The one connection of a pool, not in autocommit, which stops before the nodes are deleted."""

    def __init__(self, conn):
        super().__init__(conn)
        self.row_factory, self.reached, self.go = None, asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def connection(self):
        async with self.conn:                     # as a pool gives it back: committed, or rolled back
            yield self

    async def execute(self, sql, params=None):
        if sql.startswith("DELETE FROM knowledge_nodes"):
            self.reached.set()
            await self.go.wait()
        return await super().execute(sql, params)


@pytest.mark.parametrize("rival", ["the limit", "a node that is deleted"])
async def test_a_scope_that_is_purged_whole_never_waits_for_who_waits_for_it(server, rival):
    """It has deleted the relations and is about to delete the nodes. Who holds a node, or their table, and waits for a
    relation it holds would be the other half of a deadlock: so it holds the nodes by then, and the rival waits first."""
    pg.one_row(server)
    chess = server.db.execute("SELECT id FROM knowledge_nodes WHERE label = 'Chess'").fetchone()[0]
    purging = BetweenTheDeletes(await psycopg.AsyncConnection.connect(pg.DSN, connect_timeout=3))
    server.opened.append(purging)
    task = asyncio.ensure_future(PostgresKnowledgeGraph(pool=purging).purge_scope("acme"))
    reached = asyncio.ensure_future(purging.reached.wait())
    await asyncio.wait({task, reached}, return_when=asyncio.FIRST_COMPLETED)
    assert purging.reached.is_set(), task
    if rival == "the limit":
        other = await pg.waits(server, "limit", None)
    else:
        conn = await server.connection()
        other = asyncio.ensure_future(conn.execute("DELETE FROM knowledge_nodes WHERE id = %s", (chess,)))
        while not other.done() and not server.is_waiting(conn.pid):
            await asyncio.sleep(0.02)
        assert not other.done()
    purging.go.set()
    assert await task == 7                        # four nodes and three relations
    await other
    assert all(not one.refused for one in server.opened)
    assert server.everything()["knowledge_nodes"] == [] == server.everything()["knowledge_edges"]


# ── everybody at once ────────────────────────────────────────────────────────────────────

WORDS = "Alder Birch Cedar Dogwood Elm Fir Ginkgo Hazel Ivy Juniper Kapok Larch Maple Nutmeg Oak Pine Quince Rowan " \
        "Spruce Teak Umbra Viburnum Willow Yew".split()


@pytest.mark.parametrize("one_node_per_label", [False, True], ids=["a-node-per-type", "one-node-per-label"])
async def test_each_person_leaves_whole_or_not_at_all_while_everybody_writes(server, one_node_per_label):
    """24 people are erased by two callers while every other step runs, and the store's own writers write: no driver's
    error comes out of a step, no deadlock is met, and nobody is ever half there."""
    rnd, said = random.Random(26), Counter()
    pg.company(server, "acme", 1)
    people = {}
    for n, word in enumerate(WORDS):
        who = f"mia-{n:02d}"
        own = server.node(f"Mia {word}", "PERSON", identity_id=who)
        edge = server.edge(own, "LIKES", server.node(f"Topic {word}"), audience=f"identity:{who}")
        server.node(f"Bare {word}", identity_id=who)
        server.db.execute(f"INSERT INTO {pg.COPY_TABLE} (scope, run, kind, gone, stored) SELECT scope, 'purge:0', "
                          "'knowledge_edges', true, to_jsonb(e) FROM knowledge_edges e WHERE id = %s", (edge,))
        people[who] = f"Mia {word}"

    def left(who):
        word = people[who].split()[1]
        return server.db.execute(
            "SELECT (SELECT count(*) FROM knowledge_nodes WHERE scope = 'acme' AND label = ANY(%s)), "
            "(SELECT count(*) FROM knowledge_edges WHERE audience = %s), "
            f"(SELECT count(*) FROM {pg.COPY_TABLE} WHERE stored->>'audience' = %s)",
            ([people[who], f"Bare {word}"], f"identity:{who}", f"identity:{who}")).fetchone()

    whole, gone, finished = (2, 1, 1), (0, 0, 0), asyncio.Event()
    assert all(left(who) == whole for who in people)

    async def eraser(some):
        conn = await server.connection()
        for who in some:
            for _ in range(60):
                out = await pg.answer(erase_contact(conn, "acme", [who], name=people[who], copy=pg.COPY,
                                                    trail=pg.ServerTrail(), search_name=pg.same_folded, **pg.ACTOR))
                said["erase", out] += 1
                assert out in ("complete", "busy") and left(who) == (gone if out == "complete" else whole), (who, out)
                await asyncio.sleep(0.02)
                if out == "complete":
                    break
            assert left(who) == gone, who

    def any_edge():
        found = server.db.execute("SELECT id FROM knowledge_edges WHERE scope = 'acme' ORDER BY random() LIMIT 1").fetchone()
        return found[0] if found else 1

    steps = {name: pg.STEPS[name] for name in ("clean-up", "limit", "purge", "verdict")}
    steps["undo"] = lambda c, e, t: cleanup.undo(c, "acme", pg.parts(t), **pg.ACTOR)
    steps["undo the limit"] = lambda c, e, t: cleanup.undo(c, "acme", pg.parts(t), family=LIMIT, **pg.ACTOR)
    steps["the copies past their days"] = lambda c, e, t: pg.COPY.expire(c, now=pg.CLOCK, days=3000)

    async def upkeep(name):
        conn = await server.connection()
        while not finished.is_set():
            try:
                out = await pg.answer(steps[name](conn, any_edge(), pg.ServerTrail()))
            except Exception as raw:              # noqa: BLE001 — what this test is about
                out = f"RAW {type(raw).__name__} {getattr(raw, 'sqlstate', '')}"
            said[name, out] += 1
            await asyncio.sleep(rnd.random() * 0.05)

    async def store():
        graph = PostgresKnowledgeGraph(dsn=pg.DSN, one_node_per_label=one_node_per_label)
        labels = ["Chess", "chess", "Judo", "Rowing", "Ben Osei", "Fencing", "17:45", "Yoga"]
        while not finished.is_set():
            a, b = rnd.sample(labels, 2)
            kind = rnd.choice(["upsert_edge"] * 5 + ["delete_node", "set_edge_status"])
            try:
                if kind == "upsert_edge":
                    await graph.upsert_edge(GraphEdge(scope="acme", source=a, target=b, relation=rnd.choice(["NEAR", "AT"]),
                                                      audience=rnd.choice(["", "tenant", "identity:ada-01"]),
                                                      attributes={"_heard_by_a": 1}))
                elif kind == "delete_node":
                    await graph.delete_node("acme", a)
                else:
                    await graph.set_edge_status("acme", a, b, "NEAR", "rejected")
                out = "done"
            except Exception as raw:              # noqa: BLE001 — a writer of the store may lose its node: counted apart
                out = f"{type(raw).__name__} {getattr(raw, 'sqlstate', '')}"
            said[f"the store: {kind}", out] += 1
            await asyncio.sleep(rnd.random() * 0.02)

    others = [asyncio.ensure_future(upkeep(name)) for name in steps] + [asyncio.ensure_future(store()) for _ in range(3)]
    names = list(people)
    try:
        await asyncio.wait_for(asyncio.gather(eraser(names[::2]), eraser(names[1::2])), 180)
    finally:
        finished.set()
        await asyncio.gather(*others, return_exceptions=True)
    refused = Counter(state for one in server.opened for state in one.refused)
    assert not [k for k in said if str(k[1]).startswith("RAW")] and not refused["40P01"], (dict(said), dict(refused))
    assert nothing_open(server) and all(left(who) == gone for who in people)


# ── each fix taken back: a test of the package has to turn red ───────────────────────────

def no_table_lock(module):
    async def nothing(conn, **kw):
        await _common.wait_at_most(conn)
    return lambda patch: patch.setattr(module, "lock_graph", nothing)


def the_row_first(module):
    real = module.lock_graph

    async def late(conn, **kw):
        await conn.execute("SELECT id FROM knowledge_edges WHERE scope = 'acme' AND audience = 'identity:ada-01' FOR UPDATE")
        await real(conn, **kw)
    return lambda patch: patch.setattr(module, "lock_graph", late)


def everywhere(statement, timeout="SET LOCAL lock_timeout = '5s'"):
    async def other(conn, *, one_row=False):
        await conn.execute(timeout)
        await conn.execute(statement(one_row))
    return lambda patch: [patch.setattr(module, "lock_graph", other) for module in (cleanup, limit, purge, verdict)]


def busy_only_for(state):
    return lambda patch: patch.setattr(_common, "_BUSY_STATES", frozenset({state}))


ALONE = "LOCK TABLE knowledge_nodes, knowledge_edges IN SHARE ROW EXCLUSIVE MODE"
ONE_ROW = "LOCK TABLE knowledge_nodes, knowledge_edges IN ROW EXCLUSIVE MODE"
turns, late = pg.test_two_steps_that_want_the_same_row_take_turns, pg.test_who_waits_too_long_is_busy_and_changed_nothing
TAKEN_BACK = {
    **{f"a verdict takes no lock of the tables: {one} then {two}": (no_table_lock(verdict), turns, (one, two))
       for one, two in (("clean-up", "verdict"), ("limit", "verdict"), ("verdict", "clean-up"), ("verdict", "erase"))},
    "a verdict takes the row first": (the_row_first(verdict), turns, ("clean-up", "verdict")),
    **{f"a purge takes the rows first: {one} then {two}": (the_row_first(purge), turns, (one, two))
       for one, two in (("clean-up", "purge"), ("clean-up", "erase"), ("limit", "purge"), ("limit", "erase"))},
    **{f"the lock lets others write: clean-up then {two}": (everywhere(lambda one_row: ONE_ROW), turns, ("clean-up", two))
       for two in ("purge", "limit")},
    "a verdict locks the whole graph": (everywhere(lambda one_row: ALONE), pg.test_two_verdicts_do_not_wait_for_each_other,
                                        ()),
    "nobody gives up": (everywhere(lambda one_row: ONE_ROW if one_row else ALONE, "SET LOCAL lock_timeout = 0"), late,
                        ("limit", ("purge",))),
    "a deadlock is not busy": (busy_only_for("55P03"),
                               pg.test_a_deadlock_with_somebody_else_is_busy_and_leaves_the_whole_person, ()),
    "a late lock is not busy: the copy": (
        busy_only_for("40P01"),
        pg.test_a_lock_that_does_not_come_after_the_first_one_is_busy_and_leaves_the_whole_person, ()),
    "a late lock is not busy: the graph": (busy_only_for("40P01"), late, ("limit", ("purge",))),
}


@pytest.mark.parametrize("fix", list(TAKEN_BACK), ids=lambda fix: fix.replace(" ", "_"))
async def test_a_fix_taken_back_turns_a_test_of_the_package_red(server, monkeypatch, fix):
    revert, test, args = TAKEN_BACK[fix]
    revert(monkeypatch)
    with pytest.raises((AssertionError, UpkeepRefused, psycopg.Error, TimeoutError, asyncio.TimeoutError)):
        await asyncio.wait_for(test(server, *args), 20)
