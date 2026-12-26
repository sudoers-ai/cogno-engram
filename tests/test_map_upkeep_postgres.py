"""``map_upkeep`` against a real Postgres: every statement runs, and two connections never wait for each other.

The other tests of the package run its statements on SQLite (``map_upkeep_support.Graph``). Here the same steps are asked
of both, and have to answer the same and leave the same rows; and the locks, which SQLite has none of, are held by a
second connection.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so it runs only in the databases
``conftest.py`` names. Whoever waits for a lock in vain does it for as long as the package says, so a few of these take
that long. No test measures it.
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram.adapters.postgres import ensure_schema                       # noqa: E402
from cogno_engram.map_upkeep import (                                          # noqa: E402
    LIMIT,
    PURGE,
    Erasure,
    GraphCleanup,
    LimitRules,
    Marks,
    Preview,
    UndoRows,
    UpkeepRefused,
    cleanup,
    erase_contact,
    purge_listed,
    set_verdict,
    trim,
    verdict,
)
from cogno_engram.map_upkeep.preview import NOT_SAID                           # noqa: E402
from cogno_engram.map_upkeep.purge import list_audiences                       # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from map_upkeep_support import (                                               # noqa: E402
    COPY_TABLE,
    NOW,
    SESSION,
    Book,
    Graph,
    LinesTrail,
    parts,
    same_folded,
)
from test_map_upkeep_logging import statements                                 # noqa: E402

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server

COPY, CLOCK, ACTOR = UndoRows(COPY_TABLE), NOW.timestamp(), {"actor": "kim"}
BOOK = Book({scope: {"ada-01": "Ada Quill", "kay-02": "Kay Lunn"} for scope in ("acme", "acme-2")})
LIMITS = LimitRules(marks=Marks(prefix="_heard_by_", company="_everyone"), subject_types=("CONCEPT", "OBJECT"),
                    stale_days=20)
PREVIEW = Preview(lambda edge, contact: ({"a"}, "") if edge.turns else ((), NOT_SAID), {"a": 1}, LIMITS)
#: The id, whole, inside a longer text: read by Python and by the server.
WHO = r"(?<![0-9A-Za-z_])ada\-01(?![0-9A-Za-z_-])"
TABLES = ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions", COPY_TABLE, "trail_lines")


# ── the server, written as the graph in memory writes its own ────────────────────────────

class Connection:
    """What the package is given: it keeps each statement, what the server refused, and can break one on purpose."""

    def __init__(self, conn):
        self.conn, self.log, self.refused, self.breaks_at = conn, [], [], 0
        self.pid = conn.info.backend_pid

    async def execute(self, sql, params=None):
        self.log.append(" ".join(sql.split()))
        try:
            if self.breaks_at == len(self.log):
                await self.conn.execute("SELECT 1 / 0")       # the server's own error, in this transaction
            return await self.conn.execute(sql, params)
        except psycopg.Error as exc:
            self.refused.append(exc.sqlstate)
            raise

    def transaction(self, **kw):
        return self.conn.transaction(**kw)


class Server:
    """``db`` is a second connection, for what a test writes and reads; ``connect`` opens the ones of the package."""

    def __init__(self):
        self.db = psycopg.connect(DSN, autocommit=True, connect_timeout=3)
        self.clock, self.opened = NOW, []

    async def connection(self):
        self.opened.append(Connection(await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)))
        return self.opened[-1]

    @asynccontextmanager
    async def connect(self):
        yield await self.connection()

    async def close(self):
        """A step that a failed test left waiting for a lock would keep the tables from the next one."""
        for one in self.opened:
            self.db.execute("SELECT pg_terminate_backend(%s)", (one.pid,))
            await one.conn.close()
        self.db.close()

    def node(self, label, kind="CONCEPT", *, scope="acme", idle=0, **attributes):
        when = self.clock - timedelta(days=idle)
        return self.db.execute(
            "INSERT INTO knowledge_nodes (scope, label, node_type, attributes, embedding, created_at, updated_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (scope, label, kind, json.dumps(attributes), str([0.5] * 8), when, when)).fetchone()[0]

    def edge(self, source, relation, target, *, scope="acme", session="", audience="", status="accepted", **attributes):
        return self.db.execute(
            "INSERT INTO knowledge_edges (scope, source_id, target_id, relation, source_session, audience, status, "
            "attributes, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (scope, source, target, relation, session, audience, status, json.dumps(attributes),
             self.clock)).fetchone()[0]

    def turn(self, scope, session, text, *, voiced_by=""):
        self.db.execute(
            "INSERT INTO turns (scope, session_id, turn_n, user_input, voiced_by, created_at) "
            "VALUES (%s, %s, (SELECT count(*) FROM turns), %s, %s, %s)", (scope, session, text, voiced_by, self.clock))

    def everything(self):
        """Every column of every row, the vectors and the dates included."""
        return {table: self.db.execute(f"SELECT to_jsonb(t) FROM {table} t ORDER BY to_jsonb(t)::text").fetchall()
                for table in ("knowledge_nodes", "knowledge_edges", "turns", COPY_TABLE, "trail_lines")}

    def is_waiting(self, pid):
        """Whether this connection waits for a lock."""
        return bool(self.db.execute("SELECT 1 FROM pg_locks WHERE pid = %s AND NOT granted", (pid,)).fetchall())


class ServerTrail(LinesTrail):
    """The trail of the tests, in the server."""

    async def record(self, conn, entry):
        await conn.execute("INSERT INTO trail_lines (scope, action, actor, target, detail) VALUES (%s, %s, %s, %s, %s)",
                           (entry.scope, entry.action, entry.actor, entry.target, json.dumps(dict(entry.detail))))
        return True

    async def marked_right(self, conn, scope):
        rows = await (await conn.execute(
            "SELECT target, detail FROM trail_lines WHERE scope = %s AND action = 'graph.edge_verdict' ORDER BY id",
            (scope,))).fetchall()
        last = {target: detail["status"] for target, detail in rows}
        return {int(target.rpartition(":")[2]) for target, status in last.items() if status == "accepted"}


@pytest.fixture
async def server():
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    c = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in TABLES:
        await c.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(c, embedding_dim=8)
    await c.execute("CREATE TABLE trail_lines (id bigserial PRIMARY KEY, scope text, action text, actor text, "
                    "target text, detail jsonb)")
    await COPY.prepare(c)
    world = Server()
    yield world
    await world.close()
    # Leave the next file an empty, migrated graph and none of our own tables.
    await c.execute(f"DROP TABLE IF EXISTS {COPY_TABLE}, trail_lines")
    await c.execute("DELETE FROM knowledge_nodes")
    await c.execute("DELETE FROM turns")
    await c.close()


# ── every statement, once, and the same answers as in memory ─────────────────────────────

def company(world, scope, session):
    """Something for every step: twins, a time, a loop, a loose word, two people nobody said are friends and two that
    somebody did, subjects over a limit, and what one contact told and stamped."""
    def node(label, kind="CONCEPT", **kw):
        return world.node(label, kind, scope=scope, **kw)

    def edge(source, relation, target, **kw):
        return world.edge(source, relation, target, scope=scope, **kw)

    told = {"session": SESSION(session), "audience": "identity:ada-01"}
    ada = node("Ada Quill", "PERSON", identity_id="kay-02")
    twin, ben, carla = node("ADA  QUILL", note="x"), node("Ben Osei", "PERSON"), node("Carla Moss", "PERSON")
    chess, thing, judo = node("Chess", idle=40), node("chess", "OBJECT", level=3), node("Judo", identity_id="kay-02")
    kiln, golf = node("Kiln", identity_id="room~ada-01", note="asked by ada-01"), node("Golf", identity_id="ada-01")
    edge(node("Dora Vale", "PERSON"), "FRIEND_OF", ben, **told), edge(ben, "KNOWS", carla, **told)
    node("Lost Word", idle=40), edge(golf, "NEAR", judo)
    edge(ada, "LIKES", chess, _heard_by_a=1, **told), edge(ada, "LIKES", thing, _heard_by_a=1, **told)
    edge(chess, "NEAR", chess, audience="identity:ada-01"), edge(ada, "AT", node("14:30"))
    edge(kiln, "NEAR", judo, audience="identity:ada-01"), edge(twin, "PLAYS", judo, _heard_by_a=1)
    edge(judo, "NEAR", ben, audience="identity:kay-02")
    world.turn(f"{scope}/ada-01", SESSION(session), "good morning, I like Chess", voiced_by="a")
    world.turn(f"{scope}/ada-01", SESSION(session), "Ben Osei knows Carla Moss", voiced_by="a")
    return ben


def rows_of(world):
    """What both graphs can say of their rows: not the dates and the vectors, which each writes in its own way."""
    def read(sql):
        return [tuple(row) for row in world.db.execute(sql).fetchall()]

    copied = read(f"SELECT scope, kind, gone, stored FROM {COPY_TABLE}")
    return {
        "nodes": read("SELECT id, scope, label, node_type, attributes FROM knowledge_nodes ORDER BY id"),
        "edges": read("SELECT id, scope, source_id, target_id, relation, source_session, status, audience, attributes "
                      "FROM knowledge_edges ORDER BY id"),
        "copy": sorted((scope, kind, stored["id"], bool(gone), stored.get("label") or stored["relation"],
                        json.dumps(stored["attributes"], sort_keys=True)) for scope, kind, gone, stored in copied),
        "trail": read("SELECT scope, action, actor, target, detail FROM trail_lines ORDER BY id")}


async def every_step(world, conn, trail):
    """Each step of the package, with what it answered and the rows it left."""
    ben = company(world, "acme", 1)
    company(world, "acme-2", 3)
    p, by, said = parts(trail, directory=BOOK), {"trail": trail, **ACTOR}, {}

    async def step(name, waiting):
        try:
            answer = await waiting
        except UpkeepRefused as refusal:
            answer = refusal.reason
        said[name] = (answer, rows_of(world))
        return answer

    shown = await step("simulate", cleanup.simulate(conn, "acme", p, now=CLOCK, preview=PREVIEW))
    await step("apply", cleanup.apply(conn, "acme", shown["code"], p, now=CLOCK, **ACTOR))
    await step("undo", cleanup.undo(conn, "acme", p, **ACTOR))
    await step("nothing to undo", cleanup.undo(conn, "acme", p, **ACTOR))
    await step("limit", trim(conn, "acme", {"a": 1}, rules=LIMITS, copy=COPY, now=NOW, **by))
    await step("undo the limit", cleanup.undo(conn, "acme", p, family=LIMIT, **ACTOR))
    await step("audiences", list_audiences(conn, "acme", "ada"))
    await step("purge", purge_listed(conn, "acme", ["identity:ada-01"], prefix="ada", copy=COPY, **by))
    await step("undo the purge", cleanup.undo(conn, "acme", p, family=PURGE, **ACTOR))
    await step("find", verdict.find(conn, "acme", "Ben Osei", limit=9))
    found = await step("find by search", verdict.find(conn, "acme", "ben osei", limit=9, search_name=same_folded))
    edge = next(one["edge_id"] for one in found["relations"] if one["relation"] == "KNOWS")
    await step("wrong", set_verdict(conn, "acme", edge, False, **by))
    await step("right", set_verdict(conn, "acme", str(edge), True, expect=("Ben Osei", "KNOWS", "Carla Moss"), **by))
    await step("not one of ours", set_verdict(conn, "acme", 10 ** 9, True, **by))
    await step("simulate again", cleanup.simulate(conn, "acme", p, now=CLOCK))
    await step("apply again", cleanup.apply(conn, "acme", said["simulate again"][0]["code"], p, now=CLOCK, **ACTOR))
    await step("purge for good", purge_listed(conn, "acme", ["identity:kay-02"], prefix="kay", erasure=True, **by))
    world.edge(world.node("Tea", scope="acme-2"), "NEAR", ben, scope="acme-2")
    for name in ("ada quill", "Ben Osei"):
        await step(f"erase {name}", erase_contact(conn, "acme", ["ada-01 "], name=name, copy=COPY, id_pattern=WHO,
                                                  search_name=same_folded, **by))
    await step("expire none", COPY.expire(conn, now=CLOCK, days=30))
    world.db.execute(f"UPDATE {COPY_TABLE} SET created_at = '2001-02-03T00:00:00.000000+00:00'")
    await step("expire all", COPY.expire(conn, now=CLOCK, days=30))
    return said


def not_run(log):
    """The statements of the package's source that are not in ``log``."""
    flat = [" ".join(sql.split()) for sql in statements()]
    return [sql for sql in flat if not any(
        re.fullmatch(re.escape(sql).replace(r"\{\}", ".*"), ran) for ran in log)]


async def test_every_statement_runs_and_every_step_answers_as_it_does_in_memory(server):
    conn, graph = await server.connection(), Graph()
    await COPY.prepare(graph)
    real, twin = await every_step(server, conn, ServerTrail()), await every_step(graph, graph, LinesTrail())
    for step in twin:
        assert real[step][0] == twin[step][0], step
        for table, rows in twin[step][1].items():
            assert real[step][1][table] == rows, (step, table)
    assert conn.refused == [] and not_run(conn.log) == []
    for start in ("SET LOCAL lock_timeout", "LOCK TABLE knowledge_nodes, knowledge_edges IN SHARE ROW EXCLUSIVE",
                  "LOCK TABLE knowledge_nodes, knowledge_edges IN ROW EXCLUSIVE", "CREATE TEMP TABLE before_",
                  "CREATE TABLE IF NOT EXISTS", "CREATE INDEX IF NOT EXISTS", "WITH g AS",
                  "UPDATE knowledge_nodes s SET attributes = (coalesce(", "UPDATE knowledge_nodes SET attributes = jsonb_set("):
        assert [sql for sql in conn.log if sql.startswith(start)], start


async def test_an_undo_gives_every_column_back(server):
    """The vector, the dates and the confidence too, for each family of runs."""
    company(server, "acme", 1)
    conn, trail = await server.connection(), ServerTrail()
    p, by = parts(trail, directory=BOOK), {"trail": trail, **ACTOR}
    door = GraphCleanup(server.connect, p)

    def graph():
        rows = server.everything()
        return rows["knowledge_nodes"], rows["knowledge_edges"]

    async def clean():
        code = (await cleanup.simulate(conn, "acme", p, now=CLOCK))["code"]
        await cleanup.apply(conn, "acme", code, p, now=CLOCK, **ACTOR)

    before = graph()
    for family, change in (
            ("", clean), (LIMIT, lambda: trim(conn, "acme", {"a": 1}, rules=LIMITS, copy=COPY, now=NOW, **by)),
            (PURGE, lambda: purge_listed(conn, "acme", ["identity:ada-01"], prefix="ada", copy=COPY, **by))):
        await change()
        assert graph() != before
        assert (await door.undo("acme", family=family, **ACTOR))["not_restored"] == 0
        assert graph() == before and server.everything()[COPY_TABLE] == []


# ── two connections ──────────────────────────────────────────────────────────────────────

def one_row(world):
    """A relation that every step wants: a loop that one contact told, over a persona's limit."""
    chess, judo, ada = world.node("Chess", idle=40), world.node("Judo"), world.node("Ada Quill", "PERSON")
    world.edge(judo, "NEAR", ada, _heard_by_a=1), world.edge(ada, "AT", world.node("14:30"))
    return world.edge(chess, "NEAR", chess, audience="identity:ada-01", _heard_by_a=1)


async def clean_up(conn, edge, trail):
    code = (await cleanup.simulate(conn, "acme", parts(trail), now=CLOCK))["code"]
    return await cleanup.apply(conn, "acme", code, parts(trail), now=CLOCK, **ACTOR)


STEPS = {
    "clean-up": clean_up,
    "limit": lambda conn, edge, trail: trim(conn, "acme", {"a": 1}, rules=LIMITS, copy=COPY, trail=trail, now=NOW, **ACTOR),
    "purge": lambda conn, edge, trail: purge_listed(conn, "acme", ["identity:ada-01"], prefix="ada", erasure=True,
                                                    trail=trail, **ACTOR),
    "erase": lambda conn, edge, trail: erase_contact(conn, "acme", ["ada-01"], name="Ada Quill", copy=COPY, trail=trail,
                                                     **ACTOR),
    "verdict": lambda conn, edge, trail: set_verdict(conn, "acme", edge, False, trail=trail, **ACTOR),
}


class Pausing(ServerTrail):
    """It stops where the line of the trail is written: the step holds its locks, and has deleted nothing yet."""

    def __init__(self):
        super().__init__()
        self.reached, self.go = asyncio.Event(), asyncio.Event()

    async def record(self, conn, entry):
        self.reached.set()
        await self.go.wait()
        return await super().record(conn, entry)


async def begin(server, step, edge):
    """The step, started and stopped with its locks held."""
    trail = Pausing()
    task = asyncio.ensure_future(STEPS[step](await server.connection(), edge, trail))
    reached = asyncio.ensure_future(trail.reached.wait())
    await asyncio.wait({task, reached}, return_when=asyncio.FIRST_COMPLETED)
    assert trail.reached.is_set(), task
    return task, trail


async def waits(server, step, edge):
    """The step, started and waiting for a lock that somebody holds."""
    conn = await server.connection()
    task = asyncio.ensure_future(STEPS[step](conn, edge, ServerTrail()))
    while not task.done() and not server.is_waiting(conn.pid):
        await asyncio.sleep(0.02)
    assert not task.done(), task
    return task


async def answer(waiting):
    """``done``, or the reason it was refused for. Anything of the driver's is an error of the test."""
    try:
        out = await waiting
    except UpkeepRefused as refusal:
        return refusal.reason
    return out.state if isinstance(out, Erasure) else "done"


@pytest.mark.parametrize("first, second", [
    ("clean-up", "purge"), ("clean-up", "erase"), ("clean-up", "verdict"), ("clean-up", "limit"),
    ("limit", "purge"), ("limit", "erase"), ("limit", "verdict"),
    ("purge", "clean-up"), ("erase", "clean-up"), ("verdict", "clean-up"), ("verdict", "erase")], ids="-".join)
async def test_two_steps_that_want_the_same_row_take_turns(server, first, second):
    """The first stops with its locks, the second asks and waits, and the first goes on to the row they both want. One
    that had taken the row before the table would hold it now, and each would wait for the other."""
    edge = one_row(server)
    task, trail = await begin(server, first, edge)
    other = await waits(server, second, edge)
    trail.go.set()
    assert await answer(task) in ("done", "complete")
    assert await answer(other) in ("done", "complete", *(["edge_missing"] if second == "verdict" else []))
    left = server.db.execute("SELECT count(*) FROM knowledge_edges WHERE id = %s", (edge,)).fetchone()[0]
    assert left == 0 and all("40P01" not in one.refused for one in server.opened)


@pytest.mark.parametrize("first, seconds", [("clean-up", ("purge", "erase", "limit", "verdict", "clean-up")),
                                            ("limit", ("purge", "erase", "verdict", "clean-up")),
                                            ("verdict", ("purge", "erase", "limit", "clean-up"))],
                         ids=["clean-up", "limit", "verdict"])
async def test_who_waits_too_long_is_busy_and_changed_nothing(server, first, seconds):
    edge = one_row(server)
    before = server.everything()
    task, trail = await begin(server, first, edge)
    answers = await asyncio.gather(*[answer(await waits(server, step, edge)) for step in seconds])
    assert answers == ["busy"] * len(seconds) and server.everything() == before
    trail.go.set()
    assert await answer(task) == "done"
    assert await answer(STEPS["erase"](await server.connection(), edge, ServerTrail())) == "complete"
    assert server.db.execute("SELECT count(*) FROM knowledge_nodes WHERE label = 'Ada Quill'").fetchone()[0] == 0


async def test_two_verdicts_do_not_wait_for_each_other(server):
    edge = one_row(server)
    task, trail = await begin(server, "verdict", edge)
    other = await set_verdict(await server.connection(), "acme", edge - 1, False, trail=ServerTrail(), **ACTOR)
    assert other["changed"] is True and not task.done()
    trail.go.set()
    assert await answer(task) == "done"


# ── a person leaves whole, or not at all ─────────────────────────────────────────────────

async def person(server):
    """Everything one contact can leave, with a copy that names them."""
    company(server, "acme", 1)
    conn = await server.connection()
    await clean_up(conn, None, ServerTrail())
    assert len(server.everything()[COPY_TABLE]) > 5
    return conn


def erase(conn, trail=None):
    return erase_contact(conn, "acme", ["ada-01"], name="Ada Quill", copy=COPY, trail=trail or ServerTrail(),
                         id_pattern=WHO, search_name=same_folded, **ACTOR)


async def test_an_error_of_the_server_at_any_statement_leaves_the_whole_person(server):
    conn = await person(server)
    before, at = server.everything(), 0
    while True:
        at += 1
        conn.log, conn.breaks_at = [], at
        try:
            out = await erase(conn)
        except (UpkeepRefused, psycopg.errors.DivisionByZero):
            assert server.everything() == before, conn.log[-1]
            continue
        break
    assert at > 12 and out.complete and out.nodes and out.copies          # past the last one, all of it left
    rows = json.dumps([server.everything()[table] for table in ("knowledge_nodes", "knowledge_edges", COPY_TABLE)])
    assert "ada-01" not in rows and "ada quill" not in rows.lower()


async def test_a_lock_that_does_not_come_after_the_first_one_is_busy_and_leaves_the_whole_person(server):
    """The graph is free and the copy is not: the relations and the node are deleted by then, and come back."""
    conn = await person(server)
    before = server.everything()
    with psycopg.connect(DSN, connect_timeout=3) as holder:
        holder.execute(f"LOCK TABLE {COPY_TABLE} IN ACCESS EXCLUSIVE MODE")
        assert await erase(conn) == Erasure("busy")
        holder.rollback()
    assert conn.refused == ["55P03"] and server.everything() == before
    assert (await erase(conn)).complete


async def test_a_deadlock_with_somebody_else_is_busy_and_leaves_the_whole_person(server):
    """Somebody holds the copy and waits for the graph, which the erasure holds; then the erasure asks for the copy. The
    server gives up the one that finds the circle, so the other has to have looked already, and found none."""
    conn, other, trail = await person(server), await server.connection(), Pausing()
    before = server.everything()
    task = asyncio.ensure_future(erase(conn, trail))
    await trail.reached.wait()

    async def the_other_way_round():
        async with other.transaction():
            await other.execute(f"LOCK TABLE {COPY_TABLE} IN ACCESS EXCLUSIVE MODE")
            await other.execute("LOCK TABLE knowledge_nodes IN ROW EXCLUSIVE MODE")

    rival = asyncio.ensure_future(the_other_way_round())
    while not rival.done() and not server.is_waiting(other.pid):
        await asyncio.sleep(0.02)
    looks_after = server.db.execute("SELECT setting::float / 1000 FROM pg_settings WHERE name = 'deadlock_timeout'")
    await asyncio.sleep(looks_after.fetchone()[0] * 1.5)
    trail.go.set()
    assert await task == Erasure("busy")
    await rival
    assert conn.refused == ["40P01"] and other.refused == [] and server.everything() == before
    assert (await erase(conn)).complete
