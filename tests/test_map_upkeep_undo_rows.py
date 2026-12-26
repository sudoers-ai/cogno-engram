"""``map_upkeep.undo_rows``: the copy holds what left as it was, says so truthfully, and forgets."""

from __future__ import annotations

from datetime import timedelta

import pytest

from cogno_engram.map_upkeep import UndoRows, UpkeepRefused, expiry_rider
from cogno_engram.map_upkeep.undo_rows import MAX_DAYS, family_of, identifier

from map_upkeep_support import COPY_TABLE, NOW, Graph, LockNotAvailable, same_folded, stamp

COPY = UndoRows(COPY_TABLE)
N, E = "knowledge_nodes", "knowledge_edges"
OLD, NEW = "00000000000000000001", "00000000000000000002"


async def copied(*labels, run=OLD, scope="acme", graph=None, **attributes):
    graph = graph or Graph()
    await COPY.prepare(graph)
    ids = [graph.node(label, scope=scope, **attributes) for label in labels]
    await COPY.keep(graph, scope, run, N, dict.fromkeys(ids, True))
    return graph, ids


# ── kept, and read back ──────────────────────────────────────────────────────────────────

async def test_the_copy_is_the_row_and_says_whether_it_goes():
    graph = Graph()
    await COPY.prepare(graph)
    await COPY.prepare(graph)                             # it is asked before every run
    one, two = graph.node("Chess", note="a"), graph.node("Pottery")
    edge = graph.edge(one, "NEAR", two, audience="identity:ada")
    await COPY.keep(graph, "acme", OLD, N, {one: True, two: False})
    await COPY.keep(graph, "acme", OLD, E, {edge: True})
    assert await COPY.held(graph, "acme", OLD, N) == {one: True, two: False}
    assert await COPY.held(graph, "acme", OLD, E) == {edge: True}
    (first, second), = [await COPY.rows(graph, "acme", OLD, N)]
    assert (first[0], first[1]["label"]) == (False, "Pottery")            # the changed ones first
    assert second[0] is True and second[1]["attributes"] == {"note": "a"}
    assert second[1]["embedding"] == "[0.5]" and second[1]["scope"] == "acme"
    assert (await COPY.rows(graph, "acme", OLD, E))[0][1]["audience"] == "identity:ada"


async def test_only_a_copy_equal_to_the_stored_row_counts_as_held():
    graph, (one, two) = await copied("Chess", "Pottery")
    graph.db.execute("UPDATE knowledge_nodes SET node_type = 'OBJECT' WHERE id = ?", (one,))
    assert await COPY.held(graph, "acme", OLD, N) == {two: True}
    graph.db.execute("DELETE FROM knowledge_nodes WHERE id = ?", (two,))
    assert await COPY.held(graph, "acme", OLD, N) == {}


async def test_a_run_is_one_companys_and_one_tables():
    graph, (mine,) = await copied("Chess")
    _, (theirs,) = await copied("Chess", scope="globex", graph=graph)
    await COPY.keep(graph, "acme", NEW, N, {theirs: True})                 # a row of another company
    assert await COPY.held(graph, "acme", NEW, N) == {}
    assert await COPY.held(graph, "acme", OLD, N) == {mine: True}
    assert await COPY.held(graph, "globex", OLD, N) == {theirs: True}
    assert await COPY.held(graph, "acme", OLD, E) == {} == await COPY.held(graph, "acme", "9", N)
    assert [r["id"] for _, r in await COPY.rows(graph, "globex", OLD, N)] == [theirs]
    assert await COPY.drop(graph, "globex", OLD) == 1
    assert await COPY.held(graph, "acme", OLD, N) == {mine: True}


@pytest.mark.parametrize("table", ["turns", "", "knowledge_nodes; DROP TABLE turns"])
async def test_only_the_rows_of_the_graph_are_copied(table):
    graph = Graph()
    await COPY.prepare(graph)
    for ask in (COPY.keep(graph, "acme", OLD, table, {1: True}), COPY.held(graph, "acme", OLD, table),
                COPY.rows(graph, "acme", OLD, table)):
        with pytest.raises(UpkeepRefused) as refused:
            await ask
        assert refused.value.reason == "copy_failed"


async def test_the_last_run_is_of_its_family_and_of_its_days():
    graph, _ = await copied("Chess")
    assert await COPY.last_run(graph, "acme", "", 15) == OLD
    await copied("Yoga", run="limit:" + NEW, graph=graph)
    await copied("Tango", run="purge:" + OLD, graph=graph)
    assert await COPY.last_run(graph, "acme", "", 15) == OLD
    assert await COPY.last_run(graph, "acme", "limit", 15) == "limit:" + NEW
    assert await COPY.last_run(graph, "acme", "purge", 15) == "purge:" + OLD
    assert await COPY.last_run(graph, "globex", "", 15) is None
    await copied("Judo", run=NEW, graph=graph)
    assert await COPY.last_run(graph, "acme", "", 15) == NEW
    graph.clock = NOW + timedelta(days=15)
    assert await COPY.last_run(graph, "acme", "", 15) is None


def test_the_family_is_the_word_before_the_colon():
    assert [family_of(run) for run in (OLD, "limit:" + OLD, "purge:x:y")] == ["", "limit", "purge"]


@pytest.mark.parametrize("name", ["", "Copy", "copy rows", "copy;", "1copy", "c" * 64, 'a"b', None, "c\n"],
                         ids=repr)
def test_a_name_that_goes_into_a_statement_is_a_plain_one(name):
    with pytest.raises(ValueError):
        identifier(name)
    with pytest.raises(ValueError):
        UndoRows(name)
    with pytest.raises(ValueError):
        UndoRows("graph_copy", scope_column=name)


@pytest.mark.parametrize("ask", ["prepare", "forget_contact", "expire"])
async def test_nobody_waits_for_the_table_of_the_copy_for_ever(ask):
    """All the companies share it, so somebody else's run may be holding it. The limit is set in the same transaction, and
    before the table is touched; what the driver raises when it is over is ``busy``."""
    graph, _ = await copied("Chess")
    for copy, limit in ((COPY, "5s"), (UndoRows(COPY_TABLE, lock_seconds=2), "2s")):
        def run():
            return {"prepare": lambda: copy.prepare(graph), "expire": lambda: copy.expire(graph, now=0, days=1),
                    "forget_contact": lambda: copy.forget_contact(graph, "acme", ["ada"], name="Ada Quill")}[ask]()

        graph.log.clear()
        await run()
        assert graph.log[:2] == ["BEGIN", f"SET LOCAL lock_timeout = '{limit}'"] and graph.log[-1] == "COMMIT"
        assert [s for s in graph.log if COPY_TABLE in s] and graph.log.count("BEGIN") == 1
        graph.before.append((COPY_TABLE, LockNotAvailable()))
        with pytest.raises(UpkeepRefused) as refused:
            await run()
        assert refused.value.reason == "busy" and len(graph.copied()) == 1


@pytest.mark.parametrize("seconds", [0, -1, 3601, True, 1.5, "5", None], ids=ascii)
def test_the_wait_is_a_whole_number_of_seconds_and_never_no_limit(seconds):
    with pytest.raises(ValueError):
        UndoRows(COPY_TABLE, lock_seconds=seconds)


async def test_a_table_that_is_already_there_keeps_its_own_names():
    graph = Graph()
    old = UndoRows("kept_rows", scope_column="company", index="kept_rows_by_run")
    await old.prepare(graph)
    assert graph.one("SELECT count(*) FROM sqlite_master WHERE name = 'kept_rows_by_run'") == (1,)
    one = graph.node("Chess")
    await old.keep(graph, "acme", OLD, N, {one: True})
    assert graph.one("SELECT company, run FROM kept_rows") == ("acme", OLD)
    assert await old.last_run(graph, "acme", "", 1) == OLD
    assert await old.held(graph, "acme", OLD, N) == {one: True}
    assert await old.forget_contact(graph, "acme", ["ada"], name="Chess") == 1


# ── it forgets one contact ───────────────────────────────────────────────────────────────

async def test_the_copy_forgets_what_names_one_contact():
    graph, _ = await copied("Chess", identity_id="ada")
    await copied("Ada Quill", "Ada", "Pottery", graph=graph)
    await copied("ADA QUILL", kind="PERSON", graph=graph)
    a, b = graph.node("x1"), graph.node("x2")
    for audience in ("identity:ada", "identity:ada-2", "identity:adam", "tenant"):
        edge = graph.edge(a, "R" + audience, b, audience=audience)
        await COPY.keep(graph, "acme", OLD, E, {edge: True})
    await copied("Ada Quill", scope="globex", identity_id="ada", graph=graph)
    assert await COPY.forget_contact(graph, "acme", ["ada", "ada-2", "ada", ""], name=" Ada  Quill ",
                                     search_name=same_folded) == 5
    left = {(s, j.get("label") or j["audience"]) for s, j in
            graph.db.execute(f"SELECT scope, stored FROM {COPY_TABLE}")}
    assert left == {("acme", "Ada"), ("acme", "Pottery"), ("acme", "identity:adam"), ("acme", "tenant"),
                    ("globex", "Ada Quill")}


async def test_with_no_search_only_the_same_name_leaves_and_one_letter_is_no_name():
    graph, _ = await copied("Ada Quill", "A")
    await copied("ada quill", kind="PERSON", graph=graph)
    assert await COPY.forget_contact(graph, "acme", ["ada"], name="A") == 0
    assert await COPY.forget_contact(graph, "acme", ["ada"], name=None) == 0
    assert await COPY.forget_contact(graph, "acme", ["ada"], name="Ada Quill") == 1
    assert await COPY.forget_contact(graph, "acme", ["ada"], name="Ada Quill") == 0


async def test_two_letters_are_a_name_and_a_blank_id_is_nobody():
    graph, _ = await copied("Bo", "Boa")
    await copied("Chess", graph=graph, identity_id="")
    assert await COPY.forget_contact(graph, "acme", ["bo-1", "", " "], name="Bo") == 1
    assert {j["label"] for j, in graph.db.execute(f"SELECT stored FROM {COPY_TABLE}")} == {"Boa", "Chess"}


async def test_a_relation_called_like_the_person_is_not_a_node_of_theirs():
    graph = Graph()
    await COPY.prepare(graph)
    edge = graph.edge(graph.node("Chess"), "NEAR", graph.node("Yoga"))
    graph.db.execute(f"INSERT INTO {COPY_TABLE} (scope, run, kind, gone, stored) VALUES "
                     "('acme', '1', 'knowledge_edges', 1, '{\"id\": 1, \"label\": \"Ada Quill\"}')")
    assert edge and await COPY.forget_contact(graph, "acme", ["ada"], name="Ada Quill") == 0


async def test_the_id_is_found_inside_a_row_by_the_callers_pattern():
    graph, _ = await copied("Chess", heard_of="room~ada-1", )
    await copied("Pottery", heard_of="ada-12", graph=graph)
    assert await COPY.forget_contact(graph, "acme", ["ada-1"]) == 0
    assert await COPY.forget_contact(graph, "acme", ["ada-1"], id_pattern=r"\bada-1\b") == 1
    # The embedding is numbers: an id made of digits is not looked for in them.
    assert await COPY.forget_contact(graph, "acme", ["0.5"], id_pattern="0\\.5") == 0


@pytest.mark.parametrize("pattern", ["", "x*", "(", "a|", 7], ids=repr)
async def test_a_pattern_that_finds_everything_or_cannot_be_read_is_refused(pattern):
    graph, _ = await copied("Chess")
    with pytest.raises(UpkeepRefused) as refused:
        await COPY.forget_contact(graph, "acme", ["ada"], id_pattern=pattern)
    assert refused.value.reason == "bad_pattern" and len(graph.copied()) == 1


@pytest.mark.parametrize("contacts", [[], [""], ["  "], "ada", [None]], ids=repr)
async def test_nobody_is_not_a_contact(contacts):
    graph, _ = await copied("Chess", identity_id="")
    with pytest.raises(UpkeepRefused) as refused:
        await COPY.forget_contact(graph, "acme", contacts)
    assert refused.value.reason == "contact_missing" and len(graph.copied()) == 1


async def test_a_blank_company_forgets_nothing():
    graph, _ = await copied("Chess", identity_id="ada")
    with pytest.raises(UpkeepRefused) as refused:
        await COPY.forget_contact(graph, " ", ["ada"])
    assert refused.value.reason == "tenant_missing" and len(graph.copied()) == 1


# ── it expires ───────────────────────────────────────────────────────────────────────────

async def test_the_copies_past_their_days_leave_in_every_company():
    graph, _ = await copied("Chess")
    await copied("Yoga", scope="globex", graph=graph)
    graph.clock = NOW + timedelta(days=10)
    await copied("Judo", graph=graph)
    now = (NOW + timedelta(days=10)).timestamp()
    assert await COPY.expire(graph, now=now, days=10) == 0                 # exactly ten days is not past
    graph.clock += timedelta(seconds=1)
    assert await COPY.expire(graph, now=now + 1, days=10) == 2
    assert [label for label, in graph.db.execute(
        f"SELECT json_extract(stored, '$.label') FROM {COPY_TABLE}")] == ["Judo"]


async def test_a_clock_that_runs_ahead_or_behind_takes_nothing_early():
    graph, _ = await copied("Chess")
    ahead = (NOW + timedelta(days=400)).timestamp()
    assert await COPY.expire(graph, now=ahead, days=10) == 0               # the database knows what day it is
    graph.clock = NOW + timedelta(days=400)
    assert await COPY.expire(graph, now=NOW.timestamp(), days=10) == 0
    assert await COPY.expire(graph, now=ahead, days=10) == 1


async def test_the_longest_a_copy_is_kept_is_ten_years():
    graph, _ = await copied("Chess")
    assert MAX_DAYS == 3650 and await COPY.expire(graph, now=graph.clock.timestamp(), days=3650) == 0


@pytest.mark.parametrize("days", [0, -1, True, 1.5, None, MAX_DAYS + 1], ids=str)
async def test_the_days_of_a_copy_are_a_whole_number(days):
    graph, _ = await copied("Chess")
    graph.clock = NOW + timedelta(days=400)
    with pytest.raises(ValueError):
        await COPY.expire(graph, now=graph.clock.timestamp(), days=days)
    with pytest.raises(ValueError):
        expiry_rider(graph.connect, COPY, days=days)
    assert len(graph.copied()) == 1


@pytest.mark.parametrize("now", [float("nan"), float("inf"), -1, "today", True, 1e12], ids=str)
async def test_what_is_not_a_moment_expires_nothing(now):
    graph, _ = await copied("Chess")
    graph.clock = NOW + timedelta(days=400)
    with pytest.raises(UpkeepRefused) as refused:
        await COPY.expire(graph, now=now, days=1)
    assert refused.value.reason == "bad_clock" and len(graph.copied()) == 1


async def test_the_rider_opens_its_own_connection_and_creates_the_table():
    graph = Graph()
    ride = expiry_rider(graph.connect, COPY, days=1)
    assert ride.__name__ == "undo_copy_expiry" and graph.opened == 0
    assert await ride(NOW.timestamp()) == 0
    graph.db.execute(f"INSERT INTO {COPY_TABLE} (scope, run, kind, gone, stored, created_at) "
                     "VALUES ('acme', '1', 'knowledge_nodes', 1, '{}', ?)", (stamp(NOW - timedelta(days=3)),))
    assert await ride(NOW.timestamp()) == 1 and (graph.opened, graph.open) == (2, 0)
