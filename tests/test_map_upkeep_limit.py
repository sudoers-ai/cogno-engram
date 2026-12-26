"""``map_upkeep.limit``: who leaves when a persona has too many subjects, and what never does."""

from __future__ import annotations

from datetime import timedelta

import pytest

from cogno_engram.map_upkeep import (LIMIT, LimitRules, Marks, NightlyLimit, UndoRows, UpkeepRefused, cleanup,
                                     trim)
from cogno_engram.map_upkeep.limit import MAX_LIMIT, plan
from cogno_engram.write_loss import scope_digest

from map_upkeep_support import COPY_TABLE, NOW, BrokenCopy, Graph, LinesTrail, parts, right

MARKS = Marks(prefix="_heard_by_", company="_everyone")
RULES = LimitRules(marks=MARKS, subject_types=("CONCEPT", "OBJECT"), stale_days=20)
COPY = UndoRows(COPY_TABLE)
N, E = "knowledge_nodes", "knowledge_edges"
ZERO = {"personas": 0, "subjects": 0, "nodes": 0, "edges": 0}


def by(*personas):
    return {f"_heard_by_{p}": 1 for p in personas}


def ago(days):
    return NOW - timedelta(days=days)


# ── the plan, over plain rows ────────────────────────────────────────────────────────────

def test_the_untouched_leave_first_and_then_the_least_used():
    subjects = {1: ago(1), 2: ago(30), 3: ago(21), 4: ago(3), 5: ago(2)}
    edges = [(10, 1, 1, "A"), (20, 2, 9, "A"), (21, 2, 8, "A"), (30, 3, 9, "A"), (40, 4, 9, "A"), (50, 5, 9, "A"),
             (51, 5, 8, "A")]
    # 2 and 3 are untouched, the longest first; then 4 and 1 have one relation each, the older first.
    left = {limit: plan(subjects, edges, {"A": limit}, stale_days=20, now=NOW).subjects for limit in range(1, 6)}
    assert left == {5: (), 4: (2,), 3: (2, 3), 2: (2, 3, 4), 1: (1, 2, 3, 4)}


def test_untouched_is_longer_than_the_days_and_not_the_day_itself():
    edges = [(10, 1, 9, "A"), (11, 1, 8, "A"), (20, 2, 9, "A")]
    assert plan({1: ago(20), 2: ago(1)}, edges, {"A": 1}, stale_days=20, now=NOW).subjects == (2,)
    assert plan({1: ago(20.01), 2: ago(1)}, edges, {"A": 1}, stale_days=20, now=NOW).subjects == (1,)


def test_a_relation_two_personas_learned_loses_one_mark_and_stays():
    out = plan({1: ago(2), 2: ago(1)}, [(10, 1, 9, "AB"), (20, 2, 9, "A")], {"A": 1, "B": 5}, stale_days=20, now=NOW)
    assert out.unmark == {10: frozenset("A")} and out.gone == ()
    assert (out.held, out.left) == ({"A": 2, "B": 1}, {"A": 1, "B": 0})


def test_a_persona_with_no_limit_loses_nothing():
    out = plan({1: ago(2), 2: ago(1)}, [(10, 1, 9, "A"), (20, 2, 9, "A")], {"B": 1}, stale_days=20, now=NOW)
    assert out.unmark == {} and out.gone == () and out.held == {"B": 0}


def test_two_subjects_of_one_relation_leave_together():
    out = plan({1: ago(3), 2: ago(2), 3: ago(1)}, [(10, 1, 2, "A"), (20, 3, 9, "A")], {"A": 1}, stale_days=20, now=NOW)
    assert out.gone == (10,) and out.subjects == (1, 2) and out.left == {"A": 2}
    # Also when a third one, older than the second, was next in the queue: one is left, so it stays.
    out = plan({1: ago(3), 2: ago(1), 3: ago(2)}, [(10, 1, 2, "A"), (20, 3, 9, "A")], {"A": 1}, stale_days=20, now=NOW)
    assert out.gone == (10,) and out.subjects == (1, 2) and out.left == {"A": 2}


def test_a_subject_that_loses_one_of_its_relations_stays_with_the_others():
    subjects = {1: ago(30), 2: ago(25), 3: ago(1)}
    edges = [(10, 1, 2, "A"), (20, 2, 9, "A"), (30, 3, 9, "A")]
    out = plan(subjects, edges, {"A": 2}, stale_days=20, now=NOW)
    assert (out.gone, out.held, out.left) == ((10,), {"A": 3}, {"A": 1})
    # The fewest relations are counted when it begins: 2 loses one here, and it does not jump the queue.
    assert plan(subjects, edges, {"A": 1}, stale_days=20, now=NOW).gone == (10, 20)


@pytest.mark.parametrize("limits", [{"A": 0}, {"A": -3}, {"A": True}, {"A": 2.0}, {"A": None}, {"A": "2"}, {"": 2},
                                    {" ": 2}, {7: 2}, {"A": MAX_LIMIT + 1}, {"A": float("nan")}, None, ["A"]],
                         ids=repr)
def test_a_limit_that_would_take_everything_or_is_no_number_is_refused(limits):
    with pytest.raises(UpkeepRefused) as refused:
        plan({1: ago(2)}, [(10, 1, 9, "A")], limits, stale_days=20, now=NOW)
    assert refused.value.reason == "bad_limit"


@pytest.mark.parametrize("now", [None, NOW.replace(tzinfo=None), 7, "now"], ids=repr)
def test_now_is_a_moment_with_its_zone(now):
    with pytest.raises(UpkeepRefused) as refused:
        plan({1: ago(2)}, [], {"A": 1}, stale_days=20, now=now)
    assert refused.value.reason == "bad_clock"


# ── who learned a relation ───────────────────────────────────────────────────────────────

def test_a_relation_is_of_who_marked_it_unless_it_is_the_companys():
    assert MARKS.of({**by("A", "B"), "note": 1}) == {"A", "B"} and MARKS.key("A") == "_heard_by_A"
    assert MARKS.of({**by("A"), "_everyone": True}) == frozenset()
    assert MARKS.of({**by("A"), "_everyone": False}) == {"A"}
    assert MARKS.of(None) == MARKS.of([]) == MARKS.of({}) == frozenset()


@pytest.mark.parametrize("prefix,company", [("heard_", "_everyone"), ("_by_", "everyone"), ("", "_all"), ("_", "_all"),
                                            ("_by_", "_by_all"), ("_by_%", "_all"), ('_b"', "_all"), (None, "_all")],
                         ids=repr)
def test_the_marks_are_keys_that_are_never_rendered_and_never_confused(prefix, company):
    with pytest.raises(ValueError):
        Marks(prefix=prefix, company=company)


@pytest.mark.parametrize("types", [(), ["CONCEPT"], ("CONCEPT", ""), ("CONCEPT", None), ("CONCEPT", "PERSON"),
                                   ("ANIMAL",), "CONCEPT"], ids=repr)
def test_a_person_or_an_animal_is_never_a_subject(types):
    with pytest.raises(ValueError):
        LimitRules(marks=MARKS, subject_types=types, stale_days=20)


@pytest.mark.parametrize("days", [0, -1, True, 2.5, None], ids=repr)
def test_the_days_of_a_subject_are_a_whole_number(days):
    with pytest.raises(ValueError):
        LimitRules(marks=MARKS, subject_types=("CONCEPT",), stale_days=days)
    LimitRules(marks=MARKS, subject_types=("CONCEPT",), stale_days=1)


# ── over the rows ────────────────────────────────────────────────────────────────────────

async def cut(graph, limits, trail=None, copy=COPY, scope="acme", now=NOW):
    return await trim(graph, scope, limits, rules=RULES, copy=copy, trail=trail or LinesTrail(), actor="system",
                      now=now)


async def shelf(personas=("A",), labels=("Chess", "Judo", "Yoga")):
    """A person and three subjects of theirs, the first the longest untouched."""
    graph = Graph()
    await COPY.prepare(graph)
    ada = graph.node("Ada Quill", "PERSON")
    nodes = [graph.node(label, idle=10 - i) for i, label in enumerate(labels)]
    return graph, ada, nodes, [graph.edge(ada, "LIKES", n, note=1, **by(*personas)) for n in nodes]


@pytest.mark.parametrize("days_later,leaves", [(0, 1), (11, 0)], ids=str)
async def test_untouched_is_measured_from_the_now_it_was_given(days_later, leaves):
    graph, ada, nodes, _ = await shelf()
    graph.edge(ada, "PLAYS", nodes[0], **by("A"))         # the oldest has two relations: it leaves only as untouched
    await cut(graph, {"A": 2}, now=NOW + timedelta(days=days_later))
    assert [n for n in nodes if n not in graph.nodes] == [nodes[leaves]]


async def test_nobody_over_the_limit_locks_nothing_and_writes_nothing():
    graph, *_ = await shelf()
    before = graph.everything()
    graph.log.clear()
    assert await cut(graph, {"A": 3}) == ZERO
    assert graph.everything() == before and "BEGIN" not in graph.log


async def test_the_excess_leaves_with_its_relation_copied_first():
    graph, ada, nodes, edges = await shelf()
    before = graph.rows_of_the_graph()
    assert await cut(graph, {"A": 1}) == {"personas": 1, "subjects": 2, "nodes": 2, "edges": 2}
    assert graph.nodes == [ada, nodes[2]] and graph.edges == [edges[2]]
    assert graph.copied() == [(E, edges[0], True), (E, edges[1], True), (N, nodes[0], True), (N, nodes[1], True)]
    log = graph.log
    first_change = min(i for i, s in enumerate(log) if s.startswith(("UPDATE", "DELETE")))
    assert log.index("LOCK TABLE knowledge_nodes, knowledge_edges IN SHARE ROW EXCLUSIVE MODE") \
        < max(i for i, s in enumerate(log) if f"FROM {COPY_TABLE} c" in s) \
        < log.index("TRAIL graph.limit") < first_change
    assert graph.one("SELECT actor, target, detail FROM trail_lines") == (
        "system", "knowledge_graph", {"personas": 1, "subjects": 2, "nodes": 2, "edges": 2})
    # ... and the undo of a clean-up never takes it for its own.
    with pytest.raises(UpkeepRefused):
        await cleanup.undo(graph, "acme", parts(), actor="kim")
    assert (await cleanup.undo(graph, "acme", parts(), actor="kim", family=LIMIT))["not_restored"] == 0
    assert graph.rows_of_the_graph() == before


async def test_what_another_persona_learned_only_loses_a_mark_and_undo_gives_it_back():
    graph, _, nodes, edges = await shelf(personas=("A", "B"))
    assert await cut(graph, {"A": 2}) == {"personas": 1, "subjects": 1, "nodes": 0, "edges": 0}
    assert graph.one("SELECT attributes FROM knowledge_edges WHERE id = ?", edges[0]) == ({"note": 1, **by("B")},)
    assert graph.copied() == [(E, edges[0], False)]
    graph.db.execute("""UPDATE knowledge_edges SET attributes = '{"_heard_by_B":2,"later":1}' WHERE id = ?""",
                     (edges[0],))
    await cleanup.undo(graph, "acme", parts(), actor="kim", family=LIMIT)
    assert graph.one("SELECT attributes FROM knowledge_edges WHERE id = ?", edges[0]) == (
        {"note": 1, "later": 1, "_heard_by_A": 1, "_heard_by_B": 2},)


async def test_a_subject_with_another_relation_stays_when_it_leaves_a_persona():
    graph, ada, nodes, edges = await shelf()
    kept = graph.edge(ada, "TEACHES", nodes[0], status="rejected", **by("A"))
    assert await cut(graph, {"A": 2}) == {"personas": 1, "subjects": 1, "nodes": 0, "edges": 1}
    assert nodes[0] in graph.nodes and graph.edges == [*edges[1:], kept]
    graph, ada, nodes, edges = await shelf()              # at the other end of the relation, too
    kept = graph.edge(nodes[0], "KNOWN_TO", ada)
    assert (await cut(graph, {"A": 2}))["nodes"] == 0 and kept in graph.edges


async def test_people_other_types_and_other_companies_do_not_count():
    graph, ada, nodes, edges = await shelf()
    for label, kind in (("Ben Osei", "PERSON"), ("Rex", "ANIMAL"), ("Globex", "ORG")):
        graph.edge(ada, "KNOWS", graph.node(label, kind, idle=90), **by("A"))
    theirs = graph.node("Chess", scope="globex", idle=90), graph.node("Judo", scope="globex", idle=90)
    graph.edge(*(theirs[0], "NEAR", theirs[1]), scope="globex", **by("A"))
    assert await cut(graph, {"A": 3}) == ZERO
    assert (await cut(graph, {"A": 1}))["subjects"] == 2 and graph.ids(N, "globex") == list(theirs)


async def test_the_companys_relations_and_the_ones_marked_right_are_nobodys_excess():
    graph, ada, nodes, edges = await shelf()
    graph.db.execute("UPDATE knowledge_edges SET attributes = json_set(attributes, '$._everyone', json('true')) "
                     "WHERE id = ?", (edges[0],))
    trail = LinesTrail()
    await right(graph, trail, edges[1])
    assert await cut(graph, {"A": 1}, trail) == ZERO
    await right(graph, trail, edges[1], "rejected")
    assert (await cut(graph, {"A": 1}, trail))["subjects"] == 1 and graph.edges == [edges[0], edges[2]]


@pytest.mark.parametrize("missing,reason", [("copy", "copy_missing"), ("trail", "trail_missing")])
async def test_with_no_copy_or_no_trail_nothing_begins(missing, reason):
    graph, *_ = await shelf()
    graph.log.clear()
    carriers = {"copy": COPY, "trail": LinesTrail(), missing: None}
    with pytest.raises(UpkeepRefused) as refused:
        await trim(graph, "acme", {"A": 1}, rules=RULES, actor="system", now=NOW, **carriers)
    assert refused.value.reason == reason and graph.log == []


async def test_a_copy_or_a_trail_that_fails_takes_nothing():
    for way in ("raises", "writes nothing", "misses one", "says none leaves", "alters a row", "cannot be read"):
        graph, *_ = await shelf()
        before = graph.everything()
        with pytest.raises(UpkeepRefused) as refused:
            await cut(graph, {"A": 1}, copy=BrokenCopy(way))
        assert refused.value.reason == "copy_failed" and graph.everything() == before
    graph, *_ = await shelf()
    before, trail = graph.everything(), LinesTrail()
    trail.answer = 1
    with pytest.raises(UpkeepRefused) as refused:
        await cut(graph, {"A": 1}, trail)
    assert refused.value.reason == "trail_failed" and graph.everything() == before


async def test_a_blank_company_a_bad_limit_and_a_foreign_row_take_nothing():
    graph, ada, nodes, _ = await shelf()
    before = graph.everything()
    for ask, reason in (({"scope": " "}, "tenant_missing"), ({"limits": {"A": 0}}, "bad_limit"),
                        ({"limits": None}, "bad_limit")):
        with pytest.raises(UpkeepRefused) as refused:
            await cut(graph, **{"limits": {"A": 1}, **ask})
        assert refused.value.reason == reason
    assert graph.everything() == before
    graph.edge(nodes[0], "NEAR", graph.node("Chess", scope="globex"), scope="globex")
    before = graph.everything()
    with pytest.raises(UpkeepRefused) as refused:
        await cut(graph, {"A": 1})
    assert refused.value.reason == "foreign_rows" and graph.everything() == before


async def test_it_decides_again_under_the_lock():
    graph, ada, nodes, edges = await shelf()
    graph.before.append(("LOCK TABLE", lambda: graph.db.execute(
        "UPDATE knowledge_nodes SET updated_at = (SELECT max(updated_at) FROM knowledge_nodes) || '' WHERE id = ?",
        (nodes[0],))))
    await cut(graph, {"A": 2})
    assert graph.nodes == [ada, nodes[0], nodes[2]]       # it was mentioned meanwhile: the next one leaves


class Meddler(LinesTrail):
    """Something else writes the graph after the copy was confirmed."""

    def __init__(self, *statement):
        super().__init__()
        self.statement = statement

    async def record(self, conn, entry):
        conn.db.execute(*self.statement)
        return await super().record(conn, entry)


async def test_what_leaves_is_what_was_copied_or_nothing_leaves():
    for sql in ("INSERT INTO knowledge_edges (scope, source_id, target_id, relation, created_at) "
                "SELECT scope, target_id, source_id, 'NEW', created_at FROM knowledge_edges ORDER BY id LIMIT 1",
                "DELETE FROM knowledge_edges WHERE id = 1", "DELETE FROM knowledge_nodes WHERE id = 2"):
        graph, *_ = await shelf()
        before = graph.everything()
        with pytest.raises(UpkeepRefused) as refused:
            await cut(graph, {"A": 2}, Meddler(sql))
        assert refused.value.reason == "plan_changed" and graph.everything() == before
    graph, *_ = await shelf(personas=("A", "B"))          # only a mark was to go, and its relation is gone
    before = graph.everything()
    with pytest.raises(UpkeepRefused):
        await cut(graph, {"A": 2}, Meddler("DELETE FROM knowledge_edges WHERE id = 1"))
    assert graph.everything() == before


async def test_a_verdict_given_meanwhile_stops_it():
    graph, _, _, edges = await shelf()
    before = graph.everything()
    late = Meddler("INSERT INTO trail_lines (scope, action, target, detail) VALUES ('acme', 'graph.edge_verdict', "
                   "?, '{\"status\":\"accepted\"}')", (f"knowledge_edge:{edges[0]}",))
    with pytest.raises(UpkeepRefused) as refused:
        await cut(graph, {"A": 1}, late)
    assert refused.value.reason == "plan_changed" and graph.everything() == before


# ── when it runs ─────────────────────────────────────────────────────────────────────────

def nightly(graph, hour=4, armed=lambda: True, companies=("acme",), limits=None, **kw):
    async def listed():
        return companies

    async def limits_of(scope):
        if limits is None:
            return {"A": 1}
        return limits(scope)

    when = kw.pop("when", lambda: NOW.replace(hour=hour))
    return NightlyLimit(graph.connect, **{"rules": RULES, "copy": COPY, "trail": LinesTrail(), "companies": listed,
                                          "limits_of": limits_of, "armed": armed, "window": (3, 6), "now": when,
                                          "actor": "system", **kw})


@pytest.mark.parametrize("hour,left", [(2, 0), (3, 2), (5, 2), (6, 0)])
async def test_it_runs_inside_its_hours(hour, left):
    graph, *_ = await shelf()
    assert await nightly(graph, hour).step() == left


async def test_the_first_night_creates_the_table_of_the_copies():
    graph = Graph()
    ada = graph.node("Ada Quill", "PERSON")
    for label in ("Chess", "Judo"):
        graph.edge(ada, "LIKES", graph.node(label), **by("A"))
    assert await nightly(graph).step() == 1 and len(graph.copied()) == 2


@pytest.mark.parametrize("answer", [False, None, 1, "on"], ids=repr)
async def test_only_the_literal_true_arms_it(answer):
    graph, *_ = await shelf()
    assert await nightly(graph, armed=lambda: answer).step() == 0 and graph.opened == 0


async def test_once_a_night_per_company_and_again_the_next_one(caplog):
    caplog.set_level("INFO", logger="cogno_engram.map_upkeep")
    graph, ada, _, _ = await shelf()
    day = [NOW.replace(hour=4)]
    loop = nightly(graph, companies=("acme", "acme", "", "  ", None), when=lambda: day[0])
    assert await loop.step() == 2 and (graph.opened, graph.open) == (1, 0)
    for label in ("Tango", "Kendo"):
        graph.edge(ada, "LIKES", graph.node(label), **by("A"))
    assert await loop.step() == 0 and graph.opened == 1
    day[0] += timedelta(days=1)
    assert await loop.step() == 2 and graph.opened == 2
    line = f"event=graph_limit scope_sha={scope_digest('acme')} personas=1 subjects=2 nodes=2 edges=2"
    assert caplog.text.count(line) == 2 and "acme" not in caplog.text


async def test_one_company_that_fails_never_costs_the_others_and_is_tried_again(caplog):
    graph, *_ = await shelf()
    broken = [True]

    def limits(scope):
        if scope == "globex" and broken[0]:
            raise ConnectionError("Ada Quill")
        return {"A": 1}

    loop = nightly(graph, companies=("globex", "acme"), limits=limits)
    assert await loop.step() == 2
    assert f"event=graph_limit_failed scope_sha={scope_digest('globex')} error=ConnectionError" in caplog.text
    assert "Ada" not in caplog.text and "globex" not in caplog.text
    opened, broken[0] = graph.opened, False
    assert await loop.step() == 0 and graph.opened == opened + 1           # globex alone, and it is done now
    assert await loop.step() == 0 and graph.opened == opened + 1


async def test_with_no_carrier_nobody_loses_anything(caplog):
    for part, reason in (("copy", "copy_missing"), ("trail", "trail_missing")):
        graph, *_ = await shelf()
        before = graph.everything()
        assert await nightly(graph, **{part: None}).step() == 0
        assert graph.everything() == before and graph.opened == 0 and f"error={reason}" in caplog.text


@pytest.mark.parametrize("window", [(3, 3), (6, 3), (-1, 3), (3, 25), (3,), None, (3.0, 6), (True, 6), [3, 6]],
                         ids=repr)
def test_a_window_is_two_hours_in_order(window):
    with pytest.raises(ValueError):
        nightly(Graph(), window=window)


async def test_now_is_the_real_clock_when_it_is_not_given():
    graph, *_ = await shelf()
    graph.db.execute("UPDATE knowledge_nodes SET updated_at = '2001-01-01T00:00:00.000000+00:00' WHERE id = 4")
    assert (await cut(graph, {"A": 2}, now=None))["subjects"] == 1 and 4 not in graph.nodes
