"""``map_upkeep.cleanup``: what a clean-up takes out, and that nothing leaves before it is copied and
written down. The statements are the package's own, over ``map_upkeep_support.Graph``."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from cogno_engram.map_upkeep import (LIMIT, PURGE, REFUSALS, CleanupRules, ContactScopes, GraphCleanup, UndoRows,
                                     UpkeepRefused, cleanup, read_code)
from cogno_engram.map_upkeep.cleanup import (CATEGORIES, build_sample, check_code, classify, make_code, new_run,
                                             totals, value_shape)
from cogno_engram.write_loss import scope_digest

from map_upkeep_support import (COPY_TABLE, NOW, SESSION, Book, BrokenCopy, Graph, LinesTrail, LockNotAvailable,
                                parts, right)

CLOCK = NOW.timestamp()
N, E = "knowledge_nodes", "knowledge_edges"


async def simulate(graph, p, scope="acme", now=CLOCK, **kw):
    return await cleanup.simulate(graph, scope, p, now=now, **kw)


async def clean(graph, p, scope="acme"):
    """Simulated, then applied: the report of what was done."""
    if p.copy is not None:
        await p.copy.prepare(graph)
    code = (await simulate(graph, p, scope))["code"]
    return await cleanup.apply(graph, scope, code, p, actor="kim", now=CLOCK)


async def refused(reason, step):
    with pytest.raises(UpkeepRefused) as found:
        await step
    assert found.value.reason == reason and reason in REFUSALS
    return str(found.value)


def company(graph):
    """A bit of everything a clean-up takes out, and of what it leaves."""
    ada, ben = graph.node("Ada Quill", "PERSON", identity_id="ada"), graph.node("Ben Osei", "PERSON")
    carla = graph.node("Carla Moss", "PERSON")
    chess, twin = graph.node("Chess"), graph.node("chess", "OBJECT", seen=1)
    hour, word = graph.node("14:30"), graph.node("client")
    old, recent = graph.node("Pottery", idle=21), graph.node("Judo", idle=19)
    graph.turn("acme/ada", SESSION(1), "Ben Osei is my cousin")
    said = {"session": SESSION(1), "audience": "identity:ada"}
    return SimpleNamespace(
        ada=ada, ben=ben, carla=carla, chess=chess, twin=twin, hour=hour, word=word, old=old, recent=recent,
        cousins=graph.edge(ada, "RELATED_TO", ben, **said), unsaid=graph.edge(ada, "RELATED_TO", carla, **said),
        same=graph.edge(ben, "SAME_AS", carla), likes=graph.edge(ada, "LIKES", chess),
        at=graph.edge(ada, "AT", hour), of=graph.edge(word, "OF", ben), itself=graph.edge(chess, "NEAR", chess))


# ── the six steps ────────────────────────────────────────────────────────────────────────

async def test_what_leaves_and_what_stays():
    graph, p = Graph(), parts()
    c = company(graph)
    out = await clean(graph, p)
    assert graph.nodes == [c.ada, c.ben, c.carla, c.chess, c.recent]
    assert graph.edges == [c.cousins, c.likes]
    assert {k: out[k] for k in CATEGORIES} == {
        "unsaid_edges": 1, "same_person_edges": 1, "value_nodes": 1, "value_edges": 1, "generic_nodes": 1,
        "generic_edges": 1, "self_edges": 1, "merged_nodes": 1, "merged_edges": 0, "loose_nodes": 1}
    assert (out["nodes_before"], out["nodes_after"], out["edges_before"], out["edges_after"]) == (9, 5, 7, 2)
    assert (out["people_edges"], out["people_edges_said"], out["people_edges_unjudged"]) == (3, 1, 0)
    assert out["people_merged"] is True and out["shared_full_names"] == 0
    assert out["sample"] == {"values": ["99:99"], "generic": ["client"], "loose_by_type": {"CONCEPT": 1}}
    assert read_code(out["code"]) == (4, 5, int(CLOCK // 60))


async def test_a_simulation_is_the_real_run_and_changes_nothing():
    graph, p = Graph(), parts()
    company(graph)
    before = graph.everything()
    shown = await simulate(graph, p)
    assert graph.everything() == before                   # no row, no table, no line of the trail
    assert not [s for s in graph.log if "graph_copy" in s or s.startswith("TRAIL")]
    assert await clean(graph, p) == shown


async def test_another_company_is_not_read_and_not_touched():
    graph, p = Graph(), parts()
    company(graph)
    for label, kind in (("15:45", "CONCEPT"), ("Old Kiln", "CONCEPT"), ("Judo", "CONCEPT"), ("judo", "OBJECT")):
        graph.node(label, kind, scope="acme-2", idle=90)
    a, b = graph.node("Ada Quill", "PERSON", scope="acme-2"), graph.node("Ben Osei", "PERSON", scope="acme-2")
    graph.edge(a, "SAME_AS", b, scope="acme-2")
    theirs = [r for rows in graph.rows_of_the_graph().values() for r in rows if r[1] == "acme-2"]
    await clean(graph, p)
    assert [r for rows in graph.rows_of_the_graph().values() for r in rows if r[1] == "acme-2"] == theirs
    assert graph.one(f"SELECT count(*) FROM {COPY_TABLE} WHERE scope <> 'acme'") == (0,)


async def test_a_person_or_an_animal_is_never_a_value_a_word_or_loose():
    graph, p = Graph(), parts()
    kept = [graph.node(label, kind, idle=400) for label, kind in
            (("14:30", "PERSON"), ("client", "ANIMAL"), ("Rex", "ANIMAL"), ("Ada Quill", "PERSON"))]
    assert (await clean(graph, p))["nodes_after"] == 4 and graph.nodes == kept


async def test_loose_is_bare_and_untouched_for_longer_than_the_days():
    graph, p = Graph(), parts()
    linked, end = graph.node("Pottery", idle=90), graph.node("Judo", idle=90)
    graph.edge(linked, "NEAR", end)
    just, past = graph.node("Yoga", idle=20), graph.node("Tango", idle=20 + 1 / 1440)
    await clean(graph, p)
    assert graph.nodes == [linked, end, just] and past not in graph.nodes


async def test_a_loose_node_that_absorbs_a_recent_twin_is_recent():
    graph, p = Graph(), parts()
    old, new = graph.node("Tango", idle=90), graph.node("tango", "OBJECT", idle=1)
    alone, both = graph.node("Yoga", idle=90), graph.node("yoga", "OBJECT", idle=90)
    out = await clean(graph, p)
    assert graph.nodes in ([old], [new]) and out["merged_nodes"] == 2 and out["loose_nodes"] == 1
    assert not {alone, both} & set(graph.nodes)


async def test_a_node_left_bare_by_the_run_itself_waits_for_the_next_one():
    graph, p = Graph(), parts()
    held = graph.node("Pottery", idle=90)
    graph.edge(held, "AT", graph.node("14:30"))
    await clean(graph, p)
    assert graph.nodes == [held]
    await clean(graph, p)
    assert graph.nodes == []


async def test_people_are_merged_only_when_no_full_name_is_shared():
    def twins():
        graph = Graph()
        return graph, [graph.node("Ada Quill", "PERSON"), graph.node("ada quill")]

    graph, ids = twins()
    assert (await clean(graph, parts()))["people_merged"] is True and len(graph.nodes) == 1
    graph, ids = twins()
    shared = Book({"acme": {"ada": "Ada Quill", "ada-2": "ADA  QUILL"}})
    out = await clean(graph, parts(directory=shared))
    assert (out["people_merged"], out["shared_full_names"], out["merged_nodes"]) == (False, 1, 0)
    assert graph.nodes == ids
    graph, ids = twins()                                  # nobody can say
    out = await clean(graph, parts(directory=None))
    assert (out["people_merged"], out["shared_full_names"]) == (False, None) and graph.nodes == ids


async def test_a_twin_that_may_not_be_merged_does_not_keep_a_loose_node():
    graph = Graph()
    rex, loose = graph.node("Rex", "ANIMAL"), graph.node("rex", idle=90)
    out = await clean(graph, parts(directory=Book({"acme": {"ada": "Ada Quill", "ada-2": "ADA QUILL"}})))
    assert graph.nodes == [rex] and loose and (out["merged_nodes"], out["loose_nodes"]) == (0, 1)


# ── the relations between people ─────────────────────────────────────────────────────────

def people(graph, text="", *, status="accepted", session=SESSION(1), relation="RELATED_TO",
           audience="identity:ada", who="acme/ada", said_in=SESSION(1)):
    if text:
        graph.turn(who, said_in, text)
    a, b = graph.node("Ben Osei", "PERSON"), graph.node("Carla Moss", "PERSON")
    return graph.edge(a, relation, b, session=session, audience=audience, status=status)


async def counts(graph, p):
    out = await clean(graph, p)
    return out["people_edges"], out["people_edges_said"], out["people_edges_unjudged"], out["unsaid_edges"]


async def test_a_relation_nobody_said_leaves_and_one_that_was_said_stays():
    graph = Graph()
    edge = people(graph, "Ben Osei and Carla Moss are cousins")
    assert await counts(graph, parts()) == (1, 1, 0, 0) and graph.edges == [edge]
    graph = Graph()
    people(graph, "Ben Osei called me")
    assert await counts(graph, parts()) == (1, 0, 0, 1) and graph.edges == []


@pytest.mark.parametrize("session", ["", "not-a-session", SESSION(9)])
async def test_a_relation_whose_conversation_is_not_stored_is_not_judged(session):
    graph = Graph()
    edge = people(graph, "Ben Osei called me", session=session)
    assert await counts(graph, parts()) == (1, 0, 1, 0) and graph.edges == [edge]


async def test_a_conversation_with_nothing_typed_in_it_proves_nothing_either_way():
    graph = Graph()
    edge = people(graph, "   ")
    assert await counts(graph, parts()) == (1, 0, 1, 0) and graph.edges == [edge]


@pytest.mark.parametrize("missing", ["directory", "scopes", "proof"])
async def test_with_no_way_to_judge_nothing_is_judged(missing):
    graph = Graph()
    edge = people(graph, "Ben Osei called me")
    assert await counts(graph, parts(**{missing: None})) == (1, 0, 1, 0) and graph.edges == [edge]


async def test_what_cannot_be_told_is_not_judged():
    """The speaker has no name in the directory, and an end may be her."""
    graph = Graph()
    edge = people(graph, "Carla Moss is my cousin")
    assert await counts(graph, parts(directory=Book())) == (1, 0, 1, 0) and graph.edges == [edge]
    p = parts(directory=Book())
    assert await counts(graph, replace(p, proof=replace(p.proof, judge_unreadable=True))) == (1, 0, 0, 1)
    assert graph.edges == []


async def test_a_rejected_relation_stays_so_that_it_is_not_written_again():
    graph = Graph()
    edge = people(graph, "Ben Osei called me", status="rejected", relation="SAME_AS")
    assert await counts(graph, parts()) == (0, 0, 0, 0) and graph.edges == [edge]


async def test_the_messages_are_of_the_contact_and_of_who_it_was_first_heard_from():
    graph = Graph()                                       # the conversation is Ben's, the audience is Ada's
    edge = people(graph, "good morning", who="acme/ben")
    graph.turn("acme/ada", SESSION(2), "Ben Osei and Carla Moss are cousins")
    assert await counts(graph, parts()) == (1, 1, 0, 0) and graph.edges == [edge]
    graph = Graph()                                       # a third contact said it: that is not who told it
    people(graph, "good morning", who="acme/ben", audience="tenant")
    graph.turn("acme/ada", SESSION(2), "Ben Osei and Carla Moss are cousins")
    assert await counts(graph, parts()) == (1, 0, 0, 1)


async def test_a_conversation_under_two_contacts_is_read_from_both():
    graph = Graph()
    edge = people(graph, "good morning", who="acme/ben", audience="tenant")
    graph.turn("acme/ada", SESSION(1), "Ben Osei and Carla Moss are cousins")
    assert await counts(graph, parts()) == (1, 1, 0, 0) and graph.edges == [edge]


async def test_what_one_of_two_contacts_leaves_untold_is_not_judged_by_the_other():
    book = Book({"acme": {"dan": "Dan Reis"}})
    for speakers, judged in ((("dan",), True), (("dan", "eve"), False), (("eve",), False)):
        graph = Graph()                                   # Eve has no name in the directory: an end may be her
        edge = people(graph, audience="tenant")
        for who in speakers:
            graph.turn(f"acme/{who}", SESSION(1), "Carla Moss is my cousin")
        assert await counts(graph, parts(directory=book)) == (1, 0, int(not judged), int(judged))
        assert graph.edges == ([] if judged else [edge])


async def test_the_messages_of_a_company_whose_name_begins_alike_are_never_read():
    graph = Graph()
    edge = people(graph, "Ben Osei called me", who="acme-2/ada")
    assert await counts(graph, parts()) == (1, 0, 1, 0) and graph.edges == [edge]
    assert not [s for s in graph.log if s.startswith("SELECT id, user_input")]


@pytest.mark.parametrize("prefix", ["acme", "", "other/", "acme-2", "acmex", None, 7], ids=repr)
async def test_a_prefix_that_does_not_single_out_one_company_is_refused(prefix):
    graph = Graph()
    people(graph, "Ben Osei called me")
    p = parts(scopes=ContactScopes(lambda scope: prefix, lambda scope: "ada"))
    await refused("unreadable", simulate(graph, p))


def test_a_scope_that_ends_in_a_mark_is_not_its_own_prefix():
    with pytest.raises(UpkeepRefused) as found:
        ContactScopes(lambda scope: scope, lambda scope: "ada").of("acme.")
    assert found.value.reason == "unreadable"
    assert ContactScopes(lambda scope: scope + "/", lambda scope: "ada").of("acme.") == "acme./"


async def test_a_long_conversation_is_read_to_its_end(monkeypatch):
    monkeypatch.setattr(cleanup, "PAGE", 3)
    for before in (2, 3, 4, 6, 7):
        graph = Graph()
        for n in range(before):
            graph.turn("acme/ada", SESSION(1), f"message {n}")
        edge = people(graph, "Ben Osei and Carla Moss are cousins")
        assert await counts(graph, parts()) == (1, 1, 0, 0) and graph.edges == [edge]


async def test_a_concept_with_the_name_of_a_person_is_that_person():
    graph = Graph()
    graph.turn("acme/ada", SESSION(1), "good morning")
    ben, bare = graph.node("Ben Osei", "PERSON"), graph.node("ben osei")
    carla, thing = graph.node("Carla Moss", "PERSON"), graph.node("Chess")
    said = {"session": SESSION(1), "audience": "identity:ada"}
    graph.edge(bare, "RELATED_TO", carla, **said)
    likes = graph.edge(ben, "LIKES", thing, **said)       # not between people: not asked for a message
    assert await counts(graph, parts()) == (1, 0, 0, 1) and graph.edges == [likes]


async def test_what_a_person_marked_right_stays_whatever_it_says():
    graph, p = Graph(), parts()
    edge = people(graph, "Ben Osei called me", relation="SAME_AS")
    await right(graph, p.trail, edge)
    assert await counts(graph, p) == (1, 1, 0, 0) and graph.edges == [edge]
    graph, p = Graph(), parts()
    edge = people(graph, "Ben Osei called me")
    await right(graph, p.trail, edge)
    assert await counts(graph, p) == (1, 1, 0, 0) and graph.edges == [edge]
    await right(graph, p.trail, edge, "rejected")         # and the LAST verdict is the one that counts
    assert await counts(graph, p) == (1, 0, 0, 1)


# ── the code ─────────────────────────────────────────────────────────────────────────────

def test_a_code_reads_back():
    code = make_code(4, 5, 32_000_000, "0123456789abcdef")
    assert code == "4n-5e-cslglbb-bcdfghjklmnp" and read_code(f" {code} ") == (4, 5, 32_000_000)


@pytest.mark.parametrize("code", ["", None, 7, "4n-5e-cslglbb-bcdfghjklmn", "4n-5e-cslglbb-bcdfghjklmnpp",
                                  "4n-5e--bcdfghjklmnp", "4n-5e-aeiou-bcdfghjklmnp", "4n-5e-bbb-bcdfghjklmnp\nx",
                                  "٤n-5e-bbb-bcdfghjklmnp", "4n-5e-" + "b" * 16 + "-bcdfghjklmnp",
                                  "9" * 19 + "n-5e-bbb-bcdfghjklmnp"], ids=repr)
def test_what_is_not_a_code_is_not_read(code):
    assert read_code(code) is None
    with pytest.raises(UpkeepRefused) as found:
        check_code(code, CLOCK, minutes=45)
    assert found.value.reason == "plan_missing"


@pytest.mark.parametrize("minutes_later,reason", [(0, ""), (45, ""), (46, "plan_expired"), (-1, "plan_expired")])
def test_a_code_is_good_for_its_minutes(minutes_later, reason):
    code, now = make_code(1, 1, 30_000_000, "0" * 12), (30_000_000 + minutes_later) * 60
    if not reason:
        assert check_code(code, now, minutes=45) == 30_000_000
        return
    with pytest.raises(UpkeepRefused) as found:
        check_code(code, now, minutes=45)
    assert found.value.reason == reason


@pytest.mark.parametrize("minutes", [0, -1, True, None, 45.0, 1441], ids=repr)
def test_for_how_long_a_code_is_good_is_a_whole_number(minutes):
    with pytest.raises(UpkeepRefused) as found:
        check_code(make_code(1, 1, 30_000_000, "0" * 12), 30_000_000 * 60, minutes=minutes)
    assert found.value.reason == "plan_expired"


@pytest.mark.parametrize("now", [float("nan"), float("inf"), -5, "noon", True], ids=str)
async def test_what_is_not_a_moment_is_refused(now):
    graph, p = Graph(), parts()
    await refused("bad_clock", simulate(graph, p, now=now))
    with pytest.raises(UpkeepRefused):
        check_code(make_code(1, 1, 1, "0" * 12), now, minutes=45)


@pytest.mark.parametrize("rule", ["loose_days", "undo_days", "plan_minutes", "sample"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, None, "20", 10 ** 9], ids=repr)
def test_the_numbers_of_a_clean_up_are_whole_and_have_no_default(rule, value):
    good = {"loose_days": 20, "undo_days": 15, "plan_minutes": 45, "sample": 4}
    CleanupRules(**good)
    CleanupRules(1, 1, 1, 1), CleanupRules(3650, 3650, 1440, 100)
    with pytest.raises(ValueError):
        CleanupRules(**{**good, rule: value})
    with pytest.raises(TypeError):
        CleanupRules(**{k: v for k, v in good.items() if k != rule})


async def test_the_plan_is_applied_as_it_was_shown_or_not_at_all():
    graph, p = Graph(), parts()
    c = company(graph)
    await p.copy.prepare(graph)
    code = (await simulate(graph, p))["code"]
    graph.node("09:15")                                   # one more value since
    before = graph.everything()
    await refused("plan_changed", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK))
    assert graph.everything() == before
    graph.db.execute("DELETE FROM knowledge_nodes WHERE label = '09:15'")
    graph.db.execute("UPDATE knowledge_nodes SET attributes = '{\"seen\":2}' WHERE id = ?", (c.ada,))
    await cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK)       # a mere mention changes nothing
    await refused("plan_expired", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK + 46 * 60))
    await refused("plan_missing", cleanup.apply(graph, "acme", "yes", p, actor="kim", now=CLOCK))


async def test_as_many_rows_that_are_other_rows_are_another_plan():
    """The two totals are what a person reads; what is compared is which rows leave."""
    graph, p = Graph(), parts()
    chess, value = graph.node("Chess"), graph.node("14:30")
    loop = graph.edge(chess, "NEAR", chess)
    await p.copy.prepare(graph)

    async def another_plan(sql, *params):
        code, before = (await simulate(graph, p))["code"], graph.everything()
        assert read_code(code)[:2] == (1, 1)
        graph.db.execute("SAVEPOINT t")
        graph.db.execute(sql, params)
        meanwhile = graph.everything()
        await refused("plan_changed", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK))
        assert graph.everything() == meanwhile != before
        graph.db.execute("ROLLBACK TO t")
        graph.db.execute("RELEASE t")

    await another_plan("UPDATE knowledge_nodes SET label = '09:15' WHERE id = ?", value)
    await another_plan("UPDATE knowledge_edges SET relation = 'LIKES' WHERE id = ?", loop)
    await another_plan("UPDATE knowledge_edges SET id = id + 1 WHERE id = ?", loop)


async def test_the_code_of_one_company_is_not_another_ones():
    graph, p = Graph(), parts()
    for scope in ("acme", "globex"):
        graph.node("14:30", scope=scope)
    await p.copy.prepare(graph)
    code = (await simulate(graph, p, "globex"))["code"]
    await refused("plan_changed", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK))


# ── copied, confirmed, written down, and only then deleted ───────────────────────────────

async def test_the_copy_and_the_trail_come_before_the_first_deletion():
    graph, p = Graph(), parts()
    c = company(graph)
    before = {row[0]: row for row in graph.db.execute("SELECT * FROM knowledge_nodes")}
    await clean(graph, p)
    log = graph.log[len(graph.log) - 1 - graph.log[::-1].index("BEGIN"):]
    rehearsal_ends = log.index("ROLLBACK")
    copies = [i for i, s in enumerate(log) if s.startswith(f"INSERT INTO {COPY_TABLE}")]
    line = log.index("TRAIL graph.cleanup")
    deletions = [i for i, s in enumerate(log) if s.startswith("DELETE") and i > rehearsal_ends]
    read_back = max(i for i, s in enumerate(log) if f"FROM {COPY_TABLE} c JOIN" in s)
    assert rehearsal_ends < min(copies) < read_back < line < min(deletions) and log[-1] == "COMMIT"
    assert graph.copied() == sorted(
        [(E, i, True) for i in (c.unsaid, c.same, c.at, c.of, c.itself)]
        + [(N, i, True) for i in (c.hour, c.word, c.old, c.twin)] + [(N, c.chess, False)])
    kept = graph.one(f"SELECT stored FROM {COPY_TABLE} WHERE json_extract(stored, '$.id') = ? AND kind = ?",
                     c.twin, N)[0]
    assert (kept["label"], kept["attributes"], kept["embedding"]) == before[c.twin][2:3] + before[c.twin][4:6]


async def test_the_trail_keeps_who_and_how_much_and_no_label():
    graph, p = Graph(), parts()
    company(graph)
    out = await clean(graph, p)
    line = graph.one("SELECT scope, action, actor, target, detail FROM trail_lines")
    assert line[:4] == ("acme", "graph.cleanup", "kim", "knowledge_graph")
    assert line[4] == {k: v for k, v in out.items() if k not in ("code", "sample")}


@pytest.mark.parametrize("way", ["raises", "writes nothing", "misses one", "says none leaves", "alters a row",
                                 "cannot be read", "answers nothing"])
async def test_a_copy_that_goes_wrong_deletes_nothing(way, caplog):
    graph, p = Graph(), parts()
    company(graph)
    code = (await simulate(graph, p))["code"]
    await p.copy.prepare(graph)
    before = graph.everything()
    said = await refused("copy_failed", cleanup.apply(graph, "acme", code, replace(p, copy=BrokenCopy(way)),
                                                      actor="kim", now=CLOCK))
    assert graph.everything() == before
    assert "Ada" not in said + caplog.text
    assert ("carrier=copy error=OSError" in caplog.text) is (way in ("raises", "cannot be read"))


async def test_with_no_table_for_the_copy_nothing_is_deleted():
    graph, p = Graph(), parts()
    company(graph)
    before = graph.everything()
    code = (await simulate(graph, p))["code"]
    await refused("copy_failed", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK))
    assert graph.everything() == before


@pytest.mark.parametrize("answer", [False, None, 1, "written"], ids=repr)
async def test_a_trail_that_does_not_say_it_wrote_deletes_nothing(answer):
    graph, p = Graph(), parts()
    company(graph)
    await p.copy.prepare(graph)
    code, before = (await simulate(graph, p))["code"], graph.everything()
    p.trail.answer = answer
    await refused("trail_failed", cleanup.apply(graph, "acme", code, p, actor="kim", now=CLOCK))
    assert graph.everything() == before


async def test_a_trail_that_breaks_deletes_nothing(caplog):
    class Broken(LinesTrail):
        async def record(self, conn, entry):
            raise ConnectionError("Ada Quill")

    graph, p = Graph(), parts()
    company(graph)
    await p.copy.prepare(graph)
    code, before = (await simulate(graph, p))["code"], graph.everything()
    await refused("trail_failed", cleanup.apply(graph, "acme", code, replace(p, trail=Broken()), actor="kim",
                                                now=CLOCK))
    assert graph.everything() == before
    assert "carrier=trail error=ConnectionError" in caplog.text and "Ada" not in caplog.text


async def test_with_no_copy_or_no_trail_nothing_begins():
    graph, p = Graph(), parts()
    company(graph)
    code, before = (await simulate(graph, p))["code"], graph.everything()
    graph.log.clear()
    for part, reason in (("copy", "copy_missing"), ("trail", "trail_missing")):
        less = replace(p, **{part: None})
        await refused(reason, cleanup.apply(graph, "acme", code, less, actor="kim", now=CLOCK))
        await refused(reason, cleanup.undo(graph, "acme", less, actor="kim"))
    await refused("trail_missing", simulate(graph, replace(p, trail=None)))
    assert graph.everything() == before and graph.log == []


@pytest.mark.parametrize("marks", [None, "12", b"12", [True], ["7"], [-1], [1.0], 7], ids=repr)
async def test_verdicts_that_cannot_be_read_stop_the_run(marks):
    class Odd(LinesTrail):
        async def marked_right(self, conn, scope):
            return marks

    graph = Graph()
    company(graph)
    before = graph.everything()
    await refused("unreadable", simulate(graph, parts(Odd())))
    assert graph.everything() == before


async def test_verdicts_that_break_stop_the_run(caplog):
    class Broken(LinesTrail):
        async def marked_right(self, conn, scope):
            raise ConnectionError("Ada Quill")

    graph = Graph()
    company(graph)
    assert "Ada" not in await refused("unreadable", simulate(graph, parts(Broken())))
    assert "carrier=trail error=ConnectionError" in caplog.text and "Ada" not in caplog.text


async def test_a_run_that_does_not_do_what_it_rehearsed_is_rolled_back():
    graph, p = Graph(), parts()
    c = company(graph)
    await p.copy.prepare(graph)
    code, before = (await simulate(graph, p))["code"], graph.everything()

    class Meddler(LinesTrail):                            # something else writes, on the same connection
        async def record(self, conn, entry):
            conn.db.execute("INSERT INTO knowledge_nodes (scope, label, created_at, updated_at) "
                            "SELECT scope, '09:15', created_at, updated_at FROM knowledge_nodes WHERE id = ?",
                            (c.ada,))
            return await super().record(conn, entry)

    await refused("plan_changed", cleanup.apply(graph, "acme", code, replace(p, trail=Meddler()), actor="kim",
                                                now=CLOCK))
    assert graph.everything() == before


async def test_a_verdict_given_while_the_graph_was_being_changed_stops_it():
    graph, p = Graph(), parts()
    c = company(graph)
    await p.copy.prepare(graph)
    code, before = (await simulate(graph, p))["code"], graph.everything()

    class Late(LinesTrail):
        async def record(self, conn, entry):
            done = await super().record(conn, entry)
            await right(conn, super(), c.unsaid)
            return done

    await refused("plan_changed", cleanup.apply(graph, "acme", code, replace(p, trail=Late()), actor="kim",
                                                now=CLOCK))
    assert graph.everything() == before


async def test_what_was_heard_counts_only_for_the_row_it_was_heard_of():
    """Between the reading of the messages and the lock, the relation was written again."""
    graph, p = Graph(), parts()
    edge = people(graph, "Ben Osei called me")
    graph.before.append(("LOCK TABLE", lambda: graph.db.execute(
        "UPDATE knowledge_edges SET relation = 'FRIEND_OF' WHERE id = ?", (edge,))))
    out = await simulate(graph, p)
    assert (out["people_edges_unjudged"], out["unsaid_edges"]) == (1, 0)


async def test_the_messages_are_read_before_the_lock_and_never_under_it():
    graph, p = Graph(), parts()
    company(graph)
    await simulate(graph, p)
    lock = next(i for i, s in enumerate(graph.log) if s.startswith("LOCK TABLE"))
    reads = [i for i, s in enumerate(graph.log) if "FROM turns" in s]
    assert reads and max(reads) < lock and graph.log[lock - 1].startswith("SET LOCAL lock_timeout")


async def test_a_relation_of_another_company_on_a_node_of_this_one_stops_the_run():
    for source, target in ((0, 1), (1, 0)):
        graph, p = Graph(), parts()
        ends = graph.node("14:30"), graph.node("Chess", scope="globex")
        graph.edge(ends[source], "NEAR", ends[target], scope="globex")
        before = graph.everything()
        await refused("foreign_rows", simulate(graph, p))
        assert graph.everything() == before
        await simulate(graph, p, "initech")               # a company with nothing in it has nothing foreign


@pytest.mark.parametrize("scope", ["", "   ", None, 7, "ac\nme", "acme\x00"], ids=repr)
async def test_a_blank_company_is_nobody(scope):
    graph, p = Graph(), parts()
    company(graph)
    before = graph.everything()
    for step in (simulate(graph, p, scope), cleanup.apply(graph, scope, "x", p, actor="kim"),
                 cleanup.undo(graph, scope, p, actor="kim")):
        await refused("tenant_missing", step)
    assert graph.everything() == before


@pytest.mark.parametrize("names,shared", [(None, 0), ({"ada": None}, 0), ({}, None), ({}, True), ({}, -1),
                                          ({}, "0")], ids=repr)
async def test_a_directory_that_answers_something_else_stops_the_run(names, shared):
    class Odd(Book):
        async def names(self, conn, scope):
            return names

        async def shared_names(self, conn, scope):
            return shared

    graph = Graph()
    company(graph)
    before = graph.everything()
    await refused("unreadable", simulate(graph, parts(directory=Odd())))
    assert graph.everything() == before


@pytest.mark.parametrize("broken", ["names", "shared_names"])
async def test_a_directory_that_breaks_stops_the_run(broken, caplog):
    async def breaks(conn, scope):
        raise ConnectionError("Ada Quill")

    graph, book = Graph(), Book({"acme": {"ada": "Ada Quill"}})
    company(graph)
    setattr(book, broken, breaks)
    assert "Ada" not in await refused("unreadable", simulate(graph, parts(directory=book)))
    assert "carrier=directory error=ConnectionError" in caplog.text and "Ada" not in caplog.text


# ── putting it back ──────────────────────────────────────────────────────────────────────

async def undone(graph, p, **kw):
    return await cleanup.undo(graph, "acme", p, actor="kim", **kw)


async def test_undo_puts_everything_back_once():
    graph, p = Graph(), parts()
    company(graph)
    before = graph.rows_of_the_graph()
    await clean(graph, p)
    assert graph.rows_of_the_graph() != before
    assert await undone(graph, p) == {"nodes": 5, "edges": 5, "not_restored": 0}
    assert graph.rows_of_the_graph() == before and graph.copied() == []
    assert graph.one("SELECT action, detail FROM trail_lines ORDER BY id DESC") == (
        "graph.undo", {"nodes": 5, "edges": 5, "not_restored": 0})
    await refused("nothing_to_undo", undone(graph, p))


async def test_undo_reads_the_copy_under_the_lock_of_the_graph():
    graph, p = Graph(), parts()
    company(graph)
    await clean(graph, p)
    graph.log.clear()
    await undone(graph, p)
    lock = next(i for i, s in enumerate(graph.log) if s.startswith("LOCK TABLE"))
    assert lock < next(i for i, s in enumerate(graph.log) if f"FROM {COPY_TABLE}" in s)


async def test_undo_leaves_alone_what_the_graph_learned_meanwhile():
    graph, p = Graph(), parts()
    c = company(graph)
    await clean(graph, p)
    new = graph.node("Tango")
    again = graph.node("pottery")                         # the loose one was written again
    graph.db.execute("UPDATE knowledge_edges SET status = 'rejected' WHERE id = ?", (c.likes,))
    out = await undone(graph, p)
    assert out == {"nodes": 4, "edges": 5, "not_restored": 1}
    assert {new, again} <= set(graph.nodes) and c.old not in graph.nodes
    assert graph.one("SELECT status FROM knowledge_edges WHERE id = ?", c.likes) == ("rejected",)


async def test_a_relation_that_was_only_moved_gets_its_ends_back_and_keeps_its_verdict():
    graph, p = Graph(), parts()
    ada, kept, twin = graph.node("Ada Quill", "PERSON"), graph.node("chess", "OBJECT"), graph.node("Chess")
    edge = graph.edge(ada, "LIKES", twin)
    graph.edge(ada, "PLAYS", kept), graph.edge(ada, "TEACHES", kept)
    await clean(graph, p)
    assert graph.one("SELECT target_id FROM knowledge_edges WHERE id = ?", edge) == (kept,)
    graph.db.execute("UPDATE knowledge_edges SET status = 'rejected' WHERE id = ?", (edge,))     # judged since
    assert (await undone(graph, p))["not_restored"] == 0
    assert graph.one("SELECT target_id, status FROM knowledge_edges WHERE id = ?", edge) == (twin, "rejected")


async def test_a_moved_relation_that_was_written_again_stays_where_it_is():
    graph, p = Graph(), parts()
    ada, kept, twin = graph.node("Ada Quill", "PERSON"), graph.node("chess", "OBJECT"), graph.node("Chess")
    edge = graph.edge(ada, "LIKES", twin)
    graph.edge(ada, "PLAYS", kept), graph.edge(ada, "TEACHES", kept)
    await clean(graph, p)
    again = graph.edge(ada, "LIKES", graph.node("Chess"))
    assert await undone(graph, p) == {"nodes": 1, "edges": 0, "not_restored": 2}          # only the one that stayed
    assert graph.one("SELECT target_id FROM knowledge_edges WHERE id = ?", edge) == (kept,) and again in graph.edges


async def test_a_node_that_stayed_keeps_its_relations_when_its_old_label_is_taken():
    graph, p = Graph(), parts()
    gone, stayed = graph.node("chess", "OBJECT"), graph.node("Chess")
    itself, other = graph.edge(stayed, "NEAR", stayed), graph.edge(stayed, "IN", graph.node("Hall"))
    await clean(graph, p)
    assert gone not in graph.nodes and graph.one("SELECT node_type FROM knowledge_nodes WHERE id = ?", stayed) == (
        "OBJECT",)
    graph.node("chess")                                   # the label and type it had, on another row
    assert await undone(graph, p) == {"nodes": 0, "edges": 1, "not_restored": 2}
    assert graph.one("SELECT source_id, target_id FROM knowledge_edges WHERE id = ?", itself) == (stayed, stayed)
    assert other in graph.edges


async def test_nothing_of_another_company_leaves():
    """A company with a bit of everything a clean-up takes out, beside the one that is cleaned."""
    graph, p = Graph(), parts()
    company(graph)
    for label, kind in (("Tea", "CONCEPT"), ("tea", "OBJECT"), ("09:15", "CONCEPT"), ("client", "CONCEPT")):
        node = graph.node(label, kind, scope="globex", idle=99)
        graph.edge(node, "NEAR", node, scope="globex")
    graph.node("Yoga", scope="globex", idle=99)

    def theirs():
        return [graph.db.execute(f"SELECT * FROM {table} WHERE scope = 'globex' ORDER BY id").fetchall()
                for table in (N, E)]

    before = theirs()
    await clean(graph, p)
    assert theirs() == before
    await undone(graph, p)
    assert theirs() == before and len(before[0]) == 5


async def test_a_node_written_again_takes_back_the_relations_of_the_old_row():
    graph, p = Graph(), parts()
    ada, hour = graph.node("Ada Quill", "PERSON"), graph.node("14:30")
    edge = graph.edge(ada, "AT", hour, audience="identity:ada")
    await clean(graph, p)
    again = graph.node("14:30")
    assert await undone(graph, p) == {"nodes": 0, "edges": 1, "not_restored": 1}
    assert graph.one("SELECT id, source_id, target_id, audience FROM knowledge_edges") == (
        edge, ada, again, "identity:ada")


async def test_a_relation_written_again_or_without_an_end_does_not_come_back():
    graph, p = Graph(), parts()
    ada, hour, word = graph.node("Ada Quill", "PERSON"), graph.node("14:30"), graph.node("client")
    graph.edge(ada, "AT", hour), graph.edge(ada, "OF", word)
    await clean(graph, p)
    graph.db.execute("DELETE FROM knowledge_nodes WHERE id = ?", (ada,))
    assert await undone(graph, p) == {"nodes": 2, "edges": 0, "not_restored": 2}
    graph, p = Graph(), parts()
    a, b = graph.node("Ben Osei", "PERSON"), graph.node("Carla Moss", "PERSON")
    graph.edge(a, "SAME_AS", b)
    await clean(graph, p)
    again = graph.edge(a, "SAME_AS", b)
    assert await undone(graph, p) == {"nodes": 0, "edges": 0, "not_restored": 1} and graph.edges == [again]


async def test_a_changed_node_whose_old_place_was_taken_stays_as_it_is():
    graph, p = Graph(), parts()
    ada = graph.node("Ada Quill", "PERSON")
    kept, gone = graph.node("Chess"), graph.node("chess", "OBJECT")
    graph.edge(ada, "LIKES", kept), graph.edge(ada, "OWNS", gone)
    await clean(graph, p)                                 # the older one takes the other's relation and type
    assert graph.one("SELECT id, node_type FROM knowledge_nodes WHERE node_type <> 'PERSON'") == (kept, "OBJECT")
    again = graph.node("CHESS")
    out = await undone(graph, p)
    assert out == {"nodes": 0, "edges": 1, "not_restored": 2} and graph.nodes == [ada, kept, again]
    assert graph.one("SELECT label, node_type FROM knowledge_nodes WHERE id = ?", kept) == ("Chess", "OBJECT")


async def test_undo_takes_the_last_run_of_its_family_and_within_its_days():
    graph, p = Graph(), parts()
    first, second = graph.node("14:30"), None
    await clean(graph, p)
    second = graph.node("09:15")
    await clean(graph, p)
    for family in (LIMIT, PURGE):
        await refused("nothing_to_undo", undone(graph, p, family=family))
    assert (await undone(graph, p))["nodes"] == 1 and graph.nodes == [second]
    graph.clock = NOW + timedelta(days=15)
    await refused("nothing_to_undo", undone(graph, p))
    graph.clock = NOW + timedelta(days=14, hours=23)
    assert (await undone(graph, p))["nodes"] == 1 and graph.nodes == [first, second]
    with pytest.raises(ValueError):
        await undone(graph, p, family="other")
    with pytest.raises(ValueError):
        new_run("other")


async def test_undo_of_one_company_does_not_touch_another():
    graph, p = Graph(), parts()
    mine, theirs = graph.node("14:30"), graph.node("14:30", scope="globex")
    await clean(graph, p)
    assert await undone(graph, p) == {"nodes": 1, "edges": 0, "not_restored": 0}     # theirs is not in its place
    await clean(graph, p)
    await clean(graph, p, "globex")
    assert await undone(graph, p) == {"nodes": 1, "edges": 0, "not_restored": 0}
    assert graph.nodes == [mine] and graph.ids(N, "globex") == [] and graph.copied() == [(N, theirs, True)]


def tampered(change):
    """A copy whose rows are not the ones it was given."""
    class Odd(UndoRows):
        async def rows(self, conn, scope, run, table):
            return [change(gone, dict(row)) for gone, row in await super().rows(conn, scope, run, table)]
    return Odd(COPY_TABLE)


def without(key):
    return lambda gone, row: (gone, {k: v for k, v in row.items() if k != key})


@pytest.mark.parametrize("change", [
    lambda gone, row: (gone, {**row, "scope": "globex"}), without("scope"), without("id"), without("label"),
    without("node_type"), lambda gone, row: (gone, {**row, "label = 'x' --": 1}),
    lambda gone, row: (1, row), lambda gone, row: (None, row)],
    ids=["another company", "no company", "no id", "no label", "no type", "a column with SQL in it",
         "gone is a number", "gone is missing"])
async def test_a_copied_row_that_is_not_of_this_graph_is_not_written(change):
    graph, p = Graph(), parts()
    company(graph)
    await clean(graph, p)
    before = graph.everything()
    await refused("copy_failed", undone(graph, replace(p, copy=tampered(change))))
    assert graph.everything() == before


@pytest.mark.parametrize("key", ["source_id", "target_id", "relation"])
async def test_a_copied_relation_has_its_two_ends_and_its_name(key):
    graph, p = Graph(), parts()
    graph.edge(graph.node("Ben Osei", "PERSON"), "SAME_AS", graph.node("Carla Moss", "PERSON"))
    await clean(graph, p)
    await refused("copy_failed", undone(graph, replace(p, copy=tampered(without(key)))))


async def test_an_undo_that_is_not_written_down_is_not_made():
    graph, p = Graph(), parts()
    company(graph)
    await clean(graph, p)
    before = graph.everything()
    p.trail.answer = None
    await refused("trail_failed", undone(graph, p))
    assert graph.everything() == before


async def test_an_undo_whose_run_changed_meanwhile_is_not_made():
    class Shrinks(UndoRows):
        async def drop(self, conn, scope, run):
            return await super().drop(conn, scope, run) - 1

    graph, p = Graph(), parts()
    company(graph)
    await clean(graph, p)
    before = graph.everything()
    await refused("copy_failed", undone(graph, replace(p, copy=Shrinks(COPY_TABLE))))
    assert graph.everything() == before


# ── what every door calls ────────────────────────────────────────────────────────────────

@pytest.fixture
def clock(monkeypatch):
    """The doors read the clock themselves."""
    monkeypatch.setattr("cogno_engram.map_upkeep._common.time", SimpleNamespace(time=lambda: CLOCK))


async def test_the_door_opens_one_connection_per_run_and_creates_the_copy(clock):
    graph, p = Graph(), parts()
    c = company(graph)
    before = graph.rows_of_the_graph()
    door = GraphCleanup(graph.connect, p)
    shown = await door.simulate("  acme ")
    assert "new_rules" not in shown and COPY_TABLE not in graph.everything()
    assert await door.apply(" acme", shown["code"], actor="kim") == shown
    assert c.unsaid not in graph.edges and c.old not in graph.nodes
    assert (await door.undo("acme", actor="kim"))["not_restored"] == 0
    assert graph.rows_of_the_graph() == before and (graph.opened, graph.open) == (3, 0)


async def test_an_undo_where_nothing_was_ever_kept_has_nothing_to_undo():
    graph = Graph()                                       # not even the table of the copies
    await refused("nothing_to_undo", GraphCleanup(graph.connect, parts()).undo("acme", actor="kim"))


async def test_a_graph_that_somebody_holds_is_busy_and_any_other_error_is_itself():
    graph, p = Graph(), parts()
    door = GraphCleanup(graph.connect, p)
    graph.before.append(("LOCK TABLE", LockNotAvailable("held by 4711")))
    await refused("busy", door.simulate("acme"))
    graph.before.append(("CREATE TEMP TABLE", LockNotAvailable()))         # a later statement waits too
    await refused("busy", door.simulate("acme"))
    for where in ("LOCK TABLE", "CREATE TEMP TABLE"):
        graph.before.append((where, MemoryError()))
        with pytest.raises(MemoryError):
            await door.simulate("acme")
    assert graph.open == 0 and not GraphCleanup._running


async def test_one_run_at_a_time_per_company():
    graph, p = Graph(), parts()
    gate = asyncio.Event()

    class Slow(Book):
        async def shared_names(self, conn, scope):
            await gate.wait()
            return 0

    slow = GraphCleanup(graph.connect, replace(p, directory=Slow()))
    first = asyncio.create_task(slow.simulate("acme"))
    while not graph.open:
        await asyncio.sleep(0)
    other = Graph()
    await refused("busy", GraphCleanup(other.connect, p).simulate(" acme "))
    assert other.opened == 0
    await GraphCleanup(other.connect, p).simulate("globex")
    gate.set()
    await first
    await GraphCleanup(other.connect, p).simulate("acme")


async def test_the_door_says_what_happened_and_never_whose(caplog, clock):
    caplog.set_level("INFO", logger="cogno_engram.map_upkeep")
    graph, p = Graph(), parts()
    company(graph)
    door = GraphCleanup(graph.connect, p)
    await door.simulate("acme")
    await refused("plan_missing", door.apply("acme", "Ada Quill", actor="kim"))
    await refused("tenant_missing", door.undo(None, actor="kim"))
    await refused("copy_missing", GraphCleanup(graph.connect, replace(p, copy=None)).undo("acme", actor="kim"))
    await refused("trail_missing", GraphCleanup(graph.connect, replace(p, trail=None)).simulate("acme"))
    sha = scope_digest("acme")
    assert f"event=graph_cleanup scope_sha={sha} mode=simulate nodes=4 edges=5" in caplog.text
    assert f"event=graph_cleanup_refused scope_sha={sha} mode=apply reason=plan_missing" in caplog.text
    assert "mode=undo reason=tenant_missing" in caplog.text
    for text in ("acme", "Ada", "Quill"):
        assert text not in caplog.text


# ── small things ─────────────────────────────────────────────────────────────────────────

def test_a_value_is_shown_by_its_shape_and_a_word_as_it_is():
    assert [classify(x) for x in ("14:30", "client", "Chess")] == ["value", "generic", ""]
    assert value_shape("14:30") == "99:99"
    assert build_sample([("value", "14:30", "CONCEPT"), ("value", "09:15", "CONCEPT"), ("value", "2 hours", "CONCEPT"),
                         ("generic", "Client", "CONCEPT")], ["OBJECT", "CONCEPT", "OBJECT"], size=1) == {
        "values": ["99:99"], "generic": ["client"], "loose_by_type": {"CONCEPT": 1, "OBJECT": 2}}


def test_the_totals_of_a_report_and_of_an_undo():
    assert totals({"nodes": 2, "edges": 3}) == (2, 3)
    assert totals({"nodes_before": 9, "nodes_after": 5, "edges_before": 7, "edges_after": 2}) == (4, 5)


def test_a_later_run_sorts_after_an_earlier_one():
    runs = [new_run(), new_run()]
    assert runs[0] < runs[1] and new_run(LIMIT).startswith("limit:") and new_run(PURGE).startswith("purge:")
