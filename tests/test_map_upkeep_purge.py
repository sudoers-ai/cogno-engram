"""``map_upkeep.purge``: exactly one contact's rows leave, and only from a list that somebody read."""

from __future__ import annotations

import json
import os
import re
import stat

import pytest

from cogno_engram.map_upkeep import PURGE, Erasure, UndoRows, UpkeepRefused, cleanup, erase_contact, purge_listed
from cogno_engram.map_upkeep.purge import audience_pattern, check_list, list_audiences, read_list, write_list

from map_upkeep_support import (COPY_TABLE, BrokenCopy, Graph, LinesTrail, LockNotAvailable, canon, parts, right,
                                same_folded)

COPY = UndoRows(COPY_TABLE)
N, E = "knowledge_nodes", "knowledge_edges"


async def erase(graph, contacts=("ada",), scope="acme", **kw):
    return await erase_contact(graph, scope, contacts, **{"name": "", "copy": COPY, "trail": LinesTrail(),
                                                          "actor": "kim", **kw})


async def listed(graph, *audiences, prefix="ada", scope="acme", **kw):
    return await purge_listed(graph, scope, audiences, prefix=prefix,
                              **{"trail": LinesTrail(), "actor": "kim", **kw})


async def refused(reason, step):
    with pytest.raises(UpkeepRefused) as found:
        await step
    assert found.value.reason == reason
    return str(found.value)


def life(graph):
    """What two contacts of a company told, over the company's own nodes; and the same in another one."""
    out = {}
    for scope in ("acme", "globex"):
        course, hall = graph.node("Pottery", scope=scope), graph.node("Kiln", scope=scope)
        for n, audience in enumerate(("identity:ada", "identity:ada", "identity:ada-2", "identity:ben", "tenant", "")):
            out[scope, n] = graph.edge(course, f"R{n}", hall, scope=scope, audience=audience)
    return out


def person(graph):
    return {"own": graph.node("Ada Quill", "PERSON", identity_id="ben"), "bare": graph.node("Chess", identity_id="ada"),
            "word": graph.node("Pottery", identity_id="ada", note=1), "ben": graph.node("Ben Osei", "PERSON"),
            "other": graph.node("Judo", identity_id="ben"), "loose": graph.node("Yoga")}


async def whole(graph=None):
    """One person in every place there is: relations only they read, a node with their name and its relations,
    stamps, and the copy that an earlier clean-up kept of all of it."""
    graph = graph or Graph()
    p = person(graph)
    graph.edge(p["word"], "NEAR", p["ben"]), graph.edge(p["word"], "AT", p["loose"], audience="identity:ada")
    graph.edge(p["own"], "KNOWS", p["ben"])
    await COPY.prepare(graph)
    await COPY.keep(graph, "acme", "1", N, dict.fromkeys(graph.nodes, True))
    await COPY.keep(graph, "acme", "1", E, dict.fromkeys(graph.edges, True))
    return graph, p


# ── one person: everything, or nothing ───────────────────────────────────────────────────

async def test_everything_of_one_person_leaves_in_one_transaction():
    graph, p = await whole()
    graph.log.clear()
    assert await erase(graph, name="Ada Quill") == Erasure("complete", relations=2, nodes=2, unstamped=1, copies=4)
    assert graph.nodes == [p["word"], p["ben"], p["other"], p["loose"]] and len(graph.edges) == 1
    assert graph.one("SELECT count(*) FROM knowledge_nodes WHERE json_extract(attributes, '$.identity_id') = 'ada'") == (0,)
    assert {label for label, in graph.db.execute(
        f"SELECT json_extract(stored, '$.label') FROM {COPY_TABLE} WHERE kind = ?", (N,))} == {"Ben Osei", "Judo", "Yoga"}
    assert graph.log.count("BEGIN") == graph.log.count("COMMIT") == 1 and graph.log[0] == "BEGIN"
    assert graph.log[-1] == "COMMIT"


async def test_a_graph_that_is_being_written_keeps_the_whole_person_and_the_answer_says_so():
    graph, _ = await whole()
    before = graph.everything()
    graph.before.append(("LOCK TABLE", LockNotAvailable("Ada Quill")))
    out = await erase(graph, name="Ada Quill")
    assert out.state == "busy" and out == Erasure("busy") and graph.everything() == before
    assert not out and out.complete is False and "Ada" not in repr(out)
    again = await erase(graph, name="Ada Quill")           # the same call, once nobody is writing
    assert again and again.complete is True and again.nodes == 2


async def test_a_fault_at_any_statement_never_leaves_half_a_person():
    graph, _ = await whole()
    graph.log.clear()
    assert await erase(graph, name="Ada Quill")
    statements = [s for s in graph.log if not s.startswith(("BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "ROLLBACK",
                                                            "TRAIL"))]
    assert len(statements) > 10
    for raised in (LockNotAvailable, OSError):
        for at in range(1, len(statements) + 1):
            graph, _ = await whole()
            before, graph.fault = graph.everything(), (at, raised("Ada Quill"))
            try:
                assert not await erase(graph, name="Ada Quill"), statements[at - 1]
            except Exception:                              # noqa: BLE001 — whichever it is, nothing left
                pass
            assert graph.fault is None and graph.everything() == before, statements[at - 1]


def test_a_count_of_zero_is_not_the_answer():
    assert Erasure("complete") and Erasure("complete", kept_nodes=1) and not Erasure("busy")
    assert Erasure("complete") != 0 != Erasure("busy")
    for state in ("done", "incomplete", "", None, 0, True):
        with pytest.raises(ValueError):
            Erasure(state)


async def test_nobody_is_erased_twice_and_who_told_nothing_is_complete():
    graph, _ = await whole()
    assert (await erase(graph, name="Ada Quill")).nodes == 2
    before = graph.rows_of_the_graph()
    assert await erase(graph, name="Ada Quill") == Erasure("complete") and graph.rows_of_the_graph() == before


async def test_the_table_of_the_copy_does_not_have_to_be_there():
    graph = Graph()
    e = life(graph)
    assert (await erase(graph)).complete and e["acme", 0] not in graph.edges and graph.copied() == []


async def test_a_copy_that_does_not_forget_keeps_the_person_in_the_graph():
    class Forgets(UndoRows):
        def __init__(self, answer):
            super().__init__(COPY_TABLE)
            self.answer = answer

        async def forget_contact(self, conn, scope, contacts, **kw):
            await super().forget_contact(conn, scope, contacts, **kw)
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

    graph, _ = await whole()
    before = graph.everything()
    for answer in (None, True, -1, "4", OSError("Ada Quill")):
        assert "Ada" not in await refused("copy_failed", erase(graph, name="Ada Quill", copy=Forgets(answer)))
    await refused("bad_pattern", erase(graph, id_pattern="x*"))
    assert graph.everything() == before


async def test_inside_a_transaction_of_the_caller_it_commits_with_it():
    graph, _ = await whole()
    before = graph.everything()
    with pytest.raises(OSError):
        async with graph.transaction():
            assert await erase(graph, name="Ada Quill")
            raise OSError
    assert graph.everything() == before


# ── the relations of one contact ─────────────────────────────────────────────────────────

async def test_the_relations_of_one_contact_leave_and_no_other():
    graph = Graph()
    e = life(graph)
    before = graph.rows_of_the_graph()[N]
    assert (await erase(graph)).relations == 2
    assert graph.edges == [e["acme", n] for n in (2, 3, 4, 5)] and len(graph.ids(E, "globex")) == 6
    assert graph.rows_of_the_graph()[N] == before          # the company's own nodes stay
    assert graph.one("SELECT scope, action, actor, target, detail FROM trail_lines") == (
        "acme", "graph.erase_contact", "kim", "knowledge_graph", {"edges": 2, "nodes": 0, "unstamped": 0,
                                                                     "kept_nodes": 0})
    assert (await erase(graph)).relations == 0


async def test_every_spelling_of_their_one_id_is_theirs():
    graph = Graph()
    e = life(graph)
    one, two = graph.node("Chess", identity_id="ada"), graph.node("Judo", identity_id="ada-2")
    assert await erase(graph, ["ada", "ada-2", ""]) == Erasure("complete", relations=3, nodes=2)
    assert e["acme", 3] in graph.edges and not {one, two} & set(graph.nodes)


@pytest.mark.parametrize("typed", [" ada ", "ada ", "ada\n", "\tada"], ids=ascii)
async def test_the_spaces_around_an_id_are_not_a_part_of_it(typed):
    async def left(contacts):
        graph, _ = await whole()
        return await erase(graph, contacts, name="Ada Quill"), graph.rows_of_the_graph(), graph.copied()

    assert await left([typed]) == await left(["ada"]) and (await left([typed]))[0].copies == 4


async def test_an_erasure_writes_the_trail_first_and_keeps_no_copy():
    graph, _ = await whole()
    graph.db.execute(f"DELETE FROM {COPY_TABLE}")
    graph.log.clear()
    await erase(graph, name="Ada Quill")
    changes = [i for i, s in enumerate(graph.log) if s.startswith(("DELETE", "UPDATE", "INSERT"))]
    assert graph.log.index("TRAIL graph.erase_contact") < changes[0] and graph.copied() == []


async def test_a_list_with_a_copy_is_kept_first_and_can_be_put_back():
    graph = Graph()
    e = life(graph)
    await COPY.prepare(graph)
    before = graph.rows_of_the_graph()
    await listed(graph, "identity:ada", copy=COPY)
    assert graph.copied() == [(E, e["acme", 0], True), (E, e["acme", 1], True)]
    await refused("nothing_to_undo", cleanup.undo(graph, "acme", parts(), actor="kim"))
    assert await cleanup.undo(graph, "acme", parts(), actor="kim", family=PURGE) == {
        "nodes": 0, "edges": 2, "not_restored": 0}
    assert graph.rows_of_the_graph() == before


async def test_no_list_is_deleted_with_neither_a_copy_nor_the_word_of_an_erasure():
    graph = Graph()
    life(graph)
    before = graph.everything()
    for word in (False, None, 1, "yes"):
        await refused("copy_missing", listed(graph, "identity:ada", erasure=word))
    await refused("copy_missing", listed(graph, "identity:ada", erasure=True, copy=COPY))
    assert graph.everything() == before and graph.log == []
    await refused("copy_failed", listed(graph, "identity:ada", copy=COPY))   # there is no table to keep it in
    await COPY.prepare(graph)
    before = graph.everything()
    for way in ("raises", "writes nothing", "says none leaves", "alters a row", "cannot be read"):
        await refused("copy_failed", listed(graph, "identity:ada", copy=BrokenCopy(way)))
    assert graph.everything() == before


@pytest.mark.parametrize("step", [erase, lambda graph, **kw: listed(graph, "identity:ada", **{
    "erasure": True, "copy": None, **kw})], ids=["contact", "listed"])
async def test_nothing_leaves_without_a_trail_or_a_company(step):
    graph, _ = await whole()
    graph.log.clear()
    before = graph.everything()
    await refused("trail_missing", step(graph, trail=None))
    for scope in ("", "  ", None, 7):
        await refused("tenant_missing", step(graph, scope=scope))
    assert graph.log == []
    for answer in (False, None, 1):
        trail = LinesTrail()
        trail.answer = answer
        await refused("trail_failed", step(graph, trail=trail))
    assert graph.everything() == before


async def test_a_person_is_not_erased_without_saying_where_the_copy_is():
    graph, _ = await whole()
    before = graph.everything()
    await refused("copy_missing", erase(graph, copy=None))
    with pytest.raises(TypeError):
        await erase_contact(graph, "acme", ["ada"], name="", trail=LinesTrail(), actor="kim")
    assert graph.everything() == before


@pytest.mark.parametrize("contacts", [[], [""], ["   "], [None], [7], "ada", b"ada", None, 7], ids=repr)
async def test_a_blank_contact_is_not_every_unclassified_relation(contacts):
    graph = Graph()
    life(graph)
    graph.node("Chess", identity_id="")
    before = graph.everything()
    await refused("contact_missing", erase(graph, contacts))
    assert graph.everything() == before


class Swaps(LinesTrail):
    async def record(self, conn, entry):
        conn.db.execute("DELETE FROM knowledge_edges WHERE id = (SELECT min(id) FROM knowledge_edges)")
        return await super().record(conn, entry)


async def test_what_leaves_is_what_was_counted_or_nothing_leaves():
    graph = Graph()
    life(graph)
    before = graph.everything()
    await refused("plan_changed", erase(graph, trail=Swaps()))
    assert graph.everything() == before


# ── the nodes a contact leaves ───────────────────────────────────────────────────────────

async def test_their_node_goes_a_bare_stamp_goes_and_the_companys_loses_the_stamp():
    graph = Graph()
    p = person(graph)
    gone, kept = graph.edge(p["own"], "KNOWS", p["ben"]), graph.edge(p["word"], "NEAR", p["ben"])
    theirs = graph.node("Ada Quill", "PERSON", scope="globex", identity_id="ada")
    assert await erase(graph, name="Ada Quill") == Erasure("complete", relations=1, nodes=2, unstamped=1)
    assert graph.nodes == [p["word"], p["ben"], p["other"], p["loose"]]
    assert graph.edges == [kept] and gone not in graph.edges
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", p["word"]) == ({"note": 1},)
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", p["other"]) == ({"identity_id": "ben"},)
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", theirs) == ({"identity_id": "ada"},)
    assert graph.one("SELECT action, detail FROM trail_lines") == (
        "graph.erase_contact", {"nodes": 2, "edges": 1, "unstamped": 1, "kept_nodes": 0})


async def test_a_stamped_node_whose_only_relation_leaves_with_their_node_is_the_companys():
    for flip in (False, True):
        graph = Graph()
        p = person(graph)
        ends = (p["own"], p["word"]) if flip else (p["word"], p["own"])
        graph.edge(ends[0], "NEAR", ends[1])
        assert (await erase(graph, name="Ada Quill")).nodes == 2
        assert p["word"] in graph.nodes and graph.edges == []


async def test_a_stamped_node_with_no_relation_but_the_ones_only_they_read_goes():
    graph = Graph()
    p = person(graph)
    graph.edge(p["word"], "AT", p["loose"], audience="identity:ada")
    assert await erase(graph) == Erasure("complete", relations=1, nodes=2)
    assert not {p["bare"], p["word"]} & set(graph.nodes) and p["loose"] in graph.nodes


@pytest.mark.parametrize("name,kinds", [("Ada Quill", {"PERSON", "CONCEPT", "ORG"}), ("Ada", {"PERSON"}),
                                        ("Ada-Quill", {"PERSON"}), ("Bo", {"PERSON"}), ("A", set()),
                                        ("  ", set()), ("", set()), (None, set())],
                         ids=lambda value: ("+".join(sorted(value)) or "no type") if isinstance(value, set) else repr(value))
async def test_a_whole_name_is_theirs_under_any_type_and_one_word_only_as_a_person(name, kinds):
    graph = Graph()
    for kind in ("PERSON", "CONCEPT", "ORG"):
        graph.node(name or "Ada", kind)
    await erase(graph, name=name)
    left = {kind for kind, in graph.db.execute("SELECT node_type FROM knowledge_nodes")}
    assert left == {"PERSON", "CONCEPT", "ORG"} - kinds


@pytest.mark.parametrize("name", ["Ana ´", "Rosa \u0301", "Bia ¨", "Lia ˜", "Ana \u0327", "Ana ¸", "´ ´"], ids=ascii)
async def test_an_accent_that_landed_on_no_letter_is_not_a_second_word(name):
    """One word and a stray mark is one word: the thing and the organization of that name are the company's."""
    graph = Graph()
    for kind in ("PERSON", "CONCEPT", "ORG"):
        graph.node(name, kind)
    assert (await erase(graph, name=name)).nodes == 1
    assert [kind for kind, in graph.db.execute("SELECT node_type FROM knowledge_nodes")] == ["CONCEPT", "ORG"]


async def test_a_name_that_is_not_enough_never_takes_what_they_only_stamped():
    """The one word «Ada» is hers as a person, and the thing of that name is the company's; one letter is nobody."""
    def crowd(label):
        graph = Graph()
        ids = [graph.node(label, "PERSON", identity_id="ada"), graph.node(label, "CONCEPT", identity_id="ada"),
               graph.node("Pottery")]
        graph.edge(ids[0], "NEAR", ids[2]), graph.edge(ids[1], "NEAR", ids[2])
        return graph, ids

    graph, ids = crowd("Ada")
    assert (await erase(graph, name="Ada")).nodes == 1 and graph.nodes == ids[1:]
    graph, ids = crowd("A")
    assert (await erase(graph, name="A")).nodes == 0 and graph.nodes == ids and len(graph.edges) == 2


async def test_with_no_search_only_the_same_name_is_theirs_and_a_look_alike_never_is():
    def crowd():
        graph = Graph()
        return graph, [graph.node(label, "PERSON") for label in ("Ada Quill", "Ada", "Ada Quill Moss")] + [
            graph.node("ADA QUILL", "ORG")]

    graph, ids = crowd()
    assert (await erase(graph, name="Ada Quill")).nodes == 1 and graph.nodes == ids[1:]
    graph, ids = crowd()
    assert (await erase(graph, name="Ada Quill", search_name=same_folded)).nodes == 2
    assert graph.nodes == ids[1:3]


async def test_the_id_inside_a_stamp_is_theirs_by_the_callers_pattern():
    def crowd():
        graph = Graph()
        return graph, [graph.node(label, identity_id=stamp) for label, stamp in (
            ("Chess", "ada"), ("Judo", "room~ada"), ("Yoga", "adam"))]

    graph, ids = crowd()
    assert (await erase(graph)).nodes == 1 and graph.nodes == ids[1:]
    graph, ids = crowd()
    assert (await erase(graph, id_pattern=r"\bada\b")).nodes == 2 and graph.nodes == ids[2:]


async def test_a_search_that_gives_no_answer_erases_nobody():
    graph, _ = await whole()
    before = graph.everything()
    said = await refused("unreadable", erase(graph, name="ada quill", search_name=lambda *a, **k: None))
    assert graph.everything() == before and "ada" not in said


async def test_a_relation_of_another_company_that_is_not_on_their_nodes_stops_nothing():
    graph, p = await whole()
    graph.edge(graph.node("Chess", scope="globex"), "NEAR", p["ben"], scope="globex")
    theirs = [graph.rows_of_the_graph()[N][-1], graph.rows_of_the_graph()[E][-1]]
    assert await erase(graph, name="Ada Quill") == Erasure("complete", relations=2, nodes=2, unstamped=1, copies=4)
    assert not {p["own"], p["bare"]} & set(graph.nodes)
    assert [graph.rows_of_the_graph()[N][-1], graph.rows_of_the_graph()[E][-1]] == theirs


def of_node(graph, node):
    """Everything of one node but its dates."""
    return graph.one("SELECT id, scope, label, node_type, attributes, embedding FROM knowledge_nodes WHERE id = ?", node)


async def pinned(node, flip=False):
    """:func:`whole`, where two relations of another company hang on one node, which says all it can of the person."""
    graph, p = await whole()
    graph.db.execute("UPDATE knowledge_nodes SET attributes = ? WHERE id = ?", (canon(
        {"identity_id": "ada", "aliases": ["Adinha"], "phone": "555-0100", "note": "lives at 12 Elm Street"}), p[node]))
    away = graph.node("Chess", scope="globex")
    return graph, p, [graph.edge(*((p[node], r, away) if flip else (away, r, p[node])), scope="globex")
                      for r in ("NEAR", "AT")]


@pytest.mark.parametrize("flip", [False, True], ids=["target", "source"])
async def test_a_node_of_theirs_that_another_company_uses_is_emptied_and_the_person_is_gone(flip):
    """It stays for the row of the other company, with nothing of whom it was about."""
    graph, p, foreign = await pinned("own", flip)
    out = await erase(graph, name="Ada Quill")
    assert out == Erasure("complete", relations=2, nodes=1, unstamped=1, copies=4, kept_nodes=1, foreign_relations=2)
    assert out and out.complete and graph.ids(E, "globex") == foreign and len(graph.edges) == 1
    assert graph.nodes == [p["own"], p["word"], p["ben"], p["other"], p["loose"]]
    assert of_node(graph, p["own"]) == (p["own"], "acme", f"#{p['own']}", "PERSON", {}, None)
    assert not re.search("ada|quill|555|elm", json.dumps(graph.rows_of_the_graph(), default=str), re.I)
    assert graph.one("SELECT detail FROM trail_lines") == ({"nodes": 1, "edges": 2, "unstamped": 1, "kept_nodes": 1},)
    before = graph.rows_of_the_graph()
    assert await erase(graph, name="Ada Quill") == Erasure("complete") and graph.rows_of_the_graph() == before


async def test_a_node_they_only_stamped_that_another_company_uses_is_emptied_too():
    """With no name to look for (somebody else has it), the stamp alone says that the node is theirs."""
    graph, p, foreign = await pinned("bare")
    graph.db.execute("UPDATE knowledge_nodes SET label = 'Ada Quill', node_type = 'ORG' WHERE id = ?", (p["bare"],))
    out = await erase(graph)
    assert out == Erasure("complete", relations=1, unstamped=1, copies=3, kept_nodes=1, foreign_relations=2)
    assert of_node(graph, p["bare"]) == (p["bare"], "acme", f"#{p['bare']}", "ORG", {}, None)
    assert of_node(graph, p["own"])[2] == "Ada Quill" and graph.ids(E, "globex") == foreign


async def test_a_word_of_the_company_that_another_one_uses_only_loses_the_stamp():
    graph, p, _ = await pinned("word")
    out = await erase(graph)
    assert (out.state, out.unstamped, out.kept_nodes, out.foreign_relations) == ("complete", 1, 0, 0)
    assert of_node(graph, p["word"])[2:5] == ("Pottery", "CONCEPT", {
        "aliases": ["Adinha"], "phone": "555-0100", "note": "lives at 12 Elm Street"})


async def test_an_undo_gives_nothing_back_to_a_node_that_was_emptied():
    """A clean-up of last week changed the node, and a purge took what somebody else told of it. The node is still there,
    so the two copies would find it."""
    graph = Graph()
    ada = graph.node("Ada Quill", "PERSON")
    graph.edge(ada, "TREATED_AT", graph.node("Clinic"), audience="identity:ben", why="a cough")
    await COPY.prepare(graph)
    await COPY.keep(graph, "acme", "1", N, {ada: False})
    await listed(graph, "identity:ben", prefix="ben", copy=COPY)
    graph.db.execute("UPDATE knowledge_nodes SET attributes = '{\"identity_id\":\"ada\"}' WHERE id = ?", (ada,))
    graph.edge(graph.node("Chess", scope="globex"), "NEAR", ada, scope="globex")
    assert (await erase(graph)).kept_nodes == 1
    before = graph.rows_of_the_graph()
    assert await cleanup.undo(graph, "acme", parts(), actor="kim") == {"nodes": 0, "edges": 0, "not_restored": 1}
    assert await cleanup.undo(graph, "acme", parts(), actor="kim", family=PURGE) == {
        "nodes": 0, "edges": 0, "not_restored": 1}
    assert graph.rows_of_the_graph() == before and of_node(graph, ada)[2] == f"#{ada}"


async def test_everything_is_read_under_the_lock_of_the_graph():
    graph, _ = await whole()
    graph.log.clear()
    await erase(graph, name="Ada Quill")
    lock = next(i for i, s in enumerate(graph.log) if s.startswith("LOCK TABLE"))
    assert [s.split()[0] for s in graph.log[:lock]] == ["BEGIN", "SET"]


# ── a prefix finds, a list deletes ───────────────────────────────────────────────────────

def test_a_prefix_is_literal_and_never_blank():
    assert audience_pattern(" ada ") == "identity:ada%"
    for prefix in ("", "  ", None, 7, "a%", "a_b", "a\\"):
        with pytest.raises(UpkeepRefused) as found:
            audience_pattern(prefix)
        assert found.value.reason == "bad_list"


def test_a_list_is_contacts_under_the_prefix_each_once_and_in_order():
    assert check_list([" identity:ada-2 ", "", "identity:ada", "identity:ada-2"], "ada") == [
        "identity:ada-2", "identity:ada"]


@pytest.mark.parametrize("audiences", [
    [], ["", " "], "identity:ada", ["tenant"], ["identity:"], ["ada"], ["identity:ada", "identity:ben"],
    ["identity:ada", "identity:adb"],
    ["identity:ada", "tenant"], [None], [7], ["Identity:ada"]], ids=repr)
def test_a_list_nobody_checked_is_refused_whole(audiences):
    with pytest.raises(UpkeepRefused) as found:
        check_list(audiences, "ada")
    assert found.value.reason == "bad_list"
    assert not re.search("ada|ben", str(found.value))      # an entry is named by its place


async def test_a_list_is_found_by_its_prefix_and_deleted_by_its_entries():
    graph = Graph()
    e = life(graph)
    assert await list_audiences(graph, "acme", "ada") == [("identity:ada", 2), ("identity:ada-2", 1)]
    assert await list_audiences(graph, "acme", "ADA") == []
    out = await listed(graph, "identity:ada-2", erasure=True)
    assert vars(out) == {"scope": "acme", "audiences": 1, "before_matching": 1, "before_other": 5, "deleted": 1,
                         "after_matching": 0, "after_other": 5, "nodes": 2, "nodes_without_edges": 0}
    assert e["acme", 2] not in graph.edges and len(graph.edges) == 5 and len(graph.ids(E, "globex")) == 6
    assert graph.one("SELECT action, target, detail FROM trail_lines") == (
        "graph.purge_listed", E, {"audiences": 1, "edges": 1})
    assert not [s for s in graph.log if s.startswith("DELETE") and "LIKE" in s]


async def test_the_nodes_left_with_no_relation_are_counted_and_stay():
    graph = Graph()
    graph.edge(graph.node("Chess"), "NEAR", graph.node("Judo"), audience="identity:ada")
    out = await listed(graph, "identity:ada", erasure=True)
    assert (out.nodes, out.nodes_without_edges) == (2, 2) and len(graph.nodes) == 2


async def test_a_list_that_is_refused_deletes_nothing():
    graph = Graph()
    life(graph)
    before = graph.everything()
    await refused("bad_list", listed(graph, "identity:ada", "identity:ben", erasure=True))
    await refused("bad_list", listed(graph, "identity:ada", prefix="", erasure=True))
    await refused("tenant_missing", list_audiences(graph, " ", "ada"))
    assert graph.everything() == before


async def test_a_verdict_does_not_keep_what_a_person_asked_to_have_erased():
    graph, trail = Graph(), LinesTrail()
    e = life(graph)
    await right(graph, trail, e["acme", 0])
    assert (await erase(graph, trail=trail)).relations == 2


# ── the file of the list ─────────────────────────────────────────────────────────────────

def test_the_list_is_a_private_file_that_reads_back(tmp_path):
    path = tmp_path / "list.txt"
    path.write_text("something longer that was there before\n" * 9)
    path.chmod(0o644)
    write_list(str(path), ["identity:ada", "identity:ada-2"])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_text() == "identity:ada\nidentity:ada-2\n"
    path.write_text("\n identity:ada \nidentity:ada-2\nidentity:ada\n\n")
    assert read_list(str(path)) == ["identity:ada", "identity:ada-2"]


def test_an_entry_that_would_read_back_as_two_is_not_written(tmp_path):
    path = tmp_path / "list.txt"
    with pytest.raises(UpkeepRefused) as found:
        write_list(str(path), ["identity:ada", "identity:x\nidentity:ben"])
    assert found.value.reason == "bad_list" and "ben" not in str(found.value) and not path.exists()


def test_a_list_that_is_not_a_file_is_refused(tmp_path):
    for path in (tmp_path, tmp_path / "missing"):
        with pytest.raises(UpkeepRefused) as found:
            read_list(str(path))
        assert found.value.reason == "bad_list" and str(tmp_path) not in str(found.value)


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="this system does not refuse a link when it opens")
def test_a_link_in_the_place_of_the_list_is_not_followed(tmp_path):
    target, link = tmp_path / "target", tmp_path / "list.txt"
    target.write_text("untouched")
    link.symlink_to(target)
    with pytest.raises(OSError):
        write_list(str(link), ["identity:ada"])
    assert target.read_text() == "untouched"
