"""``map_upkeep.purge``: exactly one contact's rows leave, and only from a list that somebody read."""

from __future__ import annotations

import os
import re
import stat

import pytest

from cogno_engram.map_upkeep import (PURGE, UndoRows, UpkeepRefused, cleanup, purge_contact_edges,
                                     purge_contact_nodes, purge_listed)
from cogno_engram.map_upkeep.purge import audience_pattern, check_list, list_audiences, read_list, write_list

from map_upkeep_support import (COPY_TABLE, BrokenCopy, Graph, LinesTrail, LockNotAvailable, parts, right,
                                same_folded)

COPY = UndoRows(COPY_TABLE)
N, E = "knowledge_nodes", "knowledge_edges"


async def edges(graph, contact="ada", scope="acme", **kw):
    return await purge_contact_edges(graph, scope, contact, **{"trail": LinesTrail(), "actor": "kim", **kw})


async def nodes(graph, contact="ada", scope="acme", **kw):
    return await purge_contact_nodes(graph, scope, contact, **{"trail": LinesTrail(), "actor": "kim", **kw})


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


# ── the relations of one contact ─────────────────────────────────────────────────────────

async def test_the_relations_of_one_contact_leave_and_no_other():
    graph = Graph()
    e = life(graph)
    before = graph.rows_of_the_graph()[N]
    assert await edges(graph, erasure=True) == 2
    assert graph.edges == [e["acme", n] for n in (2, 3, 4, 5)] and len(graph.ids(E, "globex")) == 6
    assert graph.rows_of_the_graph()[N] == before          # the company's own nodes stay
    assert graph.one("SELECT scope, action, actor, target, detail FROM trail_lines") == (
        "acme", "graph.purge_contact_edges", "kim", E, {"edges": 2})
    assert await edges(graph, erasure=True) == 0


async def test_an_erasure_writes_the_trail_first_and_keeps_no_copy():
    graph = Graph()
    life(graph)
    await COPY.prepare(graph)
    await edges(graph, erasure=True)
    deletion = next(i for i, s in enumerate(graph.log) if s.startswith("DELETE"))
    assert graph.log.index("TRAIL graph.purge_contact_edges") < deletion and graph.copied() == []


async def test_with_a_copy_it_is_kept_first_and_can_be_put_back():
    graph = Graph()
    e = life(graph)
    await COPY.prepare(graph)
    before = graph.rows_of_the_graph()
    await edges(graph, copy=COPY)
    assert graph.copied() == [(E, e["acme", 0], True), (E, e["acme", 1], True)]
    await refused("nothing_to_undo", cleanup.undo(graph, "acme", parts(), actor="kim"))
    assert await cleanup.undo(graph, "acme", parts(), actor="kim", family=PURGE) == {
        "nodes": 0, "edges": 2, "not_restored": 0}
    assert graph.rows_of_the_graph() == before


@pytest.mark.parametrize("step", [edges, nodes, lambda graph, **kw: listed(graph, "identity:ada", **kw)],
                         ids=["edges", "nodes", "listed"])
async def test_nothing_leaves_with_neither_a_copy_nor_the_word_of_an_erasure(step):
    graph = Graph()
    life(graph)
    graph.node("Ada Quill", "PERSON", identity_id="ada")
    before = graph.everything()
    for word in (False, None, 1, "yes"):
        await refused("copy_missing", step(graph, erasure=word))
    await refused("copy_missing", step(graph, erasure=True, copy=COPY))
    await refused("trail_missing", step(graph, erasure=True, trail=None))
    assert graph.everything() == before and graph.log == []
    for scope in ("", "  ", None, 7):
        await refused("tenant_missing", step(graph, erasure=True, scope=scope))
    await refused("copy_failed", step(graph, copy=COPY))   # there is no table to keep it in
    await COPY.prepare(graph)
    before = graph.everything()
    for way in ("raises", "writes nothing", "says none leaves", "alters a row", "cannot be read"):
        await refused("copy_failed", step(graph, copy=BrokenCopy(way)))
    for answer in (False, None, 1):
        trail = LinesTrail()
        trail.answer = answer
        await refused("trail_failed", step(graph, erasure=True, trail=trail))
    assert graph.everything() == before


@pytest.mark.parametrize("contact", ["", "   ", None, 7], ids=repr)
async def test_a_blank_contact_is_not_every_unclassified_relation(contact):
    graph = Graph()
    life(graph)
    graph.node("Chess", identity_id="")
    before = graph.everything()
    await refused("contact_missing", edges(graph, contact, erasure=True))
    await refused("contact_missing", nodes(graph, contact, erasure=True))
    assert graph.everything() == before


class Swaps(LinesTrail):
    async def record(self, conn, entry):
        conn.db.execute("DELETE FROM knowledge_edges WHERE id = (SELECT min(id) FROM knowledge_edges)")
        return await super().record(conn, entry)


async def test_what_leaves_is_what_was_counted_or_nothing_leaves():
    graph = Graph()
    life(graph)
    before = graph.everything()
    await refused("plan_changed", edges(graph, erasure=True, trail=Swaps()))
    assert graph.everything() == before


# ── the nodes a contact leaves ───────────────────────────────────────────────────────────

def person(graph):
    return {"own": graph.node("Ada Quill", "PERSON", identity_id="ben"), "bare": graph.node("Chess", identity_id="ada"),
            "word": graph.node("Pottery", identity_id="ada", note=1), "ben": graph.node("Ben Osei", "PERSON"),
            "other": graph.node("Judo", identity_id="ben"), "loose": graph.node("Yoga")}


async def test_their_node_goes_a_bare_stamp_goes_and_the_companys_loses_the_stamp():
    graph = Graph()
    p = person(graph)
    gone, kept = graph.edge(p["own"], "KNOWS", p["ben"]), graph.edge(p["word"], "NEAR", p["ben"])
    theirs = graph.node("Ada Quill", "PERSON", scope="globex", identity_id="ada")
    assert await nodes(graph, name="Ada Quill", erasure=True) == 2
    assert graph.nodes == [p["word"], p["ben"], p["other"], p["loose"]]
    assert graph.edges == [kept] and gone not in graph.edges
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", p["word"]) == ({"note": 1},)
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", p["other"]) == ({"identity_id": "ben"},)
    assert graph.one("SELECT attributes FROM knowledge_nodes WHERE id = ?", theirs) == ({"identity_id": "ada"},)
    assert graph.one("SELECT action, target, detail FROM trail_lines") == (
        "graph.purge_contact_nodes", N, {"nodes": 2, "edges": 1, "unstamped": 1})


async def test_a_stamped_node_whose_only_relation_leaves_with_them_is_the_companys():
    for flip in (False, True):
        graph = Graph()
        p = person(graph)
        ends = (p["own"], p["word"]) if flip else (p["word"], p["own"])
        graph.edge(ends[0], "NEAR", ends[1])
        assert await nodes(graph, name="Ada Quill", erasure=True) == 2
        assert p["word"] in graph.nodes and graph.edges == []


async def test_with_a_copy_the_relations_and_the_stamps_are_kept_too():
    graph = Graph()
    p = person(graph)
    gone, _ = graph.edge(p["ben"], "KNOWS", p["own"]), graph.edge(p["word"], "NEAR", p["ben"])
    await COPY.prepare(graph)
    before = graph.rows_of_the_graph()
    await nodes(graph, name="Ada Quill", copy=COPY)
    assert graph.copied() == sorted([(E, gone, True), (N, p["own"], True), (N, p["bare"], True), (N, p["word"], False)])
    await cleanup.undo(graph, "acme", parts(), actor="kim", family=PURGE)
    assert graph.rows_of_the_graph() == before


@pytest.mark.parametrize("name,kinds", [("Ada Quill", {"PERSON", "CONCEPT", "ORG"}), ("Ada", {"PERSON"}),
                                        ("Ada-Quill", {"PERSON"}), ("Bo", {"PERSON"}), ("A", set()),
                                        ("  ", set()), ("", set()), (None, set())],
                         ids=repr)
async def test_a_whole_name_is_theirs_under_any_type_and_one_word_only_as_a_person(name, kinds):
    graph = Graph()
    for kind in ("PERSON", "CONCEPT", "ORG"):
        graph.node(name or "Ada", kind)
    await nodes(graph, name=name, erasure=True)
    left = {kind for kind, in graph.db.execute("SELECT node_type FROM knowledge_nodes")}
    assert left == {"PERSON", "CONCEPT", "ORG"} - kinds


async def test_a_name_that_is_not_enough_never_takes_what_they_only_stamped():
    """The one word «Ada» is hers as a person, and the thing of that name is the company's; one letter is nobody."""
    def crowd(label):
        graph = Graph()
        ids = [graph.node(label, "PERSON", identity_id="ada"), graph.node(label, "CONCEPT", identity_id="ada"),
               graph.node("Pottery")]
        graph.edge(ids[0], "NEAR", ids[2]), graph.edge(ids[1], "NEAR", ids[2])
        return graph, ids

    graph, ids = crowd("Ada")
    assert await nodes(graph, name="Ada", erasure=True) == 1 and graph.nodes == ids[1:]
    graph, ids = crowd("A")
    assert await nodes(graph, name="A", erasure=True) == 0 and graph.nodes == ids and len(graph.edges) == 2


async def test_a_node_nobody_stamped_is_never_asked_about():
    graph, asked = Graph(), []
    graph.node("Ada Quill", "PERSON"), graph.node("Chess", identity_id="ben")
    assert await nodes(graph, name="Ada Quill", erasure=True, same_contact=lambda s: asked.append(s) or False) == 1
    assert asked == ["ben"]


async def test_with_no_search_only_the_same_name_is_theirs_and_a_look_alike_never_is():
    def crowd():
        graph = Graph()
        return graph, [graph.node(label, "PERSON") for label in ("Ada Quill", "Ada", "Ada Quill Moss")] + [
            graph.node("ADA QUILL", "ORG")]

    graph, ids = crowd()
    assert await nodes(graph, name="Ada Quill", erasure=True) == 1 and graph.nodes == ids[1:]
    graph, ids = crowd()
    assert await nodes(graph, name="Ada Quill", erasure=True, search_name=same_folded) == 2
    assert graph.nodes == ids[1:3]


async def test_another_spelling_of_the_id_is_theirs_when_the_caller_says_so():
    graph = Graph()
    one, two, three = (graph.node(label, identity_id=stamp) for label, stamp in (
        ("Chess", "ada"), ("Judo", "room~ada"), ("Yoga", "adam")))
    assert await nodes(graph, erasure=True) == 1 and graph.nodes == [two, three]
    asked = []
    await nodes(graph, erasure=True, same_contact=lambda s: asked.append(s) or bool(re.search(r"\bada\b", s)))
    assert graph.nodes == [three] and sorted(asked) == ["adam", "room~ada"] and one


@pytest.mark.parametrize("answer", [None, 1, "yes", ValueError("Ada Quill")], ids=repr)
async def test_an_answer_that_is_not_yes_or_no_takes_nobody_for_the_contact(answer):
    def same(stamp):
        if isinstance(answer, Exception):
            raise answer
        return answer

    graph = Graph()
    graph.node("Chess", identity_id="ben"), graph.node("Judo", identity_id="ada")
    before = graph.everything()
    said = await refused("unreadable", nodes(graph, erasure=True, same_contact=same))
    assert graph.everything() == before and "Ada" not in said


async def test_a_node_of_theirs_with_a_relation_of_another_company_stops_it():
    graph = Graph()
    own = graph.node("Ada Quill", "PERSON")
    graph.edge(graph.node("Chess", scope="globex"), "NEAR", own, scope="globex")
    before = graph.everything()
    await refused("foreign_rows", nodes(graph, name="Ada Quill", erasure=True))
    assert graph.everything() == before


async def test_the_nodes_are_read_under_the_lock_of_the_graph():
    graph = Graph()
    person(graph)
    graph.before.append(("LOCK TABLE", LockNotAvailable("Ada Quill")))
    assert await refused("busy", nodes(graph, erasure=True)) == "busy"
    await nodes(graph, name="Ada Quill", erasure=True)
    lock = max(i for i, s in enumerate(graph.log) if s.startswith("LOCK TABLE"))
    assert lock < next(i for i, s in enumerate(graph.log) if s.startswith("SELECT n.id, n.label"))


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
    assert await edges(graph, erasure=True, trail=trail) == 2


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
