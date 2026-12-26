"""``map_upkeep.verdict``: a person says one relation is right or wrong, and only a boolean says it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cogno_engram.map_upkeep import GraphVerdicts, UpkeepRefused, set_verdict, verdict
from cogno_engram.write_loss import scope_digest

from map_upkeep_support import Graph, LinesTrail, same_folded


async def refused(reason, step):
    with pytest.raises(UpkeepRefused) as found:
        await step
    assert found.value.reason == reason


def family():
    graph = Graph()
    ada, ben, chess = graph.node("Ada Quill", "PERSON"), graph.node("Ben Osei", "PERSON"), graph.node("Chess")
    return graph, graph.edge(ada, "RELATED_TO", ben), graph.edge(ben, "LIKES", chess, status="rejected")


def status(graph, edge):
    return graph.one("SELECT status FROM knowledge_edges WHERE id = ?", edge)[0]


async def say(graph, edge, right, *, scope="acme", trail=None, **kw):
    return await set_verdict(graph, scope, edge, right, trail=trail or LinesTrail(), actor="kim", **kw)


async def test_wrong_rejects_and_right_brings_it_back():
    graph, edge, other = family()
    before = graph.rows_of_the_graph()
    assert await say(graph, edge, False) == {"edge_id": edge, "status": "rejected", "changed": True}
    assert status(graph, edge) == "rejected" and status(graph, other) == "rejected"
    assert await say(graph, str(edge), True) == {"edge_id": edge, "status": "accepted", "changed": True}
    assert graph.rows_of_the_graph() == before
    assert graph.one("SELECT scope, action, actor, target, detail FROM trail_lines ORDER BY id DESC") == (
        "acme", "graph.edge_verdict", "kim", f"knowledge_edge:{edge}", {"status": "accepted", "changed": True})


async def test_a_verdict_that_changes_nothing_is_still_the_last_one():
    graph, edge, _ = family()
    trail = LinesTrail()
    assert (await say(graph, edge, True, trail=trail))["changed"] is False
    assert await trail.marked_right(graph, "acme") == {edge} and not [s for s in graph.log if s.startswith("UPDATE")]
    await say(graph, edge, False, trail=trail)
    assert await trail.marked_right(graph, "acme") == set()


@pytest.mark.parametrize("word", ["right", "wrong", "true", 1, 0, None, 1.0, [], [True]], ids=repr)
async def test_only_a_boolean_is_a_verdict(word):
    graph, edge, _ = family()
    before = graph.everything()
    await refused("unknown_verdict", say(graph, edge, word))
    assert graph.everything() == before


@pytest.mark.parametrize("edge_id", [0, -1, 999, True, 1.0, 1.9, None, "", "one", "1.0", "-1", "٢", "9" * 20, 2 ** 63,
                                     "0", [1]], ids=repr)
async def test_an_id_is_the_id_of_a_row(edge_id):
    graph, _, _ = family()
    before = graph.everything()
    await refused("edge_missing", say(graph, edge_id, False))
    assert graph.everything() == before


async def test_a_relation_of_another_company_does_not_exist():
    graph, edge, _ = family()
    before = graph.everything()
    await refused("edge_missing", say(graph, edge, False, scope="globex"))
    await refused("tenant_missing", say(graph, edge, False, scope=" "))
    assert graph.everything() == before


async def test_the_relation_shown_has_to_be_the_one_stored():
    graph, edge, _ = family()
    before = graph.everything()
    for shown in (("Ada Quill", "RELATED_TO", "Chess"), ("Ben Osei", "RELATED_TO", "Ben Osei"),
                  ("Ada Quill", "LIKES", "Ben Osei"), ("ada quill", "RELATED_TO", "Ben Osei"),
                  ("Ada Quill", "RELATED_TO"), "abc", ("Ada Quill", None, "Ben Osei"), (), ["", "", ""]):
        await refused("edge_changed", say(graph, edge, False, expect=shown))
    await refused("edge_changed", say(graph, edge, False, expect=("Ada", "RELATED_TO", "Ben Osei"),
                                      search_name=same_folded))           # alike is not the same
    assert graph.everything() == before
    assert (await say(graph, edge, False, expect=("Ada Quill", "related_to", "Ben Osei")))["changed"] is True
    await say(graph, edge, True, expect=["ada quill", "RELATED_TO", "BEN OSEI"], search_name=same_folded)
    assert status(graph, edge) == "accepted"


async def test_a_verdict_that_is_not_written_down_is_not_given():
    graph, edge, _ = family()
    before = graph.everything()

    class Broken(LinesTrail):
        async def record(self, conn, entry):
            raise ConnectionError

    silent = LinesTrail()
    silent.answer = None
    for trail in (Broken(), silent):
        await refused("trail_failed", say(graph, edge, False, trail=trail))
    with pytest.raises(UpkeepRefused):
        await set_verdict(graph, "acme", edge, False, trail=None, actor="kim")
    assert graph.everything() == before


# ── finding one ──────────────────────────────────────────────────────────────────────────

async def test_a_relation_is_found_by_the_name_of_an_end_the_newest_first():
    graph, one, two = family()
    assert await verdict.find(graph, "acme", " Ben  Osei ", limit=5) == {"more": False, "relations": [
        {"edge_id": two, "source": "Ben Osei", "relation": "LIKES", "target": "Chess", "status": "rejected"},
        {"edge_id": one, "source": "Ada Quill", "relation": "RELATED_TO", "target": "Ben Osei",
         "status": "accepted"}]}
    found = await verdict.find(graph, "acme", "Ben Osei", limit=1)
    assert found["more"] is True and [r["edge_id"] for r in found["relations"]] == [two]
    assert (await verdict.find(graph, "acme", "Ben Osei", limit=2))["more"] is False
    graph.edge(graph.node("B"), "NEAR", graph.node("Bo")), graph.node("Bo", scope="globex")
    assert len((await verdict.find(graph, "acme", "Bo", limit=5))["relations"]) == 1
    for name in ("ben osei", "Ben", "B", "", None, 7):
        assert await verdict.find(graph, "acme", name, limit=5) == {"relations": [], "more": False}
    assert (await verdict.find(graph, "globex", "Ben Osei", limit=5))["relations"] == []
    await refused("tenant_missing", verdict.find(graph, "", "Ben Osei", limit=5))


async def test_with_a_search_what_it_offers_is_shown():
    graph, one, two = family()
    alike = graph.edge(graph.node("Ben Ash", "PERSON"), "LIKES", graph.node("Judo"))

    async def ids(name, **kw):
        out = await verdict.find(graph, "acme", name, **{"limit": 5, "search_name": same_folded, **kw})
        return [r["edge_id"] for r in out["relations"]], out["more"]

    assert await ids("BEN OSEI") == ([two, one], False)     # it is sure of one: that one
    assert await ids("ben") == ([alike, two, one], False)
    assert await ids("nobody") == ([], False)
    # An id the search was not given is not looked for.
    odd = SimpleNamespace(chosen=None, options=[SimpleNamespace(id="999"), SimpleNamespace(id="1")])
    assert await ids("ben", search_name=lambda *a, **k: odd) == ([one], False)
    for answer in (None, SimpleNamespace(chosen=None, options=None)):
        await refused("unreadable", ids("ben", search_name=lambda *a, **k: answer))


async def test_a_graph_with_too_many_names_says_there_is_more(monkeypatch):
    graph, one, two = family()
    monkeypatch.setattr(verdict, "MAX_NAMES", 3)
    assert (await verdict.find(graph, "acme", "ben osei", limit=5, search_name=same_folded))["more"] is False
    monkeypatch.setattr(verdict, "MAX_NAMES", 2)
    out = await verdict.find(graph, "acme", "ben osei", limit=5, search_name=same_folded)
    assert out["more"] is True and len(out["relations"]) == 2


@pytest.mark.parametrize("limit", [0, -1, True, 2.0, None, 1001], ids=repr)
async def test_how_many_are_shown_is_a_whole_number(limit):
    graph, *_ = family()
    with pytest.raises(ValueError):
        await verdict.find(graph, "acme", "Ben Osei", limit=limit)


# ── what every door calls ────────────────────────────────────────────────────────────────

async def test_the_door_opens_a_connection_per_call_and_says_nothing_of_whose(caplog):
    caplog.set_level("INFO", logger="cogno_engram.map_upkeep")
    graph, edge, _ = family()
    door = GraphVerdicts(graph.connect, trail=LinesTrail(), max_found=5, search_name=same_folded)
    same = ("ADA QUILL", "related_to", "Ben Osei")
    assert (await door.set(" acme ", edge, False, actor="kim", expect=same))["changed"]
    assert len((await door.find("acme", "ben"))["relations"]) == 2 and (graph.opened, graph.open) == (2, 0)
    await refused("edge_changed", door.set("acme", edge, True, actor="kim", expect=("a", "b", "c")))
    await refused("tenant_missing", door.set(None, edge, True, actor="kim"))
    await refused("tenant_missing", door.find("", "ben"))
    await refused("trail_missing", GraphVerdicts(graph.connect, trail=None, max_found=5).set(
        "acme", edge, True, actor="kim"))
    assert graph.opened == 3 and graph.open == 0
    sha = scope_digest("acme")
    assert f"event=graph_verdict scope_sha={sha} edge={edge} status=rejected changed=True" in caplog.text
    assert f"event=graph_verdict_refused scope_sha={sha} reason=edge_changed" in caplog.text
    for text in ("acme", "Ada", "Quill", "Ben", "RELATED"):
        assert text not in caplog.text
