"""The examples of ``docs/MAP_UPKEEP.md`` run, over the graph in memory."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from cogno_engram.map_upkeep import REFUSALS, Erasure, UndoRows
from cogno_engram.map_upkeep.purge import STATES

from map_upkeep_support import SESSION, Graph, LinesTrail, LockNotAvailable

PAGE = (Path(__file__).resolve().parents[1] / "docs" / "MAP_UPKEEP.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```", PAGE, re.S)


async def run(block: str, names: "dict[str, object]") -> "dict[str, object]":
    """The block with ``await`` allowed at its top, in ``names``."""
    code = compile(block, "MAP_UPKEEP.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    waiting = eval(code, names)                           # noqa: S307 — our own page
    if waiting is not None:
        await waiting
    return names


async def test_the_wiring_simulates_applies_and_undoes():
    graph = Graph()
    graph.db.execute("CREATE TABLE graph_trail (id INTEGER PRIMARY KEY, scope text, action text, actor text, "
                     "target text, detail jsonb)")
    ada = graph.node("Ada Quill", "PERSON")
    graph.edge(ada, "AT", graph.node("14:30"))
    graph.turn("acme/ada", SESSION(1), "good morning")
    before = graph.rows_of_the_graph()
    names = await run(BLOCKS[2], await run(BLOCKS[1], {"connect": graph.connect}))
    assert (names["done"]["value_nodes"], names["done"]["value_edges"]) == (1, 1)
    assert names["back"] == {"nodes": 1, "edges": 1, "not_restored": 0} and graph.rows_of_the_graph() == before
    assert graph.one("SELECT count(*) FROM graph_trail") == (2,)


async def test_the_three_answers_are_the_ones_the_page_gives():
    lines = BLOCKS[3].splitlines()
    names = await run("\n".join(line for line in lines if not line.startswith("Ends(")), {})
    asked = [line for line in lines if line.startswith("Ends(")]
    assert [str(eval(line, names)) for line in asked] == [        # noqa: S307
        re.search(r"# (\w+)", line)[1] for line in asked] == ["True", "False", "None"]


async def test_the_erasure_of_the_page_leaves_nothing_of_the_person():
    graph, copy = Graph(), UndoRows("graph_copy")
    await copy.prepare(graph)
    ada, chess = graph.node("Ada Quill", "PERSON"), graph.node("Chess", identity_id="ada")
    edge = graph.edge(ada, "LIKES", chess, audience="identity:ada")
    await copy.keep(graph, "acme", "1", "knowledge_nodes", {ada: True, chess: True})
    await copy.keep(graph, "acme", "1", "knowledge_edges", {edge: True})
    names = await run(BLOCKS[4], {})
    assert await names["forget"](graph, "acme", "ada", "Ada Quill", LinesTrail(), copy)
    assert graph.nodes == [] == graph.edges and graph.copied() == []


async def test_the_erasure_of_the_page_is_all_or_nothing_when_the_graph_is_being_written():
    graph, copy = Graph(), UndoRows("graph_copy")
    await copy.prepare(graph)
    ada, chess = graph.node("Ada Quill", "PERSON", identity_id="ada"), graph.node("Chess", identity_id="ada")
    edge = graph.edge(chess, "AT", graph.node("Hall 7"), audience="identity:ada")
    await copy.keep(graph, "acme", "1", "knowledge_nodes", {ada: True, chess: True})
    await copy.keep(graph, "acme", "1", "knowledge_edges", {edge: True})
    before = graph.everything()
    graph.before += [("LOCK TABLE", LockNotAvailable())] * 3            # as many times as the page asks
    try:
        out = (await run(BLOCKS[4], {}))["forget"](graph, "acme", "ada", "Ada Quill", LinesTrail(), copy)
        answer = await out
    except Exception as raised:                           # noqa: BLE001 — the rows are what is asked first
        answer = raised
    assert graph.everything() == before
    assert getattr(answer, "state", None) == "busy" and not answer


async def test_the_erasure_of_the_page_asks_again_while_the_graph_is_being_written():
    """``busy`` is an answer and no exception: a caller that did not look at it would go on, with the person there."""
    for times in (1, 2):
        graph, copy = Graph(), UndoRows("graph_copy")
        ada = graph.node("Ada Quill", "PERSON", identity_id="ada")
        graph.edge(ada, "LIKES", graph.node("Chess"), audience="identity:ada")
        graph.before += [("LOCK TABLE", LockNotAvailable())] * times
        names = await run(BLOCKS[4], {})
        out = await names["forget"](graph, "acme", "ada", "Ada Quill", LinesTrail(), copy)
        assert out == Erasure("complete", relations=1, nodes=1) and graph.before == []
        assert ada not in graph.nodes and names["open_requests"] == set()
    # Said twice: among the refusals, which are raised, and where the function is introduced.
    refusals, erasing = PAGE.partition("## When it is refused")[2], PAGE.partition("## Erasing a person")[2]
    assert "returns `busy` instead of raising it: `erase_contact`" in refusals.partition("| `reason` |")[0]
    assert "its `busy` is returned, not raised" in erasing.partition("```python")[0]


async def test_the_erasure_of_the_page_finds_what_is_written_otherwise_and_what_quotes_the_id():
    """A node with other capitals and two spaces, a stamp that holds the id, and copied rows that quote it."""
    graph, copy, who = Graph(), UndoRows("graph_copy"), "acme/zoe.quill"
    own = graph.node("ZOE  QUILL", "PERSON", identity_id="ben")
    stamped = graph.node("Chess", identity_id=f"room~{who}")
    quoting = graph.node("Judo", note=f"asked by {who} in May")
    others = [graph.node("Zoe Quillan", "PERSON"), graph.node("Yoga", identity_id=f"{who}-2"),
              graph.node("Tango", note="acme/zoexquill")]
    await copy.prepare(graph)
    await copy.keep(graph, "acme", "1", "knowledge_nodes", dict.fromkeys(graph.nodes, True))
    names = await run(BLOCKS[4], {})
    graph.before += [("LOCK TABLE", LockNotAvailable())] * 3
    assert (await names["forget"](graph, "acme", who, "Zoé Quill", LinesTrail(), copy)).state == "busy"
    waiting = set(names.get("open_requests", ()))
    assert own in graph.nodes
    erased = await names["forget"](graph, "acme", who, "Zoé Quill", LinesTrail(), copy)
    assert (erased.state, erased.nodes, erased.copies) == ("complete", 2, 3)
    assert graph.nodes == [quoting, *others] and stamped not in graph.nodes
    assert [i for _, i, _ in graph.copied()] == others
    assert waiting == {("acme", who)} and names["open_requests"] == set()


async def test_an_id_pasted_with_a_space_erases_the_same_person_on_the_page():
    graph, copy, who = Graph(), UndoRows("graph_copy"), "acme/zoe.quill"
    await copy.prepare(graph)
    ids = [graph.node("Chess", identity_id=f"room~{who}"), graph.node("Judo", identity_id=who)]
    await copy.keep(graph, "acme", "1", "knowledge_nodes", dict.fromkeys(ids, True))
    out = await (await run(BLOCKS[4], {}))["forget"](graph, "acme", f"{who} ", "", LinesTrail(), copy)
    assert out == Erasure("complete", nodes=2, copies=2) and graph.nodes == [] and graph.copied() == []


async def test_a_short_id_of_the_page_is_not_looked_for_inside_a_text():
    graph, copy = Graph(), UndoRows("graph_copy")
    await copy.prepare(graph)
    ids = [graph.node("Chess", note="ada likes it"), graph.node("Judo", identity_id="room~ada")]
    await copy.keep(graph, "acme", "1", "knowledge_nodes", dict.fromkeys(ids, True))
    out = await (await run(BLOCKS[4], {}))["forget"](graph, "acme", "ada", "", LinesTrail(), copy)
    assert out == Erasure("complete") and graph.nodes == ids and len(graph.copied()) == 2


def rows_of_the_table(header):
    """The words in the first column of the table that begins so."""
    table = PAGE.partition(header)[2].partition("\n\n")[0]
    return [word for line in table.splitlines()[2:] for word in re.findall(r"`(\w+)`", line.split("|")[1])]


def test_the_page_says_every_reason_of_a_refusal_and_every_answer_of_an_erasure():
    assert sorted(rows_of_the_table("| `reason` |")) == sorted(REFUSALS)
    assert sorted(rows_of_the_table("| `state` |")) == sorted(STATES)
