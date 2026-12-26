"""The examples of ``docs/MAP_UPKEEP.md`` run, over the graph in memory."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from cogno_engram.map_upkeep import UndoRows

from map_upkeep_support import SESSION, Graph, LinesTrail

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


async def test_the_three_steps_of_an_erasure_leave_nothing_of_the_person():
    graph, copy = Graph(), UndoRows("graph_copy")
    await copy.prepare(graph)
    ada, chess = graph.node("Ada Quill", "PERSON"), graph.node("Chess", identity_id="ada")
    edge = graph.edge(ada, "LIKES", chess, audience="identity:ada")
    await copy.keep(graph, "acme", "1", "knowledge_nodes", {ada: True, chess: True})
    await copy.keep(graph, "acme", "1", "knowledge_edges", {edge: True})
    names = await run(BLOCKS[4], {})
    await names["forget"](graph, "acme", "ada", "Ada Quill", LinesTrail(), copy)
    assert graph.nodes == [] == graph.edges and graph.copied() == []
