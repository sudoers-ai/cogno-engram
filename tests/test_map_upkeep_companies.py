"""``map_upkeep`` over ONE database with two companies in it: whatever is asked of one never reads, counts or changes
the other. The scope of the second begins as the first one's, so a filter that is not an equality shows too."""

from __future__ import annotations

from cogno_engram.map_upkeep import (PURGE, LimitRules, Marks, Preview, UndoRows, UpkeepRefused, cleanup, erase_contact,
                                     purge_listed, set_verdict, verdict)
from cogno_engram.map_upkeep.preview import NOT_SAID
from cogno_engram.map_upkeep.purge import list_audiences

from map_upkeep_support import COPY_TABLE, NOW, SESSION, Book, Graph, LinesTrail, parts, same_folded

MINE, THEIRS = "acme", "acme-2"
BOOK = Book({scope: {"ada": "Ada Quill", "ada-kay": "Kay Lunn"} for scope in (MINE, THEIRS)})
MARKS = Marks(prefix="_heard_by_", company="_everyone")
PREVIEW = Preview(lambda edge, contact: ({"A"}, "") if edge.turns else ((), NOT_SAID), {"A": 1},
                  LimitRules(marks=MARKS, subject_types=("CONCEPT", "OBJECT"), stale_days=20))


def company(graph, scope, session):
    """The same map for each: two people nobody said are friends, a time, a loop, and what one contact told."""
    def node(label, kind="CONCEPT", **kw):
        return graph.node(label, kind, scope=scope, **kw)

    def edge(source, relation, target, **kw):
        return graph.edge(source, relation, target, scope=scope, **kw)

    ada, ben, carla = node("Ada Quill", "PERSON", identity_id="ada"), node("Ben Osei", "PERSON"), node("Carla Moss", "PERSON")
    dora, chess, judo, kiln = node("Dora Vale"), node("Chess"), node("Judo"), node("Kiln", identity_id="ada")
    node("Lost Word", idle=40 if scope == MINE else 0)
    told = {"session": SESSION(session), "audience": "identity:ada"}
    first = edge(carla, "FRIEND_OF", ben, **told)
    edge(dora, "KNOWS", ben, **told), edge(ada, "LIKES", chess, **told), edge(chess, "NEAR", chess)
    edge(ada, "AT", node("14:30")), edge(kiln, "NEAR", judo, audience="identity:ada"), edge(judo, "NEAR", chess)
    graph.turn(f"{scope}/ada", SESSION(session), "good morning, I like Chess")
    graph.turn(f"{scope}/ada-kay", SESSION(session + 1), "Carla Moss and Ben Osei are friends")
    return first


def of(graph, scope):
    """Every row of one company, in the graph, the messages, the copy and the trail."""
    rows = {table: graph.db.execute(f"SELECT * FROM {table} WHERE scope = ? ORDER BY id", (scope,)).fetchall()
            for table in ("knowledge_nodes", "knowledge_edges")}
    rows["turns"] = graph.db.execute("SELECT * FROM turns WHERE scope LIKE ? ORDER BY id", (scope + "/%",)).fetchall()
    rows["copy"] = graph.db.execute(f"SELECT kind, gone, stored FROM {COPY_TABLE} WHERE scope = ? ORDER BY rowid",
                                    (scope,)).fetchall()
    rows["trail"] = graph.db.execute("SELECT action, target, detail FROM trail_lines WHERE scope = ? ORDER BY id",
                                     (scope,)).fetchall()
    return rows


async def upkeep(*, alone):
    """Everything there is to ask, asked of the first company: what each step answered, and its rows after it."""
    graph, trail, copy = Graph(), LinesTrail(), UndoRows(COPY_TABLE)
    p, clock, by = parts(trail, directory=BOOK), NOW.timestamp(), {"trail": trail, "actor": "kim"}
    await copy.prepare(graph)
    edge = company(graph, MINE, 1)
    if not alone:
        company(graph, THEIRS, 3)
        dora = graph.node("Dora Vale", "PERSON", scope=THEIRS)   # a person there, and a word here
        graph.edge(dora, "LIKES", graph.node("Tea", scope=THEIRS), scope=THEIRS, audience="identity:ada-kay")
    said = {}

    async def ask(step, waiting):
        before = None if alone else of(graph, THEIRS)
        try:
            answer = await waiting
        except UpkeepRefused as refusal:
            answer = refusal.reason
        said[step] = (answer, of(graph, MINE))
        assert alone or of(graph, THEIRS) == before, step

    await ask("simulate", cleanup.simulate(graph, MINE, p, now=clock, preview=PREVIEW))
    await ask("apply", cleanup.apply(graph, MINE, said["simulate"][0]["code"], p, now=clock, actor="kim"))
    if not alone:                                                # the other one is cleaned later than this one
        code = (await cleanup.simulate(graph, THEIRS, p, now=clock))["code"]
        assert (await cleanup.apply(graph, THEIRS, code, p, now=clock, actor="lee"))["value_nodes"] == 1
        assert of(graph, THEIRS)["copy"]
    await ask("undo", cleanup.undo(graph, MINE, p, actor="kim"))
    await ask("audiences", list_audiences(graph, MINE, "ada"))
    await ask("purge", purge_listed(graph, MINE, ["identity:ada"], prefix="ada", copy=copy, **by))
    await ask("undo the purge", cleanup.undo(graph, MINE, p, actor="kim", family=PURGE))
    await ask("find", verdict.find(graph, MINE, "Ada Quill", limit=50, search_name=same_folded))
    await ask("verdict", set_verdict(graph, MINE, edge, False, **by))
    theirs = 10 ** 6 if alone else graph.ids("knowledge_edges", THEIRS)[-1]
    await ask("verdict on theirs", set_verdict(graph, MINE, theirs, False, **by))
    await ask("purge again", purge_listed(graph, MINE, ["identity:ada"], prefix="ada", copy=copy, **by))
    await ask("erase", erase_contact(graph, MINE, ["ada"], name="Ada Quill", copy=copy, **by))
    return said


async def test_a_company_gets_the_same_answers_and_keeps_the_same_rows_with_another_one_beside_it():
    alone, beside = await upkeep(alone=True), await upkeep(alone=False)
    for step in alone:
        assert beside[step] == alone[step], step
    shown, rows = alone["simulate"]
    assert (shown["people_edges"], shown["unsaid_edges"], shown["value_nodes"], shown["loose_nodes"]) == (1, 1, 1, 1)
    assert shown["new_rules"]["relations_of_a_persona"] == 1
    assert alone["undo"][0] == {"nodes": 2, "edges": 3, "not_restored": 0}
    assert alone["undo"][1]["knowledge_edges"] == rows["knowledge_edges"]
    assert alone["audiences"][0] == [("identity:ada", 4)] and alone["purge"][0].deleted == 4
    assert alone["verdict on theirs"][0] == "edge_missing" and alone["verdict"][0]["changed"] is True
    assert alone["erase"][0].complete and alone["erase"][0].copies == 4
