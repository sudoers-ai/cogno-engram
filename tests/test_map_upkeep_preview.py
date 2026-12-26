"""``map_upkeep.preview``: it counts what the personas' own rules would do, and changes nothing."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cogno_engram.map_upkeep import CleanupRules, LimitRules, Marks, Preview, UpkeepRefused, cleanup
from cogno_engram.map_upkeep.preview import NOT_SAID, OUT_OF_LIST, OUT_OF_PROFILE, WHY_NOT, WITHOUT_PROOF

from map_upkeep_support import NOW, SESSION, Book, Graph, parts, right

MARKS = Marks(prefix="_heard_by_", company="_everyone")
RULES = LimitRules(marks=MARKS, subject_types=("CONCEPT", "OBJECT"), stale_days=20)
SAID = {"session": SESSION(1), "audience": "identity:ada"}


def judge(edge, contact):
    """The caller's rule: the list, the proof, and then who heard it."""
    if edge.relation == "ODD":
        return (), OUT_OF_LIST
    if not edge.turns:
        return (), NOT_SAID
    if edge.source_type == edge.target_type == "PERSON" and "cousin" not in edge.turns[-1].user_input:
        return (), WITHOUT_PROOF
    heard = {turn.voiced_by for turn in edge.turns} - {""}
    return (heard, "") if heard else ((), OUT_OF_PROFILE)


async def count(graph, p=None, *, limits=None, rule=judge, **kw):
    limits = {"A": 1, "B": 1} if limits is None else limits
    out = await cleanup.simulate(graph, "acme", p or parts(), now=NOW.timestamp(),
                                 preview=Preview(rule, limits, RULES), **kw)
    return out["new_rules"]


def map_of(graph, *turns):
    for text, voice in turns or (("Chess and Judo", "A"),):
        graph.turn("acme/ada", SESSION(1), text, voiced_by=voice)
    ada = graph.node("Ada Quill", "PERSON")
    return ada, graph.node("Chess"), graph.node("Judo")


async def test_each_relation_is_counted_once_under_the_first_thing_that_stopped_it():
    graph = Graph()
    ada, chess, judo = map_of(graph, ("Chess and Judo", "A"), ("Ben Osei likes Yoga", ""), ("Ben Osei is here", "A"))
    ben, yoga, kiln = graph.node("Ben Osei", "PERSON"), graph.node("Yoga", "OBJECT"), graph.node("Kiln")
    graph.edge(ada, "LIKES", chess, **SAID), graph.edge(ada, "LIKES", judo, **SAID)            # A signs both
    graph.edge(ben, "LIKES", yoga, **SAID)                 # nobody that heard it learns it
    graph.edge(ada, "RELATED_TO", ben, **SAID)             # between two people, and nothing proves it
    graph.edge(ada, "ODD", kiln, **SAID)                   # not a relation of the list
    graph.edge(ada, "OWNS", kiln, **SAID)                  # nobody said it: the company's
    graph.edge(ada, "SOLD", kiln, session=SESSION(7))      # its conversation is not stored: the company's
    before = graph.everything()
    assert await count(graph) == {
        "relations_out_of_list": 1, "relations_out_of_profile": 1, "people_relations_without_proof": 1,
        "relations_of_a_persona": 2, "relations_of_the_company": 2, "subjects_over_limit": 0,
        "subjects_of_the_company": 1,
        "personas": [{"persona_id": "A", "subjects": 2, "limit": 1, "over_limit": 0},
                     {"persona_id": "B", "subjects": 0, "limit": 1, "over_limit": 0}]}
    assert graph.everything() == before


async def test_another_company_is_not_counted_and_its_people_are_not_named_to_the_rule():
    graph, seen = Graph(), []
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, **SAID)
    refused = graph.edge(ada, "PLAYS", chess, status="rejected")
    ben, tea = graph.node("Ben Osei", "PERSON", scope="globex"), graph.node("Tea", scope="globex")
    graph.edge(ben, "LIKES", tea, scope="globex", **{"_heard_by_A": 1})
    graph.edge(ben, "SELLS", tea, scope="globex")

    def rule(edge, contact):
        seen.append((edge.source, edge.relation, edge.declared))
        return judge(edge, contact)

    out = await count(graph, rule=rule)
    assert (out["relations_of_a_persona"], out["relations_of_the_company"], out["subjects_over_limit"]) == (1, 0, 0)
    assert seen == [("Ada Quill", "LIKES", [("Ada Quill", "PERSON")])] and refused in graph.edges


async def test_only_what_a_persona_already_signed_is_over_its_limit_tonight():
    graph = Graph()
    ada, chess, judo = map_of(graph)
    for subject in (chess, judo):
        graph.edge(ada, "LIKES", subject, _heard_by_B=1)
    out = await count(graph)
    assert out["subjects_over_limit"] == 1 and out["personas"][1] == {
        "persona_id": "B", "subjects": 2, "limit": 1, "over_limit": 1}


async def test_one_marked_right_is_asked_nothing_and_is_nobodys_excess():
    graph, p = Graph(), parts()
    ada, chess, judo = map_of(graph)
    signed, bare = graph.edge(ada, "ODD", chess, _heard_by_A=1), graph.edge(ada, "ODD", judo, **SAID)
    assert (await count(graph, p))["relations_out_of_list"] == 1
    for edge in (signed, bare):
        await right(graph, p.trail, edge)

    def never(edge, contact):
        raise AssertionError("it was asked")

    out = await count(graph, p, rule=never)
    assert (out["relations_of_a_persona"], out["relations_of_the_company"]) == (1, 1)
    assert out["personas"][0]["subjects"] == 0 and out["subjects_of_the_company"] == 1


async def test_a_subject_a_persona_also_has_is_not_the_companys():
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, _heard_by_A=1), graph.edge(ada, "SOLD", chess, _everyone=True, _heard_by_A=1)
    out = await count(graph)
    assert (out["relations_of_a_persona"], out["relations_of_the_company"], out["subjects_of_the_company"]) == (1, 1, 0)


async def test_the_judge_gets_the_turns_that_write_both_ends_and_who_was_speaking():
    graph, asked = Graph(), []
    ada, chess, judo = map_of(graph, ("Chess", "A"), ("Judo", "B"), ("Ada Quill plays Judo", "A"))
    ben = graph.node("Ben Osei", "PERSON")
    graph.edge(ada, "LIKES", judo, **SAID)

    def listen(edge, contact):
        asked.append((edge.source, edge.source_type, edge.relation, edge.target, edge.target_type, contact,
                      [(t.user_input, t.voiced_by, t.turn_n, t.session_id, t.scope) for t in edge.turns],
                      edge.declared))
        return (), NOT_SAID

    await count(graph, rule=listen)
    assert asked == [("Ada Quill", "PERSON", "LIKES", "Judo", "CONCEPT", "Ada Quill",
                      [("Judo", "B", 1, SESSION(1), "acme/ada"),
                       ("Ada Quill plays Judo", "A", 2, SESSION(1), "acme/ada")],
                      [("Ada Quill", "PERSON"), ("Ben Osei", "PERSON")])]
    assert chess and ben


async def test_over_two_conversations_the_furthest_it_got_is_the_reason():
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.turn("acme/ben", SESSION(1), "Chess")
    graph.edge(ada, "LIKES", chess, session=SESSION(1), audience="identity:ada")
    why = {"Ada Quill": NOT_SAID, "Ben Osei": NOT_SAID}
    column = {OUT_OF_PROFILE: "relations_out_of_profile", WITHOUT_PROOF: "people_relations_without_proof",
              OUT_OF_LIST: "relations_out_of_list", NOT_SAID: "relations_of_the_company"}
    for one, first in enumerate(WHY_NOT):
        for two, second in enumerate(WHY_NOT):
            why = {"Ada Quill": first, "Ben Osei": second}
            out = await count(graph, rule=lambda edge, contact: ((), why[contact]))
            assert out[column[WHY_NOT[min(one, two)]]] == 1, (first, second)
    out = await count(graph, rule=lambda edge, contact: (("B",), "") if contact == "Ben Osei" else ((), OUT_OF_LIST))
    assert out["relations_of_a_persona"] == 1


@pytest.mark.parametrize("answer", [((), ""), ((), "because"), ([], None)], ids=repr)
async def test_a_reason_that_is_not_of_the_list_is_a_refusal(answer):
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, **SAID)
    with pytest.raises(UpkeepRefused) as refused:
        await count(graph, rule=lambda edge, contact: answer)
    assert refused.value.reason == "unreadable"


async def test_it_counts_what_the_clean_up_would_leave():
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "AT", graph.node("14:30"), **SAID), graph.edge(ada, "LIKES", chess, **SAID)
    out = await count(graph)
    assert sum(v for k, v in out.items() if k.startswith(("relations_", "people_"))) == 1


@pytest.mark.parametrize("missing", ["directory", "scopes", "proof"])
async def test_with_no_way_to_judge_it_is_not_measured(missing):
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, **SAID)
    assert await count(graph, parts(**{missing: None})) is None


async def test_nothing_of_it_is_read_when_it_is_not_asked_for():
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, **SAID)
    out = await cleanup.simulate(graph, "acme", parts(), now=NOW.timestamp())
    assert "new_rules" not in out and not [s for s in graph.log if "voiced_by" in s]


async def test_the_messages_are_read_before_the_lock_and_a_page_at_a_time(monkeypatch):
    monkeypatch.setattr(cleanup, "PAGE", 2)
    graph = Graph()
    ada, chess, _ = map_of(graph, *[(f"message {n}", "B") for n in range(5)], ("Chess", "A"))
    graph.edge(ada, "LIKES", chess, **SAID)
    assert (await count(graph))["personas"][0]["subjects"] == 1
    lock = next(i for i, s in enumerate(graph.log) if s.startswith("LOCK TABLE"))
    pages = [i for i, s in enumerate(graph.log) if "voiced_by" in s]
    assert len(pages) == 4 and max(pages) < lock


async def test_a_limit_that_is_no_limit_is_refused():
    graph = Graph()
    map_of(graph)
    with pytest.raises(UpkeepRefused) as refused:
        await count(graph, limits={"A": 0})
    assert refused.value.reason == "bad_limit"


async def test_a_company_with_no_name_in_the_directory_is_still_counted():
    graph = Graph()
    ada, chess, _ = map_of(graph)
    graph.edge(ada, "LIKES", chess, **SAID)
    out = await count(graph, replace(parts(), directory=Book(), rules=CleanupRules(20, 15, 45, 4)))
    assert out["relations_of_the_company"] == 1            # nobody can say she is the speaker: not proved
