"""A closed vocabulary of relations, and the seam that applies it to a Tier-2 extraction.

The model names relations freely. What a host needs is a short list: free names translated, the
two directions of one relation stored as one, ends whose types cannot carry the relation refused,
and everything else left out. With nothing passed, not one byte of the prompt and not one write
may change.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from cogno_engram import (EdgeDecision, RelationType, RelationVocabulary, format_graph_context,
                          rendered_attributes)
from cogno_engram.adapters.in_memory import InMemoryGraph, InMemoryStore
from cogno_engram.hypnos import DEFAULT_RELATION_SYSTEM, periodic_consolidate
from cogno_engram.lexical import edge_text
from cogno_engram.relations import (UNKNOWN_RELATION, UNTYPED_END, WRONG_TYPES, relation_key)
from cogno_engram.types import AUDIENCE_STAFF, EDGE_ACCEPTED, EDGE_PROPOSED, GraphEdge, TurnRecord

SCOPE = "acme/jose"
#: The two prompts of ``_run``'s pass, as the version before the option rendered them.
DIGEST = "ff11b7e2e290aebdb587a0b198e34c57bcc198f1ebd0eb5b9aeb2cbcebd2d3af"

VOCABULARY = RelationVocabulary(
    [RelationType("WORKS_AT", {"PERSON"}, {"ORG", "PLACE"}),
     RelationType("HAS_ROLE", {"PERSON"}, {"CONCEPT"}),
     RelationType("STUDIES", {"PERSON"}, {"CONCEPT"}),
     RelationType("STUDIES_AT", {"PERSON"}, {"ORG", "PLACE"})],
    aliases={"WORKS_FOR": "WORKS_AT", "IS": "HAS_ROLE", "ATTENDS": ("STUDIES", "STUDIES_AT"),
             "STUDIES": "STUDIES_AT"},
    inverted={"EMPLOYS": "WORKS_AT"})


class _Backend:
    """Answers the memory pass with nothing and the relation pass with ``answer``."""

    def __init__(self, nodes: list, edges: list) -> None:
        self.answer = json.dumps({
            "nodes": [{"label": n, "type": t} for n, t in nodes],
            "edges": [{"source": s, "relation": r, "target": t, "confidence": 0.7}
                      for s, r, t in edges]})
        self.calls: "list[tuple[str, str]]" = []

    async def generate(self, system: str, prompt: str):
        self.calls.append((system, prompt))
        return ("{}" if len(self.calls) == 1 else self.answer), 1, 1


async def _run(nodes, edges, **kw):
    store, kg, backend = InMemoryStore(), InMemoryGraph(), _Backend(nodes, edges)
    await store.save_turn(TurnRecord("s1", SCOPE, 1, "eu trabalho na Acme", "que bom",
                                     voiced_by="TUTOR"))
    await periodic_consolidate(store, backend, scope=SCOPE, session_id="s1", kg=kg, **kw)
    seen = await kg.walk(SCOPE, nodes[0][0] if nodes else "-", audience=AUDIENCE_STAFF)
    return backend, kg, seen


def _facts(edges):
    return sorted((e.source, e.relation, e.target) for e in edges)


# ── the vocabulary alone ─────────────────────────────────────────────────────

@pytest.mark.parametrize("source, name, target, expected", [
    ("PERSON", "WORKS_AT", "ORG", ("WORKS_AT", False, "")),
    ("PERSON", "works at", "ORG", ("WORKS_AT", False, "")),
    ("PERSON", "WORKS_FOR", "ORG", ("WORKS_AT", False, "")),
    ("ORG", "EMPLOYS", "PERSON", ("WORKS_AT", True, "")),
    ("PERSON", "ATTENDS", "CONCEPT", ("STUDIES", False, "")),
    ("PERSON", "ATTENDS", "ORG", ("STUDIES_AT", False, "")),
    ("PERSON", "STUDIES", "ORG", ("STUDIES_AT", False, "")),       # a listed name, translated
    ("PERSON", "IS", "PERSON", ("", False, WRONG_TYPES)),
    ("PERSON", "EMPLOYS", "ORG", ("", False, WRONG_TYPES)),
    ("PERSON", "RELATED_TO", "ORG", ("", False, UNKNOWN_RELATION)),
    ("PERSON", "WORKS_AT", "", ("", False, UNTYPED_END)),
])
def test_where_a_free_name_lands(source, name, target, expected):
    found = VOCABULARY.resolve(source, name, target)
    assert (found.relation, found.swapped, found.reason) == expected


def test_a_fallback_takes_what_fits_nowhere_only_between_its_own_types():
    vocabulary = RelationVocabulary(
        [RelationType("WORKS_AT", {"PERSON"}, {"ORG"}),
         RelationType("ABOUT", {"ORG"}, {"CONCEPT"})], fallback="ABOUT")
    assert vocabulary.resolve("ORG", "WHATEVER", "CONCEPT").relation == "ABOUT"
    assert vocabulary.resolve("PERSON", "WHATEVER", "CONCEPT").reason == UNKNOWN_RELATION


def test_a_table_that_names_a_relation_outside_the_list_is_refused_when_built():
    types = [RelationType("WORKS_AT", {"PERSON"}, {"ORG"})]
    for bad in ({"aliases": {"X": "NOPE"}}, {"inverted": {"X": "NOPE"}}, {"fallback": "NOPE"}):
        with pytest.raises(ValueError):
            RelationVocabulary(types, **bad)
    with pytest.raises(ValueError):
        RelationVocabulary(types + [RelationType("works at", {"ORG"}, {"ORG"})])


def test_the_key_folds_case_accents_and_separators():
    assert relation_key("  É-aluno de ") == "E_ALUNO_DE"


# ── through the pass ─────────────────────────────────────────────────────────

async def test_the_vocabulary_as_the_rule_of_a_pass():
    nodes = [("Ana", "PERSON"), ("Acme", "ORG"), ("Bento", "PERSON"), ("Lua", "CONCEPT")]
    _, kg, seen = await _run(nodes, [("Acme", "EMPLOYS", "Ana"), ("Ana", "IS", "Bento"),
                                     ("Ana", "LIKES_TO_SEE", "Lua")], edge_rule=VOCABULARY)
    assert _facts(seen) == [("Ana", "WORKS_AT", "Acme")]
    # A node is written only when a surviving relation touches it.
    assert await kg.count_nodes(SCOPE, audience=AUDIENCE_STAFF) == 2


async def test_a_rule_decides_status_confidence_and_attributes_and_reads_the_turns():
    heard = []

    def rule(edge):
        heard.append((edge.source_type, edge.target_type, edge.confidence,
                      [t.voiced_by for t in edge.turns], edge.declared))
        return EdgeDecision(edge.source, edge.target, edge.relation, status=EDGE_ACCEPTED,
                            confidence=0.3, attributes={"_turn": 1})

    _, _, seen = await _run([("Ana", "PERSON"), ("Acme", "ORG")], [("Ana", "WORKS_AT", "Acme")],
                            edge_rule=rule, propose_relations=True)
    assert heard == [("PERSON", "ORG", 0.7, ["TUTOR"], (("Ana", "PERSON"), ("Acme", "ORG")))]
    (edge,) = seen
    assert (edge.confidence, edge.status, edge.attributes) == (0.3, EDGE_ACCEPTED, {"_turn": 1})


async def test_the_review_predicate_is_asked_about_the_decided_relation():
    asked = []

    def hold(source, target, relation):
        asked.append((source, target, relation))
        return True

    _, kg, _ = await _run([("Ana", "PERSON"), ("Acme", "ORG")], [("Acme", "EMPLOYS", "Ana")],
                          edge_rule=VOCABULARY, propose_relations=hold)
    assert asked == [("Ana", "Acme", "WORKS_AT")]
    assert [e.status for e in await kg.pending_edges(SCOPE, audience=AUDIENCE_STAFF)] == [EDGE_PROPOSED]


async def test_a_rule_that_breaks_or_answers_something_else_writes_nothing(caplog):
    nodes, edges = [("Ana", "PERSON"), ("Acme", "ORG")], [("Ana", "WORKS_AT", "Acme")]

    def broken(edge):
        raise RuntimeError(edge.source)

    for rule in (broken, lambda edge: True):
        _, kg, seen = await _run(nodes, edges, edge_rule=rule)
        assert seen == [] and await kg.count_nodes(SCOPE, audience=AUDIENCE_STAFF) == 0
    assert "event=edge_rule_failed" in caplog.text and "Ana" not in caplog.text


# ── nothing passed ───────────────────────────────────────────────────────────

async def test_with_nothing_passed_the_prompt_and_the_writes_are_the_same():
    nodes, edges = [("Ana", "PERSON"), ("Solta", "CONCEPT")], [("Ana", "whatever", "Rex")]
    plain, kg, seen = await _run(nodes, edges)
    assert plain.calls[1][0] == DEFAULT_RELATION_SYSTEM
    # Taken on the version before the option existed.
    assert hashlib.sha256(json.dumps(plain.calls, ensure_ascii=False).encode()).hexdigest() == DIGEST
    assert _facts(seen) == [("Ana", "whatever", "Rex")]
    assert await kg.count_nodes(SCOPE, audience=AUDIENCE_STAFF) == 3         # the unlinked one too
    ruled, _, _ = await _run(nodes, edges, edge_rule=VOCABULARY)
    assert ruled.calls == plain.calls                                 # a rule is not a prompt


async def test_the_goal_is_appended_verbatim_to_the_system_prompt_only():
    goal = 'Learn {who} teaches what: {"a": 1}'
    plain, _, _ = await _run([], [])
    aimed, _, _ = await _run([], [], relation_goal=f"  {goal}\n")
    assert aimed.calls[1] == (f"{DEFAULT_RELATION_SYSTEM}\n\n{goal}", plain.calls[1][1])
    assert aimed.calls[0] == plain.calls[0]
    blank, _, _ = await _run([], [], relation_goal=" \n")
    assert blank.calls == plain.calls


# ── provenance is never text ─────────────────────────────────────────────────

def test_a_key_that_begins_with_an_underscore_is_never_rendered():
    clean = GraphEdge(SCOPE, "Ana", "Bento", "TEACHES", attributes={"note": "sábado"})
    marked = GraphEdge(SCOPE, "Ana", "Bento", "TEACHES",
                       attributes={"note": "sábado", "_by_TUTOR": {"turn": 12}})
    only = GraphEdge(SCOPE, "Ana", "Bento", "TEACHES", attributes={"_rule": 1})
    bare = GraphEdge(SCOPE, "Ana", "Bento", "TEACHES")
    for render in (edge_text, lambda e: format_graph_context([e])):
        assert render(marked) == render(clean) and "sábado" in render(clean)
        assert render(only) == render(bare)
    assert rendered_attributes(None) == {}
