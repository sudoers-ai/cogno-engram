"""``graph_cited``: which stored nodes a message names, and the order their relations are read in."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram import (
    AUDIENCE_STAFF, AUDIENCE_TENANT, GraphEdge, GraphNode, InMemoryGraph, audience_for)
from cogno_engram import graph_cited
from cogno_engram.graph_cited import MAX_WALKS, cited_labels, in_reading_order, named_in

T = "acme"
DAY0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
NODES = [GraphNode(T, "Rua das Flores", "PLACE"), GraphNode(T, "Ana", "PERSON"),
         GraphNode(T, "Ana Prado", "PERSON"), GraphNode(T, "Horta Viva", "ORG"),
         GraphNode(T, "troca", "CONCEPT"), GraphNode(T, "cliente", "CONCEPT"),
         GraphNode(T, "50", "CONCEPT"), GraphNode(T, "a", "CONCEPT"), GraphNode(T, "", "CONCEPT")]


def _edge(source, relation, target, *, day=0, id=None):
    return GraphEdge(T, source, target, relation, created_at=DAY0 + timedelta(days=day), id=id)


@pytest.mark.parametrize("text", ["bom dia, tudo bem?", "o cliente chegou", "me fala da Prado",
                                  "a semana", "50", "", None])
def test_a_message_that_names_nothing_known_names_nothing(text):
    assert named_in(text, NODES) == []


@pytest.mark.parametrize("text", ["quem é a Ana?", "quem é a ANÁ", "ana"])
def test_a_label_is_named_whatever_the_case_the_accent_and_the_punctuation(text):
    assert named_in(text, NODES) == ["Ana"]


def test_the_longest_label_wins_every_time_it_is_written():
    assert named_in("Ana Prado chegou; a Ana Prado está aqui", NODES) == ["Ana Prado"]
    assert named_in("Ana Prado chegou com a Ana", NODES) == ["Ana Prado", "Ana"]


def test_people_and_things_come_before_concepts_then_the_order_of_the_message():
    assert named_in("troca da Horta Viva com a Ana", NODES) == ["Horta Viva", "Ana", "troca"]


def test_a_label_stored_under_two_types_is_read_as_the_more_telling_one():
    twice = [GraphNode(T, "Ana", "CONCEPT"), GraphNode(T, "Ana", "PERSON"), GraphNode(T, "troca", "EVENT")]
    assert named_in("troca com a Ana", twice) == ["Ana", "troca"]


def test_the_houses_own_names_take_their_words_and_give_no_label():
    assert named_in("Horta Viva, bom dia", NODES, house=("horta viva", "")) == []
    assert named_in("Horta Viva, quem é a Ana?", NODES, house=("Horta Viva",)) == ["Ana"]
    longer = [*NODES, GraphNode(T, "Horta Viva Sul", "ORG")]
    assert named_in("a Horta Viva Sul abre?", longer, house=("Horta Viva",)) == ["Horta Viva Sul"]


# ── over a store ─────────────────────────────────────────────────────────────────────────

async def _graph(*edges):
    kg = InMemoryGraph()
    for node in NODES[:6]:
        await kg.upsert_node(GraphNode(T, node.label, node.node_type))
    for source, relation, target, who in edges:
        await kg.upsert_edge(GraphEdge(T, source, target, relation, audience=who))
    return kg


async def test_a_name_past_the_first_page_of_nodes_is_found(monkeypatch):
    monkeypatch.setattr(graph_cited, "SCAN_PAGE", 2)
    kg = await _graph()
    first = await kg.scan_nodes(T, audience=AUDIENCE_STAFF, after_id=None, limit=2)
    assert "Horta Viva" not in {node.label for node in first}, "the first page already holds it"
    assert await cited_labels(kg, T, "a Horta Viva abre?", audience=AUDIENCE_STAFF) == ["Horta Viva"]


async def test_another_scope_and_what_another_contact_alone_may_see_are_never_named():
    kg = await _graph(("Ana", "WORKS_AT", "Horta Viva", AUDIENCE_TENANT),
                      ("Ana", "SPOUSE_OF", "Bruno", audience_for("u2")))
    await kg.upsert_node(GraphNode("other", "Zilda", "PERSON"))
    text = "Ana, Bruno e Zilda"
    assert await cited_labels(kg, T, text, audience=AUDIENCE_STAFF) == ["Ana", "Bruno"]
    assert await cited_labels(kg, T, text, audience=audience_for("u1")) == ["Ana"]
    assert await cited_labels(kg, T, "Ana, bom dia", audience=AUDIENCE_STAFF, house=("Ana",)) == []


async def test_a_message_with_no_word_reads_no_store_and_the_answer_is_bounded():
    class Refuses:
        async def scan_nodes(self, *args, **kwargs):
            raise AssertionError("asked the store for nothing")
    assert await cited_labels(Refuses(), T, " ?! ", audience=AUDIENCE_STAFF) == []
    kg = InMemoryGraph()
    many = [f"nome{n}" for n in range(MAX_WALKS + 3)]
    for label in many:
        await kg.upsert_node(GraphNode(T, label, "PERSON"))
    assert await cited_labels(kg, T, " ".join(many), audience=AUDIENCE_STAFF) == many[:MAX_WALKS]


# ── the order ────────────────────────────────────────────────────────────────────────────

def test_facts_come_first_the_newest_first_and_events_last():
    old, new = _edge("Ana", "WORKS_AT", "Horta Viva", day=1), _edge("Ana", "OWNS", "Rex", day=2)
    talked = _edge("Ana", "MENTIONED", "troca", day=9)
    assert in_reading_order([[old, talked, new]]) == [new, old, talked]


def test_two_named_nodes_take_turns_and_a_shared_relation_appears_once():
    ana = [_edge("Ana", "BOUGHT", f"item {n}", day=n) for n in range(3)]
    shared = _edge("Horta Viva", "HIRED", "Ana", day=9)
    assert in_reading_order([[*ana, shared], [shared, _edge("Horta Viva", "HAS", "salad")]]) == [
        shared, ana[2], _edge("Horta Viva", "HAS", "salad"), ana[1], ana[0]]


def test_an_edge_without_a_date_is_the_oldest_and_a_tie_is_broken_by_its_id():
    undated = GraphEdge(T, "Ana", "x", "KNOWS", created_at=None, id=99)
    one, two = _edge("Ana", "KNOWS", "y", id=1), _edge("Ana", "KNOWS", "z", id=2)
    assert in_reading_order([[undated, one, two]]) == [two, one, undated]
    assert in_reading_order([]) == in_reading_order([[], []]) == []
