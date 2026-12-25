"""``graph_durability``: what is worth an edge, what is worth a node, and for whom.

The core holds in any domain; what is perishable in ONE domain is a veto the caller registers. The
two vetoes here are invented, in the shape a caller writes them.
"""

from __future__ import annotations

import pytest

from cogno_engram.graph_durability import (
    DATETIME_RE, is_core_perishable, is_event_relation, is_non_entity, is_value_label,
    make_edge_filter, make_ingestion_edge_filter)

VETOES = {
    "calendar": lambda source, target, relation: "APPOINTMENT" in relation,
    "ledger": lambda source, target, relation: relation == "PAID" or target == "balance",
}


# ── the core ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("edge", [
    ("A", "B", "HAS_STATUS"), ("A", "B", "is_pending"), ("A", "B", "WAS_CONFIRMED"),
    ("A", "B", "CANCELLED"), ("A", "B", "REMINDED_OF"),                              # a state
    ("Rui", "16 de julho", "SOMETHING"), ("09:00", "Rui", "SOMETHING"), ("Rui", "16h", "X"),
    ("Rui", "2026-12-14", "X"), ("Rui", "14/12", "X"),                               # a date or an hour
    ("User", "help", "ASKS"), ("Rui", "Agenda", "HAS"),                              # a generic word
])
def test_the_core_refuses_a_state_a_date_and_a_generic_word_in_any_domain(edge):
    assert is_core_perishable(*edge)
    assert not make_edge_filter((), {})(*edge)


@pytest.mark.parametrize("edge", [("Rui", "Ana", "HAS_APPOINTMENT"), ("Ana", "invoice", "PAID"),
                                  ("Rui", "clinic", "WORKS_AT"), ("Rui", "Ana", None)])
def test_what_only_one_domain_calls_perishable_is_not_the_cores_to_say(edge):
    assert not is_core_perishable(*edge)


def test_a_generic_word_is_recognised_with_its_accent_its_case_and_its_spacing():
    """The list is written folded and a model writes the way a person does."""
    assert is_core_perishable("Ana", "USUÁRIO", "is_a")
    assert is_core_perishable("  Horário ", "Ana", "reserved")
    assert not is_core_perishable("Ana", "cardiologista", "is_a")


# ── the vetoes of a domain ───────────────────────────────────────────────────────────────

def test_a_module_brings_its_own_veto_and_not_its_neighbours():
    calendar, ledger = make_edge_filter(("calendar",), VETOES), make_edge_filter(("ledger",), VETOES)
    booking, payment = ("Rui", "Ana", "HAS_APPOINTMENT"), ("Ana", "invoice", "PAID")
    assert (calendar(*booking), calendar(*payment)) == (False, True)
    assert (ledger(*booking), ledger(*payment)) == (True, False)
    assert calendar("Rui", "clinic", "WORKS_AT") and ledger("Rui", "clinic", "WORKS_AT")
    assert not calendar("Rui", "16/07", "SOMETHING"), "the core still applies"


def test_the_union_of_every_module_refuses_what_any_of_them_refuses():
    keep = make_edge_filter(tuple(VETOES), VETOES)
    assert not keep("Rui", "Ana", "HAS_APPOINTMENT") and not keep("Ana", "invoice", "PAID")
    assert keep("Rui", "clinic", "WORKS_AT")


def test_a_module_with_no_veto_adds_nothing_and_the_registry_must_be_said():
    assert make_edge_filter(("catalog",), VETOES)("Rui", "Ana", "HAS_APPOINTMENT")
    with pytest.raises(TypeError):
        make_edge_filter(("calendar",))                      # a forgotten registry is loud
    with pytest.raises(TypeError):
        make_ingestion_edge_filter(("calendar",))


# ── a label that is a value ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", [
    "R$ 50", "R$1.234,56", "R$ 50 mil", "50 reais", "$50", "50 dollars",                # money
    "14/12", "14/12/2026", "2026-12-14", "14 de dezembro", "14 de Dezembro de 2026",
    "dia 14", "December 14", "December 14th, 2026",                                     # date
    "14h", "14h30", "às 14h", "14:30", "2 pm",                                          # hour
    "hoje", "Amanhã", "amanhã à tarde", "depois de amanhã", "segunda-feira", "sexta",
    "próxima terça", "semana que vem", "tomorrow", "next Monday",                       # day
    "2 horas", "15 min", "1h30min", "30 dias", "meia hora", "2 hours",                  # duration
])
def test_a_label_that_is_a_value_is_no_entity(label):
    assert is_value_label(label) and is_non_entity(label)


@pytest.mark.parametrize("label", [
    "cliente", "Reunião", "  REUNIÃO ", "meeting", "agendamento", "usuário", "problem", "Problema",
    "Informação", "dúvidas", "question", "pessoa", "Contatos"])
def test_a_bare_generic_word_is_no_entity_and_no_value_either(label):
    assert is_non_entity(label) and not is_value_label(label)


@pytest.mark.parametrize("label", [
    # only CONTAINS a date, an hour, a day or a generic word
    "Festival de Março", "Março Verde Ltda", "Bakery 24 Hours", "Escola 7 de Setembro",
    "Sexta-feira 13", "Cliente Oculto Ltda", "Reunião de pais", "Loja R$ 1,99",
    # people
    "Domingos", "Abril", "Belmira", "Dias Quintal", "June",
    # out of this rule's reach on purpose: a bare number, an e-mail, a link
    "50", "2026", "ana@example.com", "https://example.com/14/12", "", "cardiologista",
])
def test_a_label_that_only_contains_one_is_still_an_entity(label):
    assert not is_non_entity(label)


def test_a_date_is_found_inside_a_sentence_too():
    assert DATETIME_RE.search("booked on 14/12 at noon") and not DATETIME_RE.search("likes jazz")


# ── writing and reading are two rules ────────────────────────────────────────────────────

def test_the_write_filter_refuses_a_value_at_either_end_and_keeps_the_composite():
    keep = make_ingestion_edge_filter(("calendar",), VETOES)
    assert not keep("Ana", "R$ 50", "OWES")
    assert not keep("reunião", "Ana", "INVOLVES")
    assert not keep("Rui", "Ana", "HAS_APPOINTMENT")
    assert keep("Rui", "clinic", "WORKS_AT")


def test_the_read_filter_does_not_learn_the_words_only_a_write_refuses():
    """An edge stored before the write rule existed keeps rendering."""
    keep = make_edge_filter(tuple(VETOES), VETOES)
    for end in ("cliente", "reunião", "problem", "pessoa", "R$ 50", "amanhã", "2 horas"):
        assert keep("Ana", end, "KNOWS"), end


@pytest.mark.parametrize("relation, event", [
    ("MENTIONED", True), ("WAS_NOTIFIED_BY", True), ("avisou", True), ("asked about", True),
    ("HAS_TASK", False), ("WORKS_AT", False), ("OWNS", False), ("", False), (None, False)])
def test_what_happened_in_a_conversation_is_told_from_a_fact(relation, event):
    assert is_event_relation(relation) is event
