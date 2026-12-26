"""``names.asked_and_left_out``: which of the names a sentence writes are ASKED for, and which it leaves out.

«How much did North support spend, without counting Finance 2?» writes two names and wants one. A
caller that takes whatever name was written answers about the one it was told to skip.

The sentences are Portuguese, Spanish and English, because the tables are words of the three. Every
name here is invented.
"""

from __future__ import annotations

import time
import unicodedata

import pytest

from cogno_engram import names
from cogno_engram.names import LEAVES_OUT, asked_and_left_out, names_written_in, written_span

NORTH, MONEY = "North support", "Finance 2"
BOTH = [NORTH, MONEY]


# ── left out, asked for, or neither ──────────────────────────────────────────────────────

@pytest.mark.parametrize("said", [
    "sem contar o {}", "exceto o {}", "menos o {}", "sem o grupo {}", "tirando o {}", "fora o {}", "não o {}",
    "desconsiderando o grupo {}", "em vez do {}", "a não ser o {}",
    "sin contar {}", "excepto el grupo {}", "excluyendo la sala {}", "salvo {}",
    "without {}", "except the {} group", "not counting the {} team", "instead of {}", "don't include {}",
])
def test_a_word_that_leaves_out_leaves_out_the_name_it_comes_before(said):
    left = said.format(MONEY)
    assert asked_and_left_out(f"North support, {left}?", BOTH) == ([NORTH], [MONEY])
    assert asked_and_left_out(f"how much in all, {left}?", BOTH) == ([], [MONEY])


@pytest.mark.parametrize("said, asked, left_out", [
    # joined to a name that is left out
    ("tudo menos o North support e o Finance 2", [], [NORTH, MONEY]),
    ("nem North support nem Finance 2", [], [NORTH, MONEY]),
    ("sin North support y Finance 2", [], [NORTH, MONEY]),
    ("without North support or Finance 2", [], [NORTH, MONEY]),
    # a word that asks for the second one
    ("não é o North support, é o Finance 2", [MONEY], [NORTH]),
    ("não quero o North support, quero o Finance 2", [MONEY], [NORTH]),
    ("not North support but Finance 2", [MONEY], [NORTH]),
    # a «not» or an «out» that closes over the name
    ("o North support não, o Finance 2", [MONEY], [NORTH]),
    ("North support not, Finance 2", [MONEY], [NORTH]),
    ("deixa o North support de fora", [], [NORTH]),
    ("o North support não entra", [], [NORTH]),
    # written twice, and left out once
    ("Finance 2, fora o Finance 2", [], [MONEY]),
    ("o Finance 2 e o North support, menos o Finance 2", [NORTH], [MONEY]),
    # a word of no table ends what was left out
    ("não inclua o grupo North support no custo do Finance 2", [MONEY], [NORTH]),
])
def test_a_name_left_out_is_told_from_the_one_asked_for(said, asked, left_out):
    assert asked_and_left_out(said, BOTH) == (asked, left_out)


@pytest.mark.parametrize("said", [
    "sem contar o North support, o Finance 2 gastou quanto?",
    "sin North support, Finance 2",
    "without North support, Finance 2 spent how much?",
    "without North support - Finance 2",
])
def test_after_a_pause_the_list_may_have_ended_and_the_name_is_in_neither_list(said):
    assert asked_and_left_out(said, BOTH) == ([], [NORTH])


@pytest.mark.parametrize("said", [
    "quanto gastou o North support?", "não, o North support", "não entendi o custo do North support",
    "dessa vez o North support", "o North support não gastou nada?", "e o North support, sem gráfico?",
    "comparar North support com Finance 2", "quanto gastou menos, o North support ou o Finance 2?",
    "no, North support", "¿cuánto gastó North support, sin gráfico?",
    "no, not a chart: North support", "compare North support with Finance 2", "", "good morning",
])
def test_a_sentence_that_leaves_nothing_out_asks_for_every_name_it_writes(said):
    assert asked_and_left_out(said, BOTH) == (names_written_in(said, BOTH), [])


@pytest.mark.parametrize("said", [
    "quem gastou menos no {}?", "menos na {}", "quem ficou de fora no {} este mês?", "quem ficou fora em {}?",
    "¿quién gastó menos en {}?", "who spent less in {}?",
])
def test_a_comparison_leaves_nothing_out(said):
    assert asked_and_left_out(said.format(MONEY), BOTH) == ([MONEY], [])


@pytest.mark.parametrize("said, out", [
    ("quanto gastou mais ou menos a {}?", False), ("mais ou menos {}", False), ("+ ou menos o grupo {}", False),
    ("gastou menos ou mais a {}?", False), ("pelo menos a {}", False), ("quero ver pelo menos o grupo {}", False),
    ("ao menos a {}", False), ("gastou 10 reais a menos a {}?", False), ("más o menos la {}", False),
    ("por lo menos la {}", False), ("al menos la {}", False),
    # no word of these leaves a name out
    ("no mínimo a {}", False), ("no máximo a {}", False), ("nada menos que a {}", False),
    ("at least the {} group", False), ("more or less the {}", False),
    # and these do leave it out
    ("menos a {}", True), ("todos menos a {}", True), ("tudo, menos o grupo {}", True), ("todo menos la {}", True),
    ("mais ou menos tudo, menos a {}", True), ("tudo o que for menos a {}", True), ("sem a {}", True),
    ("mais ou menos tudo sem a {}", True), ("exceto a {}", True), ("fora a {}", True),
    ("pelo menos tudo fora a {}", True),
])
def test_menos_that_says_how_much_leaves_nothing_out(said, out):
    assert asked_and_left_out(said.format(MONEY), BOTH) == (([], [MONEY]) if out else ([MONEY], []))


def test_both_lists_keep_the_order_of_the_names_and_a_longer_name_wins():
    said = "Finance 2 and North support, without the West team and the East team"
    assert asked_and_left_out(said, ["East", "West", NORTH, MONEY]) == ([NORTH, MONEY], ["East", "West"])
    assert asked_and_left_out("without North support", ["North", NORTH]) == ([], [NORTH])


def test_the_words_that_leave_out_are_public_and_folded():
    assert {"sem", "sin", "without"} <= LEAVES_OUT
    assert all(names.fold_name(w) == w for w in LEAVES_OUT)


# ── what people type ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, typed", [
    ("Estação Sul", "estacao sul"), ("Estação Sul", "ESTAÇÃO–SUL"), ("East-Side", "east side"),
    ("Estação Sul", unicodedata.normalize("NFD", "Estação Sul")), ("Finance 🚀 2", "finance 🚀 2"),
    ("Class B3.12", "«class.b3.12»"), ("O'Neil", "o'neil"), ("Z̷a̷l̷g̷o̷", "zalgo"),
])
def test_accents_marks_emoji_and_punctuation_do_not_hide_a_name(name, typed):
    assert asked_and_left_out(f"North support, sem {typed}!", [NORTH, name]) == ([NORTH], [name])
    assert asked_and_left_out(f"quero {typed}…", [NORTH, name]) == ([name], [])
    start, end = written_span(f"sem {typed}!", name)
    assert names.name_tokens(f"sem {typed}!"[start:end]) == names.name_tokens(name)


@pytest.mark.parametrize("nothing", [None, 0, 2, 2.5, b"without North support", [], {}, object()],
                         ids=["none", "zero", "int", "float", "bytes", "list", "dict", "object"])
def test_what_is_not_a_string_is_blank_and_nothing_raises(nothing):
    assert asked_and_left_out(nothing, BOTH) == ([], [])
    assert asked_and_left_out("without North support", nothing) == ([], [])
    assert asked_and_left_out("2, without North support", [nothing, "", " ", NORTH]) == ([], [NORTH])


@pytest.mark.parametrize("text, expected", [
    (" ,-_/().\n" * 2300, ([], [])),
    ("- " * 10000, ([], [])),
    ("North support " * 1500, ([NORTH], [])),
    ("without " * 2500 + NORTH, ([], [NORTH])),
    ("without " + "the " * 5000 + NORTH, ([], [NORTH])),
    ("without the North support and " * 700, ([], [NORTH])),
], ids=["separators", "dashes", "a name", "a word that leaves out", "a word between", "a list"])
def test_a_long_message_is_read_within_a_second(text, expected):
    assert len(text) >= 20000
    began = time.perf_counter()
    assert asked_and_left_out(text, BOTH) == expected
    assert time.perf_counter() - began < 1.0
