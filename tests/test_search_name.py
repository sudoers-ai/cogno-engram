"""``names.search_name``: one answer to «who is this, out of these entries», for every door.

Every name here is invented. The answers a door must give are in
``cogno_engram.testing.name_cases``; this file proves the corpus bites, and what the corpus cannot
say one case at a time: that a look-alike is never chosen, that no two people become one, what a
lookup costs and what its record holds.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import itertools
import json
import logging
import math
import pickle
import random
import unicodedata
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest

from cogno_engram import names
from cogno_engram.names import (
    CLOSE_NAME_MIN, LOWEST_CUT, MAX_NAME_WORDS, MAX_NEAR_WORK, MAX_SAID_WORDS, MIN_NEAR_LETTERS,
    MIN_NEAR_WORD, NEAR_TIERS, NOT_FOUND, SURE_TIERS, Ambiguous, Candidate, Chosen, Entry, Kind,
    NameSearch, Option, Policy, Sibling, close_matches, name_tokens, one_letter_apart, resolve,
    same_sound, search_name, sound_key, token_ratio)
from cogno_engram.testing.name_cases import (
    ALL_CASES, CASE_KINDS, CASE_POLICY, CASE_TITLES, LABEL_CASES, LABEL_POLICY, failures)
from cogno_engram.write_loss import scope_digest

#: Everything a policy can loosen, loosened: what must not happen here happens nowhere.
LOOSEST = Policy(part="sure", contained="sure", written="ask", cut=LOWEST_CUT, one_letter=True,
                 people=True, same_sound=True, titles=CASE_TITLES, max_options=99)
#: And for things that are not people, where the name the asker wrote may be taken too.
LOOSEST_LABELS = dataclasses.replace(LOOSEST, written="sure", people=False, same_sound=False, titles=())


def chosen(found: NameSearch) -> tuple:
    return dataclasses.astuple(found.chosen)


def ids(found: NameSearch) -> "list[str]":
    return [o.id for o in found.options]


def policies():
    """Every eleventh of the 432 combinations. Eleven divides none of the sizes, so each pair of values
    of two switches is among them."""
    combinations = itertools.product(
        ("no", "ask", "sure"), ("no", "ask", "sure"), ("no", "ask", "sure"),
        (None, 0.75, 0.8, CLOSE_NAME_MIN), (False, True), (False, True))
    for at, (part, contained, written, cut, letter, sound) in enumerate(
            itertools.islice(combinations, 0, None, 11)):
        people = written != "sure"
        yield Policy(part=part, contained=contained, written=written, cut=cut, one_letter=letter,
                     people=people, same_sound=sound and people, titles=CASE_TITLES if people else (),
                     max_options=3,
                     kind_words=CASE_KINDS if at % 2 else (), siblings=at % 4 < 2)


# ── the corpus ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("case", ALL_CASES, ids=[c.name.replace(" ", "-") for c in ALL_CASES])
def test_a_typing_of_the_corpus_is_what_it_is(case):
    for policy in (CASE_POLICY, LABEL_POLICY):
        assert failures(partial(search_name, policy=policy), policy, [case]) == []


def test_a_door_differs_from_another_only_where_its_policy_does():
    for policy in policies():
        assert failures(partial(search_name, policy=policy), policy) == [], policy


def test_without_its_words_a_policy_is_asked_every_case_but_the_ones_that_type_them():
    for policy, asks in [(Policy(), lambda c: c.titled or c.kinded), (CASE_POLICY, lambda c: c.kinded),
                         (Policy(kind_words=CASE_KINDS), lambda c: c.titled)]:
        skipped = [c.name for c in ALL_CASES if c.expected(policy) is None]
        assert skipped == [c.name for c in ALL_CASES if asks(c)] != []
    assert failures(search_name, Policy()) == []


def test_the_corpus_lists_every_entry_whose_letters_come_near():
    """The scores are hand-written: none is wrong and none is missing, by the public metric."""
    assert len({c.name for c in ALL_CASES}) == len(ALL_CASES) >= 160 and len(LABEL_CASES) >= 60

    def compared(text):
        return ["".join(filter(str.isalnum, w)) for w in names._name_words(text)]
    for case in ALL_CASES:
        typed = compared(case.typed)
        while case.titled and typed and typed[0] in CASE_TITLES:
            typed.pop(0)
        if case.exact or case.coded or case.kinded or not typed or not case.typed.isascii() or case.typed == "da":
            continue
        scores = {e.id: max(token_ratio(typed, compared(n)) for n in e.names) for e in case.entries}
        near = {i: round(s, 3) for i, s in scores.items() if s >= LOWEST_CUT}
        assert set(near) - set(case.apart) == {n.id for n in case.near}, case.name
        assert set(case.apart) <= set(near) and not set(case.apart) & {n.id for n in case.near}
        assert all(near[n.id] == n.score for n in case.near), case.name


def test_a_door_that_names_no_policy_is_held_to_one_that_acts_on_the_whole_name_alone():
    assert (CASE_POLICY.part, CASE_POLICY.contained, CASE_POLICY.written) == ("ask", "ask", "ask")
    assert failures(partial(search_name, policy=CASE_POLICY)) == []
    for looser in ({"part": "sure"}, {"contained": "sure"}):
        door = partial(search_name, policy=dataclasses.replace(CASE_POLICY, **looser))
        assert any(line.endswith("answered sure, expected ask") for line in failures(door)), looser


def test_every_option_of_a_policy_is_the_strictest_one_until_it_is_asked_for():
    assert Policy() == Policy(part="no", contained="no", written="no", cut=None, one_letter=False, people=False,
                              same_sound=False, titles=frozenset(), kind_words=frozenset(), siblings=False,
                              max_options=5, door="", kind=None, record_ids=False)
    for typed, label in [("Lia Corbane", "Lia Noronte Corbane"), ("Lia Noronte Corbane", "Lia Corbane"),
                         ("Serina Dorvelo", "Serena Dorvelo"), ("Class 2", "Class 3")]:
        found = search_name(typed, [("p", label)], f"chame {label}")
        assert (found.outcome, found.options, found.siblings) == ("none", (), ())


def _answer(outcome, chosen=None, options=()):
    return SimpleNamespace(outcome=outcome, chosen=chosen, options=tuple(options))


def _picks_the_closest(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    return _answer("sure", found.options[0]) if len(found.options) == 1 else found


def _lists_everybody(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    if found.outcome != "none" or not entries:
        return found
    return _answer("ask", options=[Option(e.id, "", 0.0, "close") for e in entries])


def _offers_one_of_two(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    return _answer(found.outcome, found.chosen, found.options[:1])


def _offers_beside_the_answer(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    return _answer(found.outcome, found.chosen, found.options or [Option("p9", "", 1.0, "close")])


def _picks_the_other(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    return _answer("sure", SimpleNamespace(id="p9")) if found.chosen else found


def _offers_somebody_else(typed, entries, said=""):
    found = search_name(typed, entries, said, CASE_POLICY)
    return _answer(found.outcome, found.chosen, [SimpleNamespace(id="p9")] * len(found.options))


def _with_labels(label_of):
    def door(typed, entries, said=""):
        found = search_name(typed, entries, said, LABEL_POLICY)

        def dressed(one):
            return SimpleNamespace(id=one.id, label=label_of(one, typed))
        return SimpleNamespace(outcome=found.outcome, chosen=found.chosen and dressed(found.chosen),
                               options=[dressed(o) for o in found.options],
                               siblings=[dressed(s) for s in found.siblings])
    return door


def test_the_corpus_catches_a_door_that_shows_another_name_than_the_registered_one():
    assert failures(_with_labels(lambda one, typed: one.label), LABEL_POLICY) == []
    for label_of in (lambda one, typed: typed, lambda one, typed: one.id, lambda one, typed: "",
                     lambda one, typed: one.label.casefold()):
        wrong = failures(_with_labels(label_of), LABEL_POLICY)
        assert len(wrong) > 90 and all(line.endswith("shows a name that is not the registered one")
                                       for line in wrong)
        # each of the three places a name is shown in is read
        for outcome in ("sure", "ask", "none"):
            assert [c for c in ALL_CASES if f"{c.name}: shows a name that is not the registered one" in wrong
                    and c.expected(LABEL_POLICY)[0] == outcome], outcome
    no_label = _with_labels(lambda one, typed: one.label)

    def blind(typed, entries, said=""):
        found = no_label(typed, entries, said)
        for one in [*found.options, *([found.chosen] if found.chosen else [])]:
            del one.label
        return found
    assert failures(blind, LABEL_POLICY)


@pytest.mark.parametrize("door, says", [
    (_picks_the_closest, "answered sure, expected ask"),
    (_lists_everybody, "answered ask, expected none"),
    (_offers_one_of_two, "offered 1 of 2"),
    (_offers_beside_the_answer, "offered somebody with nothing to ask"),
    (_picks_the_other, "chose the wrong entry"),
    (_offers_somebody_else, "or the wrong ones"),
])
def test_the_corpus_catches_a_door_that_gets_it_wrong(door, says):
    assert any(says in line for line in failures(door))


# ── everything that has a name ────────────────────────────────────────────────────────────

def test_the_steps_about_people_need_people_and_change_nothing_for_other_labels():
    """``titles`` and ``same_sound`` do not build without ``people``. And a door that says ``people``
    where there are none answers every label of the corpus as one that does not."""
    for step in ({"titles": CASE_TITLES}, {"same_sound": True}):
        with pytest.raises(ValueError):
            Policy(**step)
    seen = set()
    for policy in policies():
        if policy.cut is None or not policy.one_letter:
            continue
        policy = dataclasses.replace(policy, written="no" if policy.written == "no" else "ask")
        with_steps = dataclasses.replace(policy, same_sound=True, people=True)
        without = dataclasses.replace(policy, same_sound=False, titles=frozenset(), people=False)
        for case in LABEL_CASES:
            one, other = (search_name(case.typed, case.entries, case.said, p) for p in (with_steps, without))
            assert (one.outcome, one.chosen, [(o.id, o.score) for o in one.options]) == \
                (other.outcome, other.chosen, [(o.id, o.score) for o in other.options]), case.name
            seen.add(one.outcome)
    assert seen == {"sure", "ask", "none"}


DIFFERENT = [
    ("Class 2", "Class 3"), ("Team A", "Team B"), ("Sales 2025", "Sales 2026"), ("Level 1", "Level 11"),
    ("Shampoo 300 ml", "Shampoo 500 ml"), ("Shampoo 300 ml", "Shampoo 300 mg"), ("Serum 30 g", "Serum 30 kg"),
    ("Student Handbook v2", "Student Handbook v3"), ("Handbook 1.2", "Handbook 1.3"),
    ("Night Course of Web Design - Team A", "Night Course of Web Design - Team B"),
    ("Night Course of Web Design 1", "Night Course of Web Design 2"), ("Data Track II", "Data Track III"),
    ("Data Track V", "Data Track X"), ("Chapter XVII", "Chapter XVIII"), ("Shirt XL", "Shirt XXL"),
    ("Room B3", "Room B4"), ("Room 3B", "Room 3C"),
    ("HR", "HQ"), ("CRM", "CRN"), ("C++", "C#"), ("C++", "C"), ("🚀", "🎉"), ("🚀", "🚀🚀"), ("!!!", "!!"),
    ("Команда 7", "Команда 8"), ("東京 1", "東京 2"), ("فريق 1", "فريق 2"),
    ("Turma A - Manhã", "Turma E - Manhã"),
    ("Chapter LVII", "Chapter LVIII"), ("Track MCMXC", "Track MCMXCI"), ("Track III", "Track IIII"),
    ("Aula Sessenta", "Aula Setenta"), ("Sala Dezesseis", "Sala Dezessete"), ("Turma Seis", "Turma Três"),
    ("Turma Seiscentos", "Turma Setecentos"), ("Class Seventy", "Class Seventeen"),
    ("Sixteenth Yard", "Sixtieth Yard"),
    ("Night Course of Web Design Sixty", "Night Course of Web Design Sixty Six"),
    ("Aula Vinte e Seis", "Aula Vinte e Sete"), ("Aula Veintiséis", "Aula Veintisiete"),
    ("Sétima Turma", "Sexta Turma"),
]


@pytest.mark.parametrize("one, other", DIFFERENT)
def test_two_things_a_mark_apart_are_two_things(one, other):
    """Neither is ever taken for the other, by any policy there is, nor offered in its place."""
    both = [("a", one), ("b", other)]
    for typed, mine, theirs in ((one, "a", other), (other, "b", one)):
        assert search_name(typed, both).chosen.id == mine
        assert search_name(typed, both, policy=LOOSEST).chosen.id == mine
        missing = search_name(typed, [("x", theirs)], policy=LOOSEST)
        assert missing.chosen is None
        assert not [o for o in missing.options if o.tier in NEAR_TIERS]


def test_a_number_that_changed_is_never_offered_wherever_it_is():
    rng, words = random.Random(11), ["sales", "yard", "design", "night", "course", "report", "support", "de"]
    asked = 0
    for _ in range(600):
        base = [rng.choice(words) for _ in range(rng.randint(1, 7))]
        at, marks = rng.randint(0, len(base)), rng.sample(["2", "3", "11", "2026", "1.5", "iv", "b", "k"], 2)
        typed, label = (" ".join([*base[:at], mark, *base[at:]]) for mark in marks)
        assert search_name(typed, [("p", label)], policy=LOOSEST).outcome == "none", (typed, label)
        slip = " ".join([*base[:at], marks[0], *base[at:]]).replace("sales", "salez")
        found = search_name(slip, [("p", label), ("q", typed)], policy=LOOSEST)
        assert ids(found) == ["q"] or found.chosen.id == "q"
        asked += found.outcome == "ask"
    assert asked > 40


def _roman(number):
    digits = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
              (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for value, letters in digits:
        while number >= value:
            number, out = number - value, out + letters
    return out


def test_no_number_in_letters_is_offered_for_another_one():
    loosest = dataclasses.replace(LOOSEST, max_options=9_999)
    assert len(set(names._SPELLED.values())) == len(names._SPELLED_ROWS.split(";")) == 47
    spelled = [(word, names._SPELLED[word]) for word in names._SPELLED_ROWS.replace(";", " ").split()]
    assert {names._SPELLED[form] for form in ("duas", "segundas", "seconds")} == {"dois"}
    assert len(spelled) > 150
    roman = [(_roman(n), str(n)) for n in sorted({*range(1, 400, 7), *range(40, 90)})]
    offered = 0
    for numbers in (spelled, roman):
        entries = [(f"{value}/{at}", f"Night Class {word}") for at, (word, value) in enumerate(numbers)]
        for at, (word, value) in enumerate(numbers):
            typed = f"Nigth Class {word}" if at % 3 else f"Night Classe {word}"
            found = search_name(typed, entries, policy=loosest)
            assert found.outcome == "ask" and {o.id.split("/")[0] for o in found.options} == {value}, typed
            offered += len(found.options)
            assert search_name(f"Night Class {word}", entries).chosen.id == entries[at][0]
    assert offered > 250                                    # «Nigth Class first» is asked about


def test_a_word_that_looks_like_a_number_is_still_a_word():
    for typed, label, outcome in [("Liv", "Livia Dorvelo", "ask"), ("Fruit Mixx", "Fruit Mix", "ask"),
                                  ("Mix", "Mix", "sure"), ("Liv Dorvelo", "Dorvelo Liv", "sure"),
                                  ("Jonaz D Fidral Dorvelo", "Jonas D M Fidral Dorvelo", "ask"),
                                  ("Seta", "Sete", "ask"), ("Uma Salla Norte", "Sala Norte", "none")]:
        assert search_name(typed, [("p", label)], policy=LOOSEST).outcome == outcome, typed
    kinds = Policy(kind_words={"group"})
    assert search_name("group Mix", [("p", "Mix"), ("q", "Group Night")], policy=kinds).chosen.id == "p"
    for typed in ("group seven", "group 7"):                # a group of that number, and there is none
        assert search_name(typed, [("p", "Seven"), ("q", "Group Two"), ("r", "7")], policy=kinds
                           ).outcome == "none"
    said = search_name("First Class", [("p", "Primeira Turma"), ("q", "Pintura")], "a primeira turma",
                       LOOSEST_LABELS)
    assert said.chosen.id == "p"
    assert search_name("Class Four", [("p", "Turma Três")], "a turma três", LOOSEST_LABELS).outcome == "none"


def test_more_than_a_label_is_asked_about_when_the_rest_is_a_number_or_a_letter():
    for typed, label, outcome in [("Night Class B", "Night Class", "ask"), ("Class 3 B", "Class 3", "ask"),
                                  ("Class 3 2026", "Class 3", "ask"), ("Night Class Seven", "Night Class", "ask"),
                                  ("Night Class LVII", "Night Class", "ask"),
                                  ("Night Class Online", "Night Class", "sure")]:
        found = search_name(typed, [("p", label)], policy=LOOSEST)
        assert found.outcome == outcome and {o.tier for o in found.options} <= {"contained"}, typed
    swapped = search_name("Room 3 4 Yard", [("p", "Room 4 3")], policy=Policy(contained="sure"))
    assert swapped.outcome == "none"
    longer = [("p", "Night Class"), ("q", "Night Class 3")]
    assert ids(search_name("Night Class 3 Online", longer, policy=LOOSEST)) == ["q", "p"]


def test_each_word_typed_is_like_a_word_of_the_label_and_not_only_the_average():
    policy = Policy(cut=CLOSE_NAME_MIN)
    long, near = "night course of web design for the first year", 0
    for word in ("summer", "winter", "indoor", "support"):
        for other in ("winter", "summer", "outdoor", "report", "wintre", "sumer", "indor", "suport"):
            like = token_ratio([word], [other])
            if word == other:
                continue
            found = search_name(f"{long} {word}", [("p", f"{long} {other}")], policy=policy)
            assert token_ratio([*long.split(), word], [*long.split(), other]) >= CLOSE_NAME_MIN
            assert ids(found) == (["p"] if like >= MIN_NEAR_WORD else []), (word, other, like)
            near += like >= MIN_NEAR_WORD
    assert near == 4
    # a joining word is not one of them, and one word typed alone has the cut and nothing else
    joined = search_name("the desing night yard", [("p", "Design Night Yard")], policy=Policy(cut=LOWEST_CUT))
    assert ids(joined) == ["p"]
    assert ids(search_name("Serola", [("p", "Serena")], policy=Policy(cut=LOWEST_CUT))) == []
    assert ids(search_name("Sirina", [("p", "Serina")], policy=Policy(cut=LOWEST_CUT))) == ["p"]
    assert ids(search_name("Mirela", [("p", "Mirna")], policy=Policy(cut=LOWEST_CUT))) == ["p"]    # 0.727


def test_two_labels_of_the_same_words_are_a_question_and_the_one_typed_comes_first():
    twins = [("a", "Sales - North"), ("b", "Sales/North"), ("c", "Night - Team A"), ("d", "Team A - Night"),
             ("e", "Staff (Day)"), ("f", "Staff Day"), ("g", "Launch"), ("h", "Launch 🚀"),
             ("i", "Launch 🎉"), ("j", "Dorvelo, Serena"), ("k", "Serena Dorvelo")]
    group = {id_: g for g in ("ab", "cd", "ef", "ghi", "jk") for id_ in g}
    for policy in (Policy(), LOOSEST):
        for id_, label in twins:
            for typed in (label, f"  {label.upper()} "):
                found = search_name(typed, twins, policy=policy)
                assert found.outcome == "ask" and ids(found) == [id_, *group[id_].replace(id_, "")], typed
        assert ids(search_name("north sales", twins, policy=policy)) == ["a", "b"]
        assert ids(search_name("Sales/North", [*twins, ("z", "sales/north ")], policy=policy)) == \
            ["b", "z", "a"]
    # the one that was typed is never among those a limit leaves out
    crowd = [(str(at), f"Sales{sep}North") for at, sep in enumerate((" ", "-", ", ", ".", "/"))]
    assert ids(search_name("sales/north", crowd, policy=Policy(max_options=2))) == ["4", "0"]


def test_the_same_name_with_a_title_and_without_is_a_question():
    both, titles = [("a", "Serena Dorvelo"), ("b", "Dra. Serena Dorvelo")], {"dra", "prof"}
    policy = Policy(people=True, titles=titles)
    for typed, first in [("Serena Dorvelo", "a"), ("dra serena dorvelo", "a"), ("Dra. Serena Dorvelo", "b"),
                         ("Prof. Serena Dorvelo", "a"), ("Dorvelo Serena", "a")]:
        for loose in (policy, LOOSEST):
            found = search_name(typed, both, policy=loose)
            assert found.outcome == "ask" and ids(found)[0] == first and set(ids(found)) == {"a", "b"}, typed
    for typed in ("Serena Dorvelo", "Dra. Serena Dorvelo"):
        for entry in both:                                  # one of them alone is who was named
            assert search_name(typed, [entry], policy=policy).chosen.id == entry[0]
    # a policy that was not given the title does not know that it is one
    assert search_name("Serena Dorvelo", both).chosen.id == "a"


def test_an_entry_with_no_id_is_found_and_never_chosen():
    assert search_name("Sales - North", [("", "Sales - North")]).outcome == "ask"
    assert search_name("\u200b", [("p", "\u200b"), ("q", "")], policy=LOOSEST).outcome == "none"


def test_another_emoji_than_the_label_has_is_asked_about():
    for typed, label, outcome in [
            ("Launch 🎉", "Launch 🚀", "ask"), ("Launch 🚀🎉", "Launch 🚀", "ask"), ("Launch", "Launch 🚀", "sure"),
            ("Launch 🚀", "Launch", "sure"), ("🚀 launch 🚀", "Launch 🚀", "sure"),
            ("*Launch* !!", "Launch ?", "sure")]:
        found = search_name(typed, [("p", label)])
        assert found.outcome == outcome, (typed, label)
    both = [Entry("p", ("Launch 🚀", "Launch 🎉"))]
    assert search_name("the launch 🎉", [Entry("p", ("Launch the 🚀", "Launch the 🎉"))]).chosen.id == "p"
    assert search_name("launch 🎈", both).outcome == "ask"


def test_a_zero_in_front_of_a_number_is_not_another_number():
    for one, other in [("Lesson 01", "Lesson 1"), ("Room 007", "Room 7"), ("Report 03/04", "Report 3/4"),
                       ("T04", "T4"), ("Floor 0", "Floor 00")]:
        assert search_name(one, [("p", other)]).chosen.id == "p"
        assert search_name(other, [("p", one)]).chosen.id == "p"
    for one, other in [("Lesson 10", "Lesson 1"), ("Lesson 100", "Lesson 10"), ("Room 1.05", "Room 1.5"),
                       ("Floor 0", "Floor 1")]:
        assert search_name(one, [("p", other)], policy=LOOSEST).outcome == "none"
    assert ids(search_name("lesson 001", [("p", "Lesson 01"), ("q", "Lesson 1")])) == ["p", "q"]


@pytest.mark.parametrize("typed", [
    "1ª turma", "1º turma", "1° turma", "1.ª turma", "1 ª turma", "1. º TURMA", "turma 1ª", "Turma 01ª",
    "1\ufe0f\u20e3ª turma", "1\u200bª turma", "１ª turma", "1ᵃ turma", "1ᵒ turma"])
def test_an_ordinal_is_its_number_and_never_the_letter_its_mark_looks_like(typed):
    both = [("a", "Turma 1"), ("b", "Turma 1A"), ("c", "Turma 1O"), ("d", "1º A"), ("e", "Turma 1 🚀")]
    for policy in (Policy(), LOOSEST):
        assert search_name(typed, both[:4], policy=policy).chosen.id == "a"
        assert search_name("turma 1", [("p", typed)], policy=policy).chosen.id == "p"
        assert search_name(typed, both[4:], policy=policy).chosen.id == "e"         # the mark is no emoji
        assert search_name(typed, both[1:3], policy=policy).chosen is None
        assert search_name(typed.replace("1", "2").replace("１", "2"), both, policy=policy).outcome == "none"


def test_an_ordinal_mark_is_one_only_after_a_number():
    for one, other in [("IIª Turma", "Turma II"), ("X.º Yard", "yard x"), ("LVIIIº Yard", "Yard LVIII"),
                       ("Lª Turma", "Turma L"), ("Mª Dorvelo", "Ma Dorvelo"), ("Sofiª", "Sofia"),
                       ("20 °C", "20C"), ("1º A", "1a"), ("Nº 7", "no 7"), ("Sala ª", "sala a"),
                       ("2ª e 3ª", "2 e 3")]:
        assert search_name(one, [("p", other)]).chosen.id == "p", one
    assert search_name("1ª", [("p", "1A")]).outcome == "none"


KINDS = dataclasses.replace(LABEL_POLICY, kind_words={"group", "team", "class"}, siblings=False)


@pytest.mark.parametrize("typed, labels, answer", [
    ("group Sales", ["Sales", "Support"], "Sales"), ("Sales group", ["Sales"], "Sales"),
    ("the group of the Sales", ["Sales"], "Sales"), ("sales of the group", ["Sales"], "Sales"),
    ("GROUP: Sales", ["Sales"], "Sales"),
    ("the group of the class Night", ["Class Night", "Night"], "Class Night"),
    ("Night Sales of group", ["Night", "Night Sales"], "Night Sales"),
    ("group class Night", ["Night"], "Night"), ("group A", ["A", "B"], "A"), ("the team B", ["B"], "B"),
    ("Study Group", ["Study Group", "Study"], "Study Group"),
    ("the study group", ["Study Group", "Study"], "Study Group"),
    ("A Night group", ["A Night", "Night"], "A Night"), ("a group Night", ["A Night", "Night"], "Night"),
    ("group", ["Group", "Sales"], "Group"), ("group 2", ["2", "3"], "2"),
    # the word is not at an end, or nothing else was typed
    ("Night group Yard", ["Night Yard"], ["Night Yard"]), ("group", ["Study Group"], []),
    ("the group", ["Group Sales"], []), ("team group", ["Study Group", "Sales"], []),
    # it may be the group, or short for a longer label
    ("group Study", ["Study", "Study Group of Finance"], ["Study", "Study Group of Finance"]),
    ("group Study", ["Study Group of Finance", "Sales"], ["Study Group of Finance"]),
    ("group Sales", ["Group Night", "Sales"], "Sales"),
    ("group Study", ["Study Group of Finance", "Study Hall"], ["Study Group of Finance"]),
    ("team class Night", ["Class Night Shift", "Night Desk"], ["Class Night Shift"]),
    # a number alone is asked about, unless some label uses that kind word
    ("group 2", ["Class 2 - SQL", "Class 3"], ["Class 2 - SQL"]), ("class 2", ["Room 2"], ["Room 2"]),
    ("class 4", ["Class 2", "Room 4"], []), ("class 4", ["Class 2", "4"], []),
    ("group Salez", ["Sales"], ["Sales"]), ("groop Sales", ["Group Sales"], ["Group Sales"]),
])
def test_the_word_that_says_what_is_named_is_not_part_of_the_name(typed, labels, answer):
    found = search_name(typed, [(label, label) for label in labels], policy=KINDS)
    if isinstance(answer, str):
        assert found.chosen.id == answer
    else:
        assert found.chosen is None and ids(found) == answer


@pytest.mark.parametrize("typed, label, outcome", [
    ("Dalmo", "Dalmo Fidral 2", "ask"), ("2", "Dalmo Fidral 2", "ask"), ("Serena", "Serena Dorvelo", "ask"),
    ("da Serena", "Serena da Dorvelo", "ask"), ("Dra. Serena", "Serena Dorvelo", "ask"),
    ("2 3", "Room 2 3 Yard", "ask"), ("Al Bo", "Al Bo Dorvelo", "ask"), ("a 2", "Room A 2", "ask"),
    ("Dalmo Fidral", "Dalmo Fidral 2", "ask"), ("Finance Team", "Finance Team A", "ask"),
    ("Minutes 03/04", "Minutes 03/04/2026", "ask"),
    ("Dalmo 2", "Dalmo Fidral 2", "sure"), ("Team A", "Finance Team A", "sure"),
    ("Lia Corbane", "Lia Noronte Corbane", "sure"), ("Class 3", "Class 3 SQL", "sure")])
def test_one_word_or_a_number_alone_is_never_enough_to_act(typed, label, outcome):
    found = search_name(typed, [("p", label), ("q", "Otília Bravudim")], policy=LOOSEST)
    assert found.outcome == outcome and (ids(found) == ["p"] or found.chosen.id == "p")
    beside = [Entry("p", (label,), frozenset({"morning"}))]        # what tells two apart is not a word of it
    assert search_name(f"{typed} morning", beside, policy=LOOSEST).outcome == outcome


@pytest.mark.parametrize("typed, one, other", [
    ("Night Premium + 2026", "Night Premium", "Night Premium+"),
    ("Night Premium + 2026", "Night Premium 2026 A", "Night Premium+ 2026 A")])
def test_a_sign_read_in_two_ways_is_a_question_on_every_rung(typed, one, other):
    """A part of a name, and a name inside a longer one, are read both ways too."""
    both = [("a", one), ("b", other)]
    assert sorted(ids(search_name(typed, both, policy=LOOSEST))) == ["a", "b"]
    for entry in both:
        assert ids(search_name(typed, [entry], policy=LOOSEST)) == [entry[0]]


@pytest.mark.parametrize("typed, label", [
    ("Dra. Serena Dorvelo", "Prof. Serena Lobrigo Dorvelo"), ("Dra. Serena Lobrigo Dorvelo", "Prof. Serena Dorvelo"),
    ("Lia Vuel Vuel", "Lia Noronte Vuel"), ("Lia Vuel Vuel Noronte", "Lia Vuel"),
    ("Lia Vuel Noronte", "Lia Vuel Vuel"), ("Serena + Dorvelo", "Serena Lobrigo Dorvelo"),
    ("Vovó Dorvelo", "Vovô Lobrigo Dorvelo"), ("Vovó Lobrigo Dorvelo", "Vovô Dorvelo")])
def test_what_contradicts_a_name_is_a_question_for_a_policy_that_acts_on_parts(typed, label):
    found = search_name(typed, [("p", label), ("q", "Otília Bravudim")], policy=LOOSEST)
    assert found.outcome == "ask" and ids(found) == ["p"]
    same = typed.replace("Dra.", "Prof.").replace("Vuel Vuel", "Vuel").replace("+ ", "").replace("Vovó", "Vovô")
    assert search_name(same, [("p", label.replace("Vuel Vuel", "Vuel"))], policy=LOOSEST).chosen.id == "p"


def test_a_sign_the_message_wrote_apart_is_read_both_ways():
    labels = [("a", "Plano Premium"), ("b", "Plano Premium+")]
    found = search_name("Golden Offer", labels, "quero o plano premium + agora", LOOSEST_LABELS)
    assert found.outcome == "ask" and sorted(ids(found)) == ["a", "b"]
    assert search_name("Golden Offer", labels, "quero o plano premium agora", LOOSEST_LABELS).chosen.id == "a"


def test_a_text_too_long_to_be_read_twice_is_chosen_only_as_it_is_registered():
    words = " ".join(["Yard"] * MAX_SAID_WORDS)
    for sign, outcome in [("- Night", "sure"), ("+ Night", "ask"), ("- 2", "ask")]:
        typed, label = f"{words} {sign}", f"{words} {sign}".replace(" ", "  ")
        assert search_name(typed.upper(), [("p", label)]).outcome == "sure"
        assert search_name(typed + " " + words, [("p", f"{words} {words} {sign}")]).outcome == outcome


def test_another_accent_in_the_message_is_a_question():
    for said, outcome in [("a cocada da vovó", "ask"), ("a cocada da vovô", "sure"), ("a cocada da vovo", "sure")]:
        found = search_name("Grandma Sweets", [("a", "Cocada da Vovô"), ("b", "Pintura")], said, LOOSEST_LABELS)
        assert found.outcome == outcome and found.record["tier"] == "written", said


def test_of_two_names_an_accent_apart_the_one_typed_comes_first():
    both = [("a", "Vovô"), ("b", "Vovó")]
    assert ids(search_name("vovó", both)) == ["b", "a"] and ids(search_name("vovô", both)) == ["a", "b"]
    assert ids(search_name("vovo", both)) == ["a", "b"]


def test_a_text_too_long_to_be_a_name_contains_none():
    typed = ["Serena", "Dorvelo", *["bla"] * (MAX_NAME_WORDS - 2)]
    entries = [("p", "Serena Dorvelo"), ("q", "Joana Talverne")]
    assert search_name(" ".join(typed), entries, policy=LOOSEST).chosen.tier == "contained"
    assert search_name(" ".join([*typed, "bla"]), entries, policy=LOOSEST).outcome == "none"


def test_a_kind_word_never_makes_a_part_enough_to_act():
    acts = dataclasses.replace(KINDS, part="sure")
    assert search_name("group Night Sales", [("p", "Night Sales Shift")], policy=acts).chosen.id == "p"
    for typed, label in [("group Night", "Night Shift"), ("class 2", "Room 2"), ("group HR", "HR Office"),
                         ("group HR IT", "HR IT Office"), ("group 2 3", "Room 2 3")]:
        assert ids(search_name(typed, [("p", label)], policy=acts)) == ["p"], typed
    rivals = [("p", "Study"), ("q", "Study Group of Finance")]
    assert ids(search_name("group study", rivals, policy=acts)) == ["p", "q"]
    # the longer label is what keeps it from acting, and is not shown by a policy without parts
    assert ids(search_name("group study", rivals, policy=Policy(kind_words={"group"}))) == ["p"]
    one = [Entry("p", ("Study", "Study Group of Finance"))]
    assert search_name("group study", one, policy=acts).chosen.id == "p"
    alone = dataclasses.replace(acts, kind_words={"group"})
    assert search_name("the group", [("p", "Study Group")], policy=alone).outcome == "none"
    # without the words in the policy nothing is dropped
    assert search_name("group Sales", [("p", "Sales")], policy=LABEL_POLICY).chosen.id == "p"
    assert search_name("group Sales", [("p", "Sales")], policy=CASE_POLICY).outcome == "none"
    assert Policy(kind_words=["Grupo", "CLASSE"]).kind_words == {"grupo", "classe"}
    assert search_name("group Sales", [("p", "Sales")], "", KINDS).record["words"] == 2


def test_the_neighbours_of_a_number_come_apart_and_never_as_options():
    entries = [("a", "Class 2"), ("b", "Class 3"), ("c", "Room 4"), ("d", "Class"),
               ("e", "Team of A"), ("f", "11")]
    policy = dataclasses.replace(LOOSEST, siblings=True, max_options=2)
    found = search_name("Class 4", entries, policy=policy)
    assert (found.outcome, found.chosen, found.options) == ("none", None, ())
    assert found.siblings == (Sibling("a", "Class 2"), Sibling("b", "Class 3"))
    assert found.record["siblings"] == 3 and found.record["found"] == 0
    strict = search_name("Class 4", entries, policy=Policy(siblings=True))
    assert [s.id for s in strict.siblings] == ["a", "b", "d"]
    assert [s.id for s in search_name("team B", entries, policy=policy).siblings] == ["e"]
    assert search_name("Class 4", entries, policy=LOOSEST).siblings == ()
    assert search_name("Class 4", entries, policy=LOOSEST).record["siblings"] == 0
    for typed in ("Class 2", "Clas 2", "Night", "12", "Classy 4", ""):      # found, asked, or no words shared
        answer = search_name(typed, entries, policy=policy)
        assert answer.siblings == () and answer.record["siblings"] == 0, typed
    assert "Class" not in repr(found) and repr(found.siblings[0]) == "Sibling()"
    assert not isinstance(found.siblings[0], (Option, Chosen))


def test_a_number_a_label_has_twice_is_a_part_of_it_and_never_the_other_way():
    parts = Policy(part="ask")
    assert ids(search_name("Report 8", [("p", "Report 8/8")], policy=parts)) == ["p"]
    assert ids(search_name("Report 8/8", [("p", "Report 8/8/2026")], policy=parts)) == ["p"]
    for typed, label in [("Report 8/8", "Report 8"), ("Room 1 1", "Room 1"), ("Report 8/8", "Report 8 2026")]:
        assert search_name(typed, [("p", label)], policy=LOOSEST).outcome == "none"
    assert search_name("Report 8", [("p", "Report 8/8")]).outcome == "none"


def test_the_order_of_the_numbers_is_part_of_the_name():
    entries = [("p", "Minutes 03/04"), ("q", "Minutes 04/03/2026")]
    assert search_name("minutes 3/4", entries, policy=LOOSEST).chosen.id == "p"
    assert search_name("minutes 4/3", entries[:1]).outcome == "none"
    assert ids(search_name("04-03 minutes", [entries[1]], policy=LOOSEST)) == ["q"]     # of which year?
    assert search_name("03-04 minutes", [entries[1]], policy=Policy(part="sure")).outcome == "none"
    assert search_name("04/03 minutes", [entries[0]]).outcome == "none"
    assert search_name("Minutes 03/04", entries).chosen.id == "p"
    assert ids(search_name("Sala Cinco Sete", [("p", "Sala Sete Cinco")], policy=LOOSEST)) == ["p"]
    assert search_name("Sala Cinco Sete", [("p", "Sala Sete Cinco")]).outcome == "none"


def test_an_emoji_and_a_sign_are_no_letters_of_the_score():
    policy = Policy(cut=LOWEST_CUT, one_letter=True)
    for typed, label in [("Salez", "Sales"), ("Finanse Team", "Finance Team"), ("Shanpoo", "Shampoo")]:
        plain = search_name(typed, [("p", label)], policy=policy).options[0].score
        for dressed in (f"🚀 {label} 🎉", f"{label}🚀", f"*{label}*!!", f"{label} ***", f"#{label}+"):
            assert search_name(typed, [("p", dressed)], policy=policy).options[0].score == plain, dressed
            assert search_name(dressed, [("p", typed)], policy=policy).options[0].score == \
                pytest.approx(plain, abs=0.02)
    assert search_name("🚀🚀🚀🚀", [("p", "🚀🚀🚀🎉")], policy=LOOSEST).record["top"] is None


@pytest.mark.parametrize("sign", [
    "🚀", "👨\u200d👩\u200d👧", "❤\ufe0f", "👍🏽", "???", "-", "...", "🇧🇷", "3\ufe0f\u20e3"])
def test_a_label_with_no_word_is_itself_and_nothing_else(sign):
    entries = [("a", "Launch 🚀"), ("b", sign), ("c", "🎈"), ("d", "?")]
    assert search_name(f" {sign} ", entries, policy=LOOSEST).chosen.id == "b"
    assert search_name(sign, entries[:1] + entries[2:], policy=LOOSEST).outcome == "none"
    assert ids(search_name(sign, [*entries, ("e", sign)], policy=LOOSEST)) == ["b", "e"]


def test_a_number_and_the_letters_glued_to_it_are_two_words():
    for one, other in [("Shampoo 300ml", "shampoo 300 ML"), ("Room3B", "room 3 b"),
                       ("Juice 1,5L", "Juice 1.5 l"),
                       ("Keycap 3\ufe0f\u20e3", "keycap 3"), ("Área 20m²", "area 20 m2"),
                       ("Brand™ X", "brand x")]:
        assert search_name(one, [("p", other)]).chosen.id == "p"
        assert search_name(other, [("p", one)]).chosen.id == "p"
    assert search_name("Room 3B", [("p", "Room B3")]).outcome == "none"


def test_a_translated_query_keeps_its_numbers():
    entries = [("p", "Turma 3"), ("q", "Pintura em Tela")]
    assert search_name("Class 3", entries, "a turma 3 abriu?", LOOSEST_LABELS).chosen.tier == "written"
    assert search_name("Class 4", entries, "a turma 3 abriu?", LOOSEST_LABELS).outcome == "none"
    assert search_name("Class A", [("p", "Turma B")], "a Turma B abriu?", LOOSEST_LABELS).outcome == "none"
    assert search_name("painting on canvas", entries, "a pintura em tela", LOOSEST_LABELS).chosen.id == "q"


# ── a look-alike is offered and never chosen ─────────────────────────────────────────────

def test_the_type_a_caller_acts_on_does_not_build_from_a_look_alike():
    assert SURE_TIERS and NEAR_TIERS and not SURE_TIERS & NEAR_TIERS
    assert set(get_args(names.SureTier)) == SURE_TIERS and set(get_args(names.NearTier)) == NEAR_TIERS
    offered = search_name("Serina", [("p1", "Serena Dorvelo")], policy=LOOSEST).options[0]
    fields = dataclasses.asdict(offered)
    assert offered.tier in NEAR_TIERS
    # not by the constructor, by name or by position, nor with the tier of a whole name written by hand
    for tier in [*NEAR_TIERS, *SURE_TIERS, "", "plural", None]:
        with pytest.raises(TypeError):
            Chosen("p1", "Serena Dorvelo", 1.0, tier)
        with pytest.raises(TypeError):
            Chosen(**{**fields, "tier": tier})
    for wrong in ((), ("p1",), (offered,)):
        with pytest.raises(TypeError):
            Chosen(*wrong)
    # nor by a copy of a good one with something changed
    good = search_name("Serena Dorvelo", [("p1", "Serena Dorvelo")]).chosen
    for change in ({"tier": "close"}, {"tier": "words"}, {"id": "p2"}, {}):
        with pytest.raises(TypeError):
            dataclasses.replace(good, **change)
    # nor by a subclass, whatever it overrides
    with pytest.raises(TypeError):
        class Mine(Chosen):
            def __init__(self, *args):
                pass
    with pytest.raises(TypeError):
        dataclasses.make_dataclass("Mine", [], bases=(Chosen,), frozen=True, init=False)
    # a copy that changes nothing is the same choice
    for same in (copy.copy(good), copy.deepcopy(good), pickle.loads(pickle.dumps(good))):
        assert same == good and hash(same) == hash(good) and same.tier == "words"


def test_the_one_place_that_chooses_reads_what_it_is_given():
    entry, nobody = names._Listed("p1", "Serena Dorvelo"), names._Listed("", "Serena Dorvelo")
    assert dataclasses.astuple(names._choose(names._Hit(1.0, "words", entry))) == \
        ("p1", "Serena Dorvelo", 1.0, "words")
    for hit in [*(names._Hit(1.0, tier, entry) for tier in (*sorted(NEAR_TIERS), "")),
                names._Hit(1.0, "words", entry, firm=False), names._Hit(1.0, "words", nobody)]:
        with pytest.raises(ValueError):
            names._choose(hit)


def test_an_answer_that_says_two_things_does_not_build():
    chosen, option = search_name("Serena", [("p1", "Serena")]).chosen, Option("p1", "Serena", 0.9, "close")
    for outcome, who, options in [
            ("sure", None, ()), ("sure", option, ()), ("sure", chosen, (option,)),
            ("ask", None, ()), ("ask", chosen, (option,)), ("ask", option, (option,)),
            ("none", None, (option,)), ("none", chosen, ()), ("chosen", chosen, ()),
            ("maybe", None, ()), (None, None, ())]:
        with pytest.raises(ValueError):
            NameSearch(outcome, who, options)
    sibling = (Sibling("p1", "Class 2"),)
    assert NameSearch("none", None, (), siblings=sibling).siblings == sibling
    for outcome, who, options in [("sure", chosen, ()), ("ask", None, (option,))]:
        with pytest.raises(ValueError):
            NameSearch(outcome, who, options, siblings=sibling)


def test_what_was_built_does_not_change():
    chosen = search_name("Serena", [("p1", "Serena")]).chosen
    for value, name in [(chosen, "id"), (chosen, "tier"), (Option("p1", "Serena", 0.9, "close"), "tier"),
                        (NameSearch("sure", chosen, ()), "chosen"), (Policy(), "cut"),
                        (Entry("p1", ("Serena",)), "id"), (Sibling("p1", "Serena"), "id")]:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, name, "p2")
    assert NameSearch("sure", chosen, ()) == NameSearch("sure", chosen, (), {"door": "x"})


FIRST = ["ana", "ane", "anna", "hana", "andre", "adriana", "aiana", "san", "sandra", "luis", "luisa",
         "rafael", "rafaela", "raphael", "marco", "marcos", "marcus", "paula", "paulo", "keila", "queila",
         "tais", "thais", "eli", "ely", "mario", "maria", "mariana", "marina"]
LAST = ["dorvelo", "dorvela", "fidral", "zolvuk", "zolvuc", "talverne", "orvane", "vuel"]


def _slip(rng, word):
    at, letter = rng.randrange(len(word)), rng.choice("aeioumnrstlkz")
    return rng.choice([word[:at] + word[at + 1:], word[:at] + letter + word[at:],
                       word[:at] + letter + word[at + 1:],
                       word[:at] + word[at:at + 2][::-1] + word[at + 2:]]) or word


def _directories(count, seed=5):
    rng = random.Random(seed)
    for _ in range(count):
        people = rng.sample([f"{a} {b}" for a in FIRST for b in LAST], rng.randint(1, 6))
        typed = rng.choice(people).split()
        shape = rng.randrange(5)
        if shape == 0:
            typed = typed[:1]
        elif shape == 1:
            typed = typed[1:]
        elif shape == 2:
            typed.insert(1, rng.choice(LAST))
        if rng.random() < 0.6:
            at = rng.randrange(len(typed))
            typed[at] = _slip(rng, typed[at])
        yield " ".join(typed), [(f"p{i}", name) for i, name in enumerate(people)]


def test_whoever_is_chosen_was_typed_in_whole_words():
    """With everything a policy can loosen, over slips of names that are neighbours of each other: a
    choice is always explained by equal words, and a second person they explain is always asked."""
    tiers = {"sure": 0, "ask": 0, "none": 0}
    for typed, entries in _directories(2_000):
        found = search_name(typed, entries, policy=LOOSEST)
        tiers[found.outcome] += 1
        want = set(typed.split())
        whole = [i for i, n in entries if set(n.split()) == want]
        part = [i for i, n in entries if want < set(n.split())]
        inside = [i for i, n in entries if set(n.split()) < want]
        named = whole or part or inside
        if found.chosen:
            assert [found.chosen.id] == named and found.chosen.tier in SURE_TIERS
        elif named:
            assert ids(found) == named or set(ids(found)) == set(named)
        else:
            assert {o.tier for o in found.options} <= NEAR_TIERS
    assert min(tiers.values()) > 30, tiers


@pytest.mark.parametrize("one, other", [
    ("Ane Talverne", "André Talverne"), ("Aiana Vuel", "Adriana Vuel"), ("San Orvane", "Sandra Orvane"),
    ("Ana Zolvuk", "Ane Zolvuk"), ("Ana Vuel", "Mariana Vuel"), ("Luis Fidral", "Luisa Fidral"),
    ("Rafael Vuel", "Rafaela Vuel"), ("Marco Orvane", "Marcos Orvane"), ("Marcos Vuel", "Marcus Vuel"),
    ("Paulo Dorvelo", "Paula Dorvelo"), ("Eli Vuel", "Ely Vuel"), ("Hana Orvane", "Anna Orvane"),
    ("Keila Fidral", "Queila Fidral"), ("かく", "がく"), ("كريم", "كريمة"), ("多维洛", "多维罗"),
])
def test_two_people_are_never_one(one, other):
    both = [("a", one), ("b", other)]
    for mine, typed, theirs in (("a", one, other), ("b", other, one)):
        assert search_name(typed, both, policy=LOOSEST).chosen.id == mine
        for name in (typed, typed.split()[0]):
            first = search_name(name, both, policy=LOOSEST)
            assert ids(first) == [mine] or first.chosen.id == mine          # a first name alone is asked
            alone = search_name(name, [("x", theirs)], policy=LOOSEST)      # and the right one is missing
            assert alone.chosen is None


def test_one_look_alike_alone_is_still_a_question():
    for typed, tier in [("Serina", "one_letter"), ("Cerena", "one_letter"), ("Serena Dorvela", "close")]:
        found = search_name(typed, [("p1", "Serena Dorvelo")], policy=LOOSEST)
        assert (found.outcome, found.chosen) == ("ask", None)
        assert [(o.id, o.label, o.tier) for o in found.options] == [("p1", "Serena Dorvelo", tier)]
    sound = search_name("Raphael", [("p1", "Rafael Vuel")], policy=LOOSEST)
    assert [o.tier for o in sound.options] == ["same_sound"] and sound.chosen is None


def test_a_tie_lists_everybody_in_the_order_given_up_to_the_limit():
    twins = [(f"p{i}", "Jonas Zolvuk") for i in range(7)]
    assert ids(search_name("jonas zolvuk", twins)) == ["p0", "p1", "p2", "p3", "p4"]
    capped = search_name("jonas zolvuk", twins, policy=Policy(max_options=2))
    assert ids(capped) == ["p0", "p1"]
    assert (capped.record["found"], capped.record["shown"]) == (7, 2)
    near = search_name("Marina", [("a", "Zeno Vuel"), ("b", "Marine"), ("c", "Mariana")], policy=LOOSEST)
    assert ids(near) == ["c", "b"]                                      # 0.92, then 0.83


# ── the strictest policy is the default ──────────────────────────────────────────────────

def test_with_no_policy_only_the_id_or_the_whole_name_is_an_answer():
    entries = [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral")]
    for typed in ("Serena", "Serina Dorvelo", "Serena Dorvelo Vuel", "Dra. Serena Dorvelo", "Dalmoo"):
        assert search_name(typed, entries, said="a Serena Dorvelo") == NameSearch("none", None, ())
    assert chosen(search_name("p2", entries)) == ("p2", "Dalmo Fidral", 1.0, "id")
    assert chosen(search_name("fidral DÁLMO", entries)) == ("p2", "Dalmo Fidral", 1.0, "words")


def test_with_no_policy_it_answers_what_resolve_does_but_for_a_word_that_one_side_repeats():
    outcomes, repeated = set(), 0
    for typed, entries in _directories(800, seed=9):
        entries += entries[:1] if len(typed) % 3 == 0 else [("twin", typed)] if len(typed) % 3 == 1 else []
        known = resolve("group", typed, [Candidate(*e) for e in entries])
        found = search_name(typed, entries)
        outcomes.add(found.outcome)
        if known is NOT_FOUND:
            assert found.outcome == "none"
        elif isinstance(known, Ambiguous):
            assert sorted(ids(found)) == sorted(c.stable_id for c in known.candidates)
        elif sorted(name_tokens(typed)) != sorted(name_tokens(known.label)):
            assert ids(found) == [known.stable_id]
            repeated += 1
        else:
            assert (found.chosen.id, found.chosen.label) == (known.stable_id, known.label)
    assert outcomes == {"sure", "ask", "none"} and 0 < repeated < 40


def test_by_the_cut_alone_it_offers_what_close_matches_does_but_for_a_word_like_no_other():
    """The same entries, in the same order and with the same scores: the bound skips work, never an
    entry, and the metric is the one :func:`token_ratio` already was. What is left out has a word typed
    that no word of the label is like."""
    policy, offered, left_out = Policy(cut=CLOSE_NAME_MIN, max_options=99), 0, 0
    for typed, entries in _directories(1_000, seed=3):
        found = search_name(typed, entries, policy=policy)
        if found.chosen or (found.options and found.options[0].tier == "words"):
            continue
        words = name_tokens(typed)
        close = close_matches(words, entries, lambda e: (e[1],))
        alike = [(s, e[0]) for s, e in close if len(words) == 1 or all(
            token_ratio([w], e[1].split()) >= MIN_NEAR_WORD for w in words if w not in ("de", "da"))]
        assert [(o.score, o.id) for o in found.options] == alike
        offered += len(alike)
        left_out += len(close) - len(alike)
        scores = sorted((token_ratio(name_tokens(typed), e[1].split()) for e in entries), reverse=True)
        assert found.record["top"] == round(scores[0], 3)
        assert found.record["second"] == (round(scores[1], 3) if scores[1:] else None)
    assert offered > 200 and left_out > 5


@pytest.mark.parametrize("wrong", [
    {"part": "yes"}, {"part": True}, {"contained": None}, {"written": "SURE"}, {"written": ""},
    {"same_sound": True}, {"titles": {"dr"}}, {"written": "sure", "people": True}, {"people": 1},
    {"written": "sure", "kind": "person"}, {"written": "sure", "kind": Kind.PROFESSIONAL},
    {"written": "sure", "kind": "client"}, {"people": "true", "titles": {"dr"}},
    {"one_letter": 1}, {"one_letter": "false"}, {"same_sound": None}, {"record_ids": "true"},
    {"cut": 0.69}, {"cut": 1.01}, {"cut": math.nan}, {"cut": math.inf}, {"cut": "0.85"}, {"cut": True},
    {"cut": 0.0}, {"max_options": 1}, {"max_options": 0}, {"max_options": -3}, {"max_options": True},
    {"max_options": 3.0}, {"max_options": None}, {"door": "Serena Dorvelo"}, {"door": "a" * 33},
    {"door": None}, {"door": "ask me"}, {"titles": "dr", "people": True},
    {"titles": {"dona maria"}, "people": True}, {"titles": {""}, "people": True},
    {"kind": "persom"}, {"siblings": 1}, {"siblings": None}, {"kind_words": "group"},
    {"kind_words": {"the group"}}, {"kind_words": {"!"}},
], ids=str)
def test_a_policy_outside_its_table_is_refused(wrong):
    with pytest.raises(ValueError):
        Policy(**wrong)


def test_a_policy_takes_its_limits_and_its_titles_in_any_spelling():
    assert Policy(cut=LOWEST_CUT).cut == LOWEST_CUT and Policy(cut=1.0).cut == 1.0
    assert Policy(people=True, titles=["Dr.", "DOÑA"]).titles == {"dr", "dona"}
    assert Policy(kind="host", written="sure").kind is Kind.HOST
    assert Policy(door="a" * 32).door == "a" * 32 and hash(Policy(people=True, titles={"dr"}))
    for policy in (None, {}, "sure"):
        with pytest.raises(TypeError):
            search_name("Serena", [], policy=policy)


# ── what it is given ─────────────────────────────────────────────────────────────────────

def test_an_entry_is_an_entry_a_candidate_or_a_pair():
    for entry in (Entry("p1", ("Serena Dorvelo",)), Candidate("p1", "Serena Dorvelo"),
                  ("p1", "Serena Dorvelo"), ["p1", "Serena Dorvelo"]):
        assert search_name("serena dorvelo", iter([entry])).chosen.id == "p1"
    assert search_name("Serena", None).outcome == "none"
    unnamed = search_name("p1", [("p1", None)])
    assert (unnamed.chosen.id, unnamed.chosen.label) == ("p1", "")


@pytest.mark.parametrize("bad", ["Serena Dorvelo", ("p1",), ("p1", "Serena", "x"), (7, "Serena"),
                                 ("p1", 7), ("p1", b"Serena"), None, 7, {"id": "p1"},
                                 Entry("p1", (7,)), Entry("p1", ("Serena",), (7,))],
                         ids=lambda b: type(b).__name__)
def test_an_entry_that_cannot_be_read_raises_and_is_named_by_its_place(bad):
    """Skipping it could leave one candidate where there were two."""
    with pytest.raises(TypeError) as said:
        search_name("Serena", [("p0", "Dalmo Fidral"), bad])
    assert "entries[1]" in str(said.value) and "Serena" not in str(said.value)


def test_one_string_is_not_a_collection_of_names():
    with pytest.raises(TypeError):
        Entry("p1", "Serena")
    with pytest.raises(TypeError):
        Entry("p1", ("Serena",), "morning")


@pytest.mark.parametrize("typed", [None, 7, ["Serena"], b"Serena", True], ids=repr)
def test_what_is_not_text_names_nobody(typed):
    assert search_name(typed, [("p1", "Serena"), ("7", "None"), ("True", "")], policy=LOOSEST).outcome == \
        "none"
    assert search_name("painting", [("p1", "Pintura")], said=typed, policy=LOOSEST).outcome == "none"


def test_an_entry_with_no_id_is_asked_about_and_never_joined_to_another():
    assert ids(search_name("jonas", [("", "Jonas"), (None, "Jonas")])) == ["", ""]
    one = search_name("Jonas", [("", "Jonas")])
    assert (one.outcome, one.chosen, ids(one)) == ("ask", None, [""])
    assert search_name("", [("", "Jonas"), ("", "")]).outcome == "none"


def test_a_code_or_a_second_name_is_not_chosen_over_somebody_of_that_name():
    clara, sofia = Entry("sofia", ("Clara Dorvelo",)), Entry("x9", ("Sofia",))
    strict, parts = Policy(), Policy(part="ask")
    for coded in (clara, Entry("x1", ("Clara Dorvelo", "Sofia"))):
        for policy in (strict, parts, LOOSEST):
            assert search_name("sofia", [coded], policy=policy).chosen.id == coded.id
            assert ids(search_name("sofia", [sofia, coded], policy=policy)) in ([coded.id, "x9"], ["x9", coded.id])
            longer = search_name("sofia", [("x9", "Sofia Fidral"), coded], policy=policy)
            assert longer.outcome == "ask"                  # and the longer name is shown by who reads parts
            assert ids(longer) == ([coded.id] if policy is strict else [coded.id, "x9"])
        # the name shown is a name like any other: nobody called Sofia Fidral takes it
        for own in (sofia, Entry("sofia", ("Sofia",))):
            assert search_name("sofia", [own, ("x7", "Sofia Fidral")], policy=LOOSEST).chosen.id == own.id
    # two that fit are the question, and no longer name is added to it
    assert ids(search_name("sofia", [("x7", "Sofia Fidral"), clara, sofia], policy=LOOSEST)) == ["sofia", "x9"]
    # a code that no name has the words of
    assert search_name("acct-4471", [("acct-4471", "Clara"), ("x9", "Acct")], policy=LOOSEST).chosen.tier == "id"
    signs = [("🚀", "Clara"), ("x9", "🚀")]
    assert ids(search_name("🚀", signs)) == ["🚀", "x9"] and search_name("🚀", signs[:1]).chosen.id == "🚀"


def test_a_code_with_the_word_that_says_what_is_named_is_read_like_any_other():
    policy = Policy(part="ask", kind_words={"group"})
    entries = [Entry("group lia", ("Finance",)), Entry("x9", ("Lia",))]
    assert ids(search_name("group lia", entries, policy=policy)) == ["group lia", "x9"]
    assert search_name("group lia", entries[:1], policy=policy).chosen.id == "group lia"
    assert ids(search_name("group lia", [entries[0], ("x8", "Lia Yard")], policy=policy)) == ["group lia", "x8"]
    second = [Entry("x1", ("Finance", "Lia")), ("x9", "Lia Group of Yard"), ("x8", "Lia Yard")]
    assert ids(search_name("group lia", second, policy=policy)) == ["x1", "x9", "x8"]


def test_an_id_is_read_by_equality_alone():
    entries = [("acct-4471", "Jonas"), ("ACCT-9", "Serena")]
    assert search_name(" acct-4471 ", entries, policy=LOOSEST).chosen.tier == "id"
    for typed in ("acct", "acct-447", "acct-4472", "4471", "acct-9", "acct 4471"):
        assert search_name(typed, entries, policy=LOOSEST).outcome == "none", typed


def test_two_names_and_the_qualifiers_of_one_entry_are_joined():
    twice = [("p1", "Jonas Zolvuk"), ("p1", "Tito"), ("p2", "Serena")]
    assert chosen(search_name("tito", twice)) == ("p1", "Jonas Zolvuk", 1.0, "words")
    entries = [Entry("p1", ("Rosa Vuel",), frozenset({"Turma Azul"})),
               Entry("p1", ("Rosa Vuel",), frozenset({"tarde"})),
               Entry("p2", ("Rosa Vuel",), frozenset({"tarde"}))]
    assert search_name("Rosa Vuel, turma azul (tarde)", entries).chosen.id == "p1"
    assert search_name("Rosa Vuel tarde", entries).outcome == "ask"
    assert search_name("Rosa Vuel manhã", entries).outcome == "none"
    numbered = [Entry("p1", ("Class 3",), frozenset({"tarde"})), Entry("p2", ("Class 5",), frozenset({"7"}))]
    assert search_name("Class 3 tarde", numbered).chosen.id == "p1"
    assert search_name("Class 3 tarde tarde", numbered).outcome == "none"
    assert search_name("Class 5 7", numbered).chosen.id == "p2"
    assert search_name("tarde", entries, policy=LOOSEST).outcome == "none"


def test_an_entry_answers_with_the_most_alike_of_its_names_and_the_words_in_any_order():
    for listed in (("Serena Dorvel", "Serena Dorvelo"), ("Serena Dorvelo", "Serena Dorvel"),
                   ("Serena Dorvelo", "Pintura")):
        found = search_name("Serina Dorvelo", [Entry("p1", listed), ("p2", "Dalmo Fidral")], policy=LOOSEST)
        assert ids(found) == ["p1"] and round(found.options[0].score, 3) == found.record["top"] == 0.917
    assert search_name("Bo Al", [("p1", "Al Bo")]).chosen.id == "p1"
    # a joining word tells nobody apart
    assert ids(search_name("Serina de Dorvelo", [("p1", "Serena da Dorvelo")], policy=LOOSEST)) == ["p1"]
    numbered = [Entry("p1", ("Class 2", "Yard"))]
    policy = dataclasses.replace(LOOSEST, siblings=True)
    assert [s.id for s in search_name("Class 4", numbered, policy=policy).siblings] == ["p1"]


# ── who may see a name ────────────────────────────────────────────────────────────────────

def _shown(found):
    return [(o.id, o.label) for o in [*found.options, *found.siblings, *([found.chosen] if found.chosen else [])]]


def _asked_of_everybody(count, seed=21):
    """Typings of names that are neighbours, with a number now and then, under a policy that varies."""
    rng, every = random.Random(seed), [*policies(), LOOSEST, LOOSEST_LABELS,
                                       dataclasses.replace(LOOSEST_LABELS, siblings=True)]
    for typed, entries in _directories(count, seed):
        if rng.random() < 0.3:
            entries = [(i, f"{name} {rng.randint(1, 3)}") for i, name in entries]
            typed = f"{typed} {rng.randint(1, 4)}"
        typed = entries[0][0] if rng.random() < 0.05 else typed
        yield typed, entries, f"avise {rng.choice(entries)[1]}", rng.choice(every)


def test_what_comes_back_is_an_entry_of_the_list_as_it_was_given():
    outcomes, neighbours = {"sure": 0, "ask": 0, "none": 0}, 0
    for typed, entries, said, policy in _asked_of_everybody(3_000):
        given = [(f"k{at * 7919 % 997:03}x", name) for at, (_, name) in enumerate(entries)]
        found = search_name(typed, given, said, policy)
        outcomes[found.outcome] += 1
        neighbours += len(found.siblings)
        assert set(_shown(found)) <= set(given), typed
        # not a position, and not what was typed
        assert not [i for i, _ in _shown(found) if i.isdigit() or i == typed]
    assert min(outcomes.values()) > 150 and neighbours > 20, outcomes


def test_a_list_cut_before_the_call_says_nothing_of_who_is_not_in_it():
    """The same question with the whole list and then with the asker's own: the second answer is the
    one it would be if the others did not exist, and nothing of the first call is left in it."""
    rng, would_have_shown = random.Random(8), 0
    for typed, entries, said, policy in _asked_of_everybody(1_500, seed=22):
        visible = [e for e in entries if rng.random() < 0.5]
        alone = search_name(typed, list(visible), said, policy)
        whole = search_name(typed, entries, said, policy)
        again = search_name(typed, visible, said, policy)
        assert again == alone and again.record == alone.record
        hidden = {i for i, _ in entries} - {i for i, _ in visible}
        assert not hidden & {i for i, _ in _shown(again)}
        would_have_shown += bool(hidden & {i for i, _ in _shown(whole)})
    assert would_have_shown > 300                           # which is why the caller must cut it


def test_the_contract_is_written_where_a_caller_reads_it():
    page = (Path(__file__).parents[1] / "docs" / "NAMES.md").read_text(encoding="utf-8")
    for text in (" ".join((search_name.__doc__ or "").split()), " ".join(page.split())):
        assert "MUST list only the entries the asker may see" in text
        assert "BEFORE the call" in text and "opaque code" in text


# ── the name the asker wrote ─────────────────────────────────────────────────────────────

def test_what_the_asker_wrote_counts_only_when_the_query_is_not_theirs():
    ask = partial(search_name, entries=[("p1", "Pintura"), ("p2", "Serena Dorvelo")], policy=LOOSEST_LABELS)
    assert chosen(ask("painting", said="a pintura, por favor")) == ("p1", "Pintura", 1.0, "written")
    assert ask("painting", said="não quero painting, quero pintura").outcome == "none"
    assert ask("Zeno Karpone", said="diga ao Zeno que a Serena Dorvelo faltou").outcome == "none"
    assert ask("Zeno Orvane Karpone", said="diga que a mãe da Serena Dorvelo faltou").outcome == "none"
    assert ask("big painting", said="a pintura").outcome == "none"      # another number of words
    # «the» and its like are not counted, and are not a word the asker chose
    assert ask("the painting", said="quero a pintura").chosen.id == "p1"
    assert search_name("paint de canvas", [("p1", "Pintura em Tela")], "a de pintura em tela",
                       LOOSEST_LABELS).chosen.id == "p1"
    # but a lone letter is a word: «Team A» has two
    teams = [("p1", "Team A"), ("p2", "Serena Dorvelo")]
    assert search_name("painting", teams, "o Team A quer pintura", LOOSEST_LABELS).outcome == "none"


@pytest.mark.parametrize("typed, label", [
    ("dra", "Dora Orvane"), ("Dra.", "Clínica Dra Orvane"), ("prof dr", "Casa Prof Dr Dalmo"),
    ("Dr.", "Dra."), ("prof", "Dra"), ("hr rs", "HRS"),
    ("da", "Dal Dorvelo"), ("de la", "Casa de la Orvane"), ("the", "Theo Orvane")])
def test_a_title_or_a_joining_word_alone_is_neither_a_part_nor_a_slip_of_a_name(typed, label):
    assert search_name(typed, [("p", label)], policy=LOOSEST).outcome == "none"
    assert search_name(typed, [("p", label), ("q", typed)], policy=LOOSEST).chosen.id == "q"


def test_a_query_that_is_somebody_elses_slip_is_asked_about_and_the_written_comes_first():
    entries = [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral")]
    found = search_name("Serina Dorvelo", entries, "o Dalmo Fidral chegou", LOOSEST)
    assert [(o.id, o.tier) for o in found.options] == [("p2", "written"), ("p1", "close")]
    assert found.record["from"] == "said"
    exact = dataclasses.replace(LOOSEST_LABELS, cut=None, one_letter=False)
    assert search_name("Serina Dorvelo", entries, "o Dalmo Fidral chegou", exact).chosen.id == "p2"


def test_a_person_the_message_wrote_is_shown_and_never_chosen():
    """Over people, whatever the policy: the query is the translation of somebody nobody registered,
    and the one name the message also wrote is somebody else's."""
    entries = [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral"), ("p3", "Pintura")]
    said = "avise a Zenilda Karpone que a Serena Dorvelo faltou"
    asked = 0
    for policy in filter(lambda p: p.people, policies()):
        found = search_name("Zenild Karpon", entries, said, policy)
        assert found.chosen is None
        if policy.written == "ask":
            assert [(o.id, o.label) for o in found.options] == [("p1", "Serena Dorvelo")]
            asked += 1
    assert asked > 5
    for policy in (LOOSEST, CASE_POLICY, LABEL_POLICY):
        with pytest.raises(ValueError):
            dataclasses.replace(policy, written="sure", people=True)
    assert search_name("Zenild Karpon", entries, said, LOOSEST_LABELS).chosen.id == "p1"


def test_a_message_that_wrote_two_names_or_another_name_of_the_same_entry_is_not_an_answer():
    entries = [("p1", "Pintura"), ("p2", "Serena Dorvelo")]
    found = search_name("painting", entries, "a pintura da Serena Dorvelo", LOOSEST_LABELS)
    assert found.chosen is None and ids(found) == ["p1"]                # only one can be it, and it is asked
    # the name with as many words as the query is not the one that was written
    other = [Entry("p1", ("Pintura", "Quadra Norte"))]
    assert search_name("north yard", other, "a pintura", LOOSEST_LABELS).outcome == "none"
    assert search_name("north yard", other, "a quadra norte", LOOSEST_LABELS).chosen.id == "p1"


def test_a_message_past_the_limit_is_not_read_at_all():
    filler, entries = "bla " * (MAX_SAID_WORDS - 1), [("p1", "Pintura")]
    read = search_name("painting", entries, filler + "pintura", LOOSEST_LABELS)
    assert read.chosen.id == "p1" and read.record["capped"] is False
    unread = search_name("painting", entries, "pintura " + filler + "bla", LOOSEST_LABELS)
    assert unread.outcome == "none" and unread.record["capped"] is True


# ── the two rules about one word ─────────────────────────────────────────────────────────

def _edits(word, alphabet):
    yield from (word[:i] + word[i + 1:] for i in range(len(word)))
    yield from (word[:i] + c + word[i:] for i in range(len(word) + 1) for c in alphabet)
    yield from (word[:i] + c + word[i + 1:] for i in range(len(word)) for c in alphabet)
    yield from (word[:i] + word[i + 1] + word[i] + word[i + 2:] for i in range(len(word) - 1))


def test_one_letter_apart_is_every_single_slip_and_nothing_else():
    words = ["".join(t) for size in range(0, 5) for t in itertools.product("abc", repeat=size)]
    for word in words:
        slips = set(_edits(word, "abc")) - {word}
        assert {w for w in words if one_letter_apart(word, w)} == slips & set(words)
        assert {w for w in words if one_letter_apart(w, word)} == slips & set(words)


@pytest.mark.parametrize("one, other", [
    ("phabio", "fabio"), ("thales", "tales"), ("shirlei", "chirlei"), ("shirlei", "xirlei"),
    ("quenia", "kenia"), ("ricky", "riqui"), ("carina", "karina"), ("celma", "selma"),
    ("cintia", "sintia"), ("cybele", "sibele"), ("geane", "jeane"), ("gilmar", "jilmar"),
    ("gyane", "jiane"), ("wania", "vania"), ("yago", "iago"), ("izabel", "isabel"), ("heloi", "eloi"),
    ("millena", "milena"), ("joaquim", "joaquin"), ("nadiaq", "nadiac"), ("emmanuell", "emanuel")])
def test_two_spellings_of_one_sound(one, other):
    assert same_sound(one, other) and same_sound(other, one)


@pytest.mark.parametrize("one, other", [
    ("gabi", "jabi"), ("cadu", "sadu"), ("rui", "ruivo"), ("ana", "ane"), ("bruno", "bruna"),
    ("mirna", "nirna"), ("", ""), ("h", "hh"), ("كريم", "كريم"), ("多维洛", "多维洛"), ("bjørn", "bjørn"),
    ("марина", "марина"), ("ana1", "ana1"), ("o'neil", "o'neil")])
def test_another_sound_or_a_script_the_rule_does_not_know(one, other):
    assert not same_sound(one, other)


def test_the_rules_about_one_word_read_words_of_four_letters_and_one_word_only():
    letters = Policy(one_letter=True, people=True, same_sound=True)
    assert MIN_NEAR_LETTERS == 4
    for typed, name, outcome in [
            ("Tina", "Tino", "ask"), ("Tin", "Tino", "none"), ("Tino", "Tin", "none"),
            ("Ely", "Eli", "none"), ("Elly", "Eli", "none"), ("Yago", "Iago", "ask"),
            ("Tina Vuel", "Tino Vuel", "none"), ("Tino", "Jonas Tina Vuel", "ask"),
            ("Tina", "Jonas", "none"), ("ab12", "ab13", "none"), ("Tina", "Tina Vuel", "ask"),
            ("Bjørn", "Bjørm", "ask"), ("O'Neil", "O'Neal", "ask"), ("ONeil", "O'Neil", "ask"),
            ("m" * 63, "m" * 62, "ask"), ("m" * 62, "m" * 63, "ask"), ("m" * 64, "m" * 63, "none"),
            ("m" * 63, "m" * 64, "none")]:
        assert search_name(typed, [("p1", name)], policy=letters).outcome == outcome, (typed, name)
    for typed, name in (("Bjørn", "Bjørma"), ("Hhhh", "Hhhhhh")):          # no key is not the same key
        assert search_name(typed, [("p1", name)], policy=Policy(people=True, same_sound=True)
                           ).outcome == "none"
    for on, typed in ((Policy(one_letter=True), "Raphael"), (Policy(people=True, same_sound=True), "Rafoel")):
        assert search_name(typed, [("p1", "Rafael")], policy=on).outcome == "none"
        assert search_name("Rafael", [("p1", "Rafael Vuel")], policy=on).options[0].score == 1.0


def test_one_word_is_not_compared_with_what_joins_a_name():
    assert search_name("Dias", [("p1", "Jonas das Orvane")], policy=LOOSEST).outcome == "none"
    assert search_name("dos", [("p1", "Jonas dos Orvane")], policy=LOOSEST).outcome == "none"
    assert search_name("dos", [("p1", "Dos")], policy=LOOSEST).chosen.id == "p1"


# ── every script ─────────────────────────────────────────────────────────────────────────

def test_a_name_is_folded_as_everywhere_but_for_the_marks_that_spell_a_letter():
    """Over the letters of the scripts whose marks are accents the words are :func:`name_tokens`'; a
    mark of the classes that spell a letter is kept."""
    kept, same = [], 0
    for point in itertools.chain(range(0x21, 0x3100), range(0xAC00, 0xAD00), range(0xFE70, 0xFF00)):
        ch = chr(point)
        folded = unicodedata.normalize("NFKD", ch)
        if not ch.isalpha() or any(c == "ʼ" or not (c.isalpha() or unicodedata.combining(c)) for c in folded):
            continue
        marks = [unicodedata.combining(c) for c in folded]
        ours, theirs = names._name_words(ch + "x"), name_tokens(ch + "x")
        if any(7 <= m <= 9 or 84 <= m <= 199 for m in marks):
            kept.append(ch)
            assert ours != theirs
        elif not names._INVISIBLE.search(unicodedata.normalize("NFKD", ch)):
            assert ours == theirs, hex(point)
            same += 1
    assert {"が", "ぱ", "\u0958"} <= set(kept) and same > 5_000


@pytest.mark.parametrize("one, other", [("ปุ", "ปู"), ("क्ष", "कष"), ("ハ", "バ"), ("ハ", "パ")])
def test_a_mark_that_spells_a_letter_tells_two_names_apart(one, other):
    assert search_name(one, [("p1", other)], policy=LOOSEST).outcome == "none"
    assert search_name(one, [("p1", one), ("p2", other)], policy=LOOSEST).chosen.id == "p1"


def test_a_word_of_another_script_is_the_same_word_or_nothing():
    entries = [("p1", "كريم Talverne")]
    assert search_name("كريم Talverni", entries, policy=LOOSEST).options[0].tier == "close"
    assert search_name("كريز Talverne", entries, policy=LOOSEST).outcome == "none"
    close = close_matches(["كريمة"], entries, lambda e: (e[1],))
    assert close and search_name("كريمة", entries, policy=LOOSEST).outcome == "none"


def test_what_is_not_seen_is_not_typed():
    for mark in "\u00ad\u034f\u061c\u180e\u200b\u200d\u200e\u202e\u2066\ufe0f\ufeff\U000e0061":
        assert search_name(f"Ser{mark}ena", [("p1", f"Serena{mark}")]).chosen.id == "p1", hex(ord(mark))


def test_an_address_stays_whole_and_the_words_around_it_do_not():
    entries = [("p1", "serena.m@example.com"), ("p2", "Dalmo Fidral")]
    assert search_name("serena.m@example.com", entries).chosen.id == "p1"
    for typed, listed in (("0ana@example.com", "ana@example.com"), ("ana@example.com", "0ana@example.com")):
        assert search_name(typed, [("p1", listed)], policy=LOOSEST).chosen is None      # a zero is «01» only
    assert search_name("serena", entries, policy=LOOSEST).outcome == "none"
    assert search_name("painting", [("p1", "Pintura")], "mande a serena.m@example.com: pintura!",
                       LOOSEST_LABELS).chosen.id == "p1"


# ── the record, and what a value says of itself ──────────────────────────────────────────

BAIT = ("Quirelza", "Bontrava", "5e5e-bait", "zumbraga")


def _baited(**more):
    policy = dataclasses.replace(LOOSEST, contained="ask", max_options=3, door="directory", kind="person",
                                 **more)
    first, last, code, said = BAIT
    entries = [Entry(code, (f"{first} {last}",), frozenset({said})), Entry(code + "2", (f"{last} Vuel",)),
               Entry(code + "3", ("Pintura",))]
    for typed in (first, f"{first}x", f"{first} {last}", f"{first} {last} {said}x", last, code, said,
                  "Nobody", "", f"{first[:-1]} {last}", "painting"):
        yield search_name(typed, entries, f"{said} pintura", policy)


def test_the_record_holds_numbers_and_closed_labels_and_nobody():
    keys = {"door", "kind", "from", "words", "pool", "outcome", "tier", "found", "shown", "top", "second",
            "cut", "options", "chosen", "siblings", "capped"}
    outcomes = set()
    for found in _baited():
        record = found.record
        outcomes.add((record["outcome"], record["from"]))
        assert set(record) == keys and json.loads(json.dumps(record)) == record
        assert (record["door"], record["kind"], record["pool"], record["cut"]) == \
            ("directory", "person", 3, LOWEST_CUT)
        assert record["outcome"] == found.outcome and record["shown"] == len(found.options)
        assert record["tier"] in {None, *SURE_TIERS, *NEAR_TIERS}
        for line in [*record["options"], *([record["chosen"]] if record["chosen"] else [])]:
            assert set(line) == {"score", "tier"}
        said = (json.dumps(record) + repr(found) + repr(found.options) + repr(found.chosen)).casefold()
        assert not [b for b in BAIT if b.casefold() in said]
    assert {o for o, _ in outcomes} == {"sure", "ask", "none"}
    assert {f for _, f in outcomes} == {"argument", "said", None}


def test_a_record_carries_the_digest_of_an_id_only_when_it_is_asked_to():
    for found in _baited(record_ids=True):
        lines = [*found.record["options"], *([found.record["chosen"]] if found.record["chosen"] else [])]
        who = [*found.options, *([found.chosen] if found.chosen else [])]
        assert [line["id"] for line in lines] == [scope_digest(w.id) for w in who]
        assert not [b for b in BAIT if b in json.dumps(found.record)]


def test_the_record_of_a_none_says_how_near_the_best_came_and_none_is_not_measured():
    entries = [("p1", "Serena"), ("p2", "Dalmo"), ("p3", "Zuzu")]
    missed = search_name("Sirina", entries, policy=Policy(cut=CLOSE_NAME_MIN)).record
    assert (missed["outcome"], missed["top"], missed["second"], missed["words"]) == \
        ("none", 0.667, 0.182, 1)
    strict = search_name("Sirina", entries).record
    assert (strict["top"], strict["second"], strict["cut"], strict["door"], strict["kind"]) == (None,) * 5
    alone = search_name("Sirina", entries[:1], policy=Policy(cut=CLOSE_NAME_MIN)).record
    assert (alone["top"], alone["second"]) == (0.667, None)
    longer = search_name("Serena da Orvane Vuel", [("p1", "Serena Vuel")], policy=LOOSEST)
    assert longer.chosen.score == longer.record["top"] == 0.5
    assert (longer.record["tier"], longer.record["from"], missed["tier"]) == ("contained", "argument", None)


def test_nothing_is_logged_and_no_value_shows_who_it_is_about(caplog):
    with caplog.at_level(logging.DEBUG):
        list(_baited())
    assert caplog.records == []
    entry = Entry("55-bait", ("Quirelza",), frozenset({"zumbraga"}))
    assert repr(entry) == "Entry()"


# ── what a lookup costs ──────────────────────────────────────────────────────────────────

class _Counting(difflib.SequenceMatcher):
    cost = 0
    calls = 0

    def __init__(self, isjunk=None, a="", b="", autojunk=True):
        type(self).cost += len(a) * len(b)
        type(self).calls += 1
        super().__init__(isjunk, a, b, autojunk)


@pytest.fixture
def cost(monkeypatch):
    monkeypatch.setattr(_Counting, "cost", 0)
    monkeypatch.setattr(_Counting, "calls", 0)
    monkeypatch.setattr(difflib, "SequenceMatcher", _Counting)
    return _Counting


def _crowd(count, seed=2):
    rng = random.Random(seed)
    for at in range(count):
        yield f"p{at}", " ".join("".join(rng.choices("bdfglmnprstvaeiou", k=rng.randint(4, 9)))
                                 for _ in range(3))


def test_the_ratio_runs_for_few_entries_and_the_work_grows_with_the_list(cost, monkeypatch):
    work = []
    kept = names._Nearness

    class Watched(kept):
        def __init__(self, bare):
            super().__init__(bare)
            work.append(self)
    monkeypatch.setattr(names, "_Nearness", Watched)
    counts = []
    for size in (500, 5_000):
        cost.calls = 0
        search_name("Serena Dorvelo", _crowd(size), policy=CASE_POLICY)
        counts.append(cost.calls)
    assert counts[1] < 5_000 / 2, "the bound let through entries that could not matter"
    assert work[1].work < 11 * work[0].work


def test_the_work_of_one_lookup_has_a_ceiling_and_the_record_says_it_was_reached(cost, monkeypatch):
    monkeypatch.setattr(names, "MAX_NEAR_WORK", 60_000)
    long = " ".join(["ab" * 200] * 40)
    hard = [Entry(f"p{at}", tuple(f"{'ba' * 40} {i}" for i in range(50))) for at in range(20)]
    found = search_name(long, hard, policy=LOOSEST)
    one_name = MAX_NAME_WORDS * 64 * 65                     # what the last name begun may still cost
    assert found.record["capped"] is True and cost.cost <= 60_000 + 2 * one_name
    few = search_name("Serina", [("p1", "Serena")], policy=LOOSEST)
    assert few.record["capped"] is False and MAX_NEAR_WORK == 4_000_000


def test_past_the_ceiling_a_whole_name_is_still_found_and_a_written_one_is_asked(monkeypatch):
    monkeypatch.setattr(names, "MAX_NEAR_WORK", 0)
    entries = [("p1", "Dalmo Fidral"), ("p2", "Serena Dorvelo"), ("p3", "Pintura")]
    assert search_name("serena dorvelo", entries, policy=LOOSEST).chosen.id == "p2"
    assert ids(search_name("dorvelo", entries, policy=LOOSEST)) == ["p2"]
    unsure = search_name("painting", entries, "a pintura", LOOSEST_LABELS)
    assert (unsure.outcome, ids(unsure), unsure.record["capped"]) == ("ask", ["p3"], True)


def test_a_message_typed_as_a_name_and_a_message_said_cost_one_pass(cost):
    page = "serena dorvela " * 20_000
    entries = list(_crowd(300)) + [("p", "Serena Dorvelo")]
    found = search_name(page, entries, page, LOOSEST)
    assert ids(found) == ["p"] and found.record["capped"] is True and found.record["words"] == 40_000
    assert cost.cost < 600_000
    kinds = dataclasses.replace(LOOSEST, kind_words={"group"}, siblings=True)
    cost.cost = 0
    assert search_name("group " * 20_000 + "Dalmo", entries, policy=kinds).outcome == "none"
    assert cost.cost < 600_000
    numbers = "7 " * 20_000                                  # a mark each, for every entry to weigh
    assert search_name(numbers, [*entries, ("q", "Room 7")], numbers, LOOSEST).outcome == "none"
    exact = search_name(page + "x", [("p", page + "X")])
    assert exact.chosen.id == "p"


def test_the_public_names_are_declared():
    from cogno_engram.testing import name_cases
    assert {"search_name", "Entry", "Policy", "NameSearch", "Chosen", "Option", "one_letter_apart",
            "same_sound", "sound_key"} <= set(names.__all__)
    assert all(hasattr(name_cases, n) for n in name_cases.__all__)
    assert sound_key("") == ""
