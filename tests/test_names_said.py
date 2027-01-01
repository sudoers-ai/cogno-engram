"""``names.resolve_said``: the name a MODEL wrote, checked with what the person typed.

A model that writes «Class 7» for «Class 7 Morning» names another group, and one that exists. Looked up
by itself the name is right; only the message shows that it is not the one that was asked for.

Every name here is invented.
"""

from __future__ import annotations

import random

import pytest

from cogno_engram.names import (
    MAX_SAID_WORDS, NOT_FOUND, Ambiguous, Candidate, Close, Kind, Resolved, resolve_close, resolve_said)


def _groups(*labels):
    return [Candidate(f"g{at}", label) for at, label in enumerate(labels)]


def _ask(query, said, labels, kind=Kind.GROUP, **more):
    """The answer as its name and the labels in it: ``("Ambiguous", "Sales", "North Sales")``."""
    directory = _groups(*labels) if isinstance(labels[0], str) else labels
    found = resolve_said(kind, query, directory, said=said, **{"kind_words": ("group", "groups"), **more})
    if found is NOT_FOUND:
        return ("NOT_FOUND",)
    assert isinstance(found, (Resolved, Ambiguous, Close))
    return (type(found).__name__, *([found.label] if isinstance(found, Resolved) else [c.label for c in found.candidates]))


CLASSES = ("Class 7", "Class 7 Morning", "Finance")
SALES = ("Sales", "North Sales", "Finance")


# ── the query alone ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, answer", [
    ("the group Sales", ("Close", "Sales")), ("Group Sales", ("Close", "Sales")),
    ("groups north-sales", ("Close", "North Sales")),
    ("our big group Sales", ("NOT_FOUND",)),                 # two words before it
    ("the team Sales", ("NOT_FOUND",)),                      # a word the caller did not give
    ("the group", ("NOT_FOUND",)), ("the group Payroll", ("NOT_FOUND",)),
    ("the group g1", ("NOT_FOUND",)),                        # an id is no name
])
def test_a_registered_name_after_its_kind_word_is_close_to_it_and_no_more(query, answer):
    assert _ask(query, "", SALES) == answer


def test_a_kind_word_is_read_only_when_the_whole_query_is_nobody():
    assert _ask("Group Sales", "", ("Sales", "Group Sales")) == ("Resolved", "Group Sales")
    assert _ask("the group Sales", "", ("Sales", "sales")) == ("Ambiguous", "Sales", "sales")
    assert _ask("the group Sales", "", SALES, kind_words=()) == ("NOT_FOUND",)
    # or near several: in a name of many words, the two that are too many weigh little
    evening = "North and South Sales Team of the Evening"
    assert _ask(f"the group {evening}", "", (evening, evening.replace("Evening", "Morning"))) == ("Close", evening)
    # a person is found by the words between spaces, as in `resolve`
    assert _ask("client Ana-Lia Prado", "", ("Ana-Lia Prado",), "client", kind_words=["Client"]) == ("Close", "Ana-Lia Prado")


@pytest.mark.parametrize("words", [{"kind_words": "group"}, {"kind_words": ("the group",)}, {"kind_words": ("",)},
                                   {"taken": "Sales"}])
def test_words_that_are_no_collection_of_words_are_an_error(words):
    with pytest.raises(ValueError):
        _ask("Sales", "tell Sales", SALES, **words)
    with pytest.raises(ValueError):
        resolve_said("grup", "Sales", _groups(*SALES), said="")


# ── which names were typed ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, said, answer", [
    # the longer name was typed, and the model dropped its last word
    ("Class 7", "tell Class 7 Morning that the test moved", ("Ambiguous", "Class 7", "Class 7 Morning")),
    ("Class 7 Morning", "tell Class 7 Morning that the test moved", ("Resolved", "Class 7 Morning")),
    # the shorter one was, and the model added a word
    ("Class 7 Morning", "tell class 7 that the test moved", ("Ambiguous", "Class 7 Morning", "Class 7")),
    ("Class 7", "tell class 7 that the test moved", ("Resolved", "Class 7")),
    # both were: what the model wrote does not say that it is right
    ("Class 7", "tell Class 7 that Class 7 Morning moved", ("Ambiguous", "Class 7", "Class 7 Morning")),
    ("Class 7 Morning", "Class 7 moved, tell Class 7 Morning", ("Ambiguous", "Class 7 Morning", "Class 7")),
    # nobody by that name, as in a translation
    ("Turma 7", "tell Class 7 Morning that the test moved", ("Resolved", "Class 7 Morning")),
    ("Turma 7", "tell Class 7 that Class 7 Morning moved", ("Ambiguous", "Class 7", "Class 7 Morning")),
    ("Turma 7", "tell Class 7 that Finance moved", ("NOT_FOUND",)),
    ("Turma 7", "tell them that the test moved", ("NOT_FOUND",)),
    # a name that has nothing of the other one's is only cited
    ("Class 7", "tell Class 7 that Finance moved", ("Resolved", "Class 7")),
    ("Class 7", "tell them too that Finance moved", ("Resolved", "Class 7")),
])
def test_the_name_the_model_wrote_is_checked_with_the_ones_that_were_typed(query, said, answer):
    assert _ask(query, said, CLASSES) == answer


def test_the_destination_is_among_the_names_that_are_asked_about():
    assert _ask("Finanzas", "tell Finance that Class 7 and Class 7 Morning moved", CLASSES) == ("Ambiguous", *CLASSES)


@pytest.mark.parametrize("said, answer", [
    ("tell everybody but Finance that the room moved", ("NOT_FOUND",)),
    ("tell all the groups, except Finance, that the room moved", ("NOT_FOUND",)),
    ("avisa todos os grupos menos Finance que a sala mudou", ("NOT_FOUND",)),
    ("avisa a todos los grupos menos Finance", ("NOT_FOUND",)),
    ("tell Finance that everybody but Lia moved", ("Resolved", "Finance")),
    ("don't forget to tell Finance that there is no room", ("Resolved", "Finance")),
    ("avisa só Finance, e mais ninguém", ("Resolved", "Finance")),
    # with more than one typed it takes nothing away: which one is meant is asked
    ("tell Class 7, without Class 7 Morning, that the room moved", ("Ambiguous", "Class 7", "Class 7 Morning")),
])
def test_a_name_the_sentence_leaves_out_is_no_answer_for_a_name_that_nobody_has(said, answer):
    assert _ask("everybody", said, CLASSES) == answer
    # the model that writes it is not contradicted: the name it wrote is shown
    assert _ask("Finance", said, CLASSES)[:2] == ("Resolved", "Finance")


@pytest.mark.parametrize("query, said, answer", [
    ("Class 7 Mornin", "tell Class 7 Morning that", ("Resolved", "Class 7 Morning")),
    ("Class 7 Mornin", "tell them that", ("Close", "Class 7 Morning")),
    ("Class 7 Mornin", "tell Class 7 that", ("Ambiguous", "Class 7 Morning", "Class 7")),
    # only near: any other typed name may be the one
    ("Class 7 Mornin", "tell Finance that", ("Ambiguous", "Class 7 Morning", "Finance")),
    ("the group Finance", "tell the group Finance that", ("Resolved", "Finance")),
    ("the group Finance", "tell Class 7 that", ("Ambiguous", "Finance", "Class 7")),
])
def test_a_name_that_was_only_near_is_the_entry_when_its_whole_name_was_typed(query, said, answer):
    assert _ask(query, said, CLASSES) == answer


@pytest.mark.parametrize("query, labels, answer", [
    ("Class 7", ("class 7", "Class 7", "Class 7 Morning"), ("Ambiguous", "class 7", "Class 7")),
    ("Class 7", ("Class 7 Morning", "Class 7 Evening"), ("Close", "Class 7 Morning", "Class 7 Evening")),
])
def test_a_query_that_may_be_several_is_what_it_was_whatever_was_typed(query, labels, answer):
    assert _ask(query, "tell Class 7 Morning that", labels) == answer == _ask(query, "", labels)


def test_a_name_that_another_request_of_the_message_has_is_left_out():
    both = "tell Class 7 and Class 7 Morning that the test moved"
    assert _ask("Class 7", both, CLASSES, taken=["Class 7 Morning"]) == ("Resolved", "Class 7")
    assert _ask("Class 7 Morning", both, CLASSES, taken=["class 7"]) == ("Resolved", "Class 7 Morning")
    assert _ask("Class 7", both, CLASSES, taken=["Finance"]) == ("Ambiguous", "Class 7", "Class 7 Morning")
    # it still covers the shorter name that stands inside it
    assert _ask("Turma 7", "tell Class 7 Morning that", CLASSES, taken=["Class 7 Morning"]) == ("NOT_FOUND",)


@pytest.mark.parametrize("typed, more", [("Class 7 Morning", "Class 7"), ("Class 7", "Class 7 Morning")])
def test_one_name_that_was_typed_is_not_two_requests(typed, more):
    """The model makes a call for the name that was typed, and one more for the name that holds it or is inside it."""
    said = f"tell {typed} that the test moved"
    for query in (more, more.lower(), f"the group {more}"):
        assert _ask(query, said, CLASSES, taken=[typed]) == ("Ambiguous", more, typed), query
    assert _ask(typed, said, CLASSES, taken=[more]) == ("Resolved", typed)
    # a name of its own beside it is a request like any other, even one the model only came near to
    for query, answer in (("Finance", "Resolved"), ("Financ", "Close")):
        assert _ask(query, f"{said}, and the money people", CLASSES, taken=[typed]) == (answer, "Finance")


@pytest.mark.parametrize("query, said, answer", [
    ("North Sales", "tell North Sales that sales are up", ("Resolved", "North Sales")),
    ("North Sales", "tell North Sales and the group Sales that", ("Ambiguous", "North Sales", "Sales")),
    ("North Sales", "tell the Sales group that North Sales moved", ("Ambiguous", "North Sales", "Sales")),
    ("North Sales", "sales are up: tell North Sales and the group Sales", ("Ambiguous", "North Sales", "Sales")),
    ("North Salez", "tell North Sales that sales are up", ("Resolved", "North Sales")),
    ("North Salez", "tell North Sales that finance is up", ("Resolved", "North Sales")),
    ("North Salez", "tell North Sales that the group Finance is up", ("Ambiguous", "North Sales", "Finance")),
    # without the whole name beside it, the one word may be all that was asked for
    ("North Sales", "tell sales that the room moved", ("Ambiguous", "North Sales", "Sales")),
    ("Sales", "tell North Sales that sales are up", ("Ambiguous", "Sales", "North Sales")),
])
def test_a_typed_name_of_one_word_is_an_ordinary_word_beside_the_whole_name(query, said, answer):
    assert _ask(query, said, SALES) == answer


# ── two entries with one name ────────────────────────────────────────────────────────────

def test_two_entries_with_one_name_are_two_and_never_one_of_them():
    twins = _groups("Sales", "Sales", "North Sales")
    for query in ("Sales", "the group Sales", "Ventas", "North Sales", "g1"):
        for said in ("tell Sales that", "tell the group sales that", "tell Sales that sales are up"):
            kind, *labels = _ask(query, said, twins)
            assert kind == "Ambiguous" and labels.count("Sales") == 2, (query, said)
    nameless = [Candidate("", "Sales"), Candidate("", "Sales"), Candidate("", "North Sales")]
    assert _ask("Ventas", "tell Sales that", nameless) == ("Ambiguous", "Sales", "Sales")
    # with no id, the entry of the query is found by its name
    assert _ask("North Sales", "tell North Sales that", nameless) == ("Resolved", "North Sales")
    assert _ask("North Sales", "tell Sales that", nameless) == ("Ambiguous", "North Sales", "Sales", "Sales")


@pytest.mark.parametrize("twin", ["North Sales\u200b", "\u200eNorth Sales", "North Sa\u00adles", "North Sales\ufe0f",
                                  "\u2060".join("North Sales")], ids=ascii)
def test_two_names_that_look_the_same_are_two_entries_with_one_name(twin):
    """A mark that nobody sees tells them apart for a computer alone: whoever is shown one of them cannot know which."""
    for both in (("North Sales", twin), (twin, "North Sales")):
        for said in ("tell North Sales that the room moved", "tell NORTH SALES that", f"tell {twin} that", "", "tell them that"):
            for query in ("North Sales", twin, "the group North Sales", "North Salez"):
                kind, *labels = _ask(query, said, (*both, "Finance"))
                assert kind != "Resolved" and sorted(labels) == sorted(both), (query, said)
            typed = _ask("Ventas", said, (*both, "Finance"))
            assert typed == (("NOT_FOUND",) if said in ("", "tell them that") else ("Ambiguous", *both)), said
    # alone, it is the name that is seen
    assert _ask("North Sales", "tell North Sales that", (twin, "Finance")) == ("Resolved", twin)
    assert _ask("Sales", "tell North Sales that", (twin, "Sales")) == ("Ambiguous", "Sales", twin)
    # and an id is what it is
    assert _ask("g1", "", ("North Sales", twin)) == ("Resolved", twin)


def test_one_entry_listed_twice_is_one():
    listed = [Candidate("g1", "North Sales"), Candidate("g1", "North Sales Team"), Candidate("g2", "Finance")]
    for query in ("North Sales", "North Sales Team", "Ventas", "g1"):
        for said in ("tell North Sales that", "tell North Sales Team that", "tell North Sales and North Sales Team"):
            assert _ask(query, said, listed)[0] == "Resolved", (query, said)


@pytest.mark.parametrize("kind", [Kind.PERSON, Kind.PROFESSIONAL, Kind.CLIENT])
def test_a_person_the_message_also_names_is_shown_and_never_the_answer(kind):
    people = ("Serena Dorvelo", "Dalmo Fidral")
    said = "tell Zenilda that Serena Dorvelo is late"
    assert _ask("Zenilda", said, people, kind) == ("Close", "Serena Dorvelo")
    assert _ask("Zenilda", said, people) == ("Resolved", "Serena Dorvelo")


# ── a name is seen however people write it ───────────────────────────────────────────────

@pytest.mark.parametrize("short, whole, said", [
    ("Class 7", "Class 7: Morning", "tell Class 7: Morning that the test moved"),
    ("Class 7", "Class 7 | Morning", "tell class 7 morning that the test moved"),
    ("Class 7", "Class 7 - Morning", "tell Class 7 - Morning that the test moved"),
    ("Class 7", "Class 7 (Morning)", "the test moved, tell Class 7 (Morning)!"),
    ("Class 7", "☀️ Class 7 Morning ☀️", "tell class 7 morning that the test moved"),
    ("Class 7", "Class 7 Morning", "tell *Class 7 Morning* that the test moved"),
    ("Class 7", "Class 7 Morning", "tell 'Class 7 Morning', and write to lia@example.com"),
    ("Parents", "Parents O'Neil", "tell Parents O’Neil that the test moved"),
    ("Parents", "Parents O’Neil", "tell parents o'neil that the test moved"),
    ("Liçao", "Lição de Música", "avise a licao de musica"),
])
def test_what_frames_a_name_does_not_hide_that_it_was_typed_whole(short, whole, said):
    assert _ask(short, said, (short, whole)) == ("Ambiguous", short, whole)
    assert _ask(whole, said, (short, whole)) == ("Resolved", whole)
    assert _ask("Ventas", said, (short, whole)) == ("Resolved", whole)


def test_a_name_read_across_a_pause_does_not_cover_the_shorter_one():
    for said in ("tell Class 7: morning is off", "tell Class 7, morning is off", "tell Class 7\nMorning is off"):
        assert _ask("Class 7 Morning", said, CLASSES) == ("Ambiguous", "Class 7 Morning", "Class 7")
        assert _ask("Turma 7", said, CLASSES) == ("Ambiguous", "Class 7", "Class 7 Morning")


def test_two_names_that_only_a_mark_tells_apart_are_told_by_the_one_typed_to_the_letter():
    both = ("Sales", "Sales 🚀")
    assert _ask("Sales", "tell sales that", both) == ("Resolved", "Sales")
    assert _ask("Sales 🚀", "tell Sales 🚀 that", both) == ("Resolved", "Sales 🚀")
    assert _ask("Sales", "tell Sales 🚀 that", both) == ("Ambiguous", "Sales", "Sales 🚀")
    assert _ask("Ventas", "tell Sales 🚀 that", both) == ("Resolved", "Sales 🚀")
    assert _ask("Sales 🚀", "tell *sales* that", both) == ("Ambiguous", "Sales 🚀", "Sales")      # neither was
    assert _ask("Sales 🚀", "tell Sales that Sales 🚀 moved", both) == ("Ambiguous", "Sales 🚀", "Sales")     # both


def test_a_name_with_no_word_in_it_is_typed_when_its_marks_are():
    fires = ("🔥", "🔥🔥", "Sales")
    assert _ask("🔥", "tell 🔥 that the room moved", fires) == ("Resolved", "🔥")
    assert _ask("Ventas", "tell 🔥🔥 that the room moved", fires) == ("Resolved", "🔥🔥")
    for query, answer in (("🔥🔥", ("🔥🔥", "🔥")), ("Sales", ("Sales", "🔥")), ("the group Sales", ("Sales", "🔥"))):
        assert _ask(query, "tell 🔥 that the room moved", fires) == ("Ambiguous", *answer)
    # beside a name with words they are what people put in a message
    for query in ("Sales", "the group Sales", "Ventas"):
        assert _ask(query, "tell Sales that the room moved 🔥", fires) == ("Resolved", "Sales")


# ── how much is read ─────────────────────────────────────────────────────────────────────

def test_a_message_that_is_too_long_is_not_read_and_nothing_is_sure():
    long = "tell Class 7 Morning" + " bla" * (MAX_SAID_WORDS - 4)
    assert _ask("Class 7 Morning", long, CLASSES) == ("Resolved", "Class 7 Morning")
    assert _ask("Class 7", long, CLASSES) == ("Ambiguous", "Class 7", "Class 7 Morning")
    for query, answer in (("Class 7", ("Close", "Class 7")), ("Class 7 Mornin", ("Close", "Class 7 Morning")),
                          ("Turma 7", ("NOT_FOUND",))):
        assert _ask(query, long + " bla", CLASSES) == answer


def test_a_name_of_many_words_is_seen_whole():
    long = "North " + "and South " * 12 + "Sales"
    assert _ask("Sales", f"tell {long} that", ("Sales", long)) == ("Ambiguous", "Sales", long)
    assert _ask(long, f"tell {long} that", ("Sales", long)) == ("Resolved", long)
    assert _ask("Sales", f"tell {long[:-6]} that sales are up", ("Sales", long)) == ("Resolved", "Sales")


@pytest.mark.parametrize("nothing", [None, "", "  ", "🚀", "?!"])
def test_nothing_typed_and_nothing_registered(nothing):
    assert _ask("Sales", nothing, SALES) == ("Resolved", "Sales")
    assert _ask(nothing, "tell Sales that", SALES) == ("Resolved", "Sales")
    assert _ask(nothing, nothing, SALES) == ("NOT_FOUND",)
    assert resolve_said("group", "Sales", None, said="tell Sales that") is NOT_FOUND


# ── over directories made at random ──────────────────────────────────────────────────────

WORDS = ["Class", "Team", "Sales", "Parents", "North", "South", "Morning", "Evening", "7", "8", "A", "B", "Help", "Notices"]
TELL = ["tell the group {d} that the room moved", "the room moved, tell the group {d}", "tell {d} that the room moved",
        "tell {d} that {o} moved", "the group {o} moved, tell {d}", "{d}: the class of {o} moved"]


def _directories(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        labels = {" ".join(rng.sample(WORDS, rng.randint(1, 3))) for _ in range(rng.randint(3, 9))}
        yield rng, _groups(*sorted(labels))


def test_with_nothing_typed_the_answers_are_those_of_the_query_alone():
    seen = set()
    for rng, directory in _directories(2_000, seed=3):
        label = rng.choice(directory).label
        for query in (label, label.lower(), label[:-1], label.split()[0], f"{label} Payroll", "g1", "Payroll"):
            found = resolve_said("group", query, directory, said="", kind_words=("group",))
            assert found == resolve_close("group", query, directory), query
            seen.add(type(found).__name__)
    assert seen == {"Resolved", "Ambiguous", "Close", "_NotFound"}


def test_the_destination_typed_whole_is_never_another_entry():
    """Written by the model as it is registered, it is the answer or the first name of a question."""
    counted = {"Resolved": 0, "Ambiguous": 0}
    for rng, directory in _directories(2_000, seed=4):
        there, other = rng.sample(directory, 2)
        said = rng.choice(TELL).format(d=rng.choice([there.label, there.label.lower()]), o=other.label)
        for query in (there.label, there.label.upper(), there.stable_id):
            kind, *labels = _ask(query, said, directory)
            assert kind in counted and there.label in labels, (query, said, kind, labels)
            alone = resolve_close("group", query, directory)
            assert labels[0] == there.label or isinstance(alone, Ambiguous), (query, said, labels)
            counted[kind] += 1
    assert min(counted.values()) > 100, counted


def test_a_longer_or_a_shorter_name_that_the_model_wrote_is_never_the_answer():
    """Only the destination is typed, whole, and the model wrote a name that contains it or is inside it."""
    asked = 0
    for rng, directory in _directories(2_000, seed=5):
        there = rng.choice(directory)
        for wrong in directory:
            a, b = f" {wrong.label} ", f" {there.label} "
            if wrong is there or not (a in b or b in a):
                continue
            for query in (wrong.label, f"the group {wrong.label}"):
                kind, *labels = _ask(query, f"tell {there.label} that the room moved", directory)
                assert kind == "Ambiguous", (query, there.label, kind, labels)
                # two names of the same words, in another order, were a question before the message was read
                assert there.label in labels or len({frozenset(label.split()) for label in labels}) == 1
                asked += 1
    assert asked > 1_000, asked


def test_one_name_typed_and_written_right_is_never_a_question():
    """However many of the other names are inside it, and wherever in it they stand."""
    asked = 0
    for rng, directory in _directories(2_000, seed=5):
        label = rng.choice(directory).label
        if isinstance(resolve_close("group", label, directory), Ambiguous):
            continue                                        # another entry has the same words
        for said in (f"tell the {label} group that the room moved", f"the room moved, tell the group {label.lower()}"):
            assert _ask(label, said, directory) == ("Resolved", label), (said, [c.label for c in directory])
        asked += 1
    assert asked > 1_000
