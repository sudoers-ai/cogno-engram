"""``names``: which entity a name IS, which ones it is only CLOSE to, and which ones a text wrote.

Every name here is invented.
"""

from __future__ import annotations

import difflib
import itertools
import random

import pytest

from cogno_engram import names
from cogno_engram.names import (
    CLOSE_NAME_MIN, MAX_NAME_WORDS, MAX_WORD_CHARS, NOT_FOUND, PREFILTER_BIGRAM_MIN,
    PUNCTUATION_SPLIT_KINDS, Ambiguous, Candidate, Close, Kind, Resolved, bigram_jaccard,
    close_matches, fold_name, maybe_close, name_token_set, name_tokens, names_written_in, resolve,
    resolve_close, said_spelling, single_written, token_ratio, word_diff, written_span)

PEOPLE = [Candidate("p1", "Belmira Quintal"), Candidate("p2", "Ana Beatriz Prado"),
          Candidate("p3", "Lívia Gonçalves")]
ROOMS = [Candidate("r1", "North Sales"), Candidate("r2", "South Sales"), Candidate("r3", "Class B3.12")]


# ── which one was named ──────────────────────────────────────────────────────────────────

def test_an_id_is_the_authority_and_no_name_overrides_it():
    twins = [Candidate("p9", "p1"), *PEOPLE]                  # somebody is NAMED like another's id
    assert resolve("person", "p1", twins) == Resolved("p1", "Belmira Quintal")


def test_a_first_name_never_reaches_a_longer_name():
    """The rule the module exists for: {ana} is a subset of {ana, beatriz, prado}, not equal."""
    assert resolve(Kind.PERSON, "Ana", PEOPLE) is NOT_FOUND
    assert resolve(Kind.PERSON, "Ana Beatriz", PEOPLE) is NOT_FOUND
    assert resolve(Kind.PERSON, "Ana Beatriz Prado Neto", PEOPLE) is NOT_FOUND


@pytest.mark.parametrize("typed", ["ana beatriz prado", "PRADO Ana Beatriz", "  Aná  Beatriz Prado "])
def test_the_full_name_is_the_person_in_any_order_case_and_accent(typed):
    assert resolve("person", typed, PEOPLE) == Resolved("p2", "Ana Beatriz Prado")


def test_two_people_of_one_name_are_asked_about_and_one_listed_twice_is_one():
    ana, other = Candidate("a", "Ana Prado"), Candidate("b", "ana prado")
    assert resolve("person", "Ana Prado", [ana, other]) == Ambiguous((ana, other))
    assert resolve("person", "Ana Prado", [ana, Candidate("a", "Prado Ana")]) == Resolved("a", "Ana Prado")
    nameless = Candidate("", "Ana Prado")                     # an empty id is NO id: two stay two
    assert resolve("person", "Ana Prado", [nameless, nameless]) == Ambiguous((nameless, nameless))


@pytest.mark.parametrize("nothing", ["", "   ", None])
def test_nothing_named_finds_nothing_even_beside_an_empty_label(nothing):
    assert resolve("person", nothing, [Candidate("", ""), *PEOPLE]) is NOT_FOUND
    assert resolve("person", "x", None) is NOT_FOUND
    assert repr(NOT_FOUND) == "NOT_FOUND"


def test_a_query_of_marks_alone_names_nobody():
    assert resolve("person", "́", [Candidate("p", "")]) is NOT_FOUND


def test_what_is_not_a_candidate_is_ignored_and_a_kind_with_a_typo_is_refused():
    assert resolve("person", "Belmira Quintal", ["Belmira Quintal", None, *PEOPLE]) == \
        Resolved("p1", "Belmira Quintal")
    with pytest.raises(ValueError):
        resolve("persom", "Ana", PEOPLE)
    with pytest.raises(ValueError):
        resolve_close("persom", "Ana", [])


# ── a name as words ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("typed", ["north-sales", "North‐Sales", "North‑Sales", "North–Sales",
                                   "north—sales", "north.sales", "north_sales", "North/Sales",
                                   "North, Sales", "(north) sales"])
def test_a_room_typed_with_punctuation_for_a_space_is_the_same_room(typed):
    assert name_tokens(typed) == ["north", "sales"]
    assert resolve("group", typed, ROOMS) == Resolved("r1", "North Sales")


def test_a_person_is_never_cut_at_punctuation():
    """A person lookup reads ids beside names; only a kind of the closed table is cut."""
    assert PUNCTUATION_SPLIT_KINDS == {Kind.GROUP}
    people = [Candidate("p1", "Ana Prado")]
    assert resolve("person", "ana-prado", people) is NOT_FOUND
    assert name_token_set("ana-prado x") == {"ana-prado", "x"}


def test_an_email_the_apostrophe_and_a_dot_between_digits_stay_whole():
    assert name_tokens("belmira.q@example.com") == ["belmira.q@example.com"]
    assert name_tokens("O'Neil") == ["o'neil"]
    assert name_tokens("Class B3.12 v.2") == ["class", "b3.12", "v", "2"]


def test_the_fold_of_a_name_strips_accents_and_case_and_nothing_else():
    assert fold_name("  LÍVIA   Gonçalves ") == "livia goncalves"
    assert fold_name("Straße Øst") == "strasse øst"
    assert fold_name(None) == ""


# ── which names did a text write ─────────────────────────────────────────────────────────

def test_the_longest_name_written_wins_and_a_part_of_a_word_is_no_name():
    registered = ["Sales", "North Sales", "North", "Painting"]
    assert names_written_in("tell the north-sales team", registered) == ["North Sales"]
    assert names_written_in("the northern road", registered) == []
    assert names_written_in("sales, and painting?", registered) == ["Sales", "Painting"]
    assert names_written_in(None, [None, "", *registered]) == []


def test_the_words_of_a_name_must_be_together_and_whole():
    assert names_written_in("north of the sales floor", ["North Sales"]) == []
    assert names_written_in("north", ["North Sales"]) == []
    assert names_written_in("north north sales", ["North Sales"]) == ["North Sales"]


def test_only_one_name_written_is_an_answer():
    assert single_written("ask Lívia", ["Livia", "Bruno"]) == "Livia"
    assert single_written("ask Lívia and Bruno", ["Livia", "Bruno"]) is None
    assert single_written("ask them", ["Livia", "Bruno"]) is None


@pytest.mark.parametrize("text, name, written", [
    ("ask Lívia Gonçalves?", "livia goncalves", "Lívia Gonçalves"),
    ("(north–sales) now", "North Sales", "north–sales"),
    ("the painting?", "Painting", "painting"),
    ("Ana Ana Prado", "ana prado", "Ana Prado"),
])
def test_the_span_is_what_was_written_in_the_original_text(text, name, written):
    start, end = written_span(text, name)
    assert text[start:end] == written


def test_no_span_where_nothing_was_written():
    assert written_span("ask somebody", "Lívia") is None
    assert written_span("ask somebody", "") is None
    assert written_span(None, "Lívia") is None


# ── the spelling its owner wrote ─────────────────────────────────────────────────────────

def test_the_accents_and_the_case_come_back_from_what_was_said():
    assert said_spelling("oi, me chamo João da Silva!", "Joao da Silva") == "João da Silva"


def test_a_near_spelling_comes_back_when_it_is_the_only_one():
    assert said_spelling("meu nome é Vitória", "Victoria") == "Vitória"
    assert said_spelling("a Vitória e a Vittoria", "Victoria") == "Victoria"        # two: no guess
    assert said_spelling("a Vitória, sim, a Vitória", "Victoria") == "Vitória"      # one, twice


def test_the_exact_fold_wins_over_a_near_one():
    assert said_spelling("a Vitória é irmã da VICTORIA", "Victoria") == "VICTORIA"


@pytest.mark.parametrize("said", ["", None, "quero mudar meu nome", "Ana"])
def test_a_name_nobody_said_stays_as_it_came(said):
    assert said_spelling(said, "John Doe") == "John Doe"
    assert said_spelling("anything", None) == ""


# ── close: offered, never acted on ───────────────────────────────────────────────────────

def test_the_cut_off_sits_where_its_comment_says():
    def one(a, b):
        return round(token_ratio([a], [b]), 2)
    assert (one("rafael", "rafaela"), one("luis", "luisa"), one("marcos", "marcus")) == (0.92, 0.89, 0.83)
    assert one("marcos", "marcus") < CLOSE_NAME_MIN < one("luis", "luisa")


def test_the_ratio_does_not_punish_a_label_for_names_nobody_said():
    assert token_ratio(["ana"], ["ana", "beatriz", "prado"]) == 1.0
    assert token_ratio(["ana", "beatriz", "prado"], ["ana"]) < CLOSE_NAME_MIN
    assert token_ratio([], ["ana"]) == token_ratio(["ana"], []) == 0.0


def test_proximity_answers_close_and_never_resolved():
    assert resolve_close("person", "Belmira Quintall", PEOPLE) == Close((PEOPLE[0],))
    assert resolve_close("group", "nort-sales", ROOMS) == Close((ROOMS[0],))
    assert resolve_close("group", "Klass B3.12", ROOMS) == Close((ROOMS[2],))
    assert resolve_close("person", "Zuleica", PEOPLE) is NOT_FOUND


def test_the_order_is_id_then_exact_name_then_proximity():
    near = [Candidate("x", "Livia Goncalvez"), *PEOPLE]
    assert resolve_close("person", "p3", near) == Resolved("p3", "Lívia Gonçalves")
    assert resolve_close("person", "livia goncalves", near) == Resolved("p3", "Lívia Gonçalves")


def test_the_best_match_comes_first_and_a_tie_keeps_the_order_given():
    def texts(entry):
        return (entry, "")
    assert [e for _, e in close_matches(["quintal"], ["quintall", "quintal", "zzz"], texts)] == \
        ["quintal", "quintall"]
    assert [e for _, e in close_matches(["luis"], ["luisa", "luiso"], texts)] == ["luisa", "luiso"]


def test_a_text_that_may_be_an_id_is_cut_at_whitespace_only():
    assert close_matches(["prado"], ["ana-prado-77"], lambda t: (t,)) == []


def test_a_word_diff_says_what_moved():
    ratio, moved = word_diff(["a", "b", "c"], ["a", "x", "c"])
    assert round(ratio, 2) == 0.67 and moved == [("replace", 1, 2, 1, 2)]
    assert word_diff(["a"], ["a"]) == (1.0, [])


# ── the pre-filter may skip work, never a match ──────────────────────────────────────────

def test_the_prefilter_never_drops_a_pair_of_tokens_the_decision_accepts():
    """Exhaustive over a small alphabet: the cut must stay under the lowest Jaccard any accepted
    pair has. Raising it, or moving it to another axis, turns this red."""
    tokens = ["".join(t) for size in range(1, 6) for t in itertools.product("abc", repeat=size)]
    accepted = [(a, b) for a in tokens for b in tokens if a <= b and token_ratio([a], [b]) >= CLOSE_NAME_MIN]
    assert len(accepted) > len(tokens), "the corpus reaches no near pair, only equal ones"
    lowest = min(bigram_jaccard(a, b) for a, b in accepted)
    assert PREFILTER_BIGRAM_MIN < 0.25 <= lowest


def test_the_prefilter_never_drops_a_search_the_decision_accepts():
    """Over whole names, where the MEAN can pass with one token close to nothing: a filter that asked
    ALL tokens to be close would drop these."""
    rng = random.Random(7)
    words = ["ana", "beatriz", "prado", "quintal", "livia", "goncalves", "almeida", "trindade", "rui"]
    accepted = 0
    for _ in range(6000):
        label = rng.sample(words, 4)
        wanted = [w if rng.random() < .8 else rng.choice(words) for w in label]
        at = rng.randrange(4)
        wanted[at] = wanted[at][:-1] or "x"
        if token_ratio(wanted, label) >= CLOSE_NAME_MIN:
            accepted += 1
            assert maybe_close(wanted, label)
    assert accepted > 100
    surnames = ["quintal", "almeida", "trindade", "prado", "goncalves", "beatriz"]
    assert token_ratio(["xxx", *surnames], ["rui", *surnames]) >= CLOSE_NAME_MIN
    assert maybe_close(["xxx", *surnames], ["rui", *surnames])
    assert not maybe_close(["xxx"], ["rui", *surnames])


def test_the_prefilter_answers_no_for_nothing_and_compares_single_letters():
    assert not maybe_close([], ["ana"]) and not maybe_close(["ana"], [])
    assert bigram_jaccard("", "ana") == 0.0 and bigram_jaccard("a", "a") == 1.0


# ── how much of a search proximity reads ─────────────────────────────────────────────────

class _Counting(difflib.SequenceMatcher):
    pairs: "list[tuple[int, int]]" = []

    def __init__(self, isjunk=None, a="", b="", autojunk=True):
        self.pairs.append((len(a), len(b)))
        super().__init__(isjunk, a, b, autojunk)


@pytest.fixture
def pairs(monkeypatch):
    monkeypatch.setattr(_Counting, "pairs", [])
    monkeypatch.setattr(difflib, "SequenceMatcher", _Counting)
    return _Counting.pairs


def test_a_message_typed_as_a_name_costs_what_a_long_name_does(pairs):
    words = 1_200
    assert resolve_close("person", " ".join(["belmirax"] * words), PEOPLE[:1]) == Close((PEOPLE[0],))
    assert len(pairs) == MAX_NAME_WORDS * 2                  # each word against the two of the label
    pairs.clear()
    assert resolve_close("group", "-".join(["northx"] * words), ROOMS[:1]) == Close((ROOMS[0],))
    assert len(pairs) == MAX_NAME_WORDS * 2
    pairs.clear()
    assert resolve_close("person", "belmira" * words, PEOPLE[:1]) is NOT_FOUND
    assert pairs and max(a for a, _ in pairs) == MAX_WORD_CHARS


def test_a_name_put_back_from_a_message_is_compared_only_when_it_is_the_size_of_a_name(pairs):
    long = " ".join(["Belmirax"] * (MAX_NAME_WORDS + 1))
    assert said_spelling("Belmiray " * 40, long) == long and not pairs
    assert said_spelling("belmira" * 40, "belmirax" * 40) == "belmirax" * 40 and not pairs
    assert said_spelling("Eu sou a Vitória", "Victoria") == "Vitória" and pairs


def test_a_name_within_the_limits_is_read_whole():
    """The last word and the last letter count, at the limits, and past them only proximity stops."""
    words = [a + b for a in "bdfg" for b in ("ela", "ora", "ima", "une")]
    assert len(words) == MAX_NAME_WORDS
    full = " ".join(words)
    label = [Candidate("p", full)]
    assert resolve_close("person", full[:-1] + "x", label) == Close(tuple(label))
    score = close_matches([*words[:-1], "zzzz"], [full], lambda t: (t,))[0][0]
    assert score == (MAX_NAME_WORDS - 1) / MAX_NAME_WORDS
    word = "ab" * (MAX_WORD_CHARS // 2)
    assert close_matches([word[:-1] + "z"], [word], lambda t: (t,))[0][0] < 1.0
    longer = f"{full} {full.upper()}x"                       # past the limit the exact name still wins
    assert resolve("person", longer, [Candidate("q", longer)]) == Resolved("q", longer)
    assert resolve_close("person", longer + "y", [Candidate("q", longer)]) == Close((Candidate("q", longer),))


def test_the_public_names_are_the_ones_the_module_declares():
    assert all(hasattr(names, n) for n in names.__all__)
