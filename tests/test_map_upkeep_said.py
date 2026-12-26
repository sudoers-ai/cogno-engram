"""``map_upkeep.said``: what one message of a person proves, and when it cannot be told."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from cogno_engram.map_upkeep import HeardTurns, ProofRules, UpkeepRefused, said_filter, said_together
from cogno_engram.map_upkeep.said import Ends, is_sameness, name_is, said_words, words

from map_upkeep_support import MEDIA, same_folded

TYPED = ProofRules(None, same_folded)
STRICT = ProofRules(None)
TODAY = ProofRules(None, same_folded, judge_unreadable=True)


def told(source, target, contact, *messages, rules=TYPED):
    """The three answers there are: ``True``, ``False`` and ``None`` (it cannot be told)."""
    return Ends(source, target, contact, rules).said_in_any(Ends.message(m, rules) for m in messages)


# ── a name against a label ───────────────────────────────────────────────────────────────

def test_with_no_search_only_the_same_name_is_the_name():
    assert name_is(None, "Ada Quill", "Ada Quill") is True
    for other in ("ada quill", "Ada  Quill", "Ada", "Ada Quill "):
        assert name_is(None, "Ada Quill", other) is False
    assert name_is(None, " ", " ") is False and name_is(None, "", "") is False


def test_a_look_alike_is_neither_yes_nor_no():
    assert name_is(same_folded, "Ada Quill", "ADA QUILL") is True
    assert name_is(same_folded, "Ada Quill", "Ada") is None
    assert name_is(same_folded, "Ada Quill", "Ben Osei") is False


@pytest.mark.parametrize("answer", [
    None, 7, SimpleNamespace(options=[]), SimpleNamespace(chosen=None), SimpleNamespace(chosen=None, options=None),
    SimpleNamespace(chosen="Ada Quill", options=[])], ids=["none", "number", "no chosen", "no options",
                                                          "options is none", "chosen has no id"])
def test_a_search_that_answers_something_else_is_a_refusal(answer):
    with pytest.raises(UpkeepRefused) as refused:
        name_is(lambda query, entries, said="": answer, "Ada Quill", "ada")
    assert refused.value.reason == "unreadable"


def test_a_search_that_breaks_is_a_refusal_that_quotes_nobody():
    def broken(query, entries, said=""):
        raise LookupError(f"no such person: {query}")

    with pytest.raises(UpkeepRefused) as refused:
        name_is(broken, "Ada Quill", "ada")
    assert "Ada" not in str(refused.value) and refused.value.__suppress_context__


def test_a_blank_name_and_a_blank_label_are_nobodys_and_no_search_is_asked():
    def sure(query, entries, said=""):
        return SimpleNamespace(chosen=SimpleNamespace(id=entries[0][0]), options=[])

    assert name_is(sure, "Ada", "ada") is True
    for name, label in ((" ", "Ada"), ("Ada", " "), ("", ""), (" ", " ")):
        assert name_is(sure, name, label) is False


def test_a_search_is_sure_only_of_the_entry_it_was_given():
    def elsewhere(query, entries, said=""):
        return SimpleNamespace(chosen=SimpleNamespace(id="another"), options=[])

    assert name_is(elsewhere, "Ada Quill", "ada") is None


# ── one message ──────────────────────────────────────────────────────────────────────────

def test_both_ends_have_to_be_in_one_message():
    assert told("Ben Osei", "Carla Moss", "Ada Quill", "ben osei and CARLA MOSS are cousins") is True
    assert told("Ben Osei", "Carla Moss", "Ada Quill", "Ben Osei called", "Carla Moss too") is False
    assert told("Ben Osei", "Carla Moss", "Ada Quill") is False


@pytest.mark.parametrize("message", ["Benedict Oseiman and Carla Moss", "Osei Ben and Carla Moss",
                                     "Ben and Osei and Carla Moss", "Ben Osei and Carla"])
def test_an_end_is_looked_for_whole(message):
    assert told("Ben Osei", "Carla Moss", "Ada Quill", message) is False


def test_the_speaker_is_excused_and_nobody_else():
    assert told("Ada Quill", "Ben Osei", "Ada Quill", "Ben Osei is my cousin") is True
    assert told("Ben Osei", "ada quill", "Ada Quill", "Ben Osei is my cousin") is True
    assert told("Ada Quill", "Ben Osei", "Ada Quill", "my cousin called") is False
    assert told("Ada Quill", "Ben Osei", "Carla Moss", "Ben Osei is my cousin") is False


def test_when_both_ends_are_the_speaker_both_have_to_be_written():
    assert told("Ada Quill", "ADA QUILL", "Ada Quill", "it is me") is False
    assert told("Ada Quill", "ADA QUILL", "Ada Quill", "I am Ada Quill") is True


def test_two_spellings_of_the_speaker_are_both_looked_for():
    def sure(query, entries, said=""):
        return SimpleNamespace(chosen=SimpleNamespace(id=entries[0][0]), options=[])

    rules = ProofRules(None, sure)
    for ends in (("Ada Quill", "Addie"), ("Addie", "Ada Quill")):
        assert told(*ends, "Ada Quill", "Addie here", "I am Ada Quill", rules=rules) is False
        assert told(*ends, "Ada Quill", "Addie is Ada Quill", rules=rules) is True


def test_an_end_that_may_be_the_speaker_leaves_it_open_only_where_it_matters():
    assert told("Ada", "Ben Osei", "Ada Quill", "Ben Osei is my cousin") is None
    assert told("Ada", "Ben Osei", "Ada Quill", "nothing of the sort") is False
    assert told("Ada", "Ben Osei", "Ada Quill", "Ada and Ben Osei") is True
    # One message leaves it open, another settles it.
    assert told("Ada", "Ben Osei", "Ada Quill", "Ben Osei is here", "Ada and Ben Osei") is True
    assert told("Ada", "Ben Osei", "Ada Quill", "Ada and Ben Osei", "Ben Osei is here") is True
    assert told("Ada", "Ben Osei", "Ada Quill", "Ben Osei is here", "good morning") is None


def test_with_no_search_a_shared_word_is_a_doubt():
    assert told("Ada Quill", "Ben Osei", "Ada Quill", "Ben Osei is here", rules=STRICT) is True
    assert told("Ada", "Ben Osei", "Ada Quill", "Ben Osei is here", rules=STRICT) is None
    assert told("Carla Moss", "Ben Osei", "Ada Quill", "Ben Osei is here", rules=STRICT) is False


def test_with_a_search_that_says_no_a_shared_word_is_no_doubt():
    def never(query, entries, said=""):
        return SimpleNamespace(chosen=None, options=[])

    assert told("Ada", "Ben Osei", "Ada Quill", "Ben Osei is here", rules=ProofRules(None, never)) is False


def test_a_speaker_with_no_name_cannot_be_excused_and_it_cannot_be_told():
    for nobody in ("", "  ", "!!"):
        assert told("Ada Quill", "Ben Osei", nobody, "Ben Osei is my cousin") is None
        assert told("Ada Quill", "Ben Osei", nobody, "Ada Quill and Ben Osei") is True
        assert told("Ada Quill", "Ben Osei", nobody, "good morning") is False
        assert told("Ada Quill", "Ben Osei", nobody, "Ben Osei is my cousin", rules=TODAY) is False


def test_an_end_with_no_word_cannot_be_looked_for():
    assert told("!!!", "Ben Osei", "Ada Quill", "!!! Ben Osei") is None
    assert told("Ben Osei", "—", "Ada Quill") is None
    assert told("!!!", "Ben Osei", "Ada Quill", "!!! Ben Osei", rules=TODAY) is False


def test_one_message_says_nothing_of_an_end_with_no_word():
    for line in ("Ben Osei is here", "", "!!!"):
        assert Ends("!!!", "Ben Osei", "Ada Quill", TYPED).said_in(Ends.message(line, TYPED)) is None


@pytest.mark.parametrize("almost", [1, "yes", "False"])
def test_only_the_literal_true_judges_the_unreadable(almost):
    assert told("!!!", "Ben Osei", "Ada Quill", rules=ProofRules(None, judge_unreadable=almost)) is None


def test_said_together_is_true_only_when_it_is_certain():
    def ask(contact, message):
        return said_together("Ada", "Ben Osei", [said_words(message, TYPED)], contact, rules=TYPED)

    assert ask("Ada Quill", "Ada and Ben Osei") is True
    assert ask("Ada Quill", "Ben Osei is my cousin") is False       # it may be her: not certain
    assert ask("", "Ben Osei is my cousin") is False


# ── what a model read off an attachment ──────────────────────────────────────────────────

def test_what_a_model_read_off_an_attachment_was_not_said():
    rules = ProofRules(MEDIA, same_folded)
    text = "look at this [attachment read: Ben Osei and Carla Moss on a beach] Ben Osei"
    assert said_words(text, rules) == ("look", "at", "this")
    assert told("Ben Osei", "Carla Moss", "Ada Quill", text, rules=rules) is False
    assert told("Ben Osei", "Carla Moss", "Ada Quill", text) is True      # the caller said: no marks


@pytest.mark.parametrize("mark", [re.compile(""), re.compile("x*"), "[attachment", 7], ids=str)
def test_a_mark_that_is_found_in_nothing_is_refused(mark):
    with pytest.raises(ValueError):
        ProofRules(mark)


def test_the_mark_has_no_default():
    with pytest.raises(TypeError):
        ProofRules()


def test_words_are_folded():
    assert words("  Olá, ZOÉ—Quill! 2 ") == ("ola", "zoe", "quill", "2")
    assert words(None) == () and words(0) == ()


# ── the filter of an extraction ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("relation", ["IS", "same person", "Same-As", "alias_of", " is "])
def test_sameness_is_read_in_any_spelling(relation):
    assert is_sameness(relation) is True


@pytest.mark.parametrize("relation", ["", None, "ISSUES", "SAME_TEAM", "KNOWS"], ids=str)
def test_and_nothing_else_is_sameness(relation):
    assert is_sameness(relation) is False


class Store:
    name = "the store"

    def __init__(self, *turns):
        self.turns = [SimpleNamespace(user_input=text, feedback=mark) for text, mark in turns]

    async def load_turns(self, session_id, *, scope=""):
        return self.turns


async def test_the_filter_reads_the_window_the_extraction_reads():
    heard = HeardTurns(Store(("Ben Osei and Carla Moss", 0), ("Ben Osei likes chess", -1), ("one", 1), ("two", 0)),
                       2, rules=TYPED)
    assert heard.name == "the store"                      # everything else is the store's own
    assert len(await heard.load_turns("s", scope="acme/ada")) == 4
    assert heard.messages == [("one",), ("two",)]
    wide = HeardTurns(Store(("Ben Osei and Carla Moss", 0), ("Ben Osei likes chess", -1)), 9, rules=TYPED)
    await wide.load_turns("s")
    keep = said_filter(lambda *edge: True, wide, "Ada Quill", rules=TYPED)
    assert keep("Ben Osei", "Carla Moss", "KNOWS") is True
    assert keep("Ben Osei", "chess", "LIKES") is False    # a disliked turn proves nothing
    assert keep("Ben Osei", "Carla Moss", "SAME_AS") is False
    assert keep("Ben Osei", "Carla Moss", "TALKED_TO") is False


async def test_the_filter_keeps_out_what_it_cannot_judge(caplog):
    heard = HeardTurns(Store(("Ben Osei and Carla Moss", 0)), 9, rules=TYPED)
    await heard.load_turns("s")

    def breaks(*edge):
        raise ValueError("Ben Osei")

    edge = "Ben Osei", "Carla Moss", "KNOWS"
    for rule in (breaks, lambda *e: None, lambda *e: 1, lambda *e: False):
        assert said_filter(rule, heard, "Ada Quill", rules=TYPED)(*edge) is False
    caplog.set_level("DEBUG", logger="cogno_engram.map_upkeep")
    said_filter(breaks, heard, rules=TYPED)(*edge)
    assert "event=graph_edge_not_judged error=ValueError" in caplog.text and "Ben" not in caplog.text


@pytest.mark.parametrize("window", [0, -1, True, 2.0, None], ids=str)
def test_a_window_is_a_whole_number(window):
    with pytest.raises(ValueError):
        HeardTurns(Store(), window, rules=TYPED)
    HeardTurns(Store(), 1, rules=TYPED)
