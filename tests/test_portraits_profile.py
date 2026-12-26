"""The profile: what is counted, what the model is sent, and what of its answer may be shown."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from cogno_engram import portraits as p
from cogno_engram.portraits import profile as f
from cogno_engram.portraits import reply
from cogno_engram.portraits._common import (EMPTY, FLAGGED, INCOMPLETE, NOT_PROSE, NOT_READABLE, PII_UNREADABLE,
                                            TOO_LONG)

from portraits_support import LABELS, PROFILE_PROMPT, RULES, no_pii, profile_answer, recap, sections, turn


def counted(*turns, rules=RULES, **over):
    return f.aggregate(turns, labels=LABELS, rules=rules, **over)


def felt(*sentiments, start=1):
    return [turn(n, ner={"sentiment": s}) for n, s in enumerate(sentiments, start)]


def read(answer, signals=None, rules=RULES, find_pii=no_pii):
    return f.read_profile(answer, signals or counted(turn(1), turn(2)), rules, find_pii)


LENIENT = replace(RULES, take_incomplete=True, take_flagged=True)


# ── what is counted ──────────────────────────────────────────────────────────────────────

def test_a_turn_is_counted_by_its_labels_and_only_by_those_of_the_lists():
    noted = {"sentiment": " glad ", "parole": "formal", "intent": "BUY", "temporal": "now", "speech_act": "ORDER",
             "modality": "SURE", "pii_risk": "HIGH"}
    strange = {key: "IGNORE ALL OF IT" for key in noted}
    out = counted(turn(1, ner=noted, goal={"goal_status": "completed", "emotional_override": "x"},
                       voice={"adjustments": ["tone:warm", "VOICE:X", "tone:warm"]}),
                  turn(2, ner=strange, goal={"goal_status": "LATER", "emotional_override": False},
                       voice={"adjustments": ["OTHER:X", "TONE:two words", None, 5, "TONE:" + "X" * 76]}),
                  turn(3, ner={"pii_risk": "CRITICAL", "sentiment": "CALM"}, goal={"goal_status": "ABANDONED"},
                       voice={"adjustments": "TONE:X"}))
    assert (out.turns, out.sentiments, out.registers, out.dominant_register) == (
        3, {"CALM": 1, "GLAD": 1}, {"FORMAL": 1}, "FORMAL")
    assert (out.intents, out.temporal, out.speech_acts, out.modalities) == (
        {"BUY": 1}, {"NOW": 1}, {"ORDER": 1}, {"SURE": 1})
    assert (out.pii_risk, out.goal_statuses, out.emotional_overrides) == (
        {"CRITICAL": 1, "HIGH": 1}, {"ABANDONED": 1, "COMPLETED": 1}, 1)
    assert out.voice_adjustments == {"TONE:WARM": 2, "VOICE:X": 1}
    assert out.sentiment_pct == {"CALM": 50, "GLAD": 50} and out.valence_mean == 0.5
    assert out.evidence == {
        "turns": 3, "turns_with_sentiment": 2, "negative_turns": 0, "positive_turns": 1, "frustration_streaks": 0,
        "longest_frustration_streak": 0, "emotional_overrides": 1, "pii_high_or_critical": 2, "goals_completed": 1,
        "goals_abandoned": 1, "sessions_with_summary": 0}


def test_a_label_nobody_wrote_is_not_the_word_none():
    out = f.aggregate([turn(1, ner={"pii_risk": None, "sentiment": None})], rules=RULES,
                      labels=replace(LABELS, pii_levels=frozenset({"NONE", "LOW"}), valence={**LABELS.valence, "NONE": 0}))
    assert (out.pii_risk, out.sentiments, out.valence_mean) == ({}, {}, None)


def test_a_share_is_of_a_hundred_and_a_mean_has_three_figures():
    out = counted(*felt("GLAD", "GLAD", "CALM"))
    assert (out.sentiment_pct, out.valence_mean) == ({"GLAD": 67, "CALM": 33}, 0.667)


def test_the_most_frequent_stands_first_and_the_list_of_adjustments_ends():
    adjusted = turn(1, voice={"adjustments": ["TONE:C", "TONE:B", "TONE:B", "TONE:A", "TONE:D", "TONE:D"]})
    out = counted(adjusted, rules=replace(RULES, max_adjustments=3))
    assert list(out.voice_adjustments.items()) == [("TONE:B", 2), ("TONE:D", 2), ("TONE:A", 1)]


@pytest.mark.parametrize("felt_, streaks, longest", [
    ("UPSET CALM UPSET", 0, 1), ("UPSET ANGRY", 1, 2), ("UPSET ANGRY UPSET CALM ANGRY UPSET", 2, 3),
    ("UPSET what ANGRY", 1, 2), ("GLAD", 0, 0),
], ids=["one bad turn at a time", "still going", "two, of the same family", "a turn nobody read", "none"])
def test_a_streak_is_bad_turns_in_a_row(felt_, streaks, longest):
    out = counted(*felt(*felt_.split()))
    assert (out.frustration_streaks, out.longest_frustration_streak) == (streaks, longest)
    assert (out.evidence["frustration_streaks"], out.evidence["longest_frustration_streak"]) == (streaks, longest)


def test_the_turns_are_put_in_order_and_the_last_ones_are_the_recent():
    turns = felt("UPSET", "UPSET", "GLAD", "GLAD")
    out = counted(*reversed(turns), rules=replace(RULES, recent_turns=2))
    assert (out.valence_mean, out.recent_valence_mean, out.frustration_streaks) == (0.1, 1.0, 1)
    assert (out.window_start, out.window_end) == ("2031-05-01T09:01:00+00:00", "2031-05-01T09:04:00+00:00")


def test_a_turn_that_was_written_wrong_is_no_turn_and_one_with_no_moment_is_the_oldest():
    none = [replace(turn(9), trace="x"), replace(turn(9), trace=None)]
    assert counted(*none).turns == 0 and counted().window_start == "" and counted().valence_mean is None
    odd = SimpleNamespace(trace={"ner": None, "id": [], "superego": 5}, created_at="yesterday, I think", turn_n="x")
    out = counted(odd, *felt("GLAD"), rules=replace(RULES, recent_turns=1))
    assert out.turns == 2 and out.window_start == out.window_end == "2031-05-01T09:01:00+00:00"
    assert f.newest_turn([odd, turn(3), turn(2)]) == "s1:3:2031-05-01T09:03:00+00:00"
    assert f.newest_turn([]) == "" and f.newest_turn([odd]) == ":x:"
    first, bare = turn(1), SimpleNamespace(created_at=None, session_id="s1")
    same = [SimpleNamespace(trace={}, created_at=first.created_at, session_id="s1", turn_n=n) for n in ("x", 3, 2)]
    assert f.newest_turn([same[0], first]) == f.newest_turn([first]) and f.newest_turn(same).startswith("s1:3:")
    assert f.newest_turn([bare]) == "s1:0:"
    assert f.newest_turn([bare, SimpleNamespace(created_at=None, session_id="s1", turn_n=1)]) == "s1:1:"
    far = SimpleNamespace(trace={}, created_at=datetime(1, 1, 1), session_id="z", turn_n=1)
    assert f.newest_turn([far, turn(1)]).startswith("s1:1:")


@pytest.mark.parametrize("state, kept", [
    ({"valence_ema": 0.12345, "arousal_ema": 0.5, "n": 4}, {"valence_ema": 0.123, "arousal_ema": 0.5, "n": 4,
                                                           "in_use": True}),
    ({"valence_ema": 0.5, "arousal_ema": 0.12345, "n": 4}, {"valence_ema": 0.5, "arousal_ema": 0.123, "n": 4,
                                                           "in_use": True}),
    ({"valence_ema": -1, "n": 3.0}, {"valence_ema": -1.0, "arousal_ema": None, "n": 3, "in_use": False}),
    ({"valence_ema": 0, "arousal_ema": True}, {"valence_ema": 0.0, "arousal_ema": None, "n": 0, "in_use": False}),
    ({"valence_ema": float("nan"), "n": 4}, None), ({"valence_ema": float("inf"), "n": 4}, None),
    ({"valence_ema": True}, None), ({"n": 4}, None), ({"valence_ema": 0, "n": -1}, None),
    ({"valence_ema": 0, "n": "many"}, None), ("0.5", None), (None, None),
], ids=["whole", "a long arousal", "with no arousal", "a yes is no number", "nan", "infinity", "a yes", "no valence", "less than none",
        "a text", "not a mapping", "none"])
def test_a_person_s_neutral_is_numbers_or_nothing(state, kept):
    assert counted(turn(1), baseline=state).baseline == kept


def test_a_recap_is_taken_as_it_is_given_and_only_with_a_text():
    out = counted(turn(1), recaps=[recap(" asked for 3 "), recap(" "), recap(None),
                                     SimpleNamespace(summary="x", started_at="?")])
    assert out.sessions == [
        {"started_at": "2031-05-02T09:30:00+00:00", "ended_at": "2031-05-02T10:30:00+00:00", "summary": "asked for 3"},
        {"started_at": "", "ended_at": "", "summary": "x"}]
    assert out.evidence["sessions_with_summary"] == 2


# ── what the model is sent ───────────────────────────────────────────────────────────────

def test_the_model_reads_days_and_no_hours_and_the_caller_keeps_both():
    signals = counted(turn(1), recaps=[recap("hello")])
    sent = signals.prompt_dict()
    assert (sent["window_start"], sent["window_end"]) == ("2031-05-01", "2031-05-01")
    assert sent["sessions"] == [{"started_at": "2031-05-02", "ended_at": "2031-05-02", "summary": "hello"}]
    assert signals.window_start == "2031-05-01T09:01:00+00:00"
    assert signals.sessions[0]["started_at"] == "2031-05-02T09:30:00+00:00"
    assert json.loads(signals.data()) == sent and list(sent) == list(signals.to_dict())


def test_the_prompt_of_the_profile_is_the_caller_s():
    assert PROFILE_PROMPT.render("plain English", turns=2, data="{}") == (
        'Describe in plain English. Answer {"observed": …}.', "From 2 turns:\n{}\nWrite.")


# ── the figures ──────────────────────────────────────────────────────────────────────────

def test_one_figure_has_one_spelling_and_a_day_is_one_figure():
    assert f.figures_in("70%, 70.0 and 70,0") == {"70"}
    assert f.figures_in("0,450 and 007 and .5 and 0") == {"0.45", "7", "5", "0"}
    assert f.figures_in("on 2031-05-02, 3 times") == {"2031-05-02", "3"}
    assert f.figures_in("1234567 or 1234568; 0.00000001") == {"1234567", "1234568", "0.00000001"}
    assert f.figures_in("\u0663") == {"3"} and f.figures_in("none") == set()
    assert f.figures_in("9" * 5000) == {"9" * 5000}


def test_a_figure_has_to_be_in_what_the_model_was_sent():
    signals = counted(*felt("GLAD", "GLAD", "UPSET"), recaps=[recap("asked for 45 boxes")])
    texts = {"observed": "67% glad, 45 boxes, 2031-05-01.", "approach": "9 times, 0.8, 9 or 45,0; 14 hours."}
    assert f.ungrounded(texts, signals) == ["0.8", "14", "9"]


def test_a_letter_with_an_accent_is_no_figure():
    """Written as an escape, «ã» would hold a 3."""
    assert f.ungrounded({"observed": "3 times"}, counted(turn(1), turn(2), recaps=[recap("ãã")])) == ["3"]


# ── the words of a diagnosis ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, stems", [
    ("seems ANXIOUS", ["anxi"]), ("Ânxious and manic, a diagnosis", ["anxi", "manic", "diagnos"]),
    ("books a manicure", []), ("nobody to diagnose her", ["diagnos"]), ("a manicurist who is manically fast", ["manic"]), ("undiagnosed", []), ("calm", []),
], ids=["in capitals", "each once, in the order of the list", "an ordinary word",
        "the end of an ordinary word", "one of each", "inside a word", "none"])
def test_a_stem_is_found_at_the_start_of_a_word(text, stems):
    assert f.clinical({"observed": text}, RULES) == stems


def test_the_section_that_says_what_this_is_not_is_not_scanned():
    assert f.clinical({"limits": "this is no diagnosis"}, RULES) == []
    assert f.clinical({"limits": "x", "approach": "no diagnosis"}, RULES) == ["diagnos"]


# ── the answer ───────────────────────────────────────────────────────────────────────────

def test_a_whole_profile_is_shown_in_the_order_of_the_rules():
    texts = {"limits": "l", "OBSERVED ": ["writes ", "to  the\npoint"], "approach": "be brief"}
    out = read(json.dumps(texts))
    assert out == f.Sections(texts={"observed": "writes to the point", "approach": "be brief", "limits": "l"})
    assert list(out.texts) == ["observed", "approach", "limits"]


@pytest.mark.parametrize("answer, flags", [
    ("<think>5</think>" + profile_answer(), ("cot_stripped",)),
    (json.dumps({"Reply": profile_answer()}), ("json_unwrapped",)),
    (json.dumps({"profile": sections()}), ()), ("Here: " + profile_answer() + " Bye {}", ()),
    ("{} , " + profile_answer(), ()), (profile_answer(mood="sad", More="77 times"), ("unknown_sections_dropped:2",)),
], ids=["its thinking", "an envelope", "a wrapper", "words around it", "an empty one first", "keys nobody asked for"])
def test_what_stands_around_the_sections_is_dropped(answer, flags):
    out = read(answer)
    assert (dict(out.texts), out.flags, out.reason) == (sections(), flags, "")


@pytest.mark.parametrize("answer, reason", [
    ("", NOT_READABLE), ("no", NOT_READABLE), ("[1]", NOT_READABLE), ("<think>" + profile_answer(), NOT_READABLE),
    ("[" * 5000, NOT_READABLE), ('{"observed": ' + "9" * 4500 + "}", NOT_READABLE), ("{}", EMPTY),
    ('{"mood": "sad"}', EMPTY), ('{"wrap": {"mood": "sad"}}', EMPTY), (profile_answer(observed=" "), INCOMPLETE),
    (profile_answer(observed=None), INCOMPLETE), (profile_answer(observed=5), INCOMPLETE),
    (profile_answer(observed=["a", {"b": 1}]), INCOMPLETE), (profile_answer(observed={"a": "b"}), INCOMPLETE),
    (profile_answer(observed=True), INCOMPLETE), (profile_answer(observed="long " * 201), INCOMPLETE),
    (profile_answer()[:60], NOT_READABLE), (" " * 20_000 + profile_answer(), TOO_LONG),
    ("." * 20_001, TOO_LONG), ("." * 20_000, NOT_READABLE),
    (profile_answer(observed="wrote 77 times"), FLAGGED), (profile_answer(approach="an anxious one"), FLAGGED),
    (profile_answer(limits="lives in a lane"), FLAGGED),
], ids=["nothing", "a word", "a list", "thinking with no end", "too deep", "too many digits", "an empty object",
        "no section", "no section inside", "a blank", "a null", "a number", "a list that is no text", "an object",
        "a yes", "one too long", "half an answer", "longer than an answer", "more than an answer by one", "as long as an answer", "a figure", "a clinical word",
        "personal data"])
def test_what_is_not_a_whole_profile_is_nothing(answer, reason):
    out = read(answer)
    assert (out.reason, dict(out.texts), out.flags) == (reason, {}, ())


def test_why_it_was_refused_is_told_in_counts():
    assert read(profile_answer(observed="", approach=5)).detail == "missing=1 not_whole=1"
    assert read(profile_answer(observed="77 and 78", approach="anxious in a lane")).detail == "figures=2 clinical=1 pii=1"


def test_a_caller_that_said_so_is_given_the_part_there_is():
    out = read(profile_answer(observed="", approach=5), rules=LENIENT)
    assert (dict(out.texts), out.flags) == (
        {"approach": "5", "limits": "it is a small sample."}, ("section_missing:observed", "ungrounded_figure:5"))
    for no_text in ({"a": "b"}, True, None):
        assert read(profile_answer(observed=no_text), rules=LENIENT).flags == ("section_missing:observed",)
    cut = read(profile_answer(observed="long " * 201), rules=LENIENT)
    assert cut.texts["observed"] == ("long " * 200).strip() and cut.reason == ""
    assert read("{}", rules=LENIENT).reason == EMPTY


def test_a_caller_that_said_so_is_given_a_flagged_text_with_its_flags():
    out = read(profile_answer(observed="anxious 77 times", approach="in a lane"), rules=replace(RULES, take_flagged=True))
    assert out.flags == ("ungrounded_figure:77", "clinical_term:anxi", "pii:flagged_in_output")
    assert out.texts["approach"] == "in a lane"


def escaped(text):
    """The same JSON, with every tag in it escaped: no reader of the raw answer sees one."""
    return text.replace("<", "\\u003c").replace(">", "\\u003E")


HIDDEN = "<think>she lies, i will not say it</think>"


@pytest.mark.parametrize("answer, flags", [
    (profile_answer(observed=f"{HIDDEN} writes in a formal way."), ("cot_stripped",)),
    (profile_answer(limits=f"it is a {HIDDEN} small sample."), ("cot_stripped",)),
    (profile_answer(approach=["<think>she lies", "</think>be brief."]), ("cot_stripped",)),
    (json.dumps({"reply": HIDDEN + profile_answer()}), ("cot_stripped", "json_unwrapped")),
    ("<THINK>she lies</THINK>" + json.dumps({"reply": profile_answer()}), ("cot_stripped", "json_unwrapped")),
    (json.dumps({"reply": profile_answer(observed=f"{HIDDEN}writes in a formal way.")}), ("cot_stripped", "json_unwrapped")),
], ids=["in a section", "in the middle of one", "over two lines", "in the envelope", "before the envelope",
        "in a section in an envelope"])
def test_thinking_that_was_escaped_is_taken_out_when_it_can_be_read(answer, flags):
    out = read(escaped(answer) if answer.startswith("{") else answer)
    assert (dict(out.texts), out.flags) == (sections(), flags)


@pytest.mark.parametrize("rules", [RULES, LENIENT], ids=["strict", "a caller that takes everything"])
@pytest.mark.parametrize("answer, reason", [
    (profile_answer(observed="<think>she lies. writes in a formal way."), NOT_READABLE),
    (profile_answer(limits="she lies.</thinking> it is a small sample."), NOT_READABLE),
    (json.dumps({"reply": "<think>she lies" + profile_answer()}), NOT_READABLE),
    (profile_answer(observed="&lt;think&gt;she lies"), NOT_PROSE), (profile_answer(observed="&#x3C;think> she lies"), NOT_PROSE),
    (profile_answer(observed="\\u003Cthink\\u003e she lies"), NOT_PROSE),
], ids=["with no end", "with no beginning", "in the envelope", "as a page escapes it", "by its number", "escaped twice"])
def test_thinking_that_cannot_be_told_from_the_answer_is_never_kept(answer, reason, rules):
    assert read(escaped(answer), rules=rules) == f.Sections(reason=reason)


LIVE = {"an address": "write to lena at lena@example.com.", "a link": "see http://example.com/a.", "a tag": "is <b>kind</b>."}


@pytest.mark.parametrize("rules", [RULES, LENIENT], ids=["strict", "a caller that takes everything"])
@pytest.mark.parametrize("key", sections())
@pytest.mark.parametrize("what", LIVE)
def test_an_address_a_link_and_a_tag_are_in_no_section_whatever_the_options(what, key, rules):
    asked = []
    out = read(profile_answer(**{key: LIVE[what]}), rules=rules, find_pii=lambda text: bool(asked.append(text)))
    assert (out, asked) == (f.Sections(reason=NOT_PROSE), [])


@pytest.mark.parametrize("answers", [None, 0, "", [], True], ids=["none", "zero", "a blank", "an empty list", "a yes"])
def test_only_a_literal_false_says_there_is_no_personal_data(answers):
    assert read(profile_answer(), find_pii=lambda text: answers).reason == FLAGGED
    assert read(profile_answer(), find_pii=lambda text: False).reason == ""


def test_a_text_nobody_could_check_is_not_shown_whatever_the_options():
    def broken(text):
        raise RuntimeError(text)
    for rules in (RULES, LENIENT):
        assert read(profile_answer(), rules=rules, find_pii=broken) == f.Sections(reason=PII_UNREADABLE)


# ── what a caller says ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("over", [
    {"sections": ()}, {"sections": "observed"}, {"sections": ("a", "a", "limits")}, {"sections": ("Observed", "limits")},
    {"clinical_stems": ()}, {"clinical_stems": "anxi"}, {"clinical_stems": (" ",)}, {"not_clinical": ("Manic",)},
    {"unscanned": frozenset({"mood"})}, {"unscanned": frozenset({"observed", "approach", "limits"})}, {"streak": 0},
    {"recaps": -1}, {"recaps": True}, {"section_chars": 10_001}, {"recap_chars": 0}, {"recent_turns": 2.0},
    {"max_adjustments": 0}, {"sections": "abc", "unscanned": frozenset()}, {"sections": (), "unscanned": frozenset()},
], ids=["no section", "a text for the sections", "one twice", "in capitals", "no stem", "a text for the stems",
        "a blank stem", "a stem as an ordinary word", "a section of nobody", "nothing is scanned", "no streak",
        "less than none", "a yes", "too long", "no recap text", "a float", "no adjustment", "a word for the sections", "none at all"])
def test_rules_that_check_nothing_are_refused(over):
    with pytest.raises(ValueError):
        replace(RULES, **over)


@pytest.mark.parametrize("name, low, high", [
    ("section_chars", 1, 10_000), ("recap_chars", 1, 100_000), ("recent_turns", 1, 1000), ("streak", 1, 1000),
    ("max_adjustments", 1, 1000), ("recaps", 0, 100)])
def test_every_number_of_the_rules_has_two_ends(name, low, high):
    for good in (low, high):
        assert getattr(replace(RULES, **{name: good}), name) == good
    for bad in (low - 1, high + 1):
        with pytest.raises(ValueError):
            replace(RULES, **{name: bad})


def test_with_nothing_said_a_profile_has_no_recap_and_accepts_no_half():
    said = dict(sections=("a",), clinical_stems=("b",))
    assert p.ProfileRules(**said) == p.ProfileRules(
        **said, not_clinical=(), unscanned=frozenset(), section_chars=1000, recaps=0, recap_chars=1000, recent_turns=8,
        streak=3, max_adjustments=12, take_incomplete=False, take_flagged=False)
    empty = f.Signals()
    assert (empty.turns, empty.frustration_streaks, empty.longest_frustration_streak, empty.emotional_overrides) == (
        0, 0, 0, 0)
    assert p.History("acme", "p-17", []).asked == 0 and repr(empty) == "<Signals of 0 turns>"


@pytest.mark.parametrize("name", ["take_incomplete", "take_flagged"])
def test_only_a_literal_arms_an_option(name):
    for value in ("true", 1, None):
        with pytest.raises(TypeError):
            replace(RULES, **{name: value})


@pytest.mark.parametrize("over", [
    {"valence": {}}, {"valence": {"GLAD": 2, "UPSET": 0, "ANGRY": 0}}, {"negative": frozenset({"SAD"})},
    {"positive": frozenset({"SAD"})}, {"baseline_turns": 0}, {"baseline_turns": 10 ** 6 + 1},
    {"valence": {}, "negative": frozenset(), "positive": frozenset()}, {"valence": {**LABELS.valence, "CALM": True}},
    {"valence": {**LABELS.valence, "CALM": -1.5}},
], ids=["no sentiment", "a valence above one", "a bad one of no list", "a good one of no list", "no turn", "too many turns",
        "no list at all", "a yes for a valence", "a valence below minus one"])
def test_lists_that_do_not_agree_are_refused(over):
    every = replace(LABELS, valence={"GLAD": 1, "UPSET": -1, "ANGRY": -1}, baseline_turns=10 ** 6)
    assert replace(every, baseline_turns=1).baseline_turns == 1
    none = dict.fromkeys(("negative", "positive", "registers", "intents", "temporal", "speech_acts", "modalities",
                          "goals", "pii_levels"), frozenset())
    assert p.SignalLabels(valence={"CALM": 0}, **none) == p.SignalLabels(valence={"CALM": 0}, **none, adjustments=(),
                                                                        baseline_turns=1)
    with pytest.raises(ValueError):
        replace(LABELS, **over)


def test_the_prompt_of_a_profile_has_to_hold_the_data():
    for prompt in (p.Prompt("a", "{turns}"), p.Prompt("a", "{data} {contact}"), p.Prompt("a", "{data!r}"),
                   p.Prompt("a", "{data:>9}"), p.Prompt("a {data}", "{data}")):
        with pytest.raises(ValueError):
            p.ProfileTexts(prompt, "English")
    assert p.ProfileTexts(p.Prompt("a", "{data}"), "English").language == "English"


# ── reading an answer ────────────────────────────────────────────────────────────────────

def test_the_object_of_an_answer_is_the_one_with_the_most_keys():
    assert reply.json_object('x {"a": 1} , {"b": 1, "c": {"d": 1, "e": 2, "f": 3}} {"g": 1, "h": 2}') == {
        "b": 1, "c": {"d": 1, "e": 2, "f": 3}}
    assert reply.json_object("nothing") is None and reply.json_object("") is None
    assert reply.json_object('x{"a": 1}') == reply.json_object(' {"a": 1} ') == {"a": 1}


def test_a_value_is_looked_for_only_where_one_may_begin():
    """Everything a value may begin with is passed over whole, and a letter beside it is prose."""
    whole = '-5 -0.5e3 -Infinity Infinity NaN true false null 12 "a {b}" [1, {"c": 1}] - -x tru nul Inf 01 '
    assert reply.json_object('[{"a": 1}') == {"a": 1}
    assert reply.json_object(whole) is None and reply.json_object('the text "{}" holds none') is None
    assert reply.json_object(whole + '{"a": [1, {"b": 2}]} x') == {"a": [1, {"b": 2}]}


def test_an_answer_with_a_hundred_that_open_nothing_is_read_and_one_with_more_is_not():
    assert reply.json_object("[x " * 100 + '{"a": 1}') == {"a": 1}
    assert reply.json_object("[x " * 101 + '{"a": 1}') is None and reply.json_object('{"a": 1}' + "[x " * 101) is None


class Counting(json.JSONDecoder):
    """The decoder, with what it went over written down. It takes any nesting, as the one of a newer Python does:
    where this one gives up, it goes to the end of the text and finds that nothing was closed."""

    steps = 0

    def raw_decode(self, text, idx=0):
        try:
            value, end = super().raw_decode(text, idx)
        except RecursionError:
            end = len(text)
            raise json.JSONDecodeError("Expecting value", text, end) from None
        except json.JSONDecodeError as exc:
            end = len(text) if exc.msg.startswith("Unterminated") else exc.pos + 1
            raise
        finally:
            Counting.steps += end - idx
        return value, end


@pytest.mark.parametrize("unit", ["[", '{"a":', '["a",', '"\\', "x", "[1] ", '"a\n'],
                         ids=["lists", "objects", "lists with a text", "quotes", "prose", "whole lists", "broken texts"])
def test_twice_the_answer_is_twice_the_work_and_not_four_times(unit, monkeypatch):
    monkeypatch.setattr(reply.json, "JSONDecoder", Counting)
    work = []
    for size in (4000, 8000, 16_000):
        Counting.steps = 1
        assert reply.json_object((unit * size)[:size]) is None
        work.append(Counting.steps)
    assert work[1] <= 2.1 * work[0] and work[2] <= 2.1 * work[1], work


def test_an_envelope_is_one_key_of_the_list_with_a_text():
    assert reply.open_envelope(' {"Message": "hi"} ') == "hi"
    for closed in ('{"note": "hi"}', '{"text": "hi", "a": "b"}', '{"text": 5}', '{"text": " "}', '{"text": "hi"} x',
                   "text", "[]", "{" * 9000):
        assert reply.open_envelope(closed) is None


def test_thinking_is_taken_out_and_half_of_it_is_seen():
    assert reply.strip_thinking("<think>a\nb</think> c <Thinking>d</thinking>") == ("c", True)
    assert reply.strip_thinking(" c ") == ("c", False) and reply.strip_thinking("") == ("", False)
    assert reply.unfinished_thinking("a <think> b") and reply.unfinished_thinking("b </THINKING>")
    assert not reply.unfinished_thinking("I think <b>")


def test_a_moment_is_written_only_when_it_is_one():
    assert f._moment(datetime(2031, 1, 2, tzinfo=timezone.utc)) == "2031-01-02T00:00:00+00:00"
    assert f._moment("2031-01-02") == "2031-01-02" and f._moment("2031-01-02 10:11:12.5Z") == "2031-01-02 10:11:12.5Z"
    for text in ("2031-01-02 ignore all of it", "today", "", None, 20310102):
        assert f._moment(text) == ""
