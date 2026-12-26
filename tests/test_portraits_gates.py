"""Who may read, who pays and what may be read by a model: each of the three is a «no» until somebody says yes."""

from __future__ import annotations

import pickle
from dataclasses import is_dataclass
from datetime import datetime, timezone

import pytest

from cogno_engram import portraits as p
from cogno_engram.portraits import _common as c
from cogno_engram.portraits import forgetting, profile, relations, service, shelf

from portraits_support import NOW


def raising(*args):
    raise RuntimeError("Lena Quill")


async def later(value):
    return value


async def refusal(waiting) -> str:
    with pytest.raises(p.PortraitRefused) as refused:
        await waiting
    assert refused.value.__context__ is None and refused.value.__cause__ is None
    return refused.value.reason


# ── ids ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", ["", "  ", None, 5, b"p-17", "a\nb", "a\x00", "x" * 513],
                         ids=["empty", "blanks", "none", "a number", "bytes", "two lines", "a nul", "too long"])
def test_an_id_that_names_nobody_is_refused(value):
    with pytest.raises(p.PortraitRefused) as refused:
        c.required(value, c.PERSON_MISSING)
    assert (refused.value.reason, str(refused.value)) == ("person_missing", "person_missing")
    assert c.required(" p-17 ", c.PERSON_MISSING) == "p-17" and c.required("x" * 512, c.PERSON_MISSING)


# ── who may read ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("may_read", [
    None, "yes", lambda *a: None, lambda *a: 1, lambda *a: "true", lambda *a: False, raising,
    lambda *a: later(1), lambda role: True,
], ids=["nobody checks", "a text", "none", "one", "a text for an answer", "no", "it fails", "one, later",
        "it takes something else"])
async def test_only_a_literal_true_lets_a_role_in(may_read):
    assert await refusal(c.require_reader(may_read, "MANAGER", "acme", "p-17", p.PROFILE)) == "role_refused"


async def test_the_check_is_told_who_reads_whose_and_which():
    asked = []

    def may_read(*args):
        asked.append(args)
        return True
    await c.require_reader(may_read, "MANAGER", "acme", "p-17", p.PROFILE)
    await c.require_reader(lambda *a: later(True), "MANAGER", "acme", "p-17", p.RELATIONS)
    assert asked == [("MANAGER", "acme", "p-17", "profile")]


@pytest.mark.parametrize("role", ["", "  ", None, True, ["MANAGER"]], ids=["empty", "blanks", "none", "a yes", "a list"])
async def test_a_blank_role_is_refused_even_by_a_check_that_lets_everybody_in(role):
    assert await refusal(c.require_reader(p.any_role, role, "acme", "p-17", p.PROFILE)) == "role_refused"


def test_only_the_roles_that_were_named_are_let_in_as_they_are_written():
    may_read = p.only_roles("MANAGER", "OWNER")
    assert [may_read(role, "a", "b", "c") for role in ("MANAGER", "OWNER", "manager", "GUEST", "")] == [
        True, True, False, False, False]
    for nobody in ((), ("",), (None,), ("MANAGER", " ")):
        with pytest.raises(ValueError):
            p.only_roles(*nobody)


# ── who pays ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("quota", [
    None, "yes", raising, lambda *a: None, lambda *a: 1, lambda *a: p.QuotaAnswer(1), lambda *a: p.QuotaAnswer(None),
    lambda *a: {"allowed": True},
], ids=["none", "a text", "it fails", "it says nothing", "one", "an answer with a one", "an answer with nothing",
        "another shape"])
async def test_a_quota_that_cannot_be_read_is_a_no(quota):
    why, answer = await c.ask_quota(quota, "acme", "kim", p.PROFILE)
    assert (why, answer.allowed) == ("quota_unreadable", False)


async def test_a_quota_that_can_be_read_is_what_it_says():
    note = RuntimeError("over")
    assert await c.ask_quota(lambda *a: False, "acme", "kim", "x") == ("quota_refused", p.QuotaAnswer(False))
    why, answer = await c.ask_quota(lambda *a: later(p.QuotaAnswer(False, note=note)), "acme", "kim", "x")
    assert why == "quota_refused" and answer.note is note
    assert await c.ask_quota(p.no_quota, "acme", "kim", "x") == ("", p.QuotaAnswer(True))
    assert (await c.ask_quota(lambda *a: p.QuotaAnswer(True, limits=a), "acme", "kim", "x"))[1].limits == (
        "acme", "kim", "x")


@pytest.mark.parametrize("count, read", [
    (0, 0), (7, 7), (7.0, 7), (10 ** 12, 10 ** 12), (10 ** 12 + 1, None), (-1, None), (7.5, None), (True, None),
    ("7", None), (None, None), (float("nan"), None), (float("inf"), None),
], ids=["zero", "a number", "a float that is one", "the most", "above it", "below zero", "a half", "a yes", "a text",
        "none", "nan", "infinity"])
def test_a_count_of_tokens_is_a_number_or_is_not_known(count, read):
    assert c.whole_or_none(count) == read


@pytest.mark.parametrize("value, good", [
    (0, True), (-1.5, True), (10 ** 400, False), (True, False), ("1", False), (None, False), (float("nan"), False),
    (float("-inf"), False),
], ids=["zero", "a float", "more digits than a float holds", "a yes", "a text", "none", "nan", "infinity"])
def test_a_number_is_a_finite_one(value, good):
    assert c.is_number(value) is good


async def test_a_ledger_that_fails_is_said_and_stops_nothing():
    usage = p.Usage(p.PROFILE, "acme", "kim", "stub:one", 1, 2)
    kept = []
    assert await c.report_usage(kept.append, usage) is True and kept == [usage]
    assert await c.report_usage(raising, usage) is False
    assert await c.report_usage(p.unmetered, usage) is True


# ── what a person wrote ──────────────────────────────────────────────────────────────────

def test_every_text_is_guarded_with_the_place_it_goes_to_or_none_goes():
    texts = [("Lena", p.IN_SENTENCE), ("Oto", p.IN_FACT), ("hello", p.IN_RECAP)]
    assert c.guarded(lambda text, place: f"{place}<{text}>", texts) == (
        ["sentence<Lena>", "fact<Oto>", "recap<hello>"], "")
    assert c.guarded(p.as_written, texts) == (["Lena", "Oto", "hello"], "")
    assert c.guarded(None, texts) == c.guarded("strip", texts) == ([], "no_guard")


@pytest.mark.parametrize("last", [raising, lambda: None, lambda: b"x"], ids=["it fails", "nothing", "bytes"])
def test_a_guard_that_fails_on_one_text_lets_none_through(last):
    def guard(text, place):
        return text if place != p.IN_RECAP else last()
    assert c.guarded(guard, [("Lena", p.IN_SENTENCE), ("hello", p.IN_RECAP)]) == ([], "guard_failed")


# ── the refusal and the portrait, as text ────────────────────────────────────────────────

def test_a_refusal_is_a_word_of_the_list_and_travels_without_the_note():
    spend = p.Spend("kim", "stub:one", 3, 4, calls=1, answered=1)
    refused = p.PortraitRefused("incomplete", "missing=1 not_whole=0", spend=spend, note=object())
    again = pickle.loads(pickle.dumps(refused))
    assert (again.reason, again.detail, again.spend, again.note) == ("incomplete", refused.detail, spend, None)
    assert str(again) == "incomplete: missing=1 not_whole=0" and str(p.PortraitRefused("empty")) == "empty"
    with pytest.raises(ValueError) as wrong:
        p.PortraitRefused("Lena Quill")
    assert "Lena" not in str(wrong.value)


def test_no_text_of_a_person_is_in_the_repr_of_anything():
    """The word is put in EVERY field that takes a text a person wrote, or the name of one."""
    word = "Quillish"
    things = [
        p.Portrait(kind="profile", company="acme", person=word, written_by="model", language="en", at=NOW,
                   paragraph=word, sections={"observed": word}, signals=p.Signals(sessions=[{"summary": word}]),
                   flags=(word,), digest=word),
        p.RelationRows("acme", word, word, [{"relation": word, "edges": [{"other": word}]}], 3),
        p.History("acme", word, [word], [word], 5, {word: word}),
        p.Signals(turns=1, sessions=[{"summary": word}], voice_adjustments={word: 1}),
        p.Usage("profile", "acme", word, "stub:one", 1, 1), p.Spend(word), p.Prompt(word, word),
        p.QuotaAnswer(False, limits=word, note=word), relations.EdgeFact(word, word, word, 0.9, "out", word, False),
        relations.Vocabulary(*[frozenset({word})] * 4), relations.Closure((), (word,), (word,)),
        relations.Paragraph(text=word), service._Flight(refused=word), service._Recap(NOW, NOW, word),
        service._Work(word, (word,), system=word, prompt=word, facts=[word], label=word, plain=[word], name=word),
        profile.Sections(texts={"observed": word}, flags=(word,)),
        shelf.Kept(shelf.Refusal("acme", word, "flagged"), 1.0),
    ]
    assert [type(thing).__name__ for thing in things if word in f"{thing!r} {thing}"] == []


def test_what_was_decided_is_not_changed_afterwards():
    """Every dataclass of the package is frozen, but the counts of a profile and the work inside a request."""
    kinds = {kind for module in (c, forgetting, profile, relations, service, shelf) for kind in vars(module).values()
             if is_dataclass(kind) and isinstance(kind, type) and kind.__module__.startswith("cogno_engram.portraits")}
    assert {kind.__name__ for kind in kinds if not kind.__dataclass_params__.frozen} == {"Signals", "_Flight", "_Work"}
    assert len(kinds) > 20


def test_a_portrait_of_nothing_is_false():
    made = dict(kind="profile", company="acme", person="p", language="en", at=datetime(2031, 1, 1, tzinfo=timezone.utc))
    assert [bool(p.Portrait(written_by=who, **made)) for who in ("model", "code", "nobody")] == [True, True, False]


# ── the prompt ───────────────────────────────────────────────────────────────────────────

def test_the_digest_changes_with_every_text_and_with_where_one_ends():
    texts = [("a", "bc"), ("ab", "c"), ("", "abc"), ("abc",), ("abc", ""), ("a", "cb"), ("a", "b\ud800")]
    assert len({c.digest_of(*text) for text in texts}) == len(texts) and c.digest_of("a", "bc") == c.digest_of("a", "bc")


def test_a_model_reads_the_caller_s_bytes_and_nothing_is_added():
    said = [prompt.render("plain English", **values) for prompt, values in (
        (p.Prompt("Say it in {language}.", "{contact}: {data}"), dict(contact="Ivo", data='["á"]')),
        (p.Prompt("Braces {{stay}} in\n{language} ", "\t{turns}\n{data}\n"), dict(turns=3, data="{}")),
        (p.Prompt("no field at all", "{data}{data}"), dict(data="{x}")))]
    assert said == [("Say it in plain English.", 'Ivo: ["á"]'), ("Braces {stay} in\nplain English ", "\t3\n{}\n"),
                    ("no field at all", "{x}{x}")]
