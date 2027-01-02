"""The card of a document: what it says, how it is written, and how a document is found by it, over BOTH card stores.

Four promises, each with a test that walks the cases of it and not one example:

* **nothing is made up**: what the document store does not know is not in the card, and neither is a day that the
  document only half says;
* **to write it again changes nothing**, in whatever order the calls come and wherever one of them stops;
* **who was erased stays erased**, whatever the writing was doing at that moment;
* **what a reader may not see does not show**, not even as another order or another verdict, and what a document said
  before she could read it is a thing that she may not see.

The Postgres leg runs when a test database answers (``tests/conftest.py``). Every name and every text is invented.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import logging
import random
import re
from dataclasses import is_dataclass, replace
from datetime import datetime
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path

import pytest

from cogno_engram import InMemoryCardStore, document_cards, lexical
from cogno_engram.cards import (CardField, CardKey, CardRefused, CardRelation, CardState, CardVocabulary, Erased,
                                Found, was_erased)
from cogno_engram.document_cards import (ANSWER, CITES, DOCUMENT, REPLACES, SENDER, VERDICTS, VOCABULARY, Cited,
                                         DocumentVersion, could_read, describe, document_of, one_line, scope_of,
                                         version_key)
from cogno_engram.documents import KbDocument, KbPublishedText, KbVersion
from cogno_engram.ingest import ingest, reindex

from cards_support import after, anybody, fresh
from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from document_cards_support import (KIM, LEE, OWNER, REALM, Steps, Watched, all_of_it, fields_of, find, given, guessed,
                                    key, version, write)
from documents_support import MODEL_A, MODEL_B, StubEmbedder, store_factory

DSN = resolve_test_dsn()      # module-level ON PURPOSE: see `tests/conftest.py`
PAGE = (Path(__file__).resolve().parents[1] / "docs" / "DOCUMENT_CARDS.md").read_text(encoding="utf-8")
KINDS = ["memory", "postgres"]


@pytest.fixture(params=KINDS)
async def cards(request):
    return await fresh(request.param, DSN, VOCABULARY)


# ── the key ──────────────────────────────────────────────────────────────────────────────

def test_a_key_says_which_version_of_which_document_it_is_of():
    for document, number in product(("doc-a", "5f0c6a52-1b7e-4a52-9f0e-3a1c2b4d5e6f", "a:1", "7"), (1, 2, 10, 10 ** 9)):
        one = version_key(OWNER, document, number)
        assert (one.scope, one.kind, one.ref) == (f"{OWNER}/{document}", "document", f"{document}:{number}")
        assert document_of(one) == (document, number) and one.scope == scope_of(OWNER, document)
    for other in (CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-b:1"), CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-a"),
                  CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-a:"), CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-a:01"),
                  CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-a:0"), CardKey(f"{OWNER}/doc-a", DOCUMENT, "doc-a:x1"),
                  CardKey(f"{OWNER}/doc-a", "notice", "doc-a:1"), CardKey("x/", DOCUMENT, "5"), KIM):
        assert document_of(other) is None, other
    for wrong in (0, -1, True, 1.0, "1", None):
        with pytest.raises(ValueError, match="number of a version"):
            version_key(OWNER, "doc-a", wrong)
    for document in ("", "a/b", "my document", None, "x" * 129):
        with pytest.raises(CardRefused, match="^bad_ref$"):
            scope_of(OWNER, document)
    with pytest.raises(ValueError, match="must be a text"):
        scope_of(" ", "doc-a")


# ── what the card says ───────────────────────────────────────────────────────────────────

def test_one_line_is_what_a_field_takes():
    rng = random.Random(7)
    pool = "abc de\n\t\r\x00\x1b\x7f\x85\u2028\u2029\ud800\u00a0\u200bçé漢🛟"
    for most in (1, 2, 7, 40, 600):
        for _ in range(60):
            text = "".join(rng.choice(pool) for _ in range(rng.randrange(0, most * 3)))
            line = one_line(text, most)
            assert CardField(line, "stated", "x").value == line and len(line) <= most and line == one_line(line, most)
    assert one_line("  The boats\n\nleave \t at nine. ") == "The boats leave at nine."
    assert [one_line("The boats leave", most) for most in (15, 14, 10, 9, 3)] == [
        "The boats leave", "The boats…", "The boats…", "The…", "Th…"]
    for wrong in (0, 601, True, None):
        with pytest.raises(ValueError, match="most must be"):
            one_line("x", wrong)


def test_a_card_says_what_the_store_knows_and_nothing_else():
    card = describe(version(2))
    assert card.key == key("doc-a:2") and card.at == after(2.5)
    assert {name: (one.value, one.origin, one.by) for name, one in card.fields.items()} == {
        "title": ("Summer timetable", "derived", "code"), "media_type": ("text/markdown", "derived", "code"),
        "profiles": (("GUEST",), "derived", "code"), "sent_at": ("2031-03-03T09:30:00+00:00", "derived", "code"),
        "in_use_at": ("2031-03-03T21:30:00+00:00", "derived", "code")}
    [link] = card.links
    assert (link.relation, link.target, link.proof, link.proof_ref) == (
        "replaces", key("doc-a:1"), "new_version", "doc-a:1")
    # What is not known is not there, and nothing stands in for it.
    sent = describe(version(1, in_use_at=None, title=" \n", media_type="", profiles=None), by="importer")
    assert dict(sent.fields) == {"sent_at": CardField("2031-03-02T09:30:00+00:00", "derived", "importer")}
    assert (sent.at, sent.links) == (after(1), ())
    assert set(describe(version(1, sent_at=None)).fields) == {"title", "media_type", "profiles", "in_use_at"}
    assert set(describe(version(1, sent_at=None, profiles=[])).fields) == {"title", "media_type", "in_use_at"}
    assert describe(version(1, profiles=["TEAM", " GUEST ", "TEAM"])).fields["profiles"].value == ("GUEST", "TEAM")
    for many in ([f"L{n}" for n in range(201)], ["x" * 121]):                    # more of them than a card takes
        with pytest.raises(CardRefused, match="^bad_value$"):
            describe(version(1, profiles=many))
    assert describe(version(1, title="Summer\ntimetable " + "x" * 700)).fields["title"].value == "Summer timetable…"


@pytest.mark.parametrize("value, kept", [
    ("2031", True), ("2031-03", True), ("2031-03-01", True), ("2028-02-29", True), ("0002", True), ("9998-12-31", True),
    (None, False), ("", False), ("  ", False), ((), False), (("", " "), False),
    ("2031-02-30", None), ("2031-13", None), ("2031-3-1", None), ("20310301", None), ("2031-03-01T00:00", None),
    ("2031-W10-1", None), ("2031-060", None),
    ("0000", None), ("0001-01-01", None), ("9999-12-31", None), ("yesterday", None), ("２０３１", None), (2031, None),
    (0, None), (False, None), (("2031",), None)], ids=lambda one: None if one in (True, False, None) else repr(one))
def test_the_day_a_document_declares_is_a_day_a_month_a_year_or_nothing(value, kept):
    said = {"document_date": CardField(value, "derived", "code")}
    if kept is None:
        with pytest.raises(CardRefused, match="^bad_value$"):
            describe(version(), said=said)
        return
    card = describe(version(), said=said)
    assert card.fields.get("document_date") == (said["document_date"] if kept else None)


def test_what_the_caller_says_goes_in_as_it_said_it_and_what_the_store_knows_is_not_its_to_say():
    said = {**guessed(summary="When the boats leave.", aliases=["boat times"], document_type=" "),
            "document_date": CardField("2031-03", "stated", "sender"), "seats": CardField(0, "derived", "code")}
    fields = describe(version(), said=said).fields
    assert set(fields) - set(describe(version()).fields) == {"summary", "aliases", "document_date", "seats"}
    assert all(fields[name] is said[name] for name in ("summary", "aliases", "document_date", "seats"))
    for name in document_cards.STORED:
        with pytest.raises(ValueError, match="are the document store's"):
            describe(version(), said={name: None})


def test_a_person_is_cited_once_and_only_with_the_passage_that_names_her():
    links = describe(version(1), cites=iter([Cited(KIM, "kb:doc-a.1.4"), Cited(LEE, "kb:doc-a.1.5"),
                                             Cited(KIM, "kb:doc-a.1.9")])).links
    assert [(one.relation, one.target, one.proof, one.proof_ref) for one in links] == [
        ("cites", KIM, "full_name", "kb:doc-a.1.4"), ("cites", LEE, "full_name", "kb:doc-a.1.5")]
    with pytest.raises(TypeError, match="proof_ref"):
        Cited(KIM)


def test_a_version_is_refused_when_its_numbers_or_its_moments_cannot_be():
    naive = datetime(2031, 3, 1)
    for why, wrong in (("comes after", {"previous": 2}), ("comes after", {"previous": 3}),
                       ("comes after", {"previous": 0}), ("comes after", {"previous": True}),
                       ("comes after", {"reindex_of": 2}), ("comes after", {"reindex_of": 1.0}),
                       ("about a moment", {"sent_at": None, "in_use_at": None}), ("number of a version", {"number": 0}),
                       ("bad_moment", {"sent_at": naive}), ("bad_moment", {"in_use_at": "2031-03-01"}),
                       ("bad_ref", {"document": "a b"}), ("must be a text", {"owner": ""})):
        with pytest.raises(ValueError, match=why):
            version(**{"number": 2, **wrong})
    assert "Summer" not in repr(version(2)) and "doc-a" in repr(version(2))      # a title goes into no log by a repr


def test_a_version_is_taken_from_what_the_document_store_answers():
    def made(number, sha="b", day=0) -> KbVersion:
        return KbVersion("doc-a", number, "ready", sha, "m", created_at=after(day), finished_at=after(day + 1))

    def text(number, previous=None, day=0) -> KbPublishedText:
        return KbPublishedText("doc-a", number, "T", None, False, previous, after(day), after(day + 1))

    document = KbDocument(OWNER, "doc-a", "T", ("GUEST", "TEAM"), "text/plain", active=made(5, day=50))

    def told(*args, **how) -> tuple:
        one = DocumentVersion.of(document, *args, **how)
        assert (one.owner, one.document, one.title, one.media_type) == (OWNER, "doc-a", "T", "text/plain")
        assert one.profiles == ("GUEST", "TEAM")
        assert one.in_use_at - one.sent_at == after(1) - after(0)
        return one.number, one.previous, one.reindex_of, (one.sent_at - after(0)).days

    assert told() == (5, None, None, 50)
    assert told(text(5, 3, day=50)) == (5, 3, None, 50)                          # the store kept the one before it
    assert told(None) == (5, None, None, 50)                                     # closed to all, it has no text to read
    assert told(before=made(4, "a", day=40)) == (5, 4, None, 50)                 # it kept none: the caller knows it
    assert told(text(5, 3, day=50), before=made(4, "a")) == (5, 3, None, 50)     # what the store says comes first
    assert told(before=made(5, day=50)) == (5, None, None, 50)                   # nothing was published since
    # The same file under another number is the same version, with the days it had.
    assert told(before=made(4, day=40)) == (5, None, 4, 40)
    assert told(before=made(1, day=10)) == (5, None, 1, 10)
    assert told(text(5, 3, day=50), before=made(4, day=40)) == (5, 3, 4, 40)
    # But not when the one before is still there, or there was another one in between: it was sent again.
    assert told(text(5, 4, day=50), before=made(4, day=40)) == (5, 4, None, 50)
    assert told(text(5, 4, day=50), before=made(3, day=30)) == (5, 4, None, 50)
    assert DocumentVersion.of(document, owner="north-ferry/shared").scope == "north-ferry/shared/doc-a"
    assert DocumentVersion.of(replace(document, profiles=())).profiles == ()
    # Of an old version nobody knows who could read it then. So this makes no card of one.
    for why, wrong, its in (("no version in use", replace(document, active=None), None),
                            ("not of the version in use", document, text(3, 1, day=30)),
                            ("not of the version in use", replace(document, id="doc-b"), text(5))):
        with pytest.raises(ValueError, match=why):
            DocumentVersion.of(wrong, its)
    with pytest.raises(ValueError, match="comes after"):
        DocumentVersion.of(document, before=made(6, "a"))


# ── writing it ───────────────────────────────────────────────────────────────────────────

ABOUT = guessed(summary="When the boats leave the north quay.", aliases=["boat times"])
DATED = {"document_date": CardField("2031-03", "derived", "code")}


async def test_a_new_version_points_at_the_one_before_and_changes_nothing_of_it(cards):
    assert await write(cards, version(1), said={**ABOUT, **DATED}, cites=[Cited(KIM, "kb:doc-a.1.4")]) == 1
    first = (await cards.history(REALM, key("doc-a:1"), may_read=anybody)).items
    assert await write(cards, version(2, title="Winter timetable"), cites=[Cited(LEE, "kb:doc-a.2.0")]) == 1
    assert (await cards.history(REALM, key("doc-a:1"), may_read=anybody)).items == first and len(first) == 1
    there = await all_of_it(cards)
    assert there["doc-a:2"][1] == [
        ("back", "cites", "p-18", "full_name", "kb:doc-a.2.0", "code", after(2.5)),
        ("back", "replaces", "doc-a:1", "new_version", "doc-a:1", "code", after(2.5))]
    assert there["doc-a:1"][1] == [
        ("back", "cites", "p-17", "full_name", "kb:doc-a.1.4", "code", after(1.5)),
        ("forward", "replaces", "doc-a:2", "new_version", "doc-a:1", "code", after(2.5))]
    assert await fields_of(cards, "doc-a:2") == {                       # what was said of the first is of the first
        "title": "Winter timetable", "media_type": "text/markdown", "profiles": ("GUEST",),
        "sent_at": after(2).isoformat(), "in_use_at": after(2.5).isoformat()}


async def test_each_call_says_what_it_knows_and_leaves_the_rest(cards):
    assert await write(cards, version(), said=DATED) == 1                              # at once, by code
    assert await write(cards, version(), said=ABOUT) == 2                              # later, when the model answered
    assert await write(cards, version(title="Summer 2031")) == 3                       # somebody gave it another title
    assert await write(cards, version(title="Summer 2031")) == 3 == await write(cards, version(title="Summer 2031"),
                                                                               said={**ABOUT, **DATED})
    known = {"title": "Summer 2031", "media_type": "text/markdown", "profiles": ("GUEST",),
             "sent_at": after(1).isoformat(), "in_use_at": after(1.5).isoformat(), "document_date": "2031-03",
             "summary": "When the boats leave the north quay.", "aliases": ("boat times",)}
    assert await fields_of(cards, "doc-a:1") == known
    last = (await cards.history(REALM, key("doc-a:1"), may_read=anybody)).items[0].fields
    assert {name: (last[name].origin, last[name].by) for name in ("summary", "document_date", "title")} == {
        "summary": ("predicted", "model"), "document_date": ("derived", "code"), "title": ("derived", "code")}
    for gone, left in (({"summary": None}, {"aliases", "document_date"}), (guessed(aliases=[]), {"document_date"}),
                       ({"document_date": None, "summary": None}, set())):
        assert await write(cards, version(title="Summer 2031"), said=gone)
        assert set(await fields_of(cards, "doc-a:1")) == {*document_cards.STORED, *left}


async def test_a_document_that_is_indexed_again_keeps_its_card_under_the_new_number(cards):
    """Number 3 has the same file as number 2: the card moves, with its days, and it is no new version."""
    await write(cards, version(1))
    await write(cards, version(2), said={**ABOUT, **DATED}, cites=[Cited(KIM, "kb:doc-a.2.4")])
    before = await all_of_it(cards)
    again = version(3, previous=None, reindex_of=2)
    assert await write(cards, again) == 1
    there = await all_of_it(cards)
    assert set(there) == {"doc-a:1", "doc-a:3"} and there["doc-a:3"] == before["doc-a:2"]
    assert await write(cards, version(3, previous=None, title="Summer 2031")) == 2     # and from now on it is the 3
    assert await fields_of(cards, "doc-a:3") == {
        "title": "Summer 2031", "media_type": "text/markdown", "profiles": ("GUEST",),
        "sent_at": after(2).isoformat(), "in_use_at": after(2.5).isoformat(), "document_date": "2031-03",
        "summary": "When the boats leave the north quay.", "aliases": ("boat times",)}
    assert await write(cards, version(4, previous=3)) == 1
    walked = await cards.linked(REALM, [key("doc-a:4")], may_read=anybody, relations=[REPLACES], direction="back",
                                depth=9)
    assert given(walked) == ["doc-a:3", "doc-a:1"]


async def test_the_calls_of_one_document_may_come_in_any_order(cards):
    """Two jobs and a person write at the same time, and no one waits for the others. At the end the card is one."""
    again = version(3, previous=None, reindex_of=2)
    calls = {"the old number": lambda: write(cards, version(2), said=DATED, cites=[Cited(KIM, "kb:doc-a.2.4")]),
             "the new number": lambda: write(cards, again),
             "the new number, by who does not know": lambda: write(cards, version(3, previous=None)),
             "what the model said": lambda: write(cards, version(3, previous=None), said=ABOUT)}
    ends = []
    for order in permutations(calls):
        for name in order:
            await calls[name]()
        await write(cards, again)                                            # a job that is tried again ends the same
        there = await all_of_it(cards)
        assert set(there) == {"doc-a:3"}, order
        ends.append((there["doc-a:3"][0][0][2], there["doc-a:3"][1]))
        assert await cards.purge_subtree(REALM) == 3, order                  # the card, the first version and a person
    assert all(one == ends[0] for one in ends)
    assert all(part in ends[0][0] for part in (after(2).isoformat(), "boat times", '"2031-03"'))
    assert [link[:3] for link in ends[0][1]] == [("back", "cites", "p-17"), ("back", "replaces", "doc-a:1")]


WRONG = [
    ("other_realm", {"cites": [Cited(CardKey("gull/p-1", "person", "p-1"), "kb:doc-a.2.4")]}),
    ("unknown_kind", {"cites": [Cited(CardKey(REALM, "parcel", "p-1"), "kb:doc-a.2.4")]}),
    ("wrong_kinds", {"cites": [Cited(key("doc-b:1"), "kb:doc-a.2.4")]}),
    ("wrong_proof", {"cites": [Cited(KIM, "kb:doc-a.2.4", proof="first_name")]}),
    ("bad_ref", {"cites": [Cited(KIM, "page four")]}), ("bad_ref", {"cites": [Cited(KIM, "")]}),
    ("unknown_field", {"said": guessed(colour="red")}), ("unknown_field", {"said": {"colour": None}}),
    ("guessed", {"said": {"summary": CardField("x", "stated", "model")}}),
    ("guessed", {"said": {"summary": CardField("x", "predicted", "sender")}}), ("guessed", {"by": "model"}),
    ("unknown_author", {"by": "porter"}), ("bad_value", {"said": {"summary": "a text, and not a field"}}),
    ("bad_value", {"said": {"document_date": CardField("soon", "stated", "sender")}})]


@pytest.mark.parametrize("why, wrong", WRONG, ids=[f"{n}-{case[0]}" for n, case in enumerate(WRONG)])
async def test_what_a_store_refuses_is_refused_before_anything_is_written(cards, why, wrong):
    """Three writes make a card, and the last of them may be the one that is refused. No half of a card is left."""
    await write(cards, version(1), said=ABOUT)
    before, again = await all_of_it(cards), version(2, previous=None, reindex_of=1)
    with pytest.raises(CardRefused, match=f"^{why}$"):
        await write(cards, again, **{"cites": [Cited(LEE, "kb:doc-a.2.0")], **wrong})
    with pytest.raises(CardRefused, match="^other_realm$"):
        await write(cards, again, realm="gull")
    assert await all_of_it(cards) == before and await cards.purge_subtree(LEE.scope) == 0
    assert await write(cards, again, cites=[Cited(LEE, "kb:doc-a.2.0")]) == 1                          # beside it


async def test_the_words_of_a_caller_that_has_more_of_them(cards):
    cards.vocabulary = CardVocabulary(
        fields={**VOCABULARY.fields, "document": (*VOCABULARY.fields["document"], "valid_until"), "boat": ("name",)},
        relations=(*VOCABULARY.relations, CardRelation("sails_with", ("document",), ("boat",), ("line",))),
        authors=(*VOCABULARY.authors, "importer"), guesses=VOCABULARY.guesses)
    said = {"valid_until": CardField("2031-09", "stated", "importer"), **ABOUT}
    assert await write(cards, version(), said=said, by="importer") == 1
    assert await write(cards, version(title="Summer 2031"), by="importer") == 2
    assert (await fields_of(cards, "doc-a:1"))["valid_until"] == "2031-09"


# ── a call that stops, and an erasure in the middle of one ───────────────────────────────

AGAIN = version(3, previous=1, reindex_of=2)
CALL = {"said": ABOUT, "cites": [Cited(KIM, "kb:doc-a.3.4"), Cited(LEE, "kb:doc-a.3.5")]}


async def before_it(store) -> None:
    await write(store, version(1))
    await write(store, version(2), said=DATED)


async def watched(store, steps: Steps, gone: "set[str]", what: DocumentVersion = AGAIN) -> "int | None":
    async def erased(one: CardKey) -> bool:
        await steps()
        return not gone.isdisjoint((REALM, one.scope, one.ref))
    return await write(Watched(store, steps), what, erased=erased, **CALL)


async def test_a_call_that_stops_anywhere_is_finished_by_the_same_call(cards):
    steps = Steps()
    await before_it(cards)
    number = await watched(cards, steps, set())
    whole, many = await all_of_it(cards), steps.done
    assert number == 2 and many == 14 and set(whole) == {"doc-a:1", "doc-a:3"}               # CONTROL: nothing stops it

    for at, more in product(range(1, many + 1), (0, 99)):            # it fails once, or the database is gone for good
        await cards.purge_subtree(REALM)
        await before_it(cards)
        said = iter(range(100))

        async def stop() -> None:
            raise ConnectionError(f"number {next(said)}")
        with pytest.raises(ConnectionError, match="^number 0$"):     # what went wrong first is what the caller is told
            await watched(cards, Steps({n: stop for n in range(at, at + more + 1)}), set())
        assert await watched(cards, Steps(), set()) == 2
        assert await all_of_it(cards) == whole, at


#: Who is erased while the card of number 3 is written, and what has to be there at the end: each version, with what it
#: points at. One version may be erased alone, and a file that was indexed again is one version under two numbers.
LEFT = {key("doc-a:1").scope: {}, REALM: {}, KIM.scope: {"doc-a:1": [], "doc-a:3": ["doc-a:1", "p-18"]},
        "doc-a:3": {"doc-a:1": []}, "doc-a:1": {"doc-a:3": ["p-17", "p-18"]}}
WHO = pytest.mark.parametrize("who", LEFT, ids=["document", "company", "person", "this-version", "the-one-before"])


def erasure(store, who: str, gone: "set[str]"):
    """The two halves of an erasure, and both at once: it leaves its mark, and then it deletes."""
    async def mark() -> None:
        gone.add(who)

    async def purge() -> int:
        return await (store.remove(REALM, [key(who)]) if ":" in who else store.purge_subtree(who))

    async def both() -> None:
        await mark()
        await purge()
    return mark, purge, both


def moments(store, last: int) -> "list[tuple[int, int]]":
    """When two things fall in the middle of a writing: each at any step of it, and the first one first. On a database,
    where every call is a connection, they fall at one step or at two that follow each other."""
    return [(one, two) for one, two in combinations_with_replacement(range(1, last + 1), 2)
            if isinstance(store, InMemoryCardStore) or two - one < 2]


async def nothing_is_left(store, who: str, at: object) -> None:
    """Of who was erased, not even a key. What is another's stays."""
    there = {ref: sorted(link[2] for link in links if link[0] == "back")
             for ref, (_, links) in (await all_of_it(store)).items()}
    assert there == LEFT[who], at
    assert await erasure(store, who, set())[1]() == 0, at


@WHO
async def test_who_is_erased_in_the_middle_of_a_writing_stays_erased(cards, who):
    """The two halves of a purge fall before every step of the writing, and after the last one."""
    steps, gone = Steps(), set()
    await before_it(cards)
    await watched(cards, steps, gone)
    mark, purge, both = erasure(cards, who, gone)
    for marked, purged in moments(cards, steps.done + 1):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        gone.clear()
        what = Steps({marked: both} if marked == purged else {marked: mark, purged: purge})
        number = await watched(cards, what, gone)
        for at, late in ((marked, mark), (purged, purge)):
            if at > what.done:                                       # the writing had ended by then
                await late()
        await nothing_is_left(cards, who, (marked, purged))
        if "doc-a:3" in LEFT[who]:
            assert number == 2
        else:                                                        # the last four questions begin with this version
            assert (number is None) is (marked <= steps.done - 3), (marked, purged)


@WHO
async def test_a_call_that_stopped_leaves_nothing_of_who_was_erased_when_it_is_made_again(cards, who):
    """The purge runs in the middle of a writing that stops later, so nobody asked after what it wrote."""
    steps, gone = Steps(), set()
    await before_it(cards)
    await watched(cards, steps, gone)
    _, _, both = erasure(cards, who, gone)

    async def stop() -> None:
        raise ConnectionError("the database went away")

    async def last_words() -> None:
        await both()
        await stop()
    for purged, stopped in moments(cards, steps.done):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        gone.clear()
        what = Steps({purged: last_words} if purged == stopped else {purged: both, stopped: stop})
        with contextlib.suppress(ConnectionError):                   # it may end before it comes to that step
            await watched(cards, what, gone)
        assert await watched(cards, Steps(), gone) == (2 if "doc-a:3" in LEFT[who] else None)
        await nothing_is_left(cards, who, (purged, stopped))


@pytest.mark.parametrize("who", [key("doc-a:1").scope, REALM], ids=["document", "company"])
async def test_a_call_that_stopped_leaves_no_card_of_who_was_erased_meanwhile(cards, who):
    """Nobody may come to make that call again, and nobody erases a document twice: what it wrote goes with it."""
    steps, gone = Steps(), set()
    await before_it(cards)
    await watched(cards, steps, gone)
    _, _, both = erasure(cards, who, gone)

    async def stop() -> None:
        raise ConnectionError("the database went away")

    async def last_words() -> None:
        await both()
        await stop()
    for purged, stopped in moments(cards, steps.done):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        gone.clear()
        what = Steps({purged: last_words} if purged == stopped else {purged: both, stopped: stop})
        with contextlib.suppress(ConnectionError):
            await watched(cards, what, gone)
        assert await all_of_it(cards) == {}, (purged, stopped)


async def test_a_call_that_stopped_takes_out_no_card_that_was_there_before_it(cards):
    async def stop() -> None:
        raise asyncio.CancelledError                                 # the deadline of a job, or the end of the process
    await before_it(cards)
    old, _ = (await all_of_it(cards))["doc-a:2"]
    for at in range(1, 15):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        with pytest.raises(asyncio.CancelledError):
            await watched(cards, Steps({at: stop}), set())
        there = await all_of_it(cards)
        assert there.pop("doc-a:1") and len(there) == 1, at          # under one number or under the other, with what
        [(states, _)] = there.values()                               # a model said of it
        assert states[-len(old):] == old, at
    await cards.purge_subtree(REALM)
    for at in range(1, 11):                                          # and of a document that had none, none stays
        with pytest.raises(asyncio.CancelledError):
            await watched(cards, Steps({at: stop}), set(), version(1))
        assert await all_of_it(cards) == {}, at
    assert await watched(cards, Steps({11: stop}), set(), version(1)) == 1                   # CONTROL: that was all


async def test_what_a_stopped_call_wrote_again_word_for_word_goes_out_too(cards):
    """A purge took those words in the middle of the call, so now they are there by this call alone."""
    gone: "set[str]" = set()
    _, _, both = erasure(cards, REALM, gone)

    async def stop() -> None:
        raise ConnectionError("the database went away")
    for stopped in range(7, 14):                                     # the card is the sixth thing, and then the links
        gone.clear()
        assert await watched(cards, Steps(), gone, version(2)) == 1
        with pytest.raises(ConnectionError):
            await watched(cards, Steps({6: both, stopped: stop}), gone, version(2))
        assert await all_of_it(cards) == {}, stopped


async def test_a_call_that_stopped_while_two_cards_became_one_takes_out_neither(cards):
    """Number 3 has a card of its own when somebody says that it is number 2, indexed again."""
    async def stop() -> None:
        raise ConnectionError("the database went away")
    for at in range(1, 15):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        await write(cards, version(3), said=ABOUT)
        with pytest.raises(ConnectionError):
            await watched(cards, Steps({at: stop}), set())
        both = {**await fields_of(cards, "doc-a:2"), **await fields_of(cards, "doc-a:3")}
        assert both["summary"] and both["document_date"] == "2031-03", at


async def test_a_new_version_gets_no_card_while_it_cites_a_key_that_lives_elsewhere(cards):
    await write(cards, version(1, "doc-b"), cites=[Cited(KIM, "kb:doc-b.1.0")])
    for _ in range(2):
        with pytest.raises(CardRefused, match="^scope_moved$"):
            await write(cards, version(1), cites=[Cited(replace(KIM, scope=f"{REALM}/crew/p-17"), "kb:doc-a.1.0")])
        assert set(await all_of_it(cards)) == {"doc-b:1"}
    assert await write(cards, version(1), cites=[Cited(KIM, "kb:doc-a.1.0")]) == 1


async def linked_before_its_card(store) -> "dict[str, tuple]":
    """Number 2 has no card yet, and two links: number 3 was written first, and somebody said that it took the place of
    another document. Number 1 has its card."""
    await store.purge_subtree(REALM)
    await write(store, version(1), said=ABOUT, cites=[Cited(KIM, "kb:doc-a.1.4")])
    await write(store, version(3))
    await write(store, version(1, "doc-b", title="Ferry hours"))
    await store.link(REALM, key("doc-a:2"), REPLACES, key("doc-b:1"), proof=ANSWER, proof_ref="form-9", by=SENDER,
                     at=after(7))
    return await all_of_it(store)


async def test_a_call_that_stopped_takes_out_nothing_that_another_call_wrote(cards):
    async def stop() -> None:
        raise ConnectionError("the database went away")
    there, steps = await linked_before_its_card(cards), Steps()
    assert [[link[2] for link in links] for _, links in there.values()] == [["p-17"], ["doc-a:2"], ["doc-a:2"]]
    await watched(cards, steps, set(), version(2))
    whole = await all_of_it(cards)
    for at in range(1, steps.done + 1):
        assert await linked_before_its_card(cards) == there
        with pytest.raises(ConnectionError):
            await watched(cards, Steps({at: stop}), set(), version(2))
        assert await all_of_it(cards) == there, at
        assert await watched(cards, Steps(), set(), version(2)) == 1 and await all_of_it(cards) == whole, at


@pytest.mark.parametrize("who", [key("doc-a:1").scope, key("doc-b:1").scope, REALM],
                         ids=["document", "the-other-document", "company"])
async def test_an_erasure_while_a_card_is_taken_back_leaves_not_even_a_key(cards, who):
    """The links of others are made again then, and a purge that came right before does not see them."""
    gone, steps = set(), Steps()
    _, purge, both = erasure(cards, who, gone)

    async def stop() -> None:
        raise ConnectionError("the database went away")
    await linked_before_its_card(cards)
    await watched(cards, steps, gone, version(2))
    for late in range(1, 12):                                        # after the last question, that gets no answer
        await linked_before_its_card(cards)
        gone.clear()
        with pytest.raises(ConnectionError):
            await watched(cards, Steps({steps.done: stop, steps.done + late: both}), gone, version(2))
        assert gone and await purge() == 0, late


@WHO
async def test_who_was_erased_before_a_writing_is_not_written_for_a_moment(cards, who):
    """The last questions would take it out again. But a writing may stop before them, and then nothing would."""
    async def stop() -> None:
        raise ConnectionError("the database went away")
    gone: "set[str]" = set()
    _, purge, both = erasure(cards, who, gone)
    for at in range(1, 15):
        await cards.purge_subtree(REALM)
        await before_it(cards)
        await both()
        with contextlib.suppress(ConnectionError):
            await watched(cards, Steps({at: stop}), gone)
        assert await purge() == 0, at


async def test_an_answer_about_an_erasure_that_is_no_answer_stops_the_writing(cards):
    async def says(answer):
        return answer
    for answer in (None, 0, "no", "", []):
        with pytest.raises(TypeError, match="erased must answer True or False"):
            await write(cards, version(), erased=lambda _, answer=answer: says(answer))
    with pytest.raises(TypeError):
        await write(cards, version(), erased=lambda _: False)                # not a promise
    with pytest.raises(TypeError, match="erased"):
        await document_cards.write(cards, REALM, version())                  # and there is no default
    assert await all_of_it(cards) == {}


async def test_with_no_answer_about_one_of_them_nothing_is_written(cards):
    """Each of the four is asked about before the first write, and no answer about any one of them is no writing."""
    await before_it(cards)
    there, asked = await all_of_it(cards), []
    every = [key("doc-a:3"), key("doc-a:1"), KIM, LEE]
    for who in every:
        for answer, refused in ((ConnectionError("no marks"), ConnectionError), (None, TypeError), ("no", TypeError)):
            async def erased(one: CardKey, who=who, answer=answer) -> bool:
                if one == who and isinstance(answer, Exception):
                    raise answer
                return answer if one == who else False
            with pytest.raises(refused):
                await write(cards, AGAIN, erased=erased, **CALL)
            assert await all_of_it(cards) == there, (who, answer)

    async def here(one: CardKey) -> bool:
        asked.append(one)
        return False
    assert await write(cards, AGAIN, erased=here, **CALL) == 2 and asked == every * 2        # CONTROL: and then it is


def test_the_question_about_an_erasure_has_one_definition():
    assert document_cards.Erased is Erased and document_cards.was_erased is was_erased
    assert inspect.signature(document_cards.write).parameters["erased"].annotation == "Erased"
    assert "must answer True or False" not in inspect.getsource(document_cards)


# ── the whole story, with the document store ─────────────────────────────────────────────

@pytest.mark.parametrize("keep", [0, 3], ids=["keeps-none", "keeps-three"])
@pytest.mark.parametrize("kind", KINDS)
async def test_the_story_of_a_document_from_its_first_version_to_its_end(kind, keep):
    """Sent, sent again, indexed again, sent once more, opened to one more label and erased. ``docs`` and ``cards`` are
    told nothing of each other: what the card says comes from what the document store answers."""
    cards = await fresh(kind, DSN, VOCABULARY)
    docs = await store_factory(kind, DSN)(keep_old_versions=keep)
    made = await docs.create_document(OWNER, title="Timetable", profiles=["GUEST"], media_type="text/markdown")
    other = await docs.create_document(OWNER, title="Price list", profiles=["GUEST"], media_type="text/markdown")
    sent: "dict[int, KbVersion]" = {}

    async def publish(job, *args, document=made.id, **how) -> int:
        before = (await docs.get_document(OWNER, document)).active
        out = await job(docs, OWNER, document, *args, embedder=StubEmbedder(), **how)
        now = await docs.get_document(OWNER, document)
        assert out.status == "ready" and now.active != before
        text = await docs.read_version(OWNER, document, now.active.version, profile="GUEST", limit=1)
        await write(cards, DocumentVersion.of(now, text, before=before))
        if document == made.id:
            sent[now.active.version] = now.active
        return now.active.version

    async def days(number: int) -> "tuple[str, str]":
        said = await fields_of(cards, f"{made.id}:{number}")
        return said["sent_at"], said["in_use_at"]

    def own(number: int) -> "tuple[str, str]":
        return sent[number].created_at.isoformat(), sent[number].finished_at.isoformat()

    assert await publish(ingest, document=other.id, data=b"# Prices\n\nTwo shells.\n", embed_model=MODEL_A) == 1
    assert await publish(ingest, data=b"# Summer\n\nAt nine.\n", embed_model=MODEL_A) == 1
    assert await publish(ingest, data=b"# Autumn\n\nAt ten.\n", embed_model=MODEL_A) == 2
    await write(cards, DocumentVersion.of(await docs.get_document(OWNER, made.id)), said=ABOUT,
                cites=[Cited(KIM, f"kb:{made.id}.2.0")])
    assert await publish(reindex, embed_model=MODEL_B) == 3                     # the same file, and another number
    assert set(await all_of_it(cards)) == {f"{made.id}:1", f"{made.id}:3", f"{other.id}:1"}
    assert await days(3) == own(2) != own(3) and (await fields_of(cards, f"{made.id}:3"))["summary"]
    assert await publish(ingest, data=b"# Winter\n\nAt noon.\n", embed_model=MODEL_A) == 4
    [found] = (await find(cards, "timetable", compare=True)).items
    assert (found.card.key.ref, found.previous.card.key.ref) == (f"{made.id}:4", f"{made.id}:3")
    walked = await cards.linked(REALM, [found.card.key], may_read=anybody, relations=[REPLACES], direction="back",
                                depth=9)
    assert [document_of(one.card.key)[1] for one in walked.items] == [3, 1] and await days(1) == own(1)
    # Today the document is opened to the team as well: to them, what it said before today stays closed.
    assert await docs.set_profiles(OWNER, made.id, ["GUEST", "TEAM"])
    assert await write(cards, DocumentVersion.of(await docs.get_document(OWNER, made.id))) == 2
    for profile, before in (("TEAM", None), ("GUEST", f"{made.id}:3")):
        [found] = (await find(cards, "timetable", compare=True, profile=profile)).items
        assert (found.card.key.ref, found.previous and found.previous.card.key.ref) == (f"{made.id}:4", before)
    # The text of an old version is there while the document store keeps it, and its card for as long as the document.
    kept = [await docs.read_version(OWNER, made.id, number, profile="GUEST") is not None for number in (1, 2, 3)]
    assert kept == ([True, False, True] if keep else [False] * 3)
    assert await publish(reindex, embed_model=MODEL_B) == 5
    assert [document_of(one)[1] for one in (await cards.keys(REALM, DOCUMENT, may_read=anybody,
                                                             scope=scope_of(OWNER, made.id))).items] == [1, 3, 5]
    assert (await cards.linked(REALM, [KIM], may_read=anybody)).items[0].card.key.ref == f"{made.id}:3"
    # The document is erased, and then the person.
    assert await docs.delete_document(OWNER, made.id) and await cards.purge_subtree(scope_of(OWNER, made.id)) == 3
    assert given(await find(cards, ["timetable", "price list"])) == [f"{other.id}:1"]
    assert (await cards.linked(REALM, [KIM], may_read=anybody)).items == ()
    assert await cards.purge_subtree(KIM.scope) == 1                            # her key was all that was left of it
    assert await cards.purge_subtree(OWNER) == 1 and await cards.purge_subtree(REALM) == 0


# ── finding it ───────────────────────────────────────────────────────────────────────────

async def shelf(cards) -> None:
    """Five documents, and an older version of two of them."""
    crew = guessed(summary="Who steers in the fog, and who ties the boat at the quay.")
    for ref, title, said in (
            ("doc-a:1", "Winter timetable", guessed(aliases=["boat times"], summary="When they leave, in the snow.")),
            ("doc-a:2", "Summer timetable", guessed(aliases=["boat times"], summary="When they leave the north quay.")),
            ("doc-b:1", "Price list", guessed(document_type="price_list", summary="What a bicycle costs.")),
            ("doc-c:1", "Crew handbook", crew), ("doc-c:2", "Crew handbook", crew),
            ("doc-d:3", "Tabela de preços da balsa", {}),
            ("doc-e:1", "Fares for groups", guessed(aliases=["price list"]))):
        document, number = ref.split(":")
        await write(cards, version(int(number), document, title=title, previous=None), said=said)


@pytest.mark.parametrize("question, refs, verdict", [
    ("summer timetable", ["doc-a:2"], "one"), ("SUMMER Timetables", ["doc-a:2"], "one"),
    ("winter timetable", ["doc-a:2"], "one"), ("in the snow", [], "none"),      # of the last version alone
    ("who steers", ["doc-c:2"], "one"), ("boat", ["doc-a:2", "doc-c:2"], "one"),        # its own name, then a summary
    ("the quay", ["doc-a:2", "doc-c:2"], "tied"), ("price list", ["doc-b:1", "doc-e:1"], "tied"),
    ("groups, price list", ["doc-e:1", "doc-b:1"], "one"), ("tabela de precos", ["doc-d:3"], "one"),
    ("PREÇOS", ["doc-d:3"], "one"), ("helicopter", [], "none"), ("", [], "none"), ("the of and", [], "none"),
    ([], [], "none"), (["helicopter", "crew handbook"], ["doc-c:2"], "one"), (["", "bicycle"], ["doc-b:1"], "one"),
    ("please send me the handbook of our crew", ["doc-c:2"], "one"),
    ("please could somebody send me the handbook", [], "none"),
])
async def test_a_document_is_found_by_the_words_of_its_card(cards, question, refs, verdict):
    await shelf(cards)
    found = await find(cards, question)
    assert (given(found), found.verdict, found.truncated) == (refs, verdict, False)
    assert found.separates is (verdict == "one") and found.verdict in VERDICTS
    assert all(0.3 <= one.score <= 1 and one.named <= one.score and one.previous is None for one in found.items)


async def test_the_last_version_is_the_one_with_the_highest_number(cards):
    for number in (9, 10, 2):
        await write(cards, version(number, previous=None))
    await cards.put(REALM, CardKey(scope_of(OWNER, "doc-a"), DOCUMENT, "zz-cover"),          # a card of no version
                    describe(version(99)).fields, at=after(0))
    assert given(await find(cards, "summer timetable")) == ["doc-a:10"]


async def test_the_title_an_alias_and_the_type_are_names_and_the_summary_is_not(cards):
    await write(cards, version(1, title="Quay"), said=guessed(aliases=["lamp"], document_type="rope", summary="Sail."))
    for question, named in (("quay", 1), ("lamp", 1), ("rope", 1), ("sail", 0), ("sail lamp", .5)):
        [one] = (await find(cards, question)).items
        assert (one.score, one.named) == (1, named), question


async def test_the_order_is_by_the_words_then_by_the_name_then_the_newest(cards):
    for ref, title, summary, day in (("doc-a", "Quay", "Lamp rope sail.", 1), ("doc-b", "Quay lamp", "Rope sail.", 1),
                                     ("doc-c", "Quay lamp", "Rope sail.", 5), ("doc-d", "Quay lamp rope", "", 9),
                                     ("doc-e", "Quay lamp", "Rope sail.", 1)):
        await write(cards, version(1, ref, title=title, sent_at=after(1 / day),   # what came last was sent first
                                   in_use_at=after(day) if ref != "doc-e" else None), said=guessed(summary=summary))
    found = await find(cards, "quay lamp rope sail")
    assert [(one.card.key.ref[:5], one.score, one.named) for one in found.items] == [
        ("doc-c", 1, .5), ("doc-b", 1, .5), ("doc-e", 1, .5), ("doc-a", 1, .25), ("doc-d", .75, .75)]
    assert found.verdict == "tied" and not found.truncated
    for limit, compare in product((1, 2, 5, 100), (False, True)):
        cut = await find(cards, "quay lamp rope sail", limit=limit, compare=compare)
        assert (cut.items, cut.truncated, cut.verdict) == (found.items[:limit], limit < 5, "tied")   # of what was found
    for floor in (.8, 1):
        assert given(await find(cards, "quay lamp rope sail", floor=floor)) == [
            "doc-c:1", "doc-b:1", "doc-e:1", "doc-a:1"]
    # Indexed again, and given another title much later, a version is as old as it was.
    await write(cards, version(2, "doc-b", previous=None, reindex_of=1, title="Quay lamp"))
    await write(cards, version(2, "doc-b", previous=None, title="Lamp quay", sent_at=after(30), in_use_at=after(30)))
    assert given(await find(cards, "quay lamp rope sail", limit=3)) == ["doc-c:1", "doc-b:2", "doc-e:1"]
    for floor, many in ((.25, 4), (.26, 0)):                                      # one word of the four: enough or not
        assert len((await find(cards, "sail mast oar deck", floor=floor)).items) == many
    assert given(await find(cards, "anchor", floor=0)) == []                      # it has no word of the question
    for name, wrong in (*product(["floor"], (1.1, -1, float("nan"), True)), *product(["limit"], (0, 101, True))):
        with pytest.raises(ValueError, match=name):
            await find(cards, "quay", **{name: wrong})


async def test_a_word_of_a_summary_does_not_choose_between_two_documents_of_one_name(cards):
    """``one`` sends the caller to the text of one document, and the other one of that name is not looked into. But a
    summary is what a model guessed, and its word may be in the question by courtesy: «do me the favour»."""
    for ref, title, said in (
            ("doc-a", "Bakery contract", guessed(aliases=["flour contract"],
                                                 summary="In favour of a bakery. Runs a year.")),
            ("doc-b", "Bakery contract", guessed(summary="The rent of the shed.")),
            ("doc-c", "Notice", guessed(summary="A bakery contract for the school."))):
        await write(cards, version(1, ref, title=title), said=said)
    for question, first, verdict in (
            ("the bakery contract", "doc-a:1", "tied"), ("do me the favour: the bakery contract", "doc-a:1", "tied"),
            ("until when does the bakery contract run", "doc-a:1", "tied"),
            ("could somebody please send me tomorrow, as a favour, the bakery contract", "doc-a:1", "tied"),
            ("the rent in the bakery contract", "doc-b:1", "tied"),
            ("the bakery contract for the school", "doc-c:1", "tied"),            # a summary has it all, and no name
            ("as a favour: the bakery contract for the school", "doc-a:1", "tied"),         # the other one comes third
            ("the flour contract", "doc-a:1", "one"), ("the rent of the shed", "doc-b:1", "one"),
            ("the rent of the shed for a year", "doc-b:1", "one")):               # in no name: the words alone count
        found = await find(cards, question)
        assert (found.items[0].card.key.ref, found.verdict) == (first, verdict), question
    alone = await find(cards, "the bakery contract", may_read=lambda one: one != key("doc-b:1"))
    assert alone.separates and given(alone) == ["doc-a:1", "doc-c:1"]             # nor is she told of another
    await cards.link(REALM, key("doc-a:1"), REPLACES, key("doc-b:1"), proof=ANSWER, proof_ref="form-9", by=SENDER,
                     at=after(7))
    for question in ("the bakery contract", "could somebody please send me tomorrow, as a favour, the bakery contract"):
        found = await find(cards, question)                                       # one that lost its place is not in
        assert found.separates and given(found)[0] == "doc-a:1", question         # the way, above ``floor`` or below


async def test_the_words_are_cut_by_a_function_the_caller_may_change(cards):
    await shelf(cards)
    await write(cards, version(1, "doc-f", title="Расписание парома"))

    def threes(text: str) -> "set[str]":
        return {f" {word} "[n:n + 3] for word in lexical.terms(text) for n in range(len(word))}
    assert given(await find(cards, "sumer timetabel")) == []                                     # two slips of the pen
    found = await find(cards, "sumer timetabel", words=threes, floor=.5)
    assert given(found) == ["doc-a:2"] and found.separates
    assert given(await find(cards, "расписание")) == []                         # the words of this library are Latin
    assert given(await find(cards, "РАСПИСАНИЕ", words=lexical.query_terms)) == ["doc-f:1"]
    assert given(await find(cards, "boat times", words=str.splitlines)) == ["doc-a:2"]           # each name is one line
    for wrong in (str.lower, lambda _: None, lambda _: 7):
        with pytest.raises(TypeError):
            await find(cards, "quay", words=wrong)


async def test_a_document_that_another_took_the_place_of_is_left_out(cards):
    """Whoever sent «Ferry hours» said that it takes the place of the timetable: two documents, and one answer."""
    await shelf(cards)
    newer, older = key("doc-h:1"), key("doc-a:2")

    async def refs(**how) -> "list[str]":
        return given(await find(cards, ["summer timetable", "ferry hours"], **how))
    assert await cards.link(REALM, newer, REPLACES, older, proof=ANSWER, proof_ref="form-9", by=SENDER, at=after(7))
    assert await refs() == ["doc-a:2"]                                            # it says nothing yet
    await write(cards, version(1, "doc-h", title="Ferry hours"))
    assert await refs() == ["doc-h:1"] and await refs(may_read=lambda one: one != newer) == ["doc-a:2"]
    assert given(await find(cards, "summer timetable")) == []                     # nor is it found by its own name
    [found] = (await find(cards, "ferry hours", compare=True)).items
    assert (found.previous.card.key, found.previous.proof, found.previous.by) == (older, "answer", "sender")
    await write(cards, version(2, "doc-h", title="Ferry hours"))                  # the place stays taken
    await write(cards, version(3, "doc-a", previous=None, reindex_of=2, title="Summer timetable"))
    assert await refs() == ["doc-h:2"]
    await write(cards, version(4, "doc-a", title="Summer timetable"))             # until there is a new version of it,
    assert await refs() == ["doc-a:4", "doc-h:2"]
    await cards.link(REALM, key("doc-h:1"), REPLACES, key("doc-h:2"), proof=ANSWER, proof_ref="form-9", by=SENDER,
                     at=after(8))                                                 # of one document the number says it
    await cards.remove(REALM, [key("doc-a:4")])
    assert await refs() == ["doc-h:2"]
    assert await cards.purge_subtree(newer.scope) == 2 and await refs() == ["doc-a:3"]            # or the other is gone


async def test_to_compare_brings_the_version_before(cards):
    await shelf(cards)
    await write(cards, version(3, "doc-a", title="Autumn timetable"))             # in the place of number 2
    await write(cards, version(2, "doc-b", title="Price list"))
    await cards.link(REALM, key("doc-b:2"), REPLACES, key("doc-e:1"), proof=ANSWER, proof_ref="form-9", by=SENDER,
                     at=after(99))
    [one] = (await find(cards, "autumn timetable", compare=True)).items
    assert (one.card.key.ref, one.previous.card.key.ref, one.previous.proof_ref) == ("doc-a:3", "doc-a:2", "doc-a:2")
    assert (await find(cards, "autumn timetable")).items[0].previous is None      # only whoever asks for it
    assert one.previous.card.state.fields["title"].value == "Summer timetable"
    [one] = (await find(cards, "price list", compare=True)).items                 # its own one, before another document
    assert (one.card.key.ref, one.previous.card.key.ref) == ("doc-b:2", "doc-b:1")
    found = await find(cards, "price list", compare=True, may_read=lambda one: one != key("doc-b:1"))
    assert [one.previous.card.key.ref for one in found.items] == ["doc-e:1"]
    [one] = (await find(cards, "crew handbook", compare=True)).items
    assert one.previous is None                                                   # nobody said what it came after
    await write(cards, version(8, "doc-c", title="Crew handbook"))                # after number 7, that has no card:
    [one] = (await find(cards, "crew handbook", compare=True)).items              # nobody knows who could read it
    assert one.previous is None and given(await cards.linked(
        REALM, [key("doc-c:8")], may_read=anybody, direction="back")) == ["doc-c:7"]
    hidden = await find(cards, "autumn timetable", compare=True, may_read=lambda one: one != key("doc-a:2"))
    assert hidden.items[0].previous is None and hidden.verdict == "one"
    paper = CardKey(f"{OWNER}/doc-p", DOCUMENT, "paper-7")                        # no version of any document
    await cards.put(REALM, paper, describe(version(1, title="On paper")).fields, at=after(0))
    await cards.link(REALM, key("doc-d:3"), REPLACES, paper, proof=ANSWER, proof_ref="form-9", by=SENDER, at=after(9))
    assert (await find(cards, "tabela", compare=True)).items[0].previous.card.key == paper
    # Number 2 was taken out of the document store and not from here, so now number 3 is said to come after 1 too.
    await write(cards, version(3, "doc-a", previous=1, title="Autumn timetable"))
    [one] = (await find(cards, "autumn timetable", compare=True)).items
    assert one.previous.card.key.ref == "doc-a:2"                                 # the nearest that there is


def test_a_version_was_open_to_the_labels_its_card_has_and_to_no_other():
    def says(**fields) -> CardState:
        return CardState(1, fields, after(1), after(1))
    state = says(**describe(version(1, profiles=["GUEST", "TEAM"])).fields)
    for profile, open_ in (("GUEST", True), (" TEAM ", True), (["CREW", "TEAM"], True), ({"CREW", "GUEST"}, True),
                           ("CREW", False), ("guest", False), ("GUES", False), (("CREW", "G"), False)):
        assert could_read(state, profile) is open_, profile
    for closed in (None, says(**describe(version(1, profiles=())).fields),
                   says(profiles=CardField("GUEST", "derived", "code")),          # one text is no list of labels,
                   says(profiles=CardField(["GUEST"], "stated", "sender")),       # and only the document store says
                   says(**guessed(profiles=["GUEST"]))):                          # who may read: nobody guesses it
        assert could_read(closed, "GUEST") is False and could_read(closed, "G") is False
    for nobody_ in ("", "  ", [], [""]):
        with pytest.raises(ValueError, match="no wildcard reader"):
            could_read(state, nobody_)
    with pytest.raises(TypeError):
        could_read(state, None)


async def test_an_old_version_is_for_whoever_could_read_it_then_and_may_read_it_now(cards):
    """The labels are those of the document, and a document has only the ones of today. Its card has the ones that each
    version had while it was in use."""
    async def seen(profile, may_read=anybody) -> "tuple":
        found = await find(cards, "summer timetable", compare=True, profile=profile, may_read=may_read)
        return tuple((one.card.key.ref, one.previous and one.previous.card.key.ref) for one in found.items)

    await write(cards, version(1, profiles=["TEAM"]))
    assert (await seen("TEAM"), await seen("GUEST")) == ((("doc-a:1", None),), ())
    await write(cards, version(2, profiles=["TEAM"]))
    await write(cards, version(2, profiles=["GUEST", "TEAM"]))                    # opened to guests while 2 is in use
    assert await seen("TEAM") == (("doc-a:2", "doc-a:1"),)
    assert await seen("GUEST") == (("doc-a:2", None),) == await seen(["GUEST", "CREW"])      # not that there is one
    assert await seen(["CREW", "GUEST", "TEAM"]) == (("doc-a:2", "doc-a:1"),)
    assert await seen("TEAM", lambda one: one != key("doc-a:1")) == (("doc-a:2", None),)     # then, but not now
    await write(cards, version(3, profiles=["GUEST"]))                            # and number 3 is closed to the team
    assert (await seen("TEAM"), await seen("GUEST")) == ((), (("doc-a:3", "doc-a:2"),))
    await write(cards, version(3, profiles=[]))                                   # now it is open to nobody,
    assert [await seen(one) for one in ("TEAM", "GUEST")] == [(), ()]
    await write(cards, version(3, profiles=None))                                 # and who does not know opens nothing
    assert [await seen(one) for one in ("TEAM", "GUEST")] == [(), ()]
    await write(cards, version(3, profiles=["GUEST"]))
    await write(cards, version(3, profiles=None))
    assert await seen("GUEST") == (("doc-a:3", "doc-a:2"),)
    assert [(await fields_of(cards, f"doc-a:{n}")).get("profiles") for n in (1, 2, 3)] == [
        ("TEAM",), ("GUEST", "TEAM"), ("GUEST",)]                                 # nothing touched the ones before
    # To take the place of another document is a thing that is said by a version too.
    await write(cards, version(1, "doc-b", title="Ferry hours", profiles=["TEAM"]))
    await cards.link(REALM, key("doc-b:1"), REPLACES, key("doc-a:3"), proof=ANSWER, proof_ref="form-9", by=SENDER,
                     at=after(9))
    assert (await seen("GUEST"), await seen(["GUEST", "TEAM"])) == ((("doc-a:3", "doc-a:2"),), ())
    for wrong in ({"profile": ""}, {"profile": []}):
        with pytest.raises(ValueError, match="no wildcard reader"):
            await find(cards, "quay", **wrong)
    for missing in ("profile", "may_read"):                                       # neither question has a default
        with pytest.raises(TypeError, match=missing):
            await document_cards.find(cards, REALM, "quay", **{
                name: one for name, one in (("profile", "GUEST"), ("may_read", anybody)) if name != missing})


async def test_a_document_that_many_may_read_has_a_card_too(cards):
    """A label may be a pair, as «who» at «which desk», so a document that is for everybody has many of them."""
    labels = [f"{who}@{desk}" for who in ("GUEST", "CREW", "TEAM", "OWNER", "ROOM") for desk in range(9)]
    await write(cards, version(1, profiles=labels))
    for label in labels:
        assert given(await find(cards, "summer timetable", profile=label)) == ["doc-a:1"], label
    assert [given(await find(cards, "summer timetable", profile=one)) for one in ("GUEST", "GUEST@9")] == [[], []]


@pytest.mark.parametrize("kind", KINDS)
async def test_a_version_that_is_not_there_any_more_is_no_error(kind):
    """The document store keeps one old version, so the first one is gone when the third comes. Its card is not: it says
    what there was, until somebody takes it out. And a job that is late may still point at it."""
    cards = await fresh(kind, DSN, VOCABULARY)
    docs = await store_factory(kind, DSN)(keep_old_versions=1)
    made = await docs.create_document(OWNER, title="Summer timetable", profiles=["GUEST"], media_type="text/markdown")
    calls = []
    for text in (b"At nine.", b"At ten.", b"At noon."):
        before = (await docs.get_document(OWNER, made.id)).active
        await ingest(docs, OWNER, made.id, data=text, embedder=StubEmbedder(), embed_model=MODEL_A)
        calls.append(DocumentVersion.of(await docs.get_document(OWNER, made.id), before=before))
        await write(cards, calls[-1])

    async def text_of(number: int):
        return await docs.read_version(OWNER, made.id, number, profile="GUEST")

    def scoped(number: int) -> CardKey:
        return version_key(OWNER, made.id, number)

    async def earlier() -> "list[tuple[int, bool]]":
        """Each version behind the one in use, as the links go, and whether its card says something."""
        walked = await cards.linked(REALM, [scoped(3)], may_read=anybody, relations=[REPLACES], direction="back",
                                    depth=9)
        return [(document_of(one.card.key)[1], one.card.state is not None) for one in walked.items]
    assert await text_of(1) is None and (await text_of(3)).previous == 2 and await earlier() == [(2, True), (1, True)]
    # Number 2 has something that must disappear: out it goes, with its card, and the third one points at nothing.
    assert await cards.remove(REALM, [scoped(2)]) == 1 and await earlier() == []
    [found] = (await find(cards, "summer timetable", compare=True)).items
    assert (found.card.key, found.previous) == (scoped(3), None)
    for late in (calls[2], calls[2]):                                             # twice, and it says only a number
        assert await write(cards, late) == 1 and await earlier() == [(2, False)]
    found = await find(cards, "summer timetable", compare=True)
    assert found.items[0].previous is None and found.verdict == "one" and not found.truncated
    assert await write(cards, calls[1]) == 1 and await earlier() == [(2, True), (1, True)]     # a late card of number 2

    async def erased(one: CardKey) -> bool:                                       # unless the caller left a mark
        return one == scoped(2)
    assert await write(cards, calls[2], erased=erased) == 1 and await earlier() == []
    assert await write(cards, calls[1], erased=erased) is None and await cards.remove(REALM, [scoped(2)]) == 0


async def test_what_a_reader_may_not_see_changes_nothing_of_the_answer(cards):
    """A shelf this reader may read, and then, in the same company, documents, versions, links and people that she
    may not, and others that she may read today and could not then. Each question is answered as it was before."""
    rng, mine = random.Random(20), {f"doc-{letter}" for letter in "abcdefgh"}
    words = ["summer", "winter", "timetable", "price", "list", "crew", "quay", "boat", "fog"]

    def may_read(one: CardKey) -> bool:
        about = document_of(one)
        return about is not None and (about[0] in mine or about[0].startswith("opened-"))

    def some() -> str:
        return " ".join(rng.sample(words, rng.randrange(1, 4)))

    async def publish(document: str, profiles=("GUEST", "TEAM")) -> None:
        for number in range(1, rng.randrange(2, 5)):
            cites = [Cited(who, f"kb:{document}.{number}.0") for who in (KIM, LEE) if rng.random() < .5]
            await write(cards, version(number, document, title=some(), profiles=profiles), cites=cites,
                        said=guessed(summary=some(), aliases=[some()]))
    for document in sorted(mine):
        await publish(document)
    questions = [some() for _ in range(12)] + [[some(), some()] for _ in range(8)]

    async def answers() -> list:
        return [await find(cards, one, may_read=may_read, compare=compare, limit=limit)
                for one, compare, limit in product(questions, (False, True), (1, 5))]
    before = await answers()
    assert {found.verdict for found in before} >= {"one", "tied"} and any(         # CONTROL: there is a lot to change
        one.previous for found in before for one in found.items)
    for n in range(6):
        await publish(f"secret-{n}")
        await publish(f"opened-{n}", ("TEAM",))
    for n in range(40):
        other = f"{rng.choice(['secret', 'opened'])}-{n % 6}"
        ours, theirs = (version_key(OWNER, document, 1) for document in (rng.choice(sorted(mine)), other))
        source, target = rng.choice([(ours, theirs), (theirs, ours)])
        await cards.link(REALM, source, REPLACES, target, proof=ANSWER, proof_ref=f"form-{n}", by=SENDER, at=after(n))
    assert await answers() == before
    everybody = [await find(cards, one, profile=["GUEST", "TEAM"]) for one in questions]      # CONTROL: others do
    for what in ("secret", "opened"):
        assert sum(any(what in ref for ref in given(found)) for found in everybody) > 5, what


async def test_who_is_cited_is_read_by_the_links_and_only_by_whoever_may_read_her(cards):
    for number, cites in ((1, [KIM]), (2, [KIM, LEE])):
        await write(cards, version(number), cites=[Cited(who, f"kb:doc-a.{number}.0") for who in cites])
    await write(cards, version(1, "doc-b"), cites=[Cited(LEE, "kb:doc-b.1.0")])

    async def cited(ref: str, may_read=anybody) -> Found:
        return await cards.linked(REALM, [key(ref)], may_read=may_read, relations=[CITES], direction="back")
    assert given(await cited("doc-a:2")) == ["p-17", "p-18"]
    assert await cited("doc-a:2", lambda one: one not in (KIM, LEE)) == Found((), False)       # nor that there is one
    assert given(await cited("doc-a:2", lambda one: one != KIM)) == ["p-18"]
    of_lee = await cards.linked(REALM, [LEE], may_read=anybody, relations=[CITES], direction="forward")
    assert given(of_lee) == ["doc-a:2", "doc-b:1"]
    assert await cards.linked(REALM, [LEE], may_read=lambda one: one == LEE) == Found((), False)
    assert (await cards.cards(REALM, "person", may_read=anybody)).items == ()                  # a person is only a key
    assert await cards.purge_subtree(KIM.scope) == 1
    assert given(await cited("doc-a:1")) == [] and given(await cited("doc-a:2")) == ["p-18"]


HOSTILE = ("a", "ab", "a/b", "a/kb", "a%", "a_", "a\\", "a/%", "A", "a ", "á", "%", "_", "\\", "a'b")


async def test_no_company_finds_or_writes_the_documents_of_another(cards):
    """Every company has a document with the same title. Each one finds its own, and is refused the others'."""
    def under(scope: str, place: str) -> bool:
        return scope == place or scope.startswith(f"{place}/")
    for n, realm in enumerate(HOSTILE):
        await write(cards, version(1, f"doc-{n}", owner=f"{realm}/kb"), realm=realm)
    for (n, realm), (m, other) in product(enumerate(HOSTILE), repeat=2):
        scope = f"{other}/kb"
        if under(scope, realm):                                                   # «a/b/kb» is of «a» too
            found = await find(cards, "summer timetable", realm=realm, scope=scope)
            assert given(found) == ([f"doc-{n}:1"] if under(f"{realm}/kb", scope) else []), (realm, scope)
            continue
        with pytest.raises(CardRefused, match="^other_realm$"):
            await find(cards, "summer timetable", realm=realm, scope=scope)
        with pytest.raises(CardRefused, match="^other_realm$"):
            await write(cards, version(1, f"doc-{m}", owner=scope), realm=realm)
    for n, realm in enumerate(HOSTILE):
        assert given(await find(cards, "summer timetable", realm=realm)) == [f"doc-{n}:1"]
    with pytest.raises(ValueError, match="realm"):
        await find(cards, "summer", realm=" ")


async def test_only_true_lets_a_document_be_found_and_each_card_is_asked_about_once(cards):
    await shelf(cards)
    await write(cards, version(3, "doc-a"), cites=[Cited(KIM, "kb:doc-a.3.0")])
    for answer in ("yes", 1, None):
        with pytest.raises(TypeError, match="may_read must answer"):
            await find(cards, "summer", may_read=lambda _, answer=answer: answer)
    with pytest.raises(TypeError, match="may_read"):
        await document_cards.find(cards, REALM, "summer")                         # and there is no default
    assert await find(cards, "summer", may_read=lambda _: False) == await find(cards, "helicopter")
    asked: "list[CardKey]" = []
    found = await find(cards, ["summer timetable", "price list"], compare=True,
                       may_read=lambda one: asked.append(one) or True)
    assert len(asked) == len(set(asked)) == 8 and len(found.items) == 3 and found.items[0].previous


async def test_what_one_read_does_not_look_at_is_said(cards, monkeypatch):
    await shelf(cards)

    async def told(question="crew handbook", **how) -> tuple:
        found = await find(cards, question, **how)
        return given(found), found.verdict, found.truncated, found.separates
    assert await told() == (["doc-c:2"], "one", False, True)
    monkeypatch.setattr(document_cards, "READ_ROWS", 5)                           # as many as there are documents
    assert await told() == (["doc-c:2"], "one", False, True)
    monkeypatch.setattr(document_cards, "READ_ROWS", 3)
    assert await told() == (["doc-c:2"], "cut", True, False)
    assert await told("fares for groups") == ([], "cut", True, False)             # not «none»: it was not looked at
    assert await told(may_read=lambda one: document_of(one)[0] in "doc-b doc-c") == (["doc-c:2"], "one", False, True)
    assert await told(scope=scope_of(OWNER, "doc-c")) == (["doc-c:2"], "one", False, True)
    monkeypatch.undo()
    for module in ("cards", "adapters.postgres"):
        monkeypatch.setattr(f"cogno_engram.{module}.KEY_ROWS", 5)                 # seven keys
    assert await told() == (["doc-c:2"], "cut", True, False)
    monkeypatch.undo()
    everyone = ["doc-a:2", "doc-b:1", "doc-e:1", "doc-c:2"]
    monkeypatch.setattr(document_cards, "_STARTS", 4)                             # as many as there are answers
    assert await told(["boat", "price"], limit=4) == (everyone, "tied", False, False)
    monkeypatch.setattr(document_cards, "_STARTS", 2)
    assert await told(["boat", "price"], limit=2) == (["doc-a:2", "doc-b:1"], "tied", True, False)
    for ref, left, verdict in (("doc-b:1", ["doc-a:2"], "tied"), ("doc-a:2", [], "cut")):   # the third is as good,
        await cards.link(REALM, key("doc-d:3"), REPLACES, key(ref), proof=ANSWER, proof_ref="form-9", by=SENDER,
                         at=after(9))                                             # and was not looked into
        assert await told(["boat", "price"], limit=2) == (left, verdict, True, False)
    monkeypatch.undo()
    for n in range(101):                                                          # one more than one read gives
        await cards.link(REALM, key("doc-c:2"), REPLACES, key(f"doc-y{n}:1"), proof=ANSWER, proof_ref="form-9",
                         by=SENDER, at=after(9))
    assert await told() == (["doc-c:2"], "one", False, True)
    assert await told(compare=True) == (["doc-c:2"], "one", True, True)
    for n in range(101):
        await cards.link(REALM, key(f"doc-y{n}:1"), REPLACES, key("doc-e:1"), proof=ANSWER, proof_ref="form-9",
                         by=SENDER, at=after(9))
    assert await told("fares for groups") == (["doc-e:1"], "cut", True, False)


# ── what it is, and the page ─────────────────────────────────────────────────────────────

async def test_it_writes_no_log_line_and_opens_no_door_of_its_own(cards, caplog):
    with caplog.at_level(logging.DEBUG):
        await write(cards, version(), said=ABOUT, cites=[Cited(KIM, "kb:doc-a.1.0")])
        await find(cards, "summer timetable", compare=True)
    assert [one for one in caplog.records if one.name.startswith("cogno_engram")] == []
    source = inspect.getsource(document_cards)
    assert not re.search(r"^\s*(import|from) (logging|time|random|httpx|psycopg|asyncio)", source, re.M)
    assert "now(" not in source and "today(" not in source and "embed(" not in source
    for name in ("describe", "scope_of", "version_key", "document_of", "one_line"):
        assert not inspect.iscoroutinefunction(getattr(document_cards, name))


async def test_the_examples_of_the_page_run(capsys):
    names: "dict[str, object]" = {}
    for block in re.findall(r"```python\n(.*?)```", PAGE, re.S):
        waiting = eval(compile(block, "DOCUMENT_CARDS.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), names)
        if waiting is not None:
            await waiting
    assert capsys.readouterr().out.splitlines() == re.findall(r"^#> (.+)$", PAGE, re.M) != []


def test_the_page_has_every_word_every_call_and_every_argument():
    public = {name: one for name, one in vars(document_cards).items() if not name.startswith("_")}
    words = {one for one in public.values() if isinstance(one, str)}
    calls = {name: one for name, one in public.items() if getattr(one, "__module__", "") == document_cards.__name__}
    asked = {given for one in (*calls.values(), DocumentVersion.of) if inspect.isroutine(one)
             for given in inspect.signature(one).parameters}
    assert "full_name" in words and {"write", "Cited"} <= {*calls} and {"erased", "before"} <= asked         # CONTROL
    assert all(one.__dataclass_params__.frozen for one in calls.values() if is_dataclass(one))
    assert [one for one in sorted(words | {*calls} | asked) if not re.search(rf"`[^`]*\b{one}\b[^`]*`", PAGE)] == []
