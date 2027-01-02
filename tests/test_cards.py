"""The CardStore CONTRACT: every test that takes a ``store`` runs over BOTH of them.

The in-memory leg always runs; the Postgres leg runs when a test database answers (``tests/conftest.py`` says
which ones may be touched, and the fixture DROPs the card tables). One body, two stores: parity is not a second
suite that can drift, it is the same assertions.

Each refusal has beside it the nearest thing that is NOT refused. A «never» whose opposite does not happen
either proves nothing: the store could be refusing, or answering, everything.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
import time
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogno_engram import tombstones
from cogno_engram.adapters.in_memory import InMemoryCardStore
from cogno_engram.cards import (READ_ROWS, REASONS, Card, CardField, CardKey, CardRefused, CardRelation,
                                CardVocabulary, Found)
from cogno_engram.ports import CardStore
from cogno_engram.schema_probe import (REPROBE_INTERVAL_S, probe_cards_schema, refresh_cards_schema,
                                       report_cards_schema)

from cards_support import ANA, BOARD, FERRY, MORNING, REALM, STUDIO, after, anybody, fresh, key, refs, stated, tie
from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

# ENGRAM_TEST_DSN, else `engram_test` on the local server. Module-level ON PURPOSE: see `tests/conftest.py`.
DSN = resolve_test_dsn()
PAGE = (Path(__file__).resolve().parents[1] / "docs" / "CARDS.md").read_text(encoding="utf-8")
NOTHING = Found((), False)
NEW, OLD, PERSON = key("times:2"), key("times:1"), key("ana-example", "person", ANA)
NO_ZONE, WEST = datetime(2031, 3, 1, 9, 30), timezone(timedelta(hours=-3))
# The first moment a card may be about, and the last minute: where that one is said, the next year is hours away.
FIRST, LAST = datetime(2, 1, 1, tzinfo=timezone.utc), datetime(9998, 12, 31, 20, 59, tzinfo=WEST)


@pytest.fixture(params=["memory", "postgres"])
async def store(request):
    return await fresh(request.param, DSN)


async def notices(store, may_read=anybody, **how) -> Found:
    return await store.cards(REALM, "notice", may_read=may_read, **how)


async def states(store, of: CardKey, may_read=anybody, **how) -> Found:
    return await store.history(REALM, of, may_read=may_read, **how)


async def walk(store, *starts: CardKey, may_read=anybody, **how) -> Found:
    return await store.linked(REALM, starts, may_read=may_read, **how)


def refusal(call) -> str:
    with pytest.raises(CardRefused) as refused:
        call()
    assert str(refused.value) == refused.value.reason          # the word alone, never what was refused
    return refused.value.reason


# ── the words ────────────────────────────────────────────────────────────────────────────

def test_a_ref_is_an_id_and_a_scope_is_never_blank():
    for ref in ("", "two words", " n", "n\n", "né", "-n", "n/1", "n" * 129, None, 7):
        assert refusal(lambda: key(ref)) == "bad_ref"
    for ref in ("n", "7", "times:3", "a_b-c.d:e", "n" * 128):
        assert key(ref).ref == ref
    for scope in ("", "  ", None, 7, "a\nb", "a\x00", "\ud800", "a" * 513):
        with pytest.raises(ValueError, match="scope must be") as blank:
            CardKey(scope, "notice", "n")
        assert not isinstance(blank.value, CardRefused)
    assert CardKey("a" * 512, "notice", "n").scope == "a" * 512
    for kind in (None, ["notice"], "a\x00", "n" * 65):
        assert refusal(lambda: key("n", kind)) == "unknown_kind"


def test_a_value_is_short_flat_and_on_one_line():
    for value in ("x" * 10_240, "x" * 601, "two\nlines", "a\ttab", "nul\x00", "half \ud83d", "a\u2028break",
                  "a\u2029break", float("nan"), float("-inf"), 10 ** 400, {"a": {"b": 1}}, ["x"] * 201, ["x" * 121], [7],
                  [["x"]], b"x", MORNING):
        assert refusal(lambda: CardField(value, "stated", "clerk")) == "bad_value"
    assert refusal(lambda: CardField("x", "certain", "clerk")) == "bad_value"
    assert "private" not in repr(CardField("private", "stated", "clerk"))


def test_a_mistake_in_the_vocabulary_is_found_before_there_is_a_store():
    ours = CardRelation("replaces", ("notice",), ("notice",), ("receipt",))
    good = {"fields": {"notice": ("title",)}, "relations": (ours,), "authors": ("clerk",)}
    assert CardVocabulary(**good).relations == (ours,)
    assert CardVocabulary(**{**good, "fields": {"notice": ("t" * 64,)}}).relations == (ours,)
    for wrong in ({"fields": {}}, {"fields": {"notice": "title"}}, {"fields": {" ": ()}}, {"authors": "clerk"},
                  {"fields": {"notice": ("t" * 65,)}}, {"guesses": ("reader",)}, {"relations": (ours, ours)},
                  *({"relations": (replace(ours, **other),)} for other in (
                      {"proofs": ()}, {"proofs": "receipt"}, {"sources": ("person",)},
                      {"targets": ("notice", "person")}))):
        with pytest.raises(ValueError):
            CardVocabulary(**{**good, **wrong})
    with pytest.raises(TypeError):
        FERRY.fields["notice"] = ()
    with pytest.raises(FrozenInstanceError):
        FERRY.authors = ("anybody",)


async def test_a_value_and_its_moment_come_back_as_they_were_kept(store):
    values = [None, True, False, 0, -7, 10 ** 30, 1.5, 1e-7, 2.0, 1e300, -0.0, "", "x" * 600,
              "Saída às 9h «já» 🚢", [], ["deck", "bar"], ["x" * 120] * 200]
    for n, (value, at) in enumerate(zip(values, [FIRST, LAST, *map(after, range(len(values)))])):
        assert await store.put(REALM, key(f"n-{n}"), stated(title=value), at=at) == 1
        [state] = (await states(store, key(f"n-{n}"))).items
        back, kept = state.fields["title"], CardField(value, "stated", "clerk")
        assert back == kept and type(back.value) is type(kept.value)
        assert state.at == at and state.at.utcoffset() == state.recorded_at.utcoffset() == timedelta(0)
        assert abs(state.recorded_at - datetime.now(timezone.utc)) < timedelta(days=1)      # the clock's, not ``at``


# ── what is refused, and what is beside it ───────────────────────────────────────────────

def put(at=NEW, fields=None, day=MORNING, **how):
    return lambda store: store.put(REALM, at, stated(title="Times") if fields is None else fields, at=day, **how)


def link(source=NEW, relation="replaces", target=OLD, **other):
    return lambda store: tie(store, source, relation, target, **other)


def says(origin, by):
    return put(fields={"title": CardField("Times", origin, by)})


CASES = [
    ("other_realm", put(key("n", scope="north-ferry-2/board")), put(key("n", scope="north-ferry/board-2"))),
    ("other_realm", put(key("n", scope="north")), put(key("n", scope="north-ferry"))),
    ("other_realm", link(key("times:2", scope="gull/board")), link()),
    ("other_realm", link(target=key("times:1", scope="gull/board")), link()),
    ("unknown_kind", put(key("n", "parcel")), put()),
    ("unknown_kind", link(target=key("n", "parcel")), link()),
    ("unknown_field", put(fields=stated(title="Times", colour="red")), put(fields=stated(title="Times", until=7))),
    ("unknown_field", put(keep=["colour"]), put(keep=["until"])),
    ("unknown_author", put(fields=stated("porter", title="Times")), put(fields=stated("importer", title="Times"))),
    ("unknown_author", link(by="porter"), link(by="importer")),
    ("unknown_relation", link(relation="cancels"), link()),
    ("wrong_kinds", link(target=PERSON), link(relation="names", target=PERSON)),
    ("wrong_kinds", link(PERSON, "names", NEW), link(NEW, "names", PERSON)),
    ("wrong_proof", link(proof="role_line"), link(proof="answer")),
    ("wrong_proof", link(proof=None), link(proof="new_version")),
    ("guessed", says("stated", "reader"), says("predicted", "reader")),
    ("guessed", says("predicted", "clerk"), says("derived", "clerk")),
    ("guessed", link(by="reader"), link(by="clerk")),
    ("itself", link(target=NEW), link()),
    ("itself", link(target=key("times:2", scope=ANA)), link(target=key("times:3", scope=ANA))),
    ("bad_ref", link(proof_ref="she said so"), link(proof_ref="form-9")),
    ("bad_value", put(fields={}), put()),
    ("bad_value", put(fields={"title": "Times"}), put()),
    ("bad_moment", put(day=NO_ZONE), put(day=NO_ZONE.astimezone(WEST))),
    ("bad_moment", put(day=LAST + timedelta(minutes=1)), put(day=LAST)),
    ("bad_moment", put(day=FIRST - timedelta(seconds=1)), put(day=FIRST)),
    ("bad_moment", link(at=NO_ZONE), link(at=MORNING)),
]


@pytest.mark.parametrize("why, wrong, right", CASES, ids=[f"{n}-{case[0]}" for n, case in enumerate(CASES)])
async def test_what_is_refused_writes_nothing_and_its_neighbour_is_taken(store, why, wrong, right):
    with pytest.raises(CardRefused) as refused:
        await wrong(store)
    assert (refused.value.reason, str(refused.value)) == (why, why)
    assert [await store.purge_subtree(top) for top in ("north", "north-ferry", "north-ferry-2", "gull")] == [0] * 4
    assert await right(store) and await store.purge_subtree(REALM) in (1, 2)


async def test_one_pair_of_kind_and_ref_is_one_card_wherever_it_is_said_to_live(store):
    assert {why for why, *_ in CASES} | {"scope_moved"} == set(REASONS)
    moved = key("times:2", scope=ANA)
    await put()(store)
    for wrong in (put(moved), link(moved), link(key("times:3"), target=moved), lambda s: s.remove(REALM, [OLD, moved])):
        with pytest.raises(CardRefused, match="^scope_moved$"):
            await wrong(store)
    # Nothing was written, not even the other end. And a READ does not say that the card is somewhere else.
    assert refs(await notices(store)) == ["times:2"] and await states(store, moved) == NOTHING
    await link()(store)
    assert refs(await walk(store, NEW)) == ["times:1"] and await walk(store, moved) == NOTHING
    assert refs(await walk(store, NEW, moved)) == refs(await walk(store, moved, NEW)) == ["times:1"]


# ── states and links ─────────────────────────────────────────────────────────────────────

async def test_the_last_fields_again_write_nothing_and_a_written_state_never_changes(store):
    fields = stated(title="Summer", tags=["deck", "bar"])
    for day, said, number in (
            (1, fields, 1), (9, stated(tags=("deck", "bar"), title="Summer"), 1),          # the same, on another day
            (2, stated("importer", title="Summer", tags=["deck", "bar"]), 2),               # somebody else says it
            (3, stated(title=1), 3), (4, stated(title=True), 4),                            # a yes is not a 1
            (0, fields, 5)):                                                                # as it was, once more
        assert await store.put(REALM, NEW, said, at=after(day)) == number
    fields["title"] = CardField("Winter", "stated", "clerk")
    kept = (await states(store, NEW)).items
    assert [(s.n, s.at, repr(s.fields["title"].value), s.fields["title"].by) for s in kept] == [
        (5, after(0), "'Summer'", "clerk"), (4, after(4), "True", "clerk"), (3, after(3), "1", "clerk"),
        (2, after(2), "'Summer'", "importer"), (1, after(1), "'Summer'", "clerk")]
    with pytest.raises(TypeError):
        kept[0].fields["title"] = None


async def test_the_fields_come_in_the_order_of_their_names_from_every_store(store):
    """A database may keep the keys of an object in an order of its own, the shortest first. Whoever writes the fields
    out one by one, for a page or for a model, has to get from it the text that the store in memory gave."""
    store.vocabulary = replace(FERRY, fields={**FERRY.fields, "notice": ("since", "to", "a_note")})
    await put(fields=stated(since=1, to=2, a_note=3))(store)
    await tie(store, key("times:3"), "replaces", NEW)
    [written], [kept] = (await notices(store)).items, (await states(store, NEW)).items
    [linked] = (await walk(store, key("times:3"))).items
    for state in (written.state, kept, linked.card.state):
        assert [(name, one.value) for name, one in state.fields.items()] == [("a_note", 3), ("since", 1), ("to", 2)]


async def test_the_first_link_stays_with_its_proof_and_its_day(store):
    await put(OLD)(store)
    assert await tie(store, NEW, "replaces", OLD, 1, proof="answer", proof_ref="form-1") is True
    assert await tie(store, NEW, "replaces", OLD, 5, proof="new_version", proof_ref="form-2", by="importer") is False
    [one] = (await walk(store, NEW)).items
    assert (one.reached_from, one.relation, one.direction, one.depth) == (NEW, "replaces", "back", 1)
    assert (one.proof, one.proof_ref, one.by, one.at) == ("answer", "form-1", "clerk", after(1))
    assert one.card.key == OLD and one.card.state.fields["title"].value == "Times"        # the old card as it was
    [back] = (await walk(store, OLD)).items
    assert (back.card, back.direction) == (Card(NEW, None), "forward")                    # kept as a key that points


async def test_writers_at_once_leave_one_state_or_all_and_no_link_without_its_end(store):
    assert set(await asyncio.gather(*(put()(store) for _ in range(8)))) == {1}
    numbers = await asyncio.gather(*(put(fields=stated(title=f"Times {n}"))(store) for n in range(8)))
    assert sorted(numbers) == list(range(2, 10)) and len((await states(store, NEW)).items) == 9
    assert sorted(await asyncio.gather(*(link()(store) for _ in range(8)))) == [False] * 7 + [True]
    for _ in range(6):                                            # the person is erased while a notice names her
        await asyncio.gather(link(NEW, "names", PERSON)(store), store.purge_subtree(ANA))
        named, naming = refs(await walk(store, NEW, relations=["names"])), refs(await walk(store, PERSON))
        assert (named, naming) in ((["ana-example"], ["times:2"]), ([], []))


async def test_a_field_that_is_kept_stays_as_the_last_state_has_it(store):
    """Two writers know two things of one card. Each says its own, and neither puts out what the other said."""
    async def now() -> "dict[str, tuple]":
        return {name: (one.value, one.by) for name, one in (await states(store, NEW)).items[0].fields.items()}
    assert await put(fields=stated(title="Summer"), keep=["until", "tags"])(store) == 1       # nothing to keep yet
    assert await put(fields=stated("importer", title="Early", until=7), keep=["title"])(store) == 2
    assert await now() == {"title": ("Summer", "clerk"), "until": (7, "importer")}            # with its own author
    assert await put(fields=stated(title="Winter"), keep=["until", "until"])(store) == 3
    assert await put(fields=stated(title="Winter"), day=after(1), keep=["until"])(store) == 3      # the same again
    assert await put(fields=stated(title="Winter"))(store) == 4                               # out it goes
    assert await put(fields=stated(title="Spring"), keep=["until"])(store) == 5              # and no older one is asked
    assert await put(fields=stated(title="Autumn"), keep=["title", "until", "tags"])(store) == 5        # all there is
    assert await now() == {"title": ("Spring", "clerk")}
    for turn in range(6):
        await asyncio.gather(put(fields=stated(title=f"T{turn}"), keep=["until", "tags"])(store),
                             put(fields=stated(until=turn), keep=["title", "tags"])(store),
                             put(fields=stated(tags=[str(turn)]), keep=["title", "until"])(store))
        assert await now() == {"title": (f"T{turn}", "clerk"), "until": (turn, "clerk"),
                               "tags": ((str(turn),), "clerk")}
    for wrong in ("until", [7], [""]):
        with pytest.raises(ValueError, match="a closed list"):
            await put(keep=wrong)(store)


# ── another ref ──────────────────────────────────────────────────────────────────────────

def rename(old=OLD, new=NEW, realm=REALM):
    return lambda store: store.rename(realm, old, new)


async def whole(store, *of: CardKey) -> "list[object]":
    """All that the reads say of these cards: their states, and every link they have."""
    return [(await states(store, one, limit=100)).items for one in of] + [
        {(link.reached_from.ref, link.direction, link.relation, link.card.key.ref, link.proof, link.proof_ref, link.by,
          link.at) for link in (await walk(store, one, limit=100)).items} for one in of]


async def test_a_card_takes_another_ref_with_its_states_and_the_links_of_both_sides(store):
    keys, moved = await chain(store, 3), key("n-2b")
    for number in (1, 2):
        await put(keys[1], stated(title=f"Times {number}"), after(number))(store)
    await tie(store, keys[1], "names", PERSON, 4, proof_ref="line-4", by="importer")
    kept, links = await whole(store, keys[1])
    assert len(kept) == 2 and len(links) == 3
    assert await rename(keys[1], moved)(store) is True
    assert await whole(store, moved) == [kept, {(moved.ref, *link[1:]) for link in links}]
    assert await whole(store, keys[1]) == [(), set()]                          # nothing is known by the old one
    assert refs(await walk(store, keys[2], depth=5, relations=["replaces"])) == ["n-2b", "n-1"]
    assert refs(await walk(store, PERSON)) == ["n-2b"]
    assert await rename(keys[1], moved)(store) is False is await rename(key("never"), key("ever"))(store)
    assert await whole(store, moved) == [kept, {(moved.ref, *link[1:]) for link in links}]
    assert await put(moved, stated(title="Times 3"))(store) == 3               # and its numbers go on from there
    assert await store.purge_subtree(REALM) == 4                               # the three, and the person: no other


@pytest.mark.parametrize("old, new, left", [
    ({"title": "a", "until": 1}, {}, [{"title": "a", "until": 1}]),
    ({}, {"title": "b"}, [{"title": "b"}]),
    ({"title": "a"}, {"title": "a"}, [{"title": "a"}]),
    ({"title": "a"}, {"title": "b"}, [{"title": "a"}]),
    ({"title": "a"}, {"title": "b", "until": 2}, [{"title": "a", "until": 2}, {"title": "a"}]),
], ids=["only-the-old", "only-the-new", "the-same", "the-old-wins", "the-new-adds"])
async def test_two_cards_under_one_ref_become_one(store, old, new, left):
    """What the card that moves says stays. What only the other one said is added, and its links too."""
    for at, said, far in ((NEW, new, "times:9"), (OLD, old, "times:0")):
        await tie(store, at, "replaces", key(far), proof_ref=f"of-{at.ref}")
        await tie(store, at, "names", PERSON, proof_ref=f"of-{at.ref}")
        if said:
            await put(at, stated(**said), after(len(far)))(store)
    await tie(store, NEW, "replaces", OLD)                                     # which goes: they are one card now
    assert await rename()(store) is True and await whole(store, OLD) == [(), set()]
    kept, links = await whole(store, NEW)
    assert [{name: one.value for name, one in state.fields.items()} for state in kept] == left
    assert [state.n for state in kept] == list(range(len(left), 0, -1))
    assert {(link[3], link[5]) for link in links} == {
        ("times:0", "of-times:1"), ("times:9", "of-times:2"), ("ana-example", "of-times:1")}
    assert await rename()(store) is False and await store.purge_subtree(REALM) == 4


async def test_a_ref_that_no_card_may_take_is_refused_with_nothing_changed(store):
    await put(OLD)(store)
    await put(key("times:2", scope=ANA))(store)
    before = await whole(store, OLD)
    for why, wrong in (("scope_moved", rename()),                                      # somebody else has that ref
                       ("scope_moved", rename(new=key("times:3", scope=ANA))),
                       ("scope_moved", rename(key("times:1", scope=ANA), key("times:3", scope=ANA))),
                       ("itself", rename(new=OLD)), ("wrong_kinds", rename(new=key("times:3", "fact"))),
                       ("unknown_kind", rename(key("n", "parcel"), key("m", "parcel"))),
                       ("other_realm", rename(realm="gull")), ("other_realm", rename(new=key("n", scope="gull")))):
        with pytest.raises(CardRefused, match=f"^{why}$"):
            await wrong(store)
    with pytest.raises(TypeError, match="CardKey"):
        await rename(new="times:3")(store)
    assert await whole(store, OLD) == before and await store.purge_subtree(REALM) == 2
    assert await rename()(store) is False and await store.purge_subtree(REALM) == 0    # nor does asking leave a key


async def test_a_card_that_moves_while_others_write_is_lost_by_none_of_them(store):
    for turn in range(6):
        await put(OLD, stated(title="Times"))(store)
        await asyncio.gather(rename()(store), put(NEW, stated(until=turn), keep=["title"])(store),
                             tie(store, key("times:3"), "replaces", NEW), tie(store, NEW, "names", PERSON))
        [last, *_] = (await states(store, NEW)).items
        assert {name: one.value for name, one in last.fields.items()} == {"title": "Times", "until": turn}
        assert sorted(refs(await walk(store, NEW))) == ["ana-example", "times:3"]
        assert await whole(store, OLD) == [(), set()] and await store.purge_subtree(REALM) == 3


# ── the wall ─────────────────────────────────────────────────────────────────────────────

HOSTILE = ("a", "ab", "a/b", "a/bc", "a%", "a_", "a\\", "a/%", "a/_", "A", "a ", "á", "a/b/c", "%", "_", "\\", "a'b")


async def test_no_realm_ever_reads_or_changes_another(store):
    """Every realm keeps the same two refs, and then asks for what is of each of the others, by their own keys."""
    of = {realm: (CardKey(realm, "notice", "one"), CardKey(f"{realm}/x", "notice", "two")) for realm in HOSTILE}
    for realm, (one, two) in of.items():
        for its in (one, two):
            await store.put(realm, its, stated(title=realm), at=MORNING)
        await tie(store, two, "replaces", one, realm=realm)
    asked = leaked = 0
    for realm, other in product(HOSTILE, repeat=2):
        inside = other == realm or other.startswith(f"{realm}/")
        for theirs in of[other]:
            calls = [store.cards(realm, "notice", scope=theirs.scope, may_read=anybody),
                     store.last(realm, [theirs], may_read=anybody),
                     store.history(realm, theirs, may_read=anybody),
                     store.linked(realm, [theirs], depth=3, may_read=anybody)]
            if other != realm:
                calls += [store.put(realm, theirs, stated(title=realm), at=MORNING), store.remove(realm, [theirs]),
                          store.rename(realm, theirs, CardKey(theirs.scope, "notice", "n")),
                          tie(store, theirs, "replaces", key("n", scope=realm), realm=realm),
                          tie(store, key("n", scope=realm), "replaces", theirs, realm=realm)]
            for call in calls:
                asked += 1
                try:
                    found = await call
                except CardRefused as refused:
                    assert refused.reason == ("scope_moved" if inside else "other_realm") and other != realm
                    continue
                assert inside                                        # what is outside is refused, and not just empty
                given = [getattr(getattr(one, "card", one), "state", one) for one in getattr(found, "items", [None])]
                leaked += any(state is None or state.fields["title"].value != realm for state in given)
                assert bool(given) == (other == realm)                     # its own it does read
    assert (asked, leaked) == (len(HOSTILE) ** 2 * 8 + len(HOSTILE) * (len(HOSTILE) - 1) * 10, 0)
    for realm, (one, two) in of.items():
        for other, (theirs, _) in of.items():
            if other == realm or other.startswith(f"{realm}/"):            # a scope of its own, or another's under it
                found = await store.keys(realm, "notice", scope=theirs.scope, may_read=anybody)
                assert found.items == ((one, two) if other == realm else ())
                continue
            with pytest.raises(CardRefused, match="^other_realm$"):
                await store.keys(realm, "notice", scope=theirs.scope, may_read=anybody)
        mine = (await store.cards(realm, "notice", may_read=anybody)).items
        assert [(card.key, card.state.n, card.state.fields["title"].value) for card in mine] == [
            (one, 1, realm), (two, 1, realm)]
        assert refs(await store.linked(realm, [two], may_read=anybody)) == ["one"]


async def test_one_key_written_in_two_realms_is_two_cards(store):
    """«a/b/x» is under «a» and under «a/b», so each of them may hold the very same key."""
    new, old = CardKey("a/b/x", "notice", "two"), CardKey("a/b/x", "notice", "one")
    for realm, day in (("a", 1), ("a/b", 2)):
        await store.put(realm, old, stated(title=realm), at=after(day))
        await tie(store, new, "replaces", old, day, realm=realm)
    for realm, day in (("a", 1), ("a/b", 2)):
        [state] = (await store.history(realm, old, may_read=anybody)).items
        [one] = (await store.linked(realm, [new], may_read=anybody)).items
        assert (state.at, one.at, one.card.state.fields["title"].value) == (after(day), after(day), realm)
        assert (await store.cards(realm, "notice", may_read=anybody)).items == (one.card,)
    assert await store.remove("a", [old]) == 1 and await store.linked("a", [new], may_read=anybody) == NOTHING
    assert refs(await store.linked("a/b", [new], may_read=anybody)) == ["one"]
    assert await store.purge_subtree("a/b") == 3                           # a purge follows the scope, in every realm


async def test_a_purge_follows_the_scope_and_never_a_prefix(store):
    for realm in HOSTILE:
        await store.put(realm, CardKey(f"{realm}/x", "notice", "one"), stated(title=realm), at=MORNING)
    left = {f"{realm}/x" for realm in HOSTILE}
    for prefix in ("a_", "a/%", "%", "a\\", "a/b", "a"):
        gone = {scope for scope in left if scope == prefix or scope.startswith(f"{prefix}/")}
        assert gone and await store.purge_subtree(prefix) == len(gone)
        left -= gone
        kept = [refs(await store.cards(realm, "notice", may_read=anybody)) for realm in HOSTILE]
        assert [bool(one) for one in kept] == [f"{realm}/x" in left for realm in HOSTILE]
    for blank in ("", "  ", 7):
        for call in (store.purge_subtree(blank), store.remove(blank, []), notices(store, scope=blank),
                     store.cards(blank, "notice", may_read=anybody)):
            with pytest.raises(ValueError, match="must be a text"):
                await call


async def test_what_is_erased_leaves_no_state_and_no_link_of_either_side(store):
    for at in (NEW, OLD, PERSON, key("times:3")):
        await put(at, stated(**{FERRY.fields[at.kind][0]: "x"}))(store)
    for new, relation, old in ((NEW, "replaces", OLD), (key("times:3"), "replaces", NEW), (NEW, "names", PERSON)):
        await tie(store, new, relation, old)
    assert await store.remove(REALM, []) == 0 == await store.remove(REALM, [key("never")])
    assert await store.remove(REALM, [NEW, NEW, key("never")]) == 1 == await store.purge_subtree(ANA)
    assert refs(await notices(store)) == ["times:1", "times:3"]
    assert await put()(store) == 1 and await put(PERSON, stated(role="crew"))(store) == 1      # new cards, from 1
    assert await walk(store, NEW, OLD, key("times:3"), PERSON, depth=3) == NOTHING
    store.vocabulary = STUDIO                                              # a kind that is no longer listed
    assert await store.remove(REALM, [NEW, OLD]) == 2 and await store.purge_subtree(REALM) == 2


# ── who may read ─────────────────────────────────────────────────────────────────────────

async def chain(store, cards: int) -> "list[CardKey]":
    """``n-1`` ← ``n-2`` ← … each one in the place of the one before, a day later."""
    keys = [key(f"n-{n}") for n in range(1, cards + 1)]
    for day, (old, new) in enumerate(zip(keys, keys[1:])):
        await tie(store, new, "replaces", old, day)
    return keys


async def test_only_true_lets_a_card_be_read(store):
    keys = await chain(store, 4)
    await put(keys[0])(store)

    def reads(rule):
        return (notices(store, rule), states(store, keys[0], rule), walk(store, keys[0], may_read=rule),
                store.keys(REALM, "notice", may_read=rule), store.last(REALM, keys, may_read=rule))
    promise = asyncio.sleep(0, True)                                       # what an ``async`` rule answers
    for rule in (lambda _: "yes", lambda _: 1, lambda _: 0, lambda _: None, lambda _: promise, None):
        for read in reads(rule):
            with pytest.raises(TypeError):
                await read
    promise.close()
    for read in reads(lambda _: 1 // 0):
        with pytest.raises(ZeroDivisionError):
            await read
    assert [await read for read in reads(lambda _: False)] == [NOTHING] * 5
    assert all([(await read).items for read in reads(anybody)])
    for name in ("cards", "history", "linked", "keys", "last"):
        with pytest.raises(TypeError, match="may_read"):
            await getattr(store, name)(REALM, keys[0])
    await tie(store, keys[3], "replaces", keys[0])                         # so two links reach the fourth
    asked: "list[CardKey]" = []
    assert len((await walk(store, keys[1], depth=20, may_read=lambda one: asked.append(one) or True)).items) == 4
    assert sorted(one.ref for one in asked) == ["n-1", "n-2", "n-3", "n-4"]            # once each, the start too


async def test_what_may_not_be_read_is_not_given_nor_walked_through(store):
    keys = await chain(store, 5)
    for one in keys:
        await put(one)(store)

    def but_the_third(one):
        return one != keys[2]
    assert refs(await walk(store, keys[4], depth=20)) == ["n-4", "n-3", "n-2", "n-1"]
    assert refs(await walk(store, keys[4], depth=20, may_read=but_the_third)) == ["n-4"]
    assert refs(await notices(store, but_the_third)) == ["n-1", "n-2", "n-4", "n-5"]
    assert (await store.keys(REALM, "notice", may_read=but_the_third)).items == (*keys[:2], *keys[3:])
    assert refs(await store.last(REALM, keys[::-1], may_read=but_the_third)) == ["n-5", "n-4", "n-2", "n-1"]
    # Nobody can tell a card that they may not see from one that was never written.
    for read, of, rule in product((states, walk), (keys[2], key("never")), (but_the_third,)):
        assert await read(store, of, may_read=rule) == NOTHING


async def test_a_bare_key_does_not_tell_of_the_card_that_points_at_it(store):
    """She may read her own card, and not the notice that names her: nothing she is given may say that there is one."""
    def herself(one):
        return one == PERSON

    async def given(rule):
        return [await store.cards(REALM, "person", may_read=rule), await states(store, PERSON, rule),
                await walk(store, PERSON, may_read=rule), await store.keys(REALM, "person", may_read=rule),
                await store.last(REALM, [PERSON], may_read=rule)]
    assert await tie(store, NEW, "names", PERSON) and await given(herself) == [NOTHING] * 5
    assert refs((await given(anybody))[2]) == ["times:2"]                  # whoever may read both is given the link
    await put(PERSON, stated(role="crew"))(store)
    assert [refs((await given(rule))[0]) for rule in (herself, anybody)] == [["ana-example"]] * 2       # and now a card


# ── the reads ────────────────────────────────────────────────────────────────────────────

async def test_cards_come_in_their_last_state_newest_first_and_a_cut_says_so(store):
    lives = {"a": f"{ANA}-2", "b": f"{ANA}/notes", "c": ANA, "d": BOARD}
    for ref, day in (("b", 1), ("a", 1), ("c", 5), ("d", 0), ("d", 9)):
        await put(key(ref, scope=lives[ref]), stated(title=day), after(day))(store)
    for bare in ("z", "e"):
        await tie(store, key("d"), "replaces", key(bare))
    everything = await notices(store)
    assert refs(everything) == ["d", "c", "a", "b"] and not everything.truncated                 # and not «e» nor «z»
    assert everything.items[0].state.fields["title"].value == 9
    assert refs(await notices(store, scope=ANA)) == ["c", "b"]                    # what is under it, and not beside it
    assert await notices(store, scope=f"{REALM}/ana_example") == NOTHING
    for limit in range(1, 8):
        assert await notices(store, limit=limit) == Found(everything.items[:limit], limit < 4)
    for limit, told in ((1, True), (2, False)):
        kept = await states(store, key("d"), limit=limit)
        assert ([one.n for one in kept.items], kept.truncated) == ([2, 1][:limit], told)


async def test_the_keys_come_by_their_ref_and_the_last_states_as_they_were_asked_for(store, monkeypatch):
    lives = {"b": f"{ANA}-2", "a": f"{ANA}/notes", "A": ANA, "c:10": BOARD, "c:9": BOARD}
    for day, (ref, scope) in enumerate(lives.items()):
        for title in ("first", ref):
            await put(key(ref, scope=scope), stated(title=title), after(day))(store)
    await tie(store, key("c:9"), "replaces", key("c:0"))                       # a bare key
    of = {ref: key(ref, scope=scope) for ref, scope in {**lives, "c:0": BOARD, "never": BOARD}.items()}

    async def keys(**how):
        return await store.keys(REALM, "notice", **{"may_read": anybody, **how})
    assert await keys() == Found((of["A"], of["a"], of["b"], of["c:10"], of["c:9"]), False)
    assert await keys(scope=ANA) == Found((of["A"], of["a"]), False) and await keys(scope=f"{REALM}/%") == NOTHING
    asked = [of[ref] for ref in ("c:9", "never", "b", "c:0", "A", "b")]
    found = await store.last(REALM, [*asked, key("b"), key("A", "fact", ANA)], may_read=anybody)
    assert refs(found) == ["c:9", "b", "A"] and not found.truncated
    assert [(one.state.n, one.state.fields["title"].value) for one in found.items] == [(2, "c:9"), (2, "b"), (2, "A")]
    assert found.items[1] == (await notices(store, scope=f"{ANA}-2")).items[0]
    for most, cut in ((5, False), (3, True)):                                  # five of them, and then there are more
        for module in ("cards", "adapters.postgres"):
            monkeypatch.setattr(f"cogno_engram.{module}.KEY_ROWS", most)
        assert await keys() == Found((of["A"], of["a"], of["b"], of["c:10"], of["c:9"])[:most], cut)
    assert await keys(may_read=lambda one: one == of["c:9"]) == Found((), True)
    assert await keys(scope=ANA) == Found((of["A"], of["a"]), False)           # as many as there are


async def test_a_ring_ends_and_a_chain_stops_where_it_was_asked_to(store):
    keys = await chain(store, 25)
    far = await walk(store, keys[24], direction="back", depth=20, limit=100)
    assert refs(far) == [f"n-{n}" for n in range(24, 4, -1)] and not far.truncated
    assert [one.depth for one in far.items] == list(range(1, 21))
    x, y, z = (key(ref) for ref in "xyz")
    for new, old in ((x, y), (y, z), (z, x)):
        await tie(store, new, "replaces", old)
    assert refs(await walk(store, x, direction="forward", depth=20)) == ["z", "y", "x"]
    levels, level = [], store._level

    async def told(realm, near, *rest):
        levels.append([one.ref for one in near])
        return await level(realm, near, *rest)
    store._level = told
    assert refs(await walk(store, x, direction="back", depth=20)) == ["y", "z", "x"]
    assert levels == [["x"], ["y"], ["z"]]                    # each one walked once, and then nobody is left
    both = (await walk(store, x, depth=20)).items
    assert [(one.reached_from, one.card.key, one.direction, one.depth) for one in both] == [
        (x, y, "back", 1), (x, z, "forward", 1), (z, y, "forward", 2)]                       # three links, once each


async def test_a_card_that_two_links_reach_is_in_both_and_is_walked_once(store):
    top, left, right, old, older, hub = (key(ref) for ref in ("top", "left", "right", "old", "older", "hub"))
    for day, (new, before) in enumerate(((top, left), (top, right), (left, old), (right, old), (old, older))):
        await tie(store, new, "replaces", before, day)
    found = await walk(store, top, top, direction="back", depth=5)
    assert [(one.card.key.ref, one.reached_from.ref, one.depth) for one in found.items] == [
        ("right", "top", 1), ("left", "top", 1), ("old", "right", 2), ("old", "left", 2), ("older", "old", 3)]
    for limit in range(1, 7):
        cut = await walk(store, top, direction="back", depth=5, limit=limit)
        assert cut == Found(found.items[:limit], limit < 5)
    for relation, one in (("names", key("b", "person")), ("names", key("a", "person")), ("replaces", key("z"))):
        await tie(store, hub, relation, one)
    assert refs(await walk(store, hub)) == ["z", "a", "b"]                 # all of one day: by kind, and then by ref
    assert refs(await walk(store, hub, relations=["names"])) == ["a", "b"]
    assert await walk(store, hub, relations=()) == NOTHING


async def test_the_rows_that_one_statement_leaves_are_never_cut_in_silence(store):
    """1 200 notices name one person. Only the few that a reader may see are given, and the cut is said."""
    for start in range(0, 1_200, 20):
        await asyncio.gather(*(tie(store, key(f"n-{n}"), "names", PERSON, n) for n in range(start, start + 20)),
                             *(put(key(f"n-{n}"), day=after(n))(store) for n in range(start, start + 20)))

    def sees(*numbers):
        return lambda one: one in (PERSON, *(key(f"n-{n}") for n in numbers))
    for numbers, given in (((1_199, 300), ["n-1199", "n-300"]), ((1, 2), [])):
        found = await walk(store, PERSON, may_read=sees(*numbers))
        assert (refs(found), found.truncated) == (given, True)
    assert await notices(store, sees()) == Found((), True)
    newest = await notices(store, sees(1_199, 1_198, 300, 2))              # what is left out is the oldest
    assert (refs(newest), newest.truncated) == (["n-1199", "n-1198", "n-300"], True)
    assert await store.remove(REALM, [key(f"n-{n}") for n in range(1_200 - READ_ROWS)]) == 200
    found = await walk(store, PERSON, may_read=sees(300))
    assert (refs(found), found.truncated) == (["n-300"], False)            # exactly as many as it reads
    assert await notices(store, sees()) == NOTHING


async def test_what_is_out_of_range_is_a_value_error(store):
    many = [key(f"n-{n}") for n in range(101)]
    assert await walk(store, *many[:100], depth=20, limit=100) == NOTHING
    assert await store.last(REALM, [key(f"n-{n}") for n in range(READ_ROWS)], may_read=anybody) == NOTHING
    for read in (walk(store, NEW, limit=0), walk(store, NEW, limit=101), walk(store, NEW, limit=True),
                 walk(store, NEW, limit=2.0), walk(store, NEW, depth=0), walk(store, NEW, depth=21), walk(store),
                 walk(store, *many), walk(store, NEW, direction="up"), notices(store, limit=101),
                 states(store, NEW, limit=0), store.last(REALM, [], may_read=anybody),
                 store.last(REALM, [key(f"n-{n}") for n in range(READ_ROWS + 1)], may_read=anybody),
                 store.keys("", "notice", may_read=anybody), store.keys(REALM, "notice", may_read=anybody, scope=" ")):
        with pytest.raises(ValueError, match="must be"):
            await read
    for why, read in (("unknown_relation", walk(store, NEW, relations=["cancels"])),
                      ("unknown_relation", walk(store, NEW, relations="names")),
                      ("unknown_kind", store.cards(REALM, "parcel", may_read=anybody)),
                      ("unknown_kind", store.keys(REALM, "parcel", may_read=anybody)),
                      ("unknown_kind", store.last(REALM, [NEW, key("n", "parcel")], may_read=anybody)),
                      ("unknown_kind", states(store, key("n", "parcel"))),
                      ("unknown_kind", walk(store, key("n", "parcel")))):
        with pytest.raises(CardRefused, match=f"^{why}$"):
            await read


# ── a whole story, and another company ───────────────────────────────────────────────────

async def test_the_story_is_read_from_the_person_from_the_fact_and_from_the_request(store):
    spring, summer, autumn = (key(f"times:{n}") for n in (1, 2, 3))
    first, later = key("m-10", "message", ANA), key("m-42", "message", ANA)
    likes, asked = key("fact-5", "fact", ANA), key("ask-8", "request", ANA)
    for day, notice in enumerate((spring, summer, autumn)):
        await put(notice, stated(title=f"Times {day + 1}"), after(day))(store)
    await put(likes, stated(says="Travels with a bicycle"), after(3))(store)
    for day, now in ((4, {"state": "open"}), (5, {"state": "waiting", "waits_for": "crew"}), (8, {"state": "done"})):
        await put(asked, stated(**now), after(day))(store)
    for day, new, relation, old in (
            (1, summer, "replaces", spring), (2, autumn, "replaces", summer), (2, autumn, "names", PERSON),
            (3, likes, "said_in", first), (8, likes, "said_in", later), (8, later, "answers", asked)):
        assert await tie(store, new, relation, old, day)

    async def read(start, **how):
        found = await walk(store, start, **how)
        return [(one.card.key.ref, one.relation, one.direction, one.depth) for one in found.items]
    assert await read(PERSON, direction="back", depth=5) == []                          # a person points at nothing
    assert await read(PERSON, direction="forward", depth=5) == [("times:3", "names", "forward", 1)]
    assert await read(PERSON, depth=3) == [("times:3", "names", "forward", 1), ("times:2", "replaces", "back", 2),
                                           ("times:1", "replaces", "back", 3)]
    assert await read(likes) == [("m-42", "said_in", "back", 1), ("m-10", "said_in", "back", 1)]      # the last first
    assert await read(likes, depth=2) == [*await read(likes), ("ask-8", "answers", "back", 2)]
    assert await read(asked, direction="back") == []
    assert await read(asked, depth=2) == [("m-42", "answers", "forward", 1), ("fact-5", "said_in", "forward", 2)]
    kept = (await states(store, asked)).items
    assert [(one.n, one.fields["state"].value, one.at) for one in kept] == [
        (3, "done", after(8)), (2, "waiting", after(5)), (1, "open", after(4))]
    assert "waits_for" not in kept[0].fields                              # what nobody knows is not there


@pytest.mark.parametrize("words, realm", [(FERRY, "north-ferry"), (STUDIO, "clay-example")], ids=["ferry", "studio"])
@pytest.mark.parametrize("kind", ["memory", "postgres"])
async def test_the_words_are_the_callers(kind, words, realm):
    store = await fresh(kind, DSN, words)
    assert isinstance(store, CardStore) and store.vocabulary == words
    for theirs in (STUDIO if words is FERRY else FERRY, words):
        rule = theirs.relations[0]
        new, old = CardKey(realm, rule.sources[0], "new"), CardKey(realm, rule.targets[0], "old")
        said = {theirs.fields[new.kind][0]: CardField("x", "stated", theirs.authors[0])}
        calls = (store.put(realm, new, said, at=MORNING), tie(store, new, rule.name, old, realm=realm))
        if theirs is words:
            assert [await call for call in calls] == [1, True]
            assert refs(await store.linked(realm, [new], may_read=anybody)) == ["old"]
            continue
        for call in calls:
            with pytest.raises(CardRefused, match="^unknown_kind$"):
                await call


# ── the page, and the probe ──────────────────────────────────────────────────────────────

async def test_the_examples_of_the_page_run_and_its_list_of_reasons_is_whole(capsys):
    names: "dict[str, object]" = {}
    for block in re.findall(r"```python\n(.*?)```", PAGE, re.S):
        waiting = eval(compile(block, "CARDS.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), names)
        if waiting is not None:
            await waiting
    assert capsys.readouterr().out.splitlines() == re.findall(r"^# (\d .+)$", PAGE, re.M) != []
    reasons = PAGE.split("## Why one was refused")[1].split("## In Postgres")[0]
    assert re.findall(r"^\| `(\w+)` \|", reasons, re.M) == ["reason", *REASONS]
    # Whoever is at either end of a link may be erased in the meantime, and the caller asks about each.
    now, late = time.time(), CardKey("acme/p-18", "person", "p-18")
    for erased, written in (("acme/board", False), ("acme/p-18", False), ("acme/p-17", True)):
        marks = tombstones.InMemoryScopeTombstones()
        await marks.mark(erased, purged_at=now)
        assert await names["link_unless_erased"](
            marks, now - 60, "acme", names["new"], "names", late, proof="role_line", proof_ref="upload-8", by="clerk",
            at=names["day"]) is written

    class Unreadable(tombstones.InMemoryScopeTombstones):
        async def get(self, scope):
            raise ConnectionError("no marks")
    later = CardKey("acme/p-19", "person", "p-19")                     # nobody can say that she is still here
    with pytest.raises(ConnectionError):
        await names["link_unless_erased"](Unreadable(), now - 60, "acme", names["new"], "names", later,
                                          proof="role_line", proof_ref="upload-8", by="clerk", at=names["day"])
    assert await names["store"].remove("acme", [later]) == 0


async def test_the_probe_runs_every_read_writes_nothing_and_says_what_it_met(caplog):
    healthy = InMemoryCardStore(FERRY)
    assert (await probe_cards_schema(healthy)).status == "ok" and await healthy.purge_subtree("__cards_probe__") == 0
    assert (await probe_cards_schema(None)).status == "absent"

    async def gone(*_):
        raise LookupError("no such table")
    for read in ("_cards", "_keys", "_last", "_states", "_level"):
        broken = InMemoryCardStore(FERRY)
        setattr(broken, read, gone)
        verdict = await probe_cards_schema(broken)
        assert (verdict.status, verdict.public) == ("stale", "cards: error")
    setattr(broken, "_cards", lambda *_: asyncio.Event().wait())
    assert (await probe_cards_schema(broken, timeout=0.01)).status == "unverified"
    state = SimpleNamespace(cards_schema=verdict, cards_schema_probed_at=0.0, cards_schema_lock=asyncio.Lock(),
                            cards_schema_reprobe=lambda: probe_cards_schema(healthy))
    with caplog.at_level(logging.INFO):
        report_cards_schema(verdict)
        assert (await refresh_cards_schema(state, now=REPROBE_INTERVAL_S + 1)).status == "ok"
    assert [(one.levelname, one.getMessage().split(" ")[1]) for one in caplog.records] == [
        ("ERROR", "event=cards_schema_stale"), ("INFO", "event=cards_schema_ok")]
