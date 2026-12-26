"""Where a portrait is kept: whose it is is part of every read, and nothing stays for long."""

from __future__ import annotations

import pytest

from cogno_engram import portraits as p
from cogno_engram.portraits.shelf import Refusal

from portraits_support import NOW


def portrait(company="acme", person="p-17", text="works at Zarpa"):
    return p.Portrait(kind=p.PROFILE, company=company, person=person, written_by=p.BY_MODEL, language="en", at=NOW,
                      sections={"observed": text})


def shelf_at(clock, **over):
    return p.PortraitShelf(**{"ttl_s": 100, "clock": lambda: clock[0], **over})


KEY = ("profile", "en")


def test_the_portrait_of_one_company_s_person_has_no_name_in_another():
    shelf = shelf_at([0.0])
    shelf.put("acme", "p-17", KEY, portrait())
    assert shelf.get("acme", "p-17", KEY).portrait == portrait()
    for company, person, key in (("acme-2", "p-17", KEY), ("acme", "p-1", KEY), ("acme", "p-17", ("profile", "pt")),
                                 ("p-17", "acme", KEY)):
        assert shelf.get(company, person, key) is None
    shelf.put("acme-2", "p-17", KEY, portrait("acme-2", text="of the other one"))
    assert shelf.get("acme", "p-17", KEY).portrait == portrait() and len(shelf) == 2


@pytest.mark.parametrize("company, person, reason", [("", "p-17", "company_missing"), ("acme", " ", "person_missing"),
                                                     (None, "p-17", "company_missing")],
                         ids=["no company", "no person", "none"])
def test_every_read_and_write_says_whose_it_is(company, person, reason):
    shelf = shelf_at([0.0])
    for call in (lambda: shelf.get(company, person, KEY), lambda: shelf.put(company, person, KEY, portrait()),
                 lambda: shelf.forget(company, person), lambda: shelf.held(company, person)):
        with pytest.raises(p.PortraitRefused) as refused:
            call()
        assert refused.value.reason == reason


@pytest.mark.parametrize("of", [("acme-2", "p-17"), ("acme", "p-18")], ids=["another company", "another person"])
def test_a_portrait_is_kept_only_under_whoever_it_is_of(of):
    shelf = shelf_at([0.0])
    with pytest.raises(ValueError) as wrong:
        shelf.put(*of, KEY, portrait())
    assert len(shelf) == 0 and "p-1" not in str(wrong.value)


def test_what_is_kept_for_less_than_the_others_goes_first_and_never_stays_longer():
    clock = [0.0]
    shelf = shelf_at(clock)
    refused = Refusal("acme", "p-17", "flagged", "figures=1")
    shelf.put("acme", "p-17", KEY, portrait())
    shelf.put("acme", "p-17", ("short",), refused, for_s=10)
    shelf.put("acme", "p-17", ("long",), refused, for_s=500)
    clock[0] = 9.9
    assert shelf.get("acme", "p-17", ("short",)).portrait == refused and shelf.held("acme", "p-17") == 3
    clock[0] = 10
    assert shelf.get("acme", "p-17", ("short",)) is None and shelf.held("acme", "p-17") == 2
    clock[0] = 100
    assert shelf.held("acme", "p-17") == 0


def test_it_is_kept_for_its_time_and_not_a_second_more():
    clock = [50.0]
    shelf = shelf_at(clock)
    shelf.put("acme", "p-17", KEY, portrait())
    clock[0] = 149.9
    assert shelf.get("acme", "p-17", KEY).age == pytest.approx(99.9)
    clock[0] = 150.0
    assert shelf.get("acme", "p-17", KEY) is None and len(shelf) == 0


def test_a_clock_that_goes_back_keeps_nothing():
    clock = [50.0]
    shelf = shelf_at(clock)
    shelf.put("acme", "p-17", KEY, portrait())
    clock[0] = 49.0
    assert shelf.get("acme", "p-17", KEY) is None and len(shelf) == 0


@pytest.mark.parametrize("call", [
    lambda shelf: shelf.get("other", "x", KEY), lambda shelf: shelf.held("other", "x"),
    lambda shelf: shelf.forget("other", "x"), lambda shelf: shelf.sweep(),
    lambda shelf: shelf.put("other", "x", KEY, portrait("other", "x")),
], ids=["get", "held", "forget", "sweep", "put"])
def test_any_call_lets_go_of_what_is_too_old_whoever_it_is_of(call):
    clock = [0.0]
    shelf = shelf_at(clock)
    shelf.put("acme", "p-17", KEY, portrait())
    clock[0] = 200.0
    call(shelf)
    assert "p-17" not in {key[1] for key in shelf._kept} and shelf.held("acme", "p-17") == 0


def test_the_ones_nobody_asks_for_leave_first():
    shelf = shelf_at([0.0], max_entries=2)
    for person in ("a", "b"):
        shelf.put("acme", person, KEY, portrait(person=person))
    shelf.get("acme", "a", KEY)
    shelf.put("acme", "c", KEY, portrait(person="c"))
    assert [shelf.held("acme", person) for person in "abc"] == [1, 0, 1]
    shelf.put("acme", "a", KEY, portrait(person="a", text="again"))
    shelf.put("acme", "d", KEY, portrait(person="d"))
    assert [shelf.held("acme", person) for person in "acd"] == [1, 0, 1]


def test_what_is_handed_out_is_a_copy_and_so_is_what_is_kept():
    shelf, given = shelf_at([0.0]), portrait()
    shelf.put("acme", "p-17", KEY, given)
    given.sections["observed"] = "changed outside"
    shelf.get("acme", "p-17", KEY).portrait.sections["observed"] = "changed again"
    assert shelf.get("acme", "p-17", KEY).portrait == portrait()


def test_forgetting_takes_every_portrait_of_that_person_and_of_no_other():
    shelf = shelf_at([0.0])
    for who in (("acme", "p-17"), ("acme", "p-18"), ("acme-2", "p-17")):
        for key in (("profile", "en"), ("relations", "en"), ("profile", "pt")):
            shelf.put(*who, key, portrait(*who))
    assert shelf.forget("acme", "p-17") == 3 and shelf.forget("acme", "p-17") == 0
    assert [shelf.held("acme", "p-17"), shelf.held("acme", "p-18"), shelf.held("acme-2", "p-17")] == [0, 3, 3]
    assert repr(shelf) == "<PortraitShelf of 6>"


@pytest.mark.parametrize("over", [
    {"ttl_s": 0}, {"ttl_s": 86_401}, {"ttl_s": float("inf")}, {"ttl_s": float("nan")}, {"ttl_s": True},
    {"ttl_s": "60"}, {"max_entries": 0}, {"max_entries": 10_001}, {"max_entries": True},
], ids=["no time", "more than a day", "for ever", "nan", "a yes", "a text", "no room", "too much room", "a yes for room"])
def test_a_shelf_that_keeps_for_ever_is_not_made(over):
    whole = p.PortraitShelf(ttl_s=60)
    for n in range(130):
        whole.put("acme", f"p{n}", KEY, portrait(person=f"p{n}"))
    assert len(whole) == 128
    p.PortraitShelf(ttl_s=86_400, max_entries=10_000)
    p.PortraitShelf(ttl_s=1, max_entries=1)
    with pytest.raises(ValueError):
        shelf_at([0.0], **over)
    with pytest.raises(TypeError):
        p.PortraitShelf()
