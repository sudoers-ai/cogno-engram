"""Forgetting a person: one answer, of three states, and only «complete» is true."""

from __future__ import annotations

import pytest

from cogno_engram import portraits as p
from cogno_engram.portraits.forgetting import STATES

from test_portraits_shelf import KEY, portrait, shelf_at


class Holder:
    """Holds ``there``; ``forget`` and ``held`` answer what they are told to, or fail."""

    def __init__(self, there=0, *, forget=None, held=None):
        self.there, self.says, self.asked = there, {"forget": forget, "held": held}, []

    def _answer(self, name, value):
        said = self.says[name]
        if isinstance(said, Exception):
            raise said
        return value if said is None else said

    def forget(self, company, person):
        self.asked.append(("forget", company, person))
        gone, self.there = self.there, 0
        return self._answer("forget", gone)

    async def held(self, company, person):
        self.asked.append(("held", company, person))
        return self._answer("held", self.there)


async def forget(**holders):
    return await p.forget_person(company="acme", person="p-17", holders=holders)


async def test_every_holder_is_asked_and_then_asked_what_is_left():
    one, two = Holder(2), Holder(0)
    out = await forget(one=one, two=two)
    assert out == p.Forgotten("complete", removed=2) and bool(out) is True
    assert one.asked == two.asked == [("forget", "acme", "p-17"), ("held", "acme", "p-17")]


async def test_nothing_to_forget_is_done_and_can_be_asked_again():
    assert await forget(one=Holder()) == p.Forgotten("complete")


@pytest.mark.parametrize("bad", [
    Holder(1, forget=RuntimeError("Lena Quill")), Holder(1, held=RuntimeError("Lena Quill")), Holder(1, held=1),
    Holder(1, held=False), Holder(1, held="0"), Holder(1, held=0.0), Holder(1, forget="1"), Holder(1, forget=-1),
    Holder(1, forget=True), object(),
], ids=["it cannot", "nobody knows what is left", "one is left", "a no for a number", "a text", "a float",
        "a text for how many", "less than none", "a yes for how many", "it holds nothing of the kind"])
async def test_a_holder_that_does_not_confirm_is_left_and_the_next_one_is_asked_all_the_same(bad):
    good = Holder(1)
    out = await forget(bad=bad, good=good)
    assert (out.state, bool(out), out.left) == ("partly", False, ("bad",)) and good.there == 0
    assert out.removed >= 1


async def test_with_nothing_known_to_have_gone_it_failed():
    out = await forget(one=Holder(1, forget=RuntimeError("x")), two=Holder(1, held=RuntimeError("x"), forget=0))
    assert out == p.Forgotten("failed", 0, ("one", "two")) and not out
    assert (await forget(one=Holder(3, held=1))).state == "partly"


@pytest.mark.parametrize("state, removed, left", [
    ("done", 0, ()), ("complete", 1, ("one",)), ("partly", 1, ()), ("failed", 0, ()), ("", 0, ("one",)),
], ids=["another word", "complete with one left", "partly with none left", "failed with none left", "no word"])
def test_an_answer_that_contradicts_itself_cannot_be_made(state, removed, left):
    with pytest.raises(ValueError):
        p.Forgotten(state, removed, left)


def test_only_complete_is_true():
    assert {state: bool(p.Forgotten(state, 1, () if state == "complete" else ("one",))) for state in STATES} == {
        "complete": True, "partly": False, "failed": False}


@pytest.mark.parametrize("holders", [{}, None, {"": Holder()}, {"Lena Quill": Holder()}, {5: Holder()}],
                         ids=["none at all", "none", "no name", "the name of a person", "a number"])
async def test_no_holder_and_a_holder_with_no_name_of_ours_are_a_mistake(holders):
    with pytest.raises(ValueError) as wrong:
        await p.forget_person(company="acme", person="p-17", holders=holders)
    assert "Quill" not in str(wrong.value)


@pytest.mark.parametrize("whose", [("", "p-17"), ("acme", " ")], ids=["no company", "no person"])
async def test_nobody_is_not_forgotten(whose):
    holder = Holder(1)
    with pytest.raises(p.PortraitRefused):
        await p.forget_person(company=whose[0], person=whose[1], holders={"one": holder})
    assert holder.asked == [] and holder.there == 1


async def test_a_shelf_is_a_holder_and_the_same_person_of_another_company_stays():
    shelf = shelf_at([0.0])
    for company in ("acme", "acme-2"):
        shelf.put(company, "p-17", KEY, portrait(company))
    assert await forget(shelf=shelf) == p.Forgotten("complete", removed=1)
    assert (shelf.held("acme", "p-17"), shelf.held("acme-2", "p-17")) == (0, 1)
