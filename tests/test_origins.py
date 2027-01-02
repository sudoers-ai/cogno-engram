"""A memory points at the last message that was read to make it, and at each later one that said it again.

Every test that takes ``stores`` runs over BOTH pairs of stores, as in ``test_cards.py``: the Postgres leg runs
when a test database answers, and it DROPs the tables. The people, the company and what they say are invented.

A link says something about a person, so each «it is linked» has beside it the nearest thing that is not.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pytest

from cogno_engram import hypnos, origins, tombstones
from cogno_engram.adapters import in_memory
from cogno_engram.adapters.in_memory import InMemoryCardStore, InMemoryStore
from cogno_engram.cards import CardKey, CardRefused, CardRelation, CardVocabulary
from cogno_engram.origins import (AGAIN, CONSOLIDATION, DERIVED_FROM, KNOWN, ORIGIN, OUTCOMES, PROOFS, READ_SET,
                                  READ_WITH_NOTES, THIS_TURN, UNLINKED, VOCABULARY, Origins, TurnsRead,
                                  fact_key, message_key, message_of, origins_of)
from cogno_engram.types import ALLOCATE_TURN_N, MemoryRecord, Session, TurnRecord

from cards_support import ANA, MORNING, REALM, anybody, fresh
from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

# ENGRAM_TEST_DSN, else `engram_test` on the local server. Module-level ON PURPOSE: see `tests/conftest.py`.
DSN = resolve_test_dsn()
PAGE = (Path(__file__).resolve().parents[1] / "docs" / "ORIGINS.md").read_text(encoding="utf-8")
CHAT, LATER = str(UUID(int=1)), str(UUID(int=2))
BEA, OTHER_COMPANY = "north-ferry/bea-example", "south-pottery/ana-example"
LUTE, BOAT = "Keeps a copper lute", "Takes the first boat"


@pytest.fixture(params=["memory", "postgres"])
async def stores(request, monkeypatch):
    """The store of the memories and the store of the cards, both empty. In memory the clock goes on by one
    minute each time it is read, as a server's does between two statements."""
    cards = await fresh(request.param, DSN, VOCABULARY)
    if request.param == "memory":
        ticks = iter(range(10 ** 6))
        monkeypatch.setattr(in_memory, "_now", lambda: MORNING + timedelta(minutes=next(ticks)))
        return InMemoryStore(), cards
    import psycopg

    from cogno_engram.adapters.postgres import PostgresStore, ensure_schema
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8)
    await conn.close()
    return PostgresStore(dsn=DSN), cards


class Model:
    """Answers each pass with the next of ``answers``, whatever it reads, and keeps what it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    async def generate(self, system, prompt):
        self.asked.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer) if isinstance(answer, dict) else answer


async def nobody(_card: CardKey) -> bool:
    return False


def linking(cards, *, realm: str = REALM, erased=nobody, **how) -> Origins:
    return Origins(cards, realm, erased=erased, **how)


async def chat(store, turns: int = 1, *, scope: str = ANA, session: str = CHAT) -> int:
    """So many turns more of a conversation, and the number of the last one."""
    for _ in range(turns):
        last = await store.save_turn(TurnRecord(session, scope, ALLOCATE_TURN_N, "a message", "an answer"))
    return last


async def periodic(stores, *facts: str, links=None, scope: str = ANA, session: str = CHAT, last: int = 3):
    """The pass over the ``last`` turns of a conversation, in which the model finds ``facts``."""
    store, cards = stores
    links = links or linking(cards)
    found = await hypnos.periodic_consolidate(store, Model({"fact": list(facts)}), scope=scope, batch_n=last,
                                              session_id=session, origins=links)
    return links, found


async def final(stores, *facts: str, links=None, session: str = CHAT, **how):
    """The pass over a whole conversation, or over what is new in it."""
    store, cards = stores
    links = links or linking(cards)
    await hypnos.consolidate_session(store, Model({"fact": list(facts)}), session=Session(session, ANA, MORNING),
                                     close=False, origins=links, **how)
    return links


async def known(stores, text: str = LUTE, *, scope: str = ANA, realm: str = REALM, may_read=anybody):
    """What the links of one memory say, or ``None``."""
    store, cards = stores
    [memory] = [one for one in await store.load_memories(scope) if one.content == text]
    return (await origins_of(cards, realm, [memory], may_read=may_read)).get(memory.id)


def numbers(origin) -> "list[int]":
    return [one.turn_n for one in origin.said] if origin else []


# ── the store says which row a memory is in ──────────────────────────────────────────────────

async def test_saving_a_memory_answers_with_the_id_of_its_row(stores):
    store, _ = stores
    one, same, other = (MemoryRecord(ANA, "fact", text) for text in (LUTE, LUTE, BOAT))
    kept = await store.save_memory(one)
    assert kept and await store.save_memory(same) == kept == one.id == same.id
    assert one.created_at is not None and same.created_at == one.created_at
    assert await store.save_memory(other) not in (None, kept)
    named = MemoryRecord(ANA, "fact", LUTE, id=str(UUID(int=7)), created_at=MORNING)
    assert await store.save_memory(named) == kept                    # the row that is there, not the one it brought
    assert (named.id, named.created_at) == (str(UUID(int=7)), MORNING)            # and what the caller said stays
    assert {row.id: row.created_at for row in await store.load_memories(ANA)} == {
        kept: one.created_at, other.id: other.created_at}


async def test_a_pass_gives_back_its_memories_with_their_ids_and_links_nothing_unless_it_is_asked(stores):
    store, cards = stores
    await chat(store)
    found = await hypnos.periodic_consolidate(store, Model({"fact": [LUTE]}), scope=ANA, session_id=CHAT)
    [row] = await store.load_memories(ANA)
    assert [one.id for one in found] == [row.id]
    assert await known(stores) is None
    assert await cards.remove(REALM, [fact_key(row), message_key(ANA, CHAT, 1)]) == 0


# ── what a memory was made of, and when it was last said ────────────────────────────────────

async def test_a_memory_of_one_turn_points_at_that_turn(stores):
    store, cards = stores
    links = linking(cards)
    for goal in ("tune the lute", "sell the boat", "tune the lute"):
        turn = TurnRecord(CHAT, ANA, ALLOCATE_TURN_N, "a message", goal=goal, goal_status="NEW")
        await store.save_turn(turn)
        read = TurnsRead.of([turn], THIS_TURN, at=datetime.now(timezone.utc))
        for memory in hypnos.micro_consolidate(turn):
            await links.keep(store, memory, read)
    origin = await known(stores, hypnos.STARTED_GOAL + "tune the lute")
    assert numbers(origin) == [1, 3]
    assert (origin.first.turn_n, origin.last.turn_n) == (1, 3)
    assert (origin.first.session_id, origin.first.proof, origin.first.read) == (CHAT, THIS_TURN, (1, 1, 1))
    assert numbers(await known(stores, hypnos.STARTED_GOAL + "sell the boat")) == [2]
    assert links.outcomes == {ORIGIN: 2, AGAIN: 1}


async def test_a_pass_points_at_the_last_turn_it_read_and_says_which_it_read(stores):
    store, _ = stores
    await chat(store, 6)
    await store.set_feedback(ANA, CHAT, 4, -1)                       # the person disliked it: it is not read
    links, _ = await periodic(stores, LUTE, last=4)
    origin = await known(stores)
    [said] = origin.said
    assert (said.session_id, said.turn_n, said.proof, said.read) == (CHAT, 6, READ_SET, (2, 6, 4))
    assert said == origin.first == origin.last
    turns = await store.load_turns(CHAT, scope=ANA)
    assert said.at == turns[-1].created_at                           # when it was said, not when it was recorded
    assert links.outcomes == {ORIGIN: 1}


@pytest.mark.parametrize("turns, proof, exact", [(1, THIS_TURN, True), (1, READ_SET, True), (1, READ_WITH_NOTES, False),
                                                 (2, READ_SET, False), (2, READ_WITH_NOTES, False)])
async def test_a_link_is_exact_only_when_one_turn_was_read_and_nothing_else(stores, turns, proof, exact):
    store, cards = stores
    await chat(store, turns)
    read = TurnsRead.of(await store.load_turns(CHAT, scope=ANA), proof)
    assert await linking(cards).keep(store, MemoryRecord(ANA, "fact", LUTE), read) == ORIGIN
    [said] = (await known(stores)).said
    assert said.exact is exact and (said.turn_n, said.read) == (turns, (1, turns, turns))


async def test_what_an_old_turn_said_and_a_pass_writes_in_other_words_today_is_not_called_said_today(stores):
    """To the store it is a new memory. The pass read the whole conversation, and the link goes to its last turn."""
    store, _ = stores
    await chat(store)
    assert (await final(stores, LUTE)).outcomes == {ORIGIN: 1} and (await known(stores)).first.exact
    await chat(store, 4)
    again = "Has a lute of copper"
    assert (await final(stores, again)).outcomes == {ORIGIN: 1}
    [said] = (await known(stores, again)).said
    assert (said.turn_n, said.read, said.exact) == (5, (1, 5, 5), False)


async def test_what_is_said_again_gets_one_link_more_and_the_first_stays(stores):
    store, _ = stores
    await chat(store, 3)
    await periodic(stores, LUTE, BOAT)
    first = (await known(stores)).first
    await chat(store, 3)
    links, _ = await periodic(stores, LUTE)
    origin = await known(stores)
    assert origin.first == first and numbers(origin) == [3, 6]
    assert origin.last.at > first.at
    assert numbers(await known(stores, BOAT)) == [3]
    assert links.outcomes == {AGAIN: 1}
    await chat(store, 1, session=LATER)                              # and in another conversation
    await final(stores, LUTE, session=LATER)
    assert [(one.session_id, one.turn_n) for one in (await known(stores)).said] == [
        (CHAT, 3), (CHAT, 6), (LATER, 1)]


async def test_a_pass_that_reads_the_same_turns_again_does_not_say_that_they_said_it_again(stores):
    """The end of a conversation reads all of it, with what the periodic pass had read."""
    store, _ = stores
    await chat(store, 3)
    await periodic(stores, LUTE)
    before = await known(stores)
    await chat(store, 2)
    links = await final(stores, LUTE, BOAT)
    assert await known(stores) == before and numbers(before) == [3]
    [boat] = (await known(stores, BOAT)).said                        # what it found first does come from there
    assert (boat.turn_n, boat.read) == (5, (1, 5, 5))
    assert links.outcomes == {KNOWN: 1, ORIGIN: 1}
    assert (await periodic(stores, LUTE, last=3))[0].outcomes == {KNOWN: 1}       # turns 3 to 5: one is old
    assert (await periodic(stores, LUTE, last=2))[0].outcomes == {AGAIN: 1}       # turns 4 and 5: both are new


async def test_the_same_sentence_twice_in_one_answer_is_one_link(stores):
    store, _ = stores
    await chat(store, 2)
    links, _ = await periodic(stores, LUTE, LUTE)
    assert links.outcomes == {ORIGIN: 1, KNOWN: 1}
    assert numbers(await known(stores)) == [2]


async def test_a_turn_that_arrives_while_the_model_thinks_is_not_what_was_read(stores):
    store, cards = stores
    await chat(store, 2)

    class Slow(Model):
        async def generate(self, system, prompt):
            await chat(store)
            return await super().generate(system, prompt)

    await hypnos.periodic_consolidate(store, Slow({"fact": [LUTE]}), scope=ANA, session_id=CHAT,
                                      origins=linking(cards))
    assert [one.read for one in (await known(stores)).said] == [(1, 2, 2)]


async def test_a_pass_that_fails_links_nothing(stores):
    store, cards = stores
    await chat(store, 2)
    for answer in (RuntimeError("the model is down"), "no JSON at all"):
        links = linking(cards)
        try:
            await hypnos.periodic_consolidate(store, Model(answer), scope=ANA, session_id=CHAT, origins=links)
        except RuntimeError:
            pass
        assert not links.outcomes and await store.load_memories(ANA) == []
    assert await cards.remove(REALM, [message_key(ANA, CHAT, 2)]) == 0


# ── the pass over what is new ───────────────────────────────────────────────────────────────

async def test_the_pass_over_what_is_new_says_when_it_was_also_handed_notes(stores):
    """A model that has a summary, or the list of what is recorded, may copy from there. Its links say so."""
    store, _ = stores
    await chat(store, 3)
    await final(stores, LUTE)
    await chat(store, 2)
    since = (await store.load_turns(CHAT, scope=ANA))[3].created_at
    for more, proof in (({}, READ_SET), ({"known": [BOAT]}, READ_WITH_NOTES),
                        ({"prior_summary": "They talked about boats."}, READ_WITH_NOTES)):
        fact = f"Said with {len(more)} notes and {proof} {list(more)}"
        links = await final(stores, fact, since=since, **more)
        [said] = (await known(stores, fact)).said
        assert (said.turn_n, said.proof, said.read) == (5, proof, (4, 5, 2))
        assert links.outcomes == {ORIGIN: 1}
    await final(stores, LUTE, since=since, known=[LUTE])
    assert [(one.turn_n, one.proof) for one in (await known(stores)).said] == [
        (3, READ_SET), (5, READ_WITH_NOTES)]


async def test_what_a_model_was_told_not_to_repeat_is_not_known_to_be_said_again(stores):
    """THE HOLE, as it is. The pass over what is new hands the model what is recorded and tells it not to repeat
    it. The person says it again in turn 4, the model obeys, and the last link is still the one of turn 3. Without
    ``known`` the same turn is linked: that is the caller's choice, because it changes what the model reads."""
    store, cards = stores

    class Obeys(Model):
        async def generate(self, system, prompt):
            self.asked.append(prompt)
            told = f"- {LUTE}" in prompt and "do not repeat these" in prompt
            return json.dumps({"fact": [] if told or LUTE not in prompt else [LUTE]})

    async def pass_over_what_is_new(**how):
        since = (await store.load_turns(CHAT, scope=ANA))[3].created_at
        await hypnos.consolidate_session(store, Obeys(), session=Session(CHAT, ANA, MORNING), close=False,
                                         since=since, origins=linking(cards), **how)

    await chat(store, 3)
    await periodic(stores, LUTE)
    await store.save_turn(TurnRecord(CHAT, ANA, ALLOCATE_TURN_N, f"{LUTE}, as I told you", "I know"))
    await pass_over_what_is_new(known=[LUTE])
    assert numbers(await known(stores)) == [3]                       # said again, and nobody knows
    await pass_over_what_is_new()
    assert numbers(await known(stores)) == [3, 4]


async def test_the_answer_of_the_assistant_is_in_what_was_read_too(stores):
    """Another thing a link does not know: WHO said it. An assistant that repeats a memory in its answer, and a
    model that finds it there, look like the person saying it again."""
    store, cards = stores
    await chat(store, 1)
    await periodic(stores, LUTE)
    await store.save_turn(TurnRecord(CHAT, ANA, ALLOCATE_TURN_N, "good morning", f"You told me: {LUTE}"))
    links, _ = await periodic(stores, LUTE, last=1)
    assert numbers(await known(stores)) == [1, 2] and links.outcomes == {AGAIN: 1}


# ── what was recorded before there were links ───────────────────────────────────────────────

async def test_an_old_memory_that_is_said_again_has_a_last_message_and_no_first(stores):
    store, _ = stores
    await chat(store, 2)
    await store.save_memory(MemoryRecord(ANA, "fact", LUTE))         # nobody kept links then
    links, _ = await periodic(stores, LUTE)
    assert links.outcomes == {KNOWN: 1} and await known(stores) is None            # those turns are older than it
    await chat(store, 2)
    links, _ = await periodic(stores, LUTE, last=3)
    assert links.outcomes == {KNOWN: 1}                              # one of the three may be where it came from
    links, _ = await periodic(stores, LUTE, last=2)
    origin = await known(stores)
    assert links.outcomes == {AGAIN: 1}
    assert origin.first is None and (origin.last.turn_n, numbers(origin)) == (4, [4])


async def test_a_memory_that_came_with_an_id_is_not_called_new(stores):
    store, cards = stores
    links = linking(cards)
    assert await links.save(store, MemoryRecord(ANA, "fact", LUTE)) is True
    assert await links.save(store, MemoryRecord(ANA, "fact", LUTE)) is False
    mine = MemoryRecord(ANA, "fact", BOAT, id=str(UUID(int=7)))
    assert await links.save(store, mine) is False and mine.id == str(UUID(int=7))


async def test_a_clock_that_is_ahead_does_not_take_the_first_message_away(stores):
    """The turn is dated by the caller and the memory by the store. Nobody said it after it was recorded."""
    store, cards = stores
    memory = MemoryRecord(ANA, "fact", LUTE)
    turn = TurnRecord(CHAT, ANA, 1, "a message")
    ahead = datetime(2090, 1, 1, tzinfo=timezone.utc)
    assert await linking(cards).keep(store, memory, TurnsRead.of([turn], THIS_TURN, at=ahead)) == ORIGIN
    origin = await known(stores)
    assert origin.first is not None and origin.first.at == memory.created_at


async def test_a_sentence_written_only_to_count_has_an_origin_and_nothing_more(stores):
    """Every turn writes it again. The turn's own row says so already."""
    store, cards = stores
    counted = (hypnos.BECAME_FRUSTRATED, hypnos.EXPOSED_PII + "email", hypnos.INTERESTED_IN_DOMAIN + "boats")
    for outcome in (ORIGIN, KNOWN):
        turn = TurnRecord(CHAT, ANA, ALLOCATE_TURN_N, "a message", sentiment="FRUSTRATED", pii_types=["email"],
                          domains=["boats"])
        await store.save_turn(turn)
        memories, links = hypnos.micro_consolidate(turn), linking(cards)
        assert tuple(one.content for one in memories) == counted
        for memory in memories:
            await links.keep(store, memory, TurnsRead.of([turn], THIS_TURN, at=datetime.now(timezone.utc)))
        assert links.outcomes == {outcome: 3}
    for text in counted:
        assert numbers(await known(stores, text)) == [1]
    await periodic(stores, hypnos.INTERESTED_IN_DOMAIN.rstrip(": ") + "-driven design", last=1)
    await chat(store)
    links, _ = await periodic(stores, hypnos.INTERESTED_IN_DOMAIN.rstrip(": ") + "-driven design", last=1)
    assert links.outcomes == {AGAIN: 1}                              # somebody did say this one


# ── nobody else's ───────────────────────────────────────────────────────────────────────────

class Wrong:
    """A store whose reads of turns answer with somebody else's. It saves where it should."""

    def __init__(self, store, turns):
        self._store, self._turns = store, turns

    async def load_turns(self, session_id, *, scope=""):
        return list(self._turns)

    async def save_memory(self, memory):
        return await self._store.save_memory(memory)


@pytest.mark.parametrize("whose", [(OTHER_COMPANY,), (BEA,), (ANA, OTHER_COMPANY), (ANA, BEA)],
                         ids=["another-company", "another-person", "a-company-among-hers", "a-person-among-hers"])
async def test_a_memory_never_points_at_the_message_of_somebody_else(stores, whose, caplog):
    store, cards = stores
    turns = [TurnRecord(CHAT, scope, n, "a message", created_at=MORNING) for n, scope in enumerate(whose, 1)]
    links, _ = await periodic((Wrong(store, turns), cards), LUTE)
    assert links.outcomes == {UNLINKED: 1} and "reason=" in caplog.text
    [memory] = await store.load_memories(ANA)                        # which is saved all the same
    for realm in (REALM, OTHER_COMPANY.partition("/")[0]):
        for scope in {ANA, *whose}:
            if scope.startswith(f"{realm}/"):
                keys = [fact_key(replace(memory, scope=scope)), *(message_key(scope, CHAT, n) for n in (1, 2))]
                assert await cards.remove(realm, keys) == 0


@pytest.mark.parametrize("realm", ["north", "north-ferry-2", OTHER_COMPANY.partition("/")[0]])
async def test_the_wall_between_companies_holds_for_a_link(stores, realm):
    store, cards = stores
    await chat(store)
    links, _ = await periodic(stores, LUTE, links=linking(cards, realm=realm))
    assert links.outcomes == {UNLINKED: 1} and await known(stores) is None
    assert (await periodic(stores, BOAT))[0].outcomes == {ORIGIN: 1}                # her own company's


async def test_two_people_with_one_session_id_have_two_messages(stores):
    store, cards = stores
    for scope in (ANA, BEA):
        await chat(store, 2, scope=scope)
        assert (await periodic(stores, LUTE, scope=scope))[0].outcomes == {ORIGIN: 1}
    for scope, other in ((ANA, BEA), (BEA, ANA)):
        assert numbers(await known(stores, scope=scope)) == [2]
        assert await known(stores, scope=scope, may_read=lambda key: key.scope == other) is None
    assert message_key(ANA, CHAT, 2).ref != message_key(BEA, CHAT, 2).ref


# ── who was erased ──────────────────────────────────────────────────────────────────────────

async def test_an_erasure_takes_the_links_of_that_person_and_of_nobody_else(stores):
    store, cards = stores
    for scope in (ANA, BEA):
        await chat(store, 3, scope=scope)
        await periodic(stores, LUTE, BOAT, scope=scope)
    rows = await store.load_memories(ANA)
    assert await cards.purge_subtree(ANA) == 3                       # two memories and one message
    await store.purge_scope(ANA)
    assert await cards.remove(REALM, [*map(fact_key, rows), message_key(ANA, CHAT, 3)]) == 0
    assert numbers(await known(stores, scope=BEA)) == [3]


@pytest.mark.parametrize("when", ["before", "in-the-middle"])
async def test_somebody_who_is_erased_during_the_pass_gets_no_link(stores, when, caplog):
    store, cards = stores
    await chat(store, 2)
    marks = tombstones.InMemoryScopeTombstones()

    async def erased(card):
        gone = await tombstones.purged_since(marks, card.scope, since=100.0, now=101.0)
        if when == "in-the-middle" and not gone:                     # the erasure comes once, after the first answer
            await marks.mark(ANA, purged_at=100.5)
            await cards.purge_subtree(ANA)
        return gone

    if when == "before":
        await marks.mark(ANA, purged_at=100.5)
    links, _ = await periodic(stores, LUTE, BOAT, links=linking(cards, erased=erased))
    assert links.outcomes == {UNLINKED: 2} and caplog.text.count("reason=erased") == 1
    rows = await store.load_memories(ANA)
    assert await cards.remove(REALM, [*map(fact_key, rows), message_key(ANA, CHAT, 2)]) == 0
    await chat(store, 2, scope=BEA)
    assert (await periodic(stores, LUTE, scope=BEA))[0].outcomes == {ORIGIN: 1}


class Lost:
    """Cards whose writes do arrive, and whose answer does not. ``first`` is what happens right before one."""

    def __init__(self, cards, first, *, never: bool):
        self._cards, self._first, self._never = cards, first, never

    def __getattr__(self, name):
        return getattr(self._cards, name)

    async def link(self, *args, **how):
        await self._first()
        await self._cards.link(*args, **how)
        if self._never:
            await asyncio.sleep(3600)
        raise OSError("the answer was lost")


@pytest.mark.parametrize("never", [False, True], ids=["fails", "never-answers"])
@pytest.mark.parametrize("stopped", [False, True], ids=["to-the-end", "stopped-from-outside"])
async def test_a_write_that_was_cut_short_leaves_nothing_of_somebody_who_is_erased_meanwhile(stores, never, stopped):
    """It may have arrived. Nobody is going to erase that person again."""
    store, cards = stores
    await chat(store)
    gone, working = [], asyncio.Event()

    async def erased(card):
        return card.scope in gone

    async def the_erasure():
        gone.append(ANA)
        await cards.purge_subtree(ANA)
        working.set()

    links = linking(Lost(cards, the_erasure, never=never), erased=erased, patience=3600.0 if stopped else 0.5)
    work, until = asyncio.create_task(periodic(stores, LUTE, links=links)), asyncio.create_task(working.wait())
    await asyncio.wait([work, until], return_when=asyncio.FIRST_COMPLETED)
    if stopped:
        work.cancel()
    await asyncio.wait([work])
    [memory] = await store.load_memories(ANA)
    assert await cards.remove(REALM, [fact_key(memory), message_key(ANA, CHAT, 1)]) == 0
    assert stopped or links.outcomes == {UNLINKED: 1}


@pytest.mark.parametrize("answer", [None, 0, "no"])
async def test_an_answer_about_an_erasure_that_is_not_a_yes_or_a_no_links_nothing(stores, answer, caplog):
    store, cards = stores
    await chat(store)

    async def erased(_card):
        return answer

    links, _ = await periodic(stores, LUTE, links=linking(cards, erased=erased))
    assert links.outcomes == {UNLINKED: 1} and "reason=TypeError" in caplog.text
    assert await known(stores) is None


@pytest.mark.parametrize("then", ["down", "no-answer", "never-answers"])
async def test_a_link_stays_only_if_somebody_can_say_that_the_person_is_still_here(stores, then):
    """There is an answer before the write, and none after it. An erasure between the two is done, and is not made again."""
    store, cards = stores
    await chat(store, 2)
    asked = []

    async def erased(card):
        asked.append(card)
        if len(asked) == 1:
            return False
        if then == "down":
            raise OSError("the marks are down")
        if then == "never-answers":
            await asyncio.sleep(3600)

    links, _ = await periodic(stores, LUTE, links=linking(cards, erased=erased, patience=0.5))
    [memory] = await store.load_memories(ANA)
    assert await cards.remove(REALM, [fact_key(memory), message_key(ANA, CHAT, 2)]) == 0
    assert set(asked) == {fact_key(memory)} and links.outcomes == {UNLINKED: 1}


# ── a link never costs a memory ─────────────────────────────────────────────────────────────

class Broken(InMemoryCardStore):
    """Cards that cannot be written. ``error`` is raised, or never comes when it is ``None``."""

    def __init__(self, error=None):
        super().__init__(VOCABULARY)
        self.error, self.asked = error, 0

    async def link(self, *args, **how):
        self.asked += 1
        if self.error is None:
            await asyncio.sleep(3600)
        raise self.error


@pytest.mark.parametrize("error, reason", [
    (RuntimeError(f"no room for {LUTE} of {ANA}"), "RuntimeError"), (CardRefused("bad_ref"), "bad_ref"),
    (CardRefused(f"{LUTE} of {ANA}"), "CardRefused"), (None, "TimeoutError")],
    ids=["down", "refused", "in-its-own-words", "never-answers"])
async def test_cards_that_cannot_be_written_cost_the_link_and_nothing_else(error, reason, caplog):
    store, cards = InMemoryStore(), Broken(error)
    await chat(store)
    with caplog.at_level(logging.DEBUG, logger="cogno_engram"):
        links, found = await periodic((store, cards), LUTE, BOAT, links=linking(cards, patience=0.05))
    assert {row.content for row in await store.load_memories(ANA)} == {LUTE, BOAT} == {m.content for m in found}
    assert links.outcomes == {UNLINKED: 2} and cards.asked == 1      # one that is down is not asked again
    assert [record.getMessage().partition("reason=")[2] for record in caplog.records
            if "origin_not_linked" in record.getMessage()] == [reason]
    assert not any(text in caplog.text for text in (LUTE, BOAT, ANA, CHAT, "a message"))


async def test_a_memory_that_cannot_be_saved_is_said_as_before(stores):
    store, cards = stores

    class Full(Wrong):
        async def save_memory(self, memory):
            raise OSError("no room")

    await chat(store)
    with pytest.raises(OSError):
        await periodic((Full(store, await store.load_turns(CHAT, scope=ANA)), cards), LUTE)
    assert await cards.remove(REALM, [message_key(ANA, CHAT, 1)]) == 0


async def test_a_store_that_does_not_say_which_row_it_was_gets_no_link(stores, caplog):
    store, cards = stores

    class Silent(Wrong):
        async def save_memory(self, memory):
            await super().save_memory(memory)

    await chat(store)
    turns = await store.load_turns(CHAT, scope=ANA)
    links, [memory] = await periodic((Silent(store, turns), cards), LUTE)
    assert links.outcomes == {UNLINKED: 1} and "reason=no_id" in caplog.text
    assert memory.id is None                                         # and not one that may be of no row


def test_what_was_read_is_of_one_person_in_one_conversation_and_has_numbers_and_dates():
    turn = TurnRecord(CHAT, ANA, 4, "a message", created_at=MORNING)
    read = TurnsRead.of([replace(turn, turn_n=7, created_at=datetime(2031, 3, 1, 9, 45)), turn])
    assert (read.first, read.last, read.count, read.proof_ref) == (4, 7, 2, f"{CHAT}:4-7:2")
    assert (read.began, read.at) == (MORNING, MORNING + timedelta(minutes=15))     # with no zone it is UTC
    assert message_of(read.message) == (CHAT, 7) and read.message.scope == ANA
    assert TurnsRead.of([replace(turn, created_at=None)], at=MORNING).at == MORNING
    assert TurnsRead.of([replace(turn, turn_n=0)]).last == 0
    for turns in ([], [turn, replace(turn, scope=BEA)], [turn, replace(turn, session_id=LATER)],
                  [turn, replace(turn, created_at=None)], [turn, replace(turn, turn_n=ALLOCATE_TURN_N)],
                  [turn, replace(turn, turn_n=None)]):
        assert TurnsRead.of(turns) is None


async def test_turns_that_nothing_can_point_at_leave_the_memory_with_no_link(stores, caplog):
    store, cards = stores
    links = linking(cards)
    assert await links.keep(store, MemoryRecord(ANA, "fact", LUTE), TurnsRead.of([])) == UNLINKED
    assert "reason=no_message" in caplog.text and len(await store.load_memories(ANA)) == 1


# ── reading it ──────────────────────────────────────────────────────────────────────────────

async def test_a_link_is_read_only_by_whoever_may_read_both_ends(stores):
    store, _ = stores
    await chat(store, 3)
    await periodic(stores, LUTE)
    await chat(store, 3)
    await periodic(stores, LUTE)
    third = message_key(ANA, CHAT, 3)
    assert numbers(await known(stores)) == [3, 6]
    assert await known(stores, may_read=lambda key: key.kind == "fact") is None
    assert await known(stores, may_read=lambda key: key.kind == "message") is None
    hidden = await known(stores, may_read=lambda key: key != third)
    assert numbers(hidden) == [6] and hidden.first is None           # the first it may see is not the origin


async def test_of_a_memory_said_more_than_a_hundred_times_the_last_is_known_and_the_first_is_not(stores):
    _, cards = stores
    memory = MemoryRecord(ANA, "fact", LUTE, id=str(UUID(int=7)), created_at=MORNING + timedelta(days=200))
    for n in range(1, 102):
        if n == 101:
            whole = (await origins_of(cards, REALM, [memory], may_read=anybody))[memory.id]
        await cards.link(REALM, fact_key(memory), DERIVED_FROM, message_key(ANA, CHAT, n), proof=THIS_TURN,
                         proof_ref=f"{CHAT}:{n}-{n}:1", by=CONSOLIDATION, at=MORNING + timedelta(days=n - 1))
    assert (whole.first.turn_n, whole.last.turn_n, len(whole.said)) == (1, 100, 100)
    cut = (await origins_of(cards, REALM, [memory], may_read=anybody))[memory.id]
    assert cut.first is None and (cut.last.turn_n, len(cut.said)) == (101, 100)


async def test_the_oldest_is_the_one_said_first_and_not_the_one_recorded_first(stores):
    """An older conversation may be read after a newer one."""
    _, cards = stores
    memory = MemoryRecord(ANA, "fact", LUTE, id=str(UUID(int=7)), created_at=MORNING + timedelta(days=9))
    other = replace(memory, id=str(UUID(int=8)))
    for n, day in ((5, 8), (2, 1), (4, 8)):
        await cards.link(REALM, fact_key(memory), DERIVED_FROM, message_key(ANA, CHAT, n), proof=THIS_TURN,
                         proof_ref=f"{CHAT}:{n}-{n}:1", by=CONSOLIDATION, at=MORNING + timedelta(days=day))
    found = await origins_of(cards, REALM, [other, memory, replace(memory, id=None)], may_read=anybody)
    assert list(found) == [memory.id]                                # one with no link is not there
    assert numbers(found[memory.id]) == [2, 4, 5] and found[memory.id].first.turn_n == 2


async def test_a_link_in_the_words_of_somebody_else_or_to_their_message_is_left_out(stores):
    """Whoever writes in the store of the cards without this module may join two people. The reader here may read both."""
    _, cards = stores
    memory = MemoryRecord(ANA, "fact", LUTE, id=str(UUID(int=7)), created_at=MORNING)
    for message, proof_ref in ((message_key(ANA, CHAT, 1), "receipt-7"), (message_key(BEA, CHAT, 3), f"{CHAT}:3-3:1"),
                               (CardKey(ANA, "message", "m-7"), f"{CHAT}:1-1:1"),
                               (CardKey(ANA, "message", message_key(BEA, CHAT, 2).ref), f"{CHAT}:2-2:1")):
        assert await cards.link(REALM, fact_key(memory), DERIVED_FROM, message, proof=READ_SET,
                                proof_ref=proof_ref, by=CONSOLIDATION, at=MORNING)
    assert await origins_of(cards, REALM, [memory], may_read=anybody) == {}


# ── nothing else changes ────────────────────────────────────────────────────────────────────

async def test_with_links_or_without_them_the_model_reads_the_same_and_the_rows_are_the_same(caplog, monkeypatch):
    """The prompts and the log of the two, side by side. The one line more is the one that counts the links."""
    seen = {}
    for linked in (False, True):
        ticks = iter(range(10 ** 6))
        monkeypatch.setattr(in_memory, "_now", lambda: MORNING + timedelta(minutes=next(ticks)))
        store, cards, caplog_from = InMemoryStore(), InMemoryCardStore(VOCABULARY), len(caplog.records)
        first, second = ({"origins": linking(cards)} if linked else {} for _ in range(2))
        await chat(store, 4)
        model = Model({"fact": [LUTE]}, {"fact": [LUTE, BOAT], "summary": "A lute and a boat."})
        with caplog.at_level(logging.DEBUG, logger="cogno_engram"):
            await hypnos.periodic_consolidate(store, model, scope=ANA, session_id=CHAT, **first)
            done = await hypnos.consolidate_session(store, model, session=Session(CHAT, ANA, MORNING),
                                                    close=False, known=[BOAT], **second)
        rows = [replace(row, id=None) for row in await store.load_memories(ANA)]
        seen[linked] = (model.asked, rows, done.summary,
                        [one.getMessage() for one in caplog.records[caplog_from:]])
    *without, lines = seen[False]
    *with_links, more = seen[True]
    assert without == with_links
    counted = [line for line in more if line not in lines]
    assert [line for line in more if line in lines] == lines and len(lines) == 2
    assert [re.sub(r"scope_sha=[0-9a-f]{12}", "scope_sha=…", line) for line in counted] == [
        "stage=hypnos event=memories_linked scope_sha=… origin=1 again=0 known=0 unlinked=0",
        "stage=hypnos event=memories_linked scope_sha=… origin=1 again=0 known=1 unlinked=0"]


# ── the page ────────────────────────────────────────────────────────────────────────────────

def test_the_page_says_every_word_there_is():
    assert set(re.findall(r"^\| `(\w+)` \|", PAGE, re.M)) >= {*PROOFS, *OUTCOMES}
    [rule] = VOCABULARY.relations
    assert (rule.name, rule.sources, rule.targets, tuple(rule.proofs)) == (
        DERIVED_FROM, ("fact",), ("message",), PROOFS)
    for word in (DERIVED_FROM, CONSOLIDATION, "fact", "message", "erased", "purge_subtree", "origin_not_linked", "exact"):
        assert re.search(rf"[`.=]{word}\b", PAGE), word


async def test_the_code_of_the_page_runs():
    """Each block of the page, in its order, over stores in memory: the three memories come from turn 1."""
    store = InMemoryStore()
    turn = TurnRecord(CHAT, ANA, 1, "a message", goal="tune the lute", goal_status="NEW")
    await store.save_turn(turn)
    names = {"store": store, "turn": turn, "prev": None, "scope": ANA, "realm": REALM, "began": 100.0,
             "session": Session(CHAT, ANA, MORNING), "backend": Model({"fact": [LUTE]}, {"fact": [BOAT]}),
             "marks": tombstones.InMemoryScopeTombstones()}
    for block in re.findall(r"```python\n(.*?)```", PAGE, re.S):
        waiting = eval(compile(block, "ORIGINS.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), names)
        if waiting is not None:
            await waiting
    assert {row.content for row in names["memories"]} == {hypnos.STARTED_GOAL + "tune the lute", LUTE, BOAT}
    assert [one.first.turn_n for one in names["found"].values()] == [1, 1, 1]
    assert names["first"] == names["last"] is not None and names["day"] == "on"


def test_the_words_of_this_module_go_into_a_bigger_vocabulary():
    more = CardVocabulary(fields={**VOCABULARY.fields, "notice": ("title",)},
                          relations=(*VOCABULARY.relations, CardRelation("names", ("notice",), ("fact",), ("line",))),
                          authors=(*VOCABULARY.authors, "clerk"))
    assert set(more.fields) == {"fact", "message", "notice"} and CONSOLIDATION in more.authors
    assert origins.VOCABULARY.guesses == ()
