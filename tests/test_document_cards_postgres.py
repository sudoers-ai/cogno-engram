"""The card of a document, on Postgres alone: what an in-memory double cannot show.

Gated like every DSN suite here (``tests/conftest.py``): a disposable database, and a skip when nothing answers.
These tests DROP the ``card_*`` tables.

* a search sends at most four statements, and no more of them when there are more documents;
* one read gives ten thousand keys and no more, and the search says that there were others;
* to move a card that is not there leaves no row;
* cards that move while others are written, linked and erased leave no deadlock, no link without its two cards, no
  gap in the numbers and no field that one writer took from another;
* who is erased while the card of a document is being written is not there at the end.
"""

from __future__ import annotations

import asyncio
from itertools import product

import pytest

from cogno_engram.cards import KEY_ROWS, CardField, CardKey, CardState
from cogno_engram.document_cards import DOCUMENT, VOCABULARY, Cited

from cards_support import CARD_TABLES, after, anybody, fresh_postgres
from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from document_cards_support import (KIM, LEE, OWNER, REALM, Steps, Watched, all_of_it, fields_of, find, given, guessed,
                                    key, version, write)

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server


@pytest.fixture
async def pg():
    return await fresh_postgres(DSN, VOCABULARY)


@pytest.fixture
async def conn(pg):
    psycopg = pytest.importorskip("psycopg")
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3) as conn:
        yield conn


async def _all(conn, sql: str, *params) -> "list[tuple]":
    return await (await conn.execute(sql, params)).fetchall()


async def _rows(conn) -> "list[int]":
    return [(await _all(conn, f"SELECT count(*) FROM {table}"))[0][0] for table in CARD_TABLES]


async def _whole(conn) -> None:
    """No link without its two cards, and the states of every card are 1, 2, 3 and so on."""
    assert await _all(conn, "SELECT l.source_id, l.target_id FROM card_links l "
                            "LEFT JOIN card_keys s ON s.id = l.source_id LEFT JOIN card_keys t ON t.id = l.target_id "
                            "WHERE s.id IS NULL OR t.id IS NULL") == []
    assert await _all(conn, "SELECT card_id FROM card_states GROUP BY card_id HAVING max(n) <> count(*)") == []


async def test_a_search_sends_four_statements_however_many_documents_there_are(pg, conn, monkeypatch):
    sent, real = [], type(conn).execute

    async def counted(self, query, *args, **kwargs):
        sent.append(query)
        return await real(self, query, *args, **kwargs)
    for many in (3, 60):
        for n in range(many):
            for number in (1, 2):
                await write(pg, version(number, f"doc-{n}", title=f"Timetable {n} of the year"),
                            cites=[Cited(KIM, f"kb:doc-{n}.{number}.0")])
        with monkeypatch.context() as patched:
            patched.setattr(type(conn), "execute", counted)
            for compare, most in ((False, 3), (True, 4)):
                sent.clear()
                found = await find(pg, "timetable 2 year", compare=compare, limit=1)
                assert (given(found), found.verdict, found.truncated) == (["doc-0:2"], "tied", True)      # all alike
                assert (found.items[0].previous is not None) is compare and 1 <= len(sent) <= most
            sent.clear()
            assert (await find(pg, "helicopter")).verdict == "none" and len(sent) == 2      # no card, no walk


async def test_one_read_gives_ten_thousand_keys_and_says_that_there_were_more(pg, conn):
    await write(pg, version(1, "zz-last", title="Crew handbook"))
    await conn.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < %s) "
                       "INSERT INTO card_keys (realm, scope, kind, ref) SELECT 'north-ferry', 'north-ferry/old/doc-x', "
                       "'document', 'doc-x:' || i FROM n", (KEY_ROWS,))
    bare = await pg.keys(REALM, DOCUMENT, may_read=anybody)
    assert ([one.ref for one in bare.items], bare.truncated) == (["zz-last:1"], False)       # they say nothing yet
    says = CardState(1, {"title": CardField("Crew handbook", "derived", "code"),
                         "profiles": CardField(("GUEST",), "derived", "code")}, after(0), after(0)).text()
    await conn.execute("INSERT INTO card_states (card_id, n, fields, digest, at) SELECT id, 1, %s::jsonb, 'x', %s "
                       "FROM card_keys WHERE ref <> 'zz-last:1'", (says, after(0)))
    full = await pg.keys(REALM, DOCUMENT, may_read=anybody)
    assert (len(full.items), full.truncated, full.items[-1].ref) == (KEY_ROWS, True, "doc-x:9999")
    found = await find(pg, "crew handbook")
    assert (given(found), found.verdict, found.truncated) == ([f"doc-x:{KEY_ROWS}"], "cut", True)
    for scope, ref in ((OWNER, "zz-last:1"), ("north-ferry/old", f"doc-x:{KEY_ROWS}")):         # each one is whole
        found = await find(pg, "crew handbook", scope=scope)
        assert (given(found), found.verdict, found.truncated) == ([ref], "one", False)


async def test_to_move_a_card_that_is_not_there_leaves_no_row(pg, conn):
    assert await pg.rename(REALM, key("doc-a:1"), key("doc-a:2")) is False and await _rows(conn) == [0, 0, 0]
    await write(pg, version(2, "doc-a", previous=None))
    assert await pg.rename(REALM, key("doc-a:1"), key("doc-a:2")) is False and await _rows(conn) == [1, 0, 1]
    assert await pg.rename(REALM, key("doc-a:2"), key("doc-a:3")) is True and await _rows(conn) == [1, 0, 1]


async def test_cards_that_move_while_others_write_and_erase_leave_no_deadlock_no_orphan_and_no_gap(pg, conn):
    async def worker(seed: int) -> None:
        for turn in range(10):
            one, other = (key(f"doc-a:{(seed * n + turn) % 6 + 1}") for n in (1, 5))
            await pg.put(REALM, one, guessed(summary=f"{seed}-{turn}"), at=after(turn), keep=["title"])
            if one != other:
                await asyncio.gather(
                    pg.rename(REALM, one, other), pg.rename(REALM, other, one),
                    pg.link(REALM, one, "replaces", other, proof="answer", proof_ref="p-2", by="sender", at=after(0)),
                    *(pg.link(REALM, source, "cites", who, proof="full_name", proof_ref="p-1", by="code", at=after(0))
                      for source in (one, other) for who in (KIM, LEE)))
            if turn % 4 == 2:                               # the last turns only write, so something is left at the end
                await (pg.purge_subtree(KIM.scope) if seed % 2 else pg.remove(REALM, [other, LEE, one]))

    await asyncio.gather(*(worker(seed) for seed in range(8)))              # a deadlock raises out of here
    await _whole(conn)
    assert 1 <= len((await pg.keys(REALM, DOCUMENT, may_read=anybody)).items) <= 6
    assert await pg.purge_subtree(REALM) >= 1 and await _rows(conn) == [0, 0, 0]


async def test_writers_of_one_card_at_once_lose_nothing_of_each_other(pg, conn):
    again = version(3, previous=None, reindex_of=2)
    for turn in range(12):
        await write(pg, version(2), said=guessed(document_type="timetable"))
        await asyncio.gather(
            write(pg, again), write(pg, version(3, previous=None), said=guessed(summary=f"Turn {turn}.")),
            write(pg, version(3, previous=None), said=guessed(aliases=[f"times {turn}"]),
                  cites=[Cited(KIM, "kb:doc-a.3.0")]),
            write(pg, again), write(pg, version(4, previous=3)))
        assert await fields_of(pg, "doc-a:3") == {
            "title": "Summer timetable", "media_type": "text/markdown", "profiles": ("GUEST",),
            "sent_at": after(2).isoformat(), "in_use_at": after(2.5).isoformat(), "document_type": "timetable",
            "summary": f"Turn {turn}.", "aliases": (f"times {turn}",)}
        there = await all_of_it(pg)
        assert set(there) == {"doc-a:3", "doc-a:4"}
        assert [link[:3] for link in there["doc-a:3"][1]] == [
            ("back", "cites", "p-17"), ("back", "replaces", "doc-a:1"), ("forward", "replaces", "doc-a:4")]
        await _whole(conn)
        assert await pg.purge_subtree(REALM) == 4                            # two versions, the first one and a person


async def test_who_is_erased_while_the_card_is_written_is_not_there_at_the_end(pg, conn):
    """The erasure starts together with the n-th step of the writing, and from there on neither waits for the other."""
    document = key("doc-a:1").scope
    for who, n in product((document, KIM.scope), range(1, 13)):
        gone: "set[str]" = set()
        started: "list[asyncio.Task[None]]" = []

        async def erase(who=who, gone=gone) -> None:
            gone.add(who)                                                    # the mark first, and then the purge
            await pg.purge_subtree(who)

        async def start(started=started, erase=erase) -> None:
            started.append(asyncio.create_task(erase()))
        steps = Steps({n: start})

        async def erased(one: CardKey, steps=steps, gone=gone) -> bool:
            await steps()
            return one.scope in gone
        await write(pg, version(1), cites=[Cited(KIM, "kb:doc-a.1.0")])
        await write(Watched(pg, steps), version(2, reindex_of=1, previous=None), erased=erased,
                    said=guessed(summary="At nine."), cites=[Cited(KIM, "kb:doc-a.2.0"), Cited(LEE, "kb:doc-a.2.1")])
        if not started:                                                      # the writing had fewer steps than that
            await start()
        await asyncio.gather(*started)
        assert await pg.purge_subtree(who) == 0, (who, n)
        left = given(await pg.linked(REALM, [LEE], may_read=anybody))
        assert left == ([] if who == document else ["doc-a:2"]), (who, n)
        await _whole(conn)
        await pg.purge_subtree(REALM)
