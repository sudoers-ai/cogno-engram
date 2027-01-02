"""The card store's Postgres-only guarantees: what an in-memory double cannot show.

Gated like every DSN suite here (``tests/conftest.py``): a disposable database, and a skip when nothing answers.
These tests DROP the ``card_*`` tables, and one of them the tables of the memory and of the graph too.

* the health probe EXERCISES the tables: drop ANY column of ANY of them and it fails. Which columns there are is
  asked of the database, and not written here;
* nothing but ``ensure_cards_schema`` creates them, and it may run again;
* an erasure finds its cards by an index that serves a subtree, and a walk its links by both of their ends;
* a link falls with either of its cards, and no read would tell: the one left behind points at nobody;
* writers and erasures at once never deadlock, and leave no link without its two cards;
* a walk sends one statement for each level, however many cards the level has;
* a list reads the cards that say something, and a bare key takes none of its rows;
* a link between two realms, which only somebody's own SQL can write, is not walked.
"""

from __future__ import annotations

import asyncio
from itertools import product

import pytest

from cogno_engram.schema_probe import probe_cards_schema

from cards_support import ANA, BOARD, CARD_TABLES, MORNING, REALM, anybody, fresh_postgres, key, refs, stated, tie
from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server


@pytest.fixture
async def pg():
    return await fresh_postgres(DSN)


@pytest.fixture
async def conn(pg):
    psycopg = pytest.importorskip("psycopg")
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3) as conn:
        yield conn


async def _all(conn, sql: str, *params) -> "list[tuple]":
    return await (await conn.execute(sql, params)).fetchall()


async def _rows(conn) -> "list[int]":
    return [(await _all(conn, f"SELECT count(*) FROM {table}"))[0][0] for table in CARD_TABLES]


async def test_the_probe_passes_on_fresh_tables_and_fails_without_any_column(pg, conn):
    columns = await _all(conn, "SELECT table_name, column_name FROM information_schema.columns "
                               "WHERE table_schema = current_schema() AND table_name = ANY(%s)", list(CARD_TABLES))
    assert {table for table, _ in columns} == set(CARD_TABLES) and len(columns) == 20, columns
    assert (await probe_cards_schema(pg)).status == "ok" and await _rows(conn) == [0, 0, 0]          # CONTROL
    unnoticed = []
    for table, column in columns:
        await fresh_postgres(DSN)
        await conn.execute(f"ALTER TABLE {table} DROP COLUMN {column} CASCADE")
        verdict = await probe_cards_schema(pg)
        if (verdict.status, verdict.public) != ("stale", "cards: unmigrated"):
            unnoticed.append((table, column, verdict))
    assert not unnoticed


async def test_only_its_own_function_creates_the_tables_and_it_may_run_again(pg, conn):
    from cogno_engram.adapters.postgres import ensure_cards_schema, ensure_schema
    there = ("SELECT table_name FROM information_schema.tables "
             "WHERE table_schema = current_schema() AND table_name = ANY(%s)")
    for table in (*CARD_TABLES, "knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8)
    assert len(await _all(conn, there, ["memories", "knowledge_nodes"])) == 2                        # CONTROL: it ran
    assert await _all(conn, there, list(CARD_TABLES)) == []
    assert (await probe_cards_schema(pg)).status == "stale"
    for _ in range(2):
        await ensure_cards_schema(conn)
        assert await pg.put(REALM, key("times:1"), stated(title="Times"), at=MORNING) == 1
        assert (await probe_cards_schema(pg)).status == "ok" and await _rows(conn) == [1, 0, 1]


async def test_the_scope_of_a_card_and_the_far_end_of_a_link_have_an_index(pg, conn):
    indexes = [how.split(" USING ")[1] for how, in await _all(
        conn, "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND tablename = ANY(%s)",
        list(CARD_TABLES))]
    assert "btree (scope text_pattern_ops)" in indexes, indexes           # a plain one serves no LIKE, unless in "C"
    assert "btree (target_id)" in indexes, indexes


async def test_a_link_falls_with_either_of_its_cards(pg, conn):
    new, old = key("times:2"), key("times:1")
    for gone in (new, old):
        assert await tie(pg, new, "replaces", old) and await _rows(conn) == [0, 1, 2]
        assert await pg.remove(REALM, [gone]) == 1 and await _rows(conn) == [0, 0, 1]


async def test_writers_and_erasures_at_once_leave_no_deadlock_no_orphan_and_no_gap(pg, conn):
    keys = [key(f"n-{n}", scope=ANA if n % 2 else BOARD) for n in range(6)]

    async def worker(seed: int) -> None:
        for turn in range(12):
            one, other = keys[(seed + turn) % 6], keys[(seed + turn + 1 + seed % 5) % 6]
            await pg.put(REALM, one, stated(title=f"{seed}-{turn}"), at=MORNING)
            await asyncio.gather(tie(pg, one, "replaces", other), tie(pg, other, "replaces", one))
            if turn % 4 == 1:                               # the last turns only write, so there are links at the end
                await (pg.purge_subtree(ANA) if seed % 2 else pg.remove(REALM, [other, one]))

    await asyncio.gather(*(worker(seed) for seed in range(16)))             # a deadlock raises out of here
    assert await _all(conn, "SELECT l.source_id, l.target_id FROM card_links l "
                            "LEFT JOIN card_keys s ON s.id = l.source_id LEFT JOIN card_keys t ON t.id = l.target_id "
                            "WHERE s.id IS NULL OR t.id IS NULL") == []
    assert await _all(conn, "SELECT card_id FROM card_states GROUP BY card_id HAVING max(n) <> count(*)") == []
    assert await pg.put(REALM, keys[0], stated(title="after"), at=MORNING) and (await _rows(conn))[2] <= 6
    assert await pg.purge_subtree(REALM) <= 6 and await _rows(conn) == [0, 0, 0]


async def test_a_walk_sends_one_statement_for_each_level(pg, conn, monkeypatch):
    for n in range(1, 10):                                   # nine levels of two cards: n-1 and m-1, n-2 and m-2 ...
        await tie(pg, key(f"n-{n}"), "replaces", key(f"n-{n + 1}"))
        await tie(pg, key(f"n-{n}"), "replaces", key(f"m-{n + 1}"))
    sent, real = [], type(conn).execute

    async def counted(self, query, *args, **kwargs):
        sent.append(query)
        return await real(self, query, *args, **kwargs)
    monkeypatch.setattr(type(conn), "execute", counted)
    for depth in (1, 4, 9):
        sent.clear()
        found = await pg.linked(REALM, [key("n-1")], direction="back", depth=depth, may_read=anybody)
        assert [one.depth for one in found.items] == [step for step in range(1, depth + 1) for _ in range(2)]
        assert 1 <= len(sent) <= depth + 1


async def test_a_bare_key_takes_no_row_from_the_cards_that_say_something(pg, monkeypatch):
    for module in ("cards", "adapters.postgres"):
        monkeypatch.setattr(f"cogno_engram.{module}.READ_ROWS", 3)
    await pg.put(REALM, key("times:1"), stated(title="Times"), at=MORNING)
    for n in range(5):
        await tie(pg, key("times:1"), "replaces", key(f"n-{n}"))
    found = await pg.cards(REALM, "notice", may_read=anybody)
    assert (refs(found), found.truncated) == (["times:1"], False)
    for n in range(3):
        await pg.put(REALM, key(f"n-{n}"), stated(title="Times"), at=MORNING)
    assert (await pg.cards(REALM, "notice", may_read=anybody)).truncated                    # four that say something


async def test_a_link_between_two_realms_written_by_hand_is_not_walked(pg, conn):
    """Both cards live under both realms, so each realm has its own two, and the link goes from one to the other."""
    new, old = key("times:2"), key("times:1")
    for realm, one in product((REALM, BOARD), (new, old)):
        await pg.put(realm, one, stated(title=realm), at=MORNING)
    await conn.execute("INSERT INTO card_links (source_id, relation, target_id, proof, proof_ref, said_by, at) "
                       "SELECT s.id, 'replaces', t.id, 'answer', 'form-1', 'clerk', %s FROM card_keys s, card_keys t "
                       "WHERE s.realm = %s AND s.ref = %s AND t.realm = %s AND t.ref = %s",
                       (MORNING, BOARD, new.ref, REALM, old.ref))
    assert await _rows(conn) == [4, 1, 4]
    for realm, start in product((REALM, BOARD), (new, old)):
        assert (await pg.linked(realm, [start], may_read=anybody)).items == ()
