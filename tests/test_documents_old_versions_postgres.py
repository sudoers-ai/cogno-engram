"""The old versions of a document in Postgres: what an in-memory double cannot show.

Gated like every DSN suite here (``tests/conftest.py``): a disposable database, and a skip when nothing
answers. These tests DROP the ``kb_*`` tables.

* the option changes no table: it works over the ones that were there, and none of them is written again;
* publications at once leave one version in use and, behind it, only what was in use before;
* an erasure among publications leaves nothing behind;
* the same file sent twice at once is one version, and a re-index at the same time as an upload leaves no copy;
* old versions taken out among publications take with them nothing but old versions;
* so does the command that the guide gives for the whole database;
* whoever reads an old version while others publish gets one version whole, or ``None``, never a mixture;
* ``read_version`` does not open the table of the files;
* it sends the same statements however many versions are kept and however many passages they have.

Every name and every text is invented.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from cogno_engram.documents import COMMIT_READY, COMMIT_SUPERSEDED
from cogno_engram.ingest import documents_probe, reindex

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from documents_support import EMB_DIM, KB_TABLES, MODEL_A, MODEL_B, StubEmbedder, fresh_postgres
from old_versions_support import (NOTHING, WORDS, attempt, begin, chain, full, notice, passages_of, publish,
                                  rows, stones, text, told)

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server

ANA = "acme/ana-example"


@pytest.fixture
async def off():
    return await fresh_postgres(DSN)


@pytest.fixture
async def conn(off):
    psycopg = pytest.importorskip("psycopg")
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3) as conn:
        yield conn


async def _all(conn, sql: str, *params) -> "list[tuple]":
    return await (await conn.execute(sql, params)).fetchall()


async def _shape(conn) -> "list[list[tuple]]":
    """The columns of the tables, their indexes, and the file each table is in, which a rewrite changes."""
    tables = list(KB_TABLES)
    return [await _all(conn, "SELECT table_name, column_name, data_type, is_nullable, column_default "
                             "FROM information_schema.columns WHERE table_schema = current_schema() "
                             "AND table_name = ANY(%s) ORDER BY table_name, ordinal_position", tables),
            await _all(conn, "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
                             "AND tablename = ANY(%s) ORDER BY indexdef", tables),
            await _all(conn, "SELECT relname, relfilenode FROM pg_class WHERE relkind = 'r' "
                             "AND relnamespace = current_schema()::regnamespace AND relname = ANY(%s) "
                             "ORDER BY relname", tables)]


async def _sends(store, doc_id: str, word: str) -> "tuple[int | None, str]":
    """One whole upload, as it goes when others are uploading too: its number, and how it ended."""
    v = await begin(store, ANA, doc_id, word)
    if v is None:
        return None, "deleted"                                # erased before this one began
    await store.add_chunks(ANA, doc_id, v.version, passages_of(word))
    return v.version, await store.commit_version(ANA, doc_id, v.version, pages=0)


async def test_it_works_over_the_tables_that_were_there_and_changes_none_of_them(off, conn):
    from cogno_engram.adapters.postgres import ensure_documents_schema
    d = await notice(off, ANA, "copper", "willow")          # with the option off
    before = await _shape(conn)
    assert len(before[0]) >= 35 and len(before[2]) == len(KB_TABLES)          # CONTROL
    on = told(off, 2)
    await ensure_documents_schema(conn, embedding_dim=EMB_DIM)
    await publish(on, ANA, d, "saffron", "marble", "juniper")
    assert await chain(on, ANA, d) == [5, 4, 3] and await rows(on, d) == full(3)
    await documents_probe(on, embed_model=MODEL_A)
    assert await _shape(conn) == before


async def test_publications_at_once_leave_behind_only_what_was_in_use(off):
    on, in_use = told(off, 3), "copper"
    d = await notice(on, ANA, in_use)
    for _ in range(6):
        was = await chain(on, ANA, d)
        words = [word for word in WORDS if word != in_use]
        ended = await asyncio.gather(*(_sends(on, d, word) for word in words))
        assert {outcome for _, outcome in ended} <= {COMMIT_READY, COMMIT_SUPERSEDED}
        served = sorted((number for number, outcome in ended if outcome == COMMIT_READY), reverse=True)
        in_use = next(word for word, (number, _) in zip(words, ended) if number == served[0])
        assert await chain(on, ANA, d) == [*served, *was][:4] and in_use in await text(on, ANA, d, served[0])
        assert await rows(on, d) == full(min(len(served) + len(was), 4))
    named = [number for _, versions in await stones(on, ANA) for number in versions]
    assert sorted([*named, *await chain(on, ANA, d)]) == list(range(1, 44))         # 1 + 6 times 7, each once


async def test_an_erasure_among_publications_leaves_nothing_behind(off):
    on = told(off, 2)
    for turn in range(10):
        d = await notice(on, ANA, "copper", "willow")
        erase = on.delete_document(ANA, d) if turn % 2 else on.purge_owner_subtree("acme")
        *ended, erased = await asyncio.gather(*(_sends(on, d, word) for word in WORDS[2:6]), erase)
        assert erased == 1 and await rows(on) == NOTHING, ended


async def test_the_same_file_sent_twice_at_once_is_one_version(off):
    on, in_use = told(off, 20), "copper"
    d = await notice(on, ANA, in_use)
    for turn, word in enumerate(WORDS[1:], start=2):
        assert set(await asyncio.gather(*(_sends(on, d, word) for _ in range(3)))) == {(turn, COMMIT_READY)}
        assert await chain(on, ANA, d) == list(range(turn, 0, -1)) and await rows(on, d) == full(turn)
    assert await stones(on, ANA) == []


async def test_a_re_index_at_the_same_time_as_an_upload_leaves_no_copy(off):
    """Which of the two ends in use depends on who began last, and a re-index that had read the file before
    the other one was published takes its place. In no order is a version right behind one of its own file."""
    on = told(off, 20)
    for _ in range(12):
        d = await notice(on, ANA, "copper", "willow")
        ended = await asyncio.gather(_sends(on, d, "saffron"),
                                     reindex(on, ANA, d, embedder=StubEmbedder(), embed_model=MODEL_B))
        numbers = await chain(on, ANA, d)
        texts = [await text(on, ANA, d, number) for number in numbers]
        files = [next(word for word in WORDS if word in one) for one in texts]
        assert files in (["saffron", "willow", "copper"], ["willow", "copper"],
                         ["willow", "saffron", "willow", "copper"]), (numbers, ended)
        held = await rows(on, d)
        assert [held[table] for table in ("kb_versions", "kb_originals", "kb_drafts")] == [len(numbers)] * 2 + [0]


async def test_old_ones_taken_out_among_publications_take_nothing_else(off):
    on, in_use, asked = told(off, 3), "willow", 0
    d = await notice(on, ANA, "copper", in_use)
    for _ in range(10):
        words = [word for word in WORDS if word != in_use][:4]
        *ended, one, two = await asyncio.gather(*(_sends(on, d, word) for word in words),
                                                on.delete_old_versions(ANA, d, actor="clerk"),
                                                on.delete_old_versions(ANA, d, actor="clerk"))
        last = max(number for number, outcome in ended if outcome == COMMIT_READY)
        in_use, asked = next(word for word, (number, _) in zip(words, ended) if number == last), asked + one + two
        numbers = await chain(on, ANA, d)
        assert numbers[0] == last and in_use in await text(on, ANA, d, last)
        assert await rows(on, d) == full(len(numbers))
    left = await on.tombstones(ANA)
    gone = [number for stone in left for number in stone.versions]
    assert sorted([*gone, *await chain(on, ANA, d)]) == list(range(1, 43))          # 2 + 10 times 4, each once
    assert sum(len(stone.versions) for stone in left if stone.actor == "clerk") == asked > 0


async def test_so_does_the_command_of_the_guide_for_every_document(off, conn):
    """What it gives for the day when the library goes back to one that does not know the option."""
    page = (Path(__file__).resolve().parents[1] / "docs" / "HOST_INTEGRATION.md").read_text(encoding="utf-8")
    [command] = re.findall(r"`(DELETE FROM kb_versions [^`]*)`", page)
    on, bruno = told(off, 5), "acme-2/bruno-example"
    d, other, new = await notice(on, ANA, *WORDS[:3]), await notice(on, bruno, *WORDS[3:5]), await notice(on, ANA)
    begun = await attempt(on, ANA, d, "velvet")
    await attempt(on, ANA, new, "walnut")                              # its first one: nothing is in use yet
    assert (await rows(on, d), await rows(on, other)) == (full(4), full(2))          # CONTROL
    assert (await conn.execute(command)).rowcount == 3
    assert (await chain(on, ANA, d), await chain(on, bruno, other)) == ([3], [2])
    assert [await rows(on, one) for one in (d, other, new)] == [full(2), full(1), full(1)]
    assert await on.commit_version(ANA, d, begun, pages=0) == COMMIT_READY           # what was on its way goes on


async def test_a_reader_gets_one_version_whole_while_others_publish(off):
    on, done, seen = told(off, 1), asyncio.Event(), set()
    d = await notice(on, ANA, "copper", "willow", count=40)

    async def writer() -> None:
        for turn in range(12):
            await publish(on, ANA, d, WORDS[turn % 8], count=40)
        done.set()

    async def reader() -> None:
        while not done.is_set():
            in_use = (await on.read_served(ANA, d, profile="GUEST")).version
            for number in (in_use, in_use - 1, in_use - 2):
                found = await on.read_version(ANA, d, number, profile="GUEST")
                if found is not None:
                    words = {word for c in found.chunks for word in WORDS if word in c.text}
                    assert (found.version, len(found.chunks), len(words)) == (number, 40, 1)
                    seen.add(number)

    await asyncio.gather(reader(), writer())
    assert len(seen) > 2          # CONTROL: it read while they published
    assert await chain(on, ANA, d) == [14, 13]


async def test_it_does_not_open_the_table_of_the_files(off, conn):
    on = told(off, 2)
    d = await notice(on, ANA, "copper", "willow")
    await conn.execute("DROP TABLE kb_originals CASCADE")
    assert "copper" in await text(on, ANA, d, 1) and await chain(on, ANA, d) == [2, 1]
    with pytest.raises(Exception, match="kb_originals"):          # CONTROL: who does open it cannot answer
        await on.get_original(ANA, d)


async def test_it_sends_the_same_statements_however_much_is_kept(off, conn, monkeypatch):
    on, sent, real = told(off, 100), [], type(conn).execute
    few = await notice(on, ANA, "copper", "willow")
    many = await notice(on, ANA, *WORDS, *WORDS, count=60)

    async def counted(self, query, *args, **kwargs):
        sent.append(query)
        return await real(self, query, *args, **kwargs)
    monkeypatch.setattr(type(conn), "execute", counted)
    asked = []
    for store, d, number in ((on, few, 1), (on, many, 1), (on, many, 15), (off, few, 2)):
        sent.clear()
        assert await store.read_version(ANA, d, number, profile="GUEST") is not None
        asked.append(list(sent))
    assert asked[0] == asked[1] == asked[2] and len(asked[0]) <= 4
    assert len(asked[3]) == len(asked[0]) - 1          # one that keeps none does not ask which ones stay
