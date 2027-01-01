"""``cogno_engram.recall`` over a real Postgres, and the in-memory store beside it: the same lines out of
both, and a neighbour never read.

Gated like ``test_memory_any_term_postgres.py``: it DROPs and recreates the tables, so the database
name must contain "test" (see ``conftest.py``).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram import recall                                                # noqa: E402
from cogno_engram.adapters.in_memory import InMemoryStore                      # noqa: E402
from cogno_engram.adapters.postgres import PostgresStore, ensure_schema        # noqa: E402
from cogno_engram.types import MemoryRecord, RetrievalQuery                    # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server
SCOPE, NEIGHBOUR = "acme/p", "acme/q"


def _vec(*head):
    return [*head, *([0.0] * (8 - len(head)))]


def _row(category, content, vector, month, day, scope=SCOPE):
    return MemoryRecord(scope, category, content, embedding=vector,
                        created_at=datetime(2026, month, day, 23, 30, tzinfo=timezone.utc))


#: The nearest to the question first. A later row of the same goal, and of the same sentence, is further.
ROWS = [
    _row("private", "The copper lute is a gift for Bea", _vec(1.0), 3, 20),
    _row("goal", "Started goal: tune the copper lute", _vec(1.0, 0.1), 1, 10),
    _row("fact", "Keeps a copper lute", _vec(1.0, 0.2), 1, 20),
    _row("preference", "Interested in domain: copper", _vec(1.0, 0.3), 3, 21),
    _row("goal", "Completed goal: tune the copper lute", _vec(1.0, 0.5), 2, 14),
    _row("preference", "keeps a copper lute.", _vec(1.0, 1.0), 3, 9),
    _row("fact", "Plays the lute at night", _vec(1.0, 2.0), 2, 2),
    _row("fact", "Paints the veranda", _vec(0.0, 1.0), 3, 22),
    _row("fact", "Hides a copper lute", _vec(1.0), 3, 23, NEIGHBOUR),
]
GOAL, LUTE = "Completed goal: tune the copper lute [2026-02-14]", "keeps a copper lute. [2026-03-09]"
NIGHT, VERANDA = "Plays the lute at night [2026-02-02]", "Paints the veranda [2026-03-22]"


@pytest.fixture
async def stores():
    """The two stores with the same rows and the option off: it is the question that asks for any word."""
    if not DSN:
        pytest.skip("set ENGRAM_TEST_DSN to run")
    postgres, memory = PostgresStore(dsn=DSN), InMemoryStore()
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    for table in ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns",
                  "sessions"):
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_schema(conn, embedding_dim=8)
    for row in ROWS:
        await memory.save_memory(replace(row))
        await postgres.save_memory(row)               # which stamps it with the server's now()
        done = await conn.execute("UPDATE memories SET created_at = %s WHERE scope = %s AND content = %s",
                                  (row.created_at, row.scope, row.content))
        assert done.rowcount == 1
    await conn.close()
    return postgres, memory


async def _given(store, query, *, scope=SCOPE, tz=timezone.utc, **options):
    found = await recall.recall(store, scope, query, keep=lambda m: m.category != "private", **options)
    assert {m.scope for m in found} == {scope}
    return recall.lines(found, tz=tz)


@pytest.mark.parametrize("query, expected", [
    (RetrievalQuery(text="a copper lute?"), [LUTE, GOAL, NIGHT]),
    (RetrievalQuery(text="a copper lute?", embedding=_vec(1.0)), [GOAL, LUTE, NIGHT, VERANDA]),
    (RetrievalQuery(embedding=_vec(1.0)), [GOAL, LUTE, NIGHT, VERANDA]),
    (None, [VERANDA, LUTE, GOAL, NIGHT]),
], ids=["words", "words-and-vector", "vector", "no-question"])
async def test_both_stores_give_the_same_lines(stores, query, expected):
    for store in stores:
        assert await _given(store, query) == expected
        assert await _given(store, query, limit=2) == expected[:2]


async def test_a_neighbour_is_never_read(stores):
    for store in stores:
        assert await _given(store, RetrievalQuery(text="copper lute"), scope=NEIGHBOUR) == [
            "Hides a copper lute [2026-03-23]"]


async def test_a_sentence_said_again_keeps_its_day_and_the_day_is_of_the_zone_asked_for(stores):
    for store in stores:
        await store.save_memory(MemoryRecord(SCOPE, "preference", "keeps a copper lute."))
        for hours, day in ((0, "2026-03-09"), (1, "2026-03-10")):
            assert (await _given(store, RetrievalQuery(text="copper lute"), limit=1,
                                 tz=timezone(timedelta(hours=hours)))) == [f"keeps a copper lute. [{day}]"]
