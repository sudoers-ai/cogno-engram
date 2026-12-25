"""``delete_memories(limit=...)``: at most that many of the rows that match, the oldest first.

The Postgres half here is the STATEMENT, read off a double; what only a database proves is in
``test_retention_postgres.py``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram import InMemoryStore, MemoryRecord
from cogno_engram.adapters.postgres import PostgresStore
from cogno_engram.maintenance import prune_memories

A, B = "acme/u1", "acme/u2"
NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)
CUT = NOW - timedelta(days=120)


async def _store() -> InMemoryStore:
    """In each scope four old guesses, «0» the oldest, saved newest first; an old fact; a new guess."""
    store = InMemoryStore()
    for scope in (A, B):
        for i in (3, 2, 1, 0):
            await store.save_memory(MemoryRecord(scope, "fact", str(i), confidence=0.4,
                                                 created_at=CUT - timedelta(days=10 - i)))
        await store.save_memory(MemoryRecord(scope, "fact", "old fact", confidence=1.0,
                                             created_at=CUT - timedelta(days=99)))
        await store.save_memory(MemoryRecord(scope, "fact", "new", confidence=0.4, created_at=NOW))
    return store


async def _left(store, scope=A) -> "list[str]":
    return sorted(m.content for m in await store.load_memories(scope, limit=50))


async def test_the_oldest_that_match_go_first_and_calling_again_goes_on():
    store = await _store()
    for gone, left in ((3, ["3"]), (1, []), (0, [])):
        assert await prune_memories(store, A, older_than=timedelta(days=120), max_confidence=0.75,
                                    now=NOW, limit=3) == gone
        assert await _left(store) == [*left, "new", "old fact"]
    assert len(await _left(store, B)) == 6


async def test_counting_under_a_limit_answers_what_would_go_and_touches_nothing():
    store = await _store()
    counted = [await store.delete_memories(A, older_than=CUT, max_confidence=0.75, dry_run=True, limit=n)
               for n in (0, 3, 4, 99, None)]
    assert counted == [0, 3, 4, 4, 4]
    assert await store.delete_memories(A, limit=0) == 0
    assert len(await _left(store)) == 6


async def test_a_limit_with_no_other_filter_still_starts_from_the_oldest():
    store = await _store()
    assert await store.delete_memories(A, limit=2) == 2
    assert await _left(store) == ["1", "2", "3", "new"]


# ── the statement ────────────────────────────────────────────────────────────────────────

def _postgres():
    ran = []

    class Cursor:
        rowcount = 2

        async def fetchone(self):
            return {"count": 2}

    class Conn:
        async def execute(self, sql, params=None):
            assert sql.count("%s") == len(params)
            ran.append((sql, list(params)))
            return Cursor()

    @asynccontextmanager
    async def lend():
        yield Conn()
    store = PostgresStore(dsn="postgresql://nowhere.invalid/none")
    store._conn = lend
    return store, ran


WHERE = "scope = %s AND created_at < %s AND category = %s AND confidence <= %s"
ASKED = {"older_than": CUT, "category": "fact", "max_confidence": 0.75}
PARAMS = [A, CUT, "fact", 0.75]


@pytest.mark.parametrize("dry, head", [(True, "SELECT count(*) FROM memories"),
                                       (False, "DELETE FROM memories")])
async def test_without_a_limit_the_statement_is_the_one_it_always_was(dry, head):
    store, ran = _postgres()
    assert await store.delete_memories(A, dry_run=dry, **ASKED) == 2
    assert await store.delete_memories(A, dry_run=dry) == 2
    assert ran == [(f"{head} WHERE {WHERE}", PARAMS), (f"{head} WHERE scope = %s", [A])]


async def test_with_a_limit_the_predicate_chooses_the_rows_and_judges_them_again():
    store, ran = _postgres()
    await store.delete_memories(A, limit=3, **ASKED)
    await store.delete_memories(A, limit=3, dry_run=True, **ASKED)
    assert ran == [
        (f"DELETE FROM memories WHERE {WHERE} AND id IN "
         f"(SELECT id FROM memories WHERE {WHERE} ORDER BY created_at, id LIMIT %s)",
         [*PARAMS, *PARAMS, 3]),
        (f"SELECT count(*) FROM (SELECT 1 FROM memories WHERE {WHERE} LIMIT %s) AS oldest",
         [*PARAMS, 3])]


async def test_a_negative_limit_is_refused_and_never_means_all_but_some():
    store, ran = _postgres()
    held = await _store()
    for each in (store, held):
        with pytest.raises(ValueError, match="limit"):
            await each.delete_memories(A, limit=-1)
    assert not ran and len(await _left(held)) == 6
