"""Shared helpers for the card-store tests. Every company, person and notice is invented.

Not a test module (no ``test_`` prefix): the modules that use a database expose their own module-level ``DSN``,
which is what the collection guard in ``conftest.py`` inspects before any of them may DROP a table.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from cogno_engram.adapters.in_memory import InMemoryCardStore
from cogno_engram.cards import CardField, CardKey, CardRelation, CardVocabulary

CARD_TABLES = ("card_states", "card_links", "card_keys")
REALM, BOARD, ANA = "north-ferry", "north-ferry/board", "north-ferry/ana-example"
MORNING = datetime(2031, 3, 1, 9, 30, tzinfo=timezone.utc)

#: A ferry company: its notices, its people, what they said and what they asked for.
FERRY = CardVocabulary(
    fields={"notice": ("title", "until", "tags"), "person": ("role",), "fact": ("says",),
            "message": ("channel",), "request": ("state", "waits_for")},
    relations=(CardRelation("replaces", ("notice",), ("notice",), ("new_version", "answer")),
               CardRelation("names", ("notice",), ("person",), ("role_line",)),
               CardRelation("said_in", ("fact",), ("message",), ("message_id",)),
               CardRelation("answers", ("message",), ("request",), ("receipt",))),
    authors=("clerk", "importer", "reader"), guesses=("reader",))

#: A pottery studio, which has no word in common with the ferry company.
STUDIO = CardVocabulary(
    fields={"firing": ("cone",), "glaze": ("recipe",)},
    relations=(CardRelation("fired_with", ("firing",), ("glaze",), ("kiln_log",)),), authors=("potter",))


def after(days: float) -> datetime:
    return MORNING + timedelta(days=days)


def key(ref, kind="notice", scope: str = BOARD) -> CardKey:
    return CardKey(scope, kind, ref)


def stated(by: str = "clerk", **values) -> "dict[str, CardField]":
    return {name: CardField(value, "stated", by) for name, value in values.items()}


def anybody(_: CardKey) -> bool:
    return True


async def tie(store, source: CardKey, relation: str, target: CardKey, day: float = 0, *, realm: str = REALM,
              **other) -> bool:
    """One link, with the first proof of its relation unless the test gives another."""
    proofs = {one.name: one.proofs[0] for one in store.vocabulary.relations}
    return await store.link(realm, source, relation, target, **{
        "proof": proofs.get(relation), "proof_ref": "receipt-7", "by": store.vocabulary.authors[0],
        "at": after(day), **other})


def refs(found) -> "list[str]":
    """The refs of what a read gave, in its order: of cards, or of the card at the far end of each link."""
    return [getattr(one, "card", one).key.ref for one in found.items]


async def fresh_postgres(dsn: str, vocabulary: CardVocabulary = FERRY):
    """A ``PostgresCardStore`` over freshly created ``card_*`` tables, or a SKIP."""
    psycopg = pytest.importorskip("psycopg")
    if not dsn:
        pytest.skip("no test Postgres answers — the in-memory leg ran")
    from cogno_engram.adapters.postgres import PostgresCardStore, ensure_cards_schema
    try:
        conn = await psycopg.AsyncConnection.connect(dsn, autocommit=True, connect_timeout=3)
    except Exception as exc:                            # noqa: BLE001
        pytest.skip(f"test Postgres unreachable: {type(exc).__name__}")
    for table in CARD_TABLES:
        await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    await ensure_cards_schema(conn)
    await conn.close()
    return PostgresCardStore(vocabulary, dsn=dsn)


async def fresh(kind: str, dsn: str, vocabulary: CardVocabulary = FERRY):
    return InMemoryCardStore(vocabulary) if kind == "memory" else await fresh_postgres(dsn, vocabulary)
