"""Shared helpers for the card-store tests. Every company, person and notice is invented."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from cogno_engram.cards import CardField, CardKey, CardRelation, CardVocabulary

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
