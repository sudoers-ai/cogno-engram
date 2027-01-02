"""Shared helpers for the tests of the card of a document. Every company, person and document is invented.

Not a test module (no ``test_`` prefix), like ``cards_support.py``: the modules that use a database expose their
own module-level ``DSN``, which is what the collection guard in ``conftest.py`` inspects.
"""

from __future__ import annotations

from cogno_engram import document_cards
from cogno_engram.cards import CardField, CardKey, Erased
from cogno_engram.document_cards import DOCUMENT, PERSON, DocumentVersion

from cards_support import after, anybody

REALM, OWNER = "north-ferry", "north-ferry/kb"
KIM, LEE = (CardKey(f"{REALM}/{who}", PERSON, who) for who in ("p-17", "p-18"))


def version(number: int = 1, document: str = "doc-a", **how) -> DocumentVersion:
    """One version of a document of the ferry company: sent in the morning, in use half a day later, for guests."""
    return DocumentVersion(**{
        "owner": OWNER, "document": document, "number": number, "title": "Summer timetable",
        "media_type": "text/markdown", "profiles": ("GUEST",), "sent_at": after(number),
        "in_use_at": after(number + .5), "previous": number - 1 or None, **how})


def key(ref: str) -> CardKey:
    """``doc-a:2`` as the key it is."""
    document, _, number = ref.partition(":")
    return document_cards.version_key(OWNER, document, int(number))


def guessed(**values) -> "dict[str, CardField]":
    return {name: CardField(value, "predicted", "model") for name, value in values.items()}


async def nobody(_: CardKey) -> bool:
    """Nobody was erased."""
    return False


async def write(store, one: DocumentVersion, *, realm: str = REALM, erased: Erased = nobody,
                **how) -> "int | None":
    return await document_cards.write(store, realm, one, erased=erased, **how)


async def find(store, question, *, realm: str = REALM, may_read=anybody, profile="GUEST",
               **how) -> document_cards.FoundDocuments:
    return await document_cards.find(store, realm, question, may_read=may_read, profile=profile, **how)


def given(found) -> "list[str]":
    return [one.card.key.ref for one in found.items]


async def fields_of(store, ref: str) -> "dict[str, object]":
    """What the card of a version says in its last state, or nothing."""
    last = (await store.history(REALM, key(ref), may_read=anybody, limit=1)).items
    return {name: one.value for name, one in last[0].fields.items()} if last else {}


async def all_of_it(store, realm: str = REALM) -> "dict[str, tuple]":
    """Every document card of the realm: its states but for the moment each was written, and each of its links."""
    told = {}
    for one in (await store.keys(realm, DOCUMENT, may_read=anybody)).items:
        states = (await store.history(realm, one, may_read=anybody, limit=100)).items
        links = (await store.linked(realm, [one], may_read=anybody, limit=100)).items
        told[one.ref] = ([(state.n, state.at, state.text()) for state in states],
                         sorted((link.direction, link.relation, link.card.key.ref, link.proof, link.proof_ref, link.by,
                                 link.at) for link in links))
    return told


class Watched:
    """A card store that says each call before it makes it. So a test may do something at ANY point of a writing."""

    def __init__(self, store, step) -> None:
        self.store, self.vocabulary, self.step = store, store.vocabulary, step

    def __getattr__(self, name):
        real = getattr(self.store, name)

        async def call(*args, **how):
            await self.step()
            return await real(*args, **how)
        return call


class Steps:
    """Runs ``what[n]`` right before the ``n``-th thing that a writing does: a question or a write."""

    def __init__(self, what=None) -> None:
        self.what, self.done = what or {}, 0

    async def __call__(self) -> None:
        self.done += 1
        if self.done in self.what:
            await self.what[self.done]()
