"""Shared helpers for the tests of the old versions of a document: invented data only.

Not a test module (no ``test_`` prefix), like ``documents_support.py``. Each text that is published has ONE
word of its own (:data:`WORDS`): in its passages, in its headings and in its file. So whatever an answer
carries says by itself which version it came from.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import fields, is_dataclass
from datetime import datetime

from cogno_engram.adapters.in_memory import InMemoryDocumentStore
from cogno_engram.documents import COMMIT_READY, MEDIA_MARKDOWN, KbChunk

from documents_support import EMB_DIM, KB_TABLES, MODEL_A, MODEL_B, vec

#: As many as a vector is wide: each word has an axis to itself.
WORDS = ("copper", "willow", "saffron", "marble", "juniper", "velvet", "walnut", "indigo")


def file_of(word: str) -> bytes:
    """What was sent. One sentence of it is in no passage: what a publication leaves out is in the file."""
    return f"# Notice\n\nThe word is {word}.\n\nOnly the file says {word}-aside.\n".encode()


def digest(word: str) -> str:
    return hashlib.sha256(file_of(word)).hexdigest()


def passages_of(word: str, count: int = 2) -> "list[KbChunk]":
    """Two headings of one level at least: the outline of a document needs two."""
    own_axis = vec(*(float(word == other) for other in WORDS))
    return [KbChunk(ordinal=n, content=f"Notice › {word} part {n}\n\nThe word is {word}.",
                    heading_path=("Notice", f"{word} part {n}"), embedding=own_axis) for n in range(count)]


async def begin(store, owner: str, doc_id: str, word: str, model: str = MODEL_A):
    data = file_of(word)
    return await store.begin_version(owner, doc_id, sha256=digest(word), embed_model=model,
                                     size_bytes=len(data), original=data)


async def attempt(store, owner: str, doc_id: str, word: str, *, count: int = 2) -> int:
    """A version begun and staged, and not in use yet: its number."""
    v = await begin(store, owner, doc_id, word)
    assert await store.add_chunks(owner, doc_id, v.version, passages_of(word, count))
    return v.version


async def publish(store, owner: str, doc_id: str, *words: str, count: int = 2) -> None:
    """Each word as the next version in use."""
    for word in words:
        number = await attempt(store, owner, doc_id, word, count=count)
        assert await store.commit_version(owner, doc_id, number, pages=0) == COMMIT_READY


async def notice(store, owner: str, *words: str, profiles=("GUEST",), count: int = 2) -> str:
    """A document with one version for each word, the last one in use: its id."""
    doc = await store.create_document(owner, title="Notice", profiles=list(profiles),
                                      media_type=MEDIA_MARKDOWN)
    await publish(store, owner, doc.id, *words, count=count)
    return doc.id


def told(store, keep: int):
    """The same rows, behind a store that was told to keep another number of old versions."""
    other = copy.copy(store)
    other.keep_old_versions = keep
    return other


async def text(store, owner: str, doc_id: str, number: int, *, profile: str = "GUEST") -> "str | None":
    """The passages ``read_version`` gives, as one line, or its ``None``."""
    found = await store.read_version(owner, doc_id, number, profile=profile)
    return None if found is None else " ".join(c.text for c in found.chunks)


async def chain(store, owner: str, doc_id: str) -> "list[int]":
    """The version in use and the ones kept behind it, as a caller finds them: by following ``previous``."""
    in_use = (await store.read_served(owner, doc_id, profile="GUEST")).version
    found, number = [], in_use
    while number is not None and len(found) < 20:           # BOUNDED: a chain that goes in a ring has an end
        one = await store.read_version(owner, doc_id, number, profile="GUEST")
        assert (one.version, one.in_use) == (number, number == in_use)
        found.append(number)
        number = one.previous
    return found


async def stones(store, owner: str) -> "list[tuple]":
    return [(stone.kind, stone.versions) for stone in await store.tombstones(owner)]


async def rows(store, doc_id: "str | None" = None) -> "dict[str, int]":
    """The rows of each table, of one document or of all: what an erasure brings to zero. Stones stay out."""
    if isinstance(store, InMemoryDocumentStore):
        held = {"kb_documents": [(one, 0) for one in store._docs], "kb_versions": list(store._versions),
                "kb_chunks": [key for key, some in store._chunks.items() for _ in some],
                "kb_originals": list(store._originals), "kb_drafts": list(store._drafts)}
        return {table: sum(doc_id in (None, one) for one, _ in keys) for table, keys in held.items()}
    counted = {}
    async with store._conn() as conn:
        for table in sorted(set(KB_TABLES) - {"kb_tombstones"}):
            where = f" WHERE {'id' if table == 'kb_documents' else 'document_id'} = %s" if doc_id else ""
            cur = await conn.execute(f"SELECT count(*) AS n FROM {table}{where}", (doc_id,) if doc_id else ())
            counted[table] = (await cur.fetchone())["n"]
    return counted


def full(versions: int) -> "dict[str, int]":
    """The rows of one document with so many versions, each of them whole: two passages and a file."""
    return {"kb_documents": 1, "kb_versions": versions, "kb_chunks": 2 * versions, "kb_originals": versions,
            "kb_drafts": 0}


NOTHING = dict.fromkeys(full(0), 0)


async def _of(owner: str, listing) -> list:
    return [doc for doc in await listing if doc.owner_key == owner]


#: Every read that was there before, by the name of its method, about one document. ``n`` is the number that
#: the ones that take one are asked for. ``stale_documents`` answers for every owner at once: here, for one.
READS = {
    "get_document": lambda s, o, d, n: s.get_document(o, d),
    "list_documents": lambda s, o, d, n: s.list_documents(o),
    "get_version": lambda s, o, d, n: s.get_version(o, d, n),
    "get_original": lambda s, o, d, n: s.get_original(o, d),
    "get_original:number": lambda s, o, d, n: s.get_original(o, d, version=n),
    "version_text": lambda s, o, d, n: s.version_text(o, d),
    "version_text:number": lambda s, o, d, n: s.version_text(o, d, version=n),
    "pending_drafts": lambda s, o, d, n: s.pending_drafts(o),
    "readable_documents": lambda s, o, d, n: s.readable_documents(o, profile="GUEST"),
    "read_served": lambda s, o, d, n: s.read_served(o, d, profile="GUEST"),
    "search:words": lambda s, o, d, n: s.search(o, profile="GUEST", text=" ".join(WORDS), limit=100),
    "search:vector": lambda s, o, d, n: s.search(o, profile="GUEST", text="", vector=[1.0] * EMB_DIM,
                                                 embed_model=MODEL_A, limit=100),
    "stale_documents": lambda s, o, d, n: _of(o, s.stale_documents(embed_model=MODEL_B, limit=1000)),
}


def plain(value, names: "dict[str, str]"):
    """``value`` with each id by its name in ``names`` and each moment as «when»: so two stores compare."""
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name), names) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [plain(one, names) for one in value]
    if isinstance(value, str):
        for real, name in names.items():
            value = value.replace(real, name)
    return "when" if isinstance(value, datetime) else value
