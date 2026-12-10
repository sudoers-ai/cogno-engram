"""Unit tests for the optional engram-backed semantic KnowledgeIndex.

The adapter is exercised against a fake embedder and a fake store, so no real
embedder, database or network is touched. The catalog is duck-typed: any object
with ``topics()`` yielding entries that carry ``name``/``title``/``summary``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from cogno_engram import EngramIndex, ingest_catalog


@dataclass(frozen=True)
class _Topic:
    name: str
    title: str
    summary: str


class _FakeCatalog:
    def __init__(self, topics):
        self._topics = list(topics)

    def topics(self):
        return list(self._topics)


@pytest.fixture()
def catalog() -> _FakeCatalog:
    return _FakeCatalog([
        _Topic("billing", "Billing and plans", "How plans and quotas work."),
        _Topic("about", "About the service", "Who built this product."),
    ])


class _FakeEmbedder:
    """Two-dimensional stand-in: one axis fires on billing-ish text, the other otherwise.

    It also records every text it was handed, so a test can assert WHAT was embedded
    (not merely that embedding happened).
    """

    def __init__(self):
        self.seen = []

    async def embed(self, text):
        self.seen.append(text)
        return [1.0, 0.0] if ("billing" in text.lower() or "plan" in text.lower()) else [0.0, 1.0]


class _Hit:
    def __init__(self, content):
        self.content = content


class _FakeStore:
    """Keeps every saved record and the scope each load is asked for, and — crucially —
    returns ONLY the records saved under the scope the load names, so a search that
    ignores its configured scope retrieves nothing."""

    def __init__(self):
        self.saved = []
        self.load_scopes = []

    async def save_memory(self, record):
        self.saved.append(record)

    async def load_memories(self, scope, *, query, limit):
        self.load_scopes.append(scope)
        pool = [r for r in self.saved if r.scope == scope]
        # rank by dot-product against the saved embeddings
        scored = sorted(
            pool,
            key=lambda r: -sum(a * b for a, b in zip(r.embedding, query.embedding)))
        return [_Hit(r.content) for r in scored[:limit]]


@pytest.mark.asyncio
async def test_ingest_writes_exact_content_with_title_and_summary(catalog):
    store = _FakeStore()
    written = await ingest_catalog(store, _FakeEmbedder(), catalog)
    assert written == 2
    assert all(r.category == "product_doc" for r in store.saved)
    assert all(r.scope == "product/docs" for r in store.saved)
    # The stored content is exactly "name: title\nsummary" — the summary must be present,
    # not dropped, and not collapsed to the title alone.
    contents = {r.content for r in store.saved}
    assert "billing: Billing and plans\nHow plans and quotas work." in contents
    assert "about: About the service\nWho built this product." in contents


@pytest.mark.asyncio
async def test_embed_input_carries_title_and_summary(catalog):
    store = _FakeStore()
    embedder = _FakeEmbedder()
    await ingest_catalog(store, embedder, catalog)
    # Each topic is embedded on "title\nsummary" — the summary is part of the embedded text,
    # so a change that embeds only the title is caught here.
    assert "Billing and plans\nHow plans and quotas work." in embedder.seen
    assert "About the service\nWho built this product." in embedder.seen


@pytest.mark.asyncio
async def test_ingest_then_search_round_trip(catalog):
    store = _FakeStore()
    await ingest_catalog(store, _FakeEmbedder(), catalog)

    index = EngramIndex(store, _FakeEmbedder())
    assert (await index.search("what is my plan?", k=1)) == ["billing"]
    assert (await index.search("who built this?", k=1)) == ["about"]


@pytest.mark.asyncio
async def test_search_recovers_names_from_the_content_prefix(catalog):
    store = _FakeStore()
    await ingest_catalog(store, _FakeEmbedder(), catalog)

    index = EngramIndex(store, _FakeEmbedder())
    names = await index.search("plan", k=2)
    assert names[0] == "billing"
    assert set(names) == {"billing", "about"}


@pytest.mark.asyncio
async def test_scope_is_honored_on_ingest_and_search(catalog):
    store = _FakeStore()
    # A non-default scope must flow through ingest...
    await ingest_catalog(store, _FakeEmbedder(), catalog, scope="custom/space")
    assert all(r.scope == "custom/space" for r in store.saved)

    # ...and through search: the store returns only rows saved under the scope it is
    # asked for, so a search that ignored its configured scope would find nothing.
    index = EngramIndex(store, _FakeEmbedder(), scope="custom/space")
    assert (await index.search("plan", k=1)) == ["billing"]
    assert store.load_scopes[-1] == "custom/space"


# ── typing fixture ───────────────────────────────────────────────────────────────────────
# The package ships `py.typed`, so the Protocols are a public typing contract. The host's real
# catalog is a `@dataclass(frozen=True)` whose `topics()` is annotated `-> list[DocEntry]`.
# This mirror exists so mypy proves that shape satisfies `TopicCatalog`/`CatalogTopic`:
#   - frozen (read-only) fields must match the Protocol's read-only `@property` members;
#   - a `list[ConcreteEntry]` return must match the covariant `Iterable[CatalogTopic]`.
# It is never collected by pytest (name does not start with `test_`) and never run; its only
# job is to type-check.


@dataclass(frozen=True)
class _HostLikeEntry:
    name: str
    title: str
    summary: str
    content: str = ""


class _HostLikeCatalog:
    def __init__(self, entries: list[_HostLikeEntry]) -> None:
        self._entries = entries

    def topics(self) -> list[_HostLikeEntry]:
        return list(self._entries)


async def _typecheck_host_catalog_shape_satisfies_the_protocol() -> None:
    store: object = _FakeStore()
    cat = _HostLikeCatalog([_HostLikeEntry("billing", "Billing and plans", "how quotas and limits work.")])
    written: int = await ingest_catalog(store, _FakeEmbedder(), cat, scope="docs")
    index = EngramIndex(store, _FakeEmbedder(), scope="docs")
    names: list[str] = await index.search("plan", k=2)
    _ = (written, names)
