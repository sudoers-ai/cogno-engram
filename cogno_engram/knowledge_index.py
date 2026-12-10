"""Optional semantic ``KnowledgeIndex`` over an engram ``MemoryStore``.

A closed catalog of curated topics (name + title + summary) can be ranked for a
free-text query in two ways: a pure, zero-dependency lexical index that the host
owns, or this semantic adapter, which embeds each topic once and ranks by vector
similarity at query time. The semantic path is an **option, never an obligation**
— a host wires it in only when it wants embedding-based topic resolution.

The adapter is decoupled from any particular catalog: it consumes any object that
exposes ``topics()`` yielding entries with ``name``, ``title`` and ``summary``
attributes (see :class:`CatalogTopic`). Topic names are recovered at query time
from the ``name: title`` prefix that :func:`ingest_catalog` writes, so a single
``MemoryStore`` scope round-trips names in and names out.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

from cogno_engram.types import MemoryRecord, RetrievalQuery

#: Category stamped on every memory this adapter writes, so a scope that also
#: holds other categories can be filtered back to just the catalog topics.
_CATEGORY = "product_doc"


@runtime_checkable
class CatalogTopic(Protocol):
    """One catalog entry this adapter reads: a stable ``name`` and two text fields.

    The three fields are declared read-only (``@property``) so that a frozen
    dataclass — the natural shape for a closed, immutable catalog entry —
    structurally satisfies the Protocol; a mutable attribute requirement would
    reject it.
    """

    @property
    def name(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def summary(self) -> str: ...


@runtime_checkable
class TopicCatalog(Protocol):
    """Any catalog that can enumerate its topics (duck-typed — tests use a fake).

    ``topics()`` returns an ``Iterable`` (covariant in its element) rather than a
    ``list`` (invariant), so a catalog whose method is annotated
    ``-> list[DocEntry]`` for a concrete ``DocEntry`` still satisfies it.
    """

    def topics(self) -> Iterable[CatalogTopic]: ...


async def ingest_catalog(store: Any, embedder: Any, catalog: TopicCatalog,
                         *, scope: str = "product/docs") -> int:
    """Embed every catalog topic into an engram ``MemoryStore`` under ``scope``.

    Re-run after editing the catalog (idempotence is by content: prune the scope
    first if you need exact replacement). ``store`` is any engram-compatible
    ``MemoryStore``, ``embedder`` any object with an awaitable
    ``embed(text) -> list[float]``. Returns how many topics were written.
    """
    written = 0
    for entry in catalog.topics():
        vector = await embedder.embed(f"{entry.title}\n{entry.summary}")
        await store.save_memory(MemoryRecord(
            scope, _CATEGORY, f"{entry.name}: {entry.title}\n{entry.summary}",
            embedding=vector))
        written += 1
    return written


class EngramIndex:
    """Semantic ``KnowledgeIndex``: rank topics by embedding similarity in engram.

    ``store`` is any engram-compatible ``MemoryStore`` (duck-typed — tests use a
    fake), ``embedder`` any object with an awaitable ``embed(text) -> list[float]``.
    Topic names are recovered from the ``name: title`` prefix written by
    :func:`ingest_catalog`.
    """

    def __init__(self, store: Any, embedder: Any, *, scope: str = "product/docs") -> None:
        self._store = store
        self._embedder = embedder
        self._scope = scope

    async def search(self, query: str, k: int = 3) -> list[str]:
        vector = await self._embedder.embed(query)
        hits = await self._store.load_memories(
            self._scope, query=RetrievalQuery(text=query, embedding=vector), limit=k)
        names: list[str] = []
        for hit in hits:
            content = getattr(hit, "content", "") or ""
            name = content.split(":", 1)[0].strip()
            if name and name not in names:
                names.append(name)
        return names[:k]
