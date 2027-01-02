"""
cogno_engram.ports — the capability-scoped Protocols (hexagonal ports).

Five independent ports, each matching the data model that fits it:

  * ``MemoryStore``       — sessions / turns / memories + hybrid retrieval
                            (relational/document with optional vector search)
  * ``ConversationBuffer``— the sliding short-term window (KV-shaped)
  * ``KnowledgeGraph``    — nodes / edges / multi-hop walk (graph-shaped)
  * ``DocumentStore``     — published documents: versions, chunks, hybrid search
                            (see ``cogno_engram.documents``)
  * ``CardStore``         — cards that point at each other, each link with its proof
                            (see ``cogno_engram.cards``)

There is deliberately NO universal "any DB" store — forcing one interface over
relational + KV + graph collapses to a lowest-common-denominator that throws
away vector search and graph traversal. Each port is backed by the storage
engine that suits it; a host mixes adapters.

Every method takes an opaque ``scope`` and isolates strictly by it. ``scope``
must be non-empty — adapters reject blank scopes (a forgotten scope must fail
loud, never silently span tenants).
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, Collection, Iterable, Mapping, Optional, Protocol, Sequence, runtime_checkable

from cogno_engram.cards import Card, CardField, CardKey, CardState, CardVocabulary, Found, LinkedCard, MayRead
from cogno_engram.documents import (
    KbChunk,
    KbDocument,
    KbDraft,
    KbPublishedText,
    KbSearchResult,
    KbServedText,
    VERSION_TEXT_LIMIT,
    KbTombstone,
    KbVersion,
    KbVersionText,
)
from cogno_engram.retrieval import FeedbackOutcome, Scored

from cogno_engram.types import (
    GraphEdge,
    GraphNode,
    GraphStats,
    HybridWeights,
    MemoryRecord,
    NodeContext,
    RetrievalQuery,
    Session,
    TurnRecord,
    TurnTrace,
)


@runtime_checkable
class MemoryStore(Protocol):
    """System-of-record for sessions, turns, and long-term memories."""

    # ── sessions ─────────────────────────────────────────────────────────
    async def create_session(self, scope: str) -> Session: ...
    # ``scope`` (optional) isolates the read to that scope — pass it whenever the caller knows the
    # scope. A session id is host-derived (a deterministic uuid5 of a caller string), so it can
    # COLLIDE across scopes; reading by id alone (no scope) let a tenant-A consolidation pick up
    # tenant-B's session/turns. Omitted → back-compat id-only read.
    async def get_session(self, session_id: str, *, scope: str = "") -> Optional[Session]: ...
    # Mark a session ended. With ``scope`` given, UPSERTS a closed row when none exists — a host
    # that persists turns WITHOUT a matching ``create_session`` (the common case: it only calls
    # ``save_turn``) closes a turn-derived session this way, so the janitor's idle scan won't
    # re-pick it. Without ``scope`` it only updates an existing row (back-compat).
    async def close_session(self, session_id: str, *, summary: str = "", scope: str = "") -> None: ...
    async def recent_sessions(self, scope: str, *, limit: int = 5) -> list[Session]: ...
    # Most recent still-open session within a TTL window (None if none/expired).
    async def get_active_session(self, scope: str, *,
                                 within_seconds: int = 12 * 3600) -> Optional[Session]: ...
    # Cross-scope idle scan for the host's janitor (Tier-3 consolidation): turn-derived sessions
    # (grouped from the ``turns`` table, since the host may never call ``create_session``) whose
    # LAST turn is older than ``idle_seconds`` and that are NOT already closed — oldest-idle first,
    # capped at ``limit``. Each carries its ``scope`` + ``id`` so the caller can consolidate + close.
    async def idle_sessions(self, *, idle_seconds: int = 1800,
                            limit: int = 100) -> list[Session]: ...

    # ── turns ────────────────────────────────────────────────────────────
    # Set ``allocates_turn_n = True`` on the class to advertise that ALLOCATE_TURN_N
    # is understood; a caller must probe that flag rather than the signature, since
    # an older store accepts the sentinel and writes it into the column.
    # Returns the ``turn_n`` actually written — 0 when nothing was. Pass
    # ``turn.turn_n <= 0`` to have the coordinate ALLOCATED by the store
    # (``max + 1``, race-safe); a caller that computes it itself owns a
    # time-of-check/time-of-use hole. See PostgresStore.save_turn.
    async def save_turn(self, turn: TurnRecord) -> int: ...
    async def update_turn_response(self, scope: str, session_id: str, turn_n: int,
                                   response: str) -> None: ...
    # ``scope`` (optional) isolates the read to that scope — see get_session on why id alone is
    # unsafe. hypnos consolidation MUST pass it (it reads turns then writes the extract back into
    # the caller's scope). Omitted → back-compat id-only read.
    async def load_turns(self, session_id: str, *, scope: str = "") -> list[TurnRecord]: ...
    async def recent_turns(self, scope: str, *, limit: int = 5,
                           exclude_session: str = "") -> list[TurnRecord]: ...
    async def set_feedback(self, scope: str, session_id: str, turn_n: int,
                           feedback: int) -> None: ...
    async def turn_count(self, session_id: str, *, scope: str = "") -> int: ...

    # ── turn traces (own table) ──────────────────────────────────────────
    # The per-turn pipeline trace (audit/inspector). Kept OUT of the flat ``turns`` row:
    # variable-shape, debug-oriented, opt-in. UPSERT by (scope, session_id, turn_n).
    # Returns whether the trace was stored. A STRICTLY OLDER stored trace is
    # never replaced, and ``created_at`` never moves.
    async def save_turn_trace(self, trace: TurnTrace) -> bool: ...
    async def traces_for_session(self, session_id: str, *, scope: str = "") -> list[TurnTrace]: ...
    # Admin / cross-scope reads: all turns at or under a scope SUBTREE (``scope_prefix`` itself or
    # any ``scope_prefix + "/" + …`` descendant), newest-first + a total for pagination. This is
    # the one place a query spans scopes — e.g. a tenant's whole chat history, where the host's
    # scope is ``tenant_id/identity`` (``make_scope``). NOT partition-pruned (the hash is over the
    # full scope), so it's an admin/maintenance read, not a hot path.
    async def admin_turns(self, scope_prefix: str, *, limit: int = 30,
                          offset: int = 0) -> "tuple[list[TurnRecord], int]": ...
    async def admin_scopes(self, scope_prefix: str) -> list[str]: ...   # distinct scopes w/ turns
    # The traces of a scope SUBTREE, newest-first + a total — the admin/offline read that
    # ``traces_for_session`` (one session) cannot serve: an audit over a tenant's whole
    # history, or a janitor pass over "everything since T". ``since`` is inclusive on
    # ``created_at``. Same subtree semantics and pagination shape as ``admin_turns``; same
    # caveat (not partition-pruned — a maintenance read, not a hot path).
    async def admin_traces(self, scope_prefix: str, *, since: Optional[datetime] = None,
                           limit: int = 1000, offset: int = 0) -> "tuple[list[TurnTrace], int]": ...

    # ── memories ─────────────────────────────────────────────────────────
    # An upsert. It answers with the id of the row, a new one or the one that was there, and ``memory`` takes
    # the id and the day of that row where it had none. ``None``: a store that cannot say.
    async def save_memory(self, memory: MemoryRecord) -> Optional[str]: ...
    # ``min_score`` drops the memories whose fused score (``weights.vector * cosine +
    # weights.lexical * lexical + weights.feedback * feedback``) is below it, an absent signal
    # counting as 0. ``None`` returns the best ``limit`` whatever they score. It says nothing
    # about a query with neither text nor vector: that list is chronological, not scored.
    async def load_memories(self, scope: str, *, query: Optional[RetrievalQuery] = None,
                            limit: int = 50,
                            weights: Optional[HybridWeights] = None,
                            min_score: Optional[float] = None) -> list[MemoryRecord]: ...
    async def adjust_feedback_score(self, scope: str, query_text: str, delta: float,
                                    *, limit: int = 10) -> int: ...
    # Bulk walk for maintenance (re-embedding), NOT retrieval: ``load_memories`` is a ranked
    # hybrid search whose order depends on the query, so paging it would revisit and skip rows.
    # Keyset on the id — stable while the table is being written, which OFFSET is not.
    async def scan_memories(self, scope: str, *, after_id: Optional[str] = None,
                            limit: int = 1000) -> list[MemoryRecord]: ...
    async def memory_count(self, scope: str) -> int: ...
    # EVERY scope holding a memory, including scopes no tenant owns any more. The ONE
    # enumeration with no scope argument, and the exception is argued: retention cannot be
    # driven per tenant, because the scope whose tenant row is gone is exactly the one that most
    # needs pruning — nobody owns it and nothing else will visit it. Maintenance only; a caller
    # serving a request must keep passing a scope. See `maintenance.memory_scopes`.
    async def memory_scopes(self) -> list[str]: ...
    # `dry_run` answers "how many WOULD go" with the SAME predicate that decides what goes —
    # not a second query a caller writes. Retention is irreversible, and a rule whose effect is
    # only readable by watching it act is not a rule anyone can approve.
    # `limit` takes at most that many of the rows that match, the OLDEST first, so a caller that
    # removes in batches gets through a scope of any size; ``None`` takes them all.
    async def delete_memories(self, scope: str, *, older_than: Optional[datetime] = None,
                              category: Optional[str] = None,
                              max_confidence: Optional[float] = None,
                              dry_run: bool = False,
                              limit: Optional[int] = None) -> int: ...
    # Right-to-be-forgotten: hard-delete EVERY row this store owns for a scope — sessions, turns,
    # turn_traces, and memories. For when the host offboards an identity/scope entirely (a
    # deleted contact must not leave stale recall behind that re-pollutes a later re-onboarding).
    # Returns the total rows removed. Pair with ``KnowledgeGraph.purge_scope`` for the graph half.
    async def purge_scope(self, scope: str) -> int: ...

    # ── concurrency primitive (host decides when to hold it) ─────────────
    def session_lock(self, scope: str, session_id: str) -> AbstractAsyncContextManager[None]: ...


@runtime_checkable
class SupportsVectorSearch(Protocol):
    """Optional capability — a MemoryStore that can score by embedding.

    Separate from ``MemoryStore`` (like ``ToolCallingBackend`` is separate from
    ``LLMBackend`` in cogno-anima) so a store without vectors (SQLite, Mongo
    without Atlas) degrades retrieval to lexical/chronological instead of
    breaking.
    """
    def supports_vector(self) -> bool: ...


@runtime_checkable
class SupportsScoredSearch(Protocol):
    """Optional capability — a MemoryStore that returns what it measured beside each memory, and that
    moves a memory's feedback by the CODE it was shown under (see ``cogno_engram.retrieval``).

    Not part of ``MemoryStore``, so a store written before it still satisfies that port.
    """

    # The memories ``load_memories`` returns for the same arguments, in the same order, each with its
    # ``Hit``. The order is the store's own; ``score`` is the fused score ``min_score`` compares, which
    # on a query with one signal is not always what the store orders by. ``None`` on a listing with no
    # query: it is chronological.
    async def load_memories_scored(self, scope: str, *, query: Optional[RetrievalQuery] = None,
                                   limit: int = 50,
                                   weights: Optional[HybridWeights] = None,
                                   min_score: Optional[float] = None,
                                   ) -> list[Scored[MemoryRecord]]: ...
    # A like (+) or a dislike (-) on what was SHOWN. ``shown`` is the search records of the turn the
    # person reacted to; a code they do not say was shown to this scope in this session is refused, and
    # the row is then looked for inside ``scope`` only. ``adjust_feedback_score`` guesses instead: it
    # reaches whatever memory carries the words of a text.
    async def adjust_feedback_by_codes(self, scope: str, codes: Collection[str], delta: float, *,
                                       session_id: str,
                                       shown: Iterable[Mapping[str, Any]]) -> FeedbackOutcome: ...


@runtime_checkable
class SupportsScoredNodes(Protocol):
    """Optional capability — a KnowledgeGraph that returns how near each node was.

    It reads for ONE ``audience``, and it is **not safe to expose to readers of mixed audiences until it
    takes an ``audiences`` filter applied in the WHERE before the LIMIT**. Nodes dropped after the
    search have used up the limit, and the gaps they leave in ``positions`` say they were there.
    """

    # The nodes ``find_nodes_by_embedding`` returns for the same arguments, in the same order.
    async def find_nodes_scored(self, scope: str, embedding: list[float],
                                *, audience: str, limit: int = 5,
                                related_only: bool = False) -> list[Scored[GraphNode]]: ...


@runtime_checkable
class ConversationBuffer(Protocol):
    """The short-term sliding window (KV-shaped; TTL is an adapter concern)."""

    async def push(self, scope: str, session_id: str, turn: TurnRecord) -> None: ...
    async def window(self, scope: str, session_id: str, *, size: int = 10) -> list[TurnRecord]: ...
    async def clear(self, scope: str, session_id: str) -> None: ...


@runtime_checkable
class KnowledgeGraph(Protocol):
    """Associative memory: typed nodes + directed, confidence-weighted edges.

    **Every read that can return contact data takes ``audience`` as a REQUIRED keyword.** It is
    required, not defaulted, and that is the whole design: "tenant sees everything; an identity
    sees only its own life; they do not mix". With an optional argument, forgetting it returns
    EVERYTHING — the failure would be silent and would be a leak. Required, forgetting it is a
    `TypeError` at the call, which is a test that writes itself.

    Pass ``AUDIENCE_STAFF`` for a tenant/staff read and ``audience_for(identity_id)`` for a
    read inside one contact's turn. Nobody hand-writes the string.

    The filter lives on the EDGE (``knowledge_nodes`` is unique on
    ``(scope, lower(label), node_type)``, so the node "Maria" is one row for the whole tenant —
    there is no "José's Maria" to mark). Node visibility is DERIVED: a node is visible when some
    edge this reader may see touches it; an orphan node is staff-only.
    """

    async def upsert_node(self, node: GraphNode) -> int: ...
    async def upsert_edge(self, edge: GraphEdge) -> None: ...
    async def find_node(self, scope: str, label: str, *,
                        audience: str) -> Optional[GraphNode]: ...
    # ``related_only`` restricts the candidates to nodes that participate in at least one edge.
    # A PARAMETER, and never a default, because THE TWO CALLERS WANT OPPOSITE THINGS. One walks
    # from these nodes and wants candidates it can walk from; the other is a boot schema probe
    # that exists to check the query still EXECUTES, and must therefore run the SIMPLEST form
    # of it — a filtering default would silently make it exercise a join against
    # ``knowledge_edges`` that it never asked for. Add the readers that legitimately want
    # isolated nodes (a staff search, the dashboard's node list) and a default is a silent
    # behaviour change for every deployment that upgrades. A default decides for all of them;
    # a parameter costs the one caller that wants it a single keyword.
    async def find_nodes_by_embedding(self, scope: str, embedding: list[float],
                                      *, audience: str, limit: int = 5,
                                      related_only: bool = False) -> list[GraphNode]: ...
    # Returns ACCEPTED edges only, and deliberately has no flag to say otherwise: a walk feeds
    # the prompt, and "show me the unreviewed ones too" is a curation question, not a retrieval
    # one. A keyword that could turn the filter off is a keyword someone eventually passes.
    async def walk(self, scope: str, start_label: str, *, audience: str,
                   max_depth: int = 2) -> list[GraphEdge]: ...
    # Curation (see ``types.VALID_EDGE_STATUS``): what is waiting for a human, and the verdict.
    async def pending_edges(self, scope: str, *, audience: str,
                            limit: int = 100) -> list[GraphEdge]: ...
    async def set_edge_status(self, scope: str, source: str, target: str, relation: str,
                              status: str) -> bool: ...
    # The way BACK. `upsert_edge` is narrow-never-widen, so re-writing cannot undo a
    # classification — and `classify_edge_audience` promotes `''` to `tenant`, the widest step
    # there is. Without an explicit setter that migration would be irreversible.
    async def set_edge_audience(self, scope: str, source: str, target: str, relation: str,
                                audience: str) -> bool: ...

    async def neighbors(self, scope: str, label: str, *,
                        audience: str) -> list[GraphNode]: ...
    async def get_node_context(self, scope: str, label: str, *,
                               audience: str) -> Optional[NodeContext]: ...
    async def list_nodes(self, scope: str, *, audience: str,
                         node_type: Optional[str] = None,
                         limit: int = 100) -> list[GraphNode]: ...
    # How many nodes carry a label, as a QUERY. `list_nodes` is a page (`ORDER BY id LIMIT n`,
    # no label filter, no offset), so a caller asking "is this label unique?" over it gets the
    # right answer only while the tenant stays smaller than the page — and a homonym created
    # past the cut is simply invisible. That is a live defect the host had to work around by
    # refusing to answer whenever the page came back full.
    #
    # `node_type` narrows the same way `list_nodes` does, and exists because a caller that
    # PAGES a filtered list needs the size of the same set it is paging. Counting only the
    # unfiltered total leaves the filtered view reporting a ceiling — the defect this closes,
    # in the exact place the type filter is used.
    async def count_nodes(self, scope: str, *, audience: str,
                          label: Optional[str] = None,
                          node_type: Optional[str] = None) -> int: ...
    # The whole dashboard summary in ONE aggregated read per shape, because there was no way
    # to ask "how connected is each node" in bulk. The caller (the host's `knowledge_stats`)
    # was rebuilding it a node at a time — `list_nodes` then `get_node_context` per node, and
    # that helper is itself `find_node` + `walk` + `neighbors`, so the real cost was `1 + 3N`:
    # 1165 queries for the 388 nodes of the live box, on every page open, growing with the graph.
    # Visibility follows the one-at-a-time version EXACTLY: nodes by the audience rule (DERIVED
    # for a non-staff reader), degree over DISTINCT accepted edges the audience may see — an
    # unreviewed edge is not walkable, and the old code counted what `walk` returned.
    async def graph_stats(self, scope: str, *, audience: str,
                          top: int = 5) -> GraphStats: ...
    # The graph half of the maintenance walk — see ``MemoryStore.scan_memories``.
    async def scan_nodes(self, scope: str, *, audience: str,
                         after_id: Optional[int] = None,
                         limit: int = 1000) -> list[GraphNode]: ...
    # ORPHAN PREDICATE — every edge, ANY audience, any status, deliberately. It takes no
    # `audience` and that is the point: the caller is `prune_orphan_nodes`, which DELETES, and
    # a filtered read there does not narrow what is seen, it widens what is destroyed — a node
    # whose edges all belong to another contact would look unattached and be removed. The
    # question "does anything point at this node" has no audience.
    async def has_edges(self, scope: str, label: str) -> bool: ...

    async def delete_node(self, scope: str, label: str) -> bool: ...
    # Feedback-driven pruning: drop every edge a (disliked) session asserted. Returns the rows
    # removed, and RAISES ``ValueError`` on a blank ``session_id``: a blank is not a wildcard —
    # it matches every edge whose ``source_session`` is empty, which is exactly the class
    # nothing automated writes (the notes a human or an admin API put there). An adapter that
    # skips this check keeps that hazard verbatim.
    async def delete_edges_by_session(self, scope: str, session_id: str) -> int: ...
    # Right-to-be-forgotten: hard-delete EVERY node + edge for a scope (the graph half of the
    # host's scope offboarding; pair with ``MemoryStore.purge_scope``). Returns rows removed.
    async def purge_scope(self, scope: str) -> int: ...


@runtime_checkable
class DocumentStore(Protocol):
    """Published documents — owned by an OPAQUE ``owner_key``, read by OPAQUE ``profile`` labels,
    versioned, chunked and searched. The rules are written once, in ``cogno_engram.documents``;
    this port is their surface.

    **Two kinds of read, and the difference is who is reading.**

    * The READER path — :meth:`search`, :meth:`readable_documents` and :meth:`read_served` — is
      what a contact's turn calls. ``profile`` is a REQUIRED keyword with no default and no
      wildcard: forgetting it is a ``TypeError`` at the call, a blank one a ``ValueError``. Only
      the SERVED version of a document in state ``ready`` is ever read, and only when ``profile``
      is one it is published to.
    * The MANAGEMENT path — :meth:`get_document`, :meth:`list_documents`, :meth:`get_original`,
      :meth:`version_text`, :meth:`tombstones` — is what the owner's administrator calls to see
      and fix what they uploaded. It takes no profile because the administrator sees everything
      they own; a host must never call it on a contact's turn.

    **The write path is the ingestion's** (``cogno_engram.ingest.ingest`` composes it):
    ``begin_version`` → ``add_chunks`` → ``commit_version`` (atomic swap) or ``fail_version``.
    Every write is CONDITIONAL on the document still existing under ``owner_key``: a job that
    finishes after a delete or a purge writes nothing and is told so (``commit_version`` returns
    ``deleted``), so no late writer can put a removed document back into a search.
    """

    #: The vector width of this store's column. Every model label and vector is checked against it.
    embedding_dim: int

    # ── management ───────────────────────────────────────────────────────
    # ``max_documents`` is enforced in the same statement that inserts, so two concurrent
    # uploads cannot both pass a count taken before either wrote. Raises
    # ``documents.DocumentLimitReached`` past it.
    async def create_document(self, owner_key: str, *, title: str, profiles: Sequence[str],
                              media_type: str,
                              max_documents: Optional[int] = None) -> KbDocument: ...
    async def get_document(self, owner_key: str, document_id: str) -> Optional[KbDocument]: ...
    async def list_documents(self, owner_key: str) -> list[KbDocument]: ...
    # Who may read it — takes effect on the next search, no re-indexing.
    async def set_profiles(self, owner_key: str, document_id: str,
                           profiles: Sequence[str]) -> bool: ...
    async def get_original(self, owner_key: str, document_id: str, *,
                           version: Optional[int] = None) -> Optional[bytes]: ...
    # The extracted TEXT of one version, as the assistant reads it: its chunks in ``ordinal``
    # order, each as ``(ordinal, page, heading_path, text)`` with the heading path OFF the text
    # (``chunking.chunk_text``). Readable: the SERVED version in state ``ready`` (``version=None``
    # is that one) and a DRAFT in ``awaiting_confirmation`` (its chunks, never a vector) — so the
    # uploader can check what was extracted BEFORE confirming its cost. ``None`` for anything else:
    # ``processing``, ``error``, a version the swap removed, a document of another owner, an id
    # that cannot exist. ``page`` filters by PDF page and is IGNORED on a version without pages;
    # ``after`` is an EXCLUSIVE ordinal cursor; ``limit`` is cut to
    # ``documents.VERSION_TEXT_MAX_LIMIT``; ``page``/``after``/``limit`` that are not integers of
    # the right range are a ``ValueError``. Past the end → a result with no chunks, never ``None``.
    # Never reads an original.
    async def version_text(self, owner_key: str, document_id: str, *,
                           version: Optional[int] = None, page: Optional[int] = None,
                           after: Optional[int] = None,
                           limit: int = VERSION_TEXT_LIMIT) -> Optional[KbVersionText]: ...

    # ── ingestion (see cogno_engram.ingest) ──────────────────────────────
    # Idempotent by ``(document, sha256, embed_model)``: an attempt at content+model already
    # recorded returns THAT version (``ready`` → nothing to do; ``processing``/``error`` → reset
    # to ``processing`` and resumed) instead of numbering a new one. An OLD version a store kept is
    # not looked at: its content sent again is a new version. ``None`` when the document
    # does not exist under ``owner_key``. ``original`` is refused past the store's ceiling BEFORE
    # anything is written.
    # ``now`` stamps ``claimed_at`` (the caller's clock; the store's own when omitted).
    async def begin_version(self, owner_key: str, document_id: str, *, sha256: str,
                            embed_model: str, size_bytes: int,
                            original: Optional[bytes] = None,
                            now: Optional[datetime] = None) -> Optional[KbVersion]: ...
    # Upserts by ordinal (a retried job does not duplicate). Every chunk MUST carry its
    # embedding (``ValueError`` otherwise): a ready version with an unembedded chunk would break
    # the all-or-none rule of ``search``. ``False`` when the version is no longer
    # ``processing`` under this owner — deleted, superseded, or already finished.
    async def add_chunks(self, owner_key: str, document_id: str, version: int,
                         chunks: Sequence[KbChunk]) -> bool: ...
    # The ATOMIC SWAP: in one transaction the version becomes ``ready`` and served, and every
    # OLDER version (its chunks and its original) is removed, leaving ONE tombstone
    # (``superseded``) that names them. A version whose commit arrives after a newer one was
    # begun is removed the same way (``COMMIT_SUPERSEDED``, and a tombstone naming it), unless it
    # is the one already in use: that commit is a repeat, ``COMMIT_READY``, and removes nothing. A
    # store told to keep old versions removes fewer of them (``SupportsOldVersions``). Returns
    # ``documents.COMMIT_*``.
    async def commit_version(self, owner_key: str, document_id: str, version: int, *,
                             pages: int) -> str: ...
    # The served version, if any, keeps answering. ``False`` when there was nothing to mark.
    # Failing a DRAFT (``awaiting_confirmation``) drops the draft with it. The version's chunks,
    # draft and stored original are removed and a ``failed`` tombstone records it, with the
    # sanitised reason; re-marking a version already in ``error`` writes no second one.
    async def fail_version(self, owner_key: str, document_id: str, version: int, *,
                           reason: str) -> bool: ...
    # One version of one document of this owner, any state — ``None`` when there is none.
    async def get_version(self, owner_key: str, document_id: str,
                          version: int) -> Optional[KbVersion]: ...

    # ── the two-step ingestion (prepare → confirm → commit) ─────────────
    # Park a ``processing`` version as a DRAFT: its chunks WITHOUT vectors, the estimate made
    # over those chunks, and when it expires; the version becomes ``awaiting_confirmation``.
    # ``False`` when the version is no longer ``processing`` under this owner.
    async def save_draft(self, owner_key: str, document_id: str, version: int, *,
                         chunks: Sequence[KbChunk], pages: int, estimated_tokens: int,
                         expires_at: datetime) -> bool: ...
    # TAKE the draft for its commit, atomically: ``(CLAIM_OK, draft)`` flips the version to
    # ``processing`` and removes the draft, so two confirmations cannot both embed it. It also
    # removes every chunk that an earlier commit of the version staged before it died: what is
    # served is the draft that was claimed, and nothing else. A draft past ``expires_at`` on the
    # caller's ``now`` is NOT claimed (``CLAIM_EXPIRED``); no draft at all is ``CLAIM_MISSING``.
    # The claim asks ONLY whether a draft exists — whether the version is still awaiting
    # confirmation is ``ingest.commit``'s question, asked before.
    async def claim_draft(self, owner_key: str, document_id: str, version: int, *,
                          now: datetime) -> "tuple[str, Optional[KbDraft]]": ...
    # The drafts waiting for this owner's confirmation — for the UI's "confirm ~N tokens".
    # Summaries (``chunks`` empty, ``chunk_count`` set); never another owner's.
    async def pending_drafts(self, owner_key: str) -> list[KbDraft]: ...
    # The expiry sweep a host runs on its tick — cross-owner, like ``stale_documents``. Every
    # ``awaiting_confirmation`` version whose ``expires_at <= now`` becomes ``error`` with reason
    # ``expired``; its draft chunks and its stored original are removed, and a tombstone
    # (``kind="expired"``) is written. The version row stays, so the uploader sees why. Returns
    # how many expired.
    async def expire_drafts(self, *, now: datetime, limit: int = 100) -> int: ...
    # WITHDRAW a draft now — what the expiry does at 24 h, on request (privacy: an upload made
    # by mistake must not keep its original stored for a day). Only a version in
    # ``awaiting_confirmation``: it becomes ``error``/``discarded``, its draft and original are
    # removed, a tombstone (``discarded``, with ``actor``) is written. Returns
    # ``documents.DISCARD_*``: a repeat is ``discarded`` again with no second tombstone; a
    # version in any other state is ``not_a_draft``; another owner's is ``missing``.
    async def discard_draft(self, owner_key: str, document_id: str, version: int, *,
                            actor: str = "") -> str: ...
    # The sweep that keeps "no version stays ``processing`` beyond its process" true —
    # cross-owner, on the host's tick. Every ``processing`` version whose ``claimed_at`` (or,
    # for a row that predates it, ``created_at``) is before ``older_than`` becomes
    # ``error``/``interrupted``, its partial chunks, draft and original removed, with a
    # tombstone. A prepare that crashed and a commit that died after its claim (the claim
    # consumed the draft, so nothing can resume it) both land here. Returns how many.
    async def interrupt_stale(self, *, older_than: datetime, limit: int = 100) -> int: ...

    # ── removal ──────────────────────────────────────────────────────────
    # Out of every search AT ONCE (the same statement removes the rows every read joins on),
    # with the originals of EVERY version, leaving one tombstone. ``actor`` is the caller's
    # opaque label for who asked.
    async def delete_document(self, owner_key: str, document_id: str, *,
                              actor: str = "") -> bool: ...
    # Every document whose owner IS ``owner_prefix`` or lies under ``owner_prefix/…`` — the
    # store-wide subtree rule, so ``"t1"`` never reaches ``"t10"``. One tombstone per document.
    # Returns the number of documents removed.
    async def purge_owner_subtree(self, owner_prefix: str, *, actor: str = "") -> int: ...
    async def tombstones(self, owner_prefix: str, *, limit: int = 100) -> list[KbTombstone]: ...
    async def prune_tombstones(self, *, before: datetime) -> int: ...
    # Bytes of originals still stored under a subtree — what a purge must bring to zero.
    async def stored_original_bytes(self, owner_prefix: str) -> int: ...

    # ── the reader path ──────────────────────────────────────────────────
    # The served, ready documents ``profile`` may read — what decides whether a tool that
    # searches them is offered at all, and whose titles describe it.
    async def readable_documents(self, owner_key: str, *, profile: str) -> list[KbDocument]: ...
    # The SERVED text of ONE document, for a reader — what a turn reads when it needs a document
    # WHOLE rather than its best passages. The same filter as ``search`` and
    # ``readable_documents`` (this owner, ``profile`` among the published ones, the served
    # version, ``ready``), applied here on EVERY call — so an id the model echoes back, or
    # invents, reads nothing it could not have found. Chunks in ``ordinal`` order with the
    # heading path OFF the text (``KbTextChunk``); ``after`` is an EXCLUSIVE ordinal cursor and
    # ``limit`` is cut to ``documents.VERSION_TEXT_MAX_LIMIT``, exactly as in ``version_text``;
    # an ``after``/``limit`` that is not an integer of the right range is a ``ValueError``.
    # ``None`` for a document of another owner, one ``profile`` is not published to, one with no
    # served version, a DRAFT, and an id that cannot exist — ONE answer for all of them, so a
    # reader cannot tell "exists, not for you" from "does not exist". Past the end → a result
    # with no chunks, never ``None``. Never reads an original, never reads a draft: that is
    # ``version_text``, the ADMINISTRATOR's read, which takes no profile and must never be the
    # path of a contact's turn.
    async def read_served(self, owner_key: str, document_id: str, *, profile: str,
                          after: Optional[int] = None,
                          limit: int = VERSION_TEXT_LIMIT) -> Optional[KbServedText]: ...
    # Hybrid search over the SERVED version of every ready document ``profile`` may read.
    # ``vector`` is compared ONLY with chunks whose recorded model equals ``embed_model``, and
    # only when EVERY readable chunk has that model; otherwise the whole search is lexical,
    # with ``models_unavailable`` and the ``kb_embed_space_unavailable`` degradation. RAW scores
    # in [0, 1], no floor; ties by ``(document, version, ordinal)``. Never reads an original.
    async def search(self, owner_key: str, *, profile: str, text: str,
                     vector: Optional[list[float]] = None, embed_model: Optional[str] = None,
                     limit: int = 5,
                     weights: Optional[HybridWeights] = None) -> KbSearchResult: ...

    # ── maintenance ──────────────────────────────────────────────────────
    # Documents whose SERVED version was indexed by a model other than ``embed_model`` — the
    # work list of a re-index after a global model swap. Cross-owner on purpose (like
    # ``MemoryStore.memory_scopes``): the swap is global, and so is the list.
    async def stale_documents(self, *, embed_model: str, limit: int = 100) -> list[KbDocument]: ...


@runtime_checkable
class SupportsOldVersions(Protocol):
    """Optional capability — a DocumentStore that can KEEP the versions a publication replaces, that
    gives one of them to a reader who asks for it by its number, and that removes them when told to.

    Not part of ``DocumentStore``, so a store written before it still satisfies that port. And nothing
    of that port changes: every read of it answers as if an old version had been removed. Only
    ``stored_original_bytes`` counts its file, because an erasure is checked with it.
    """

    #: How many old versions of a document stay beside the one in use, from 0 (none) to
    #: ``documents.MAX_OLD_VERSIONS``. At each commit the newest of them stay, among those that were in
    #: use, and the rest goes with the ``superseded`` tombstone (``documents.old_versions_kept``).
    keep_old_versions: int

    # The text of ONE version, for a reader: the one in use, or an old one this store keeps. WHO may
    # read it is who may read the document TODAY, by the one filter of the reader path: this owner,
    # ``profile`` among the published ones, and a version in use. The ``after`` and the ``limit`` are
    # those of ``read_served``. ``None`` is the one answer for everything else: another owner's, another
    # profile's, a version that was never in use (a draft, one being built, one that failed), one that
    # is gone, a number nobody has. So neither the number nor the id tells a reader that there is
    # something they may not see. ``ValueError`` for a ``version`` that is not an integer. It reads
    # chunks, and never an original.
    async def read_version(self, owner_key: str, document_id: str, version: int, *, profile: str,
                           after: Optional[int] = None,
                           limit: int = VERSION_TEXT_LIMIT) -> Optional[KbPublishedText]: ...
    # Take old versions of ONE document out now, each with its chunks, its vectors and its original:
    # all of them, or only number ``version``. For what must disappear from the past as well, which no
    # commit does while the store keeps old versions. It removes every one that is stored, the ones
    # that a smaller ``keep_old_versions`` hides too, and never the version in use, a newer one or the
    # document. Returns how many went, and ONE ``superseded`` tombstone names them with the ``actor``.
    # 0, and no tombstone, for everything else: another owner's document, a number that is no old
    # version. ``ValueError`` for a ``version`` that is neither ``None`` nor an integer.
    async def delete_old_versions(self, owner_key: str, document_id: str, *,
                                  version: Optional[int] = None, actor: str = "") -> int: ...


@runtime_checkable
class CardStore(Protocol):
    """Cards that point at each other: ``cogno_engram.cards`` has the words, ``docs/CARDS.md`` the contract.

    ``realm`` is the wall: no key from outside it is taken. ``may_read(key) -> bool`` is REQUIRED: there is no
    default. No card is asked about twice, and one it does not answer ``True`` for is not given and not walked
    through. What the vocabulary does not list is a ``CardRefused``, before anything is written."""

    vocabulary: CardVocabulary

    # The number of the last state. The fields of the last one again write nothing. ``at``: what it is ABOUT.
    # ``keep``: the names of the fields that stay as the last state says them, whatever ``fields`` says.
    async def put(self, realm: str, key: CardKey, fields: Mapping[str, CardField], *, at: datetime,
                  keep: Iterable[str] = ()) -> int: ...
    # From the NEW card to the old one. ``False``: there was such a link already, and it stays as it was.
    async def link(self, realm: str, source: CardKey, relation: str, target: CardKey, *, proof: str,
                   proof_ref: str, by: str, at: datetime) -> bool: ...
    # The same card under another ``ref``: its states and its links, of both sides, go with it. What was under
    # that ``ref`` already becomes one card with it. ``False``: there was no such card.
    async def rename(self, realm: str, old: CardKey, new: CardKey) -> bool: ...
    # The cards of one kind in their last state, the newest first, and no bare key. ``scope``: only that subtree.
    async def cards(self, realm: str, kind: str, *, may_read: MayRead, scope: Optional[str] = None,
                    limit: int = 100) -> Found[Card]: ...
    # The keys of one kind, by ``ref``, without their states: every version of every thing. No bare key.
    async def keys(self, realm: str, kind: str, *, may_read: MayRead,
                   scope: Optional[str] = None) -> Found[CardKey]: ...
    # These cards in their last state, in the order they were asked for. One that says nothing is not there.
    async def last(self, realm: str, keys: Iterable[CardKey], *, may_read: MayRead) -> Found[Card]: ...
    # The states of one card, the last first.
    async def history(self, realm: str, key: CardKey, *, may_read: MayRead,
                      limit: int = 20) -> Found[CardState]: ...
    # The links that a walk from ``starts`` meets, each given once: near before far, and then new before old.
    async def linked(self, realm: str, starts: Iterable[CardKey], *, may_read: MayRead,
                     relations: Optional[Iterable[str]] = None, direction: str = "both", depth: int = 1,
                     limit: int = 20) -> Found[LinkedCard]: ...
    # Out go the cards, with their states and every link to or from them, all at once. It counts the cards.
    async def remove(self, realm: str, keys: Iterable[CardKey]) -> int: ...
    async def purge_subtree(self, prefix: str) -> int: ...
