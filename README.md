# cogno-engram

> 📖 *The story behind it* (in Portuguese): A História do Bit — [Chapter 11 · the intelligent cell](https://medium.com/@aquino.vale/cap%C3%ADtulo-11-a-c%C3%A9lula-inteligente-quando-as-m%C3%A1quinas-aprenderam-a-evoluir-7c64a1560619): how a cell preserves information. Full playlist: [A História do Bit](https://www.youtube.com/playlist?list=PLN6BLxkzCZuM).

**Persistence substrate for the [Cogno](https://github.com/sudoers-ai/cogno-anima) cognitive pipeline** — memory store, knowledge graph, conversation buffer, and sleep-time consolidation.

`cogno-engram` is the *memory* to [`cogno-anima`](https://github.com/sudoers-ai/cogno-anima)'s *mind*. Where `cogno-anima` is pure, infrastructure-agnostic cognition (no I/O), `cogno-engram` is the opinionated **substrate** that remembers: it persists conversation turns, consolidates them into long-term semantic memories, and threads them into a relational knowledge graph.

> Status: **alpha** — the contract (ports + types) and the zero-dependency in-memory adapter are in place. The Postgres/Redis reference adapters and the LLM-driven consolidation tiers are in build-out.

## Philosophy: ports, not a universal store

A single abstraction over relational + key-value + graph collapses to a lowest-common-denominator that throws away vector search and graph traversal. Instead, `cogno-engram` defines **five capability-scoped ports**, each backed by the storage engine that fits it:

| Port | Shape | Reference adapter |
| --- | --- | --- |
| `MemoryStore` | sessions / turns / memories + hybrid retrieval + per-turn traces | Postgres + pgvector |
| `ConversationBuffer` | sliding short-term window (+ TTL) | Redis |
| `KnowledgeGraph` | typed nodes + directed edges + multi-hop walk | Postgres (recursive CTE) |
| `DocumentStore` | published documents: versions, chunks, hybrid search | Postgres + pgvector |
| `CardStore` | cards that point at each other, each link with its proof, and dated states | Postgres |

Vector search is an **optional capability** (`SupportsVectorSearch`) — a store without it degrades retrieval to lexical/chronological instead of breaking.

## Decoupled by an opaque `scope`

Every row is isolated by an opaque `scope` string. `cogno-engram` never interprets it — the **host** composes it (e.g. `"tenant/phone"`) and owns its meaning and any cross-scope aggregation. There is no `tenant_id`/`phone_id` in the schema; the substrate is reusable for any domain.

```python
from cogno_engram import InMemoryStore, MemoryRecord, RetrievalQuery

store = InMemoryStore()
session = await store.create_session(scope="acme/phone1")
await store.save_memory(MemoryRecord("acme/phone1", "preference", "likes oat milk", embedding=[...]))

hits = await store.load_memories(
    "acme/phone1",
    query=RetrievalQuery(text="what milk?", embedding=[...]),   # hybrid: vector + lexical + feedback
)
```

## `hypnos` — sleep-time consolidation (3-tier)

Named for the god of sleep: consolidation runs while a session "sleeps". As everywhere in Cogno, **engram provides the steps, the host runs the loop** — there is no daemon here: a loop this library ships (`retention.sweep_forever`, `tombstones.sweep_forever`) is a coroutine the host starts, or does not.

- **Tier 1 — `micro_consolidate`** — synchronous, per-turn, **LLM-free** (goal transitions, sentiment spikes, PII leaks, new-domain interest).
- **Tier 2 — `periodic_consolidate`** — async, every N turns, LLM extraction (+ KG relations).
- **Tier 3 — `consolidate_session`** — async, on session close/idle, holistic LLM pass (+ feedback-driven KG pruning).

## Install

```bash
pip install cogno-engram                 # core: ports + in-memory adapter (zero deps)
pip install "cogno-engram[postgres]"     # Postgres + pgvector adapter
pip install "cogno-engram[redis]"        # Redis buffer adapter
```

The Tier-2/3 consolidation drives an LLM through a `cogno-anima` `LLMBackend` (host-injected).

## Postgres + pgvector adapter

The reference adapter implements `MemoryStore` (hybrid retrieval = `0.60·vector + 0.40·BM25 + 0.05·feedback`) and `KnowledgeGraph` (recursive-CTE multi-hop walk) over one database. Call `ensure_schema` once for the idempotent DDL (tables + indexes; no alembic required — re-running it additively creates any new table via `CREATE TABLE IF NOT EXISTS`):

The high-volume tables (`turns`, `memories`, `turn_traces`) opt into `HASH(scope)` partitioning. `turn_traces` is a dedicated table holding one **opaque JSONB** trace per turn (`save_turn_trace` / `traces_for_session`) — the host composes it (e.g. the pipeline's NER/EGO signals for an audit view); engram never interprets it.

```python
import psycopg
from cogno_engram.adapters.postgres import PostgresStore, ensure_schema

async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
    await ensure_schema(conn)                 # CREATE TABLE/INDEX IF NOT EXISTS

store = PostgresStore(dsn=dsn, mask_pii=True)
hits = await store.load_memories("acme/phone1", query=RetrievalQuery(text="...", embedding=[...]))
```

**Any-term memory search (opt-in).** By default the word half of `load_memories` needs every word of the query in the memory, read through one dictionary (`ts_config`). With `memory_any_term=True` one word is enough:

```python
store = PostgresStore(dsn=dsn, ts_config="portuguese", memory_any_term=True,
                      memory_extra_ts_configs=("english",))      # the default extra dictionary
hits = await store.load_memories("acme/phone1", query=q, min_score=0.3)
```

The lexical score becomes the share of the query's words the memory carries, from 0 to 1, where the default is an unbounded `ts_rank_cd`: weights tuned for one do not carry over to the other. A word matches when any of the dictionaries finds it, and a word any of them calls a stopword, or `lexical.STOPWORDS` lists, is ignored. `adjust_feedback_score` keeps matching every word (`adjust_feedback_by_codes` matches none: it goes by what was shown). With text and no vector, a memory must match at least one word. The extra dictionaries are applied while the query reads the scope, so they need no migration, and their cost grows with the number of memories in the scope. `InMemoryStore(memory_any_term=True)` scores the same way on whole words, without stemming.

`min_score` works with or without the option. It compares the fused score (`0.60·vector + 0.40·lexical + 0.05·feedback` by default) and a missing signal counts as 0, so with default weights a query with text alone reaches 0.40 at most before feedback when any-term is on.

**One question at a time.** `RetrievalQuery(text=..., any_term=True)` asks for any-term in that question, also on a store that has the option off, and `any_term=False` asks for every word on a store that has it on. `None`, the default, is the store's own option. Both searches of both stores read it. `adjust_feedback_score` does not, because it writes to what it matches, and the dictionaries are always the store's.

**Nearest nodes under a scope filter — pgvector 0.8+ recommended.** One HNSW index serves every
scope of `knowledge_nodes`, and the scope and audience conditions are applied to what the index
returns; with the default `hnsw.ef_search` of 40, a scope whose nodes are all farther than 40 nodes
of OTHER scopes would come back empty. `find_nodes_by_embedding` therefore turns on pgvector's
ITERATIVE scan for its own transaction (`strict_order`, bounded by
`adapters.postgres.HNSW_MAX_SCAN_TUPLES` = 20 000 index tuples — the worst case, a scope that
never fills its `limit`, measured at ~40–47 ms at 768 dimensions). On a pgvector older than 0.8
the setting does not exist and the query runs as before. The memory search needs none of this:
it orders by an expression no vector index can serve and scans the scope exactly, so `memories`
has no vector index.

**Indexes an older version created.** `ensure_schema` ends by dropping the ones no query of this
library needs: `idx_memories_embedding`, and `idx_edges_source`, a copy of the first column of the
unique index on `knowledge_edges (source_id, target_id, relation)`. A plain index goes with
`DROP INDEX CONCURRENTLY` when the connection is in autocommit and outside a transaction. A
partitioned one, or a call made inside a transaction, takes an `ACCESS EXCLUSIVE` lock (until your
commit, if the transaction is yours), and a partitioned table stays locked while each partition is
waited for. Each wait for a lock ends after `adapters.postgres.RETIRED_INDEX_LOCK_TIMEOUT` (3 s). If
the database refuses the drop, for want of a lock or for any other reason, the index stays, the log
says `event=retired_index_kept`, and the next call tries again. If your own SQL orders `memories` by
the bare distance, create an index for it under another name.

This step needs a direct connection to Postgres. Behind a pooler in transaction mode the
`lock_timeout` set for the step can outlive it: the statement that puts the old value back may reach
another server session.

For scale, opt the high-volume tables into HASH(scope) partitioning (the generic
equivalent of the parent's LIST(tenant), with zero DDL per new scope):

```python
await ensure_schema(conn, partition_by_scope=True, partitions=8)
```

## Documents — published text, versioned, searched on demand

`DocumentStore` keeps text somebody WROTE to be read (a manual, a syllabus, a price list),
uploaded as Markdown or PDF. It shares no table and no read with memories or the graph. The
rules live in one module, `cogno_engram.documents`:

- **An opaque owner.** `owner_key` is to documents what `scope` is to the rest — the host
  composes it, engram never parses it — with the same subtree rule: `purge_owner_subtree("t1")`
  removes `t1` and every `t1/…`, never `t10`.
- **Opaque reader labels, no wildcard.** A document is published to `profiles`; every reader
  call (`search`, `readable_documents`, `read_served`) takes `profile` as a REQUIRED keyword
  and a blank one is refused. Only the SERVED version in state `ready` is ever read, unless a
  reader asks for an old one by its number (`read_version`, below).
- **One model per version, never mixed.** Every version records the `embed_model` label
  (`embed_model_label("ollama:nomic-embed-text:latest", 768)`) it was indexed with. A search is
  handed one vector plus that label; if any readable chunk has another label (a global model
  swap not yet re-indexed) or there is no vector, the whole search is lexical and says so with
  `kb_embed_space_unavailable` — never a cosine across models.
- **Raw scores in [0, 1], no floor.** `vector_score` (`1 − cosine distance`, cut to [0, 1], or
  `None` when not measured), `lexical_score` (Postgres: `ts_rank_cd` normalisation 32), and
  `score` = `0.6·v + 0.4·l` renormalised — `score == lexical_score` exactly on a lexical search.
  Ties break by `(document, version, ordinal)`. Which score is relevant is the caller's floor.
- **Versions swap atomically.** `ingest()` indexes in the background (extract → chunk by
  heading, ~2000 **characters**, 15% overlap, heading path on every chunk → embed → stage →
  swap); the previous version answers until the new one is ready and keeps answering if it
  fails. It returns the embedder's own usage (`embedding_tokens`, `embedding_calls`) and takes
  a `gate` (refuse before embedding: zero calls) and a `pace` (tokens per minute). The swap
  removes every OLDER version — its chunks and its stored original with it — and leaves ONE
  `superseded` tombstone naming them. Unless the store was told to keep some (below), there is no
  version history: after a swap the old original is gone (`get_original(version=old)` is `None`)
  and the tombstone is the record that it existed. A version whose commit arrives after a newer one
  was begun is removed the same way.
- **Or in two steps, when the cost must be confirmed first.** `prepare()` extracts, chunks and
  ESTIMATES, and parks the version in `awaiting_confirmation` — no embedder, no gate, nothing
  spent; a bad file fails HERE. `estimated_tokens` and `expires_at` (prepare's clock + 24 h) are
  persisted on the version. `commit()` claims the draft atomically (two confirmations embed it
  once), hands the gate that same estimate, embeds and swaps; a second commit is `unchanged`.
  `expire_drafts(now=…)` — the sweep a host runs on its tick — turns every unconfirmed draft
  past its expiry into `error`/`expired`, removes its draft and its stored original, and leaves a
  tombstone. `discard_draft(...)` does the same NOW, on the uploader's request (an upload made
  by mistake must not keep its original for a day), and only to a draft. `interrupt_stale(
  older_than=…)` — the other tick sweep — ends every `processing` version whose `claimed_at` is
  older (a crashed prepare, a commit that died after claiming its draft) as
  `error`/`interrupted`, so no version stays `processing` beyond its process. `ingest()` is
  `prepare()` + `commit()` back to back.
- **What an author marked as not to be told is never indexed.** `prepare(..., withhold=f)`, and
  `ingest` and `reindex` with it, hands the extracted text to `f` before it is cut, and cuts what
  comes back. `cogno_engram.marked.without_marked` is a ready one: a passage that opens with one of
  YOUR marks goes, to the end of its paragraph, of its list item or of its section, and a sentence
  quoted right after one of your orders («say only: «…»») is all that stays of it. An `f` that raises
  fails the version: the text is not indexed as it came. The stored original is whole.
  `docs/HOST_INTEGRATION.md`, «A passage nobody is to be told», has the rules and what an author has to
  know.
- **Every removal leaves a tombstone** (`tombstones(owner_prefix)`): ids, version numbers, when,
  who and why (`kind`; a `failed` one also carries the version's closed-alphabet `reason`) —
  never a title, a byte or a line of text.
- **What was extracted can be read back — the management view.** `version_text(owner_key,
  document_id, *, version=None, page=None, after=None, limit=50)` returns a version's chunks in
  order, each as `(ordinal, page, heading_path, text)` — the passage WITHOUT the heading path at
  its head (`chunking.chunk_text`, the inverse of what the chunker writes) — for the SERVED
  version (`version=None`) or a DRAFT in `awaiting_confirmation`, so the uploader can check the
  text BEFORE confirming its cost. Anything else (`processing`, `error`, a version the swap
  removed, another owner's document) is `None`. `page` filters by PDF page (ignored on a version
  without pages), `after` is an exclusive ordinal cursor (`has_more`/`next_after` continue it),
  and no call returns more than `VERSION_TEXT_MAX_LIMIT` (200) chunks. No profile: never on a
  contact's turn. It never reads the original.
- **What a reader may read WHOLE — the reader path.** `read_served(owner_key, document_id, *,
  profile, after=None, limit=50) -> KbServedText | None` returns the SERVED version of one
  document, chunk by chunk in `ordinal` order with the heading path off the text, for a turn that
  needs a document whole rather than its best passages. It applies THE reader filter on every
  call — this owner, `profile` among the published ones, the served version, `ready` — so an id
  echoed back (or invented) by a model reads nothing its reader could not have found. `None` for
  another owner, another profile, a document with no served version, a DRAFT, and an id that
  cannot exist — one answer for all of them. Same cursor and ceiling as `version_text`; never a
  draft, never an original. `version_text` stays the ADMINISTRATOR's read and must never be a
  contact's path. The chunks overlap; `chunking.join_passages(chunks, previous=None)` gives one
  passage per run of the same section and page with each repeated head removed — the inverse of
  the chunker's own overlap, beside it.
- **Old versions can stay, for whoever asks for one by its number.** A store built with
  `keep_old_versions=N` (0, the default, to `documents.MAX_OLD_VERSIONS`, which is 100) leaves the
  last N versions that were in use, each of them whole, and the swap removes only the rest. No
  table changes, and no read above gives one: not a search, not a list, not `get_original`.
  `read_version(owner_key, document_id, version, *, profile, after=None, limit=50) ->
  KbPublishedText | None` does, to whoever may read the document NOW. `in_use` says whether it is
  the version in use, `previous` is the number of the one behind it, and the dates are its own. To
  go back, publish the old text again: it is a new version. A re-index is not one, and leaves no
  copy behind. `delete_old_versions(owner_key, document_id, *, version=None, actor="") -> int` takes
  out one of them, or all. The port is `SupportsOldVersions`, apart from `DocumentStore`. Read
  [what it opens](docs/HOST_INTEGRATION.md#documents--the-host-decides-who-engram-keeps-what)
  before you turn it on.
- **Delete is immediate and leaves a tombstone.** The originals of every version go with it
  (they live in their own table, which no search joins); a job finishing after the delete
  writes nothing.
- **PDF extraction is not here.** `TextExtractor` is a structural Protocol; the PDF
  implementation (separate process, deadline, no network, text layer only) is in `cogno-vox`.

```python
from cogno_engram import InMemoryDocumentStore, embed_model_label
from cogno_engram.ingest import ingest

model = embed_model_label("ollama:nomic-embed-text:latest", 768)
docs = InMemoryDocumentStore()
doc = await docs.create_document("acme/secretary", title="Student guide",
                                 profiles=["GUEST"], media_type="text/markdown")
outcome = await ingest(docs, "acme/secretary", doc.id, data=markdown_bytes,
                       embedder=embedder, embed_model=model)
hits = await docs.search("acme/secretary", profile="GUEST", text="saturday hours",
                         vector=await embedder.embed("saturday hours"), embed_model=model)
```

The Postgres adapter (`PostgresDocumentStore`) adds six tables through `ensure_schema`
(`kb_documents`, `kb_versions`, `kb_chunks`, `kb_drafts`, `kb_originals`, `kb_tombstones`) —
additive; the two-step columns on `kb_versions` (`estimated_tokens`, `expires_at`) are added to
an existing table by the same catalogue-checked `ADD COLUMN` the edge columns use.

**Accents.** `ensure_schema(conn, ts_config="portuguese", unaccent=True)` builds the document
text search over a derived configuration, `cogno_portuguese_unaccent` (a copy of the base whose
non-ASCII word tokens pass through `unaccent` before the base's own stemmer), and
`PostgresDocumentStore(ts_config="portuguese", unaccent=True)` parses questions with the SAME
one — so «sabado» finds «Sábado», «Sábado» finds «sabado», and «Sábados» still stems to it. It
applies to `kb_chunks` only; `memories` keeps its configuration. **Changing `ts_config` or
`unaccent` on an EXISTING database does not re-index anything by itself**: `CREATE TABLE IF NOT
EXISTS` leaves the generated `tsv` as it was, words silently stop matching, and `ensure_schema`
logs `event=kb_ts_config_mismatch`. The migration is `rebuild_documents_tsv(conn, ts_config=…,
unaccent=…)`, which rewrites `kb_chunks` under an exclusive lock — an operator's step, not a boot's. `documents_probe(store, embed_model=...)` runs every read against
an owner that holds nothing, for a host's health check: a missing table or column fails it.
**A purge cannot reach the database's backups** — they keep an original until their own
retention expires; that retention is the operator's decision.

## Cards — which thing comes from which, and the proof of it

`CardStore` (`cogno_engram.cards`) keeps what a memory, the graph and a document cannot: which notice replaced which, or
the message that told us a fact. A card has a **key**, **dated states**, and **links** to other cards, which exist only
with a proof. Nothing in the library calls it unless you hand it one. It uses no model and no embedding, and it does not
search text.

```python
from datetime import datetime, timezone

from cogno_engram import CardField, CardKey, CardRelation, CardVocabulary, InMemoryCardStore

cards = InMemoryCardStore(CardVocabulary(                       # the words are yours: there is no default list
    fields={"notice": ("title",), "person": ("role",)}, authors=("clerk",),
    relations=(CardRelation("names", ("notice",), ("person",), ("role_line",)),)))
notice, kim = CardKey("acme/board", "notice", "times:2"), CardKey("acme/p-17", "person", "p-17")
day = datetime(2031, 3, 1, 9, 30, tzinfo=timezone.utc)

await cards.put("acme", notice, {"title": CardField("Summer times", "stated", "clerk")}, at=day)
await cards.link("acme", notice, "names", kim, proof="role_line", proof_ref="upload-7", by="clerk", at=day)
found = await cards.linked("acme", [kim], may_read=lambda key: key.scope.startswith("acme/"))
```

- **A wall.** A call begins with a `realm`, and takes no key from outside it, not even to read.
- **You say who may read.** Every read needs `may_read(key)`, and only `True` lets a card through. One that this reader may
  not see is left out, and no walk passes through it.
- **What is written stays as it is.** The same link again changes neither the proof nor the day of the first one, and
  nothing changes a state.
- **An answer that was cut says so**, in `found.truncated`.

`PostgresCardStore` keeps them in three tables of their own, which `ensure_cards_schema(conn)` creates and `ensure_schema`
does not. An erasure that comes while you are writing is yours to notice, at both ends of a link. How, the contract and the
thirteen reasons for a refusal are in [docs/CARDS.md](docs/CARDS.md).

### What each memory was made of

`cogno_engram.origins` writes cards of its own. Hand an `Origins` to a pass of `hypnos`, and every memory it
saves points at the last message that was read to make it. A memory that is said again gets one link more. A link that is
`exact` is the message it came from. Any other says by when it had been said, and which turns were read:

```python
from cogno_engram.origins import VOCABULARY, Origins, origins_of

cards = InMemoryCardStore(VOCABULARY)
await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=session_id,
                                  origins=Origins(cards, "acme", erased=erased_since_this_began))
found = await origins_of(cards, "acme", memories, may_read=lambda key: key.scope == scope)
```

The cards have keys and no text, no model is asked where a memory is from, and the rows of the memories stay as they are.
What a link proves, and the five things it does not know, are in [docs/ORIGINS.md](docs/ORIGINS.md).

### The card of a document — what it is, what it took the place of, and whom it names

`document_cards` has the words of one kind of card ready. Each version of a document gets a card: its title, when it was
sent, when it came into use, and what you say of it, with a link to the version before it and one to each person it names.

```python
from cogno_engram import document_cards

await document_cards.write(cards, "acme", document_cards.DocumentVersion.of(document, before=before), erased=erased)
found = await document_cards.find(cards, "acme", "the summer timetable", may_read=may_read, profile="GUEST",
                                  compare=True)
if not found.separates:                                         # two alike, or none: now search the text
    ...
```

- **The last version answers**, and the one before it comes along when you ask to compare.
- **An old version is for whoever could read it then** and may read the document now. Its card keeps the labels it had.
- **What nobody knows is not there.** A date that a document does not write is left out. It is never today.
- **No model is asked.** What one guessed is on the card as `predicted`, and a guess links nobody.
- **To write it again changes nothing**, and who was erased while it was being written stays erased.

Nothing calls it for you. What a host has to do is in [docs/DOCUMENT_CARDS.md](docs/DOCUMENT_CARDS.md).

## Edge curation — who asserted it decides whether it is spoken

A graph edge becomes a sentence the agent states about a person **as if it knew**. "Your son Pedro" is either a kindness or an invention, and nothing downstream can tell which — so the difference rides on the edge:

```python
GraphEdge(scope, "José", "Pedro", "PARENT_OF", attributes={"age": 8})            # asserted
GraphEdge(scope, "José", "Rex", "OWNS_PET", status="proposed")                   # waiting
```

| | |
| --- | --- |
| `walk()` | returns **`accepted` only**, and has no flag to say otherwise |
| traversal | a proposal is **skipped**, not merely filtered from the result |
| `format_graph_context` | repeats the filter at the last step before text |
| `pending_edges` / `set_edge_status` | the curation queue and the verdict |

The detail is what reaches the prompt, not just the store:

```
[Knowledge Graph]
- José --[PARENT_OF]--> Pedro (age: 8; note: joga futebol no sábado)
```

Bounded per edge and newline-flattened — the value comes from a person typing into an admin field, and a line break inside a bullet turns one fact into what reads as two.

The missing flag is deliberate: a walk feeds the prompt, and "show me the unreviewed ones too" is a curation question, not a retrieval one. Skipping the traversal is the half that is easy to miss — filter only the result and a proposal still decides what the walk can *reach*, leaking the same unverified claim one hop further away.

**Graph audience.** Every read that can return contact data takes a required `audience` keyword: `AUDIENCE_STAFF` for a tenant/staff read, `audience_for(identity_id)` inside a contact's turn. The filter is on the EDGE — `knowledge_nodes` is unique on `(scope, lower(label), node_type)`, so a node is one row per tenant and cannot carry it — and node visibility is derived from the edges the reader may see. `""` means unclassified: staff sees it, no contact does. Required, not defaulted, because with an optional argument forgetting it returns everything. `has_edges` is the one read with no audience: it answers the orphan question for `prune_orphan_nodes`, which deletes.

**One node per label (opt-in).** The unique index on `knowledge_nodes` includes the type, so the same label typed `OBJECT` by one extraction and `CONCEPT` by the next is two rows, and the second is usually left with no edge. Build the adapter with the option to keep one:

```python
kg = PostgresKnowledgeGraph(dsn=dsn, one_node_per_label=True)   # InMemoryGraph takes it too
```

| Stored | Arrives | Result |
|--------|---------|--------|
| same type | same type | updated, as always |
| any other type | `CONCEPT` | the stored node |
| only `CONCEPT` | a specific type | the stored node, promoted to that type |
| a specific type | another specific type | the stored node, keeping its type |
| `PERSON` or `ANIMAL` on either side | another specific type | two nodes |

On a node of another type the incoming attributes only fill gaps; a stored `identity_id` is never replaced. Labels are stored with their whitespace collapsed (`"Casa  Azul"` becomes `"Casa Azul"`), so look them up that way; plurals are different labels. It needs no migration and leaves rows stored before it alone: `fold_migration.merge_fold_collisions(conn, across_types=True)` plans their merge by the same rule and applies it with `dry_run=False`. A label that names a `PERSON` or an `ANIMAL` is only reported (`Merge.report_only`), never merged, unless `merge_people_and_animals=True` is passed as well.

`hypnos.periodic_consolidate(node_filter=...)` takes a `label -> bool` predicate for what should not become a node at all (a price, a date). A vetoed label takes its edges with it, and nodes no surviving edge links are not written.

`hypnos.periodic_consolidate(edge_rule=...)` decides what each extracted edge becomes. Pass a `RelationVocabulary` to accept a closed list of relations only, with the free names a model writes translated into it, the inverted ones turned around, and the pairs of node types a relation cannot link refused; or a function `EdgeCandidate -> EdgeDecision | None` of your own, which can also set the status, the confidence and the attributes. Attribute keys that begin with `_` are provenance: stored, never rendered. `relation_goal="..."` appends what the extraction is for to the system prompt. All three are opt-in, and with none passed the prompts do not change by a byte.

`hypnos.periodic_consolidate(propose_relations=True)` makes Tier 2 propose instead of assert. **Opt-in**, because flipping the default would silently empty the graph block of every host already running. It also takes a **predicate** — `propose_relations(source, target, relation) -> bool` — because "review everything or review nothing" is the wrong granularity: the edges that become a sentence about a PERSON ("your wife Maria") are a small, nameable class, while the rest ("the clinic accepts Unimed") are domain facts a walk should keep stating. All-or-nothing forces a host to choose between speaking unreviewed claims about someone's family and losing its whole knowledge block. Same seam as `edge_filter`. A predicate that raises yields `proposed`, never `accepted`, and one of the wrong shape (wrong arity, or `async`) is refused at wiring time rather than silently holding every edge. It receives the relation **as the model emitted it**, so normalise before comparing — a miss stamps the edge `accepted`, which fails open. Turning it on does **not** demote rows already `accepted`: `upsert_edge` only promotes, so existing edges keep being spoken until a host migrates them with `set_edge_status`. Re-asserting an edge merges its attributes and may *promote* a proposal, but never demotes a verdict — a review the next LLM pass could expire is a review nobody would do. `rejected` is **sticky**: `upsert_edge` cannot tell a deliberate correction from the LLM re-emitting the same edge, and it defaults to `accepted`, so promoting from `rejected` would resurrect every rejected edge on the next Tier-2 run. `set_edge_status` is the way back, and undoing a human verdict taking a human is the point.

`pending_edges` returns **oldest first** in both adapters: with a `limit` and no cursor, newest-first would make the oldest proposals — the ones a curator most needs to clear — permanently unreachable, and the queue would never drain.

## Maintenance (sleep-time upkeep)

Like `hypnos`, the host schedules; engram does the work — keeping the substrate
bounded and consistent over time:

```python
from cogno_engram import maintenance

await maintenance.prune_memories(store, scope, older_than=timedelta(days=180), max_confidence=0.75)
await maintenance.reembed_memories(store, embedder, scope)      # after an embedding-model change
await maintenance.prune_orphan_nodes(kg, scope)                 # drop edgeless graph nodes
```

### Memories that leave by age — `cogno_engram.retention`

`prune_memories` deletes in one scope; this decides which scopes, how much in one pass, and says
what it is about to do. It is **dry unless you say otherwise**: approve the number first.

```python
from cogno_engram import retention

would_remove, protected = await retention.sweep_once(store, scopes=["t1/u1"])     # deletes nothing

await retention.sweep_forever(store, list_scopes=lambda: retention.retention_scopes(store),
                              dry_run=False, days=180)         # armed, once a day, until cancelled
```

A pass visits the scopes it is given and no other: an empty list deletes nothing and a blank scope is
refused. Only the literal `dry_run=False` deletes; `None`, `0` or an empty setting is a dry run. Only
what is held at or below `max_confidence` may leave, and `protected` is how many old memories that
saved. A `days` that is not positive, or a ceiling that is not from 0 up to (and not including) 1, is
a `ValueError`. `max_per_pass` stops a wrong clock from taking the whole store: a scope with more rows
than that leaves in several passes, the oldest first, and each pass that stopped says how many are
left. Your own `MemoryStore` needs the `limit` of `delete_memories` for that.

Rows of your own go in as `companions=[retention.Companion("receipts", run)]`, where
`await run(dry_run=...)` answers how many went. A companion follows the MODE and nothing else: the
window, the ceiling and the cap are the memories', so its own limits live inside `run`.

### A purge that a late writer cannot undo — `cogno_engram.tombstones`

`purge_scope` is instantaneous and the writers are not: a turn's record commits after its reply, and
an idle session is consolidated half an hour later. A row that lands after the purge belongs to
somebody who asked to be forgotten. So the purge leaves a mark, and a writer asks before it commits:

```python
from cogno_engram import tombstones

await marks.mark(scope, purged_at=time.time())              # the purge, before it deletes

if await tombstones.purged_since(marks, scope, since=turn_started_at):
    return                                                  # this work began before the erasure
```

`since` is when the WRITER's work began, so somebody who comes back is remembered from the next
message on. A mark speaks for `ttl_s` (seven days). Marks that cannot be read do not stop a write,
and say so. `marks` is your store of them (`ScopeTombstones`: `mark`, `get`, `expired`, `forget`);
`tombstones.InMemoryScopeTombstones()` is the one for tests. Marking a blank scope is a `ValueError`.

### Can this database answer? — `cogno_engram.schema_probe`

A library that begins to read a new column needs a migration, and nothing forces it to have run.
The probe makes the reads a conversation makes, against a scope that holds nothing: empty is
healthy, an error is what a real turn would have met. It never writes and it never migrates.

```python
from cogno_engram import schema_probe

graph = await schema_probe.probe_graph_schema(kg, embedding_dim=1024, redact=hide_secrets)
schema_probe.report_graph_schema(graph)                       # one line, at the level it deserves

store = await schema_probe.probe_store_schema(memory, embedding_dim=1024, redact=hide_secrets)
schema_probe.report_store_schema(store)
schema_probe.enforce_store_schema(store, dsn=dsn, redact_dsn=hide_secrets,     # raises when stale
                                  migrate_command='python -m yourapp.migrate "$DSN"')
```

`ok`, `stale` (it answered and refused: migrate), `unverified` (nothing is known: no refusal) and
`absent`. `verdict.public` is a closed vocabulary, fit for an open health endpoint;
`verdict.detail` is for the log. **No connection string is in either.** The server's own words are
quoted, through your `redact` when you pass one. An error raised before the server answered is
reported by its class, and a text that looks like a connection string by its class and SQLSTATE.
`enforce_store_schema(..., skip=True)` starts anyway, and only the literal `True` does.
`refresh_graph_schema(app.state)` asks again while the answer is bad, less and less often.
`probe_documents_schema` and `probe_cards_schema` are the same for whoever wired one of those stores.

### What takes out of a graph — `cogno_engram.map_upkeep`

An extraction adds to the graph every day, and nothing it adds leaves by itself. This package cleans a company's graph
(simulate, apply, undo), holds each persona to a number of subjects, erases what one contact left, and takes a person's
verdict on one relation. The rows that will leave are copied, the copy is confirmed and the trail is written **before**
the first of them leaves, in one transaction: with no copy or no trail, nothing is deleted.

```python
import asyncio
from cogno_engram.map_upkeep import ProofRules, UndoRows, UpkeepRefused, erase_contact, said_together
from cogno_engram.map_upkeep.said import said_words

rules = ProofRules(media_mark=None)                 # messages hold only what people typed
said = [said_words("Ben Osei is my cousin", rules)]
said_together("Ada Quill", "Ben Osei", said, "Ada Quill", rules=rules)    # True: she is the one speaking
said_together("Carla Moss", "Ben Osei", said, "Ada Quill", rules=rules)   # False

try:
    asyncio.run(erase_contact(None, "acme", ["ada"], name="", copy=UndoRows("graph_copy"), trail=None, actor="kim"))
except UpkeepRefused as refused:
    print(refused.reason)                                                 # trail_missing
```

Every step raises `busy` when somebody is writing the graph, and `erase_contact` **returns** it: read the `state` of
its answer and ask again, because only a `complete` one is a person erased.

The order of a deletion, the carriers you bring and the wiring are in [docs/MAP_UPKEEP.md](docs/MAP_UPKEEP.md).

## The few memories one turn is given — `cogno_engram.recall`

Asking the store for five memories and filtering them afterwards leaves an empty place for each one dropped, and a sentence recorded twice takes two places. `recall` asks once for more than it will give, drops what your rule refuses and what was already said, and only then cuts:

```python
from cogno_engram import recall

memories = await recall.recall(store, "acme/phone1", q, limit=5, pool=40, keep=may_be_shown)
recall.lines(memories)                                 # ["keeps a copper lute [2026-03-09]", ...]
```

- **The rule is yours.** `keep(record)` says what may be shown. There is no default one: without it, every memory may be. It answers `True` or `False`, and `None` is a no. If it raises, `recall` raises, and any other answer is a `TypeError`: the promise of an `async` rule, or the text of a category, is always true and would show everything.
- **One word of the question is enough** to find a memory, whatever the option of the store, unless the query says `any_term=False`. When the query has a vector, `PostgresStore` looks only at memories that have one.
- **Only the `pool` is looked at.** A rule that refuses most of it leaves fewer than `limit`, so size the pool by how much your rule refuses.
- **Nothing is said twice.** A goal is one line, in the last state recorded: "Completed goal: X", without "Started goal: X" too. The same sentence is given once, the most recent: case, spaces, a full stop or an ellipsis at an end and quotation marks around it do not make another. An accent, a symbol, a sign or another order of the words does: "avó" and "avô", "C++" and "C#", "€50" and "$50" are two lines each. What `micro_consolidate` writes only to count (a domain, a kind of personal data, a frustration) is not given back. `recall.tidy(records)` does this alone, over records you already have.
- **Each with its day.** `recall.lines(records)` writes one memory on one line, with the day the store first recorded it, so an old value and the new one can be told apart. Its own line breaks become spaces and its square brackets round ones, so the day in square brackets is always the store's. The day is in UTC unless you pass `tz`, and `dated=False` leaves it out. It is not the last time the person said it: the same sentence said again keeps its first day, so an address given in January, changed in February and given again in March still reads January.

## Reranking

`load_memories` returns relevance-ordered candidates; `rerank` refines them with a two-pass pipeline before you inject the top-k:

```python
from cogno_engram import rerank, RerankConfig

candidates = await store.load_memories("acme/phone1", query=q, limit=20)
top = rerank(candidates, query_text=q.text, top_k=5)   # sim + recency-decay + category boost
```

`sim` is the memory's place in the list unless you pass `base_scores`; a store that returns its scores (next section) has them. `rerank_scores(...)` answers the numbers `rerank` orders by. Among scores that were measured, a `None` goes last, and so does a memory past the end of a shorter list.

Pass 1 is pure (`sim·0.60 + recency·0.25 + category·0.15`, half-life and boosts configurable via `RerankConfig`). Pass 2 is an optional **host-injected** cross-encoder callable `(query, [content]) -> [score]` — so cogno-engram ships no heavy ML dependency.

## Every result with its scores — `cogno_engram.retrieval`

`load_memories` and `find_nodes_by_embedding` answer rows. `load_memories_scored` and
`find_nodes_scored` answer the same rows in the same order, each with a `Hit`: what the search
measured about it. `find_nodes_scored` is not safe to expose to readers of mixed audiences until it
takes an `audiences` filter applied in the WHERE before the LIMIT.

```python
from cogno_engram import retrieval

asked = [await store.load_memories_scored(scope, query=q, limit=10) for q in (as_written, rewritten)]
rows = {found.hit.key: found.row for one in asked for found in one}

hits = retrieval.fuse([[found.hit for found in one] for one in asked], method="position")
decision = retrieval.decide(hits, floor=my_floor, limit=5)          # answered | partial | nothing
memories = [rows[hit.key] for hit in decision.shown]
```

| Field of a `Hit` | What it is | Compare it with |
| --- | --- | --- |
| `lexical` | the word score of the engine that searched | the same search |
| `vector` | the cosine similarity | the same embedding model |
| `coverage` | share of the question's content words in the text, 0 to 1 | any search |
| `score` | the number a floor compares, the same one as `min_score` | the same weights and model |
| `positions` | its place in each list it was fused from | nothing: a place only orders |
| `rerank`, `feedback` | what a reranker gave it, what likes added up to | the same reranker |

**`None` is "not measured", never 0.0.** A memory with no vector has `vector=None`, and a listing by
date has no score at all. The order is the store's own: with only words, or only a vector, Postgres
orders by that signal, so `score` may not descend.

**One path.** `fuse` puts lists together: two engines, two wordings of the question, two languages.
`"weights"` orders by the score and `"position"` by the places (reciprocal rank fusion); **the score is
the same in both**, so a floor means the same thing whichever orders. `apply_rerank` orders by a
reranker's numbers and keeps the score. `decide` says what is shown, which gate cut the rest and which
result was the best one cut. `search(items, question=..., embedding=...)` is the whole path over texts
you hold, with no store.

**A score is not a probability.** 0.8 does not mean "right eight times in ten". To say that of one of
your searches, keep its records, have a person mark about a hundred of them, and count the share of
right results in each band of score. It holds for that search, that embedding model and those weights,
and is counted again when one of them changes. Until then say "similar", never a percentage.

**The record.** `search_record(decision, tool=..., tools=..., scope=..., session_id=...)` is one search
as JSON for your trace: numbers, closed words and codes. No question, no text, no name, no raw id. It
is for the trace, with its access and its deadline, and never for a log.

**A like reaches what was shown.** `adjust_feedback_score` looks for memories again by the words of a
text, so it can move one nobody saw. `adjust_feedback_by_codes` takes the codes in the record of the
turn the person reacted to:

```python
codes = retrieval.shown_codes(records, scope=scope, session_id=session_id)
out = await store.adjust_feedback_by_codes(scope, codes, +1.0, session_id=session_id, shown=records)
out.adjusted, out.missing, out.refused
```

A code those records do not say was shown to this scope in this session is refused, and the row is
looked for inside the scope: a code says which row, not whose. Drop what you will not show BEFORE
`decide`, so that the record says what the person got. What the library leaves to you is listed in
[HOST_INTEGRATION](docs/HOST_INTEGRATION.md) under "What not to take for granted".

## Lexical relevance — `cogno_engram.lexical`

A retrieval that fetches by proximity always has a nearest, so it always returns something.
`cogno_engram.lexical` is the part that says whether what came back is ABOUT the question — and,
when nothing is, says *nothing relevant* instead of handing over the nearest noise:

```python
from cogno_engram import lexical

asked = lexical.variants(canonical_query, contact_text)      # the rewrite + the contact's words
pool = (lexical.graph_candidates(walks, limit=lexical.MAX_CANDIDATES + 1)
        + lexical.memory_candidates(records))                # your reads, your audience rules
decision, picked = lexical.decide(lexical.rank(pool, asked), failed=sources_that_broke)
payload = lexical.render(canonical_query, picked)            # each result under a citable id
```

* **One tokenizer** (`tokens` + `STOPWORDS`): the accent/case fold (`textfold.fold`, below),
  Portuguese plural fold, function words dropped. Hand the SAME callable to a ranking and to
  every floor over it.
* **One score** (`relevance`): the share of the question's meaning-carrying words a candidate
  carries, the better of the query variants; a one-hop inheritance along a graph walk
  (`HOP_DECAY`); a deterministic tie-break.
* **One floor** (`RELEVANCE_FLOOR`, a point on this lexical scale — the default was calibrated
  by a consumer over its own labelled set; pass your own) and a closed decision:
  `relevant | nothing_relevant | error | partial` — a source that broke is never reported as one
  that holds nothing.
* **Anchors — who the question is ABOUT** (`anchor`, `speaks_of_self`, `about`, `partial`):
  pass `decide(..., anchors=[labels])` with the entities the question names — and the asker's own
  label when `speaks_of_self(text)` — and, when NOTHING clears the floor, the graph edges whose
  SOURCE or TARGET carries an anchor's words (whole, in order, the tokenizer's fold) plus one hop
  on from them come back as `partial` instead of `nothing_relevant`; `render(..., decision=)`
  says the answer is partial. It exists because a question in the first person («meus horários»)
  and a long question about one person dilute the edge that answers them under the floor while it
  sits among the candidates. Anything that clears the floor is untouched, a broken source still
  answers `error`, and no anchors means the old decision exactly. Who the asker is, and which
  labels a reading of the question named, are yours.
* **Content-free ids** (`edge:<edge id>`, `mem:<id>`): what a reply cites and a trace may keep.
  A graph candidate is numbered by the STORE's edge id (`GraphEdge.id`), and that id is also its
  last tie-break — never its position in the walk, because a walk's row order is not a fact the
  data fixes (a prepared statement's generic plan returned the same edges in another order, and
  with many candidates tied on score the top-k followed the plan). An edge with no store id (in
  memory) keeps the positional `edge:<node>.<n>`; an anchor's own walk passes a variant other than
  `0` and an ordinal node id (`edge:a0.<n>`). The Postgres `walk()` itself returns its edges in a
  fixed order: the shallowest depth each was reached at, then the edge id.
* **A cost bound by count** (`MAX_CANDIDATES`): ranking is CPU on your event loop; over ~3 MB
  of section-sized candidates the capped ranking is ~16× cheaper than the uncapped one (~22 ms
  against ~350 ms on a quiet box). `tests/test_lexical_cost.py` proves the cap mechanically and
  asserts that RATIO, timed intercalated — never a number of milliseconds, which is the load's.
  The SIZE of each candidate is yours to cut.

It fetches nothing and decides nothing about who may read what — candidates arrive already
fetched with your audience and your scopes. Why lexical and not a vector distance: a floor over
a cosine is a number about the embedder, while the share of folded words is the same number in a
unit test and in production. The price is stated in the module: a paraphrase that shares no word
with the question scores zero.

### One fold — `cogno_engram.textfold`

`fold(text, *, punctuation=False, apostrophes=False, collapse_whitespace=False, strip=False)` is
the accent and case fold for every lexicon you compare against: NFKD → combining marks dropped →
`casefold`, in that order, idempotent over all of Unicode, with each consumer's extra step as a
keyword it has to SAY. Use it rather than a private copy — a copy that drifts moves a match with
no red anywhere. It is NOT a key fold: the graph's node identity is `folding.fold_label`, which
must agree with Postgres `unaccent` and deliberately differs.

Beside it, two normalisations that keep the case and are not for comparing: `nfkc(text)` (a display
name before its form is checked: «＠» becomes «@», «José» stays «José») and `ascii_keep_case(text)`
(a wire format that carries ASCII only: «São Paulo» goes out as «Sao Paulo»).

## Names — `cogno_engram.names`

A name is not an identity. `names` is one rule for turning what somebody typed into one of the
candidates you hand it, and it reads no store:

```python
from cogno_engram.names import Policy, search_name

people = [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral")]
search_name("dorvelo, serena", people).chosen.id       # "p1": the same words
search_name("Serina", people).outcome                  # "none": by default nothing is offered
found = search_name("Serina", people, policy=Policy(one_letter=True, cut=0.85))
found.outcome, found.options[0].label                  # ("ask", "Serena Dorvelo")
```

**`search_name`** is the one entry point, for people, groups, documents, products or anything else
that has a name: `"sure"` with the entry, `"ask"` with what it may be, or `"none"`. The caller's
`Policy` says how much a door accepts, and its default is the strictest. A look-alike (one wrong
letter, the same sound, close letters) can only be asked about: no policy chooses one. A number or a
lone letter that differs is another thing: «Class 2» is never offered for «Class 3», and a policy may
ask for such neighbours apart (`siblings`). The caller cuts the list by who asks BEFORE the call and acts
only on `chosen`. The rungs, the policy, what a caller must do, the score, the record for a trace and the
corpus every door runs (`cogno_engram.testing.name_cases`) are in [docs/NAMES.md](docs/NAMES.md).

The parts it is built from can be used alone:

```python
from cogno_engram import names

rooms = [names.Candidate("r1", "North Sales"), names.Candidate("r2", "South Sales")]
names.resolve_close("group", "north-sales", rooms)     # Resolved("r1", …): the same words
names.resolve_close("group", "nort sales", rooms)      # Close(…): propose the label, then ask
```

* **`resolve`**: a stable id wins; then a name by the EQUALITY of its set of words, never a subset,
  so «Ana» does not reach «Ana Beatriz Prado». Several matches are `Ambiguous`: ask which.
* **`resolve_close` / `close_matches`**: when nothing is equal, what is close, best first. It never
  answers `Resolved`: «Luis» and «Luisa» are close, and two people. The first 16 words of a search
  are compared, by their first 64 characters: a pasted message costs what a name does.
* **`resolve_said`**: `resolve_close` for a name that a MODEL wrote, read beside what the person typed.
  «Class 7» for a typed «Class 7 Morning» names another group that exists, and is asked about.
* **`names_written_in` / `written_span` / `single_written`**: which of these names a text wrote, as
  whole words, the longest winning.
* **`asked_and_left_out`**: what the sentence does with each of them. «North support, without Finance 2»
  asks for the first and leaves out the second; a name that may be either is in neither list.
* **`said_spelling`**: the accents and the case a translation dropped, from what the person wrote.
* **`one_letter_apart` / `same_sound`**: the two rules about ONE folded word. Both are reasons to ask:
  «Rafael» and «Rafaela» are one letter apart, «Hana» and «Anna» sound the same.

## Reading a graph

### One line per name — `cogno_engram.relations_grouping`

A walk returns one row per edge, so one name arrives many times. `group_edges(rows)` makes them one
line per relation, name, type and direction:

```python
from cogno_engram.relations_grouping import group_edges

for group in group_edges(rows):              # mappings or objects: relation, other, other_type, …
    for line in group.others:                # line.count edges, never a number of people
        print(group.relation, line.other, line.direction, line.count)
```

Two spellings are one name by `label_key`: the key the store itself is unique on
(`folding.fold_label`), plus whitespace. The relation is compared exactly, and the spelling shown is
one the graph holds. It is a read: nothing is merged or renamed.

### What is worth an edge — `cogno_engram.graph_durability`

A graph is for who is who, not for what is true this afternoon, and an extraction writes both. This
builds the `edge_filter` of `hypnos.periodic_consolidate`: a core that holds in any domain (a
relation that names a state, an end that is a date, an hour or a bare generic word) plus one veto per
module, which is yours, because what is perishable in a calendar is not what is perishable in a
ledger:

```python
from cogno_engram.graph_durability import make_edge_filter, make_ingestion_edge_filter

vetoes = {"calendar": lambda source, target, relation: "APPOINTMENT" in relation.upper()}
write = make_ingestion_edge_filter(("calendar",), vetoes)   # also refuses «R$ 50», «14/12», «client»
read = make_edge_filter(tuple(vetoes), vetoes)              # the module is not known yet: all of them
```

The registry is required: a filter composed without the vetoes looks like one that found nothing to
refuse. `is_non_entity(label)` is for writing only, and a caller that knows a label is a person must
not ask it («Domingo» is a name and a day).

### What a message names — `cogno_engram.graph_cited`

The nodes nearest a message's embedding always exist, so a block that starts from them always has
something to say. `cited_labels` answers the nodes whose label is WRITTEN in the message, and none
when it names nothing known:

```python
from cogno_engram import graph_cited

labels = await graph_cited.cited_labels(kg, scope, text, audience=audience, house=own_names)
walks = [await kg.walk(scope, label, audience=audience, max_depth=graph_cited.WALK_DEPTH)
         for label in labels]
edges = graph_cited.in_reading_order([w for w in walks if w][:graph_cited.MAX_STARTS])
```

Whole words, any case and accent, the longest label winning; `house` is the deployment's own names,
which a greeting uses without asking about them. The order is facts before what happened in a
conversation, the newest first, the named nodes taking turns.

## EngramBench

A self-contained quality harness (no DB, no model — deterministic) over the in-memory adapter, scoring the substrate's three jobs:

```bash
python3 cognobench.py                 # 5 deterministic dims: retrieval/buffer/consolidation/graph/lifecycle
python3 cognobench.py --only graph
python3 cognobench.py --min-score 100 # CI gate
# opt-in, model-dependent: hypnos Tier-2 extraction quality vs a real Ollama model
python3 cognobench.py --only llm_consolidation
# opt-in: the FULL edge-capture path (Tier-2 relation extraction → graph at kg_scope)
python3 cognobench.py --only graph_capture --model mistral:latest
# visualize every graph the bench built/captured as one self-contained HTML
python3 cognobench.py --only graph graph_capture --graph-html graphs.html
```

Dimensions: **retrieval** (hit@1, vector + BM25-only), **buffer** (sliding-window
retention), **consolidation** (Tier-1 micro), **graph** (multi-hop walk),
**lifecycle** (end-to-end: turns → Tier-1 → retrieval+rerank), and the opt-in
**llm_consolidation** (Tier-2 memory quality against Ollama) and **graph_capture**
(Tier-2 relation extraction against Ollama: hard invariants — no dangling edges,
valid confidence, session-tagged, graph rows only at `kg_scope` — plus soft
entity-connectivity checks). Case distributions are modelled on the parent's real
data (goal-heavy memories, BM25-dominant retrieval, NEEDS/PREFERS graph) — all
synthetic.

## The Cogno ecosystem

`cogno-engram` is one organ of **[Cogno](https://github.com/sudoers-ai)** — a family of
small, composable, Apache-2.0 libraries that together form a complete
conversational-agent platform. Each library owns a single concern and stays
infra-agnostic; a **host** assembles them into a running agent:

![The Cogno ecosystem](docs/assets/cogno-ecosystem.svg)

The open-source libraries are the organs; the **host is the body** that joins
them. Our reference host — `cogno-host`, with its `cogno-ui` dashboard — is the
private product layer, but it holds no special powers: everything it does rides
on the public seams documented in each library's `docs/HOST_INTEGRATION.md`, so
you can assemble a body of your own.

## Testing

```bash
pip install -e ".[dev]"
python3 -m pytest -q                   # unit + bench-smoke (Postgres tests auto-skip)

# Run the integration suites against real services. The Postgres suites pick their own
# destination — `engram_test`, on the server `COGNO_PG_DSN` names or on libpq's defaults —
# and skip when nothing is listening there. They DROP TABLE, so the database name is never
# taken from you: it is always `engram_test`. `ENGRAM_TEST_DSN` overrides the server, and a
# connection that does not certainly end in that database on this machine, or that ends in the
# very database `COGNO_PG_DSN` opens, is refused at collection (`tests/conftest.py`, `why_refused`).
docker run -d --rm --name engram-pg -e POSTGRES_PASSWORD=postgres \
    -e POSTGRES_DB=engram_test -p 5432:5432 pgvector/pgvector:pg16
docker run -d --rm --name engram-redis -p 56379:6379 redis:7-alpine
ENGRAM_TEST_REDIS_URL=redis://localhost:56379/0 \
    python3 -m pytest tests/test_postgres_integration.py tests/test_redis_integration.py -q
```

## What lives in the host (not here)

Business identity (`tenants`/`identities`), billing/token ledgers, persona/domain schemas, feedback *capture* (emoji → ±1), persona switching, OTP/rate-limiting, the store of the purge marks, and the consolidation **worker loop**. `cogno-engram` only knows `scope`, sessions/turns/memories, the graph, and the buffer — and, for documents, an opaque `owner_key`, opaque reader `profiles`, and the usage an ingestion spent (who pays for it, which profiles exist and which upload limits a plan has are the host's).

## License

Apache-2.0 © Sudoers AI
