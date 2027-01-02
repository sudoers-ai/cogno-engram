# Host integration

`cogno-engram` is the **memory substrate**. The *host* owns orchestration and
business identity; `cogno-anima` owns cognition. This guide shows how a host
wires the three together so a conversation can **perceive → route → execute →
remember**.

```
            ┌──────────── host (your code) ────────────┐
 user ─▶    │  scope = compose(tenant, user)            │
            │  ① recall:   memories = store.load_memories(scope, query)        │  ── cogno-engram
            │  ② cognition: ctx = anima pipeline(... + memories)               │  ── cogno-anima
            │  ③ persist:  store.save_turn(turn); buffer.push(turn)            │  ── cogno-engram
            │  ④ micro:    hypnos.micro_consolidate(turn) → save_memory        │  ── cogno-engram
 reply ◀─   │  … every N turns: hypnos.periodic_consolidate(...)              │
            │  … on idle/close: hypnos.consolidate_session(...)               │
            └───────────────────────────────────────────┘
```

## The boundary

| Concern | Owner |
| --- | --- |
| Perception / routing / execution / voicing | **cogno-anima** |
| Sessions, turns, memories, knowledge graph, short-term buffer | **cogno-engram** |
| Cards: keys, links with their proof, dated states (`CardStore`) | **cogno-engram** |
| The words of the cards, and who may read each one | **host** |
| The card of a document: its key, its links, and finding it by its words (`document_cards`) | **cogno-engram** |
| Who a document names, what a model says of it, and when its card is written | **host** |
| Sleep-time consolidation (the *steps*) | **cogno-engram** (`hypnos`) |
| The consolidation **worker loop**, cadence, billing | **host** |
| Retention: the pass and its loop (`retention`) | **cogno-engram** |
| Starting that loop, its window, and **arming** it | **host** |
| What a purge mark refuses, and the sweep of old marks (`tombstones`) | **cogno-engram** |
| The table of the marks, and asking before each write | **host** |
| Business identity (`tenant`/`user`), composing `scope` | **host** |
| Atomicity (when to commit / `session_lock`) | **host** |
| Feedback *capture* (emoji → ±1) | **host** (engram only honours it) |

## What the host provides

- A **`scope`** string per request — engram isolates every row by it (e.g.
  `f"{tenant_id}/{user_id}"`). It is opaque; engram never parses it.
- A **`cogno-anima` `LLMBackend` + `Embedder`** — passed into `hypnos`
  consolidation and used to embed memories. (duck-typed; engram imports neither.)
- The **orchestration**: recall → cognition → persist → consolidate.

## Recall: inject memories into cognition

Before running the pipeline, fetch relevant long-term memories and the recent
window, and feed them to the host's persona/context:

```python
memories = await store.load_memories(
    scope, query=RetrievalQuery(text=user_text, embedding=await embedder.embed(user_text)), limit=20)
top = rerank(memories, query_text=user_text, top_k=5)          # recency + category + (optional CE)
window = await buffer.window(scope, session_id, size=10)        # short-term episodic context
# → render `top` + `window` into the anima EGO/SUPEREGO prompts (host's job)
```

`PostgresStore(memory_any_term=True)` lets a question match a memory on any of its words, in the
configured language or in English, instead of on all of them; `load_memories(..., min_score=...)`
drops weak matches. Both are off by default. Check `getattr(PostgresStore, "memory_any_term", None)
is not None` before passing the option to an older version. One question can say it for itself, whatever
the store says, with `RetrievalQuery(..., any_term=True)` or `False`; `hasattr(RetrievalQuery, "any_term")`
says whether the version has the field.

**When some memories may not be shown.** Do not ask for five and filter after: each one dropped is a place
left empty, and a sentence recorded twice takes two. `cogno_engram.recall` asks the store once for a larger
`pool`, drops what your rule refuses and what was already said, and only then cuts to `limit`:

```python
from cogno_engram import recall

memories = await recall.recall(store, scope, query, limit=5, pool=40, keep=may_be_shown)
told = recall.lines(memories, tz=zone_of_the_contact)      # "keeps a copper lute [2026-03-09]"
```

The rule is the host's, and without `keep` every memory may be shown. It is a plain function, called once
for each memory of the pool, that answers `True` or `False`: do its I/O before. If it raises, or answers
anything else, `recall` raises, and the host decides what a turn does without its memories. It takes the whole
record, so a rule that takes a category and a text is wrapped first:
`keep=lambda m: may_be_shown(m.category, m.content)`.

What is given no longer has the sentences `micro_consolidate` writes only to count (`Interested in domain: …`,
`User exposed PII: …`, `User became frustrated.`). Where you count them, read them with `load_memories` and know
them by their names in `hypnos`: `INTERESTED_IN_DOMAIN`, `EXPOSED_PII` and `BECAME_FRUSTRATED`.

Two sentences that differ only in case, in spaces, in a full stop or an ellipsis at an end or in quotation
marks around them are one, the most recent. Any other difference keeps both: «Learns C++» and «Learns C#», and
also «São Paulo» and «Sao Paulo».

The line breaks of a memory became spaces and its square brackets round ones, so its text opens no second line,
does not begin with a label in square brackets and cannot write a day. That is all that is closed there. A line
is still what a person said, and it can begin with `# Rules`: it goes through your guard before a model reads
it. Say once to the model what the day in square brackets is, because nothing in the line does.

The day is the first time that sentence was recorded, and saying it again does not renew it. So the latest day
is the likely answer and not a certain one: an address given in January, changed in February and given again in
March still reads January, and a goal finished and then started again reads finished.

**With the scores, and a record of the search.** `load_memories_scored` returns the same memories in the
same order, each with what was measured about it (`cogno_engram.retrieval.Hit`):

```python
from cogno_engram import retrieval

started = time.monotonic()
asked = []
for query in queries:                                           # one per wording, or per language
    found = await store.load_memories_scored(scope, query=query, limit=10)
    asked.append([s for s in found if may_be_shown(s.row)])     # host: filter BEFORE deciding
rows = {s.hit.key: s.row for one in asked for s in one}
decision = retrieval.decide(retrieval.fuse([[s.hit for s in one] for one in asked]),
                            floor=my_floor, limit=5)
memories = [rows[hit.key] for hit in decision.shown]
trace.setdefault("searches", []).append(retrieval.search_record(
    decision, tool="recall", tools=MY_TOOLS, scope=scope, session_id=session_id,
    fusion="weights", variants=len(queries), langs=["pt", "en"],
    ms=int((time.monotonic() - started) * 1000)))
```

The host owns the floor and its calibration (a floor is a number measured on YOUR weights and embedding
model; a score is not a probability), the closed set of tool names, and what is filtered out before
`decide`. A source that raised is not a source that found nothing: do not decide without it as if it had
answered. The record goes in the trace and never in a log. Check
`isinstance(store, SupportsScoredSearch)` before calling an adapter of your own.

**What not to take for granted.**

- **A like is not checked against the turn, and a repeated one counts again.** The library checks
  that the records you pass say the memory was shown in this scope and session, and nothing else. Whether
  they are of the turn the person reacted to, and whether that person had already reacted, is for the
  host to know. Every call adds its step, and only the limits of a stored score (-10 to 10) stop the sum.
- **Memories and nodes are not on a common scale.** The `score` of a node is its cosine and the one of a
  memory is a weighted sum: with the default weights, a cosine of 0.5 and no word in common is 0.5 for a
  node and 0.3 for a memory. One floor does not serve both. Measure one for each source.
- **`decide` does not join lists.** Without `fuse` before it, a result that two lists brought is shown
  twice and takes two places of the `limit`.
- **Filtering nodes after the search leaks positions.** The store numbered its list before anything was
  dropped, so a gap in `positions` says that something was withheld and how near it was, and what was
  dropped used up the `limit`. What a reader may see has to be part of the search. For that reason
  `find_nodes_scored` is not safe to expose to readers of mixed audiences until it takes an `audiences`
  filter applied in the WHERE before the LIMIT.
- **`trace["searches"]` may be absent.** The trace is the host's: a turn that searched nothing has no
  list, and neither has one stored before the records were kept. Read it as an empty one.

## Persist + Tier-1 (every turn)

```python
turn = TurnRecord(session_id, scope, turn_n, user_text, response=reply,
                  goal=ctx.id_result.active_goal, goal_status=ctx.id_result.goal_status,
                  sentiment=ctx.intent.sentiment, domains=ctx.intent.domains,
                  pii_types=ctx.intent.pii)                      # host maps anima → flat signals
async with store.session_lock(scope, session_id):               # host decides when to hold it
    await store.save_turn(turn)
await buffer.push(scope, session_id, turn)
for m in hypnos.micro_consolidate(turn, prev_turn):             # LLM-free
    await store.save_memory(m)
```

To keep the message each one came from too, see [below](#what-each-memory-was-made-of).

## Sleep-time consolidation (host schedules)

```python
# every N turns (background)
await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=session_id,
                                  embedder=embedder, kg=kg)
# on session idle/close (the "janitor" loop — host owns the loop, engram does the work)
await hypnos.consolidate_session(store, backend, session=session, kg=kg, embedder=embedder)
```

A host that keeps ONE long-lived session per contact re-reads the whole thread on every idle
pass. To bound that read to what is NEW without losing the whole-conversation summary, pass:

```python
await hypnos.consolidate_session(
    store, backend, session=session, kg=kg, embedder=embedder,
    since=session.started_at,     # keep only turns at/after this instant (None = no cut, whole history)
    prior_summary=prior_summary,  # the summary of the turns BEFORE `since`, so the model can revise it
    known=recent_memory_contents) # what the host already holds, so it is not re-extracted
```

`since` narrows ONLY what the LLM reads and extracts — the host's `close_session` still stamps
`consolidated_at` on every turn up to `ended_at`, so erasure/idle bookkeeping is untouched. An
undateable turn is always kept. `prior_summary` and `known` add the only new bytes a model reads;
with both empty the prompt is byte-for-byte the historical one.

The assistant's replies are usually most of what the pass reads. One option shortens them:

```python
await hypnos.consolidate_session(store, backend, session=session, kg=kg, embedder=embedder,
                                 short_replies=True)   # only the value True turns it on
```

A reply longer than 305 characters reaches the model as its first 200 and its last 100, each with the
rest of its sentence (up to 120 more), with ` […] ` between them, and each turn's line of sentiment and
domains is left out. Never cut: what the person wrote, the goal of a turn and the replies of the last
two turns. The saved turns do not change, only what the model reads does. It goes with `since`,
`prior_summary` and `known`, and `periodic_consolidate` still reads every reply whole, for the insights
and for the relations.

What only the middle of an older reply said, and the person did not repeat, is lost to the pass, so
measure with your own model before turning it on. `tests/_measure_incremental.py` does it: it replays
invented conversations with the replies whole and short, and compares what each reading leaves in the
summary and in the memories. `non_inferior`, there, is the rule to decide by.

## A closed vocabulary of relations

A model names relations freely. The list a graph accepts is the host's; the mechanism is here:

```python
from cogno_engram import RelationType, RelationVocabulary

vocabulary = RelationVocabulary(
    [RelationType("WORKS_AT", {"PERSON"}, {"ORG", "PLACE"}),
     RelationType("TEACHES", {"PERSON"}, {"PERSON", "CONCEPT"})],
    aliases={"WORKS_FOR": "WORKS_AT"},            # same direction
    inverted={"EMPLOYS": "WORKS_AT"})             # the ends trade places

await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=sid, kg=kg,
                                  edge_rule=vocabulary,
                                  relation_goal="Learn who teaches what.")
```

A rule of the host's own takes an `EdgeCandidate` and returns an `EdgeDecision` or `None`; it can
call `vocabulary.resolve(...)` and count the reasons. Count the reason, never the free name: a model
may have written somebody's name in it. The order is `node_filter`, `edge_filter`, `edge_rule`,
`propose_relations`: the last one is asked about the decided relation. A rule sees the node type the
model DECLARED in the same answer, which may differ from the one already stored.

## What is perishable is yours to say

Pass `edge_filter=` to keep a booking or a payment from becoming a lasting fact. The core of the
filter is here; what is perishable in one of your domains is a function you register:

```python
from cogno_engram.graph_durability import make_edge_filter, make_ingestion_edge_filter

VETOES = {"calendar": is_perishable_in_a_calendar, "ledger": is_perishable_in_a_ledger}

await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=sid, kg=kg,
                                  edge_filter=make_ingestion_edge_filter(turn_modules, VETOES))
readable = make_edge_filter(tuple(VETOES), VETOES)     # on a read: the union of all of them
```

## Edge curation — the host owns the verdict

A graph edge becomes a sentence the agent states about a person **as if it knew**. So the host
decides what may be spoken, and engram enforces it:

```python
# an LLM extraction PROPOSES (opt-in; default is still assert, so nothing changes on upgrade)
await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=sid, kg=kg,
                                  # bool, or a predicate per relation: hold the ones that
                                  # become a sentence about a PERSON, keep domain facts
                                  # `accepted` so the staff block stays populated.
                                  # NOTE the `.upper()`: the predicate receives the relation
                                  # as the MODEL emitted it, unnormalised. Comparing it raw
                                  # makes `spouse_of` miss the set, and a miss stamps the edge
                                  # `accepted` — failing OPEN, on exactly the class this is
                                  # meant to hold back.
                                  # from cogno_engram import VALID_PROXIMITY_RELATIONS
                                  propose_relations=lambda s, t, r: (
                                      (r or "").upper() in VALID_PROXIMITY_RELATIONS))

# the host's curation UI reads the queue and writes the verdict
for e in await kg.pending_edges(scope):
    ...
await kg.set_edge_status(scope, "José", "Pedro", "PARENT_OF", "accepted")
```
### Migrating rows that are already `accepted`

Turning the predicate on changes what the NEXT extraction stamps. It does not touch what is
already stored: `upsert_edge` only ever promotes a status, so every proximity edge an earlier
run wrote as `accepted` stays `accepted` and keeps being walked, and `pending_edges` cannot even
list them (it lists proposals, which is exactly what these are not).

Migrating them is a deliberate act on live data. It is **reversible** — `set_edge_status(...,
"accepted")` puts any row back — and **idempotent**: `walk` returns only `accepted` edges, so a
second run finds nothing left to demote.

```python
from cogno_engram import AUDIENCE_STAFF, VALID_PROXIMITY_RELATIONS
from cogno_engram.types import EDGE_PROPOSED

async def demote_extracted_proximity(kg, scope: str, *, dry_run: bool = True) -> int:
    """Send the LLM-extracted proximity edges back for review. Returns how many were demoted.

    Only edges an EXTRACTION asserted are touched — `source_session` is non-empty for those and
    empty for anything a human or an admin API wrote, and a human's note must not be demoted by
    a migration. Run once with `dry_run=True` and read the count before running it for real.
    """
    seen, demoted = set(), 0
    after = None
    while True:
        nodes = await kg.scan_nodes(scope, audience=AUDIENCE_STAFF,
                                    after_id=after, limit=500)
        if not nodes:
            break
        after = nodes[-1].id
        for node in nodes:
            for e in await kg.walk(scope, node.label,
                                   audience=AUDIENCE_STAFF, max_depth=1):
                key = (e.source, e.target, e.relation)
                if key in seen:
                    continue                    # a walk reaches an edge from both endpoints
                seen.add(key)
                if e.relation.upper() not in VALID_PROXIMITY_RELATIONS:
                    continue                    # domain fact: the staff block keeps it
                if not (e.source_session or "").strip():
                    continue                    # a person wrote it; not ours to demote
                demoted += 1
                if not dry_run:
                    await kg.set_edge_status(scope, e.source, e.target, e.relation,
                                             EDGE_PROPOSED)
    return demoted
```

`scope` is the **tenant** scope the graph is written at (`tenant_of(...)` on the host side), not
the per-identity one. After it runs, the contact block goes quiet for those relations until
somebody reviews them — which is the point, and what makes it worth reading the dry-run count
first.

Three things the host does **not** have to remember:

* `walk()` returns `accepted` edges only and has **no flag** to say otherwise — a proposal is
  also skipped by the TRAVERSAL, so it cannot decide what the walk reaches;
* `neighbors()` and `get_node_context()` obey the same rule (an unreviewed edge still discloses
  its endpoint, and `NodeContext` hands both fields to one caller);
* `format_graph_context` repeats the filter at the last step before the text becomes a prompt.

`rejected` is **sticky**: `upsert_edge` cannot tell a deliberate correction from the LLM
re-emitting the same edge and defaults to `accepted`, so only `set_edge_status` reverses a human
verdict. Re-asserting merges `attributes` and may promote a proposal, never demotes one.

`pending_edges` returns **oldest first** so a bounded queue drains.

`count_nodes(scope, label=…)` answers "how many nodes carry this label" without paging. A host
anchoring anything on a node — *"this is the contact's own node"* — needs it: `walk` seeds on
`lower(label)` and `knowledge_nodes` has no unique constraint on `(scope, label)` alone, so a
label can name more than one node and the walk will expand from all of them.

`PostgresKnowledgeGraph(one_node_per_label=True)` stops new ones from appearing, except where a
`PERSON` or an `ANIMAL` shares its label with another specific type. `PostgresKnowledgeGraph.one_node_per_label`
exists (as `False`) on every version that knows the option, so a host can check before passing it.
Turn it on in every process that writes the graph: the per-label lock only orders writers that take
it.

## Documents — the host decides who, engram keeps what

`DocumentStore` (`cogno_engram.documents`) is the store for text a tenant publishes to its
contacts. The split with the host, piece by piece:

| Concern | Owner |
| --- | --- |
| Tables, versions + atomic swap, chunking, hybrid search, the model guard, tombstones | **cogno-engram** |
| `ingest()` — extract → chunk → gate → embed → stage → swap, returning the usage | **cogno-engram** |
| PDF text extraction (separate process, deadline, no network, text layer only) | **cogno-vox** (`TextExtractor`) |
| What `owner_key` is (e.g. `f"{tenant}/{persona}"`), which `profiles` exist, a reader's profile | **host** |
| Upload API/UI, the job runner (one at a time, never on a turn), plan limits | **host** |
| Writing `IngestOutcome.embedding_tokens` to the tenant's ledger; the budget `gate` | **host** |
| The tool that searches, its relevance floor, its description | the skill (cortex) |

```python
from cogno_engram import chunking, documents_probe, embed_model_label
from cogno_engram.adapters.postgres import PostgresDocumentStore
from cogno_engram.ingest import (TokensPerMinute, commit, discard_draft, expire_drafts, ingest,
                                 interrupt_stale, prepare)

docs = PostgresDocumentStore(dsn=DSN, ts_config="portuguese", unaccent=True)
# ...built by ensure_schema(conn, ts_config="portuguese", unaccent=True) — the SAME two values
model = embed_model_label(embed_spec(), embed_dimensions()) # the ONE platform embedder
owner = f"{tenant_id}/{persona_id}"                         # opaque to engram

# upload (API): the row exists at once, state `processing`
doc = await docs.create_document(owner, title=title, profiles=["GUEST"],
                                 media_type="application/pdf", max_documents=50)
# the job (background, never inside a turn)
out = await ingest(docs, owner, doc.id, data=pdf_bytes, embedder=embedder, embed_model=model,
                   extractor=pdf_extractor,                  # cogno-vox, extra `pdf`
                   gate=lambda n: budget.allows(tenant_id, n),   # refuse → zero embed calls
                   pace=TokensPerMinute(20_000))            # yield to live conversations
ledger.record(tenant_id, stage="kb_ingest", tokens=out.embedding_tokens)  # host's business

# …or in TWO steps, when the uploader must confirm the cost first
draft = await prepare(docs, owner, doc.id, data=pdf_bytes, embed_model=model,
                      extractor=pdf_extractor)              # no embedder, no gate: spends nothing
# draft.status == "awaiting_confirmation"; show draft.estimated_tokens, until draft.expires_at
done = await commit(docs, owner, doc.id, draft.version, embedder=embedder, embed_model=model,
                    gate=lambda n: budget.allows(tenant_id, n),   # n == draft.estimated_tokens
                    pace=TokensPerMinute(20_000))
ledger.record(tenant_id, stage="kb_ingest", tokens=done.embedding_tokens)
# on the host's tick: every unconfirmed draft past expires_at → error/expired + tombstone
await expire_drafts(docs, now=clock())
# …and every `processing` version whose worker is gone (claimed_at older than 30 min)
await interrupt_stale(docs, older_than=clock() - timedelta(minutes=30))
# the uploader withdraws a draft: its original goes NOW, not in 24 h
await discard_draft(docs, owner, doc.id, draft.version, actor=admin_id)  # "discarded"|"not_a_draft"|"missing"

# the admin's "view" (management path, no profile, never on a turn): the text as the assistant
# reads it — the served version, or a draft BEFORE its cost is confirmed
text = await docs.version_text(owner, doc.id, version=draft.version, page=None, after=None)
# text.state in ("ready", "awaiting_confirmation"); text.chunks[i].text has the path OFF;
# continue with after=text.next_after while text.has_more; None → nothing readable

# a turn (the reader path): profile is REQUIRED, and it is the reader's, not the model's
res = await docs.search(owner, profile=identity_role, text=original_text,
                        vector=query_vector, embed_model=model)
# res.degradations == ("kb_embed_space_unavailable",) → the search was lexical only

# …and a document WHOLE, on the same turn, by the SAME filter — never `version_text` here
served = await docs.read_served(owner, res.hits[0].document_id, profile=identity_role)
# None → not this reader's (or not served, or a draft, or no such id: one answer for all)
text = chunking.join_passages(served.chunks)   # one passage per section, the overlap said once
# continue with after=served.next_after while served.has_more
```

- **Health.** Call `documents_probe(docs, embed_model=model)` from `/health`: it runs every read
  the store serves against an owner that holds nothing, and raises what the database raises. A
  table or column the migration never created fails it — a test drops every column of every
  `kb_*` table in turn and requires the probe to fail. (The graph probe could not see the
  engram's `turns` schema once, and the janitor failed silently for days behind a green
  `/health`; this is the same check for these tables, owned here so it moves with the pin.)
- **Outline.** `readable_documents` fills `KbDocument.sections` — the section headings of the
  ACTIVE version, in document order, at the first `heading_path` depth with two distinct
  headings (at most `MAX_SECTIONS_PER_DOCUMENT`) — so a host can say what a document COVERS
  without a search. They are the tenant's text taken from the CONTENT, so sanitise them like
  titles before they reach a prompt, and treat them as possibly holding personal data (a title
  can be refused at upload; a heading inside the file never was).
- **Accents.** Pass `unaccent=True` (and the same `ts_config`) to BOTH `ensure_schema` and
  `PostgresDocumentStore` — the tables and the questions must fold alike, and the derived
  configuration name comes from the one function both call (`documents_ts_config`). Changing
  either on an EXISTING database needs `rebuild_documents_tsv(conn, ts_config=…, unaccent=…)`:
  the generated `tsv` is not recomputed by a migration re-run, and `ensure_schema` logs
  `event=kb_ts_config_mismatch` until it is. With no documents yet the rebuild is instant; do it
  in the same deploy that first sets the flag.
- **Migration.** `ensure_schema` creates the five `kb_*` tables (`CREATE ... IF NOT EXISTS`,
  additive). A host whose migration delegates to it gets them with no new step; a pin bump
  that includes this change needs that migration run on the live database before the first
  upload, like any schema change. The same holds for the columns added later by a
  catalogue-checked `ADD COLUMN` (`kb_versions.estimated_tokens`/`expires_at`/`claimed_at`,
  `kb_tombstones.reason`): `tombstones()` reads `reason`, so until the migration runs it — and
  `documents_probe` — fail on the old table.
- **Two steps.** `prepare` records everything the FILE can get wrong before anything is spent;
  `commit` is the only step that calls the embedder. `commit` outcomes a host must handle:
  `ready`, `unchanged` (a repeat — bill nothing: `embedding_tokens` is 0), `not_prepared`,
  `expired` (past `expires_at` and not yet swept — nothing changed), `error`, `deleted`,
  `superseded`. The expiry is the ENGRAM's rule: call `expire_drafts(docs, now=clock())` on the
  tick and read `KbVersion.state`/`reason`; do not re-implement the 24 h in the host.
  `pending_drafts(owner)` lists what waits for confirmation (no text). `discard_draft` is the
  privacy half of the same rule (condition (e): a delete takes effect at once): it applies to a
  draft only and answers `not_a_draft` for anything else — a served version is removed with
  `delete_document`, never by discarding. `interrupt_stale` is the second tick sweep: a
  `processing` version is judged by `claimed_at` (when it last entered `processing` — begun, or
  claimed by a commit), never by `created_at`, so a draft confirmed a minute ago is not ended
  for having been uploaded an hour ago.
- **Withhold.** `withhold=` in `prepare`, `ingest` and `reindex` keeps out of the index what an author marked:
  see «A passage nobody is to be told», below.
- **Purge.** A tenant purge calls `purge_owner_subtree(tenant_prefix)`: every document under
  the prefix goes, with the chunks and the stored originals of every version, and one
  tombstone per document (ids, versions, when, who — no title, no text). `prune_tombstones`
  bounds their retention. **Backups are out of reach:** a database backup keeps an original
  until the backup's own retention expires — record that in the operator's data policy.
- **Reading a version's text.** `version_text` is the management read behind a "view what is in
  this document" screen, and it answers what the ASSISTANT reads — the chunks, with their 15%
  overlap — not the original file. Readable: the served version and a draft in
  `awaiting_confirmation` (read from the draft itself: nothing is embedded to show it). `None`
  for every other version; to tell "exists or existed, not served" from "never existed", compare
  the number with `get_document(...).latest.version` — numbers are assigned increasing, never
  reused, and the latest attempt is never the one a removal takes (a test pins it). The passage
  comes with its heading path OFF (`KbTextChunk.text`); do not strip it in the host — the rule
  lives beside the chunker (`chunking.chunk_text`). `page` is the PDF page and is ignored on a
  version without pages; `after` is an exclusive ordinal cursor; `limit` is cut to
  `VERSION_TEXT_MAX_LIMIT`. Postgres reads the version and its slice in ONE snapshot
  (`REPEATABLE READ, READ ONLY`, no lock) and slices a draft's chunks inside the database. It is
  part of `documents_probe`.
- **Reading a document whole on a turn.** `read_served` is the READER's counterpart of
  `version_text`: the same chunks of the served version, the same exclusive `after` cursor and
  `VERSION_TEXT_MAX_LIMIT` ceiling, but it takes the reader's `profile` and applies the reader
  filter (the one string `_SERVED` that `search` and `readable_documents` use in Postgres, the
  one `_served` walk in memory) on EVERY call. That is what makes it safe to take a document id
  from a model's arguments: a forged id of another profile's document, another owner's, or a
  draft's reads `None`, exactly like an id that does not exist. It carries the document's
  `title` (the reader already sees it in `readable_documents`) and no management facts — no
  `state`, no `has_original`: it never asks the originals' table anything. Postgres reads the
  served version and its slice in ONE snapshot, as `version_text` does. It is part of
  `documents_probe`. To show the chunks as one text, `chunking.join_passages` removes the head
  each chunk repeats from the one before — only the head the chunker itself writes
  (`_tail(prev, overlap_chars)` followed by a joiner), so two sections that share a heading are
  never glued into one; pass `previous=` (the chunk before the slice) on a continuation.
- **Old versions.** With `keep_old_versions=N` on the store, a publication leaves the last N versions
  that were in use, and `read_version` gives one of them by its number, to compare it with what the
  document says now. Take the number from `previous`, beginning at the version in use, and never from
  a subtraction: an attempt that was never in use took a number too. Before you turn it on:
  - **Who reads the document reads its old versions.** The labels belong to the document. Opening it
    to one more label opens what it used to say as well: when that is not for them, delete the old
    versions first.
  - **What a new version leaves out is still in the old one.** When something must disappear, publish
    the new text and THEN call `delete_old_versions(owner, doc.id, actor=...)`, which takes them all
    out, or one with `version=`. Before the publication is too early: what is in use becomes an old
    version with it. Deleting the document, or a purge, removes them all as well.
  - **It takes room.** Each old version has its passages, its vectors and its file, which no read
    gives. Past N the oldest goes first, and only then is it in a `superseded` tombstone.
  - **Give the same N to every store you build.** It belongs to the object and not to the tables. A
    process that publishes with a smaller one removes the rest, and one that reads with 0 gives none.
  - **It begins when you turn it on.** What had been replaced is gone. With a smaller N, and with 0,
    the rest is hidden at once and still stored, until the next publication of that document or
    `delete_old_versions`.
  - **Before you go back to a library that does not know the option, remove them.** To it they are
    versions like any other: it gives their record and their file by the number, and an old file sent
    again answers `unchanged` while another one is in use. In Postgres, once nothing keeps them any
    more, and with no tombstone:
    `DELETE FROM kb_versions v USING kb_documents d WHERE d.id = v.document_id AND v.version < d.active_version;`
  - **Only what was in use is an old version**: not a draft, nor an attempt that failed or was
    overtaken, nor the copy that a re-index replaces, whose file is the same. The version in use then
    has the number and the dates of the re-index; its `sha256` is what says that the file did not change.
  - **Ask whether the library knows the option** before passing it to an older one:
    `getattr(PostgresDocumentStore, "keep_old_versions", None) is not None`.
- **The removal trail.** `tombstones(owner_prefix)` (newest first) is where every removal of a
  version's content is recorded — `deleted`, `purged`, `expired`, `discarded`, `interrupted`,
  `superseded` and `failed`. `superseded` is the commit's own: ONE per commit naming every
  version it removed (the versions the swap replaced, or a version whose commit arrived after a
  newer one was begun), with no actor — nobody asked for it, it is a side effect of an upload.
  With an actor, it is what `delete_old_versions` took out.
  `failed` is `fail_version`'s: the version ended in `error`, its chunks, draft and original
  went, and the stone carries the version's `reason` (the closed alphabet — never the detail a
  failure raised); `reason` is blank on every other kind. Only the SERVED version (and a draft
  or a version still being built) gives its original: a host that offers "download the
  original" offers it for those, and reads an older version's absence from the trail, never
  re-extracts it.
- **Model swap.** A global embedder change leaves every version on the old label; until it is
  re-indexed, searches are lexical and marked. `stale_documents(embed_model=new)` lists the work
  and `reindex()` rebuilds one document from its stored original.

### A passage nobody is to be told

An author may write in a document what the assistant must not tell. A prompt that asks the model to keep it is a
request, and a search still returns the passage. `withhold=` takes it out before the text is cut, so it is in no chunk,
in no heading path and in no estimate:

```python
from functools import partial
from cogno_engram.marked import without_marked

keep_back = partial(without_marked, marks=("KEEPSAKE",), says=("say only",))      # your words, in your language
draft = await prepare(docs, owner, doc.id, data=data, embed_model=model, extractor=pdf_extractor, withhold=keep_back)
```

| In the document | What is indexed |
| --- | --- |
| «The quay opens at nine. KEEPSAKE, tell no one: the lantern is under the step.» | «The quay opens at nine.» |
| the same, and then «Whoever asks, say only: «There is a lantern.»» | that, and «There is a lantern.» as a paragraph, without the order |
| «KEEPSAKE, tell no one:», «KEEPSAKE» alone, or a title as «KEEPSAKE — for the staff», and under it a paragraph, a list, a fenced block or a section | neither of the two |
| `- KEEPSAKE: the lantern` in a list | the other items |
| `## KEEPSAKE: the lantern` | nothing of the section, down to the next heading of its level or above |
| «a KEEPSAKE on the shelf», «Bread, KEEPSAKE: …», «keepsake» | the text as it came: after a word or a comma, or in lower case, it is no mark |

A mark counts at the start of a line, whatever signs or number stand before it, and after any sign that does not join
two words of a sentence: `. ! ? … : ;`, a dash, a bracket, an arrow, a tag, a bar of a table. In a fenced block it
counts wherever it stands. It is read as a reader sees it, so bold or spaced letters, an accent more or less and a line
broken in the middle of it change nothing. Where it is not certain that a passage ended, more goes, and never less.

**Any function from text to text will do.** A Markdown text is handed to it whole, and the pages of a PDF in one text,
each one ended by a form feed (`\x0c`), and it gives back as many. Then each bookmark's title is, alone: one that comes
back changed leaves the outline, with those under it. If the function raises, or answers anything else, the version ends
in `error` with `internal`, and nothing of it is indexed.

**What the author has to know:**

- The mark comes first. What stands before it in the paragraph stays: «The lantern is under the step. (KEEPSAKE)» leaves
  the step in.
- A warning that ends in a full stop is a whole passage. «KEEPSAKE, tell no one.» and the secret in the next paragraph
  leave the secret in. Write both in one paragraph, end the warning with «:», or mark the heading. A line in bold is a
  paragraph, not a heading: it takes the one block under it, and not the section.
- A passage of one line with no stop at its end is read as a title, and takes the block under it, also as the last item
  of a list. «KEEPSAKE: the lantern», or a full stop after it, ends there.
- The text of a PDF often has no blank line between two paragraphs, and then everything from the mark to the end of the
  document goes. `version_text` of the draft shows what stayed, before its cost is confirmed. In Markdown only the
  passage goes.
- In the text of a PDF a heading is a line like any other: what goes with a marked one is its paragraph. And where the
  extractor does write blank lines, a footer set apart by them ends the passage that goes on in the next page.
- The title of the document is not read.

**What the host has to do:**

- Choose as `says` orders that nobody writes to forbid: «say only», and not «say». With the bare verb, «never say: «…»»
  would let out the very sentence.
- Hand the same function to `reindex`. It starts from the stored original, which is whole.
- Cut again what was there before. A content that is served is `unchanged` when the same bytes are sent, so a
  document with a mark has to be deleted and uploaded again, or sent with another byte in it. A draft that waits for
  its confirmation is prepared again by another `prepare` of the same bytes.
- Where the store keeps old versions, call `delete_old_versions` once the new text is in use. The one it replaced is an
  old version now, with the passage in it, and `read_version` gives it as it was indexed, without asking your function.
- Treat the original as what it is: `get_original` has the passage.

`event=kb_text_withheld` says the document, the version and how many characters stayed out, and nothing else.

## Cards — the words, the reader and the erasure are yours

`CardStore` (`cogno_engram.cards`) says which thing comes from which: a notice and the one it takes the place of, a fact
and the message it was said in. The contract is in [CARDS.md](CARDS.md). Nothing here calls it unless you hand it over, so
what is yours is:

- **The tables.** `ensure_schema` does not create them. Call `ensure_cards_schema(conn)` from your migration, on the
  database where the cards live.
- **The words.** One `CardVocabulary` for each kind of business: its kinds, its fields, its relations with their proofs,
  and its authors. A model is an author in `guesses`: it writes `predicted` fields, and never a link.
- **The realm** is the tenant, and the `scope` of a card whoever it belongs to. Take the realm from the session and never
  from the arguments of a model.
- **Who may read.** `may_read(key)` is asked for every card, and must answer from what you already know: it is not
  `async`. Read the rights of the reader before, and close over them.
- **The erasure.** The purge of a contact or of a tenant calls `purge_subtree(prefix)` beside the ones of the other stores,
  and a writer that began before asks for BOTH ends of its link ([how](CARDS.md#erasing)).
- **What was cut.** Show `truncated` wherever you show the cards.

### What each memory was made of

`cogno_engram.origins` links every memory to the last message that was read to make it, and to each later one that says it
again. The contract, and what a link does not know, is in [ORIGINS.md](ORIGINS.md). Yours:

- **The words** of `origins.VOCABULARY`, in the vocabulary of your card store. With no other cards, it is the whole of it.
- **One `Origins` for each pass**, with the company as its `realm`, and `erased`, which reads the mark of `card.scope` with
  the moment that pass began, and raises when it cannot ([why](ORIGINS.md#erasing)). Hand it to `periodic_consolidate` and
  to `consolidate_session`.
- **The first tier.** In the loop after each turn, `await links.keep(store, m, TurnsRead.of([turn], THIS_TURN))` in the
  place of `store.save_memory(m)`. When the person is waiting, `save` now, and `link` in the background.
- **The memories you write yourself**, such as a note or a reminder, come from no turn. Save them as before.
- **The erasure** of a person calls `cards.purge_subtree(scope)` beside `store.purge_scope(scope)`.
- **The ids.** `store.save_memory` answers with the id of the row. A store of your own has to do the same.
- **What you say of a day.** «On» that day only when the link is `exact`, and «by» that day when it is not.

## The card of a document — the people, the model and the moment are yours

`document_cards` gives every version of a document a card that points at the version before it and at the people it names,
and finds a document by the words of its card, with no model. The contract is in [DOCUMENT_CARDS.md](DOCUMENT_CARDS.md).
Yours to do:

- **Call `write` after every `ready`** of `ingest`, `commit` and `reindex`, and after `set_profiles`. Read the version in
  use right before the job and hand it over as `before`: by it the card of a document that was indexed again moves to the
  new number. A job that stopped is run again.
- **Find the people by code.** A full name that is written in the text, and that one person has, becomes her key and the id
  of the passage. The library is given no name.
- **Ask the model outside of a turn**, once for each version, and read the document again before you write what it said: it
  goes on the card only when `sha256` is still the one it read. Everything it says is `predicted`.
- **Say who was erased.** `write` needs `erased(key)`. A delete leaves its mark first, then deletes the document, and then
  calls `purge_subtree(scope_of(owner, document))`. The purge of a person and the one of a tenant reach the cards too. And
  an old version that is taken out goes with its card, after a mark of its own:
  `remove(realm, [version_key(owner, document, number)])`.
- **Read the rights before you search.** `may_read` answers from the ids of `readable_documents`, read once for the turn:
  that is who may read a document now. `profile` is the label of the reader, and the card says whether it could read that
  version then. Both have to be true. So never take the number of an old version from anywhere but `found`:
  `read_version` asks only the first question.
- **When `found.separates` is `False`, search the text.** The card of what the search finds is one call away:
  `last(realm, [version_key(owner, hit.document_id, hit.version)], may_read=may_read)`. It is of the version in use, which
  the search has already given to this reader.

## Retention: start it dry, read the number, then arm it

```python
from cogno_engram import retention

task = asyncio.create_task(retention.sweep_forever(
    store, list_scopes=lambda: retention.retention_scopes(store), dry_run=not ARMED,
    companions=[retention.Companion("receipts", prune_receipts, rule="receipt_hours=24")]))
```

`event=memory_retention_started` says the mode, the window and every companion's own rule, and
`event=memory_retention_swept` comes on every pass, at zero too: a rule of months removes nothing for
months. `ARMED` is yours, and one for all the tables. Hand over a `bool`: only the literal `False` in
`dry_run=` deletes. The window, the ceiling and the cap are the memories' own, so `prune_receipts`
bounds itself. `event=memory_retention_capped` with a `left=` that grows from pass to pass means more
falls due in one interval than `max_per_pass` lets go. Do not hang the task on the consolidation loop:
a promise to delete that runs only when something else is switched on is not kept.

## Erasure: leave a mark, and ask before every late write

Implement `tombstones.ScopeTombstones` over a table with `scope` as its primary key. Three rules are
easy to lose in SQL: `mark` refuses a blank scope with a `ValueError`, it keeps the LATER instant
(`GREATEST(...)` in the upsert), and `forget` deletes by the list AND the cut
(`WHERE scope = ANY(%s) AND purged_at < %s`), because a new purge may rewrite a mark between the
finding and the deleting.

```python
from cogno_engram import tombstones as tb

with tb.turn_began(time.time()):                    # around the whole turn
    ...
    if await tb.purged_during_turn(marks, scope, path="registration", paths=MY_WRITERS,
                                   tenant_of=my_tenant_of):
        return                                      # logged: the path and the digest of the scope

task = asyncio.create_task(tb.sweep_forever(marks, ttl_s=tb.ttl_seconds(settings.mark_days)))
```

Mark BEFORE you delete. Work that a turn starts and does not wait for asks again, with the turn's own
`since`. Yours: the closed set of paths, how a tenant is read out of a scope, another digest if your
logs use one (`scope_sha=`), and `on_unavailable=` if you count degradations.

## Looking after the graph: the copy, the trail and the directory are yours

`cogno_engram.map_upkeep` deletes from the graph, so the host brings what makes a deletion answerable:

* **the trail** (`Trail`): `record(conn, entry)` writes who changed what, on the connection of the change, and answers
  the literal `True`; `marked_right(conn, scope)` gives back the relations whose last verdict was «right». Use the
  audit table you already have, in the graph's database: a line written elsewhere does not commit with the change. Do
  not swallow an error of the server there: the change is refused. What may fail goes in a savepoint of yours;
* **the copy**: `UndoRows("graph_copy")` is a table beside the graph. Put `expiry_rider(connect, copy, days=30)` on the
  loop of `tombstones.sweep_forever`, and give it to `erase_contact` on the route that erases a person: a clean-up made
  last week has a copy of what they told;
* **the directory** (`Directory`): the name of each contact, and how many full names are shared.

Show a refusal by its `reason`, a word of `REFUSALS`. The words are yours to write, and every one of them means that
nothing was changed. `busy` and `plan_changed` are worth trying again.

**An erasure RETURNS `busy`.** `erase_contact` answers an `Erasure`, and a route that only catches exceptions would take
«somebody was writing the graph» for done. Look at its `state`, ask again while it is `busy`, and keep the request open
until it is `complete` (`id_inside` and the name rule are the ones of [MAP_UPKEEP.md](MAP_UPKEEP.md#erasing-a-person);
without the two, what is written otherwise stays):

```python
for _ in range(3):
    erased = await erase_contact(conn, scope, [contact], name=name, copy=copy, trail=trail, actor=actor,
                                 search_name=search_name, id_pattern=id_inside(contact))
    if erased.state != "busy":
        break
```

`erased.kept_nodes` counts the shells: nodes of the person that a relation of another company hangs on. They have no
name, no attribute and no vector left, and are called `#` and their own id, so do not show them as people. Look at how
such a relation came to be: the store never writes one.

`GraphCleanup` and `GraphVerdicts` are what your doors call, `NightlyLimit.step()` one round of a loop of yours. The
wiring, piece by piece, is in [MAP_UPKEEP.md](MAP_UPKEEP.md).

## Health: probe the schema at start, and again while it is bad

`schema_probe` keeps one verdict per key on an object of yours. Arm it once; the health endpoint
then calls the refresh, which costs nothing while the verdict is `ok`:

```python
from cogno_engram import schema_probe as sp

state.graph_schema = await sp.probe_graph_schema(kg, embedding_dim=dim, redact=hide_secrets)
state.graph_schema_probed_at = time.monotonic()
state.graph_schema_reprobe_interval = sp.REPROBE_INTERVAL_S
state.graph_schema_lock = asyncio.Lock()
state.graph_schema_reprobe = lambda: sp.probe_graph_schema(
    kg, embedding_dim=dim, timeout=sp.REPROBE_TIMEOUT_S, redact=hide_secrets)
sp.report_graph_schema(state.graph_schema, note="The health endpoint serves this state too.")

verdict = await sp.refresh_graph_schema(state)       # /health: show verdict.status, verdict.public
```

The documents and the cards have the same three: `probe_cards_schema(cards)`, `report_cards_schema` and
`refresh_cards_schema`, under the key `cards_schema`.

Yours: the switch that skips the refusal (`skip=`, a `bool` you computed, because only the literal
`True` skips; and its name in `skip_switch=`), the migration command, and `hide_secrets`, which takes
a text and returns it without the password. Whether a stale
GRAPH stops the process is also yours; `enforce_store_schema` is for the store.

## Feedback-driven quality

The host captures reactions and writes the signal; engram honours it:

```python
await store.set_feedback(scope, session_id, turn_n, -1)         # host: emoji 👎 → -1
# Tier-2/3 then exclude disliked turns; consolidate_session prunes that session's
# KG edges; store.adjust_feedback_score() boosts/penalises hybrid ranking.
```

`adjust_feedback_score(scope, text, delta)` moves the memories that carry the words of `text`, shown or
not. With the search records of the turn in your trace, move the ones that WERE shown:

```python
records = trace.get("searches") or []                           # of the turn the person reacted to
codes = retrieval.shown_codes(records, scope=scope, session_id=session_id)
out = await store.adjust_feedback_by_codes(scope, codes, delta, session_id=session_id, shown=records)
```

Pass the session id the record was made with, in the same form: a code of another scope or another
session is refused and counted in `out.refused`. No migration is needed, and a turn with no record has
nothing to move.

## Relevance over what you retrieved — `cogno_engram.lexical`

Recall and graph walks fetch by PROXIMITY, so they always return something. When the host has to
say whether any of it is ABOUT the question — and say *nothing relevant* when none is — it
composes its own reads with the engine; engram never decides who may read what:

```python
from cogno_engram import lexical

asked = lexical.variants(canonical_query, contact_text)       # rewrite + the contact's own words
pool = lexical.graph_candidates(walks, limit=lexical.MAX_CANDIDATES + 1,
                                baseline_nodes=2)             # host: nodes its OLD path walks
pool += lexical.memory_candidates(records, limit=lexical.MAX_CANDIDATES + 1 - len(pool))
pool += my_own_candidates                                     # host: its documents, one per section
decision, picked = lexical.decide(lexical.rank(pool[:lexical.MAX_CANDIDATES], asked),
                                  failed=sources_that_raised, floor=my_floor)
```

The host owns: the reads (each with the reader's audience and scope), the SIZE of what it turns
into candidates (the count bound cannot see bytes), any wall-clock ceiling (ranking is CPU on the
host's event loop), and the floor's CALIBRATION — `RELEVANCE_FLOOR` is a default measured by one
host over its labelled set; a host with its own set pins the constant to what its set picks, so
an engram bump that moves the optimum is red on the host, at the bump. `tokens`/`STOPWORDS` are
the ONE tokenizer: hand the same object to every ranking and every floor over it.

## Folding text for a lexicon — `cogno_engram.textfold`

`textfold.fold` is the accent/case fold for every lexicon a host matches against (NFKD → marks →
`casefold`, the extra steps as keywords). A host that already had one should RE-EXPORT this one
(`from cogno_engram.textfold import fold`) and pin identity with `is`, rather than keep a copy in
step. It is not a key fold: node identity is `folding.fold_label`, which must agree with Postgres
`unaccent` and deliberately differs.

## Swapping adapters

The ports are infrastructure-agnostic. Dev uses the zero-dependency in-memory
adapters; production swaps the constructors only:

```python
# dev
store, buffer, kg = InMemoryStore(), InMemoryBuffer(), InMemoryGraph()
# prod
store = PostgresStore(dsn=DSN, mask_pii=True)
kg = PostgresKnowledgeGraph(dsn=DSN)
buffer = RedisConversationBuffer(redis_url=REDIS_URL)
```

A memory store of your own reads `RetrievalQuery.any_term` with `types.wants_any_term(query, default)`, where
`default` is its own option. One that does not read it answers as before.

See `examples/host_min.py` for a runnable host wiring anima + engram end to end.
