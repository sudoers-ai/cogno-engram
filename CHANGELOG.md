# Changelog

## Unreleased — what was read to make each memory, and the last message known to have said it

One module, one option in two passes, and an answer where there was none. With the option absent every pass reads, writes
and logs what it did.

### Added

- **`cogno_engram.origins`**: each memory points at the last message that was read to make it, with a link between two cards,
  and gets one link more when it is said again. A link that is `exact` is the message it came from: one turn was read. Any
  other says by when it had been said, and which turns were read. The cards have keys and no text, and no column is added.
  `Origins(cards, realm, erased=…)` links the memories of one pass, `TurnsRead.of(turns)` is what proves it, and
  `origins_of(cards, realm, memories, may_read=…)` reads it back. `VOCABULARY` has the words a card store needs for it.
- **`cards.Erased` and `cards.was_erased`**: the question of whoever writes a card long after the work began, `erased(key)`,
  and its answer. Only `True` and `False` are one. When nobody can answer after a link was written, it is taken back.
- **`origins=`** in `hypnos.periodic_consolidate` and `hypnos.consolidate_session`. The model reads the same with it or
  without it, and is never asked where a memory is from: what proves a link is which turns the code had read. A link that
  cannot be written never costs the memory. One line more for each pass, `event=memories_linked`, and
  `event=origin_not_linked` when something went wrong.
- **`MemoryStore.save_memory` answers with the id of the row**, the new one or the one that was there, in both stores. The
  record takes the id and the day of that row where it had none, and the memories that the two passes give back have
  their ids. A store of your own that answers `None` works as before, and gets no links.
- **`hypnos.only_counts(content)`**: whether a sentence is one that `micro_consolidate` writes only to count.

What a link does not know is in `docs/ORIGINS.md`. Two of the five: which of the turns said it, when more than one was read,
and that the person said it again, when the pass was told what is recorded and not to repeat it.

## Unreleased — a repeated commit does not take out the version in use

### Fixed

- **`commit_version` of the version that is already in use answers `ready` and changes nothing**, in both document
  stores, also while a newer version is being built. It used to take it for a late one: the version in use was removed,
  with a `superseded` tombstone, and the document was in no search until the newer one was committed. `ingest.commit`
  never got there, because it answers `unchanged` first. Only who calls the store directly did.

## Unreleased — the card of a document, and finding one by its words

One module more, and three calls and one argument more in the card store. Nothing in the library calls the module, no table
changes, and what was there answers as before, but for a list of more than 20 texts: a card now takes it.

### Added

- **`cogno_engram.document_cards`**: a card for each version of a document that came into use, in a `CardStore`. It has the
  title, the media type, the labels that may read it, when the file was sent and when the version came into use. The caller
  adds the day the document declares, its type, a summary and other names, each with its origin. What nobody knows is left
  out.
  - `DocumentVersion.of(document, text, *, before, owner)` takes the version in use from what the document store answers,
    and `describe(version, *, said, cites, by)` gives its card without writing it. A version is linked to the one it took
    the place of, and to each person it names, by the key the caller has for her and the passage where the name is.
  - `write(store, realm, version, *, erased, said, cites, by)` writes it. The same call is for a new version, a re-index,
    which moves the card to the new number with the moments it had, and other labels, and it may be repeated. It needs
    `erased(key)`, asked before and after: who is erased in the meantime is not written back, nor is a version taken out.
    It is the question of `cards.Erased`, read by `cards.was_erased`: with no answer before the writing nothing is written,
    and with none after it no card stays that was not there before. What another call linked to it does.
  - `find(store, realm, question, *, may_read, profile, compare, scope, words, floor, limit)` gives the documents whose card
    has the words of the question, each in its last version, with no model and no embedding. Its `verdict` says whether one
    is ahead (`one`), or the text has to be searched (`tied`, `none`, `cut`). Two documents of one name are `tied`, whatever
    their summaries say; a word that is in an alias or in the type of one alone does choose. `compare` brings the version
    before.
  - **A version is for whoever could read it then and may read the document now.** `may_read` answers the second half, and
    the labels on the card the first one (`could_read`), so to open a document to one more label does not open its past.
  - `VOCABULARY` has the words of these cards. `scope_of`, `version_key`, `document_of` and `one_line` are its helpers.
- **In `CardStore`**: `put` takes `keep`, the fields that stay as the last state has them, so two writers of one card lose
  nothing of each other. `rename` gives a card another `ref`, with its states and the links of both its sides. `keys` gives
  the keys of a kind, at most 10 000 of them, and `last` the last state of up to 1 000 cards. `cards_probe` sends the two
  new reads.

### Changed

- A store built on `CardStoreBase` has three methods more to write, `_rename`, `_keys` and `_last`, and its `_put` is given
  the fields to keep.
- A list in a field of a card takes 200 texts, and it took 20. A document that many may read has more labels than that, when
  a label is a pair such as `STAFF@DESK`, and it could have no card.

What a host has to do, and what an erasure leaves, is in `docs/DOCUMENT_CARDS.md`.

## Unreleased — an old version of a document can stay

One option more in both document stores, off unless asked, one read and one removal. Without the option every answer is
the one of before, byte for byte. With it or without it no table changes, so there is nothing to migrate.

### Added

- **`keep_old_versions`**, in `InMemoryDocumentStore` and in `PostgresDocumentStore`: how many of the versions that a
  publication replaces stay, from 0, the default, to `documents.MAX_OLD_VERSIONS` (100). They are the last ones that
  were in use, and each of them is whole; the rest goes as it always did, with its `superseded` tombstone. No read that
  was there gives one: not a search, not a list, not `get_version`, not `get_original`. A delete and a purge remove them
  all.
- **`read_version(owner_key, document_id, version, *, profile, after, limit)`** gives one version by its number, to
  whoever may read the document now, as a `KbPublishedText`: its text, its dates, whether it is the one in use, and the
  number of the one behind it. Everything else is one `None`. It never opens a file.
- **`delete_old_versions(owner_key, document_id, *, version, actor)`** takes old versions of one document out now, all of
  them or one, and answers how many went. It is for what must disappear from the past as well, and it never touches the
  version in use. Its `superseded` tombstone is the only one with an actor.
- **`SupportsOldVersions`** is the port of the three, apart from `DocumentStore`: a store written before it still
  satisfies that one, and `documents_probe` asks the new read only of a store that has it.

What to decide before turning it on is in `docs/HOST_INTEGRATION.md`, under «Old versions»: who reads the document reads
them too, and what a new version leaves out is still in the old one until `delete_old_versions`.

## Unreleased — cards that point at each other, each link with its proof

One port more, with its two stores, and one module. Nothing in the library calls them, `ensure_schema` does not create
their tables, and nothing that was there answers differently.

### Added

- **`cogno_engram.cards`**: cards with a key, with dated states, and with links to other cards, which exist only with a
  proof. They keep what a memory, the graph and a document cannot: that one thing replaced another, or came from it. The
  words are `CardKey`, `CardField`, `CardState`, `Card`, `CardRelation` and `CardVocabulary`. The last one has the closed
  lists of the caller, and there is no default one: the kinds with their fields, the relations with what may prove them,
  the authors, and the authors whose word is only a guess.
- **The port `CardStore`**, and `InMemoryCardStore(vocabulary)`. `put` writes a state, and nothing when it says what the
  last one says. `link` goes from the new card to the old one, and a second one like it changes nothing. `cards`,
  `history` and `linked` read. `remove` and `purge_subtree` take out cards, with every link to or from them.
- **The `realm` is a wall**: a call begins with one and takes no key from outside it, not even to read.
- **Every read needs `may_read(key)`**, and there is no default. No card is asked about twice. Only `True` lets one
  through, an answer that is not a bool raises a `TypeError`, and no walk passes through a card this reader may not see.
  `cards` gives no bare key, which would tell whoever may read it that some other card points at it.
- **`Found(items, truncated)`** is what every read answers, so an answer that was cut says so.
- **`CardRefused`**, a `ValueError` whose `reason` is one of thirteen words (`cards.REASONS`). Its message is that word
  alone, without the value. Every one of them is in `docs/CARDS.md`.
- **`PostgresCardStore(vocabulary, dsn=…)`, or `pool=…`**, over `card_keys`, `card_links` and `card_states`, which
  **`ensure_cards_schema(conn)`** creates. They need no other table, and may live in a separate database.
- **`schema_probe.probe_cards_schema`, `report_cards_schema` and `refresh_cards_schema`**, and `cards.cards_probe`, which
  sends every read of a store, about an empty realm.

An erasure that comes while you are writing is yours to notice: `docs/CARDS.md` shows how, for both ends of a link.

## Unreleased — the name a model wrote is checked with the one that was typed

One function more in `cogno_engram.names`. Nothing that was there answers differently.

### Added

- **`resolve_said(kind, query, directory, *, said, kind_words=(), taken=())`**: `resolve_close` for a name that a model
  wrote, with the person's own message as a second witness. A model that writes «Class 7» for «Class 7 Morning» names
  another group, one that exists, and a lookup by that name alone is sure of the wrong one. Now another name typed
  whole, that contains the model's or is inside it, makes it `Ambiguous`; a name the model only came near to is
  `Resolved` when it was typed whole; and when the model's is nobody's, the only name that was typed is the answer
  (only proposed when the entries are people), unless the sentence leaves it out. Two names that look the same, because
  one has a mark that nobody sees, are two, and are asked about. The four answers are those of `resolve_close`.
- `kind_words` are the caller's words for what the thing is («the group Sales»), and `taken` the names that other
  requests of the same message have; one typed name is still not two requests. A message of more than `MAX_SAID_WORDS`
  words is not read, and then nothing is `Resolved`. The rules, and what it does not see, are in `docs/NAMES.md`.
## Unreleased — the few memories one turn is given

One field more in `RetrievalQuery`, and one module that nothing in the library calls. Nothing that was there answers
differently: with the field absent both stores send the statements of before, byte for byte.

### Added

- **`RetrievalQuery.any_term`**: whether one word of the question is enough to find a memory, said by the question.
  `None`, the default, is the store's own `memory_any_term`; `True` or `False` is this question's, whatever the store
  says. `load_memories` and `load_memories_scored` of both stores read it, by one rule (`types.wants_any_term`).
  `adjust_feedback_score` never does: it writes to what it matches.
- **`cogno_engram.recall`**: `recall(store, scope, query, limit=5, pool=40, keep=None, weights=None)` gives the best
  memories among those that may be shown. It asks the store once, for `pool` rows, where one word of the question is
  enough unless the query says otherwise; it drops what the caller's `keep` refuses, and only then cuts to `limit`. What
  is dropped leaves no empty place. There is no default rule. One that raises makes `recall` raise, and so does one that
  answers something other than `True`, `False` or `None`, as an `async` one does: it would always be true.
- **`recall.tidy(records)`**, pure, which `recall` runs between the filter and the cut, so that nothing is said twice:
  one goal is one line, in the last state recorded; the same sentence is given once, the most recent; and what
  `micro_consolidate` writes only to count is not given back. Case, spaces, a full stop or an ellipsis at an end and
  quotation marks around it do not make another sentence. An accent, a symbol, a sign or the order of the words does.
- **`recall.lines(records, dated=True, tz=timezone.utc)`** writes each memory on one line with the day the store first
  recorded it, «keeps a copper lute [2026-03-09]». Its own line breaks become spaces and its square brackets round
  ones, so its text opens no second line and writes no day. The day is the one of `tz`, never of the machine, and it is
  not the last time the sentence was said: the stores do not renew `created_at` when it comes back.
- **The six sentences `micro_consolidate` writes have a name in `hypnos`**: `STARTED_GOAL`, `COMPLETED_GOAL`,
  `ABANDONED_GOAL`, `BECAME_FRUSTRATED`, `EXPOSED_PII` and `INTERESTED_IN_DOMAIN`. It writes the same text as before.

### Fixed

- **`InMemoryStore(memory_any_term=True)`** answers a query that has a vector and `None` for `text`, as `PostgresStore`
  does, instead of raising.

## Unreleased — a passage an author marked as not to be told stays out of the index

One parameter more in `ingest`, one new pure module, and one fix. Without the parameter every chunk, estimate and log
line is the previous one.

### Added

- **`withhold`** in `ingest.prepare`, `ingest.ingest` and, through them, `ingest.reindex`: a function of the caller, from
  text to text, applied to what was extracted before it is cut. What it leaves out is in no chunk, in no heading path
  and in no estimate. The title, the stored original and its sha are not touched. The pages of a PDF go to it in one
  text, each ended by a form feed, so a passage that crosses a page is read whole, and a bookmark it changes leaves the
  outline.
- **It fails closed.** When `withhold` raises, or answers no text or another number of pages, the version ends in `error`
  with `internal`. The text is never indexed as it came.
- **`marked.without_marked(text, marks=…, says=…)`**: a passage that opens with one of the caller's marks goes, to the end
  of its paragraph, of its list item or of its section, with the block it announces. A mark is read as a reader sees it.
  A sentence quoted right after one of the caller's orders stays, alone. The library knows no mark, no order and no
  language.
- Log event `kb_text_withheld`, listed in `LOGGING.md`.
- `docs/HOST_INTEGRATION.md`, «A passage nobody is to be told»: the rules, what an author has to know, and what a host
  does with the documents that are already served, which are not cut again by themselves.

### Fixed

- **What a commit serves is the draft it claimed, and nothing else.** `claim_draft`, in both stores, also removes the
  chunks that an earlier attempt at the same version had staged when it died. They were served with the new ones
  wherever the new ones were fewer.

## Unreleased — the consolidation of a session can read shorter replies

One option more in `hypnos.consolidate_session`. Nothing that was there changes: with the option absent every prompt is
byte-for-byte the previous one.

### Added

- **`short_replies`** in `consolidate_session`: with `True`, and with no other value, a long reply of the assistant
  reaches the model as its first 200 and its last 100 characters, each with the rest of its sentence, with ` […] `
  between them, and the line of each turn's sentiment and domains is left out. What the person wrote, the goal of a
  turn and the replies of the last two turns are never cut, and the saved turns are not touched. It goes with `since`,
  `prior_summary` and `known`. `periodic_consolidate` still reads every reply whole.
- **`REPLY_HEAD`, `REPLY_TAIL`, `REPLY_SENTENCE` and `WHOLE_REPLIES`** in `cogno_engram.hypnos`: the sizes of the cut.
- `tests/_measure_incremental.py` measures what a model loses with it, and `non_inferior` there is the rule to decide
  by. No model has been asked yet: measure with yours before turning it on.

## Unreleased — a name that a sentence leaves out is told from the one it asks for

One function and one table more in `cogno_engram.names`. Nothing that was there answers differently.

### Added

- **`asked_and_left_out(text, names)`**: the names a text wrote, in two lists. «North support, without counting
  Finance 2» asks for the first and leaves out the second. A name after a pause, where the list of what is left out may
  have ended, is in neither: the caller asks. A comparison («spent less in») and «more or less» leave nothing out.
- **`LEAVES_OUT`**: the words that leave a name out, in Portuguese, Spanish and English.
- The phrases that leave a name out only with the words around them: «everything but A», «apart from A», «other than A»,
  «com exceção do A», «quitando A», «no quiero A», «leave A out» and its like in the three languages. The same words
  that leave nothing out keep their reading: «I like A but B is cheaper», «nothing but A», «don't leave A out», «no, A»,
  «don't exclude A», «nothing except A», «not only A».
- A colon or a parenthesis before the name («except: A»), a noun between («sem o time A»), «&» and «and also» between two
  names, «don’t» with any apostrophe, and names with an `@` or an accent for an apostrophe. `docs/NAMES.md` lists what is
  still read the wrong way, and why.

## Unreleased — portraits of a person, written by a model and refused by code

A new sub-package, imported by its path. Nothing that was there changes, and nothing in it runs by itself.
The contract is `docs/PORTRAITS.md`.

### Added

- **`cogno_engram.portraits`**: `RelationPortraits` writes one paragraph about who a person is related to, from the
  edges of the graph, and `ProfilePortraits` how they communicate, from the signals noted on their turns. The model, the
  prompts, the words of each language and the ledger are the caller's.
- **What is missing or cannot be read is a «no»**: the role (`may_read`), the quota and the guard of what a person wrote
  are asked on every request. `None`, an exception or any answer but the one expected refuses, or keeps the text from
  the model. The stand-ins that allow everything have a name: `any_role`, `no_quota`, `as_written`, `unmetered`.
- **The paragraph may not add anybody it can see**: a run of capitals has to be a run of words of one label the model
  was sent, and a relation one the facts hold. It is checked as it will be read, with the capital of each sentence, and a
  capital anywhere in a word makes it a name. Not seen, and the contract says so: a name in lower case inside a sentence
  or in letters with no capitals, what is said with words of no table («and she steals»), a negation, a relation told
  the wrong way round, and an accusation typed as a name, which is told as one. A refused answer is replaced by a
  paragraph that code writes from the same facts, with the names and not the marks of the guard, and `written_by` says
  who wrote it.
- **A profile is whole or is nothing**: every section, each a text, with no figure that is not in the data, no word of a
  diagnosis and no personal data. `take_incomplete` and `take_flagged` accept less.
- **An address, a link or a tag refuses a portrait**, whatever the options say: an `@`, `//` or `:/`, `www.`, a domain
  with a path, a link of markdown, a `<`, and a character written by its name or its number, also in wide letters or
  with a character of no width inside. Not refused: a domain with nothing after it and an address spelled in words.
- **No portrait holds the thinking of a model**, also when the JSON of the answer had it escaped.
- **A portrait is kept in memory only**, for a day at the most (`PortraitShelf`), under its company, its person and the
  SHA-256 of the exact text the model was sent: a recap that was erased is told no more. What was kept is checked
  for personal data again for each reader.
- **`find_pii` is asked of both portraits.** A paragraph with a telephone number is refused, and so is one nobody could
  check: the one of code takes its place, without the names that hold one.
- **A refused answer is remembered for `fresh_every_s`**, so asking again at once is not paid for again. Every answer of
  a model is told to `on_usage`, also one that comes while the person is being forgotten.
- **`stored_history` counts the turns of the person**, and not the ones under their scope. When it stops looking before
  it has as many as it was asked for, `withheld` says `turns:cut`.
- **`forget_person` answers one of three states**, and is true only when it is `complete`. The requests that are going
  are registered on the shelf, so one that any engine over it was writing is stopped, ends as `forgotten` and keeps
  nothing.
- Log events `portrait_gate_failed`, `portrait_model_failed`, `portrait_answer_refused`, `portrait_usage_lost` and
  `portrait_forget_incomplete`, listed in `LOGGING.md`.

## Unreleased — taking out of a knowledge graph what should not be there

A new sub-package, imported by its path, and nothing in it runs by itself. The contract is
`docs/MAP_UPKEEP.md`. Of what was there, only the locks of the graph's `purge_scope` change.

### Added

- **`cogno_engram.map_upkeep`**: what takes rows out of a graph that is already stored. `cleanup` (simulate,
  apply with the code of the simulation, undo), `limit` (how many subjects each persona keeps, once a night per
  company), `purge` (everything one contact left, and a list of audiences somebody read),
  `verdict` (one person says a relation is right or wrong), `said` (what one message of a person proves),
  `preview` (a count that changes nothing) and `undo_rows` (the copy, in a table beside the graph).
- **One order for every deletion**: the rows are copied, the copy is read back and compared with the graph, the
  trail is written, and only then they leave, in one transaction. A copy or a trail that is absent, or that
  fails, refuses the change (`UpkeepRefused`, with one of the closed `REFUSALS`), and there is no switch for it.
  An erasure keeps no copy, and the caller says it: `erase_contact`, or `erasure=True` on `purge_listed`.
- **`erase_contact` is one transaction with a typed answer**: the relations only one contact may read, their node,
  their stamps and the rows of the undo copy that name them all leave, or none does. The `Erasure` it returns is
  `complete` or `busy`, and is true only when it is complete. **`busy` is returned here and not raised**: look at the
  `state` and ask again.
- **A node of an erased person that another company uses is emptied**: deleting it would delete a relation that is not
  this company's. Its label becomes `#<id>`, its attributes and its vector go, no undo gives them back, and
  `kept_nodes` says how many there are.
- **Whoever waits too long is `busy`**: every step takes the lock of the two tables before any row, and a lock that
  does not come in five seconds, or a deadlock, is a refusal with nothing changed. `UndoRows(lock_seconds=)` is the
  same limit for the table of the copy, which all the companies share.
- **A rollback is never answered as done**: a copy, a trail or a directory that met an error of the server and kept it
  to itself is refused, because the COMMIT of that transaction undoes everything and raises nothing.
- **«It cannot be told» is an answer** of the proof between two people, and it keeps the relation.
  `ProofRules(judge_unreadable=True)` turns two of its cases into «nobody said it».
- **A name is compared by the caller's rule**: `search_name=`, of the shape of `names.search_name`. Without it
  only the same text is the same name, and what a search only offers is never deleted.
- Log events `graph_cleanup`, `graph_cleanup_refused`, `graph_limit`, `graph_limit_failed`, `graph_verdict`,
  `graph_verdict_refused`, `graph_upkeep_carrier_failed` and `graph_edge_not_judged`, listed in `LOGGING.md`.

### Fixed

- **`PostgresKnowledgeGraph.purge_scope` locks the nodes before the relations**, in one transaction. It deletes the
  relations first, and on a pooled connection that is not in autocommit it held them while it waited for the nodes,
  which is one half of a deadlock. What it deletes and what it answers are the same.

## Unreleased — one answer to «what was named», and a look-alike is only a question

Additions to `names`; every function that was there answers what it did. No prompt, schema or log line
changes. The rule is in `docs/NAMES.md`.

### Added

- **`names.search_name(query, entries, said="", policy=Policy())`**: one entry point for every lookup by
  name, of a person, a group, a document, a product or anything else that has one. It answers `"sure"`
  with the entry (`chosen`), `"ask"` with what it may be (`options`), or `"none"`. `entries` are
  `(id, name)` pairs, `Candidate`s or `Entry` (several names, and qualifiers that tell two apart). Two
  entries on one rung are always a question.
- **`names.Policy`**: what a caller's lookup may do with a part of a name, a longer name, the name the
  asker's own message wrote, and the names that only look alike. The default is the strictest: the id or
  the whole name, and nothing offered. One word of a name, or a number alone, is a question for every
  policy, and so is the name of a PERSON that the message wrote: `written="sure"` does not build for
  people. A value outside the table is a `ValueError`.
- **Two rules for a name typed as one word**, `one_letter_apart` and `same_sound` (with `sound_key`):
  «Serina» for «Serena», «Raphael» for «Rafael». With `cut` they are look-alikes, and a look-alike is only
  ever offered: `Chosen`, the type of what a caller may act on, is made by `search_name` alone. They need
  four letters, because one letter of three is another name, and they read Latin letters only. `same_sound`
  and the titles dropped from the front of a name are about people: they need `Policy(people=True)`.
- **Two labels a mark apart are two things**: a number or a word of one or two letters that differs («Class 2»
  and «Class 3», «Team A» and «Team B», «300 ml» and «500 ml») is never offered as a look-alike. An emoji
  and a separator are no letters of the score, and a label made only of them matches itself alone. «01» is
  «1», and so is «1ª»; a roman numeral and a number spelled out in Portuguese, Spanish or English are
  numbers. `Policy(siblings=True)` brings the neighbours of a number that does not exist in `siblings`,
  apart from the options.
- **What contradicts a name is a question**, and never a choice: another accent on the same word («Vovó» for
  «Vovô»; one that somebody left out still matches), another title («Dra. Serena» for «Prof. Serena»), a word that
  only one side repeats («Lia Vuel Vuel» for «Lia Vuel»), and another emoji.
- **A text that may be read in two ways is searched by both**, and what only the second one finds is a question:
  «1a turma» is the number 1 or the code «1A», «premium + 2026» is «Premium» or «Premium+», «piso - 1» is 1 or
  -1. «premium +» is «Premium+», and «Piso -1» is another number than «Piso 1».
- **A look-alike is like the name word by word** (`MIN_NEAR_WORD`), and not only on average: «Rice Cake without
  Nuts» is not offered for «Rice Cake with Nuts».
- **Two entries of the same words are always a question** («Sales - North» and «Sales/North», «Serena Dorvelo»
  and «Dra. Serena Dorvelo»), the one typed as it is registered first. An entry found by its id or by a
  second name is one too, when the words typed are in the name of another.
- **`Policy(kind_words={"group"})`** drops the word that says what is named from both ends of what was typed
  («the group Sales»), unless it is part of a label («Study Group»).
- **Who may see a name is a contract** (`docs/NAMES.md`): the caller must cut the list by what the asker may
  see BEFORE the call, and what comes back is always an entry of that list, by its id and registered label.
- **A record of each lookup** (`NameSearch.record`), for the caller's trace: the outcome, the rung, counts
  and scores, with no query, name, message or id. `Policy(record_ids=True)` adds a short digest of the id.
- **`cogno_engram.testing.name_cases`**: a corpus of typed names and labels with their answers, written by
  hand, and `failures(door, policy)`, which says where a door answers something else than its policy allows,
  or shows another name than the registered one.

## Unreleased — a search returns its scores, and a like reaches what was shown

No existing function changes what it returns or in which order, but for `rerank` given a base score that
is NaN or infinite, or fewer base scores than memories, and the statements Postgres receives for them
are byte for byte the ones before. No schema change and nothing to migrate; the embedding model and the
stored vectors are not touched.

### Added

- **`retrieval`**: one pure path for a search over text. `by_words` and `by_meaning` rank, `fuse` puts
  lists together (`"weights"` orders by the score, `"position"` by reciprocal rank, and the score is the
  same in both), `apply_rerank` orders by a reranker's numbers and keeps them, and `decide` says what is
  shown (`answered`, `partial` or `nothing`), which gate cut the rest and which result was the best one
  cut. `search` is the whole of it over items the caller holds. Every result is a `Hit` with its
  numbers, `None` where nothing was measured. A score is not a probability: the README says what would
  be needed to turn one into that.
- **`load_memories_scored`** and **`find_nodes_scored`**, on both adapters: the rows of `load_memories`
  and `find_nodes_by_embedding`, in the same order, each with its `Hit`. They are capabilities of their
  own (`SupportsScoredSearch`, `SupportsScoredNodes`), so a store that does not have them still
  satisfies `MemoryStore` and `KnowledgeGraph`. `find_nodes_scored` is not safe to expose to readers of
  mixed audiences until it takes an `audiences` filter applied in the WHERE before the LIMIT.
- **`retrieval.search_record`**: one search as JSON for the caller's trace. Numbers, closed words and
  digests; no question, no text, no name, no raw id. Never for a log.
- **`adjust_feedback_by_codes`**, on both adapters: a like or a dislike on the memories that were SHOWN,
  by the codes in the search records. A code that was not shown to this scope in this session is
  refused, the row is looked for inside the scope only, and a step that is not a finite number is a
  `ValueError`. `adjust_feedback_score` stays as it was: it finds memories by the words of a text,
  whether or not anybody saw them.
- **`rerank_scores`**: the numbers `rerank` orders by. Both take a `None` among their `base_scores`, for
  what was not measured, and read a NaN or an infinity as one: beside entries that were measured it has
  no number and goes last. So does a memory past the end of a shorter `base_scores`, which used to
  be scored by its place and could come first. The place stands in only where no entry was measured.

### What a caller must not assume

`docs/HOST_INTEGRATION.md` says each of these at length.

- That a like is checked against the turn, or that a repeated one is stopped: every call adds its step,
  within the limits of a stored score.
- That memories and nodes are scored on a common scale: one floor does not serve both.
- That `decide` joins lists: without `fuse` before it, a result two lists brought is there twice.
- That nodes can be filtered after the search: the gaps in `positions` say that something was withheld.
- That a trace has a `searches` list: a turn that searched nothing may have none.

## Unreleased — the mechanics around a store: grouping, names, durability, probes and upkeep

Modules a consumer of this library otherwise writes again, each with its own idea of the rule. Every
one is imported by its module path (`from cogno_engram import names`). No prompt and no schema
changes, and of what existed one method gains an option: `delete_memories(limit=...)`.

### Added

- **`relations_grouping`**: `group_edges(rows)` makes the rows of a walk one line per relation,
  name, type and direction, with a count of edges and the strongest confidence. `label_key` is the
  key two labels are the same name under: the store's own `folding.fold_label`, plus whitespace.
- **`names`**: how a name somebody typed becomes a stable id (`resolve`: an id first, then the full
  set of words, never a subset, so a first name does not reach a longer name), when it is only close
  (`resolve_close`, `close_matches`: proposed, never `Resolved`), and which names a text wrote
  (`names_written_in`, `written_span`, `single_written`, `said_spelling`). `name_tokens` is the one
  split of a name into words. Proximity reads the first `MAX_NAME_WORDS` (16) words of a search and
  the first `MAX_WORD_CHARS` (64) characters of each; the exact match reads everything.
- **`textfold.nfkc`** and **`textfold.ascii_keep_case`**: the two normalisations that keep the case,
  for a display name whose form is checked and for a wire format that carries ASCII only. `fold` is
  unchanged.
- **`graph_durability`**: `make_edge_filter(modules, registry)` builds the `edge_filter` that
  `hypnos.periodic_consolidate` takes: a core that holds in any domain (a state, a date, a bare
  generic word) plus the vetoes the caller registers per module. `make_ingestion_edge_filter` also
  refuses an end that is a value and not a thing (`is_non_entity`), for the write side only.
- **`graph_cited`**: which stored nodes a message NAMES (`named_in`, `cited_labels`), so a graph
  block can start from them instead of from the nodes nearest the message's embedding, and
  `in_reading_order`, the order their relations are read in.
- **`schema_probe`**: whether this database can answer the reads a conversation makes, asked by
  making them against an empty scope, under one hard deadline (`probe_graph_schema`,
  `probe_store_schema`, `probe_documents_schema`), asked again while the answer is bad
  (`refresh_schema`), and a refusal to start on a stale store (`enforce_store_schema`). No
  connection string reaches a verdict or a log line: only the server's words are quoted, through the
  caller's `redact`, and any other error is named by its class. The refusal shows the database only
  through `redact_dsn`, and only the literal `skip=True` starts the process anyway. A stale schema is
  logged at ERROR.
- **`retention`**: what calls `maintenance.prune_memories`. `sweep_once` makes one pass over the
  scopes it is given, with a confidence ceiling and a cap per pass, and answers how many the ceiling
  protected. Only the literal `dry_run=False` deletes, and a window or a ceiling that is not one is a
  `ValueError`. A scope larger than the cap leaves in several passes, the oldest rows first, and each
  says how many are left. `sweep_forever` is the coroutine a host starts, which says its rule and
  its mode when it starts; `retention_scopes` lists every scope that holds a memory, accounts that
  are gone included. A `Companion` is a table of the caller's that leaves on the same tick and in the
  same mode, outside the window, the ceiling and the cap.
- **`tombstones`**: the mark a purge leaves, so a writer that finishes after it writes nothing.
  `purged_since(marks, scope, since=...)` is the question every writer asks before it commits, and
  `turn_began` / `purged_during_turn` ask it for a writer too deep to be handed the instant. A mark
  speaks for a limited time and is deleted by name (`sweep_forever`). The port, `ScopeTombstones`,
  is implemented by the caller; the in-memory one is here. Marking a blank scope is a `ValueError`.
- **`delete_memories(limit=...)`** on `MemoryStore`, both adapters and `maintenance.prune_memories`:
  at most that many of the rows that match, the oldest first. Without it the statement is the one
  before. A `MemoryStore` of your own needs it only when `retention` meets a scope larger than its
  cap.

### Security

- **A write loss names its session by a digest.** The `write_loss` lines, and the fields an observer
  registered with `subscribe` receives, carry `session_sha`, the twelve characters
  `scope_digest(session_id)` gives, in the place of `session`. A session id is the host's to compose
  and can hold a contact's phone number. A reader that searches the log by session searches by its
  digest now. The digest keeps the id from being written in clear and is not anonymisation: it is
  short and has no key, so a phone number can be recovered from it by hashing every candidate. Its
  value is unchanged and a test pins it.
- **The suites that drop tables run only in `engram_test` or `engram_ctest`, on this machine.** The
  guard takes the name whole and reads `ENGRAM_TEST_DSN` with the driver's own parser and the libpq
  environment. What does not certainly end there is refused at collection: every host of a list has
  to be this machine, and the database `COGNO_PG_DSN` opens is in use, whatever its name. A message
  shows the host, the port and the database, and no other part of the connection string. Nothing in
  the package changes.

### Fixed

- **`examples/host_min.py`** takes the model backends from `cogno_synapse`, where they live, and
  `tests/test_examples_import.py` imports every example, skipping one whose sibling library is not
  installed.

## Unreleased — two indexes no query needs are gone

### Removed

- **`idx_memories_embedding`**, the HNSW index on `memories.embedding`. No search of this library
  can use it: a vector index serves `ORDER BY embedding <=> $1`, and `load_memories` orders by the
  distance mixed with the feedback score. On a partitioned database in use it had no scan on any
  partition, was the largest index of the schema, and every stored memory paid for it. The searches
  return the same rows. `knowledge_nodes` keeps its vector index, which its search does read.
- **`idx_edges_source`**, on `knowledge_edges (source_id)`. The unique index on
  `(source_id, target_id, relation)` begins with the same column and serves the same lookups: the
  walk, the neighbours, the audience of a node, and the edges a deleted node takes with it.
  `idx_edges_target` stays, because no other index begins with `target_id`.

`ensure_schema` no longer creates them and drops them where they exist, as its last step. A plain
index goes with `DROP INDEX CONCURRENTLY` outside a transaction. A partitioned one, or a call inside
a transaction, takes `ACCESS EXCLUSIVE`. Inside a transaction of yours the lock is held until you
commit. On a partitioned table the parent stays locked while each partition is waited for. Each wait
ends after `RETIRED_INDEX_LOCK_TIMEOUT` (3 s), so the worst case is that time multiplied by the
number of partitions plus one (27 s with the default 8), during which memories are neither read nor
written. A drop the database refuses, for want of a lock or for any other reason, never fails the
start: the index stays, the log says `event=retired_index_kept`, and the next start tries again.

Before upgrading:

- SQL of your own that orders `memories` by the bare distance needs an index under another name,
  because these names are dropped at every start.
- Upgrade every process together. One still on an older version that starts later creates both
  indexes again, and building the vector index blocks every write to `memories` until it is done.
- Call `ensure_schema` over a direct connection, not through a pooler in transaction mode.

## Unreleased — a closed vocabulary of relations for the extraction (opt-in)

### Added

- **`relations.RelationVocabulary`** (with `RelationType`): the closed list of relations a graph
  accepts, the node types each one links, the free names that translate into one of them and the
  ones that also swap the ends (`EMPLOYS` → `WORKS_AT`). What fits nowhere does not enter, unless
  the caller names a `fallback` relation. `resolve(...)` says why: `unknown_relation`,
  `untyped_end` or `wrong_types`. The library ships no list: the list is the caller's.
- **`edge_rule`** on `hypnos.periodic_consolidate`: `EdgeCandidate -> EdgeDecision | None`, asked
  about each edge `edge_filter` let through. It decides the relation, the direction, the status,
  the confidence and the attributes. A `RelationVocabulary` is one. An exception or any other
  answer means "not written" (`event=edge_rule_failed`, with the error's type only). With a rule
  given, a node is written only when a surviving edge touches it. `None` (the default) changes no
  write.
- **`relation_goal`** on `hypnos.periodic_consolidate`: text appended verbatim to the relation
  system prompt, never put through `str.format`. Empty (the default) leaves both prompts byte for
  byte as they were; a digest taken on the previous version holds it.

### Changed

- **An edge attribute whose key begins with `_` is provenance and is never rendered**
  (`types.rendered_attributes`, read by `format_graph_context` and by `lexical.edge_text`). It is
  stored, merged and read back as before. Attributes without the underscore render as they did.

- **No log line carries text somebody else wrote.** Every line that logged the raw scope logs its
  digest instead, under another key: `scope=<scope>` became `scope_sha=<12 hex>`
  (`write_loss.scope_digest`), in `hypnos`, `maintenance` and `PostgresKnowledgeGraph`.
  `node_reference_ambiguous` carries the `ids` of the nodes and no `label`;
  `status_predicate_failed` carries the `scope_sha` and no `relation`;
  `write_loss_observer_failed` names the observer by its qualified name, not its `repr`, which can
  show bound arguments. `status_predicate_failed`, `kb_gate_failed`,
  `kb_embed_failed`, `write_loss_observer_failed` and `write_loss_record_failed` say
  `error=<class>` and no longer attach a traceback, whose last line quotes the text the error was
  raised on. Event names and levels are the same. A reader that searches the log by scope searches
  by `scope_digest(scope)` now. `tests/test_no_log_line_carries_third_party_text.py` reads every
  logging call of the package and fails on a new one.

## Unreleased — one graph node per label, any-term memory search (both opt-in)

### Added

- **`memory_any_term`** on `PostgresStore` and `InMemoryStore` (default `False`: the statements
  `load_memories` sends are byte for byte the ones it sent before). The word half of the search
  asked for EVERY word of the query, through the one dictionary `ts_config` names, so a natural
  question over memories in another language found nothing. With the option on, any word is enough
  and the lexical score is the share of the query's words the memory carries. A word matches
  through `ts_config` or any of `memory_extra_ts_configs` (default `("english",)`), and a stopword
  of any of them, or of `lexical.STOPWORDS`, counts for nothing. `adjust_feedback_score` is not
  affected: it still reaches only the memories with every word. No schema change.
- **`min_score`** on `MemoryStore.load_memories` (default `None`): drops memories whose fused score
  is below it.
- **`one_node_per_label`** on `PostgresKnowledgeGraph` and `InMemoryGraph` (default `False`, which
  keeps each adapter exactly as it was). The unique index includes the node type, so two extractions
  that typed the same label differently left two rows. With the option on, `upsert_node` and the
  endpoints `upsert_edge` creates follow one rule, `types.reuse_stored_node`: the same type is
  updated; `CONCEPT` lands on the node already there; a specific type promotes a lone `CONCEPT`;
  between two specific types the stored one wins, except that a `PERSON` or an `ANIMAL` stays
  apart. On a node of another type the attributes only fill gaps, so a stored `identity_id` is
  never replaced. Whitespace in labels is collapsed on write. Postgres serialises writers of the
  same label with a transaction-level advisory lock. No schema change and no new index; rows
  stored before are left as they are.
- **`node_filter`** on `hypnos.periodic_consolidate`: a `label -> bool` predicate that vetoes labels
  before any node is written, and the edges that name them. With it given, a node is written only
  when a surviving edge links it. `None` (the default) changes nothing.
- **`across_types=True`** on `fold_migration.fold_collisions` / `merge_fold_collisions`: reports and
  merges the rows the same rule would have kept as one node. Default `False`: same label and same
  type only, as before. A label that names a `PERSON` or an `ANIMAL` is reported with
  `Merge.report_only` and left untouched, unless `merge_people_and_animals=True` is also passed.

### Fixed

- **The dry run of `merge_fold_collisions` counts each edge once.** An edge it would drop as a
  duplicate or a self-loop was also counted in `edges_repointed`, so the plan did not match what
  applying it did. Applying is unchanged.

## 0.1.3 — 2026-12-15 — optional semantic `KnowledgeIndex` over a `MemoryStore`

### Fixed

- **Tier-1 (`hypnos.micro_consolidate`) names the ABANDONED goal from the PREVIOUS turn.**
  When a turn's goal routing reports `ABANDONED`, `turn.goal` already holds the NEW objective
  the user moved to, not the one they left — so the memory read "Abandoned goal: <the new
  goal>". The abandoned name now comes from `prev.goal`. With no known previous turn, a blank
  previous goal, or a previous goal equal to the new one, NO abandonment memory is written: the
  abandoned goal is not a fact we hold, and a later recall must not surface a guess. The new
  objective is still not recorded as "started" on an `ABANDONED` turn (unchanged: only
  `goal_status == NEW` emits "Started goal"). `prev` stays optional: a caller that omits it
  now gets no abandonment memory instead of a wrong one; to keep it, pass as `prev` a record
  whose `goal` is the goal that was active before this turn.

### Added

- **Incremental Tier-3 consolidation** (`hypnos.consolidate_session`): new keyword-only
  `since` / `prior_summary` / `known`. `since` keeps only turns at or after that instant
  (`None` = NO cut, the whole history as a non-incremental pass; an undateable turn is always
  kept), so a host with one long-lived session per contact can consolidate just the NEW turns
  instead of re-reading the whole thread each pass. `prior_summary` is rendered into the prompt so
  the model revises it to keep covering the whole conversation (the saved summary is never shrunk
  to a burst-only or empty stats line — a quiet re-pick or a garbled generation keeps it); `known`
  lists what the host already holds so it is not re-extracted. `prior_summary`/`known` add the
  only new bytes a model reads — with both empty the final prompt is byte-for-byte the historical
  one. `since` narrows only what the LLM reads; feedback pruning reads the whole session (a late
  dislike still prunes); `consolidated_at` stamping and session close are unchanged.

- **`EngramIndex` and `ingest_catalog`** (`cogno_engram.knowledge_index`), exported from the
  package root. An opt-in semantic topic index: `ingest_catalog` embeds each topic of a
  catalog once and writes it to a `MemoryStore` scope (stamped `product_doc`), and
  `EngramIndex.search(query, k)` ranks topics by embedding similarity and returns their names.
  The adapter is decoupled from any particular catalog — it consumes any object exposing
  `topics()` with entries that carry `name`/`title`/`summary` — and from any embedder with an
  awaitable `embed(text) -> list[float]`. Topic names round-trip through the `name: title`
  content prefix. Zero new runtime dependencies; a host wires it in only when it wants
  embedding-based topic resolution instead of a pure lexical index.

## 0.1.2 — 2026-11-06 — `read_served`: the text of ONE served document, for a READER, by the reader filter (P9, 2026-09-29)

### Added

- **`DocumentStore.read_served(owner_key, document_id, *, profile, after=None,
  limit=VERSION_TEXT_LIMIT) -> Optional[KbServedText]`**, in the port and BOTH adapters — the
  reader path's whole-document read, for a turn that needs a document WHOLE rather than its best
  passages (the owner's order: «quando a persona tiver documentos, o sistema consiga fazer a
  leitura completa dele»). The SERVED version only, chunk by chunk in `ordinal` order, the
  heading path off the text (`KbTextChunk`), with the same exclusive `after` cursor,
  `has_more`/`next_after` and `VERSION_TEXT_MAX_LIMIT` ceiling as `version_text`.
- **It applies THE reader filter on every call** — this owner, `profile` among the published
  ones, the served version, `ready`: in Postgres the one `_SERVED` string `search` and
  `readable_documents` already share (now four reads), in memory the one `_served` walk. So a
  document id taken from a MODEL's arguments reads nothing its reader could not have found. `None`
  for another owner (prefix siblings included), another profile, a document with no served
  version, a DRAFT and an id that cannot exist — ONE answer for all of them, so a reader cannot
  tell "exists, not for you" from "does not exist". A change of `profiles` takes effect on the
  next read. Never an original, never a draft.
- **`KbServedText(document_id, version, title, pages, chunks, has_more, next_after)`** — the
  reader path's own type, apart from `KbVersionText`, so the two reads cannot be confused: no
  `state` (it is always the served version), no `has_original` (the reader path never asks the
  originals' table anything), no page filter; the `title` the same reader already sees in
  `readable_documents`. Postgres reads the served version and its slice in ONE snapshot
  (`REPEATABLE READ, READ ONLY`, no lock), as `version_text` does. Part of `documents_probe`.
- **`chunking.join_passages(chunks, *, previous=None, config=DEFAULT_CHUNKING)`** — pure: one
  passage per run of consecutive ordinals under the same heading path and page, with the head
  each chunk repeats from the one before REMOVED; the inverse of the chunker's overlap, beside it
  (as `chunk_text` is the inverse of its head). It removes ONLY the head the chunker writes —
  exactly `_tail(prev, overlap_chars)` followed by a joiner, after a previous chunk longer than
  the overlap (`_pack` never cuts a shorter one mid-section) and when the two did not fit together
  — so two SECTIONS that share a heading are never glued, even when the second opens with the
  words the first ended on. Anything else is kept whole after a blank line: at worst a sentence
  twice, never one missing. `previous=` drops the shared head on a continuation. The one shape it
  cannot tell apart, stated in its docstring: a same-heading section that opens by repeating,
  verbatim, the previous section's last ~`overlap_chars` characters from the same word.

`version_text` is unchanged and stays the ADMINISTRATOR's read — no profile, drafts by number —
which must never be a contact's path.

### Tests

- `tests/test_documents_read_served.py` (both adapters; the Postgres leg runs in CI's
  integration job): the served version in order, the SAME chunks the administrator's read shows;
  paging and the ceiling; windows refused; the profile required, blank no wildcard. The security
  twins, each with its CONTROL: **another profile** never comes back, by any spelling (control:
  the same id, the profile it is published to, reads it — and the search agrees both ways); a
  change of profiles takes effect on the next read; **another owner** reads nothing, prefix
  siblings included; **a draft** alone never comes back (control: `version_text(version=1)` shows
  it), and **a draft beside the served version** is never what the reader gets (control: the
  draft has the marker; once committed, the reader sees it); a version being built, failed or
  deleted reads nothing; the original is never read.
- `tests/test_documents_chunking.py`: `join_passages` gives each section back whole with the
  overlap said once (control: read chunk by chunk, the same words are said more times); never
  across a page; two same-heading sections are never merged even when the second opens with the
  first's last words; a chunk without the overlap is kept whole; a continuation with `previous=`.
- Round trip measured beyond the suite (scratch probe, not committed): 744 random sections and
  400 random documents come back word for word, continuations included; 400 documents of
  consecutive same-heading sections whose second opens with the first's last 20–45 words: 0
  merged at the default configuration.

**Mutations, each by hand (anchor `grep -cxF` = 1, `ast.parse`, red, reverted):**
- the profile check dropped from the in-memory reader filter (`_served`) →
  `test_twin_a_document_of_another_profile_never_comes_back[memory]` and
  `test_twin_a_change_of_profiles_takes_effect_on_the_next_read[memory]`;
- the served read taking a newer DRAFT's chunks when there is one →
  `test_twin_a_draft_beside_the_served_version_is_never_what_the_reader_gets[memory]`;
- the overlap guessed as "the longest suffix at a word boundary" instead of `_tail` →
  `test_two_sections_with_the_same_heading_are_never_merged_into_one_overlap`.
## 0.1.2 — 2026-11-06 — fix(graph): a ordem do `walk` é a da CONSULTA, não a do plano; um candidato do grafo é numerado pelo id da ARESTA na base (P1, 2026-09-25)

### O defeito, medido

Numa implantação (medido só a ler), `PostgresKnowledgeGraph.walk` a partir de UM nó devolveu o
MESMO conjunto de 85 arestas em ORDEM DIFERENTE no plano custom e no genérico da mesma instrução.
O `SELECT DISTINCT` final não tinha `ORDER BY`, e uma ligação de pool que PREPAROU a instrução
pode ser respondida com um plano genérico. O `lexical.graph_candidates` numerava cada aresta pela
POSIÇÃO e o `rank` desempatava por ela. Com ≥ 25 candidatos empatados no mesmo score, o top-5 era
função do plano, e o bloco entregue ao executor mudava com ele: em 74 chamadas, 10 blocos com
CONTEÚDO diferente e outras 10 só com a ordem trocada.

### O conserto

- `walk`: uma linha por aresta, `ORDER BY` a profundidade MÍNIMA a que o passeio a alcançou e
  depois `e.id`.
- `GraphEdge.id`: o id da aresta na base, quando lida de uma base que o tem (`compare=False`:
  duas leituras do mesmo facto são a mesma aresta).
- `graph_candidates`: o id é `edge:<id da aresta>` e o prior (o último desempate do `rank`) é esse
  id, quando a aresta o traz. Uma aresta sem id da base (em memória) fica com `edge:<nó>.<n>` e o
  prior posicional, como antes.

### Provas

`tests/test_walk_order_is_the_querys_not_the_plans.py`:

- **Postgres:** um fixture INVENTADO com empates (uma professora, 80 turmas, salas à
  profundidade 2, oito âmbitos pequenos ao lado); a instrução é preparada à 1.ª execução
  (`prepare_threshold=0`) e o plano é forçado por ligação (`plan_cache_mode`).
  - ANTES, na `main` com o teste novo: 99 e 100 de 100 posições diferentes (duas corridas) entre
    custom e genérico, e o
    bloco renderizado (`render`) diferente.
  - DEPOIS: a mesma ordem, o mesmo top-5 e o mesmo bloco nos dois planos.
- **Unit:** as mesmas arestas noutra ordem dão os mesmos ids e o mesmo top-k; sem id da base, o
  id posicional fica; o id não entra na igualdade.
- **Mutações:** sem o `ORDER BY`, o teste da ordem falha; com o `SELECT DISTINCT` antigo, falha
  com «99 positions differ»; com o id pela posição, falha o teste unit da permutação.

## 0.1.2 — 2026-11-06 — the nearest nodes of a scope are never an empty answer: pgvector's ITERATIVE scan under the scope filter (2026-09-25)

### Fixed

- **`PostgresKnowledgeGraph.find_nodes_by_embedding` returned ZERO rows for a scope crowded out of
  the HNSW candidates.** One HNSW index serves every scope of `knowledge_nodes`, and `WHERE scope
  = …` (plus the audience and `related_only` conditions) is applied to what the index returns;
  with the default `hnsw.ef_search` of 40 the index hands over the 40 nearest nodes of the whole
  table, so a scope whose nodes are all farther than 40 nodes of other scopes got nothing —
  not fewer, nothing. Produced in `tests/test_hnsw_iterative_scan_postgres.py` against a real
  Postgres + pgvector 0.8.2: 600 nodes in the asked scope, 5 000 of another scope nearer the query
  → **0 rows**; with the fix → the `limit` rows, in non-decreasing distance.
- **The fix:** the query runs in its own transaction with `hnsw.iterative_scan = strict_order` and
  `hnsw.max_scan_tuples = HNSW_MAX_SCAN_TUPLES` (20 000), set by `set_config(…, true)` — `SET
  LOCAL`, so a pooled connection returns clean. `strict_order` because callers take the first
  rows as the nearest. Guarded in the statement itself on the installed extension's version: on
  pgvector < 0.8 nothing is set and the query runs as before.
- **The ceiling, and why 20 000** (pgvector's own default, now explicit, measured on a laptop,
  min–max of five intercalated runs): it must exceed the rows of OTHER scopes nearer the query —
  at 5 000 and 15 000 the scope gets its rows (7–8 ms and 25–28 ms at 8 dimensions), at 25 000 it
  comes back short, which is what a bound means; a search that never fills `limit` reads up to it,
  the worst case, ~39–47 ms at 768 dimensions (the uncorrected read: ~1 ms, and empty).
- **Where it does NOT apply, measured:** the memory search orders by an EXPRESSION (the hybrid
  score, or the distance minus a feedback term), which an HNSW index cannot serve — it scans the
  scope exactly. A test pins that behaviour in the same crowded shape, and a rewrite of its ORDER
  BY into a plain distance (which the index CAN serve) turns it red. The document chunks have no
  vector index. `walk` and `graph_candidates` are untouched.

### Tests

`tests/test_hnsw_iterative_scan_postgres.py` (6, all data invented; skips without a Postgres):
- the PREMISE: the planner answers the query from `idx_nodes_embedding` (`EXPLAIN`);
- the DEFECT: without the iterative scan the crowded scope comes back empty, while an exact scan
  shows the rows are there;
- the FIX: `limit` rows of the asked scope, in non-decreasing distance, overlapping the exact top
  rows;
- the CONTROL: a small scope nearer the query than the crowd is right with the scan off and on,
  and the crowd's own scope still gets its rows;
- the memory search in the same shape;
- the setting lives only for its transaction.

**Mutations, each killed:**
- no `SET` → the fix test;
- no transaction (autocommit drops the setting before the query) → the fix test;
- a ceiling below the crowd (1 000) → the fix test;
- the memory ORDER BY rewritten into a plain distance → the memory test;
- `relaxed_order` → killed by the setting test ONLY: in this world the relaxed scan happened to
  return the rows in order, so the order assertion does not tell the two apart.

## 0.1.2 — 2026-11-06 — VER o que está num documento: `version_text`, o texto de uma versão como o assistente o lê (P8, 2026-09-25)

### Added

- **`DocumentStore.version_text(owner_key, document_id, *, version=None, page=None, after=None,
  limit=VERSION_TEXT_LIMIT) -> Optional[KbVersionText]`**, nos DOIS adaptadores e no port — a
  leitura de GESTÃO por trás de um «ver o que está no documento». Devolve os trechos de UMA versão
  por `ordinal`, cada um `KbTextChunk(ordinal, page, heading_path, text)`, com `KbVersionText(
  document_id, version, state, pages, page, has_original, chunks, has_more, next_after)`.
  - **O que se lê:** a versão SERVIDA em `ready` (`version=None` é essa) e um RASCUNHO em
    `awaiting_confirmation`, lido do próprio rascunho (nenhum vector, nada embebido para o
    mostrar) — o cliente confere o texto extraído ANTES de confirmar e pagar. Tudo o resto é
    `None`: `processing` (um rascunho reclamado incluído — nunca meio texto), `error`, uma versão
    que a troca apagou, um documento de outro dono (prefixos irmãos incluídos), um id que não
    pode existir. `owner_key` em branco → `ValueError`. Para lá do fim → um resultado sem trechos,
    nunca `None`.
  - **`text` sem o caminho de títulos à cabeça.** `chunking.chunk_text(content, heading_path)` é
    o inverso de `_content`, AO LADO dele: tira a cabeça só quando ela é EXACTAMENTE os títulos do
    caminho unidos por um separador (lido da própria cabeça — o `ChunkingConfig` não fica
    guardado) e uma linha em branco; qualquer outra coisa volta inteira. Um teste de ida-e-volta
    sobre o que o chunker emite (Markdown e páginas, quatro separadores) prende os dois.
  - **Paginação:** `page` filtra pela página do PDF e é IGNORADA numa versão sem páginas (Markdown,
    `pages == 0`); `after` é um cursor por ordinal EXCLUSIVO; `has_more`/`next_after` continuam-no
    sem segunda ida à base (cada adaptador lê `limit + 1`); `limit` por omissão
    `VERSION_TEXT_LIMIT` = 50, cortado a `VERSION_TEXT_MAX_LIMIT` = 200 (o tecto protege a loja:
    cortar não é erro). Inteiros ou `ValueError` — um `"3"` de uma query string converte-o o
    chamador. A leitura é UMA só regra nos dois adaptadores (`documents.text_window`,
    `text_page_filter`, `assemble_version_text`).
  - **Em Postgres:** a versão e a sua fatia num só instantâneo (`REPEATABLE READ, READ ONLY`, sem
    tranca — um leitor nunca atrasa um commit); os trechos de um rascunho fatiam-se DENTRO da base
    (`jsonb_array_elements`), por isso um rascunho de 5000 trechos não atravessa o fio inteiro para
    responder por cinquenta. Nunca lê o original: um papel sem `SELECT` em `kb_originals.data`
    lê o texto (teste), e em memória `original_reads` não se mexe.
  - Entra no `documents_probe`. `KbVersionText` e `KbTextChunk` exportados na raiz.
- **Porquê:** quem carrega um documento precisa de VER o que ficou lá — hoje o documento traz
  título, perfis, estado e contagens, e nenhum byte de conteúdo. O host serve a rota do texto
  sobre isto, sem nova extracção.
- **Para o host separar os seus dois 404:** `None` não diz porquê; `get_document(...).latest.version`
  diz. Os números de versão só crescem e nunca se reutilizam, e a tentativa mais recente nunca é a
  que uma remoção leva — preso por um teste que passa por todas as maneiras de apagar uma versão.
- **Testes** (conteúdo inventado): `tests/test_documents_version_text.py` nos dois adaptadores —
  a versão servida, por ordem, com o caminho fora do texto (e o controlo de que caminho + linha em
  branco + texto é o `content` que a pesquisa devolve); o rascunho ANTES da confirmação, e que o
  que se conferiu é o que fica servido; nada de `processing`/reclamado/`error`/expirado/
  descartado/substituído/apagado, cada um com o seu controlo; outro dono; o cursor exclusivo
  (3+3+1, nada duas vezes); o tecto e o valor por omissão; janelas inválidas; a página do PDF e a
  continuação DENTRO dela; a página ignorada no Markdown; a numeração. `tests/test_documents_chunking.py`:
  a ida-e-volta do `chunk_text` e os casos em que a cabeça não é o caminho. E a PARIDADE
  (`tests/test_documents_postgres.py::test_the_version_text_is_the_same_slices_in_both_adapters`):
  as mesmas janelas dão os mesmos resultados, campo a campo, em memória e em Postgres.

## 0.1.2 — 2026-11-06 — toda a remoção de um original deixa lápide: `superseded` para cada versão que o commit apaga, `failed` para a que acaba em erro (P8, 2026-09-25)

### Fixed

- **`commit_version` apagava versões sem rasto.** A troca atómica apaga todas as versões mais
  antigas — e, por cascata, os trechos e o ORIGINAL guardado de cada uma — na mesma transacção, e
  a linha da versão vai com elas; um commit que chega depois de uma versão mais nova ter começado
  apaga-se a si próprio da mesma maneira. Nenhum dos dois caminhos escrevia lápide, ao contrário
  de apagar, purgar, expirar, descartar e interromper: o original substituído desaparecia sem que
  nada registasse que tinha existido. Agora os DOIS adaptadores escrevem UMA lápide
  **`superseded`** (`documents.TOMBSTONE_SUPERSEDED`, no alfabeto fechado) por commit, com todas
  as versões que ele apagou — a mesma regra do `delete_document`, que nomeia todas —, sem `actor`
  (ninguém o pediu: é efeito de um upload) e sem conteúdo. Em Postgres os números saem do próprio
  `DELETE … RETURNING`, dentro da transacção da troca: a lápide é exactamente o que a cascata
  levou. Um commit que não apaga nada (o primeiro, ou a repetição de um já servido) não escreve.
- **`fail_version` também apagava sem rasto** — os trechos, o rascunho e o original de uma
  tentativa que acaba em `error` (a linha fica, com o motivo). Decisão do Director: é o mesmo
  princípio, toda a remoção de um original deixa rasto. Agora escreve uma lápide **`failed`**
  (`documents.TOMBSTONE_FAILED`) com o MOTIVO da versão — o do alfabeto fechado
  `VALID_KB_REASONS`, já saneado por `sanitize_reason`, portanto um motivo desconhecido (um
  caminho, um pedaço do ficheiro que uma excepção trouxesse) chega como `internal` e NUNCA como
  texto livre. `KbTombstone` ganha `reason` (último campo, `""` por omissão; vazio em todas as
  outras espécies, cuja espécie JÁ é o motivo). Uma lápide por FIM: voltar a marcar uma versão que
  já está em `error` não remove nada e não escreve outra.
- **Migração (aditiva):** `kb_tombstones` ganha `reason text NOT NULL DEFAULT ''` — na criação e,
  numa base anterior, por `ADD COLUMN` verificado no catálogo, como as colunas do `kb_versions`
  (as linhas antigas lêem `""`). `tombstones()` lê a coluna, por isso um pino que traga isto
  precisa do `ensure_schema` corrido na base viva antes — até lá o `documents_probe` acusa a
  tabela, que é o que deve fazer.
- **Porquê agora:** a vista «ver o que está no documento» do host (P8) só oferece o original da
  versão SERVIDA — não há histórico de versões —, e é o rasto que lhe diz porque é que uma versão
  já não tem original.
- **Testes** (conteúdo inventado), em `tests/test_documents_store.py` nos dois adaptadores:
  - a troca nomeia a versão substituída, com dois controlos: antes dela os dois originais estão
    guardados e não há lápide, e repetir o commit não escreve outra;
  - uma troca é UMA lápide com a versão servida E a falhada ao lado (que já deixou a sua
    `failed`);
  - o commit tardio deixa a sua;
  - a falha deixa `failed` com o motivo (e voltar a marcá-la não escreve segunda); o detalhe de
    uma falha chega como `internal`; falhar a versão servida ou uma que não existe não escreve
    nada, com controlo.
  
  Em `tests/test_documents_postgres.py`:
  - uma `kb_tombstones` sem a coluna é migrada, e as linhas antigas lêem `""`, com o controlo de
    que sem migração a leitura falha;
  - a PARIDADE (`test_the_removal_trail_is_the_same_sequence_in_both_adapters`): o mesmo guião —
    duas trocas, uma falha, um commit tardio, um delete — dá a MESMA sequência de lápides (espécie,
    versões, actor, motivo) em memória e em Postgres.

## 0.1.2 — 2026-11-06 — `KbDocument.sections`: o ÍNDICE de um documento, para quem só tem o título (2026-09-25)

### Added

- **`KbDocument.sections: tuple[str, ...]`**, preenchido por `readable_documents` nos DOIS
  adaptadores: os títulos de SECÇÃO da versão ACTIVA de cada documento que o perfil pode ler,
  pela ordem do documento (a primeira aparência, menor `ordinal`), sem vazios nem repetidos, no
  máximo `MAX_SECTIONS_PER_DOCUMENT` = 50. `()` em qualquer outra leitura e num documento que
  não se divide.
- **`section_headings(rows)`**, PURA, a regra ÚNICA dos dois adaptadores: a profundidade de
  secção é a PRIMEIRA profundidade do `heading_path` com pelo menos dois títulos distintos. A 0
  é o título do documento, e um `#` único tem um valor só; é na seguinte que o documento se
  divide no que cobre. Nada fixo num nível: sem `#` único dá o nível 1, com ele o nível 2, e um
  documento que nunca se divide dá `()`.
- **Postgres:** UMA consulta agregada sobre o conjunto servido (`unnest … WITH ORDINALITY`,
  `min(ordinal)` por título e profundidade), nunca uma por documento; corre mesmo sem linhas,
  como a leitura das versões, para a sonda de saúde tocar no `kb_chunks.heading_path`.
- **Porquê:** um host que diz a um guarda o que um documento COBRE só tinha o título, e um
  título como «Relatório Anual» não diz que uma das secções é a receita de aluguel.
- `tests/test_documents_sections.py`: a regra pura (nível 2 sob um `#` único, nível 1 sem ele,
  `()` sem divisão, a ordem da primeira aparência, o tecto) e os dois adaptadores (o perfil só
  vê o índice do que pode ler; o índice é o da versão ACTIVA, não o de uma em construção;
  `list_documents` não o traz). Dados inventados.

## 0.1.2 — 2026-11-06 — `documents_tsv_config` é API PÚBLICA (2026-09-25)

### Added

- **`cogno_engram.adapters.postgres.documents_tsv_config(conn)`** — a configuração de pesquisa
  textual com que o `kb_chunks.tsv` foi GERADO, lida do catálogo (`None` sem a coluna). Era a
  privada `_documents_tsv_config`, e o host importava-a para decidir se chama
  `rebuild_documents_tsv` na migração: um import privado entre libs, a forma que parte em
  silêncio num rename. Passa a pública, com a docstring do porquê; o `ensure_documents_schema`
  lê-a pelo nome novo.
- **`_documents_tsv_config` fica como ALIAS** (o mesmo objecto), para que um host pinado a um
  build que o importa não parta no bump do pino que lhe troca o import. Não é API.
- `tests/test_documents_tsv_config_is_public.py` (sem base): o nome público e o alias são o
  mesmo objecto; a expressão do catálogo lê-se de volta à sua configuração (tuplo e dict,
  `None` sem coluna, `None` noutra forma); e o que `documents_ts_config` nomeia é o que o leitor
  devolve da coluna que esse nome gera. Os testes de Postgres passam a usar o nome público.

## 0.1.2 — 2026-11-06 — fixture renamed (2026-09-25)

### Changed

- `tests/test_lexical_anchors.py` and one docstring example in `cogno_engram/lexical.py`: a person's
  name used as fixture data is replaced by an INVENTED one with the same shape (two tokens, a first
  name that is a whole-word part of the label). Fixtures in this repository are invented; no
  behaviour changes.

## 0.1.2 — 2026-11-06 — ÂNCORAS: quem a pergunta NOMEIA, e a decisão `partial` (2026-09-24)

### Added

- **`cogno_engram.lexical`: âncoras e a camada `partial`.** Uma ÂNCORA é um rótulo de quem ou
  do que a pergunta fala — uma entidade que ela nomeia, ou quem pergunta quando fala na 1.ª
  pessoa; QUEM é cada uma decide-o o chamador. Uma aresta é «sobre» uma âncora quando o SEU
  EXTREMO (origem ou alvo) contém as palavras dela, inteiras e por ordem, com a dobra do
  tokenizador (`anchor`, `about`). Quando NADA passa o piso, `decide(..., anchors=[…])` responde
  **`partial`** (`DECISION_PARTIAL`) com essas arestas e as que estão UM salto adiante delas
  (`partial`, top `TOP_K`), em vez de `nothing_relevant`; `render(..., decision=)` diz que a
  resposta é parcial («Nothing recorded answers … directly. Recorded about who or what it names
  (it may not answer the question …)»). `FIRST_PERSON` + `speaks_of_self` lêem a 1.ª pessoa do
  SINGULAR (pt/en, alfabeto do tokenizador; o plural fica de fora, porque na boca do staff é a
  empresa).
- **Porquê — medido no replay de um consumidor, sobre chamadas reais:** em todas as chamadas em
  que o passeio por proximidade tinha uma aresta rotulada relevante e esta decisão disse «nada
  relevante», essa aresta JÁ ERA candidata e pontuou abaixo do piso. Não era recolha: uma pergunta
  na 1.ª pessoa não partilha palavra com `<quem pergunta> --[TEACHES]--> <turma>`, e uma pergunta
  longa sobre uma pessoa dilui a única palavra comum. Juntar mais arestas da pessoa não mexe
  nisso; dizer o que significa uma aresta QUE TOCA a entidade nomeada mexe.
- **O que NÃO muda:** tudo o que passa o piso (a camada nunca compete com um resultado relevante,
  não mexe em pontuação nem no piso); uma fonte partida continua a dar `error`; sem âncoras, a
  decisão é exactamente a de antes. `graph_candidates` documenta a convenção do passeio de uma
  âncora (variante ≠ 0, id de nó ordinal `a<k>`): nunca `old`, e uma aresta partilhada com o
  passeio da pergunta é UMA candidata, com o id que ganhou primeiro.
- **O custo, dito:** uma pergunta sobre um atributo que ninguém registou, que nomeia uma entidade
  COM arestas, passa a receber as arestas dessa entidade como resposta parcial onde antes recebia
  «nada relevante». É o preço de nunca dizer «nada» sobre uma pessoa que o grafo conhece; o render
  é o que o mantém honesto.
- **Testes** (`tests/test_lexical_anchors.py`, 15, conteúdo inventado): as três formas medidas
  (quem pergunta; um salto adiante do que a pergunta nomeia; uma pessoa diluída numa pergunta
  longa), cada uma nos DOIS mundos (sem âncoras: `nothing_relevant`; com: `partial`); o controlo
  de que a camada nunca compete com um resultado relevante (com uma âncora que TEM arestas); a
  fonte partida que ganha à camada, e o seu par; palavras inteiras e por ordem, nos dois extremos,
  só no grafo; o alfabeto da 1.ª pessoa. **Mutações, cada uma morta:** camada desligada (5
  vermelhos), sem o salto (2), só a origem como extremo (2), a camada antes do `error` (1), a
  camada a competir com um resultado relevante (1); e a mutação do revisor que SOBREVIVIA — tirar a
  guarda «só o grafo» do `_about` (as memórias e o material vêm com extremos vazios, por isso a
  regra era inobservável) — morre agora num teste com uma memória e uma secção que TRAZEM a âncora
  nos extremos (1 vermelho com a mutação, verde sem ela).

## 0.1.2 — 2026-11-06 — o custo do ranking prova-se por RAZÃO intercalada e o tecto por MECANISMO; os «< 50 ms» passam a medição (2026-09-24)

### Changed

- **`tests/test_lexical_cost.py`** deixa de afirmar um tempo absoluto. O gémeo antigo prendia o
  ranking limitado abaixo de 50 ms, e isso media a MÁQUINA e o INSTRUMENTO, não o código: o
  `process_time` conta só o CPU do processo, mas um processo que partilha núcleos e caches com
  vizinhos ocupados gasta mais do seu próprio CPU no mesmo trabalho (no consumidor que trouxe este
  gémeo, o portão leu 93,6 e 160,9 ms com a caixa a load ~13), e o tracer de cobertura desta CI
  quadruplicava a leitura. Agora:
  - **o tecto, sem relógio** — `test_over_3MB_the_builder_stops_at_MAX_CANDIDATES_mechanically`:
    sobre ~3 MB, o construtor pedido com `limit=MAX_CANDIDATES` devolve exactamente isso, de um
    conjunto mais de dez vezes maior, e o conjunto limitado ainda responde;
  - **o que o tecto compra, por razão** —
    `test_TWIN_the_capped_ranking_is_an_order_of_magnitude_cheaper_timed_intercalated`: limitado e
    sem limites medidos INTERCALADOS (c, u, c, u, c, u), no mesmo processo e à mesma carga, mínimo
    de cada lado, `sem limites ≥ 10 × limitado`. O conjunto é ~16 vezes o tecto; a razão fica perto
    de 16 com a máquina leve e sob carga, porque a carga incha as duas pernas por igual.
  - Os números ficam no docstring do módulo como MEDIÇÃO (24/09/2026, 20 threads, load ~9: ~22 ms
    limitado, ~325–350 ms sem limites).
  O README e o docstring de `MAX_CANDIDATES` dizem o mesmo (só texto).
  Saem `test_TWIN_3MB_of_sections_capped_at_MAX_CANDIDATES_ranks_under_50ms` e
  `test_PAIR_the_same_3MB_uncapped_is_far_over_the_bound`; entram os dois acima. Só testes; nenhum
  código da lib muda.

## 0.1.2 — 2026-11-06 — a ingestão em DOIS passos: preparar (e mostrar o custo) antes de confirmar (F2.4, 2026-09-24)

### Added

- **`cogno_engram.ingest.prepare()`** — extrai, parte em trechos e ESTIMA os tokens sobre os
  trechos EXACTOS que o commit vai embeber, e estaciona a versão em **`awaiting_confirmation`**
  com os trechos SEM vector (tabela nova `kb_drafts`). Não recebe embedder nem `gate` (nem os
  pode receber: o teste lê a assinatura), portanto não gasta nada — um erro do ficheiro sai
  AQUI, antes de se pedir confirmação. `estimated_tokens` e `expires_at` (o `now` injectado + 24 h,
  `documents.DRAFT_TTL`) ficam PERSISTIDOS na versão (`KbVersion`), para o GET do host.
- **`commit()`** — reclama o rascunho atomicamente (`awaiting_confirmation` → `processing`, o
  rascunho sai), passa ao `gate` a MESMA estimativa, embebe com o `pace`, troca. Devolve o uso
  como sempre. Resultados novos: `not_prepared`, `expired`; um segundo commit é `unchanged` com
  zero chamadas; três confirmações em simultâneo embebem o rascunho uma vez.
- **`expire_drafts(store, now=…) -> int`** — o varrimento do tick: cada rascunho com
  `expires_at <= now` passa a `error`/`expired`, perde o rascunho e o bytea do original, e deixa
  lápide `expired`. A versão fica (o dono vê porquê); uma versão servida ao lado continua servida.
- **Store:** `get_version`, `save_draft`, `claim_draft`, `pending_drafts`, `expire_drafts`;
  estado `awaiting_confirmation`, motivo `expired`, lápide `expired` nos alfabetos fechados; e
  nenhum adaptador escreve um estado à mão (teste). `kb_versions` ganha `estimated_tokens` e
  `expires_at` por `ADD COLUMN` verificado no catálogo, e um índice PARCIAL sobre os rascunhos.
- **`ingest()`** mantém a assinatura e é `prepare()` + `commit()` seguidos — um teste compara os
  dois caminhos campo a campo.
- **`discard_draft(owner_key, document_id, version, *, actor)`** — faz AGORA o que a expiração faz
  às 24 h, a pedido de quem subiu o ficheiro: a versão passa a `error`/`discarded`, o rascunho e o
  original saem, lápide `discarded` com o `actor`. Só a um rascunho: noutro estado responde
  `not_a_draft` (uma versão servida sai por `delete_document`), de outro dono `missing`; um 2.º
  descarte responde `discarded` sem segunda lápide. **Porquê (privacidade):** um upload errado ao
  lado de uma versão servida guardava o original 24 h sem o cliente o poder tirar — a condição (e)
  do Director diz «apagar tira na hora».
- **`interrupt_stale(*, older_than, limit)`** — o segundo varrimento do tick, cross-owner: toda a
  versão em `processing` cujo `claimed_at` é anterior a `older_than` passa a
  `error`/`interrupted`, com lápide (um `prepare` a meio de um crash; um `commit` que morreu depois
  de reclamar — o claim já consumiu o rascunho, não há retoma). **`claimed_at`** é novo em
  `kb_versions` (aditivo): o momento em que a versão ENTROU em `processing` pela última vez (o
  `begin_version`, com o relógio do `prepare`, e o `claim_draft`); o `created_at` não distingue um
  rascunho confirmado há um minuto de um abandonado há uma hora. Motivos `discarded`/`interrupted`
  e as lápides correspondentes nos alfabetos fechados — antes, `fail_version(reason="interrupted")`
  saía `internal`.
- **As duas guardas de «commit sem prepare», cada uma com a SUA pergunta e o SEU teste.** O
  `claim_draft` pergunta só «há rascunho?» (nos dois adaptadores:
  `test_the_claim_refuses_a_version_whose_draft_is_gone`, versão ainda à espera mas sem
  rascunho); o `commit` pergunta «a versão está à espera de confirmação?»
  (`test_a_commit_refuses_a_version_out_of_awaiting_even_with_a_draft_present`, montado no
  duplo: rascunho presente, versão fora de `awaiting_confirmation`). **Vermelho-antes medido:**
  o `claim` também verificava o estado, e a mutação da guarda do `commit` SOBREVIVIA ao seu
  teste; separadas as perguntas, cada mutação morre sozinha pela asserção.
- Mutações do descarte e do varrimento de interrompidos (9, cada uma sozinha, âncora contada):
  todas morrem pela asserção — incluindo a que deixa o original no descarte (`97 == 0`) e a que
  julga pelo `created_at` em vez do `claimed_at` (`1 == 0`).

## 0.1.2 — 2026-11-06 — documentos: um quarto port, versionado, pesquisado a pedido (F2.4, 2026-09-24)

### Added

- **`DocumentStore`** (`cogno_engram.ports`) com as regras num módulo só
  (`cogno_engram.documents`), o duplo `InMemoryDocumentStore` e o adaptador
  `PostgresDocumentStore`. Texto que alguém ESCREVEU para ser lido — Markdown ou PDF —, sem
  tabela nem leitura em comum com as memórias ou o grafo.
  - **Dono opaco** (`owner_key`), com a regra de subárvore da casa: `purge_owner_subtree("t1")`
    apaga `t1` e `t1/…`, nunca `t10`. A engram não sabe o que é tenant nem persona.
  - **Leitores opacos** (`profiles`) e `profile` OBRIGATÓRIO em toda leitura do caminho do
    leitor (`search`, `readable_documents`), sem wildcard; branco → `ValueError`. Só a versão
    SERVIDA em estado `ready` é lida.
  - **Um modelo por versão** (`embed_model`, rótulo `<spec>@<largura>` com a largura verificada
    contra a coluna). A busca recebe UM vector e o rótulo; se algum trecho legível for de outro
    modelo, ou não houver vector, a busca INTEIRA é léxica e marcada
    `kb_embed_space_unavailable` — nunca um cosseno entre modelos.
  - **Pontuações cruas em [0, 1], sem piso**: `vector_score` = 1 − distância cosseno cortada a
    [0, 1] (ou `None` quando não medido), `lexical_score` (Postgres: `ts_rank_cd` com
    normalização 32), `score` renormalizado — igual ao `lexical_score` numa busca léxica.
    Dentro de um resultado, ou todos os hits têm `vector_score` ou nenhum. Empates por
    (documento, versão, ordem).
  - **Troca de versão atómica** e idempotente por (documento, sha256, modelo); uma falha deixa a
    versão servida a responder; um trecho nunca se grava sem o seu vector.
  - **Apagar tira da busca na hora**, leva os originais de TODAS as versões e deixa uma LÁPIDE
    (ids, versões, quando, quem — sem título nem texto). Um job que acaba depois não escreve nada.
- **`cogno_engram.chunking`** — em CARACTERES (~2000, 15% de sobreposição), por cabeçalho
  (Markdown, blocos de código respeitados) ou por página (PDF, com o trilho dos marcadores), cada
  trecho com o caminho de títulos à cabeça.
- **`cogno_engram.ingest.ingest()`** — tecto de bytes ANTES do extractor → tentativa registada →
  extrair → partir → `gate` (antes de embeber: recusa = zero chamadas) → embeber (`pace`, com
  `TokensPerMinute` pronto) → trechos → troca. DEVOLVE o uso que o embedder reportou
  (`embedding_tokens`, `embedding_calls`, `usage_reported`); quem cobra é o host. `reindex()` a
  partir do original guardado; `stale_documents()` lista o trabalho de uma troca global de modelo.
- **`TextExtractor`** — Protocol ESTRUTURAL (a engram não importa a vox, nem a vox a engram):
  bytes + tectos por keyword, páginas de texto de volta, ou uma excepção com `reason` de
  `no_text`/`over_limit`/`encrypted`/`invalid`/`timeout`. O de PDF vive na `cogno-vox`.
- **`documents_probe()`** — todas as leituras contra um dono vazio, para o `/health` do host.
  `test_the_probe_passes_on_a_fresh_schema_and_fails_without_any_column` deita abaixo cada
  coluna de cada tabela `kb_*` (lista lida do catálogo) e exige que a sonda falhe. **Vermelho
  medido antes do conserto:** com o `_records` a saltar a consulta das versões quando não havia
  linhas, sete colunas de `kb_versions` caíam sem a sonda dar por isso.
- **`ensure_schema`** cria `kb_documents`, `kb_versions`, `kb_chunks`, `kb_originals` e
  `kb_tombstones` (aditivo, `IF NOT EXISTS`; nenhum `ALTER` ao que já existia). Sem índice
  vectorial em `kb_chunks` de propósito — a busca é limitada aos trechos servidos de um dono;
  GIN no `tsv`. O original fica numa tabela PRÓPRIA que nenhuma leitura do caminho do leitor lê:
  `test_the_reader_path_never_reads_an_original` corre o caminho do leitor com um papel sem
  `SELECT` na coluna dos bytes, e o controlo (`get_original`) é recusado.

- **`test_the_lexical_order_is_the_same_in_both_adapters`** (integração) — a paridade de ORDEM
  do léxico entre os dois adaptadores, sob `ts_config='simple'`, num corpus DECLARADO no teste
  (ASCII, cada palavra da pergunta no máximo uma vez por trecho): a mesma ordem de hits e o 0 no
  mesmo sítio (trecho sem a palavra → 0 nos dois, e ausente numa busca léxica). **Não é o mesmo
  número** — o teste afirma que os valores DIFEREM, e o docstring de `in_memory._doc_lexical`
  diz por extenso onde os dois concordam e onde não. Vermelho produzido nos dois lados:
  achatar a ordem no in-memory e invertê-la no Postgres fazem-no falhar.

- **O stand-in léxico do in-memory usa a dobra GERAL** (`textfold.fold`, sem passos, `\w+`, SEM
  stopwords) — neutro, como o `simple` do Postgres mais a dobra de acentos. Não a `fold_label`
  (a regra de IDENTIDADE de rótulos do grafo) nem o `lexical.tokens` (a régua do motor de
  relevância, com stopwords e prefixo). `tests/test_documents_use_the_general_fold.py` conta a
  palavra `fold_label` em `documents`, `ingest`, `chunking` e na secção de documentos do
  `in_memory` e exige ZERO, com controlo (a mesma contagem na metade do grafo NÃO é 0) e com a
  metade positiva (`ø` separa as duas dobras). Nasceu `xfail(strict=True)` enquanto a #64 não
  tinha aterrado; aterrou primeiro, a troca fez-se aqui e a marca saiu.

- **Acentos na busca de documentos: `ensure_schema(..., ts_config, unaccent=True)`** cria, SE
  NÃO EXISTIR, a configuração derivada `cogno_<base>_unaccent` — `COPY` da base, e os tokens
  não-ASCII (`word`/`hword`/`hword_part`) passam pelo `unaccent` antes dos dicionários da PRÓPRIA
  base (o stem continua) — e gera o `kb_chunks.tsv` com ela; `PostgresDocumentStore(ts_config,
  unaccent=True)` interpreta a pergunta com A MESMA (`documents_ts_config`, uma função para os
  dois lados). Só `kb_chunks`: o `tsv` de `memories` não se mexe. Testes de integração: «sabado»
  encontra «Sábado» e vice-versa, «Sábados» encontra pelo stem, um termo sem relação não encontra
  nada; **vermelho produzido** — com `unaccent=False` o mesmo corpus e a mesma pergunta falham.
  Mudar a configuração numa base EXISTENTE não recalcula a coluna gerada: o `ensure_schema`
  regista `event=kb_ts_config_mismatch` e `rebuild_documents_tsv(...)` é a migração (reescreve a
  tabela com lock exclusivo — passo de operador). O defeito que fecha: a componente léxica pesa
  0,4 na busca NORMAL, e «José e Jose são a mesma pessoa» vale para as palavras também.

### Notes

- **Os backups da base de dados guardam um original até à retenção deles** — a purga não os
  alcança. A retenção é uma decisão pendente do dono; fica só registada.
- Os valores léxicos dos dois adaptadores para o mesmo trecho NÃO são iguais (o in-memory mede a
  fracção de palavras); o contrato é o INTERVALO. O `vector_score` é o mesmo número nos dois
  (teste de paridade).

## 0.1.2 — 2026-11-06 — a DOBRA de texto e a RELEVÂNCIA léxica passam a viver aqui: uma dobra, um tokenizador, um score, um piso (2026-09-24)

### Added

- **`cogno_engram.textfold`** — `fold(text, *, punctuation=False, apostrophes=False,
  collapse_whitespace=False, strip=False)`: a ÚNICA dobra de acento e caixa para todo léxico que
  um consumidor compara, com as diferenças entre consumidores como argumentos que o chamador tem
  de DIZER. Base: NFKD → marcas combinantes fora → `casefold`, por esta ordem.

  **Veio do host de referência, sem mudar um byte de código** (comparado por AST, docstrings e
  comentários à parte: as quatro instruções de topo do módulo são idênticas às do host). O host
  passa a RE-EXPORTÁ-LA (`from cogno_engram.textfold import fold`) e apaga o algoritmo: uma
  definição, dois repositórios, e o teste de identidade (`is`) do lado do host. Os porquês vão
  na FORMA: NFKD e não NFD (compatibilidade: ligaduras, numerais romanos, algarismos em círculo,
  os alfabetos matemáticos em que se escrevem nomes de exibição); a dobra de caixa POR ÚLTIMO
  (com ela primeiro, os caracteres cuja decomposição de compatibilidade é maiúscula saem
  maiúsculos e uma segunda dobra muda-os outra vez — com ela por último a dobra é idempotente em
  todo o Unicode); `casefold` e não `lower` («Straße» é «Strasse»; o sigma final em contexto).

  **`folding.fold_label` fica DISTINTA, e declarada** — é a dobra de CHAVE dos nós, tem de
  concordar com o `unaccent` do Postgres (translitera, NFD) e não segue esta. Nenhuma linha dela
  mudou neste PR. As duas diferem em 3 757 code points, e um teste diz isso nos dois sentidos.

- **`cogno_engram.lexical`** — o motor que diz se um candidato é SOBRE a pergunta, e que, quando
  nada é, responde *nothing relevant* em vez de entregar o vizinho mais próximo. Uma recuperação
  por PROXIMIDADE tem sempre um mais próximo, portanto devolve sempre alguma coisa; o que a
  transforma num «não há nada» honesto é um PISO, e um piso precisa de um score que signifique o
  mesmo onde quer que seja tirado.

  **Veio do host de referência, e veio INTEIRO — não é um motor novo.** Vivia lá (a pesquisa
  híbrida do `knowledge_search`, em sombra, e o tokenizador do material que o `consult_material`
  lê). A regra do ecossistema é que o host fica com o negócio e a engenharia sai para as libs: o
  que aqui chega é o algoritmo; quem pode ler o quê, o tecto de TEMPO do turno, o corte do
  material e a calibração ficam no host. **A equivalência foi MEDIDA contra as funções que
  substitui, não afirmada**: 0 de 1 112 064 code points divergem na dobra, 0 de 100 000 cadeias no
  tokenizador e nos `terms` (prefixos 0/5/6/7), 0 de 400 mundos aleatórios em candidatos,
  ranking, decisão, `render` e `variants`. O comparador foi provado a ver: contra `fold_label` dá
  3 757 code points divergentes.

  - **um tokenizador** — `tokens` + `STOPWORDS` (a `textfold.fold`, o plural português, palavras
    funcionais fora), a ÚNICA definição de palavra que um ranking e todo piso sobre ele partilham
    (é um objecto: um teste pode afirmar identidade em vez de concordância);
  - **um score** — `terms`, `relevance` (a fracção das palavras da PERGUNTA que o candidato
    carrega, a melhor das variantes — a reescrita canónica e as palavras do próprio contacto),
    `rank` com herança de UM salto ao longo de um walk do grafo (`HOP_DECAY`) e desempate
    determinístico, `chosen`, `variants`;
  - **uma decisão** — `decide` sobre um alfabeto fechado (`DECISION_RELEVANT`/`_NOTHING`/`_ERROR`):
    uma fonte que PARTIU nunca se lê como uma fonte que não tem nada;
  - **candidatos a partir dos tipos DESTA lib** — `graph_candidates` (os `(variant, rank, node_id,
    edges)` de um walk), `memory_candidates` (registos de memória), `edge_text`, `edge_end`, cada
    um com um id SEM CONTEÚDO (`edge:<nó>.<n>`, `mem:<id>`) que uma resposta cita e um traço pode
    guardar; `render` é o payload com esses ids;
  - **as constantes** — `RELEVANCE_FLOOR` (0,3), `STEM_PREFIX` (0), `HOP_DECAY` (0,5), `TOP_K` (5)
    e **`MAX_CANDIDATES`** (2 000), o tecto de TRABALHO por contagem.

  **O piso é um ponto desta escala, e a curva que o escolheu é do CONSUMIDOR.** Não há aqui teste
  de calibração, e isso é de propósito: o 0,3 foi escolhido sobre o conjunto rotulado de quem o
  consome (~40 perguntas inventadas, três fontes, quatro leitores), e é esse teste que fixa esta
  constante — uma mudança aqui que mova o óptimo fica vermelha lá, no bump do pino.
  `test_the_default_floor_keeps_a_third_and_drops_a_quarter` diz o que 0,3 FAZ nesta escala, não
  porque é 0,3.

  **O tecto é por CONTAGEM, e o tamanho de cada candidato é do chamador.** Um ranking é CPU e,
  num event loop, CPU não se interrompe: ~3 MB de candidatos do tamanho de uma secção prenderam o
  loop ~325–400 ms no `rank` (medido aqui e, antes, no host). Com `MAX_CANDIDATES` ficam em
  ~22 ms nesta máquina. 2 000 candidatos de 1,5 KB são os mesmos 3 MB outra vez: quem constrói
  candidatos a partir de um documento grande corta-o antes; os construtores param EM `limit`
  (pede-se um a mais e sabe-se que o tecto bateu sem construir a cauda).

### Changed (em relação às cópias que substituem)

- **`graph_candidates(..., baseline_nodes=0)`** — a marca `old` («esta aresta também é do caminho
  ANTIGO») dependia de uma constante do host (quantos nós o caminho antigo anda). É um facto sobre
  o OUTRO caminho, portanto passa a ser um argumento; `0` não marca nenhuma. O host passa o seu.
- **`edge_end`** — era `_end`, privada, e o bench do host importava-a; um nome privado importado de
  fora de uma lib é uma API que ninguém declarou.
- **O docstring de `edge_text` deixa de dizer «a MESMA forma que o `format_graph_context`»** sem
  qualificação: é a mesma FORMA, não os mesmos bytes — o detalhe aqui corta a 160 sem reticências,
  lá a 120 com `…`. Mantido como estava porque este é o texto que é PONTUADO, e um corte que mude
  move scores.
- **`docs/HOST_INTEGRATION.md`** ganha as duas costuras: como um host compõe as suas leituras com o
  `lexical` (e o que continua a ser dele — leituras, tamanho, relógio, calibração) e como re-exporta
  a `textfold` em vez de manter uma cópia.
- **Os docstrings de `textfold` perdem os nomes dos módulos do host** que cada passo servia e o
  caso que ilustrava a ordem; ficam as razões.

### Testes

- `tests/test_textfold.py` (11) — os sete primeiros MUDARAM-SE com a função (os três passos
  explícitos, o que a base deixa em paz, a idempotência em todo o Unicode e em 100 000 cadeias, os
  nomes em letras matemáticas — gerados, não colados —, o conjunto onde a ORDEM mudou e o conjunto
  onde o `casefold` mudou, sempre como CONJUNTOS e nunca como contagem: a contagem é da base
  Unicode do Python, e cresce entre 3.10 e 3.12); os restantes são a paridade da FUNÇÃO nesses dois
  conjuntos (responde à base nova, e as bases antigas divergem lá — o controlo), o `None`, e a
  `fold_label` declarada distinta.
- `tests/test_lexical.py` (23) — os sete primeiros MUDARAM-SE com o motor (termos, relevância nas
  duas línguas, o zero que nunca passa, a variante que só entra se acrescenta palavras, o salto
  só para a frente, o desempate, as stopwords no alfabeto do tokenizador), com os fixtures
  RE-INVENTADOS; os restantes são desta lib (o plural e o que ele não faz, o piso nesta escala,
  ids sem conteúdo, dedupe, `baseline_nodes`, `edge_text`, memórias sem id ou vazias, erro vs
  nada, top-k, desempate completo, `render`).
- `tests/test_lexical_cost.py` (3) — o gémeo de tempo e o seu par, e o tecto que pára a
  CONSTRUÇÃO e não só o resultado. O relógio é o CPU do processo, com o GC em pausa e **sem
  tracer**: esta CI corre a suíte sob `--cov`, e o tracer de linha quadruplicou a leitura (medido
  na perna 3.10: 86,6 ms sob cobertura, ~22 ms sem ela). É o custo do instrumento, não do código;
  o par é medido na mesma condição, para que o tecto não possa passar por o tracer estar ligado
  numa metade e desligado na outra.

## 0.1.2 — 2026-11-06 — o vocabulário de status deixa de ser escrito à mão dentro do SQL (2026-08-27)

### Changed

- **`adapters/postgres.py` passa a ler `EDGE_ACCEPTED`/`EDGE_PROPOSED` de `types.py` nos sete
  sítios em que os escrevia à mão dentro do SQL** — DDL da tabela, DDL da migração aditiva, os
  três ramos do `upsert_edge`, o filtro do `walk` e o do `neighbors`.

  **O ficheiro já importava as constantes e já as interpolava** — `_EDGE_VISIBLE` faz isso com
  o vocabulário de audiência, e a linha 1269 fá-lo com o próprio `EDGE_ACCEPTED`, a quarenta
  linhas de uma que escrevia `'accepted'` à mão. As duas metades do mesmo ficheiro discordavam
  sobre onde mora o vocabulário; agora não.

  **Porque isto não é cosmética: uma deriva aqui não levanta erro, deixa de casar.**
  `AND e.status = 'acepted'` é SQL válido que devolve zero linhas — o `walk` não alcança nada e
  o `neighbors` não revela ninguém, e o grafo parece **vazio** em vez de partido. Pelo outro
  lado, um DEFAULT fora do vocabulário é mapeado para `proposed` pelo `sanitize_edge_status` na
  leitura, e toda aresta nova sairia da travessia sem que ninguém lhe tivesse tocado.

  **O SQL renderizado é byte a byte o mesmo** (provado linha a linha contra `origin/main`: nove
  linhas tocadas, zero acrescentadas ou removidas, cada uma idêntica depois de desfazer a
  substituição). As duas formas de errar o escape de chaves na DDL são ruidosas — um `{}` por
  escapar é `SyntaxError` no import, um `{{}}` a mais é jsonb inválido que o Postgres recusa.

### Added

- **`tests/test_edge_status_vocabulary.py`** — nenhum adaptador escreve um valor de status à
  mão (prosa pode citá-lo, código não), o SQL só interpola constantes do vocabulário, e a
  **LISTA** fica presa: um quarto status torna o teste vermelho e obriga a rever cada consulta
  que filtra por status, em vez de derivar em silêncio. Um teste irmão prende o pressuposto do
  próprio verificador — a divisão no `#` só é segura enquanto nenhum fragmento de SQL contiver
  um `#`, senão o infractor estaria dentro da metade descartada.

- **Dois testes de integração que a mutação provou em falta**:
  `test_pg_a_proposal_re_proposed_still_MERGES_what_it_learned` (duas extracções da mesma
  aresta não revista são pares: a segunda **funde** o que aprendeu, e nada afirmava isso — o
  portão podia passar a reter em qualquer status guardado com a suíte inteira verde) e
  `test_pg_an_edge_written_without_a_status_column_is_ACCEPTED` (o DEFAULT da DDL, que as
  escritas deste pacote nunca exercitam porque `upsert_edge` manda sempre um status, mas que
  decide o que um backfill do host ou um restauro produzem).

## 0.1.2 — 2026-11-06 — a retenção passa a ver os scopes que nenhum tenant possui (2026-08-27)

### Added

- **`MemoryStore.memory_scopes()` / `maintenance.memory_scopes(store)`** — todos os scopes com
  memória, **incluindo os que já não têm dono**.

  **Não é uma excepção ao guarda de scope: é uma pergunta que o guarda nunca cobriu.**
  O `_require_scope` existe para impedir uma **leitura ATRAVÉS de scopes** — que uma consulta
  devolva conteúdo de vários contactos porque alguém passou vazio. **Enumerar CHAVES é outra
  pergunta**, e a fronteira que as mantém separadas é absoluta:

  > **identificadores à saída, NUNCA conteúdo.** Nem uma memória, nem um rótulo, nem uma
  > contagem por categoria. Uma lista de chaves e nada mais.

  `test_devolve_CHAVES_e_nunca_conteudo` prende-a, com controlo positivo (o segredo **está** na
  loja, logo a asserção mede a fronteira e não uma loja vazia) e com mutação: fazer o método
  devolver o conteúdo mata seis testes.

  **A razão de existir, inteira:** a retenção **não pode ser guiada por tenant**, porque o scope
  cujo tenant desapareceu é precisamente **o que mais precisa de ser podado** — ninguém o possui,
  ninguém vai pedi-lo, e mais nada o visita. Medido na caixa viva a 27/08: **14 scopes têm
  memórias, 13 têm tenant vivo**, e o que falta é `default/guest` com **29 memórias de
  VISITANTES** (pessoas que nunca se registaram), **com categorias que incluem `pii`**.
  **A regra salta exactamente quem tem menos base para ser retido.**

  Vive em `maintenance`, com nome próprio, e **não pede scope** — se algum dia passar a pedir,
  deixa de poder ver o órfão, que é a única razão de existir. Um teste prende também isso.

## 0.1.2 — 2026-11-06 — a poda pode CONTAR antes de apagar (2026-08-27)

### Added

- **`prune_memories(..., dry_run=True)` e `MemoryStore.delete_memories(..., dry_run=True)`**:
  devolvem quantas memórias **iriam** sair, sem tocar em nenhuma.

  **Porquê agora:** o `prune_memories` existe e está testado **desde sempre, e ninguém o chama** —
  varrido no host com controlo positivo (a mesma varredura encontra
  `from cogno_engram import maintenance` no `reembed.py`, portanto sabe achar). **A memória só
  cresce; nada sai por idade.** Ligá-lo é barato — a função difícil estava feita. O que faltava
  era poder **aprovar** a regra: retenção é irreversível, e ninguém deve descobrir o que uma
  regra de 120 dias remove **vendo-a remover**.

  **UM predicado, dois verbos.** O filtro é construído uma vez e só a cláusula da frente muda
  (`SELECT count(*)` em vez de `DELETE`). Contar com uma consulta à parte seria **re-derivar a
  regra que decide um apagamento**, e as duas divergiriam no dia em que um filtro fosse
  acrescentado — a forma de defeito que este repositório passa a vida a encontrar. Aqui *"o que
  iria"* e *"o que foi"* não podem discordar, e `test_the_dry_run_number_is_EXACTLY_what_the_real_run_removes`
  prende-o.

  **`dry_run` é opt-in nos DOIS níveis**, e o segundo foi apanhado por uma mutação sobrevivente:
  virar o default do ADAPTADOR passava os dez primeiros testes, porque o ajudante passa sempre o
  valor explicitamente. Mas `delete_memories` é porta pública — um chamador directo veria a
  faxina **parar em silêncio**, a devolver números certos e a não limpar nada.
  `test_the_PORTS_default_is_also_to_delete` fecha-o.

  **E o tecto de confiança ganhou a frase que faltava:** sem `max_confidence`, isto apaga um
  facto CONFIRMADO por ser velho — perda de dados vestida com a palavra "limpeza". O teste tem
  o seu próprio controlo (`test_WITHOUT_the_ceiling_the_confirmed_fact_would_go`), que prova que
  mede o tecto e não a idade.

## 0.1.2 — 2026-11-06 — o tipo do nó é normalizado na FRONTEIRA (2026-08-27)

### Fixed

- **`GraphNode.__post_init__` dobra a CAIXA do `node_type`.** O índice único do Postgres é
  `(scope, engram_fold(label), node_type)`: a metade do RÓTULO é dobrada, a do TIPO não era.
  `Rex/PERSON` e `Rex/person` seriam **duas linhas para uma coisa** — a mesma forma do
  `José`/`Jose`, com metade do trabalho já feito. **Uma identidade meio-dobrada é pior que uma
  crua, porque parece resolvida.**

  **Na FRONTEIRA e não num terceiro ajudante:** o `graph_context.ingest_entities` e o `hypnos` já
  normalizavam, e os dois estão certos — mas são caminhos de conveniência, não a porta. A forma
  DOCUMENTADA de entrar é construir um `GraphNode` e chamar `upsert_node`, que recebia o valor
  cru; e esta é uma lib **pública**, cujos consumidores não são só o nosso host.

  **PREVENÇÃO, não reparação, e a distinção é medida** — na caixa viva, às **03:26 de 27/08**:
  394 nós, **zero** fora de maiúsculas, **zero** pares que difiram só na caixa do tipo, com
  **controlo positivo** (a mesma forma de consulta encontra 10 grupos de mesmo-rótulo/tipos
  diferentes, logo sabe encontrar). Não há nada para migrar, e é isso que a torna barata hoje:
  **com uma única linha em minúsculas a resposta inverteria** — normalizar só na ESCRITA e migrar
  primeiro —, porque o `__post_init__` corre também quando os adaptadores constroem um nó A PARTIR
  DE UMA LINHA, e um objecto que discorda da sua linha faz um ler-modificar-gravar criar uma
  SEGUNDA linha em vez de actualizar a primeira.

  **Só a caixa.** Um tipo desconhecido é dobrado mas **não coagido** a `CONCEPT`: coagir aqui
  reescreveria um valor à SAÍDA da base, que é uma decisão diferente e com perda. Os ajudantes de
  escrita já coagem contra `VALID_NODE_TYPES` — é o trabalho deles.

  **Não resolve os 10 grupos** de `Anselmo/CONCEPT` vs `Anselmo/PERSON`: isso é desacordo semântico
  sobre o que a coisa É, outro eixo, e continua parqueado.

## 0.1.2 — 2026-11-06

### Added

- **`graph_stats`: o desempate segue a ordem do store (`id`), não o alfabeto.** O chamador
  anterior ordenava sobre o que o `list_nodes` devolvia — `ORDER BY id`. O primeiro corte
  desempatava por rótulo, igualmente determinístico e silenciosamente diferente: dois nós de
  grau 1 trocavam de lugar, e foi um teste do HOST que não foi escrito para esta mudança que o
  apanhou. **Um desempate é comportamento, e esta mudança é de custo.**

- **`KnowledgeGraph.graph_stats(scope, *, audience, top=5)` — o resumo do grafo em DUAS leituras
  agregadas, em vez de `1 + 3N`.** O chamador (a rota `knowledge_stats` do host) precisava de
  quatro números — total de nós, total de arestas, histograma por tipo, e os mais ligados — e
  **nada no porto sabia responder "qual é o grau de cada nó" em bloco**. Então listava todos os
  nós e pedia `get_node_context` para cada um; esse ajudante é ele próprio
  `find_node` + `walk` + `neighbors`, logo o custo real era `1 + 3N`.

  Medido contra Postgres real, ligações por chamada:

  | nós | antes | depois |
  |----:|------:|-------:|
  |  10 |    31 |      1 |
  |  50 |   151 |      1 |
  | 100 |   301 |      1 |

  Na caixa viva são **388 nós → 1165 ligações por cada abertura da página**, e crescia com o
  grafo. O `test_the_cost_stops_growing_with_the_graph` mede **duas** dimensões e não uma: um
  custo constante que por acaso igualasse o de um grafo não provava nada — é a INCLINAÇÃO que
  interessa.

  **É mudança de CUSTO, não de SIGNIFICADO**, e essa é a parte difícil de provar: um PR de
  desempenho que mexe num número em silêncio é pior que a versão lenta. Por isso o teste
  principal **não afirma os números** — recalcula-os pelo caminho antigo, nó a nó, e exige que
  os dois concordem. As regras que ficam intactas: nós contados pela regra de audiência
  (DERIVADA para leitor não-staff, logo um órfão é só-staff), arestas DISTINTAS por
  `(source, target, relation)` e **só ACEITES** — porque o grau antigo vinha do `walk`, e o
  `walk` não atravessa outro estado.

  A sonda de fuga de audiência (`test_audience_leak.py`) passou a cobri-lo, e **foi ela que
  apanhou a omissão**: um agregado não devolve linhas próprias e por isso não parece divulgação
  — mas `top_connected` carrega nós inteiros, e um total que conta os nós de outro contacto
  divulga que ele existe.

- **`GraphEdge.created_at` — a aresta passa a lembrar-se de QUANDO.** A coluna existe em
  `knowledge_edges` desde que a tabela existe (`created_at timestamptz NOT NULL DEFAULT now()`),
  é escrita em todas as arestas, e a dataclass **deitava-a fora**: a porta perdia-a entre a base
  e quem lê.

  Não é decoração. Uma vista de grafo por contacto serve para **verificar e corrigir**, e **um
  facto errado sem data não é corrigível** — quem olha não sabe se é de ontem ou de Março, logo
  não sabe se ainda vale.

  `None` significa "não veio de um store": quem constrói uma aresta para ESCREVER não pode saber
  a data, e inventá-la aqui tornaria "quando aprendemos isto?" respondível com o instante em que
  alguém construiu um objecto.

  Nos **dois** adaptadores, e a paridade é afirmada num teste: o Postgres lê a coluna (pelo
  construtor único `_edge_from_row`, cujo docstring já dizia que é ali que uma coluna nova deixa
  de ser carregada em silêncio); o in-memory carimba na PRIMEIRA inserção, como o `DEFAULT now()`
  faz — e preserva uma data que o chamador traga, senão um replay deixa de poder reproduzir o
  passado.

### Changed

- **A base descartável passou a ser o DESTINO por omissão das suítes que fazem `DROP TABLE`.**
  Dono, 2026-08-26: *"Já temos um test só para os testes de integração, isso deveria ser
  padrão."* A guarda de 2026-08-04 transformou o engano numa recusa, mas continuava a deixar a
  pessoa **escrever** um DSN — e a forma que causou o estrago é justamente a que a shell já
  tem à mão (`COGNO_PG_DSN` exportado, um `Ctrl-C`/`Ctrl-V` de distância de `ENGRAM_TEST_DSN`).

  **Antes:** `DSN = os.getenv("ENGRAM_TEST_DSN", "")` em cada módulo; variável por pôr →
  `pytest.skip`. **Agora:** `resolve_test_dsn()` — `ENGRAM_TEST_DSN` explícito ganha; sem ela,
  `engram_test` no servidor LOCAL que `COGNO_PG_DSN` já nomeia (ou nos defaults do libpq, que
  são o que o serviço do CI serve); nada à escuta → `""` → salta exactamente como saltava.

  O que torna isto seguro não é uma verificação, é uma **construção**: o nome da base nunca é
  trazido de lado nenhum, é **escrito** (`_for_test_database`). Dar a esta função o DSN exacto
  que causou a perda devolve o descartável — e `test_db_guard.py` pina isso nos dois sentidos,
  incluindo que TODO default nomeia uma base de teste, seja qual for o ambiente. Um
  `COGNO_PG_DSN` REMOTO não é adoptado: `engram_test` na instância gerida de alguém não é nossa
  para criar, quanto mais para largar.

- **A guarda passou a inspeccionar o DSN RESOLVIDO, não a variável crua.** Tem de olhar para a
  mesma string que os fixtures vão abrir, ou as duas divergem e só uma é verificada. É também a
  segunda rede sob o parágrafo acima: um erro em `_for_test_database` não destrói nada, porque
  o `pytest_collection_modifyitems` volta a recusar o nome.

- **`test_it_refuses_during_COLLECTION_and_not_once_a_test_is_running`** — `--collect-only` não
  abre ligação nenhuma, portanto se o aborto na mesma dispara, disparou primeiro. A distinção é
  a guarda inteira (uma verificação dentro de um fixture já deixou o `pytest` chegar ao ponto em
  que a instrução seguinte é `DROP TABLE`) e era invisível a qualquer asserção que só olhasse o
  código de saída de uma corrida completa.

- **O teste de convenção deixou de poder passar em vazio.** Ele varre os módulos que leem o DSN;
  como esses deixaram de nomear a variável directamente, o termo de busca é o que pode
  envelhecer em silêncio — agora afirma também que a varredura ainda os encontra (≥5).

### Fixed

- **`README.md` ensinava `ENGRAM_TEST_DSN=…@localhost:55432/postgres`** — uma base que existe em
  TODOS os servidores, produção incluída, e que a própria guarda recusa. O comando documentado
  abortava. Agora não há DSN para escrever: `-e POSTGRES_DB=engram_test` no contentor e `pytest`.

- **Um módulo diferente abortava o schema tal como uma tabela plana.** O conserto anterior
  perguntava se a tabela estava particionada; `relkind` diz PARTICIONADA, **não com quê**. Medido
  na caixa demo a 2026-08-26, logo a seguir a esse merge: `turn_traces` com quatro filhos, o host
  a pedir oito, `partition "turn_traces_p4" would overlap partition "turn_traces_p0"` — e o grafo
  de conhecimento vem DEPOIS do laço. Mesma classe, mesma consequência, gatilho diferente.

  Agora há **duas defesas, e cada uma faz o que a outra não faz**: a sonda conta os filhos
  (`pg_inherits`) e, divergindo do pedido, salta com os DOIS números no evento
  (`reason=exists_with_4_partitions requested=8` — accionável, ao contrário de "would overlap");
  e o próprio DDL corre em transacção aninhada, rebaixando `InvalidObjectDefinition` e
  `InvalidTableDefinition` ao mesmo evento. A segunda existe porque perguntar nunca cobre todas
  as formas: uma tabela em LIST/RANGE de um produto pai, ou com outra CHAVE de partição, passa
  nas duas sondas e só a instrução a descobre. Qualquer outro erro (permissões, disco, um bug a
  sério) continua a levantar — esses não são "esta tabela tem história".

  O laço saiu para `_partition_existing_table`, com a razão inteira num docstring em vez de
  trinta linhas de comentário dentro do `ensure_schema`.


- **`ensure_schema` dizia-se idempotente e não era, contra uma base criada PLANA.**
  `CREATE TABLE IF NOT EXISTS turns (...) PARTITION BY HASH (scope)` é um NO-OP quando a tabela
  já existe — o Postgres não verifica que a definição bate — portanto uma base nascida sem
  partições (host antigo, ou `partition_by_scope=False`) chegava ao laço de partições com uma
  tabela plana, e o `PARTITION OF` levantava `InvalidObjectDefinition: "turns" is not
  partitioned`.

  Isso abortava a chamada INTEIRA, e o grafo de conhecimento é criado **onze instruções depois**.
  Medido numa caixa real a 2026-08-25: `sessions`/`turns`/`memories`/`turn_traces` existiam e
  `knowledge_edges` **não**, portanto o host corria sem grafo, o `/health` dizia `stale`, e a
  única pista no log era um erro de particionamento. O remédio documentado
  (`python -m cogno_host.migrate`, anunciado como idempotente) nunca podia consertá-lo, porque
  era exactamente a chamada que morria.

  **Particionamento é DÉBITO; as tabelas e colunas depois dele são CORRECÇÃO.** Uma optimização
  não pode ser fatal a um passo de correcção atrás dela. Agora a tabela é perguntada antes: se
  existir não-particionada, sai um `ERROR` que nomeia a tabela e o remédio
  (`event=partitioning_skipped`), salta as partições DESSA tabela e continua. Converter plana →
  particionada mexe dados e é decisão do operador, nunca efeito colateral de pedir um schema.

  Pinado nos dois sentidos: uma base plana recebe o resto do schema (e a tabela fica plana — o
  salto não converte), e uma base particionada continua a receber as suas partições.

### Added

- **`audience` na ARESTA: o tenant vê tudo, um identity só a sua vida.** Decisão de produto de
  2026-08-25. A coluna vai na aresta e isso é forçado, não preferido: `knowledge_nodes` é único
  em `(scope, lower(label), node_type)`, logo o nó "Maria" é UMA linha para o tenant inteiro —
  dois contactos que mencionem uma Maria partilham-na, e não há "a Maria do José" para marcar.
  A ARESTA é que é dele. Visibilidade de nó é DERIVADA: um nó é visível quando alguma aresta
  que o leitor pode ver lhe toca; um nó órfão é só de staff.

  Valores: `''` **não classificada** (staff sim, contacto não), `tenant` (facto de negócio, todos),
  `identity:<id>` (a vida de um contacto). Produzidos só por `audience_for`/`sanitize_audience`.
  **O default é fail-CLOSED para o contacto**: um escritor que se esqueça custa um bloco em
  falta — visível, chato, seguro — e nunca uma fuga. Dois discriminadores neste código nasceram
  permissivos (`status` a `accepted`, `source_session` vazio) e ambos tiveram de ser desfeitos
  depois de já terem falado.

  **`audience` é keyword OBRIGATÓRIO** nas nove leituras que podem devolver dado de contacto.
  Com um opcional, esquecer devolve TUDO e a falha é silenciosa; obrigatório, esquecer é
  `TypeError` na chamada. Medido: ao pôr o keyword, **72 chamadas** na suíte deste repo
  falharam, as 72 por falta do argumento — nenhuma mudança silenciosa de comportamento.

- **`KnowledgeGraph.has_edges(scope, label)`** — o predicado de órfão, sem audiência e sem
  status, de propósito. O chamador é o `prune_orphan_nodes`, que APAGA: ali uma leitura
  filtrada não estreita o que se vê, alarga o que se destrói — um nó cujas arestas são todas de
  outro contacto pareceria solto e seria removido. A pergunta "aponta alguma coisa para este
  nó" não tem audiência. Achado em revisão, antes de entrar.

- **`maintenance.classify_edge_audience`** — a migração das arestas antigas. Carimbo vazio →
  `tenant` (só staff/admin/KB escreve sem sessão); carimbo cheio → a vida desse contacto, com o
  mapa sessão→identity injectado pelo host. Sessão irrecuperável fica `''`: staff continua a
  ver, nenhum contacto vê, e é um "não sei" honesto em vez de um dono errado. `dry_run=True`
  primeiro, idempotente, e testada verbatim.

- **`propose_relations` aceita um PREDICADO** (`(source, target, relation) -> bool`), não só um
  booleano. "Rever tudo ou não rever nada" é a granularidade errada para o que a opção protege:
  as arestas que viram uma frase sobre uma PESSOA ("sua esposa Maria") são uma classe pequena e
  nomeável; as outras ("a clínica aceita Unimed") são factos de domínio que um walk deve
  continuar a afirmar. O tudo-ou-nada obriga um host a escolher entre falar alegações não
  revistas sobre a família de alguém e perder o bloco de conhecimento inteiro — e o primeiro
  host a encontrar essa escolha tomou a primeira opção sem reparar, durante meses, em produção.
  Mesma forma e mesma costura do `edge_filter`. Um predicado que LEVANTA devolve `proposed`,
  nunca `accepted`: uma aresta que ninguém conseguiu classificar espera por um humano.

- **Edge curation** — `GraphEdge` gains `attributes` (free-form detail: `{"age": 8, "note": …}`)
  and `status` (`accepted` | `proposed` | `rejected`), plus `VALID_PROXIMITY_RELATIONS`, a closed
  vocabulary for the relations that describe a person's close world.

  Who **asserted** an edge decides whether it may be spoken. An edge becomes a sentence the agent
  states about a person as if it knew — "your son Pedro" is either a kindness or an invention —
  so a host asserts and an LLM extraction proposes.

- `KnowledgeGraph.pending_edges(scope)` / `set_edge_status(...)` — the curation queue and the
  verdict. **`walk()` returns accepted edges only and has no flag to say otherwise**: a walk
  feeds the prompt, and a keyword that could turn the filter off is a keyword someone eventually
  passes. A proposal is also skipped by the TRAVERSAL, not merely filtered from the result —
  otherwise it decides what the walk can reach and leaks the same unverified claim one hop away.
  `format_graph_context` repeats the filter at the last step before text, as defence in depth.

- `hypnos.periodic_consolidate(propose_relations=True)` — Tier 2 writes its extracted edges as
  `proposed`. **Opt-in**: flipping the default would silently empty the graph block of every host
  already running, with nothing in the logs saying why.

- **`KnowledgeGraph.count_nodes(scope, *, label=None)`** — how many nodes a scope holds, or how
  many carry a label, as a **query** instead of a page.
  `list_nodes` is `ORDER BY id LIMIT n`: no label filter, no offset. A caller asking *"is this
  label unique in this scope?"* over it gets the right answer only while the tenant stays smaller
  than the page — and a homonym created past the cut is invisible. That was a live defect: the
  host had to refuse to answer whenever the page came back full, because the alternative was
  speaking a stranger's facts about a contact.
  `lower(label)` on both sides, matching `find_node` and the `walk` seed — a case-sensitive count
  would answer a different question from the one the caller is about to act on.
  **Contract change:** `KnowledgeGraph` is `@runtime_checkable`, so a host with its own adapter
  must add the method to keep satisfying it.

### Changed

- **O comentário do índice `idx_turn_traces_scope_time` passa a dizer o que foi medido**, em três
  pontos onde afirmava de mais: contradizia-se ("não tinha índice nenhum que a servisse" vs "o
  ramo `scope = %s` já era servido pela UNIQUE" — o segundo é o correcto); citava
  `idx_turns_scope_time` como o irmão que "já tinha" o índice, quando esse irmão é btree COMUM e
  pelo mesmo argumento não serve o ramo do LIKE dele próprio (medido a 200k, `admin_turns` e
  `admin_scopes` dão ambos `Parallel Seq Scan on turns` — os outros dois consumidores do padrão
  ficam NOMEADOS lá); e o `created_at` no segundo lugar, onde uma corrida única dizia "empate" e
  sete dizem 10,97 ms contra 4,84 ms com as distribuições sem sobreposição. O `DESC`, esse, nunca
  é lido (o `Sort` explícito por cima do `BitmapOr`) e fica por consistência de forma.

- `PostgresStore.save_turn_trace` now honours `TurnTrace.created_at` when set (the
  in-memory adapter always did); absent, the column default stamps the row as before.
  A backfilled or imported trace no longer reads as "now", so a `since` window over it
  means what it says.

- Postgres: `knowledge_edges` gains the two columns, with an **additive `ALTER TABLE` migration**
  (`CREATE TABLE IF NOT EXISTS` is a no-op against a live table) and an index on `(scope, status)`.
  The backfill DEFAULT is `accepted` — nothing a host already asserted becomes unreviewed
  overnight. Re-asserting an edge **merges** attributes and may PROMOTE a proposal, but can never
  demote a verdict: a review that the next LLM pass could expire is a review nobody would do.

- `format_graph_context` renders `attributes` as a bounded parenthetical
  (`- José --[PARENT_OF]--> Pedro (age: 8; note: …)`), newline-flattened.

- `sanitize_edge_status` distinguishes **absent** (`None`/`""` → `accepted`, back-compat) from
  **present-but-unreadable** (a typo → `proposed`). Folding a typo into `accepted` would invert
  the caller's intent in the one direction the feature exists to prevent. Normalisation runs in
  `GraphEdge.__post_init__`, so the two stores cannot disagree.

- `neighbors()` and `get_node_context()` obey the same rule as `walk()` in both adapters: an
  unreviewed edge still DISCLOSES its endpoint, and `NodeContext` hands both fields to one caller.

- `pending_edges` returns **oldest first** in both adapters, so a bounded queue drains.

- `rejected` is sticky — `set_edge_status` is the only way back (`upsert_edge` cannot tell a
  deliberate correction from a re-extraction).

Callers that never set `status` are unaffected **in data**: the default is `accepted` and every
existing walk returns what it returned before. The **contract** does change — `KnowledgeGraph` is
`@runtime_checkable` and gained `pending_edges`/`set_edge_status`, so a host with its own adapter
stops satisfying it under mypy/`isinstance` until it implements both.

### Fixed

- **Duas regressões que a própria dobragem introduziu, achadas em revisão adversarial:**
  - **O rótulo ACENTUADO perdia-se.** `ON CONFLICT` nunca escrevia `label`, portanto a primeira
    grafia a chegar ficava para sempre — e como o argumento desta funcionalidade é que "o contacto
    escreve o nome sem acento metade das vezes", a grafia SEM acento é a que chega primeiro com
    mais frequência. O contrário exacto do que o módulo promete. Agora a grafia com diacríticos
    SOBE e nunca desce (`folding.has_diacritics`, uma definição, os dois adaptadores).
  - **`delete_node` apagava DOIS nós.** `José` como PERSON e `Jose` como CONCEPT coexistem
    legalmente depois da migração, mas o comando recebe só um RÓTULO — e apagava ambos, com as
    arestas de ambos atrás por `ON DELETE CASCADE`. O `cogno-ui` chama-o com um id que o host
    converte em rótulo: o operador clicava num nó e perdia outro. `set_edge_status` e
    `set_edge_audience` alargavam igual, e a segunda é um controlo de PRIVACIDADE. Os três passam
    por `_one_node_id`: rótulo exacto ganha, ambíguo RECUSA. E `_resolve_node_id` (que cria a
    ligação, não destrói) passa a preferir o exacto de forma determinística em vez de `LIMIT 1`
    sem ordem.

- **O diagnóstico de colisão funciona também sem autocommit.** `ensure_schema` é API pública e
  recebe as duas espécies de conexão; sem autocommit o CREATE falhado envenenava a transacção, o
  diagnóstico degradava para lista vazia, e o operador recebia a chave dobrada que este módulo diz
  que ele não precisa. E deixou de truncar em silêncio aos 20 grupos.

- **REQUISITOS NOVOS do adaptador Postgres, e são duros.** `ensure_schema` passa a exigir:
  - a extensão **`unaccent`** disponível e instalável no schema `public` (o `ensure_schema`
    corre o `CREATE EXTENSION`, mas o pacote `postgresql-contrib` tem de estar presente);
  - suporte a **ICU** — a função de dobragem usa `COLLATE "und-x-icu"`, e sem ele o Postgres
    responde `collation "und-x-icu" for encoding "UTF8" does not exist`. Falha **cedo e alto**,
    na criação da função e portanto no primeiro `ensure_schema`, não numa consulta meses depois.

  Nenhum dos dois é exótico em PG ≥ 15 (a imagem `pgvector/pgvector:pg16` tem ambos), mas um
  requisito que só existe no código é um requisito que alguém descobre em produção.

- **Ferramenta de fusão para as colisões que a identidade nova cria**
  (`cogno_engram/fold_migration.py`): `fold_collisions()` devolve o relatório — que nós, que
  rótulos, quantas arestas cada um — e `merge_fold_collisions()` aplica, **com `dry_run=True` por
  omissão**. O `ensure_schema` continua a recusar-se a fundir sozinho, e isso está certo; mas
  parar aí deixava o operador com um traceback e um `psql`, e o SQL que ele escreveria à pressa é
  exactamente o perigoso: em Postgres as arestas referenciam `source_id`/`target_id` com
  `ON DELETE CASCADE`, portanto **apagar o nó duplicado leva as arestas dele consigo, sem aviso**.
  A ferramenta reponta primeiro e apaga depois, remove as que passariam a duplicar ou a apontar
  para si próprias, e guarda o rótulo perdido em `attributes.aliases` — perder a grafia é perder
  informação, e é o alias que permite desfazer a fusão à mão.

  Sem esta ferramenta o estado depois de uma migração recusada é pior do que parece, medido: o
  índice antigo de pé, a função criada, o índice novo ausente — e o código novo a ler isso faz
  **todo `upsert_node` levantar** até alguém fundir à mão. A ferramenta é o que separa "migração
  recusada com instrução" de "grafo morto para escrita".

- **`José` e `Jose` passam a ser a mesma pessoa — e `find_node` deixa de perder o nó sob collation
  `C`.** Decisão de produto do dono: num CRM que recebe WhatsApp, o contacto escreve o nome sem
  acento metade das vezes, e um grafo que trate os dois como nós distintos parte a vida da pessoa
  em duas.

  O defeito por baixo era outro e mais estreito: a identidade de nó era `lower(label)` no Postgres
  e `label.lower()` no Python, e **as duas discordavam**. Num cluster `LC_COLLATE 'C'` o `lower()`
  do Postgres nem sequer dobra maiúsculas acentuadas — `lower('JOSÉ')` dá `'josÉ'` — logo
  `find_node(scope, "JOSÉ")` devolvia `None` para um nó gravado como `josé`, enquanto o adaptador
  in-memory acertava. Medido: 7 de 14 rótulos falhavam sob `C`, 0 sob `en_US.utf8`.

  Agora há **uma** definição, `cogno_engram/folding.py::fold_label`, e as duas metades correm-na:
  o Python directamente, o Postgres pela função `engram_fold` que o `ensure_schema` cria. Três
  camadas, todas necessárias e todas medidas: `casefold()` (trata `ß`→`ss`, que `lower` não),
  NFD + remoção de marcas combinantes (tira o acento), e uma tabela de transliteração de 15
  entradas **derivada do `unaccent` do Postgres** (`æ`→`ae`, `ø`→`o`, `ł`→`l` — caracteres sem
  decomposição combinante, que o passo 2 deixaria intactos).

  `tests/test_folding_parity.py` re-deriva a tabela contra um Postgres a sério e falha se deixar
  de bater: uma cópia de um dicionário que vive noutro processo apodrece em silêncio, e apodrecer
  aqui significa os dois adaptadores darem respostas diferentes à mesma pergunta. O alfabeto
  coberto está DECLARADO — Latin-1 Supplement + Latin Extended-A, onde vivem os nomes
  pt/es/en/de/fr/it. Fora dele os dois lados podem divergir (medido: sigma final grego).

  **A migração pode FALHAR, e isso é o comportamento certo.** Numa base que já tenha `José` e
  `Jose` como nós separados, o índice novo recusa-se a nascer — e o `ensure_schema` levanta com os
  rótulos em conflito NOMEADOS, em vez da chave dobrada que o Postgres reporta. Fundir
  automaticamente escolheria um dos rótulos e mudaria as arestas do outro de dono, em silêncio,
  num grafo cujo propósito é dizer factos sobre pessoas.

- **O teste de plano do índice da subárvore ficava VERMELHO em código correcto.** Ele afirmava o
  NOME do índice; num cluster com collation `C` (`initdb --locale=C`, `postgres:alpine`, qualquer
  base criada `LC_COLLATE 'C'`) a UNIQUE pré-existente já serve ambos os ramos do OR, não há Seq
  Scan nenhum — e o teste falhava com uma mensagem a dizer o contrário do que o plano mostrava.
  Passa a afirmar a ausência de `Seq Scan`, que é a propriedade do próprio título e é verdadeira
  sob `C`, `en_US.utf8` e ICU. Reproduzido: versão antiga sob `C` vermelha, nova verde.

  Segundo defeito no mesmo teste: ele copiava à mão uma aproximação do SQL em vez de exercitar o
  `admin_traces`. Uma garantia de desempenho sobre uma consulta que ninguém emite não é garantia
  — medido, trocar o predicado por um curinga à cabeça (que nenhum índice pode servir) deixava-o
  VERDE. Agora o SQL é capturado do método e é esse que vai ao EXPLAIN; essa mutação passou a
  matar. O que ele continua a não apanhar, dito na docstring, é deriva do ORDER BY — um
  `BitmapOr` nunca preserva ordem, o plano acaba sempre num `Sort`, e a propriedade sob teste é
  insensível a ela.

- **O índice da subárvore passa a ser verificado no modo PARTICIONADO**, que é o que a produção
  corre (`cogno_host/migrate.py::init_db` usa `partition_by_scope=True`). Aí o índice do pai é
  propagado aos filhos sob nome auto-gerado, o nome do pai nunca aparece num plano, e uma
  asserção de plano exigiria linhas suficientes para cada partição passar o limiar — minutos de
  teste. É por isso, deliberadamente, uma asserção de DDL: prova que o índice EXISTE em cada
  partição, não que o planeador o escolhe lá (tecto dito na docstring).

- **O irmão `idx_turns_scope_time` tinha o MESMO defeito que o índice dos traços corrigiu.** Ele
  era btree COMUM, e num collation que não seja `C` um btree comum não serve `LIKE 'prefixo/%'` —
  portanto `admin_turns` e `admin_scopes` varriam a tabela inteira, COM o índice presente. Este
  ficheiro chegou a citá-lo como o irmão que "já tinha" o índice; estava ao contrário.

  **Substitui em vez de acrescentar, e a escolha é medida** — 200k linhas, tenant a ~10% da
  tabela, medianas de 7–9 corridas por célula:

  | índice | tamanho | escrita 20k | subárvore |
  |---|---|---|---|
  | btree comum (o antigo) | 24 MB | 121 ms (117–142) | **Seq Scan**, 18–24 ms |
  | os DOIS | 34 MB | 152 ms (133–165) | Bitmap Heap, 10 ms |
  | só `text_pattern_ops` | 24 MB | 115 ms (103–163) | Bitmap Heap, 8–12 ms |

  Manter os dois custaria +10 MB e ~26% de escrita na tabela mais quente do schema, para nada: o
  `text_pattern_ops` serve TAMBÉM o ramo `=` e mantém o Index Scan ordenado da consulta de
  igualdade+ordenação (0,087 vs 0,094 ms). A ordem de saída do `admin_scopes` é idêntica — o
  `ORDER BY scope` usa o collation da coluna, não a opclass do índice.

  **O nome muda de propósito:** `CREATE INDEX IF NOT EXISTS` com o nome antigo e definição nova é
  um no-op SILENCIOSO, e o conserto subiria inerte em toda a instalação existente. Nome novo
  (`idx_turns_scope_pattern`) + `DROP` do antigo, nesta ordem — se o processo morrer entre os
  dois, fica-se com dois índices (lento a escrever, correcto a ler) e não com nenhum.

- **Os irmãos do `admin_traces` não tinham guarda nenhuma a fixar que CHAMAM o escaping.**
  `_subtree_like`/`_SUBTREE` são partilhados por `admin_turns`, `admin_scopes` e `admin_traces`,
  portanto qualquer mutação DENTRO do helper morria pelos casos do `admin_traces` — o que dava a
  impressão de que o padrão estava coberto. Medido: trocar `like = self._subtree_like(prefix)`
  por `like = prefix + "/%"` dentro do `admin_turns` **sobrevivia a 236 verdes** e devolvia
  `['tXa/u1', 'tZa/u9', 't_a', 't_a/u1']` — com o `user_input` de outros tenants. Idem
  `admin_scopes`. Ambas as mutações morrem agora.

- **Ao nível do BANCO só um dos três metacaracteres do LIKE era exercitado.** O caso adversarial
  de integração usava um único prefixo, contendo `_`; medido, uma mutação que escapasse `\` e `_`
  mas não `%` sobrevivia ao ficheiro de integração inteiro (40 verdes). Passa a ser parametrizado
  sobre `_`, `%` e `\` — e um censo contra o banco confirma que são exactamente esses três, de 31
  caracteres de pontuação/espaço. As três mutações por metacaractere morrem.

- **`admin_traces` ganha o índice que o irmão já tinha.** A leitura de subárvore filtra por escopo
  + `created_at` e ordenava sem índice nenhum — enquanto o `admin_turns`, igualmente uma leitura de
  manutenção, tem o seu (`idx_turns_scope_time`). A assimetria era o achado; o custo absoluto ainda
  não doía.

  **`text_pattern_ops` não é decoração**, e é onde a correcção "óbvia" falha: a base corre em
  `en_US.utf8`, e num collation que não seja C um btree COMUM **não serve** `LIKE 'prefixo/%'`.
  Medido em 200k linhas, com um tenant a 0,025% da tabela:

  | índice | plano | tempo |
  |---|---|---|
  | nenhum | Parallel Seq Scan | 12,8 ms |
  | btree comum | Parallel Seq Scan | 13,0 ms — nem é considerado |
  | `text_pattern_ops` | Bitmap Heap Scan | **0,21 ms** |

  O ramo `scope = %s` já era servido pela UNIQUE `(scope, session_id, turn_n)`; faltava o ramo do
  LIKE, e é por isso que o `BitmapOr` do plano usa os dois. O teste afirma o **plano**, não a DDL —
  uma asserção de DDL passaria com um índice que o planeador nunca escolhe, que é exactamente o
  estado que a correcção óbvia produz.

- **[HIGH] `delete_edges_by_session(scope, "")` apagaria a classe protegida.** Um id de sessão
  em branco não é um wildcard: casa com todas as arestas de `source_session` vazio, que é
  exactamente o que nada automatizado escreve — as notas que um HUMANO ou a API de admin lá
  puseram. Um turno com dislike a chegar com id vazio apagava-as todas, e um
  `DELETE ... WHERE source_session = ''` lê-se como inteiramente normal num log. Os dois
  adaptadores passam a recusar (`ValueError`) em vez de devolver 0 — um id vazio ali é bug do
  chamador, e engolir esconde o bug fingindo que a poda correu.

- **A read hands back a COPY, at all four doors.** `walk()`, `get_node_context().edges` and
  `upsert_edge` (which stored the CALLER's object) returned live references into the in-memory
  store, so a caller that touched what it was given changed what the prompt says — while
  Postgres, which builds fresh rows, did not. Measured side by side:
  `walk(...)[0].attributes["note"] = "LEAKED"` rendered into the in-memory block and not into
  the Postgres one. Same code, two prompts, on the invariant the curation feature is.

  The copy is also deep enough to matter: `dataclasses.replace` alone shares the `attributes`
  dict with the store, and that dict is what `format_graph_context` renders.

## 0.1.1 — 2026-08-02

Maintenance ops for an embedding-model switch.

- `reembed_knowledge_nodes`: only `memories` had a re-embed op, so a graph node
  left in the old vector space became silently unreachable by
  `find_nodes_by_embedding` — re-embedding one store and not the other left the
  system half-migrated in a way nothing reported.
- Both re-embed ops now prefer the embedder's `embed_batch` when it offers one,
  falling back to sequential `embed`. Re-embedding is the bulk operation by
  definition, and against a metered provider the difference is latency and
  rate-limit headroom.

## 0.1.0 — 2026-07-25

First public release on PyPI.

Persistence substrate for the Cogno cognitive pipeline — memory store, knowledge graph, conversation buffer, and sleep-time consolidation (hypnos)
