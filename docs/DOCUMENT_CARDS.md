# The card of a document — `cogno_engram.document_cards`

A search of the text answers with passages. It does not say which version they are of, what that version took the place of, or whom it names. And «the summer timetable» is the name of a document: it may be in none of its passages.

So every version of a document that came into use gets a [card](CARDS.md). It says what the version is, and points at the version it took the place of and at each person it names. A document is then found by the words of its card, without a model and without an embedding. When the cards do not tell two documents apart, the answer says so, and you search the text.

Nothing here runs by itself. You call it, and it opens neither the document store nor a model: it is given what they answered.

## What a card says

| Field | Who says it | What it is |
| --- | --- | --- |
| `title`, `media_type` | the document store | as the document has them |
| `profiles` | the document store | the labels that may read the document, while this version is in use. A card takes 200 of them: with more, `write` refuses the version (`bad_value`) |
| `sent_at` | the document store | when the file was sent |
| `in_use_at` | the document store | when the version came into use: it holds from there on |
| `document_date` | you | the day that the document itself declares: `2031-03-01`, `2031-03` or `2031` |
| `document_type` | you | what it is, in a word of your list. It is searched, so write it as people say it: `price list`, and not a code |
| `summary` | you | what it is about, on one line |
| `aliases` | you | other names that people give it |

The first five come from the store and are `derived`. The others are a `CardField` of yours, with its origin and its author: `derived` by your `code`, `stated` by the `sender` of the file, or `predicted` by a `model`, whose word is only a guess. `VOCABULARY` has these words. With more of your own, make a `CardVocabulary` out of its `fields`, `relations` and `authors`.

**What nobody knows is not there.** A date that the document does not write is left out. It is never today, and `state.fields.get("document_date")` is `None`. A `None`, a blank text and an empty list count as not known. A date that is no date is refused.

**An old version keeps the labels it had.** In the document store the labels belong to the document, so to open it to one more of them opens what it used to say as well. The card knows who could read each version then, and a version is given to whoever could read it **then** and may read the document **now**. Only labels that are `derived` open anything: what a person says of them, or a model guesses, does not.

Two links start at a card. `replaces` goes to the version before it, and the number of that version is the proof (`new_version`). It may also go to another `document`, when somebody answered that this one takes its place (`answer`). `cites` goes to a `person`, and the proof is the passage where her full name is written (`full_name`). The card of a person is only a key: make it say nothing, neither a name nor a phone number.

| Call | What it is for |
| --- | --- |
| `DocumentVersion.of(document, text=None, *, before=None, owner=None)` | the version in use, out of what the document store answers. `text` is what `read_version` gave for it, in a store that keeps old versions |
| `write(store, realm, version, *, erased, said=None, cites=(), by="code")` | writes its card, and answers with the number of the last state |
| `describe(version, *, said=None, cites=(), by="code")` | the same card without writing it: a `DocumentCard`, with its key, its fields, its moment and each `CardLink` |
| `find(store, realm, question, *, may_read, profile, compare=False, scope=None, words=…, floor=0.3, limit=5)` | the documents whose card has the words: a `FoundDocuments`, with a `FoundDocument` for each one |
| `could_read(state, profile)` | whether the version that this state is of was open to one of these labels then |
| `scope_of(owner, document)`, `version_key(owner, document, number)`, `document_of(key)` | where the cards of a document live, the key of one version, and the way back from a key |
| `one_line(text, most=600)` | any text as a field takes it: on one line, and not longer than that |

## Writing it

```python
from cogno_engram import (CardField, CardKey, InMemoryCardStore, InMemoryDocumentStore, document_cards,
                          ingest_document)
from cogno_engram.document_cards import VOCABULARY, Cited, DocumentVersion, one_line, scope_of, version_key

docs = InMemoryDocumentStore(embedding_dim=1, keep_old_versions=3)
cards = InMemoryCardStore(VOCABULARY)                    # or PostgresCardStore(VOCABULARY, dsn=DSN)

class Embedder:                                          # yours
    async def embed(self, text):
        return [1.0]

async def erased(key):                                   # yours: see «Erasing», below
    return False

async def send(title):
    return await docs.create_document("acme/kb", title=title, profiles=["GUEST"], media_type="text/markdown")

async def publish(document, data, **said):
    before = (await docs.get_document("acme/kb", document.id)).active
    out = await ingest_document(docs, "acme/kb", document.id, data=data, embedder=Embedder(),
                                embed_model="example@1")
    now = await docs.get_document("acme/kb", document.id)
    if out.status == "ready":
        await document_cards.write(cards, "acme", DocumentVersion.of(now, before=before), erased=erased, **said)
    return now.active

timetable = await send("Ferry timetable")
await publish(timetable, b"# Winter\n\nThe first boat leaves at ten.")
read = await publish(timetable, b"# Summer\n\nFrom March 2031 the first boat leaves at eight.",
                     said={"document_date": CardField("2031-03", "derived", "code")})
```

**Make this call after every publication, every re-index and every `set_profiles`.** It is one call for all of them, and to repeat it writes nothing more. So a job that stopped in the middle is run again, and it ends the same.

* A new version gets a card of its own, which points at the one before. That one does not change, and neither do its labels.
* After other labels, the card of the version in use has them too. Until then, whoever the document was opened to does not find it by its card.
* A document that is indexed again has the same file under a new number. It is the same version, so its card moves to that number, with its links and with the two moments it had. This is what `before` is for: the version that was in use right before this one, read just before the job. Without it, the old card stays behind under the old number. Do not run two jobs on one document at the same time.
* A field that `said` does not name stays as it was. Name it with `None` to take it out.
* A document that you had before the cards gets one by the same call, for the version in use. Its older versions get none: nobody knows who could read them then, so they are not compared with.

**What a model says comes later, and it is about one text.** Ask it after the publication, outside of any turn, and once for each version. Give it the text that is served (`read_served`) and not the file: what `withhold` kept out of the index is still in the file, and a summary could tell it. By the time it answers, another text may be in use, so look before you write:

```python
answer = {"summary": "When the boats leave, from the north quay,\nin summer.", "aliases": ["boat times", "sailings"]}
now = await docs.get_document("acme/kb", timetable.id)
if now is not None and now.active.sha256 == read.sha256:            # still the text that the model read
    await document_cards.write(
        cards, "acme", DocumentVersion.of(now), erased=erased,
        said={"summary": CardField(one_line(answer["summary"]), "predicted", "model"),
              "aliases": CardField([one_line(name, 120) for name in answer["aliases"]][:20], "predicted", "model")})
```

**A person is cited when her full name is written**, and never because a model said so. Find the name by code, and give the key you have for her. A name that two people have is the name of neither: cite nobody.

```python
kim = CardKey("acme/p-17", "person", "p-17")
now = await docs.get_document("acme/kb", timetable.id)
await document_cards.write(cards, "acme", DocumentVersion.of(now), erased=erased,
                           cites=[Cited(kim, f"kb:{now.id}.{now.active.version}.0")])
```

**One document may take the place of another**, when the person who sends it says so. That is one link more, and from then on the older document is not found, unless it gets a new version:

```python
fares, prices = await send("Fares"), await send("Prices and fares")
old, new = await publish(fares, b"# Fares\n\nOne shell."), await publish(prices, b"# Prices\n\nTwo shells.")
await cards.link("acme", version_key("acme/kb", prices.id, new.version), "replaces",
                 version_key("acme/kb", fares.id, old.version),
                 proof="answer", proof_ref="form-9", by="sender", at=new.finished_at)
```

What a store refuses is refused before anything is written, except `scope_moved`: only the store knows that a key lives somewhere else, and it says so when it comes to that key. A new version has no card then, until the call is made with the key that the store has, or without it.

## Finding a document

```python
readable = {one.id for one in await docs.readable_documents("acme/kb", profile="GUEST")}

def may_read(key):
    about = document_cards.document_of(key)
    return key == kim or about is not None and about[0] in readable

found = await document_cards.find(cards, "acme", "the SUMMER timetable", may_read=may_read, profile="GUEST",
                                  compare=True)
for one in found.items:
    _, number = document_cards.document_of(one.card.key)
    _, earlier = document_cards.document_of(one.previous.card.key)
    print(one.card.state.fields["title"].value, number, earlier, one.score, one.named)
print(found.verdict, found.separates, found.truncated)
#> Ferry timetable 2 1 1.0 0.5
#> one True False

found = await document_cards.find(cards, "acme", "fares", may_read=may_read, profile="GUEST")
print([one.card.state.fields["title"].value for one in found.items])
#> ['Prices and fares']
```

`find` reads the keys of the documents, keeps the highest number of each, and compares the words of the question with the card of that version: its title, aliases, type and summary. An old version is never an answer. Neither is a document that another one took the place of. `score` is the share of the words of the question that the card has, and `named` is the share that is in its title, aliases or type. The best score comes first, then the best `named`, then the version that came into use last. Below `floor` a card is no answer. `floor` and `limit` are those that the library has for ranking, and nobody measured them on cards: measure them with your documents.

| `verdict` | What it means | What to do |
| --- | --- | --- |
| `one` | one document is ahead of all the others | answer from it |
| `tied` | another one has as many of the words in its names as the first, or in the whole card when no name has any: the cards do not tell them apart | search the text, or ask which one |
| `none` | no card that this reader may read has enough of the words | search the text |
| `cut` | there is more than one read looks at, so the best may be another | search the text, or give a narrower `scope` |

`found.separates` is `True` for `one` alone. It says that nothing else does better, and not that the document answers the question: that is in its text. Of two documents with the same title, a word that only one summary has puts that one first, and the answer is still `tied`, even when the other one is below `floor`: a summary is a guess, and a document is not left out because of one. An alias and a type are names, even when a model guessed them: a word that only one of the two has there chooses it, and the answer is `one`. So it may be for a question that names two documents, when one of them has more of its words.

**`compare=True`** brings with each document the version that it took the place of, in `previous`: a `LinkedCard` with its proof. Before another document comes the version of the same one. It is `None` when there is none, and when this reader could not read it then. `read_version` of the document store gives the two texts:

* **Take the number from `previous`, and not from anywhere else.** `read_version` asks only who may read the document now.
* **A `None` there is no error.** The store keeps so many old versions, and somebody may have taken one out. The card says what there was, and when.

**A question may have more than one wording**, such as the words of the person and a translation of them. Pass a list, and the best one counts.

**`words`** is the function that cuts a text into words. `lexical.terms`, the default, folds accents, capitals and plurals, and it reads Latin letters and digits. For another script pass `lexical.query_terms`. To find a word that was written wrong, compare pieces of words. It needs no extension of the database:

```python
from cogno_engram import lexical

def threes(text):
    return {f" {word} "[n:n + 3] for word in lexical.terms(text) for n in range(len(word))}

found = await document_cards.find(cards, "acme", "fery timetabel", may_read=may_read, profile="GUEST",
                                  words=threes, floor=0.5)
print(found.verdict, len(found.items))
#> one 1
```

**Who is cited, and where somebody is cited,** are walks of one step from a card. A person whom this reader may not read is not in the answer, and not counted in it. The store knows nothing of labels, so ask the other question yourself, of each version that one of its reads gives:

```python
last = version_key("acme/kb", timetable.id, 2)
who = await cards.linked("acme", [last], may_read=may_read, relations=["cites"], direction="back")
where = await cards.linked("acme", [kim], may_read=may_read, relations=["cites"], direction="forward")
then = [one for one in where.items if document_cards.could_read(one.card.state, "GUEST")]
print([one.card.key.ref for one in who.items], len(then))
#> ['p-17'] 1
```

## What is yours

* **Who may read.** There are two questions, and neither has a default. `may_read(key)` says whether she may read the document **now**: it is asked of each card once, and it is not `async`, so read the rights of the reader before and close over them. `profile` is her label, or a list of hers, and the card says whether it could read that version **then**. Nothing stands for «anybody»: whoever administers the documents, and has no label, reads the cards with `keys`, `last`, `history` and `linked`.
* **What she may not see** changes neither the order nor the verdict. Only `truncated` and `cut` may, when there are very many cards.
* **What nobody is to find.** The cards do not know of a document that you hide whatever its labels say, such as an answer key. `may_read` answers `False` for it. One that is hidden from everybody gets no card: do not call `write` for it, and purge the one it has.
* **The words.** The types of document, and the authors. What a person asks around the name of a document, the date in the question and the people in it are yours to take apart. With a date or a person, read the cards and choose by their fields and links.
* **The owner.** The scope of a card is `<owner>/<document>`, and `DocumentVersion.of(document, owner=…)` gives it another owner than the document has. The cards of one company go under one of its own, and not under a person.
* **The state of the card.** The card is written after the publication, so for a moment the last one is of the version before, and it is given only to whoever could read that one. Compare its number with `document.active.version` where that matters.

## Erasing

```python
await docs.delete_document("acme/kb", prices.id)
print(await cards.purge_subtree(scope_of("acme/kb", prices.id)))
#> 1
```

`purge_subtree` takes the cards of every version of the document, and every link to them and from them. With the scope of an owner, or of a company, it takes all of theirs. With the scope of a person, it takes her key and every link to her.

**When an old version is taken out** because something in it must disappear, take its card out too: its title, its summary and its dates are there. Nobody tells the cards:

```python
now = await docs.get_document("acme/kb", timetable.id)
every = await cards.keys("acme", "document", may_read=lambda key: True, scope=scope_of("acme/kb", now.id))
old = [key for key in every.items if document_cards.document_of(key)[1] < now.active.version]
print(await cards.remove("acme", old))
#> 1
```

Leave a mark on each of them before, `<scope>/<ref>` of its key, as the next example reads it: a job that is late would write that card again. The version that took its place then points at nothing, and that is no error.

**An erasure may come while a card is being written**, and the store does not know of it. So `write` **needs** `erased(key)`, an `async` function of yours that answers whether what a key stands for was erased since this work began: this version, the one before it, and each person. It is asked before the writing and after it, and nothing is left of whatever is gone. When that is this version, the answer is `None`. A call that stopped in the middle is made again with the same `erased`; if the document is not there any more, purge its scope instead. Leave a mark first, and delete after:

```python
import time

from cogno_engram import tombstones

marks = tombstones.InMemoryScopeTombstones()             # yours: a table
ttl = tombstones.ttl_seconds()

def since(began):
    async def erased(key):                               # a mark on «acme» is about everything under it too
        parts = [*key.scope.split("/"), key.ref]         # and one on «acme/kb/<document>/<ref>», about one version
        above = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
        found = [await marks.get(one) for one in above]  # it raises when nobody can read the marks
        return any(tombstones.refuses(one, since=began, now=time.time(), ttl_s=ttl) for one in found)
    return erased

began = time.time()                                      # before the document is read, and before the model is asked
await marks.mark(scope_of("acme/kb", timetable.id), purged_at=time.time())
await cards.purge_subtree(scope_of("acme/kb", timetable.id))
print(await document_cards.write(cards, "acme", DocumentVersion.of(now), erased=since(began)))
#> None
```

**No answer is no card.** `tombstones.purged_since` answers «not purged» when the marks cannot be read, so give an `erased` that raises then, as the one above does. `write` raises the same, and a `TypeError` for an answer that is neither `True` nor `False` (`cards.was_erased`). Before the writing, nothing is written. After it, and wherever else the call is cut short, a card that is there by this call alone goes out again, and one that was there before stays. So does a link that another call made to its key, such as the answer of a person. Make the same call again either way: until then the link to a person who was erased in the meantime may be there, with her key, and so may the key of the version before. So may the card, if the store went away for good or the process died. Do not make two of these calls for one new version at the same time: the one that stops takes out the card of both, and then both have to be made again.

Three things stay until you take them out:

* **The key of each person the document named.** It says nothing and no read gives it. It goes with the person.
* **The card of an old version whose text is gone.** The document store keeps so many of them, and the cards are not told. It says what there was, and it is given to nobody who could not read it then.
* **A name that is written in a title, a summary or an alias.** The erasure of a person takes the link, and not the word. Keep the names of people out of these fields. To write another summary does not take it out either, because the state before keeps it: remove the card, and write it again.

## What it does not do

It makes no link by itself, and neither does a model. It does not know that two documents say the same. It does not look at the text, so a summary that is wrong stays wrong until you write another. When a card moves to another number, the proof of a citation keeps the id that the passage had under the old one.
