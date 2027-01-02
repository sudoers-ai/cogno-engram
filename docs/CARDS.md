# Cards that point at each other — `cogno_engram.cards`

Memories hold what one person said, the graph what is related to what, and documents what somebody wrote to be read. None of them keeps where a **thing** comes from: which notice replaced which, or the message that told us a fact. In the graph a node is known by its label, so two notices called «Summer times» would be merged.

A card is small: a **key**, **dated states**, and **links** to other cards, which exist only with a proof. Nothing in this library calls the store unless you hand it one: `cogno_engram.origins` keeps in it the last message read to make each memory ([ORIGINS.md](ORIGINS.md)), and `cogno_engram.document_cards` the card of a document ([DOCUMENT_CARDS.md](DOCUMENT_CARDS.md)). Each has its words ready. The store uses no model and no embedding, it does not search text, and it logs nothing.

| Word | What it is |
| --- | --- |
| `CardKey(scope, kind, ref)` | what a card is known by. `scope` says whose it is, and an erasure goes by it. `ref` is your own id of the thing: a letter or a digit, and then up to 127 letters, digits, `:`, `.`, `_` or `-`. It takes no space, so neither a full name nor a sentence goes in as one. Make ids that say nothing about a person |
| `CardField(value, origin, by)` | one thing that a state says. `origin` is `stated` (somebody said it), `derived` (code worked it out from what is there) or `predicted` (somebody guessed it), and `by` is who wrote it |
| `CardState(n, fields, at, recorded_at)` | the `n`-th state of a card. `at` is the moment it is ABOUT, and `recorded_at` the one it was written, both in UTC. The fields come in the order of their names |
| `Card(key, state)` | a card in its last state. `state` is `None` when nothing was ever said of it, and it is only one end of a link |
| `CardVocabulary(fields, relations, authors, guesses)` | your closed lists |
| `CardStore` | the port, with two adapters: `InMemoryCardStore(vocabulary)`, and `PostgresCardStore(vocabulary, dsn=…)` or `pool=…`. What one refuses, the other refuses with the same word |

The value of a field may be `None`, a bool, an `int`, a `float` (neither `nan` nor `inf`), a text on one line (600 characters), or a list of such texts (200 of them, 120 characters each). A day goes in as a text, `2031-03-01`. A longer text belongs in a document, and the card says where it is.

## Wiring it

The words are yours, and there is no default list. You name the kinds, each with its fields; the relations, each with the kinds it joins and what may prove it; the authors; and, in `guesses`, the authors whose word is only a guess. A word has at most 64 characters. `CardVocabulary` raises a `ValueError` for a mistake, so you meet it before you have a store: a relation that is there twice, one that nothing proves, one that joins a kind you did not name, or somebody in `guesses` who is not in `authors`.

```python
from cogno_engram import CardRelation, CardVocabulary, InMemoryCardStore

words = CardVocabulary(
    fields={"notice": ("title", "until"), "person": ("role",)},
    relations=(CardRelation("replaces", ("notice",), ("notice",), ("new_version",)),
               CardRelation("names", ("notice",), ("person",), ("role_line",))),
    authors=("clerk", "reader"), guesses=("reader",))
store = InMemoryCardStore(words)                       # or PostgresCardStore(words, dsn=DSN)
```

## The wall

Every call but `purge_subtree` begins with a `realm`, and takes no key from outside it. «acme» holds the scopes «acme» and «acme/board», and never «acme-2/board». That is asked of the two ends of a link, and of a call that only reads.

In a realm, a `kind` and a `ref` name ONE card. Writing, linking or removing it under another scope is refused with `scope_moved`. Reading it there gives nothing, just as for a card that does not exist. Another realm may use the same two for a card of its own.

## Writing

```python
from datetime import datetime, timezone

from cogno_engram import CardField, CardKey

new, old = CardKey("acme/board", "notice", "times:2"), CardKey("acme/board", "notice", "times:1")
kim, day = CardKey("acme/p-17", "person", "p-17"), datetime(2031, 3, 1, 9, 30, tzinfo=timezone.utc)

await store.put("acme", new, {"title": CardField("Summer times", "stated", "clerk")}, at=day)
await store.link("acme", new, "replaces", old, proof="new_version", proof_ref="upload-7", by="clerk", at=day)
await store.link("acme", new, "names", kim, proof="role_line", proof_ref="upload-7", by="clerk", at=day)
```

* **`put`** answers with the number of the card's last state. A state is whole, and not a change to the one before: a field you leave out is not in it, and that is how you say that nobody knows it. Saying again what the last state says writes nothing, whatever the day. Nothing changes a state once it is written.
* **`link`** starts at the NEW card and ends at the old one, which stays as it was. The answer is `True` when the link is new. When there was one already it is `False`, and that one keeps its proof and its day. A link has a proof or does not exist: it carries no confidence and no status. `at` is the day of what it tells, such as the message or the new version. Either end may be a card that nobody wrote yet, and is then kept as a bare key.
* **An author in `guesses`** (a model) writes `predicted` fields and no others, and is the only one who may. It cannot link.
* **`keep`, in `put`,** is for two writers that know two things of one card. Each says its own and names in `keep` the fields of the other: those stay as the last state has them, whatever `fields` says. It is one transaction, so neither puts out what the other said.
* **`rename(realm, old, new)`** gives a card another `ref`, when the id of the thing has changed. The two keys have one kind and one scope. Its states and its links, of both sides, go with it, and nothing is known by the old one. If there is a card under the new `ref`, the two become one: what the card that moves says stays, and it takes from the other the fields and the links that it does not have. `False` says that there was nothing to move.

**Writing and erasing do not ask who may**: that is yours to settle before the call. And their answers tell that a card is there: a number above 1, the `False` of a link, the `True` of a `rename`, a `scope_moved`, how many were removed. Pass them on only to somebody who may read that card.

## Reading

The store does not know who is asking, so every read **needs** `may_read(key)`, a function of yours that answers `True` or `False`. Any other answer raises a `TypeError`: a text, a 1 or the promise of an `async` function would all pass for a yes. An exception of yours goes up as it is. No card is asked about twice in one read, and the starts are asked about too. A card this reader may not see is left out, and no walk passes through it. Nobody can tell it from a card that was never written, unless there are hundreds of them (the second of the three things below).

```python
def may_read(key):
    return key.scope == "acme/board" or key == kim

found = await store.linked("acme", [kim], may_read=may_read, depth=2)
for one in found.items:
    print(one.depth, one.direction, one.relation, one.card.key.ref, one.proof_ref)
# 1 forward names times:2 upload-7
# 2 back replaces times:1 upload-7
```

| Read | What it gives |
| --- | --- |
| `cards(realm, kind, *, may_read, scope=None, limit=100)` | the cards of a kind that say something, each in its last state, the newest `at` first. With `scope`, only those of that subtree. A bare key is not among them: to somebody who may read it, and not the card that points at it, it would tell that there is one |
| `keys(realm, kind, *, may_read, scope=None)` | only the keys of those cards, by `ref`, and at most 10 000 of them. No state is read, so it is how to see all there is before you choose |
| `last(realm, keys, *, may_read)` | the cards of those keys, each in its last state, in the order you name them. There are 1 to 1 000 keys. One that says nothing is not in the answer |
| `history(realm, key, *, may_read, limit=20)` | the states of a card, from the last to the first |
| `linked(realm, starts, *, may_read, relations=None, direction="both", depth=1, limit=20)` | the links found on a walk from `starts`: the nearest first, and of those the newest. `back` follows the links, from new to old, and `forward` goes against them |

A link is given once, as a `LinkedCard`: the card it led to, the key it was `reached_from`, the relation, the direction, the depth, the proof, its author and its day. Whoever may read both cards is given the id of the proof, and whether they may open what it names is yours to ask. When two links lead to one card, both are given, and the walk goes on from it only once, so a ring ends. `depth` goes from 1 to 20, `limit` from 1 to 100, and there are 1 to 100 starts.

Every read answers `Found(items, truncated)`. `truncated` is `True` when there was more: past `limit`, past the 10 000 keys of `keys`, or past the 1 000 rows that any other statement looks at. Show it, or your page hides what the store told you. Three things to know:

* a walk that ended at its `depth` is not cut, because that is what was asked for;
* the rows are read before `may_read` is asked. So a card with thousands of links that this reader may not see can answer with few of them, or none, and `truncated`: name the `relations` or the `scope` you want. In an answer shorter than `limit`, `truncated` tells the reader that hundreds of those rows were about cards they may not see, and never which. Where even that is too much, keep the word to yourself;
* `cards` looks at the last state of every card of the kind to find the newest ones, and `scope` is what narrows that.

## Erasing

`remove(realm, keys)` and `purge_subtree(prefix)` take out cards, with their states and with every link to or from them, in one transaction, and answer how many cards that was. `purge_subtree` goes by the scope, whatever the realm the card was written in. `remove` also takes out a card of a kind that is no longer in the vocabulary.

No mark is left, and **the store does not know that somebody was erased while you were working**. A write that comes late would bring back the card of a person who is gone, so ask before every write. A link has two ends, and you ask about each:

```python
import time

from cogno_engram import tombstones

async def link_unless_erased(marks, began, realm, source, relation, target, **said):
    for key in (source, target):
        mark = await marks.get(key.scope)                # it raises when nobody can read the marks: then no link
        if tombstones.refuses(mark, since=began, now=time.time(), ttl_s=tombstones.ttl_seconds()):
            return False
    return await store.link(realm, source, relation, target, **said)
```

Do not ask `tombstones.purged_since` here. It never raises, so when the marks cannot be read it answers that nobody was erased. A mark is about ONE scope. If you erase a whole realm under one mark, ask for the realm too. An erasure that comes between the question and the write is not seen by it. Ask again after you wrote, and erase again when the answer is yes: [the card of a document](DOCUMENT_CARDS.md#erasing) is written like that.

## Why one was refused

`CardRefused` is a `ValueError`. Its `reason` is a word of this closed list (`cards.REASONS`), its message is that word alone, and nothing was written.

| `reason` | What happened |
| --- | --- |
| `other_realm` | a key, either end of a link or the `scope` of a read does not live in the realm |
| `scope_moved` | the realm has that `kind` and `ref` already, under another scope; or a `rename` names two scopes |
| `unknown_kind` | the vocabulary does not list the kind |
| `unknown_field` | it does not list that field for that kind, in the state or in `keep` |
| `unknown_relation` | it does not list the relation |
| `unknown_author` | it does not list who wrote it |
| `wrong_kinds` | the relation does not go from the one kind to the other; or a `rename` names two kinds |
| `wrong_proof` | that is not what may prove the relation |
| `guessed` | an author that guesses linked, or wrote a field that is not `predicted`; or another author wrote one that is |
| `itself` | both ends of the link are one card; or a `rename` gives the `ref` that the card has |
| `bad_ref` | the `ref` of a key or of a proof is not an id |
| `bad_value` | a value too long, nested, or with a line break or a control character in it; an origin that is not one of the three; a state with no field |
| `bad_moment` | a moment with no zone, or in the first or the last year there is |

Everything else is a plain `ValueError` (a blank realm, scope or prefix, or one of more than 512 characters; a number out of its range; a `keep` that is one text) or a `TypeError` (a key that is not a `CardKey`; a `may_read` that is no function, or that does not answer a bool).

## A store of your own

`cards.CardStoreBase` is the body of every store: the wall, the closed lists, `may_read`, the order of an answer and the cut. A store of your own writes the ten methods it names, which are given only what passed there and never decide who may read.

## In Postgres

`ensure_cards_schema(conn)`, in `cogno_engram.adapters.postgres`, creates three tables and may run again. **You call it**: `ensure_schema` does not.

| Table | What a row is |
| --- | --- |
| `card_keys` | one card: its realm, scope, kind and ref |
| `card_links` | one link, with its proof, its author and its day. It falls with either of its cards |
| `card_states` | one state of one card. It falls with the card |

They need no extension and no other table, so they may live in a separate database, where a purge of the other stores does not reach them. Writers and erasures take the rows of their cards in one order, so they may wait for each other and cannot deadlock. They count on READ COMMITTED, the level Postgres has by default.

`schema_probe.probe_cards_schema(store)` sends every read of the store, about an empty realm (`cards.cards_probe`), and `report_cards_schema` and `refresh_cards_schema` are the ones the other stores have.
