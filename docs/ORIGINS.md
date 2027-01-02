# What a memory was made of — `cogno_engram.origins`

A memory has the day it was recorded, and not the messages it was made of. And when the same sentence is said again its row stays as it was, so what somebody said once, a year ago, looks like what they say every week.

`origins` keeps both as links between [cards](CARDS.md). The card of a memory points at the card of a message, and a memory that is said again gets one link more. **That message is the last one that was read.** When it was the only one, the memory came from it. When there were more, the memory was said in one of them, so it had been said **by** then, and nobody knows that it was said **on** that day. The cards have keys and no text. Nothing is written in the rows of the memories or of the turns, no column is added, and without it every pass does what it did.

| Card | `kind` | `scope` | `ref` |
| --- | --- | --- | --- |
| a memory | `fact` | its own | its `id` |
| a message | `message` | the one of the turn | the session, the number of the turn and the digest of the scope: two people may have a conversation of the same id |

One relation joins them, `derived_from`, from the memory to the message, and its author is `consolidation`. A model is never asked where a memory is from. What proves a link is which turns the code had read:

| Proof | What it says |
| --- | --- |
| `this_turn` | the memory was made of this one turn, by code |
| `read_set` | a model was handed these turns and nothing else, and wrote the memory |
| `read_with_notes` | it was handed these turns, and with them a summary of what came before or the list of what is recorded. It may have copied from there |

A pass that read several turns points at the LAST of them, and the link says which they were: the first, the last and how many, so turns that were left out are missed. Its moment is when that message was said, never when the pass ran.

## Wiring it

The cards need a store whose vocabulary has these words. `VOCABULARY` is that and nothing else. If you keep other cards too, make one vocabulary of both, out of `VOCABULARY.fields`, `.relations` and `.authors`.

```python
import time

from cogno_engram import InMemoryCardStore, hypnos, tombstones
from cogno_engram.origins import THIS_TURN, VOCABULARY, Origins, TurnsRead, origins_of

cards = InMemoryCardStore(VOCABULARY)                  # or PostgresCardStore(VOCABULARY, dsn=DSN)

def links_of_this_pass(began):
    async def erased(card):                            # was this person erased since the pass began?
        mark = await marks.get(card.scope)             # it raises when nobody can read the marks: then, no link
        return tombstones.refuses(mark, since=began, now=time.time(), ttl_s=tombstones.ttl_seconds())
    return Origins(cards, realm, erased=erased)
```

`Origins` is for ONE pass over one conversation: make another for the next. `realm` is the company, as in every call of a card store. `erased` has no default.

After each turn, in the place of `store.save_memory`:

```python
links, read = links_of_this_pass(began), TurnsRead.of([turn], THIS_TURN)
for memory in hypnos.micro_consolidate(turn, prev):
    await links.keep(store, memory, read)
```

A store may leave the turn it has just saved with no date. Then give the moment yourself: `TurnsRead.of([turn], THIS_TURN, at=…)`. And if the person is waiting for the answer, save now and link later: `new = await links.save(store, memory)`, and then `await links.link(memory, read, new=new)`.

The two passes take it as an option, and it changes nothing that the model reads:

```python
await hypnos.periodic_consolidate(store, backend, scope=scope, session_id=session.id,
                                  origins=links_of_this_pass(began))
await hypnos.consolidate_session(store, backend, session=session, close=False,
                                 origins=links_of_this_pass(began))
```

`links.outcomes` counts what became of each memory. After a pass the log has the same four numbers, in `event=memories_linked`.

| Outcome | What happened |
| --- | --- |
| `origin` | it was recorded now, and has its first link |
| `again` | it was there, was said again, and has one link more |
| `known` | there was nothing to add |
| `unlinked` | it has no link and should have one. `event=origin_not_linked` says why |

**A link never costs a memory.** When one cannot be written the memory is saved all the same, and the rest of the pass is saved without links, so a store that is down is not asked again and again. That link is not tried later. `patience=` is how many seconds one may take, 5 by default. `store.save_memory` must answer with the id of the row; a store of yours that answers `None` gets no links.

## Reading it

```python
memories = await store.load_memories(scope, limit=5)
found = await origins_of(cards, realm, memories, may_read=lambda key: key.scope == scope)
for memory in memories:
    origin = found.get(memory.id)
    if origin is not None:
        first, last = origin.first, origin.last        # .session_id, .turn_n, .at, .proof, .read and .exact
        day = "on" if last.exact else "by"             # said on that day, or at any time until that day
```

**Ask `exact` before you show a day, or open a message as the source.** It is `True` when one turn was read and nothing else. With `False` the message may say nothing of the memory: it is the last of `read`, and the memory may have been said months before it.

`origin.said` has every message, the oldest first. `may_read` is the one of the card store. It is asked about the memory and about each message, so a link never shows a message to somebody who may not read it.

`first` is `None` when the memory was recorded before the oldest message it points at, which is how one from before there were links looks, and when it has more than a hundred links, of which the newest hundred are read.

## When a memory was said again

Two passes may read the same turn: the periodic one, and the one at the end of the conversation. Finding a sentence in a turn that was already read does not say that somebody said it again. So a memory that was there gets a link only if none of its links is to a turn of this conversation that the pass read, or to a later one. A memory with no link at all gets one if it is older than every turn that was read.

The sentences that `micro_consolidate` writes only to count (a domain, a kind of personal data, a frustration) have an origin and no more: every turn writes them again, and its own row says so.

## What a link does not know

- **Which of the turns, when more than one was read.** A pass over a whole conversation reads every turn of it, a year of them if there is a year. A sentence that it writes in other words than before is a new memory to the store, and its first link goes to the turn of today. Only a link that is `exact` says which message it was.
- **What the model was told not to repeat.** A pass that is given `known` tells the model not to repeat what is recorded. When the person does say it again and the model obeys, no memory reaches the store, and the last link stays where it was. The one that suffers most is an old value that comes back: an address of January, changed in March, and given again in June. Leaving `known` out closes this, and it changes what the model reads, so measure it first.
- **What a pass over the whole conversation found again.** It reads every turn again, so it cannot tell «said again» from «read again», and adds nothing to a memory that has a link in that conversation. Another conversation, a periodic pass and a pass with `since` can.
- **Who said it.** The turns that were read have two voices. An assistant that repeats a memory in its answer, and a model that finds it there, look like the person saying it again.
- **That two sentences are one.** «Lives by the harbour» and «Moved back to the harbour» are two memories, each with its own links.

## Erasing

The cards hold whose they are, so an erasure takes them with the rest: `cards.purge_subtree(scope)`, beside `store.purge_scope(scope)`, and after the mark. `erased` is asked before each link and after it, so an erasure that comes in the middle leaves nothing behind.

**No answer is no link.** `tombstones.purged_since` answers «not purged» when the marks cannot be read, because a memory is worth more than a rare race. A link is not: give an `erased` that raises then, as the one above does. Before the write, nothing is written. After it, the card of the memory and the one of the message are taken back, with the other links they had.

A memory that is deleted alone, by hand or by its age, leaves its card, which is a key that leads nowhere. `cards.remove(realm, [fact_key(memory)])` takes it out.
