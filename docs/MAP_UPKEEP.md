# Looking after a knowledge graph — `cogno_engram.map_upkeep`

An extraction adds to the graph every day, and nothing it adds leaves by itself. After some months the graph holds prices and hours typed as things, one label under three types, relations a model made up from its own reply, and people who asked to be forgotten. This package is what takes out:

| Module | What it does |
| --- | --- |
| `cleanup` | one clean-up of a company's graph: simulate, apply, undo |
| `limit` | how many subjects each persona keeps, and what leaves past that |
| `purge` | everything one contact left, for the erasure of that person, and a list of audiences somebody read |
| `verdict` | «this relation is wrong» or «right», said by a person |
| `said` | the proof the others share: what one message of a person says |
| `preview` | a count of what the personas' own rules would do. It changes nothing |
| `undo_rows` | the copy, in a table beside the graph |

Nothing here opens a database, reads an environment variable or runs by itself. The caller brings the connection, the trail and the directory of contacts.

## The order of every deletion

1. The graph is locked, before any row of it is read to be changed. Whoever writes it waits; readers go on. A verdict asks for a weaker lock, for one row, so two verdicts go on together. A lock that does not come in five seconds, or a deadlock, is `busy`: nothing changed, and the same call can be made again. The table of the copy is shared by all the companies, so a run of another one can hold it: `UndoRows(…, lock_seconds=5)` is how long its own steps wait for it.
2. It is decided which rows leave or change. A clean-up is **rehearsed**: the real run, rolled back.
3. Those rows are **copied**, and the copy is **read back** and compared with the graph, row by row.
4. The **trail** writes its line.
5. The rows leave. If they are not exactly the ones that were copied, all of it is rolled back.

The five are one transaction. A copy or a trail that is absent, that raises, that does not confirm what it wrote, or that met an error of the server and kept it to itself **refuses the change**, as `UpkeepRefused` with one of the `REFUSALS`. There is no switch for it. (After an error the server only rolls a transaction back, and its `COMMIT` does it without a word, so the transaction is asked whether it is still open before anything is answered as done. A carrier that may fail without stopping the change opens a savepoint of its own: `async with conn.transaction()`.) The one deletion that keeps no copy is an erasure, and the caller says the word: `erase_contact`, or `erasure=True` on `purge_listed`. The trail is still written first.

A company is always named. A blank scope is refused, and every statement carries it. The expiry of the copies is the exception: it asks for a date alone.

## When it is refused

An `UpkeepRefused` means that nothing changed. Its `reason` is a word of `REFUSALS`, and its text never quotes a name, an id or a message. An application that shows a sentence for each reason needs one for **every** word, and one for a word it does not know. Every step that changes the graph, a verdict included, may answer `busy`, `trail_missing`, `trail_failed` or `unreadable`.

**One step returns `busy` instead of raising it: `erase_contact`.** A `try` around it sees nothing and nothing left the graph, so its caller reads the `state` of the answer and asks again: see [Erasing a person](#erasing-a-person).

| `reason` | What happened | What to do |
| --- | --- | --- |
| `busy` | somebody was writing the graph, or another run of this company is going | ask again |
| `copy_failed` | the copy raised, hid an error of the server, does not hold the rows that were about to leave, or did not forget a contact | mend the copy: nothing leaves until it answers |
| `trail_failed` | the trail raised, hid an error of the server, or did not say `True` | mend the trail: nothing changes until it writes |
| `unreadable` | the directory, the verdicts of the trail, the search by name or the rule of entry raised, hid an error of the server, or answered something that is not an answer | mend the one that was asked: read as «no», it would let a rule delete |
| `foreign_rows` | a relation of **another company** hangs on a node of this one. The clean-up and the limit refuse, because that row would leave with the node, uncopied | somebody looks at that relation; asking again changes nothing |
| `copy_missing`, `trail_missing` | the step was given no copy, or no trail | a mistake of the wiring |
| `plan_missing`, `plan_expired` | the code is not one that a simulation gave, or it is too old | simulate again and show the new numbers |
| `plan_changed` | what would leave is not what was shown, or somebody judged a relation meanwhile | simulate again and show the new numbers |
| `nothing_to_undo` | there is no copy of a run of that family within the days | nothing |
| `edge_missing`, `edge_changed` | there is no such relation in this company, or it does not say what was shown | show the relation again |
| `unknown_verdict` | the verdict is not `True` or `False` | a mistake of the caller |
| `tenant_missing`, `contact_missing` | the scope, or the id of the contact, is blank | a mistake of the caller |
| `bad_clock`, `bad_limit`, `bad_list`, `bad_pattern` | that argument is not one that can be read; the text says which rule it broke | a mistake of the caller |

## Wiring it

`connect` opens one connection for a call, in autocommit and with rows as tuples:

```python
@asynccontextmanager
async def connect():
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
        yield conn
```

The trail is asked **before** the deletion and on the same connection, so that the line and the change commit together. Only the literal `True` means that it wrote:

```python
import json
from cogno_engram.map_upkeep.verdict import ACTION_VERDICT

class Trail:
    async def record(self, conn, entry):
        await conn.execute(
            "INSERT INTO graph_trail (scope, action, actor, target, detail) VALUES (%s, %s, %s, %s, %s)",
            (entry.scope, entry.action, entry.actor, entry.target, json.dumps(dict(entry.detail))))
        return True

    async def marked_right(self, conn, scope):
        """The relations whose LAST verdict was «right»."""
        rows = await (await conn.execute(
            "SELECT target, detail FROM graph_trail WHERE scope = %s AND action = %s ORDER BY id",
            (scope, ACTION_VERDICT))).fetchall()
        last = {target: detail["status"] for target, detail in rows}
        return {int(target.rpartition(":")[2]) for target, status in last.items() if status == "accepted"}
```

The rest says what the numbers are, who the contacts are and how a message is read:

```python
import re
from cogno_engram.map_upkeep import (CleanupParts, CleanupRules, ContactScopes, GraphCleanup, ProofRules,
                                     UndoRows)

class Directory:
    async def names(self, conn, scope):
        return {"ada": "Ada Quill"}          # contact id -> the name of their own

    async def shared_names(self, conn, scope):
        return 0                             # full names that more than one contact has

cleanup = GraphCleanup(connect, CleanupParts(
    rules=CleanupRules(loose_days=30, undo_days=30, plan_minutes=60, sample=5),
    copy=UndoRows("graph_copy"), trail=Trail(), directory=Directory(),
    scopes=ContactScopes(prefix=lambda scope: scope + "/", contact_of=lambda scope: scope.partition("/")[2]),
    proof=ProofRules(media_mark=re.compile(r"\[attachment read:"))))

shown = await cleanup.simulate("acme")                       # changes nothing
done = await cleanup.apply("acme", shown["code"], actor="kim")
back = await cleanup.undo("acme", actor="kim")
```

What a part left out costs:

| Left out | What happens |
| --- | --- |
| `trail` | nothing runs, a simulation included: the trail is what says which relations a person marked right |
| `copy` | a simulation runs; nothing is applied and nothing is undone |
| `directory`, `scopes` or `proof` | no relation between people leaves for not having been said |
| `directory` | no person is merged with a node of the same name |

`apply` asks for the code of a simulation. It carries the two totals, the minute and a digest of what the run does, so a person confirms numbers and gets those numbers: anything else is `plan_changed`.

## What was said, and what cannot be told

A relation between two people stays when one message of the contact it came from writes both ends, whole. The one who is speaking is excused: «Ben Osei is my cousin» proves a relation between her and him. The answer has three values, and only «no» deletes:

```python
from cogno_engram.map_upkeep.said import Ends, ProofRules

rules = ProofRules(media_mark=None)
message = Ends.message("Ben Osei is my cousin", rules)
Ends("Ada Quill", "Ben Osei", "Ada Quill", rules).said_in(message)    # True: she is the one speaking
Ends("Carla Moss", "Ben Osei", "Ada Quill", rules).said_in(message)   # False
Ends("Ada", "Ben Osei", "Ada Quill", rules).said_in(message)          # None: is «Ada» her?
```

`media_mark` has no default. What a model read off a photo is often stored in the same text as what the person typed, and nobody said it: give the pattern that finds where it begins, or `None` to state that messages hold only what people typed.

`judge_unreadable=True` turns two of the «cannot be told» into «no»: a speaker with no name in the directory, and an end with no word in it. A clean-up then deletes those relations.

`said_filter` applies the same proof where a relation enters, as the `edge_filter` of an extraction.

## Names

Every function that compares a name takes `search_name`, a callable of the shape of [`names.search_name`](NAMES.md) with its policy bound: `search_name(query, [(id, label), …], said="")`, read by its `chosen` and its `options`. Without it, only the same text is the same name. What a search only **offers** is never deleted, merged or judged: it counts as «cannot be told». `verdict.find` only reads, so it shows what the search offers.

## The limit

`Marks(prefix, company)` are the keys, in a relation's attributes, that say which persona learned it, and that it is the company's. `LimitRules` says which node types are subjects: a person or an animal is refused. `trim` runs once; `NightlyLimit.step()` is one round of a loop of yours, inside its hours and once a night per company. It runs only while `armed()` answers the literal `True`. A limit is a whole number from 1 up. What was taken comes back with `cleanup.undo(…, family=LIMIT)`: raise the limit first, or the next night takes it again.

## Erasing a person

`erase_contact` answers an `Erasure`, and **its `busy` is returned, not raised**: somebody was writing the graph, and the whole person is still there. A caller that only catches exceptions would take that for done. The two lines after the call are the ones every caller has to write: look at the `state`, and ask again while it is `busy`. Each time already waits for the lock, so there is nothing to sleep for.

```python
import re
from cogno_engram.map_upkeep import erase_contact
from cogno_engram.names import search_name

open_requests = set()                            # who asked to be forgotten and is still there

def id_inside(contact):
    """The id inside a longer text, never as a part of another id. A short one may be an ordinary word."""
    who = contact.strip()
    return rf"(?<![0-9A-Za-z_]){re.escape(who)}(?![0-9A-Za-z_-])" if len(who) >= 6 else None

async def forget(conn, scope, contact, name, trail, copy, tries=3):
    open_requests.add((scope, contact))
    for _ in range(tries):
        erased = await erase_contact(conn, scope, [contact], name=name, copy=copy, trail=trail, actor="kim",
                                     search_name=search_name, id_pattern=id_inside(contact))
        if erased.state != "busy":               # returned, not raised: nothing left yet, so ask again
            break
    if erased:                                   # not «it answered»: the last try may be busy too
        open_requests.discard((scope, contact))
    return erased
```

The four things a person leaves go in **one transaction**: the relations only they may read, the node with their name, their id in the nodes they stamped, and the rows of the undo copy that name them (a clean-up made last week has a copy of what they told). All of them leave or none does. The answer is an `Erasure`, and its `state` is the only thing that says which:

| `state` | What it means |
| --- | --- |
| `complete` | nothing that was looked for can be read in this company. The counts (`relations`, `nodes`, `unstamped`, `copies`) say what there was, and all of them may be zero |
| `busy` | somebody was writing the graph. **Nothing left**, and the person has to be asked for again |

An `Erasure` is true only when it is `complete`: in the example, any other answer leaves the person in `open_requests`. Any other refusal is an `UpkeepRefused`, as everywhere here, and it means that nothing left.

**What may still be there is a shell.** A node takes its relations with it, and one that a relation of **another company** hangs on would take a row that is not this company's. Such a node of the person is not deleted, it is **emptied**: its label becomes `#` and its own id (`#412`); its attributes (the stamp, the aliases, a note, a phone) and its vector go, and so does every relation this company had on it. What stays is the row, with its id, its type, its dates and the relations of the other company. `kept_nodes` says how many shells there are, and `foreign_relations` how many relations hold them there. An undo gives nothing back to a shell. Asking again does not find it, because nothing in it says whose it was. Once nothing hangs on it, `delete_node(scope, "#412")` takes it out.

The two rules are what makes it whole. `search_name` finds the node an extraction wrote with other accents, other capitals or two spaces, and the same words in another order; `id_pattern` finds the id inside a longer stamp and in the rest of a copied row, where a node may quote it. Without them only the same text is theirs, what is written otherwise **stays**, and `complete` cannot say so: it answers for what it was told to look for. Two spellings with different accents («Zoé» and «Zoè») are a question for `search_name`, so that node stays too.

`UndoRows.expire` deletes the copies past their days, and `expiry_rider` puts it on the loop of `tombstones.sweep_forever`.

Pass `name=""` when another contact has the same name, alone or inside a longer one. Then no node is «their own», and only what carries their id leaves.
