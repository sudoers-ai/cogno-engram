# What was named — `cogno_engram.names.search_name`

An application looks things up by name in many places: the person a message is for, a group, a document, a product, a course, an assistant, a tag. This page is the one rule for all of them. The parts it is built from (`resolve`, `close_matches`, `names_written_in`, `said_spelling`) are in the README and can be used alone.

```python
from functools import partial
from cogno_engram.names import CLOSE_NAME_MIN, Policy, search_name

find_person = partial(search_name, policy=Policy(
    part="sure", contained="ask", cut=CLOSE_NAME_MIN, one_letter=True,
    people=True, same_sound=True, titles={"dr", "dra", "prof"},
    door="message_recipient", kind="person"))
find_group = partial(search_name, policy=Policy(
    part="ask", contained="ask", cut=CLOSE_NAME_MIN, one_letter=True, kind="group"))

found = find_person("Serina", [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral")])
found.outcome            # "ask"
found.chosen             # None
found.options[0].label   # "Serena Dorvelo": «did you mean …?»

groups = [("g1", "Sales 2026 🚀"), ("g2", "Sales 2025")]
find_group("sales 2026", groups).chosen.id    # "g1"
find_group("Salez 2026", groups).options      # one Option, "g1"
find_group("sales 2027", groups).outcome      # "none"
```

`entries` are `(id, name)` pairs, `Candidate`s, or `Entry(id, names, quals)` when a thing has several names or is told apart by something people type beside it (a class, a channel). The answer is read by attribute, so a library that takes the search as a parameter needs neither this package nor its types.

## The three answers

| `outcome` | `chosen` | `options` | What the caller does |
| --- | --- | --- | --- |
| `"sure"` | the entry | empty | acts, or reads |
| `"ask"` | `None` | what it may be, the most alike first | asks, by the registered `label`, even when there is only one |
| `"none"` | `None` | empty | says it was not found; it does not list the directory |

**A look-alike is never chosen.** `chosen` is a `Chosen`, and a `Chosen` with the tier of a look-alike does not build: it is a `ValueError` at run time and an error for a type checker. `Policy` has no value that turns a look-alike into an answer. What a caller acts on takes a `Chosen`, and an `Option` is not one.

## The rungs

The first rung that finds anything decides, and two entries on the same rung are always a question.

| Rung (`tier`) | It finds | Without a policy | The policy may say |
| --- | --- | --- | --- |
| `id` | the query is an id, by equality | on | |
| `words` | the same words, in any order, accents and case aside | on | `titles`: words dropped from the front of both names; only with `people=True` |
| `part` | some of the words of one name | off | `part="ask"` or `"sure"` |
| `contained` | a name of two words or more inside a longer one typed | off | `contained="ask"` or `"sure"` |
| `written` | the name the asker's own message (`said`) wrote, where a translated query has another | off | `written="ask"` or `"sure"` |
| `one_letter` | one word typed, one letter away from a word of a name | off | `one_letter=True`; only ever asked |
| `same_sound` | one word typed that sounds like a word of a name | off | `same_sound=True`; only with `people=True`, and only ever asked |
| `close` | the letters of all the words, on average (`token_ratio`) | off | `cut=0.85`; only ever asked |

**The default is the strictest**: the id or the whole name, and nothing offered. Three values act on less than a whole name, and each has a case it gets wrong:

- `part="sure"` takes the one person called «Serena». If the asker means another Serena who is not in the list, it is the wrong one.
- `contained="sure"` reads «Serena Lobrigo Dorvelo» as «Serena Dorvelo». They may be mother and daughter.
- `written="sure"` takes the one registered name in the message. The query must have the same number of words (with or without «de» and its like) and no other number, and no word that the asker typed and that name lacks; if the query is also close to somebody else, both are asked about. A message can still name a person it is not for. A generic word («the teacher») is not a name: do not search for it.

A plural is a look-alike like any other: «Marcos» is not the plural of «Marco».

## What is about people, and what is about any label

Two steps are about people's names: `titles` and `same_sound`. They build only in a `Policy` that also says `people=True`, so a group, a document or a product is never read by them. Every other step reads words and letters and serves any label. `part` is one of those («Sales» for «Sales 2026»), and it is off until a policy asks for it, like all the rest.

## Two things are never made one

- **A number that differs is another thing.** «Class 2» is not a slip for «Class 3», nor «v2» for «v3», nor «300 ml» for «500 ml», nor «II» for «III», nor «XL» for «XXL». What was typed with a number the label has not is never offered as a look-alike of it. The order of the numbers is part of the name: a date typed the other way round is asked about, never taken.
- **So is a lone letter, or a word of two.** «Team A» and «Team B», «300 ml» and «300 mg», «HR» and «HQ». A label typed whole with one more number or letter («Class 3 B» for «Class 3») can only be asked about.
- **A longer word that differs makes a look-alike**, and so a question: «Night Course of Web Design - Summer» may be offered for «Night Course of Web Design - Winter». The registered `label` is what tells the asker they are two.
- **Signs are not letters.** An emoji, a separator and what frames a name are no word and add nothing to a score. A sign that belongs to a word stays with it: «C++» is not «C#». A label with no word at all («🚀», «!!!») matches the same label and nothing else.
- **A number and the letters glued to it are two words**: «300ml» is «300 ml», and «3B» is not «B3».
- **Short names.** One letter of three is another name: «Ana»/«Ane» and «Eli»/«Ely» are not offered for each other. The two rules about one word need four letters on both sides.
- **Titles are whole words at the front of a name**, never letters inside a word.
- **A tie is listed.** `options` holds up to `max_options` entries, never fewer than two when two matched, and the record says how many were `found`.
- **An id listed twice is one entry**, with both names. Entries with no id stay apart and are never chosen.
- **An entry that cannot be read is a `TypeError`**, named by its position. Skipping it could leave one candidate where there were two.

## It knows only what it is given

`search_name` compares the entries of one call. It reads no store and knows no company, scope or permission, so a near name cannot come from somewhere the caller did not list. The other side of that: an option is shown to whoever asked. List only what that person may be told exists.

## The score is not a probability

`score` is the share of the letters that agree, from 0 to 1. 0.86 does not mean «right 86 times in 100», and the scores of two rungs are not one scale: a first name that is a part of a name scores 1.0. `tier` says why an entry is there. To know how often a score is right, count it on lookups somebody checked.

## Scripts

Every name goes through the library's one fold: compatibility letters, accents and case. Invisible characters (zero-width marks, the soft hyphen, directional marks) are dropped first. Marks that spell a LETTER in their script are kept, because without them two names become one: the voicing of a kana (か/が), a virama, a Thai vowel.

A word with a letter of a script that is not Latin matches the same word or nothing. One letter of an Arabic or a Chinese name is much of the name, and `same_sound` is a table of Portuguese spellings (`ph`/`f`, `qu`/`k`, `th`/`t`, `ce`/`se`, `w`/`v`, `y`/`i`, a doubled letter…) that reads the letters a to z only.

## What it costs

Whole words read every entry, in one pass. Proximity reads the first 16 words of the query, by their first 64 characters; a cheap bound on the letters two words share skips most entries before any alignment; and one lookup does at most `MAX_NEAR_WORK` units of work, which some twenty thousand ordinary names fit in. Past it the lookup stops comparing and `record["capped"]` is true. A `said` of more than `MAX_SAID_WORDS` words is not read at all.

## The record

`found.record` is the lookup in numbers and closed labels, for the caller's trace. This library logs nothing here.

```python
{"door": "message_recipient", "kind": "person", "from": "argument", "words": 1, "pool": 2,
 "outcome": "ask", "tier": "one_letter", "found": 1, "shown": 1, "top": 0.833, "second": 0.333,
 "cut": 0.85, "options": [{"score": 0.833, "tier": "one_letter"}], "chosen": None, "capped": False}
```

It never holds the query, a name, the message or an id. `door` and `kind` are constants of the policy. `top` and `second` are the two best scores compared, offered or not, which is what explains a «none»; `None` means not measured. `Policy(record_ids=True)` adds to each entry twelve characters of the SHA-256 of its id: a pseudonym, since whoever can guess the id can compute it. Keep it where you would keep the id.

The `repr` of an `Entry`, a `Chosen`, an `Option` and a `NameSearch` leaves out the names and the ids too.

## Every door runs the same corpus

`cogno_engram.testing.name_cases` holds typed names, the entries they are typed against, and the answer of each rung, written by hand. Run it in your own tests for each door, with that door's policy:

```python
from cogno_engram.testing.name_cases import failures

assert failures(find_person, find_person.keywords["policy"]) == []
```

A door may differ from another only where its policy says so. One that wraps the search passes its own callable, called as `door(typed, entries, said=...)`. A door that cannot hold a family of cases (several names, qualifiers, no message) leaves that family out by name.
