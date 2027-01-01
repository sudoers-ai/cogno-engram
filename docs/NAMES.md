# What was named — `cogno_engram.names.search_name`

An application looks things up by name in many places: the person a message is for, a group, a document, a product, a course, an assistant, a tag. This page is the one rule for all of them. The parts it is built from (`resolve`, `close_matches`, `names_written_in`, `asked_and_left_out`, `said_spelling`) are in the README and can be used alone. A name that a MODEL wrote is another question, and has [its own function](#the-name-a-model-wrote).

```python
from functools import partial
from cogno_engram.names import CLOSE_NAME_MIN, Policy, search_name

find_person = partial(search_name, policy=Policy(
    part="ask", contained="ask", cut=CLOSE_NAME_MIN, one_letter=True,
    people=True, same_sound=True, titles={"dr", "dra", "prof"},
    door="message_recipient", kind="person"))
find_group = partial(search_name, policy=Policy(
    part="ask", contained="ask", cut=CLOSE_NAME_MIN, one_letter=True,
    kind_words={"group"}, siblings=True, kind="group"))

found = find_person("Serina", [("p1", "Serena Dorvelo"), ("p2", "Dalmo Fidral")])
found.outcome            # "ask"
found.chosen             # None
found.options[0].label   # "Serena Dorvelo": «did you mean …?»

groups = [("g1", "Sales 2026 🚀"), ("g2", "Sales 2025")]
find_group("the group sales 2025", groups).chosen.id  # "g2"
find_group("sales 2026", groups).chosen.id            # "g1"
find_group("Salez 2026", groups).options              # one Option, "g1"
missing = find_group("sales 2027", groups)
missing.outcome                                       # "none"
[s.label for s in missing.siblings]                   # ["Sales 2026 🚀", "Sales 2025"]
```

`entries` are `(id, name)` pairs, `Candidate`s, or `Entry(id, names, quals)` when a thing has several names or is told apart by something people type beside it (a class, a channel). The answer is read by attribute, so a library that takes the search as a parameter needs neither this package nor its types.

## The three answers

| `outcome` | `chosen` | `options` | What the caller does |
| --- | --- | --- | --- |
| `"sure"` | the entry | empty | acts, or reads |
| `"ask"` | `None` | what it may be, the most alike first | asks, by the registered `label`, even when there is only one |
| `"none"` | `None` | empty | says it was not found; it does not list the directory, but may name the `siblings` |

**A look-alike is never chosen.** `chosen` is a `Chosen`, and only `search_name` makes one: the constructor, `dataclasses.replace` and a subclass raise a `TypeError`, whatever tier is written, and the constructor and the subclass are errors for a type checker too. A test that needs one searches a list of one entry. `Policy` has no value that turns a look-alike into an answer. What a caller acts on takes a `Chosen`, and an `Option` is not one.

## The rungs

The first rung that finds anything decides, and two entries on the same rung are always a question. So is an entry found by its `id`, or by a name other than the one it is shown under, when the words typed are in another entry's name: a person whose code is «lia» is not chosen in silence over somebody called Lia, nor over «Lia Dorvelo». A policy that does not read parts of names asks about the coded one alone.

| Rung (`tier`) | It finds | Without a policy | The policy may say |
| --- | --- | --- | --- |
| `id` | the query is an id, by equality, and no other entry's name | on | |
| `words` | the same words in any order, accents and case aside | on | `titles`: words dropped from the front of both names; only with `people=True` |
| `part` | some of the words of one name | off | `part="ask"` or `"sure"` |
| `contained` | a name of two words or more inside a longer one typed | off | `contained="ask"` or `"sure"` |
| `written` | the name the asker's own message (`said`) wrote, where a translated query has another | off | `written="ask"`; or `"sure"`, never for people |
| `one_letter` | one word typed, one letter away from a word of a name | off | `one_letter=True`; only ever asked |
| `same_sound` | one word typed that sounds like a word of a name | off | `same_sound=True`; only with `people=True`, and only ever asked |
| `close` | the letters of all the words, on average (`token_ratio`), and each word typed like one of the name's (`MIN_NEAR_WORD`, 0.75) | off | `cut=0.85`; only ever asked |

**The default of every option is the strictest**: the id or the whole name is chosen, and nothing else is chosen or offered.

**`part="sure"` and `contained="sure"` CHOOSE WITHOUT ASKING.** The entry comes back in `chosen` and nobody confirms it. Write `"ask"` unless a wrong choice costs nothing. They, and `written="sure"`, are the three values that act on less than a whole name, and each has a case it gets wrong:

- `part="sure"` takes «Lia Noronte Corbane» for «Lia Corbane». If the asker means a Lia Corbane who is not in the list, it is the wrong one. ONE word of a name, a number alone («2» for «Dalmo Fidral 2»), and a part that leaves out a number or a lone letter are asked about whatever the policy says.
- `contained="sure"` reads «Serena Lobrigo Dorvelo» as «Serena Dorvelo». They may be mother and daughter.
- `written="sure"` takes the one registered name in the message, and does not build for entries that are people (`people=True`, or a `kind` of person): «tell Zenilda that Serena is late», with no Zenilda in the list, would write to Serena. Ask, by the registered name. For any label, the query must have the same number of words (with or without «de» and its like) and no other number, and no word that the asker typed and that name lacks; if the query is also close to somebody else, both are asked about. A generic word («the teacher») is not a name: do not search for it.

A plural is a look-alike like any other: «Marcos» is not the plural of «Marco».

## What is about people, and what is about any label

Two steps are about people's names: `titles` and `same_sound`. They build only in a `Policy` that also says `people=True`, so a group, a document or a product is never read by them. Every other step reads words and letters and serves any label. `part` is one of those («Sales» for «Sales 2026»), and it is off until a policy asks for it, like all the rest.

## Two things are never made one

- **A number that differs is another thing.** «Class 2» is not a slip for «Class 3», nor «v2» for «v3», nor «300 ml» for «500 ml», nor «II» for «III», nor «XL» for «XXL». «2» and «II» are not read as one number either. A number in letters is a number too: a roman numeral of any size («LVII» and «LVIII»), and the ones spelled out in Portuguese, Spanish and English («sessenta» and «setenta», «seventy» and «seventeen»). In any other language a number spelled out is a word like the others. What was typed with a number the label has not is never offered as a look-alike of it. «01» is «1». The order of the numbers is part of the name: a date typed the other way round is asked about, never taken.
- **An ordinal is its number**: «1ª turma», «1.º» and «1°» are «1». The mark is not the letter it looks like, and a letter after a number is another thing: «Turma 1A» is not «Turma 1». When only «Turma 1A» exists, «Turma 1» can only be asked about.
- **So is an ordinal whose mark is typed as a letter**: «1a turma», «2.o andar», «1st floor», «2nd», «3rd», «4th», «1ra clase», «1er piso» are the number, never the code. At the end («turma 1a») it is how a code is typed in small letters. The other reading is always searched too, and when it finds an entry (both «Turma 1» and «Turma 1A» are there) the answer is a question. A capital at the end («Turma 1A»), or a name typed exactly as it is registered, has one reading.
- **A sign is part of its number**: «Piso -1» is not «Piso 1», and neither is offered for the other. The minus touches the number and follows a space; a dash that separates («Piso - 1», «Piso-1») is read as a separator, and is a question when a «Piso -1» is there.
- **A word that is repeated is part of the name**: «Lia Vuel Vuel» may be another person than «Lia Vuel», so one is only asked about for the other. The words that join («da») are not counted.
- **So is a lone letter, or a word of two.** «Team A» and «Team B», «300 ml» and «300 mg», «HR» and «HQ». A label typed whole with one more number or letter («Class 3 B» for «Class 3») can only be asked about.
- **So is a word that is like none of the label's**, however many of the others are equal: «Rice Cake without Nuts» for «Rice Cake with Nuts», «May 2026» for «March 2026», «Outdoor Use» for «Indoor Use». The average of the letters hides the word that changed, so each word typed is also compared by itself. Two words that ARE alike still make a question: «Bakery Vuqo» for «Bakery Vuqa».
- **Two entries of the same words are always a question**, even when one of them was typed letter by letter: «Serena Dorvelo» and «Dra. Serena Dorvelo» (for a policy that has the title), «Sales - North» and «Sales/North», «Launch 🚀» and «Launch 🎉». Whoever typed the one may not know that the other exists. The label that was typed as it is registered comes first. What the person picks is an `id`: act on it, and do not search for its label again.
- **Another emoji is asked about.** «Launch 🎉» may be a slip for «Launch 🚀». With no emoji on one of the sides, the words decide.
- **Accents that contradict are asked about**: «Vovó» for «Vovô», «publicó» for «público». An accent that only one side wrote says nothing, so «Vovo» and «Liçao» find «Vovô» and «Lição», except on a letter of its own: «Cuña» typed is only asked about when «Cuna» is what is registered.
- **Signs are not letters.** An emoji, a separator and what frames a name are no word and add nothing to a score. A sign that belongs to a word stays with it: «C++» is not «C#». After the last word it belongs to it with a space in between too: «premium +» is «Premium+», and «premium» alone is only asked about for it. Between two words it may join them («Mask + Comb») or belong to the first («Premium + 2026»): both are searched. A label with no word at all («🚀», «!!!») matches the same label and nothing else.
- **A number and the letters glued to it are two words**: «300ml» is «300 ml», and «3B» is not «B3».
- **Short names.** One letter of three is another name: «Ana»/«Ane» and «Eli»/«Ely» are not offered for each other. The two rules about one word need four letters on both sides.
- **Titles are whole words at the front of a name**, never letters inside a word. A title that only one side has says nothing. Two that differ contradict, so «Dra. Serena» is only asked about for «Prof. Serena»; «Prof.» and «Professora» are two words, and are asked about as well.
- **A tie is listed.** `options` holds up to `max_options` entries, never fewer than two when two matched, and the record says how many were `found`.
- **An id listed twice is one entry**, with both names. Entries with no id stay apart and are never chosen.
- **An entry that cannot be read is a `TypeError`**, named by its position. Skipping it could leave one candidate where there were two.

## The word that says what is named

People type «the group Sales», or «Sales group», for a group called «Sales». `Policy(kind_words={"group"})` drops such words, and the joining words beside them, from both ends of what was typed.

- They stay when they are part of a name: «study group» is «Study Group» and not «Study». When it may be both (a group «Study», and a «Study Group of Finance»), both are asked about.
- A number left alone is only asked about: «group 2» may be short for «Class 2». When some label uses that kind word it is not even that: «class 4», among classes, is a class or nothing.
- The labels keep their words. Give the words your own users type, in their language, for this ONE kind of thing.

## The neighbours of a number

«There is no Class 4; there are Class 2 and Class 3» is a better answer than «not found», and «did you mean Class 3?» is a wrong one. With `Policy(siblings=True)`, a `"none"` brings the entries that have the same words and other numbers in `found.siblings`, apart from `options`. A `Sibling` is no `Option`: it was not named, and there is nothing to confirm. The record counts them.

## What a caller of this function owes it

A door that adopts `search_name` MUST:

- **cut the list by WHO ASKS, before the call.** Options and siblings are names, and the counts of the record and a choice that became a question say that somebody is there (next section);
- **act only on `chosen`.** One option, or a score of 1.0, is still a question;
- **offer an opaque code beside each option, and resolve the answer against the list of whoever ANSWERS**, cut again for them, and never by searching the label a second time;
- **say `people=True` when the entries are people**, so that titles and sounds are read and the name that a message cites is never acted on;
- **pass its own policy to `failures`** in its tests, one call for each door.

## A name the sentence leaves out

A message that writes a name does not always want it. `asked_and_left_out(text, names)` takes the members of `names` that `names_written_in` finds and tells them apart by what the sentence does with them:

```python
from cogno_engram.names import asked_and_left_out

rooms = ["North support", "Finance 2"]
asked_and_left_out("North support, without counting Finance 2", rooms)     # (["North support"], ["Finance 2"])
asked_and_left_out("everything except North support and Finance 2", rooms) # ([], ["North support", "Finance 2"])
asked_and_left_out("without North support, Finance 2 spent how much?", rooms)  # ([], ["North support"])
```

- **Left out**: a word of `LEAVES_OUT` («without», «except», «sem», «sin») comes before the name with only function words between; or a phrase does (the table below); or the name is joined to one that is left out («without A & B», «without A / B», «without A and also B»); or a «not», the Spanish «no» or the Portuguese «fora» (out) closes over it («A no, B»); or it stands inside «leave … out».
- **Asked for**: any other written name.
- **In neither list**: a name after a pause, when what was left out may or may not go on. The caller MUST ask about it: compare the two lists with `names_written_in` to know that there is one.

A name written twice is left out when one of the two is. A comparison leaves nothing out («gastou menos no Finance 2» is «spent less in Finance 2»), and neither does «how much» («mais ou menos», «pelo menos»: more or less, at least).

The words that leave a name out also stand in sentences that leave nothing out, so most of them count only with what is around them:

| Leaves A out | Asks for A |
| --- | --- |
| «everything but A», «every group but A» | «I like A but B is cheaper», «I checked everything, but A is wrong», «nothing but A» |
| «apart from A», «aside from A», «aparte de A» | «tell A apart from B», «how far apart from A», «apart from that, A» |
| «other than A», «que no sea A» | «no group other than A», «don't show anything other than A», «nada que no sea A» |
| «com exceção do A», «con excepción de A», «with the exception of A» | «qual é a exceção do A?», «não quero nada, com exceção do A» |
| «leave A out», «deixa o A de fora», «deja A fuera», with a list inside too | «don't leave A out», «sem deixar o A de fora», «check A out» |
| «no quiero A», «no incluyas A» | «no, A», «no A», «¿por qué no incluir A?» |
| «quitando A» | «¿quién está quitando A?», and the Portuguese «quitando o A» (paying it off) |
| «except: A», «exceto (o A)», «todos menos: A» | «não: A», «gastou menos: A ou B?», «quem ficou de fora: A» |
| «sem o time A» (a team) | «without the time A spent» |
| «exclude A», «sem A», «não inclua A» | «don't exclude A», «não ignore o A», «not without A» |
| «everything except A», «todos menos o A» | «nothing except A», «ninguém menos o A», «quem gastou menos o A ou o B?» |
| «not A», «A não» | «not only A», «não só o A», «why not A?», and A in «A not counting B» |
| «quiero A y no B» leaves B out | «A, no B» puts B in neither list: in Portuguese it is «in the B» |

A colon or a parenthesis lets the word before it through only when it introduces the name and that word can do nothing but leave out. «Don’t» is read with any of the apostrophes that phones and foreign keyboards write. A name with an `@`, and a name with a character that the fold opens into a separator («O´Neil», with an acute accent), are read as `names_written_in` reads them.

**What it does not see.** It reads the words of its tables, in Portuguese, Spanish and English, and no grammar. An answer that must not be about the wrong name says which name it is about. A name left out in one of these ways comes back as ASKED for, and each is out of the tables because of the sentence beside it, where the same words leave nothing out:

- «sin A o B»: the Spanish «o» (or) is the Portuguese article, and «sem A o B gastou quanto?» asks for B;
- «without A + B»: «sem o A + o B» may add B;
- «no es A, es B»: «¿no es A el que más gastó?» asks for A;
- «quita A», «quitando o A»: in Portuguese they pay A off;
- «take A out», «remove A»: «take A out for lunch», «remove A from the list» are orders about A;
- «a exceção do A» typed without the accent of «à»: «mostre a exceção do A» asks for it. With «à», or with «com», it is read;
- «besides A», «além do A», «además de A»: they add as often as they leave out;
- «the others don't know who spent apart from A»: a «not» before such a phrase, with no word for «all», is taken for «nothing apart from A»;
- a noun of no table between («sem a loja A»), or a pause that is no colon and no parenthesis («except... A»).

**And the other way round**, a name that is asked for and comes back as LEFT OUT: «não quero sem o A» and «no report without A», where the «not» is not beside the other word; «don't show any group except A» and «no other group except A», where the word for nothing is not beside the «except»; «is it not A?» and «quem está ignorando o A?», questions; «salvo no A» (saved in A); and «I checked everything but A is wrong», which only a comma tells from «everything but A».

A name that `names_written_in` does not find is in neither list. In a text with an `@`, a mark that touches a name hides it («without A, write to ana@example.com»); and so does the «¿» of «¿A?».

## The name a model wrote

A model that calls a tool writes a name in it, and that name may not be the one the person typed. One that nobody has is noticed. One that is registered is not: for «Class 7 Morning» the model writes «Class 7», another group that exists, and a lookup by that name is right about the wrong group. `resolve_said` looks the name up as `resolve_close` does and then reads it beside the message.

```python
from functools import partial
from cogno_engram.names import Candidate, resolve_said

rooms = [Candidate("r1", "Class 7"), Candidate("r2", "Class 7 Morning"), Candidate("r3", "Finance")]
find_room = partial(resolve_said, "group", directory=rooms, kind_words=("group", "groups"))

find_room("Class 7", said="tell Class 7 Morning that the test moved")          # Ambiguous: «Class 7», «Class 7 Morning»
find_room("Class 7 Morning", said="tell Class 7 Morning that the test moved")  # Resolved: «Class 7 Morning»
find_room("Turma 7", said="tell Class 7 Morning that the test moved")          # Resolved: «Class 7 Morning», lost in a translation
find_room("the group Finance", said="")                                        # Close: «Finance», shown before it is acted on
```

The answers are the four of `resolve_close`, and the caller does with each what it does there: acts on `Resolved`, proposes a lone `Close` by its registered label, asks which for several, says that `NOT_FOUND` was not found.

| The name the model wrote, by itself | What was typed | The answer |
| --- | --- | --- |
| is one entry | its whole name, or no registered name, or only names that have nothing of its own in them | `Resolved` |
| is only near one entry | its whole name | `Resolved` |
| | no registered name | `Close`, that entry |
| is one entry, or near one | a name that contains its name, or is inside it | `Ambiguous`, that entry first |
| is only near one entry | any other name | `Ambiguous`, that entry first |
| is nobody | one name | `Resolved`; `Close` when the entries are people; `NOT_FOUND` when the sentence leaves it out |
| | several, one inside another | `Ambiguous`, all of them |
| | any other several, or none | `NOT_FOUND` |
| may be several | whatever it is | what it was by itself |

- **A typed name is written WHOLE**, in its order, at a place that no longer one covers: «tell North Sales» has one name, and «tell Sales that North Sales moved» has two. Case, accents, punctuation, an emoji, the stars of a bold text and the key that wrote an apostrophe do not hide it. Read across a pause that the name does not have, it is a typed name and covers nothing: «tell Class 7: morning is off» has both.
- **When both names are typed it is always a question**, also when the model was right: with the two in the message, what it wrote does not say which.
- **One word is an ordinary word too.** In «tell North Sales that sales are up», «Sales» counts for nothing beside the whole name of the entry, unless a kind word is next to it («the group Sales», «the Sales group»).
- **`kind_words` are the caller's**, in the languages of its people, and there is no default list. A query that opens with one («the group Sales») is `Close` to the name that follows, and no more.
- **`taken`** are the registered names that other requests of the same message already have. «Tell Class 7 and Class 7 Morning» is two requests, and each one is given the other's name, so neither is a question. In «tell Class 7 Morning» one name was typed: a second request, for «Class 7», is a question all the same.
- **Two entries with one name are two.** Nothing that was typed chooses between them. Neither does a mark that nobody sees, as a name pasted from a phone may bring: whoever is shown one of the two cannot tell which it is. Two that only a mark tells apart («Sales», «Sales 🚀») are told by the one typed to the letter. A name with no word in it («🚀») is typed when its marks are and no other name is.
- **A message of more than `MAX_SAID_WORDS` words is not read at all.** Nobody checked the name then, so an entry it names is `Close`, and is shown before it is acted on.

`said` is what the person typed. The words of a model, a translation or an earlier message in its place make the model its own witness.

**What it does not see**, and why a caller that acts on the answer shows the registered name first:

- A wrong name that neither contains the right one nor is inside it: the model writes «Class 1», and «Class 10» was typed. The message may as well only cite that one («tell them too that Class 10 moved»), so the answer is the entry the model named.
- A name that nobody has beside one that is only cited: «tell Payroll that Class 10 moved», with no Payroll registered, is answered with «Class 10».
- What the sentence does with a name, but for one case: «tell everybody but Sales» does not ask for «Sales», so a name that nobody has is not answered with it (`asked_and_left_out`). When the model writes «Sales» there, the answer is «Sales».
- A name typed in part, with a slip or in another order is not a typed name.
- Two letters that are drawn alike: «Sales» with an «а» of the Cyrillic alphabet is another name, and only a mark that nobody sees is read as absent.

## Who may see a name

`search_name` compares the entries of one call. It reads no store, keeps nothing from one call to the next, and knows no company, scope or permission. Who may see what is the caller's to say, and this is the contract:

- **The caller MUST list only the entries the asker may see.** An option and a sibling are shown to whoever asked.
- **The caller MUST cut the list BEFORE the call, not the answer after it.** With the whole list, a hidden entry is offered by name; and even with its name removed, a choice that became a question says that somebody else is there. With the list cut before, the answer is the same as if the hidden entries did not exist.
- **What comes back is an entry of the list**: its `id` and its registered `label`, as they were given. Never a position in the list, and never a name that the caller did not pass.
- **An `id` that a person sees MUST be an opaque code.** A telephone number, an e-mail address or a name used as an `id` tells what the label was not supposed to, and the position of an entry says how many are before it and is another entry's tomorrow. The caller resolves the code again in the list of whoever answers, and not in the whole directory.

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
 "cut": 0.85, "options": [{"score": 0.833, "tier": "one_letter"}], "chosen": None, "siblings": 0,
 "capped": False}
```

It never holds the query, a name, the message or an id. `door` and `kind` are constants of the policy. `top` and `second` are the two best scores compared, offered or not, which is what explains a «none»; `None` means not measured. `Policy(record_ids=True)` adds to each entry twelve characters of the SHA-256 of its id: a pseudonym, since whoever can guess the id can compute it. Keep it where you would keep the id.

The `repr` of an `Entry`, a `Chosen`, an `Option` and a `NameSearch` leaves out the names and the ids too.

## Every door runs the same corpus

`cogno_engram.testing.name_cases` holds typed names, the entries they are typed against, and the answer of each rung, written by hand. Run it in your own tests for each door, with that door's policy:

```python
from cogno_engram.testing.name_cases import failures

assert failures(find_person, find_person.keywords["policy"]) == []
```

Pass the door's own policy. Without one, `failures` holds the door to `CASE_POLICY`, which chooses the whole name and asks about everything else.

A door may differ from another only where its policy says so. One that wraps the search passes its own callable, called as `door(typed, entries, said=...)`. `failures` also reads the `label` a door shows: it is the registered name, the first of `Entry.names`, and a door that repeats what was typed fails. A door that cannot hold a family of cases (several names, qualifiers, no message) leaves that family out by name.
