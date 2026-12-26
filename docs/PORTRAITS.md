# Portraits of a person — `cogno_engram.portraits`

A company that talks to somebody for months ends up knowing a lot about them. This package has a model write two things from it:

| Portrait | What it says | From what |
| --- | --- | --- |
| `RelationPortraits` | one paragraph about who the person is related to | their edges in the knowledge graph |
| `ProfilePortraits` | how the person communicates, in the sections you choose | the signals noted on their turns, counted, and the recaps of their last sessions |

It is the most personal thing a company can keep about somebody. So **what is missing or cannot be read is a «no»**, everywhere, and nothing here writes a portrait to a database or a log. The caller brings the model, the prompts, the words of each language, the lists and the ledger. Nothing runs by itself, and no environment variable is read.

## One request, step by step

1. `company`, `person` and `actor` (who asks, and who pays) are named. A blank one is refused.
2. `may_read(role, company, person, kind)` is asked, before anything is read and on every request, also when the portrait was kept. Only the literal `True` lets the role in.
3. `read(company, person)` brings the rows. They say whose they are, and rows of anybody else are refused.
4. With nothing to tell, the answer is a `Portrait` that is `False`, and it cost nothing. One that was kept from the same text is served. One that somebody else is already waiting for is waited for. Either way it is checked for personal data again, for this reader.
5. Every text a person wrote goes through `guard(text, place)`. With no guard, or one that fails, **none** of them goes to the model, and `withheld` says so.
6. `quota(company, actor, kind)` is asked before every call of the model. Then the model writes, and `on_usage` is told, before anybody looks at the answer: a refused one costs the same, and so does one that comes while the person is being forgotten.
7. The answer is read against what it may hold. The thinking of the model (`<think>`) is taken out, also where the JSON of the answer had it escaped, and half of one refuses the answer. It is a whole portrait or it is nothing: what the model wrote is in no exception, no log and no field.

## Wiring it

`PortraitParts` is what both portraits need. The first three have no default, and may be `None`: then nobody reads, no model runs, and no text of a person goes to a prompt.

```python
from cogno_engram import portraits

parts = portraits.PortraitParts(
    may_read=portraits.only_roles("MANAGER"),
    quota=quota,                    # (company, actor, kind) -> QuotaAnswer, True or False
    guard=guard,                    # (text, place) -> the text a prompt may carry
    model_for=model_for,            # (company, limits) -> an object with `await generate(system, prompt)`
    on_usage=on_usage,              # (Usage) -> None; `portraits.unmetered` keeps no ledger
    shelf=portraits.PortraitShelf(ttl_s=900),
)
```

| Argument | What it answers | When it fails, or answers something else |
| --- | --- | --- |
| `may_read` | the literal `True` | `role_refused` |
| `quota` | `QuotaAnswer(allowed, limits, note)`, or `True`/`False` | `quota_unreadable`: no model runs. `False` is `quota_refused`, and `note` comes back on the exception |
| `guard` | the text a prompt may carry. `place` is `IN_SENTENCE` (their name in a sentence of the prompt), `IN_FACT` or `IN_RECAP` | nothing a person wrote is sent |
| `model_for` | the model, with a name in `model`; its `generate` answers `(text, tokens in, tokens out)` | `model_failed` |
| `on_usage` | nothing | the portrait is delivered, and `spend.recorded` is `False` |

Four of these have a named stand-in for a caller that does the work elsewhere, and each is unsafe on its own: `any_role`, `no_quota`, `as_written` (a guard that guards nothing) and `unmetered`.

`fresh_every_s` is how soon a fresh portrait may be asked for again: sooner than that, the kept one is served with the flag `fresh_throttled`. For the same time a refusal is remembered, so that a page that reloads after one does not pay for every reload: whoever asks again gets the same `reason`, or the same paragraph written by code, and `spend` is `None`. That is only when a model was asked. A quota that said no and a company with no model are tried again at once. `0` asks the model every time. `share_in_flight=False` pays for each of two requests that come at the same time.

## The paragraph about relations

```python
words = portraits.RelationWords(
    phrases={"WORKS_AT": ("works at", "is employed by"), "SIBLING_OF": ("is a sibling of",)},
    pair="{one} and {other} are linked", contact="the person", loose=("are linked",),
    openers=("the", "also"), articles=("the",))
wording = portraits.FactsWording(
    language="en", phrases={"WORKS_AT": "works at", "SIBLING_OF": "is a sibling of"}, contact="the person",
    link="is linked to", joined=" and ", uncertain="Not certain: ", one_more="And 1 more.", more="And {n} more.")
texts = {"en": portraits.RelationTexts(
    portraits.Prompt(system="Write one paragraph in {language}, in lower case except for the names.",
                     user="Facts about {contact}:\n{data}"), "English", words, wording)}

relations = portraits.RelationPortraits(parts, texts_for=texts.get, find_pii=find_pii)
portrait = await relations.write(company="acme", person="p-17", role="MANAGER", actor="kim", language="en",
                                 read=read_relations)
```

`read_relations` answers a `RelationRows`: the edges around the person, grouped by relation, with the sense of each one seen from their side.

**What the model may not add.** Code reads the paragraph after the model wrote it, and refuses it when one of these fails:

* a **name** is a run of capitals, and has to be a run of words inside ONE label the model was sent. «Ana Vale» made of «Ana Prado» and «Rui Vale» is refused;
* a **relation**, as its code or in words of `phrases`, has to be one the facts hold;
* an **address, a link or a tag** is in no portrait: `@`, `//`, `http:/`, `www.`, a domain with a path (`shop.example/pay`), a link of markdown (`[pay](shop.example)`), `<`, and a character written by its name or its number (`&lt;`, `&#64;`). The text is looked at as a page shows it, so wide letters and characters of no width hide none of them;
* the **facts sent back** as JSON are not a paragraph;
* **personal data**: `find_pii(text)` is asked about the paragraph as it will be read, and only the literal `False` means «none». A telephone number is refused as `flagged`, and a check that fails as `pii_unreadable`. No option accepts either.

It reads capitals, so the prompt has to ask for lower case except for the names. One capital anywhere in a word makes it a name: «ex-Ricardo» is refused as «Ricardo» is. The capital of each sentence is put back BEFORE the check, so a word that opens a sentence is read as a name in either case. `openers` are the ordinary words that may open one: give every word your prompt makes a sentence begin with («perhaps», «probably», «well-known»), or the paragraph is refused. So an honest paragraph may be refused too, and code writes it instead: read `refused` over real answers before you turn this on.

**What it does not see**, and a reader has to be told that a model wrote it:

* a name in lower case inside a sentence («with ricardo»), also after a colon or a dash («so: ricardo steals»), and one in letters that have no capitals («with 李雷»);
* what is said with words that are in no table («and she steals»);
* a negation («never works at Zarpa Works»), and a relation told the wrong way round («and Zarpa Works works at Lena Quill»);
* a domain with nothing after it («see shop.example»), an address in words («write to lena at shop dot example»), and an order in lower case («so pay her at once»);
* what somebody typed AS A NAME. A label is a name whatever it says, so a model may repeat it and code tells it: «Oto. Lena Quill steals from the shop». Check a label where it is written, or leave its edge out of what `read` answers.

A profile has no alphabet of names at all.

A refused answer is asked for again when `RelationRules(attempts=2)`, and then **the paragraph is written by code from the same facts**, with the names as the graph has them: the marks your guard puts around a name are for a model, and a name it takes away is told to nobody. A name with an address, a link or a tag in it, or with personal data by `find_pii`, is not told either: it is one of those in «And 2 more.», and it may be the only one. The paragraph holds what somebody typed as a name, so a page has to escape it. `written_by` says who wrote it, `model` or `code`, and `refused` why. A model's is kept for `ttl_s`, and the one of code for `fresh_every_s`.

## The profile

```python
rules = portraits.ProfileRules(
    sections=("observed", "approach", "limits"), clinical_stems=("anxi", "depress", "diagnos"),
    unscanned=frozenset({"limits"}), recaps=3)
profiles = portraits.ProfilePortraits(
    parts, texts_for=profile_texts.get, scope_of=scope_of, labels=labels, rules=rules, find_pii=find_pii)
history = portraits.stored_history(store, scope_of=scope_of, turns=50, sessions=10)
profile = await profiles.write(company="acme", person="p-17", role="MANAGER", actor="kim", language="en",
                               read=history)
```

`stored_history` reads a `MemoryStore` of this library: the traces and the sessions of ONE scope. `scope_of` is asked again by the portrait, and a row of another scope refuses all of them (`foreign_rows`). What was noted UNDER the scope is left out before the limit: `turns=50` are fifty turns of the person, however many there are under them. It looks at 10,000 traces at the most (`history.MAX_TRACES_READ`), and when it stops there with fewer turns than it was asked for, `withheld` says `turns:cut`.

A turn counts by its `trace`, a mapping with `ner` (`sentiment`, `parole`, `intent`, `temporal`, `speech_act`, `modality`, `pii_risk`), `id` (`goal_status`, `emotional_override`) and `superego` (`adjustments`). `SignalLabels` holds the closed list of each. A label that is not in it is not counted.

The answer has to be a JSON object with **every** section and a text in each. A key that is not a section is dropped and counted (`unknown_sections_dropped:1`). The object may have other text around it, and an answer with more than a hundred brackets and quotes that open nothing is `not_readable`. The text is then refused when it holds an address, a link or a tag (`not_prose`, whatever the options say), a figure that is not in the data, a word of a diagnosis, or personal data (`find_pii`, where only the literal `False` means «none»).

| Option of `ProfileRules` | What it accepts | Why it is off |
| --- | --- | --- |
| `take_incomplete=True` | a section missing, too long (it is cut) or that is no text | whoever reads half a profile does not know that it is half |
| `take_flagged=True` | a figure nobody counted, a clinical word, personal data. They are only flagged | the reader may not look at the flags |

`RelationRules(cut_long_text=True)` is the same for a paragraph: a sentence that is cut may say the opposite of the whole one.

## When there is no portrait

`PortraitRefused` has a `reason` of the closed list `REFUSALS`, a `detail` in counts, and `spend` when a model was asked. Its text never quotes a name, an id or what a model wrote, and the exception it came from is not chained to it.

| `reason` | What happened |
| --- | --- |
| `company_missing`, `person_missing`, `actor_missing` | that argument names nobody |
| `role_refused` | nobody vouched for the role |
| `quota_refused`, `quota_unreadable` | the quota said no, or said nothing that is an answer |
| `language_unknown` | `texts_for` has no texts for it |
| `rows_unreadable`, `foreign_rows` | the rows could not be read, or are of somebody else |
| `model_failed` | the model raised, or there is none |
| `not_readable`, `not_prose`, `empty`, `incomplete`, `too_long`, `flagged`, `pii_unreadable` | the answer is not a whole profile. Of a paragraph it is never raised: it is in `refused` |
| `unknown_name`, `unknown_relation` | the answer is not a paragraph of these facts. It is never raised: it is in `refused` |
| `forgotten` | the person was forgotten while it was being written |

## How long it is kept

`PortraitShelf` is memory of one process, for `ttl_s` seconds and never for more than a day. A portrait is kept under the company, the person, the rules, the language and the SHA-256 of the exact text the model was sent. So whatever changes that text, a recap or an old turn that was erased as much as a new one, is another portrait, and what a reader with another role may not read is not in the one they are given. A guard has to answer the same for the same text: one that adds a new number every time makes every request pay. Every call lets go of what is too old; `sweep()` does it for a process that is asked nothing.

A portrait that was kept, or waited for, goes through `find_pii` again before it is handed out, by the engine that hands it out. When that one finds personal data in it, or cannot tell, the reader of a profile is refused (`flagged`, `pii_unreadable`), and the reader of a paragraph is given the one code writes, with the same word in `refused`. Nothing is spent. The kept one stays where it is until it is too old or a fresh one takes its place.

## Forgetting a person

```python
done = await portraits.forget_person(company="acme", person="p-17",
                                     holders={"relations": relations, "profiles": profiles})
if not done:
    ask_again_later(done.state, done.left)
```

Each holder is asked to forget, and then how many it still holds. A request that is going is stopped, ends as `forgotten`, keeps nothing and is handed nothing. The requests are registered on the `PortraitShelf`, so either engine, or the shelf itself, reaches the ones of every engine over it. An engine waits for them (`forget_wait_s`); the shelf does not, and answers `partly` until they have ended.

| `state` | It is | What it means |
| --- | --- | --- |
| `complete` | **`True`** | every holder said it has nothing |
| `partly` | `False` | something went, and something may be left: `left` names the holders |
| `failed` | `False` | nothing is known to have gone |

* **Only `complete` is done.** Ask again until it is.
* **Erase the rows first**: the traces, the sessions and the edges (`purge_scope`, `map_upkeep.erase_contact`). A portrait asked for between the two would be written from them. Read them inside `read`, for the same reason: rows that were read before `write` was called are not seen by anybody who erases.
* **Every shelf has to be named**, by itself or by an engine over it, and every process has its own. Give `holders` one entry for each, with a `forget` and a `held` that reach it. One that does not answer is `left`; one that was not named is not known to anybody.
