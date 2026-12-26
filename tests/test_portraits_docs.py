"""The examples of ``docs/PORTRAITS.md`` run, over the library's store in memory and a model that says what it is told."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from cogno_engram import portraits as p
from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.portraits import relations
from cogno_engram.portraits.forgetting import STATES

from portraits_support import (LABEL, LABELS, PROFILE_TEXTS, WORDS, Model, edge, group, no_pii, profile_answer,
                               scope_of, turn)

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs" / "PORTRAITS.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```", PAGE, re.S)


async def run(block: str, names: "dict[str, object]") -> "dict[str, object]":
    """The block with ``await`` allowed at its top, in ``names``."""
    code = compile(block, "PORTRAITS.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    waiting = eval(code, names)                           # noqa: S307 — our own page
    if waiting is not None:
        await waiting
    return names


async def wired(*script):
    used, model = [], Model(*script)

    async def read_relations(company, person):
        return p.RelationRows(company, person, "Lena Quill", [group("WORKS_AT", edge("Zarpa Works", kind="ORG"))])
    names = await run(BLOCKS[0], dict(quota=p.no_quota, guard=p.as_written, model_for=lambda *a: model,
                                      on_usage=used.append))
    names.update(find_pii=no_pii)
    return {**names, "read_relations": read_relations, "used": used, "model": model}


async def test_the_page_writes_a_paragraph_a_profile_and_forgets_both():
    store = InMemoryStore()
    for n in (1, 2):
        await store.save_turn_trace(turn(n))
    names = await wired("lena Quill works at Zarpa Works.",
                        profile_answer().replace("small sample", "small one and no diagnosis"))
    await run(BLOCKS[1], names)
    assert (names["portrait"].paragraph, names["portrait"].written_by) == ("Lena Quill works at Zarpa Works.", "model")
    names.update(store=store, profile_texts=PROFILE_TEXTS, labels=LABELS, scope_of=scope_of)
    await run(BLOCKS[2], names)
    assert list(names["profile"].sections) == ["observed", "approach", "limits"] and len(names["used"]) == 2
    again = []
    await run(BLOCKS[3], {**names, "ask_again_later": lambda *a: again.append(a)})
    assert again == [] and len(names["parts"].shelf) == 0


async def test_the_page_asks_again_when_the_erasure_is_not_complete():
    asked = []
    await run(BLOCKS[3], dict(portraits=p, relations=object(), profiles=p.PortraitShelf(ttl_s=60),
                              ask_again_later=lambda *a: asked.append(a)))
    assert asked == [("partly", ("relations",))]


async def test_the_words_of_the_page_write_the_paragraph_when_the_model_adds_somebody():
    names = await wired("Lena Quill works at Zarpa Works with Ricardo.")
    out = (await run(BLOCKS[1], names))["portrait"]
    assert (out.written_by, out.refused, out.paragraph) == (
        "code", ("unknown_name",), "Lena Quill works at Zarpa Works.")


def rows_of_the_table(header):
    """The words in the first column of the table that begins so."""
    table = PAGE.partition(header)[2].partition("\n\n")[0]
    return [word for line in table.splitlines()[2:] for word in re.findall(r"`(\w+)`", line.split("|")[1])]


def test_the_page_says_every_refusal_every_state_and_every_part():
    assert sorted(rows_of_the_table("| `reason` |")) == sorted(p.REFUSALS)
    assert sorted(rows_of_the_table("| `state` |")) == sorted(STATES)
    assert rows_of_the_table("| Argument |") == ["may_read", "quota", "guard", "model_for", "on_usage"]


def test_the_page_names_only_what_there_is():
    for name in set(re.findall(r"portraits\.([A-Za-z_]+)", PAGE)):
        assert name in p.__all__, name


def said(text, *groups):
    facts, _ = relations.edge_facts([group("WORKS_AT", edge("Zarpa Works", kind="ORG")), *groups], max_edges=9)
    return relations.read_paragraph(text, relations.vocabulary(facts, LABEL, WORDS), WORDS, no_pii, max_chars=900)


def between(start, end, page=PAGE):
    assert page.count(start) == 1, start
    return page.partition(start)[2].partition(end)[0]


def test_every_mark_the_page_says_is_refused_is_refused():
    marks = re.findall(r"`([^`]+)`", between("* an **address, a link or a tag**", "\n"))
    assert len(marks) == 9
    assert [said(f"lena works at Zarpa Works, see {mark}.").reason for mark in marks] == ["not_prose"] * 9


def test_everything_the_page_says_the_check_does_not_see_goes_through():
    """Whoever closes one of these has to take it out of the page."""
    limits = re.findall("«([^»]+)»", between("**What it does not see**", "\n\nA refused answer"))
    *plain, name = limits
    assert len(plain) == 9 and [said(f"lena works at Zarpa Works, {limit}.").reason for limit in plain] == [""] * 9
    assert said(f"lena knows {name}.", group("KNOWS", edge(name))).reason == "" and "steals" in name


def test_the_changelog_says_the_same_limits_and_the_same_marks():
    log = " ".join(between("## Unreleased — portraits of a person", "\n## ", (ROOT / "CHANGELOG.md").read_text("utf-8")).split())
    for limit in ("lower case inside a sentence", "«and she steals»", "a negation", "the wrong way round", "typed as a name",
                  "a domain with nothing after it", "`www.`", "a link of markdown", "a domain with a path"):
        assert limit in log, limit
