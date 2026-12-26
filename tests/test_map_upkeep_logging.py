"""What the source of ``map_upkeep`` promises: its log lines are the ones ``LOGGING.md`` lists, its refusals are of
the closed list, and its statements name the company."""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path

import pytest

from cogno_engram.map_upkeep import REFUSALS, UpkeepRefused, _common
from cogno_engram.map_upkeep._common import epoch, is_whole, marked_right

from map_upkeep_support import Graph

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "cogno_engram" / "map_upkeep"
_CALLS = {"debug", "info", "warning", "error", "exception", "critical"}


def written() -> "dict[str, str]":
    """Event → level, of every logging call of the package."""
    out = {}
    for path in sorted(PACKAGE.glob("*.py")):
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in _CALLS \
                    and getattr(call.func.value, "id", "") == "logger":
                text = ast.literal_eval(call.args[0])
                assert text.startswith("stage=map_upkeep event="), text
                out[re.search(r"event=(\w+)", text)[1]] = call.func.attr.upper()
    return out


def test_every_line_is_listed_with_its_level_and_nothing_else_is():
    bullet = re.search(r"- \*\*Map upkeep\*\*.*?(?=\n- )", (ROOT / "LOGGING.md").read_text(encoding="utf-8"),
                       re.S)[0]
    listed = {name for name in re.findall(r"`(\w+)`", bullet) if name.startswith("graph_")}
    events = written()
    assert listed == set(events) and len(events) == 8
    for event, level in events.items():
        assert re.search(rf"`{event}`\s+\({level}\b", bullet), (event, level)


def test_every_refusal_is_a_word_of_the_list():
    source = "".join(path.read_text(encoding="utf-8") for path in sorted(PACKAGE.glob("*.py")))
    raised = {getattr(_common, name) for name in re.findall(r"raise UpkeepRefused\((\w+)", source)}
    assert raised == set(REFUSALS) and len(REFUSALS) == len(raised)
    with pytest.raises(ValueError):
        UpkeepRefused("Ada Quill")


def test_a_refusal_says_its_reason_or_its_detail_and_travels():
    for one, text in ((UpkeepRefused("busy"), "busy"), (UpkeepRefused("bad_list", "entry 2 is not one"),
                                                        "entry 2 is not one")):
        again = pickle.loads(pickle.dumps(one))
        assert (again.reason, str(again), str(one)) == (one.reason, text, text)


# ── every statement names the company ────────────────────────────────────────────────────

def statements():
    """Each SQL statement of the package, with ``{}`` where a name is put in."""
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parts = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values}
        for node in ast.walk(tree):
            text = ""
            if isinstance(node, ast.JoinedStr):
                text = "".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in parts:
                text = node.value
            if re.match(r"(SELECT|INSERT|UPDATE|DELETE)\b", text):
                yield text


def test_every_statement_names_the_company_but_the_six_that_cannot():
    """Also where the ids it is given are the company's already: one that lost it would still pass every other test."""
    named = re.compile(r"WHERE ((\w\.)?scope|(c\.)?\{\}) = %s( AND |\)| ORDER BY |$)|r\.scope = %s AND "
                       r"|t\.scope = r\.scope$")
    every = list(statements())
    assert len(every) > 35 and {text for text in every if not named.search(text)} == {
        "SELECT DISTINCT session_id::text, scope FROM turns WHERE session_id = ANY(%s::uuid[]) "
        "AND starts_with(scope, %s) AND btrim(user_input) <> ''",           # the prefix of the company's contacts
        "INSERT INTO {} ({}) SELECT {} FROM {} ON CONFLICT DO NOTHING",     # a row of the copy, checked before
        "SELECT b.id, n.id IS NULL {}", "SELECT {} {} ORDER BY b.id",       # the company's rows, set apart before
        "SELECT 1",                                                         # is the transaction still open?
        "DELETE FROM {} WHERE created_at < to_timestamp(%s) "               # the copies past their days
        "AND created_at < now() - make_interval(secs => %s)"}


# ── what is a number, a moment and an id ─────────────────────────────────────────────────

def test_the_ends_of_a_range_are_in_it():
    assert [is_whole(value, 1, 5) for value in (0, 1, 5, 6, True, 2.0, "3", None)] == [False, True, True] + [False] * 5


def test_a_moment_is_a_number_of_seconds():
    assert (epoch(0), epoch(99_999_999_999)) == (0.0, 99_999_999_999.0)
    for bad in (-1, 1e11, float("nan"), float("inf"), True, "0"):
        with pytest.raises(UpkeepRefused) as refused:
            epoch(bad)
        assert refused.value.reason == "bad_clock"


@pytest.mark.parametrize("ids, good", [({0, 2 ** 63 - 1}, True), ({-1}, False), ({2 ** 63}, False), ({True}, False),
                                       ({"7"}, False), ("7", False), (None, False)], ids=str)
async def test_the_ids_somebody_marked_right_are_ids_of_a_table(ids, good):
    class Answers:
        async def marked_right(self, conn, scope):
            return ids
    if good:
        assert await marked_right(Answers(), Graph(), "acme") == ids
    else:
        with pytest.raises(UpkeepRefused) as refused:
            await marked_right(Answers(), Graph(), "acme")
        assert refused.value.reason == "unreadable"
