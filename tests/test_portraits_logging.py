"""What the source of ``portraits`` promises: its log lines are the ones ``LOGGING.md`` lists, its refusals are of the
closed list, and it writes nothing anywhere."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from cogno_engram import portraits as p
from cogno_engram.portraits import _common

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "cogno_engram" / "portraits"
SOURCES = {path.name: path.read_text(encoding="utf-8") for path in sorted(PACKAGE.glob("*.py"))}
_CALLS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


def written() -> "dict[str, str]":
    """Event → level, of every logging call of the package."""
    out = {}
    for text in SOURCES.values():
        for call in ast.walk(ast.parse(text)):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in _CALLS \
                    and getattr(call.func.value, "id", "") == "logger":
                line = ast.literal_eval(call.args[0])
                assert line.startswith("stage=portraits event=portrait_") and not call.keywords, line
                out[re.search(r"event=(\w+)", line)[1]] = call.func.attr.upper()
    return out


def bullet() -> str:
    return re.search(r"- \*\*Portraits\*\*.*?(?=\n- )", (ROOT / "LOGGING.md").read_text(encoding="utf-8"), re.S)[0]


def test_every_line_is_listed_with_its_level_and_nothing_else_is():
    events = written()
    assert set(re.findall(r"`(portrait_\w+)`", bullet())) == set(events) and len(events) == 5
    for event, level in events.items():
        assert re.search(rf"`{event}`\s+\({level}\b", bullet()), (event, level)


def test_every_gate_that_can_fail_is_listed():
    gates = {name for text in SOURCES.values() for name in re.findall(r"""gate_failed\(["'](\w+)["']""", text)}
    assert set(re.search(r"gate=([\w|]+)", bullet())[1].split("|")) == gates


def test_every_refusal_is_a_word_of_the_list_and_every_word_is_used():
    names = {name for text in SOURCES.values() for name in re.findall(r"\b[A-Z][A-Z_]+\b", text.partition("logger =")[2]
                                                                      if text is SOURCES["_common.py"] else text)}
    assert {getattr(_common, name) for name in names if getattr(_common, name, None) in p.REFUSALS} == set(p.REFUSALS)
    assert len(p.REFUSALS) == len(set(p.REFUSALS)) == 20 and set(p.ANSWER_REFUSALS) < set(p.REFUSALS)


def test_the_package_opens_no_file_no_connection_and_no_variable():
    """A portrait is kept in memory only, so there is nothing here that could write one."""
    allowed = {"__future__", "asyncio", "collections", "collections.abc", "copy", "dataclasses", "datetime", "decimal",
               "functools", "hashlib", "inspect", "json", "logging", "math", "re", "string", "time", "typing", "unicodedata"}
    for name, text in SOURCES.items():
        tree = ast.parse(text)
        for node in ast.walk(tree):
            found = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) else [])
            for module in found:
                assert module in allowed or module.startswith("cogno_engram."), (name, module)
        assert not {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)} & {"open", "eval", "exec", "print"}, name
        assert not re.search(r"\b(SELECT|INSERT INTO|UPDATE|DELETE FROM|CREATE TABLE)\b", text), name


def test_everything_that_is_exported_is_there_once():
    assert sorted(set(p.__all__)) == sorted(p.__all__) and all(hasattr(p, name) for name in p.__all__)
