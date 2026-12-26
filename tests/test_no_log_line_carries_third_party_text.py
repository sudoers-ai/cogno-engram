"""No log line of this package carries text that somebody else wrote.

A log has no retention deadline and is read by people who were never part of the conversation. A
scope names a contact, and so can a session id, which the host composes; a node's ``label`` and an edge's ``relation`` were written by a person or
by a model, and an exception raised while handling them quotes them. So a line carries counts,
ids, kinds, a DIGEST of the scope or the session (``write_loss.scope_digest``) and the CLASS of an
error.

This reads every logging call of the package by AST, including the fields handed to
``write_loss.record``, which logs them. A finding is one of:

* a value whose name says it is third-party text (:data:`_TEXT`: ``scope``, ``session.scope``,
  ``kg_scope``, ``row["label"]``), anywhere in an argument, f-strings included;
* a caught exception rendered in any way but ``type(exc).__name__``;
* ``exc_info`` or ``logger.exception``: a traceback ends with the exception's message;
* a key of the message that announces such a value (``scope=%s``). A digest says so: ``_sha``;
* a logger's method taken without calling it, which would hide the calls made through it.

:data:`ALLOWED` is the whole list of exceptions, each with its reason.

**What it does not catch:** a value that changed name first (``who = scope``) and is logged under a
neutral key, and the ``repr`` of an object that holds text. It reads names, not data flow.
"""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path

import pytest

import cogno_engram
from cogno_engram import hypnos, write_loss

_PACKAGE = Path(cogno_engram.__file__).resolve().parent
_LEVELS = frozenset({"debug", "info", "warning", "warn", "error", "critical", "exception", "log"})
#: The words, in an identifier, that say its value is a scope, who a conversation is with, or
#: something a person or model wrote.
_TEXT = frozenset({
    "scope", "scopes", "label", "labels", "relation", "relations", "rel", "source", "target",
    "src", "tgt", "text", "texts", "content", "contents", "summary", "narrative", "transcript",
    "goal", "query", "question", "title", "input", "response", "prompt", "attributes",
    "session", "sessions", "contact", "contacts", "identity", "phone",
})
#: What turns any value into one that holds no text.
_REDUCES = frozenset({"scope_digest", "len", "type", "bool"})
_KEY = re.compile(r"(\w+)=%")

#: (module, event, finding) -> why this one may stay.
ALLOWED: "dict[tuple[str, str, str], str]" = {
    ("adapters/postgres.py", "partitioning_skipped", "exception exc"):
        "Postgres refusing this library's own DDL: the message names a table and its key, and no "
        "stored row takes part in that statement",
    ("ingest.py", "kb_extract_failed", "exception exc.reason"):
        "sanitised to the closed VALID_KB_REASONS by ExtractionError itself",
    ("ingest.py", "kb_extract_failed", "exception exc.detail"):
        "ExtractionError's documented field for the log; every value this library puts in it is a "
        "media type, a count or a class name",
    ("map_upkeep/cleanup.py", "graph_cleanup_refused", "exception refusal.reason"):
        "held to the closed map_upkeep.REFUSALS by UpkeepRefused itself",
    ("map_upkeep/verdict.py", "graph_verdict_refused", "exception refusal.reason"):
        "held to the closed map_upkeep.REFUSALS by UpkeepRefused itself",
    ("retention.py", "memory_retention_scopes", "key scopes"):
        "a count (%d of len): how many scopes hold a memory, never which",
    ("retention.py", "memory_retention_swept", "key scopes"):
        "a count (%d of len): how many scopes the pass visited, never which",
}


def _reaches_a_logger(node: ast.expr) -> bool:
    """``logger``, ``self._log``, ``logging``, ``logging.getLogger(...)``."""
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Attribute) and node.func.attr == "getLogger"
    name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
    return name.lower().strip("_") in {"log", "logger", "logging"}


def _is_text(name: str) -> bool:
    return not name.endswith("_sha") and not _TEXT.isdisjoint(name.lower().split("_"))


def _in_value(node: ast.AST, caught: "set[str]") -> "list[str]":
    """The findings inside one argument, not looking into what already reduces the value."""
    if isinstance(node, ast.Call):
        called = node.func
        name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
        if name in _REDUCES:
            return []
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in caught:
            return [f"exception {node.value.id}.{node.attr}"]
        if _is_text(node.attr):
            return [f"value {node.attr}"]
    if isinstance(node, ast.Name):
        if node.id in caught:
            return [f"exception {node.id}"]
        return [f"value {node.id}"] if _is_text(node.id) else []
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
            and isinstance(node.slice.value, str) and _is_text(node.slice.value):
        return [f"value {node.slice.value}"]
    return [found for child in ast.iter_child_nodes(node) for found in _in_value(child, caught)]


def _literal(call: ast.Call) -> str:
    return "".join(n.value for arg in call.args for n in ast.walk(arg)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str))


def findings(source: str) -> "tuple[int, list[tuple[int, str, str]]]":
    """How many logging calls ``source`` makes, and ``(line, event, finding)`` for each finding."""
    tree = ast.parse(source)
    caught = {n.name for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.name}
    calls, called, out = 0, set(), []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        receiver, method = node.func.value, node.func.attr
        loss = method == "record" and isinstance(receiver, ast.Name) and receiver.id == "write_loss"
        if not loss and not (method in _LEVELS and _reaches_a_logger(receiver)):
            continue
        calls += 1
        called.add(id(node.func))
        literal = _literal(node)
        event = re.search(r"event=(\w+)", literal)
        found = [f for arg in node.args for f in _in_value(arg, caught)]
        for kw in node.keywords:
            if kw.arg == "exc_info":
                if not (isinstance(kw.value, ast.Constant) and not kw.value.value):
                    found.append("exc_info")
            elif not (loss and kw.arg in ("scope", "session")):    # `record` logs their digests
                found += _in_value(kw.value, caught)
                found += [f"key {kw.arg}"] if loss and _is_text(kw.arg or "") else []
        if method == "exception":
            found.append("exc_info")
        found += [f"key {key}" for key in _KEY.findall(literal) if _is_text(key)]
        out += [(node.lineno, event.group(1) if event else "", f) for f in dict.fromkeys(found)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _LEVELS - {"log"} \
                and _reaches_a_logger(node.value) and id(node) not in called:
            out.append((node.lineno, "", f"alias of {node.attr}"))
    return calls, out


def _package() -> "tuple[int, list[tuple[str, int, str, str]]]":
    total, out = 0, []
    for path in sorted(_PACKAGE.rglob("*.py")):
        calls, found = findings(path.read_text(encoding="utf-8"))
        total += calls
        out += [(path.relative_to(_PACKAGE).as_posix(), *f) for f in found]
    return total, out


def test_no_logging_call_of_the_package_carries_third_party_text():
    calls, found = _package()
    assert calls >= 25, "the scan no longer sees the package's logging calls"
    left = [f for f in found if (f[0], f[2], f[3]) not in ALLOWED]
    assert not left, f"{len(left)} findings in {len({f[:2] for f in left})} calls:\n" + "\n".join(
        f"  {module}:{line} event={event}: {what}" for module, line, event, what in left)


def test_every_exception_to_the_rule_is_still_needed():
    assert {(m, event, what) for m, _, event, what in _package()[1]} >= set(ALLOWED)


@pytest.mark.parametrize("line,what", [
    ('logger.info("event=x a=%s", scope)', "value scope"),
    ('logger.info("event=x a=%s", session.scope)', "value scope"),
    ('logger.info("event=x a=%s", kg_scope or "")', "value kg_scope"),
    ('logger.info(f"event=x a={node.label!r}")', "value label"),
    ('logger.info("event=x a=%s", row["relation"])', "value relation"),
    ('logger.info("event=x a=%s", turn.user_input)', "value user_input"),
    ('self._log.debug("event=x a=%s", memory.content[:40])', "value content"),
    ('logging.getLogger("a").error("event=x a=%s", str(exc))', "exception exc"),
    ('logger.error("event=x a=%s", exc.args)', "exception exc.args"),
    ('logger.warning("event=x", exc_info=True)', "exc_info"),
    ('logger.warning("event=x", exc_info=exc)', "exc_info"),
    ('logger.exception("event=x")', "exc_info"),
    ('logger.info("event=x scope=%s", handle)', "key scope"),
    ('logger.info("event=x a=%s", turn.session_id)', "value session_id"),
    ('logger.info("event=x session=%s", handle)', "key session"),
    ('logger.info("event=x a=%s", contact)', "value contact"),
    ('write_loss.record("x", scope=s, session_id=n)', "key session_id"),
    ('write_loss.record("x", scope=s, label=n)', "key label"),
    ('write_loss.record("x", scope=s, reason=e.relation)', "value relation"),
    ('say = logger.warning', "alias of warning"),
])
def test_the_scan_finds_each_shape(line, what):
    source = f"try:\n    pass\nexcept ValueError as exc:\n    {line}\n"
    assert what in [f[2] for f in findings(source)[1]]


@pytest.mark.parametrize("line", [
    'logger.info("event=x scope_sha=%s n=%d", write_loss.scope_digest(session.scope), len(labels))',
    'logger.warning("event=x error=%s", type(exc).__name__)',
    'logger.info("event=x id=%s", node.id, exc_info=False)',
    'write_loss.record("x", scope=turn.scope, turn=3, reason="coordinate_taken")',
    'write_loss.record("x", scope=turn.scope, session=turn.session_id, turn=3)',
])
def test_the_scan_passes_a_line_with_only_digests_counts_ids_and_classes(line):
    source = f"try:\n    pass\nexcept ValueError as exc:\n    {line}\n"
    assert findings(source) == (1, [])


def test_a_predicate_that_fails_is_logged_without_the_edge_or_the_message(caplog):
    def breaks(source, target, relation):
        raise ValueError(f"cannot judge {source} {relation} {target}")

    with caplog.at_level(logging.WARNING, logger="cogno_engram.hypnos"):
        rule = hypnos._status_rule(breaks, scope="acme/contact-1")
        assert rule("Ana", "Acme", "OWES_MONEY_TO") == "proposed"
    digest = write_loss.scope_digest("acme/contact-1")
    assert f"event=status_predicate_failed error=ValueError scope_sha={digest}" in caplog.text
    assert not [w for w in ("Ana", "Acme", "OWES_MONEY_TO", "cannot judge", "contact-1")
                if w in caplog.text]


async def test_an_ambiguous_node_is_logged_by_its_ids(caplog):
    postgres = pytest.importorskip("cogno_engram.adapters.postgres")

    class Conn:
        """Two rows of one folded label, and neither is the label asked for."""

        async def execute(self, sql, params):
            return self

        async def fetchall(self):
            return [(7, "José"), (9, "JOSE")]

    with caplog.at_level(logging.WARNING, logger="cogno_engram.postgres"):
        found = await postgres.PostgresKnowledgeGraph._one_node_id(
            Conn(), "acme/contact-1", "Jose", op="delete_node")
    assert found is None
    assert write_loss.scope_digest("acme/contact-1") in caplog.text
    assert "ids=7,9 matches=2" in caplog.text
    assert "contact-1" not in caplog.text and "jos" not in caplog.text.lower()
