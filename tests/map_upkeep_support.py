"""A graph in memory that runs the package's OWN statements, for the tests of ``map_upkeep``.

Not a test module (no ``test_`` prefix). What the package decides is mostly written in SQL, so a double that answered
canned rows would prove nothing about what is deleted. This one is SQLite with the tables of the engram, and the few
Postgres spellings the statements use are rewritten into SQLite's. No server, no file, no network: what a statement does
on a real Postgres is NOT proved here.

It also keeps every statement (``log``), can fail or act before one of them (``before``), and opens one connection per
call (``connect``). A statement that fails inside a transaction loses it, as in the server: nothing else runs in it, and
its COMMIT undoes everything and says nothing. Every name and label is invented."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

from cogno_engram.folding import fold_label, squeeze_label
from cogno_engram.map_upkeep import CleanupParts, CleanupRules, ContactScopes, ProofRules, UndoRows

NOW = datetime(2031, 5, 14, 12, 30, tzinfo=timezone.utc)
COPY_TABLE = "graph_copy"
_STAMP = "%Y-%m-%dT%H:%M:%S.%f+00:00"

COLUMNS = {
    "knowledge_nodes": ("id", "scope", "label", "node_type", "attributes", "embedding", "created_at",
                        "updated_at"),
    "knowledge_edges": ("id", "scope", "source_id", "target_id", "relation", "confidence",
                        "source_session", "attributes", "status", "audience", "created_at"),
}
_SCHEMA = """
CREATE TABLE knowledge_nodes (id INTEGER PRIMARY KEY AUTOINCREMENT, scope text NOT NULL, label text NOT NULL,
  node_type text NOT NULL DEFAULT 'CONCEPT', attributes jsonb NOT NULL DEFAULT '{}', embedding text,
  created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL);
CREATE UNIQUE INDEX uq_nodes ON knowledge_nodes (scope, engram_fold(label), node_type);
CREATE TABLE knowledge_edges (id INTEGER PRIMARY KEY AUTOINCREMENT, scope text NOT NULL,
  source_id bigint NOT NULL REFERENCES knowledge_nodes(id) ON DELETE CASCADE,
  target_id bigint NOT NULL REFERENCES knowledge_nodes(id) ON DELETE CASCADE,
  relation text NOT NULL, confidence real NOT NULL DEFAULT 1.0, source_session text NOT NULL DEFAULT '',
  attributes jsonb NOT NULL DEFAULT '{}', status text NOT NULL DEFAULT 'accepted',
  audience text NOT NULL DEFAULT '', created_at timestamptz NOT NULL,
  UNIQUE (source_id, target_id, relation));
CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, scope text NOT NULL, session_id text NOT NULL,
  turn_n integer NOT NULL, user_input text NOT NULL, voiced_by text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL);
CREATE TABLE trail_lines (id INTEGER PRIMARY KEY AUTOINCREMENT, scope text, action text, actor text,
  target text, detail jsonb);
"""


def stamp(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime(_STAMP)


def canon(value: Any) -> str:
    """One text per JSON value, so that two equal ones compare equal, as ``jsonb`` does."""
    return json.dumps(json.loads(value) if isinstance(value, str) else value, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)


def _minus(document: "str | None", keys: str) -> "str | None":
    return None if document is None else canon(
        {k: v for k, v in json.loads(document).items() if k not in json.loads(keys)})


def _joined(first: str, second: str) -> str:
    return canon({**json.loads(first), **json.loads(second)})


_FUNCTIONS = {
    ("engram_fold", 1): lambda text: None if text is None else fold_label(text),
    ("starts_with", 2): lambda text, head: None if text is None else text.startswith(head),
    ("strpos", 2): lambda text, part: text.find(part) + 1,
    ("split_part", 3): lambda text, by, n: (text.split(by) + [""] * n)[n - 1],
    ("btrim", 1): lambda text: None if text is None else text.strip(" "),
    ("regexp", 2): lambda pattern, text: None if None in (pattern, text)
    else re.search(pattern, text) is not None,
    ("to_timestamp", 1): lambda seconds: stamp(datetime.fromtimestamp(seconds, timezone.utc)),
    ("jsonb_minus", 2): _minus, ("jsonb_joined", 2): _joined,
    ("canon", 1): lambda text: None if text is None else canon(text),
}

sqlite3.register_converter("jsonb", json.loads)
sqlite3.register_converter("boolean", lambda raw: bool(int(raw)))
sqlite3.register_converter("timestamptz", lambda raw: datetime.strptime(
    raw.decode(), _STAMP).replace(tzinfo=timezone.utc))

_JSON_ROW = "CASE WHEN {a}.id IS NULL THEN NULL ELSE json_object({pairs}) END"
_ALIAS = re.compile(r"\b(?:FROM|JOIN) (?:before_)?(knowledge_nodes|knowledge_edges) (?!WHERE|SET|ON|LEFT|ORDER)(\w+)")


@lru_cache(maxsize=None)
def translate(sql: str) -> str:
    """One statement of the package, as SQLite reads it."""
    sql = " ".join(sql.split())
    aliases = {alias: table for table, alias in _ALIAS.findall(sql)}

    def row(match: "re.Match[str]") -> str:
        a = match[1]
        return _JSON_ROW.format(a=a, pairs=", ".join(
            f"'{c}', " + (f"json({a}.{c})" if c == "attributes" else f"{a}.{c}")
            for c in COLUMNS[aliases[a]]))

    def record(match: "re.Match[str]") -> str:
        return "(SELECT " + ", ".join(
            (f"canon(json_extract(j, '$.{c}'))" if c == "attributes" else f"json_extract(j, '$.{c}')")
            + f" AS {c}" for c in COLUMNS[match[1]]) + " FROM (SELECT %s AS j))"

    for pattern, new in (
            (r"to_jsonb\((\w+)\)", row),
            (r"jsonb_populate_record\(NULL::(\w+), %s::jsonb\)", record),
            (r"CREATE TEMP TABLE (\w+) \(LIKE (\w+)\) ON COMMIT DROP",
             r"CREATE TEMP TABLE \1 AS SELECT * FROM \2 WHERE 0"),
            (r"DEFAULT now\(\)", "DEFAULT (now())"),
            (r"attributes - (%s)::text\[\]", r"jsonb_minus(attributes, \1)"),
            (r"\b(stored|attributes) - '(\w+)'", r"""jsonb_minus(\1, '["\2"]')"""),
            (r"::\w+(?:\[\])?", ""),
            (r"= ANY\((%s)\)", r"IN (SELECT value FROM json_each(\1))"),
            (r"<> ALL\((%s)\)", r"NOT IN (SELECT value FROM json_each(\1))"),
            (r"([\w.]+)->'(\w+)'->>'(\w+)'", r"json_extract(\1, '$.\2.\3')"),
            (r"([\w.]+)->>'(\w+)'", r"json_extract(\1, '$.\2')"),
            (r"now\(\) - make_interval\((days|secs) => %s\)", r"ago(%s, '\1')"),
            (r" ~ ", " REGEXP "),
            (r"r\.attributes \|\| t\.attributes", "jsonb_joined(r.attributes, t.attributes)"),
            (r"IS DISTINCT FROM", "IS NOT"),
            (r" FOR UPDATE(?: OF \w+)?", ""),
            (r"\b(DELETE FROM|UPDATE) (knowledge_\w+) (?!WHERE|SET)(\w+)", r"\1 \2 AS \3"),
            (r"RETURNING \w+\.id", "RETURNING id"),
            (r" ON CONFLICT DO NOTHING", " WHERE true ON CONFLICT DO NOTHING"),
            (r"%\((\w+)\)s", r":\1"), (r"%s", "?"), (r"%%", "%")):
        sql = re.sub(pattern, new, sql)
    return sql


def _param(value: Any) -> Any:
    if isinstance(value, datetime):
        return stamp(value)
    return json.dumps(list(value)) if isinstance(value, (list, tuple, set, frozenset)) else value


class Cursor:
    def __init__(self, rows: "list[Any]", rowcount: int = -1) -> None:
        self._rows, self.rowcount = rows, rowcount

    async def fetchall(self) -> "list[Any]":
        return self._rows


class LostTransaction(Exception):
    """What a driver raises for anything asked of a transaction that an earlier error lost."""
    sqlstate = "25P02"


class Graph:
    """The connection. ``clock`` is what ``now()`` answers, and ``lost`` whether an error lost the open transaction."""

    def __init__(self) -> None:
        self.clock, self.log, self.opened, self.open = NOW, [], 0, 0
        self.before: "list[tuple[str, Any]]" = []
        self.fault: "tuple[int, BaseException] | None" = None     # (how many statements from here, what it raises)
        self._depth, self.lost = 0, False
        self.db = sqlite3.connect(":memory:", isolation_level=None, detect_types=sqlite3.PARSE_DECLTYPES)
        for (name, arity), function in _FUNCTIONS.items():
            self.db.create_function(name, arity, function, deterministic=True)
        self.db.create_function("now", 0, lambda: stamp(self.clock))
        self.db.create_function("ago", 2, lambda n, unit: stamp(self.clock - timedelta(
            seconds=n * (86400 if unit == "days" else 1))))
        self.db.executescript("PRAGMA foreign_keys = ON; PRAGMA case_sensitive_like = ON;" + _SCHEMA)

    # ── what the package calls ──

    async def execute(self, sql: str, params: Any = ()) -> Cursor:
        if self.lost:
            raise LostTransaction
        try:
            return self._execute(sql, params)
        except Exception:
            self.lost = self._depth > 0
            raise

    def _execute(self, sql: str, params: Any) -> Cursor:
        flat = " ".join(sql.split())
        self.log.append(flat)
        if self.fault is not None:
            left, raised = self.fault
            self.fault = (left - 1, raised) if left > 1 else None
            if left == 1:
                raise raised
        for entry in [e for e in self.before if e[0] in flat]:
            self.before.remove(entry)             # once each
            if isinstance(entry[1], BaseException):
                raise entry[1]
            entry[1]()
        if flat.startswith(("SET LOCAL", "LOCK TABLE")):
            return Cursor([])
        if "json_agg(" in flat:
            return Cursor(self._same_labels(params["scope"]))
        if flat.startswith("UPDATE knowledge_nodes s SET attributes = (coalesce(l.attributes"):
            return self._absorb(*params)
        if flat.startswith("UPDATE knowledge_nodes SET attributes = jsonb_set("):
            return self._alias(params[1], params[0])
        values = {k: _param(v) for k, v in params.items()} if isinstance(params, dict) \
            else tuple(_param(v) for v in params)
        cur = self.db.execute(translate(sql), values)
        rows = cur.fetchall()
        return Cursor(rows, cur.rowcount)

    @asynccontextmanager
    async def transaction(self, force_rollback: bool = False):
        name = f"level_{self._depth}"
        self._depth += 1
        self.log.append("BEGIN" if self._depth == 1 else "SAVEPOINT")
        self.db.execute(f"SAVEPOINT {name}")
        kept = False
        try:
            yield
            if self.lost and self._depth > 1 and not force_rollback:
                raise LostTransaction                      # a savepoint is not released; a COMMIT says nothing
            kept = not force_rollback and not self.lost
        finally:
            self.lost = False
            if kept and self._depth == 1:
                for table in COLUMNS:
                    self.db.execute(f"DROP TABLE IF EXISTS temp.before_{table}")
            if not kept:
                self.db.execute(f"ROLLBACK TO {name}")
            self.db.execute(f"RELEASE {name}")
            self._depth -= 1
            self.log.append(("RELEASE" if self._depth else "COMMIT") if kept else "ROLLBACK")

    @asynccontextmanager
    async def connect(self):
        self.opened, self.open = self.opened + 1, self.open + 1
        try:
            yield self
        finally:
            self.open -= 1

    # ── the three statements of the merge that are spelled in jsonb ──

    def _same_labels(self, scope: "str | None") -> "list[Any]":
        groups: "dict[tuple[str, str], list[Any]]" = defaultdict(list)
        for i, owner, label, kind, attributes in self.db.execute(
                "SELECT id, scope, label, node_type, attributes FROM knowledge_nodes ORDER BY id").fetchall():
            degree = self.db.execute("SELECT count(*) FROM knowledge_edges WHERE source_id = ? OR target_id = ?",
                                     (i, i)).fetchone()[0]
            if scope in (None, owner):
                groups[owner, fold_label(squeeze_label(label))].append(
                    {"id": i, "label": label, "grau": degree, "node_type": kind, "attributes": attributes})
        return [(owner, None, folded, nodes) for (owner, folded), nodes in sorted(groups.items())
                if len(nodes) > 1]

    def _absorb(self, survivor: int, loser: int) -> Cursor:
        rows = [self.db.execute("SELECT attributes, embedding FROM knowledge_nodes WHERE id = ?",
                                (i,)).fetchone() for i in (survivor, loser)]
        lost = {k: v for k, v in rows[1][0].items() if k != "aliases"}
        self.db.execute("UPDATE knowledge_nodes SET attributes = ?, embedding = ? WHERE id = ?",
                        (canon({**lost, **rows[0][0]}), rows[0][1] or rows[1][1], survivor))
        return Cursor([], 1)

    def _alias(self, survivor: int, alias: str) -> Cursor:
        attributes = self.db.execute("SELECT attributes FROM knowledge_nodes WHERE id = ?",
                                     (survivor,)).fetchone()[0]
        if alias not in attributes.get("aliases", []):
            attributes["aliases"] = [*attributes.get("aliases", []), alias]
        self.db.execute("UPDATE knowledge_nodes SET attributes = ? WHERE id = ?",
                        (canon(attributes), survivor))
        return Cursor([], 1)

    # ── what a test writes and reads ──

    def node(self, label: str, kind: str = "CONCEPT", *, scope: str = "acme", idle: float = 0,
             **attributes: Any) -> int:
        when = stamp(self.clock - timedelta(days=idle))
        return self.db.execute(
            "INSERT INTO knowledge_nodes (scope, label, node_type, attributes, embedding, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, '[0.5]', ?, ?)", (scope, label, kind, canon(attributes), when, when)).lastrowid

    def edge(self, source: int, relation: str, target: int, *, scope: str = "acme", session: str = "",
             audience: str = "", status: str = "accepted", **attributes: Any) -> int:
        return self.db.execute(
            "INSERT INTO knowledge_edges (scope, source_id, target_id, relation, source_session, audience, "
            "status, attributes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (scope, source, target, relation, session, audience, status, canon(attributes),
             stamp(self.clock))).lastrowid

    def turn(self, scope: str, session: str, text: str, *, voiced_by: str = "") -> int:
        return self.db.execute(
            "INSERT INTO turns (scope, session_id, turn_n, user_input, voiced_by, created_at) "
            "VALUES (?, ?, (SELECT count(*) FROM turns), ?, ?, ?)",
            (scope, session, text, voiced_by, stamp(self.clock))).lastrowid

    def one(self, sql: str, *params: Any) -> Any:
        return self.db.execute(sql, params).fetchone()

    def ids(self, table: str, scope: str = "acme") -> "list[int]":
        return [i for i, in self.db.execute(f"SELECT id FROM {table} WHERE scope = ? ORDER BY id", (scope,))]

    @property
    def nodes(self) -> "list[int]":
        return self.ids("knowledge_nodes")

    @property
    def edges(self) -> "list[int]":
        return self.ids("knowledge_edges")

    def everything(self) -> "dict[str, list[Any]]":
        """Every row of every table there is, of every scope: what «nothing changed» is said about."""
        names = [n for n, in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                             "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {name: self.db.execute(f"SELECT * FROM {name} ORDER BY rowid").fetchall() for name in names}

    def rows_of_the_graph(self) -> "dict[str, list[Any]]":
        return {name: rows for name, rows in self.everything().items() if name in COLUMNS}

    def copied(self) -> "list[tuple[str, int, bool]]":
        """``(table, id, was it deleted)`` of everything the undo copy holds."""
        return sorted((kind, stored["id"], gone) for kind, stored, gone in self.db.execute(
            f"SELECT kind, stored, gone FROM {COPY_TABLE}"))


class LinesTrail:
    """A trail in the graph's own database, written on the connection it is given."""

    def __init__(self) -> None:
        self.answer: Any = True

    async def record(self, conn: Graph, entry: Any) -> Any:
        conn.log.append(f"TRAIL {entry.action}")
        conn.db.execute("INSERT INTO trail_lines (scope, action, actor, target, detail) VALUES (?, ?, ?, ?, ?)",
                        (entry.scope, entry.action, entry.actor, entry.target, canon(dict(entry.detail))))
        return self.answer

    async def marked_right(self, conn: Graph, scope: str) -> "set[int]":
        last = {target: detail["status"] for target, detail in conn.db.execute(
            "SELECT target, detail FROM trail_lines WHERE scope = ? AND action = 'graph.edge_verdict' ORDER BY id",
            (scope,))}
        return {int(target.rpartition(":")[2]) for target, status in last.items() if status == "accepted"}


async def right(graph: Graph, trail: LinesTrail, edge: int, status: str = "accepted") -> None:
    """A person's verdict on one relation, as the trail keeps it."""
    await trail.record(graph, SimpleNamespace(scope="acme", action="graph.edge_verdict", actor="kim",
                                              target=f"knowledge_edge:{edge}", detail={"status": status}))


class BrokenCopy(UndoRows):
    """A copy that goes wrong in one way."""

    def __init__(self, way):
        super().__init__(COPY_TABLE)
        self.way = way

    async def keep(self, conn, scope, run, table, gone):
        if self.way == "raises":
            raise OSError("Ada Quill")
        if self.way == "writes nothing":
            return
        if self.way == "misses one" and len(gone) > 1:
            gone = dict(list(gone.items())[1:])
        if self.way == "says none leaves":
            gone = dict.fromkeys(gone, False)
        await super().keep(conn, scope, run, table, gone)
        if self.way == "alters a row":
            conn.db.execute(f"UPDATE {COPY_TABLE} SET stored = json_set(stored, '$.confidence', 0.1, '$.label', 'x')")

    async def held(self, conn, scope, run, table):
        if self.way == "cannot be read":
            raise OSError("Ada Quill")
        if self.way == "answers nothing":
            return None
        return await super().held(conn, scope, run, table)


class LockNotAvailable(Exception):
    """What a driver raises when a lock does not come in time."""
    sqlstate = "55P03"


class Book:
    """The contacts of a company: ``{scope: {contact id: name}}``."""

    def __init__(self, names: "dict[str, dict[str, str]] | None" = None) -> None:
        self.book = names or {}

    async def names(self, conn: Any, scope: str) -> "dict[str, str]":
        return dict(self.book.get(scope, {}))

    async def shared_names(self, conn: Any, scope: str) -> int:
        full = [fold_label(squeeze_label(n)) for n in self.book.get(scope, {}).values() if " " in n.strip()]
        return sum(1 for name in set(full) if full.count(name) > 1)


SCOPES = ContactScopes(prefix=lambda scope: scope + "/", contact_of=lambda scope: scope.partition("/")[2])
MEDIA = re.compile(r"\[attachment read:")
RULES = CleanupRules(loose_days=20, undo_days=15, plan_minutes=45, sample=4)
SESSION = "00000000-0000-4000-8000-00000000000{}".format


def same_folded(query: str, entries: Any, said: str = "") -> Any:
    """A search by name that is sure when two names only differ in case and accents, and that offers a
    first name for a whole one without ever choosing it."""
    asked = fold_label(squeeze_label(query))
    sure = [SimpleNamespace(id=i, label=label) for i, label in entries if fold_label(squeeze_label(label)) == asked]
    near = [SimpleNamespace(id=i, label=label) for i, label in entries
            if set(fold_label(label).split()) & set(asked.split())]
    return SimpleNamespace(chosen=sure[0] if len(sure) == 1 else None, options=sure or near)


def parts(trail: "LinesTrail | None" = None, **kw: Any) -> CleanupParts:
    """Everything a clean-up works with; a test takes out one of them."""
    return CleanupParts(**{"rules": RULES, "copy": UndoRows(COPY_TABLE), "trail": trail or LinesTrail(),
                           "directory": Book({"acme": {"ada": "Ada Quill", "ben": "Ben Osei"}}),
                           "scopes": SCOPES, "proof": ProofRules(MEDIA, same_folded), **kw})
