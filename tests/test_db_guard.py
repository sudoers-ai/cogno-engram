"""The destructive-suite guard: what it refuses, and what it must NOT get in the way of.

``tests/conftest.py`` refuses to let a DSN-using test run anywhere but a disposable database on
this machine, as the driver itself will open the string. The abort itself ends the session, so it
is exercised here in a subprocess; the rule it delegates to is checked directly, and nothing here
opens a connection.

The case that motivated it: on 2026-08-04 the Postgres suite ran with ``ENGRAM_TEST_DSN``
pointing at the live demo database ``.../cogno``. It dropped ``memories``,
``knowledge_nodes`` and ``knowledge_edges`` and recreated them with a ``vector(8)``
embedding column against a 768-dimension embedder — the memory layer stopped accepting
writes at all, which is worse than the row loss.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import conftest
from conftest import (  # the sibling conftest, on pytest's rootdir path
    _ALLOWED_DATABASES,
    _TEST_DATABASE,
    default_test_dsn,
    names_a_test_database,
    resolve_test_dsn,
    why_refused,
)

if conftest._as_the_driver_reads("", {}) is None:
    pytest.skip("the database driver is not installed: nothing can be read, so all is refused",
                allow_module_level=True)

_ROOT = Path(__file__).resolve().parent.parent
_LIVE_DSN = "postgresql://x:y@localhost:5432/cogno"


# ── which databases the predicate accepts ────────────────────────────────────────────────

def test_refuses_the_live_database_name():
    # the exact DSN shape that did the damage
    assert not names_a_test_database("postgresql://postgres:pw@localhost:55435/cogno")


def test_refuses_when_only_the_credentials_say_test():
    # "test" is in the DSN but the DATABASE is live — matching the whole string would
    # have let exactly this through.
    assert not names_a_test_database("postgresql://postgres:test@localhost:55432/cogno")


def test_refuses_the_default_postgres_database():
    # `postgres` exists on every server, production ones included. The old CI DSN and the
    # module docstring both used it; both now say engram_test.
    assert not names_a_test_database("postgresql://postgres:postgres@localhost:5432/postgres")


def test_accepts_a_throwaway_database():
    assert names_a_test_database("postgresql://postgres:postgres@localhost:5432/engram_test")
    # the second database CI creates, with the C collation
    assert names_a_test_database("postgresql://postgres:postgres@localhost:5432/engram_ctest")


# ── the destination is what the driver opens, not what the string looks like ─────────────
_OURS = "engram_test"
_SAFE = f"postgresql://u:pw@localhost:5432/{_OURS}"

REFUSED = {
    # a name is allowed or it is not: containing the word is not being on the list
    "latest": ("postgresql://u:pw@localhost/latest", {}, "'latest'"),
    "longer name": (f"postgresql://u:pw@localhost/{_OURS}_2", {}, "it opens"),
    "other case": (f"postgresql://u:pw@localhost/{_OURS.upper()}", {}, "it opens"),
    "trailing blank": (f"postgresql://u:pw@localhost/{_OURS}%20", {}, "it opens"),
    # the path is not where the connection goes
    "dbname parameter": (f"{_SAFE}?dbname=cogno", {}, "'cogno'"),
    "encoded dbname parameter": (f"{_SAFE}?dbname=cog%6Eo", {}, "'cogno'"),
    "encoded path": ("postgresql://u:pw@localhost/%63ogno", {}, "'cogno'"),
    "blank dbname parameter": (f"{_SAFE}?dbname=", {}, "names no database"),
    # a keyword/value string has no path at all
    "keywords": (f"host=localhost dbname=cogno application_name={_OURS}", {}, "'cogno'"),
    "keyword twice": (f"dbname={_OURS} host=localhost dbname=cogno", {}, "'cogno'"),
    "keywords in the name": (f"postgresql://localhost/dbname=x%20password=pw%20{_OURS}", {},
                             "another database"),
    # what the string leaves out, the environment fills
    "PGDATABASE": ("postgresql://u:pw@localhost", {"PGDATABASE": "cogno"}, "'cogno'"),
    "no name anywhere": ("postgresql://u:pw@localhost/", {}, "names no database"),
    "blank name wins": ("host=localhost dbname=''", {"PGDATABASE": _OURS}, "names no database"),
    # a service file decides on its own
    "service parameter": (f"{_SAFE}?service=main", {}, "service file"),
    "service keyword": (f"service=main dbname={_OURS} host=localhost", {}, "service file"),
    "PGSERVICE": (_SAFE, {"PGSERVICE": "main"}, "service file"),
    # the right name on somebody else's server
    "remote host": (f"postgresql://u:pw@example.com/{_OURS}", {}, "not on this machine"),
    "host parameter": (f"{_SAFE}?host=db.example.com", {}, "not on this machine"),
    "hostaddr parameter": (f"{_SAFE}?hostaddr=192.0.2.7", {}, "not on this machine"),
    "PGHOSTADDR": (_SAFE, {"PGHOSTADDR": "192.0.2.7"}, "not on this machine"),
    "PGHOST": (f"postgresql:///{_OURS}", {"PGHOST": "db.example.com"}, "not on this machine"),
    "one of two hosts": (f"postgresql://localhost,db.example.com/{_OURS}", {}, "not on this machine"),
    # a list of hosts is tried in turn, so every one of them has to be here
    "a socket and a remote": (f"host=/x,db.example.com dbname={_OURS}", {}, "not on this machine"),
    "a remote and a socket": (f"host=db.example.com,/x dbname={_OURS}", {}, "not on this machine"),
    "two remotes": (f"host=a,b dbname={_OURS}", {}, "not on this machine"),
    "an abstract socket and a remote": (f"host=@x,db.example.com dbname={_OURS}", {},
                                        "not on this machine"),
    "a list of addresses": (f"{_SAFE}?hostaddr=127.0.0.1,192.0.2.7", {}, "not on this machine"),
    "a list in PGHOST": (f"postgresql:///{_OURS}", {"PGHOST": "/x,db.example.com"},
                         "not on this machine"),
    # the name is ours and somebody uses it: the database in use, however each string spells it
    "in use": (_SAFE, {"COGNO_PG_DSN": _SAFE}, "the database COGNO_PG_DSN opens"),
    "in use, another host name": (_SAFE, {"COGNO_PG_DSN": f"postgresql://x@127.0.0.1/{_OURS}"},
                                  "the database COGNO_PG_DSN opens"),
    "in use, as keywords": (_SAFE, {"COGNO_PG_DSN": f"host=/tmp dbname={_OURS}"},
                            "the database COGNO_PG_DSN opens"),
    "in use, one of two ports": (_SAFE, {"COGNO_PG_DSN": f"host=/a,/b port=1,5432 dbname={_OURS}"},
                                 "the database COGNO_PG_DSN opens"),
    "in use, named by the user": (_SAFE, {"COGNO_PG_DSN": f"postgresql://{_OURS}@localhost"},
                                  "the database COGNO_PG_DSN opens"),
    "in use, through a service": (_SAFE, {"COGNO_PG_DSN": "service=main"},
                                  "the database COGNO_PG_DSN opens"),
    "in use, unreadable": (_SAFE, {"COGNO_PG_DSN": "mysql://x:pw@localhost/y"},
                           "the database COGNO_PG_DSN opens"),
    # what the driver cannot read, nobody can vouch for
    "blank": ("", {}, "names no database"),
    "a bare name": (_OURS, {}, "cannot be read"),
    "unknown parameter": (f"{_SAFE}?nonsense=1", {}, "cannot be read"),
    "another scheme": (f"mysql://u:pw@localhost/{_OURS}", {}, "cannot be read"),
}

ACCEPTED = {
    "url": (_SAFE, {}),
    "short scheme": (f"postgres://127.0.0.1/{_OURS}", {}),
    "ipv6": (f"postgresql://[::1]:5432/{_OURS}", {}),
    "encoded": ("postgresql://localhost/engram%5Ftest", {}),
    "socket": (f"postgresql://%2Fvar%2Frun%2Fpostgresql/{_OURS}", {}),
    "socket parameter": (f"postgresql://u:pw@/{_OURS}?host=/tmp/pg", {}),
    "keywords": (f"host=localhost port=5432 user=u password=pw dbname={_OURS}", {}),
    "PGDATABASE": ("postgresql://u:pw@localhost", {"PGDATABASE": _OURS}),
    "the string wins": (_SAFE, {"PGDATABASE": "cogno", "PGHOST": "db.example.com"}),
    "two hosts, both here": (f"host=/tmp/pg,localhost,127.0.0.1 dbname={_OURS}", {}),
    "another database in use": (_SAFE, {"COGNO_PG_DSN": "postgresql://u:pw@localhost:5432/cogno"}),
    "the same name on another port": (_SAFE, {"COGNO_PG_DSN": f"postgresql://localhost:6000/{_OURS}"}),
    "a blank variable": (_SAFE, {"COGNO_PG_DSN": "  "}),
}


@pytest.mark.parametrize("dsn, env, why", REFUSED.values(), ids=list(REFUSED))
def test_what_does_not_certainly_open_our_database_is_refused(dsn, env, why):
    assert why in why_refused(dsn, env)
    assert not names_a_test_database(dsn, env)
    assert "pw" not in why_refused(dsn, env), "the refusal quoted the password"


@pytest.mark.parametrize("dsn, env", ACCEPTED.values(), ids=list(ACCEPTED))
def test_what_certainly_opens_our_database_is_accepted(dsn, env):
    assert why_refused(dsn, env) == ""


def test_the_real_environment_is_the_one_read_by_default(monkeypatch):
    monkeypatch.setenv("PGHOSTADDR", "192.0.2.7")
    assert not names_a_test_database(_SAFE)


def test_without_the_driver_nothing_can_be_read_and_nothing_is_accepted(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg.pq", None)
    assert "cannot be read" in why_refused(_SAFE, {})


# ── blast radius: it aborts the dangerous run, not every run ─────────────────────────────
#
# A stale ENGRAM_TEST_DSN in someone's shell must not stop
# ``pytest tests/test_in_memory_store.py``, which never opens a connection. A guard annoying
# enough to be worked around is a guard that stops guarding — so the trigger is a COLLECTED
# test whose module reads the DSN, not the mere presence of the variable.

def _run(target: str, *extra: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-m", "pytest", target, "-q", "-p", "no:cacheprovider", *extra],
        cwd=_ROOT, capture_output=True, text=True,
        env={**os.environ, "ENGRAM_TEST_DSN": _LIVE_DSN},
    )


def test_a_live_dsn_does_not_block_the_in_memory_tests():
    r = _run("tests/test_in_memory_store.py")
    assert r.returncode == 0, r.stdout[-2000:]
    assert "refusing to run" not in r.stdout


def test_a_live_dsn_does_block_the_destructive_suite():
    r = _run("tests/test_postgres_integration.py")
    assert r.returncode != 0
    assert "refusing to run" in r.stdout
    assert "cogno" in r.stdout, "the abort must NAME the database it refused"


def test_it_refuses_during_COLLECTION_and_not_once_a_test_is_running():
    """``--collect-only`` opens no connection — so if the abort still fires, it fired first.

    The distinction is the whole guard: a check that runs inside a fixture has already let
    ``pytest`` reach the point where the next statement is ``DROP TABLE``. ``cogno-host``
    carried exactly that shape (a session-scoped autouse fixture) until 2026-08-26, and it
    is invisible to any assertion that only looks at the exit code of a full run.
    """
    r = _run("tests/test_postgres_integration.py", "--collect-only")
    assert "refusing to run" in r.stdout, r.stdout[-1500:]
    assert r.returncode != 0


# ── the convention the guard rests on ────────────────────────────────────────────────────
#
# The trigger is a collected test whose module exposes a module-level ``DSN``. That makes the
# guard fail OPEN for a future module that reads ENGRAM_TEST_DSN some other way — it would
# connect, DROP, and never trip the abort. Assert the convention instead of trusting it.
#
# Two kinds of module name the variable, and only one of them can do damage. The guard's own
# tests name it to hand it to a pytest SUBPROCESS — which this same conftest then guards in
# full — and never open a connection themselves. What separates them is not which files they
# are: a module cannot reach a database without importing a driver, so THAT is the test. A
# filename exemption would have to be renewed by hand every time a guard grows a second test
# module, and is unconditional for whatever it names; this one lapses the moment such a
# module starts connecting.
_DRIVERS = frozenset({"psycopg", "asyncpg"})


def _imports_a_database_driver(src: str) -> bool:
    """Whether the module actually IMPORTS a driver — parsed, not grepped.

    Prose is not an import, and a text scan cannot tell the difference. The first cut of
    this was ``re.compile(r"\\b(psycopg|asyncpg)\\b")``, which matched the docstring of
    every module that merely NAMES ``psycopg.OperationalError`` — and matched this file,
    because the pattern spells the word it looks for. The AST sees only what the module
    really pulls in, ``pytest.importorskip("psycopg")`` included.
    """
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in _DRIVERS for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _DRIVERS:
                return True
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "importorskip":
            if any(isinstance(a, ast.Constant) and a.value in _DRIVERS for a in node.args):
                return True
    return False


def test_naming_a_driver_in_prose_is_not_importing_one():
    assert _imports_a_database_driver("import psycopg")
    assert _imports_a_database_driver("from psycopg.rows import dict_row")
    assert _imports_a_database_driver('psycopg = pytest.importorskip("psycopg")')
    assert not _imports_a_database_driver('"""psycopg.OperationalError: connection failed."""')
    assert not _imports_a_database_driver('_D = re.compile(r"\\b(psycopg|asyncpg)\\b")')


def test_every_module_reading_the_dsn_exposes_it_as_a_module_attribute():
    offenders, scanned = [], []
    for f in sorted((_ROOT / "tests").glob("test_*.py")):
        src = f.read_text()
        if "ENGRAM_TEST_DSN" not in src and "resolve_test_dsn" not in src:
            continue
        if not _imports_a_database_driver(src):
            continue                    # names the DSN, cannot open it — see above
        scanned.append(f.name)
        if not re.search(r"^DSN\s*=", src, re.M):
            offenders.append(f.name)
    # A scan that matches nothing passes for free. Since the modules stopped naming the
    # variable directly (they call `resolve_test_dsn` now), the match term is the thing
    # that can silently go stale — so assert it still finds them.
    assert len(scanned) >= 5, f"the scan matched only {scanned} — it has stopped seeing the suites"
    assert "test_postgres_integration.py" in scanned, "the destructive suite fell out of the scan"
    assert not offenders, (
        f"{offenders} read ENGRAM_TEST_DSN but expose no module-level `DSN`, so "
        f"pytest_collection_modifyitems in conftest.py cannot see them and would let a "
        f"DROP TABLE run against a live database."
    )


# ── the disposable database is the DEFAULT ───────────────────────────────────────────────
#
# Owner, 2026-08-26: "Já temos um test só para os testes de integração, isso deveria ser
# padrão." The guard turned the 2026-08-04 mistake into a refusal; this turns it into
# something nobody has to remember. What makes it safe is not a check but a construction:
# the database name is never carried in from anywhere, it is written.

def test_the_default_is_always_the_disposable_database():
    # the very DSN that caused the outage, handed in as the ambient one
    got = default_test_dsn({"COGNO_PG_DSN": "postgresql://postgres:pw@localhost:55435/cogno"})
    assert got == "postgresql://postgres:pw@localhost:55435/engram_test"
    assert names_a_test_database(got)


def test_the_default_keeps_the_server_and_credentials_it_was_given():
    # host, port, user and password ride across — only the database is replaced. Otherwise
    # "the default" would mean "a server nobody is running", i.e. a permanent skip.
    got = default_test_dsn({"COGNO_PG_DSN": "postgresql://u:p@localhost:6000/cogno?sslmode=require"})
    assert got.startswith("postgresql://u:p@localhost:6000/engram_test")


def test_no_ambient_dsn_falls_back_to_libqp_defaults_which_is_what_ci_serves():
    assert default_test_dsn({}) == "postgresql://postgres:postgres@localhost:5432/engram_test"
    assert default_test_dsn({"PGHOST": "db", "PGPORT": "6543", "PGUSER": "u", "PGPASSWORD": "s"}) \
        == "postgresql://u:s@db:6543/engram_test"


def test_a_REMOTE_ambient_dsn_is_not_adopted():
    """`engram_test` on someone's managed instance is not ours to create, let alone DROP."""
    got = default_test_dsn({"COGNO_PG_DSN": "postgresql://u:p@db.prod.example.com:5432/cogno"})
    assert "prod.example.com" not in got
    assert got == "postgresql://postgres:postgres@localhost:5432/engram_test"


def test_every_default_names_a_test_database_whatever_the_environment_says():
    for env in ({}, {"COGNO_PG_DSN": _LIVE_DSN}, {"COGNO_PG_DSN": "postgresql:///cogno"},
                {"PGHOST": "h", "COGNO_PG_DSN": "postgresql://a:b@127.0.0.1/postgres"},
                {"COGNO_PG_DSN": "postgresql://a:b@localhost/x?dbname=cogno"},
                {"COGNO_PG_DSN": "postgresql://a:b@localhost/x?host=db.example.com"},
                {"COGNO_PG_DSN": "host=localhost dbname=cogno"},
                {"PGDATABASE": "cogno"}):
        assert names_a_test_database(default_test_dsn(env), env), env


@pytest.mark.parametrize("env", [
    {"PGHOST": "db.example.com"}, {"PGHOSTADDR": "192.0.2.7"}, {"PGSERVICE": "main"}],
    ids=lambda env: next(iter(env)))
def test_a_default_that_is_not_certainly_ours_is_a_skip_and_is_never_probed(env, monkeypatch):
    # Nobody named a database, so there is nothing to refuse out loud, and nothing to connect to.
    monkeypatch.setattr(conftest, "_server_is_listening", lambda dsn: pytest.fail("it was probed"))
    assert resolve_test_dsn(env) == ""


def test_the_default_is_on_the_list_and_the_list_is_the_two_databases_ci_creates():
    # `_TEST_DATABASE` and the allow-list are two halves of one rule; if the constant were ever
    # renamed alone, the default would build a DSN its own guard refuses.
    assert _TEST_DATABASE in _ALLOWED_DATABASES == {"engram_test", "engram_ctest"}
    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert set(re.findall(r"localhost:5432/(\w+)", workflow)) == _ALLOWED_DATABASES


def test_the_default_is_a_skip_when_somebody_uses_the_disposable_database(monkeypatch):
    monkeypatch.setattr(conftest, "_server_is_listening", lambda dsn: pytest.fail("it was probed"))
    assert resolve_test_dsn({"COGNO_PG_DSN": _SAFE}) == ""


def test_an_explicit_dsn_still_wins_including_a_dangerous_one():
    # It must NOT be quietly corrected: the collection guard has to see it and say the name
    # out loud, or the person keeps a live DSN in their shell and never learns.
    assert resolve_test_dsn({"ENGRAM_TEST_DSN": _LIVE_DSN}) == _LIVE_DSN


def test_nothing_listening_means_skip_exactly_as_before():
    # port 1 answers nowhere; the modules' own `skipif(not DSN)` then does what it always did
    assert resolve_test_dsn({"COGNO_PG_DSN": "postgresql://u:p@127.0.0.1:1/cogno"}) == ""
