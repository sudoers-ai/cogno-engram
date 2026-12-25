"""``schema_probe``: a stale schema is impossible to miss, a blip is not taken for one, the bound is
hard, and no connection string reaches a log line or an error message.

No test here touches a database: the stale schema is BUILT with a double. What only a database proves
is in ``test_schema_probe_postgres.py``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from types import SimpleNamespace

import pytest

from cogno_engram import AUDIENCE_STAFF, InMemoryGraph, InMemoryStore, audience_for, ports
from cogno_engram import schema_probe
from cogno_engram.schema_probe import (
    PROBE_LABEL, PROBE_SCOPE, PUBLIC_REASONS, REPROBE_INTERVAL_S, REPROBE_MAX_INTERVAL_S,
    SCHEMA_STATES, ProbeVerdict, StaleSchemaError, enforce_store_schema, graph_reads,
    probe_documents_schema, probe_graph_schema, probe_store_schema, refresh_documents_schema,
    refresh_graph_schema, report_documents_schema, report_graph_schema, report_store_schema,
    stale_schema_message, store_reads, wants_reprobe)

SECRET = "hunter2"
TAIL = "ter2"
WITH_AT = f"hun@{TAIL}"          # a password may hold the character that ends it
DSN = f"postgresql://app:{SECRET}@db.example.com:5432/engram"
COMMAND = 'python -m yourapp.migrate "$APP_DSN"'
REPORTS = {"graph": report_graph_schema, "documents": report_documents_schema,
           "store": report_store_schema}


def _hide(text: str) -> str:
    """A caller's redaction: it knows its own secret's shape."""
    return text.replace(SECRET, "***")


class _Reads:
    """The query side of a store or a graph. Records what was asked; a write blows up."""

    def __init__(self, *, hang="", swallow_cancel=False, **exc) -> None:
        self._exc, self._hang, self._swallow = exc, hang, swallow_cancel
        self.asked: "list[str]" = []
        self.kwargs: "list[dict]" = []
        self.scopes: "set[str]" = set()
        self.cancelled: "list[str]" = []

    def __getattr__(self, name):
        if not name.startswith(("walk", "count_", "find_", "recent_", "load_")):
            raise AttributeError(name)

        async def call(scope, *args, **kwargs):
            self.asked.append(name)
            self.scopes.add(scope)
            self.kwargs.append({**kwargs, "args": args})
            if self._hang == name:
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    self.cancelled.append(name)
                    if self._swallow:               # a driver that cancels, then waits for a server
                        await asyncio.sleep(3600)
                    raise
            if name in self._exc:
                raise self._exc[name]
            return []
        return call


# ── what is read ─────────────────────────────────────────────────────────────────────────

async def test_a_healthy_graph_is_ok_and_its_reads_really_ran():
    graph = _Reads()
    assert (await probe_graph_schema(graph)).status == "ok"
    assert graph.asked == ["walk", "count_nodes", "find_node"]
    graph = _Reads()
    assert (await probe_graph_schema(graph, embedding_dim=4)).status == "ok"
    assert graph.asked == ["walk", "count_nodes", "find_node", "find_nodes_by_embedding"]
    assert graph.kwargs[-1]["args"] == ([0.0] * 4,)
    assert graph.scopes == {PROBE_SCOPE}


async def test_a_healthy_store_is_ok_and_the_widest_branch_is_the_one_read():
    """Without a query, `load_memories` never names the embedding column."""
    store = _Reads()
    assert (await probe_store_schema(store, embedding_dim=4)).status == "ok"
    assert store.asked == ["recent_turns", "recent_sessions", "load_memories"]
    assert store.kwargs[-1]["query"].embedding == [0.0] * 4
    blind = _Reads()
    assert (await probe_store_schema(blind, embedding_dim=0)).status == "ok"
    assert blind.asked == store.asked, "an unknown width must not drop the read"
    assert blind.kwargs[-1]["query"].embedding is None and blind.kwargs[-1]["query"].text


async def test_the_probe_reads_the_shape_a_contact_reads_never_staff():
    """The visibility predicate short-circuits for staff, so a staff probe never exercises the
    filter. Asserted on what the graph was ASKED, not on the constant."""
    graph = _Reads()
    await probe_graph_schema(graph, embedding_dim=3)
    asked = {kw["audience"] for kw in graph.kwargs}
    assert asked == {audience_for(PROBE_LABEL)} and AUDIENCE_STAFF not in asked


def test_every_read_probed_is_a_read_of_the_port_and_none_is_a_write():
    names = {"graph": [n for n, _ in graph_reads(_Reads(), 4)],
             "store": [n for n, _ in store_reads(_Reads(), 4)]}
    for name in names["graph"]:
        assert inspect.iscoroutinefunction(getattr(ports.KnowledgeGraph, name)), name
    for name in names["store"]:
        assert inspect.iscoroutinefunction(getattr(ports.MemoryStore, name)), name


async def test_the_adapters_in_memory_answer_the_probe():
    assert (await probe_graph_schema(InMemoryGraph(), embedding_dim=2)).status == "ok"
    assert (await probe_store_schema(InMemoryStore(), embedding_dim=2)).status == "ok"


async def test_the_documents_probe_is_the_librarys_own(monkeypatch):
    from cogno_engram import ingest
    seen = []

    async def probe(store, *, embed_model):
        seen.append((store, embed_model))
        if store == "broken":
            raise ValueError("no such column")
    monkeypatch.setattr(ingest, "documents_probe", probe)
    assert (await probe_documents_schema("store", embed_model="m")).status == "ok"
    v = await probe_documents_schema("broken", embed_model="m")
    assert (v.status, v.public) == ("stale", "documents: error")
    assert seen == [("store", "m"), ("broken", "m")]


@pytest.mark.parametrize("probe", [probe_graph_schema, probe_store_schema,
                                   lambda s: probe_documents_schema(s, embed_model="m")])
async def test_nothing_wired_is_absent_which_is_not_a_fault(probe):
    v = await probe(None)
    assert v.status == "absent" and not v.stale


# ── what a failure means ─────────────────────────────────────────────────────────────────

async def _of(exc, **kw) -> ProbeVerdict:
    v = await probe_graph_schema(_Reads(walk=exc), **kw)
    assert v.status in SCHEMA_STATES and v.public.split(": ")[1] in PUBLIC_REASONS
    return v


async def test_a_missing_column_is_stale_and_the_databases_words_stay_out_of_the_public_half():
    errors = pytest.importorskip("psycopg.errors")
    v = await _of(errors.UndefinedColumn("column e.status does not exist\nLINE 20: AND e.status"))
    assert (v.status, v.public) == ("stale", "walk: unmigrated")
    assert v.detail == ("walk: UndefinedColumn: column e.status does not exist LINE 20: AND e.status")


async def test_each_kind_of_failure_has_its_own_word():
    psycopg = pytest.importorskip("psycopg")
    errors = psycopg.errors
    expected = [
        (errors.UndefinedTable("x"), "stale", "unmigrated"),
        (errors.UndefinedFunction("x"), "stale", "unmigrated"),
        (errors.UndefinedObject("x"), "stale", "unmigrated"),
        (errors.InsufficientPrivilege("x"), "stale", "denied"),
        (errors.SyntaxError("x"), "stale", "error"),
        (psycopg.OperationalError("x"), "unverified", "unreachable"),
        (psycopg.InterfaceError("x"), "unverified", "unreachable"),
    ]
    for exc, status, reason in expected:
        v = await _of(exc)
        assert (v.status, v.public) == (status, f"walk: {reason}"), type(exc).__name__


@pytest.mark.parametrize("exc, status, reason", [
    (ConnectionRefusedError("x"), "unverified", "unreachable"),
    (TimeoutError("x"), "unverified", "unreachable"),
    (asyncio.TimeoutError("x"), "unverified", "unreachable"),
    (AttributeError("no such method"), "stale", "unmigrated"),
    (RuntimeError("x"), "stale", "error")])
async def test_a_failure_of_no_database_class_is_told_apart_too(exc, status, reason, monkeypatch):
    v = await _of(exc)
    assert (v.status, v.public) == (status, f"walk: {reason}")
    import sys
    monkeypatch.setitem(sys.modules, "psycopg", None)       # and with no driver installed
    assert (await _of(exc)) == v


async def test_an_adapter_that_lacks_a_read_is_stale():
    class Old:
        async def walk(self, scope, label, *, audience, max_depth=2):
            return []
    v = await probe_graph_schema(Old())
    assert (v.status, v.public) == ("stale", "count_nodes: unmigrated")
    assert "AttributeError" in v.detail


@pytest.mark.parametrize("read", ["count_nodes", "find_node", "find_nodes_by_embedding"])
async def test_the_probe_stops_at_the_first_read_that_fails_and_names_it(read):
    graph = _Reads(**{read: RuntimeError("x")})
    v = await probe_graph_schema(graph, embedding_dim=2)
    assert v.public == f"{read}: error" and graph.asked[-1] == read


# ── no connection string, anywhere ───────────────────────────────────────────────────────

async def test_an_error_raised_before_the_server_answered_is_named_by_its_class():
    quoting = RuntimeError(f"cannot connect to {DSN}")
    assert (await _of(quoting)).detail == "walk: RuntimeError"


REDACTIONS = {"none": None, "whole": _hide, "identity": lambda text: text,
              # The usual pattern: it ends at the FIRST `@`, and a password may hold one.
              "first-at": lambda text: re.sub(r"://([^:@/]*):[^@]*@", r"://\1:***@", text),
              # It takes out what a connection string is recognised by, and leaves the password.
              "shape": lambda text: re.sub(r"\w*:?//|PASSWORD =", "", text)}


def _server(words: str) -> Exception:
    """An error the server wrote: it carries a SQLSTATE."""
    return type("UndefinedColumn", (Exception,), {"sqlstate": "42703"})(words)


@pytest.mark.parametrize("redact", sorted(REDACTIONS))
@pytest.mark.parametrize("words", [
    f"no route\nto {DSN}",
    f"no route to postgresql://app:{WITH_AT}@db.example.com:5432/engram",
    f"failed to resolve host '{TAIL}@db.example.com'",          # the end of `hun@ter2`, on its own
    'invalid integer value "hunter2" for connection option "port"',
    "host=db.example.com password=hunter2"])
async def test_an_error_of_this_side_is_its_class_whatever_the_redaction(words, redact, caplog):
    v = await _of(ConnectionError(words), redact=REDACTIONS[redact])
    assert (v.public, v.detail) == ("walk: unreachable", "walk: ConnectionError")
    with caplog.at_level(logging.DEBUG):
        report_graph_schema(v)
    assert "reason=walk: ConnectionError —" in caplog.text and TAIL not in caplog.text


@pytest.mark.parametrize("redact", sorted(REDACTIONS))
@pytest.mark.parametrize("words", [
    f"could not reach {DSN}", f"could not reach postgresql://app:{WITH_AT}@db.example.com/engram",
    f"could not reach postgresql//app:{SECRET}@db.example.com/engram",
    "could not reach host=db.example.com PASSWORD = hunter2"])
async def test_a_server_that_repeats_a_connection_string_is_its_class_and_state(words, redact):
    v = await _of(_server(words), redact=REDACTIONS[redact])
    assert v.detail == "walk: UndefinedColumn (42703)"


async def test_the_servers_words_go_through_the_callers_redaction():
    words = f"column {SECRET}\ndoes not exist"
    assert (await _of(_server(words))).detail == f"walk: UndefinedColumn: column {SECRET} does not exist"
    assert (await _of(_server(words), redact=_hide)).detail == \
        "walk: UndefinedColumn: column *** does not exist"
    assert (await _of(_server("fine"), redact=lambda text: DSN)).detail == "walk: UndefinedColumn (42703)"


async def test_a_redaction_that_fails_writes_nothing():
    def broken(text):
        raise ValueError(text)
    assert (await _of(_server(SECRET), redact=broken)).detail == "walk: UndefinedColumn (42703)"


@pytest.mark.parametrize("state", [DSN, "", None, 42703, "4270"])
async def test_what_is_not_a_sqlstate_is_neither_trusted_nor_written(state):
    exc = type("Wrapped", (Exception,), {"sqlstate": state})(SECRET)
    assert (await _of(exc)).detail == "walk: Wrapped"


@pytest.mark.parametrize("dsn", [f"postgresql//app:{SECRET}@db.example.com/engram",     # the colon is missing
                                 f"postgresql://app:{SECRET} !@db.example.com/engram"])
async def test_the_real_driver_quoting_a_connection_string_it_cannot_parse_is_not_repeated(dsn, caplog):
    """The driver's own message carries the password, in a shape no redaction expects. No network:
    it refuses the string before it opens anything."""
    psycopg = pytest.importorskip("psycopg")
    from cogno_engram.adapters.postgres import PostgresStore
    with pytest.raises(psycopg.ProgrammingError, match=SECRET):          # the control: it does quote it
        await PostgresStore(dsn=dsn).recent_turns("a/b", limit=1)
    v = await probe_store_schema(PostgresStore(dsn=dsn), redact=lambda text: text)
    assert (v.status, v.detail) == ("stale", "recent_turns: ProgrammingError")
    with caplog.at_level(logging.DEBUG):
        report_store_schema(v)
        enforce_store_schema(v, dsn=dsn, skip=True)
        with pytest.raises(StaleSchemaError) as refused:
            enforce_store_schema(v, dsn=dsn)
    assert SECRET not in caplog.text + str(refused.value)


def test_the_dsn_is_written_only_through_the_callers_function():
    v = ProbeVerdict("stale", public="recent_turns: unmigrated")
    assert "database: postgresql://app:***@db.example.com:5432/engram" in \
        stale_schema_message(v, dsn=DSN, redact_dsn=_hide)

    def broken(text):
        raise ValueError(text)
    for redact in (None, broken, lambda text: ""):
        message = stale_schema_message(v, dsn=DSN, redact_dsn=redact)
        assert "database: (not shown)" in message
        assert SECRET not in message and "example.com" not in message
    assert "database: (not given)" in stale_schema_message(v, redact_dsn=_hide)


@pytest.mark.parametrize("dsn", [f"postgresql://app:{WITH_AT}@db.example.com/engram", DSN])
def test_a_password_the_callers_function_left_in_part_is_not_written(dsn):
    v = ProbeVerdict("stale", public="recent_turns: unmigrated")
    assert "database: (not shown)" in stale_schema_message(v, dsn=dsn, redact_dsn=lambda text: text)
    partly = stale_schema_message(v, dsn=dsn, redact_dsn=REDACTIONS["first-at"])
    assert TAIL not in partly
    assert ("database: postgresql://app:***@db.example.com:5432/engram" in partly) is (dsn == DSN)
    same = "postgresql://postgres:postgres@localhost/engram"
    assert "database: postgresql://postgres:***@localhost/engram" in \
        stale_schema_message(v, dsn=same, redact_dsn=REDACTIONS["first-at"])


# ── the bound ────────────────────────────────────────────────────────────────────────────

async def test_a_read_that_hangs_is_unverified_and_the_bound_does_not_wait_for_the_driver():
    """The double swallows the first cancellation and keeps waiting, as a driver does for a server
    that never acknowledges it. The probe must still return on time."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    v = await probe_graph_schema(_Reads(hang="walk", swallow_cancel=True), timeout=0.05)
    assert (v.status, v.public) == ("unverified", "probe: timeout")
    assert v.detail == "the graph did not answer within 0s"
    assert loop.time() - started < 1.0


async def test_the_deadline_covers_all_the_reads_and_not_each():
    class Slow(_Reads):
        async def walk(self, *args, **kwargs):
            await asyncio.sleep(0.04)
        count_nodes = find_node = walk
    assert (await probe_graph_schema(Slow(), timeout=0.06)).status == "unverified"


async def test_a_caller_that_is_cancelled_cancels_the_read_it_started():
    graph = _Reads(hang="walk")
    probe = asyncio.ensure_future(probe_graph_schema(graph, timeout=5.0))
    await asyncio.sleep(0.01)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    await asyncio.sleep(0.01)
    assert graph.cancelled == ["walk"]


# ── asking again ─────────────────────────────────────────────────────────────────────────

def _state(verdict, fresh=ProbeVerdict("ok"), key="graph_schema"):
    state = SimpleNamespace(fresh=fresh, asked=0)

    async def reprobe():
        state.asked += 1
        await asyncio.sleep(0)
        return state.fresh
    for name, value in ((key, verdict), (f"{key}_probed_at", 0.0),
                        (f"{key}_reprobe_interval", REPROBE_INTERVAL_S),
                        (f"{key}_lock", asyncio.Lock()), (f"{key}_reprobe", reprobe)):
        setattr(state, name, value)
    return state


def test_only_a_bad_verdict_is_worth_asking_again_and_only_after_the_interval():
    late = REPROBE_INTERVAL_S + 1
    for status in SCHEMA_STATES:
        assert wants_reprobe(ProbeVerdict(status), probed_at=0, now=late) is (
            status in ("stale", "unverified"))
        assert not wants_reprobe(ProbeVerdict(status), probed_at=0, now=REPROBE_INTERVAL_S - 1)
    assert not wants_reprobe(None, probed_at=0, now=late)


async def test_a_blip_at_start_does_not_stay_for_the_life_of_the_process(caplog):
    state = _state(ProbeVerdict("unverified", public="probe: timeout"))
    with caplog.at_level(logging.INFO, logger="cogno_engram.schema_probe"):
        assert (await refresh_graph_schema(state, now=REPROBE_INTERVAL_S + 1)).status == "ok"
    assert state.graph_schema.status == "ok" and state.asked == 1
    assert "stage=health event=graph_schema_ok previous=unverified" in caplog.text
    await refresh_graph_schema(state, now=10 * REPROBE_INTERVAL_S)
    assert state.asked == 1, "`ok` is never asked again"


async def test_the_documents_are_asked_again_under_their_own_key():
    told = []
    state = _state(ProbeVerdict("stale", public="documents: unmigrated"), key="documents_schema")
    fresh = await refresh_documents_schema(
        state, now=REPROBE_INTERVAL_S + 1, report=lambda v, **kw: told.append((v.status, kw)))
    assert fresh.status == "ok" and state.documents_schema is fresh
    assert told == [("ok", {"stage": "health", "previous": "stale"})]


async def test_callers_that_arrive_together_share_one_probe_and_an_unchanged_answer_says_nothing(caplog):
    still = ProbeVerdict("unverified", public="probe: timeout")
    state = _state(still, fresh=still)
    assert (await refresh_graph_schema(state, now=1.0)) is still and state.asked == 0
    due = REPROBE_INTERVAL_S + 1
    with caplog.at_level(logging.INFO):
        await asyncio.gather(*(refresh_graph_schema(state, now=due) for _ in range(3)))
    assert state.asked == 1 and state.graph_schema_probed_at == due
    assert "schema_unverified" not in caplog.text


async def test_a_caller_that_waited_for_a_slow_probe_takes_its_answer_and_does_not_ask_again():
    state = _state(ProbeVerdict("stale", public="walk: unmigrated"))
    due = REPROBE_INTERVAL_S + 1
    first, second = await asyncio.gather(refresh_graph_schema(state, now=due),
                                         refresh_graph_schema(state, now=2 * due))
    assert first is second and first.status == "ok" and state.asked == 1


async def test_a_server_that_stays_silent_is_asked_less_and_less_and_recovery_starts_over():
    still = ProbeVerdict("unverified", public="probe: timeout")
    state = _state(still, fresh=still)
    now = REPROBE_INTERVAL_S + 1
    await refresh_graph_schema(state, now=now)
    assert (state.asked, state.graph_schema_reprobe_interval) == (1, 2 * REPROBE_INTERVAL_S)
    await refresh_graph_schema(state, now=now + REPROBE_INTERVAL_S + 1)
    assert state.asked == 1, "the second ask waits for the doubled interval"
    for _ in range(10):
        now += state.graph_schema_reprobe_interval + 1
        await refresh_graph_schema(state, now=now)
    assert state.graph_schema_reprobe_interval == REPROBE_MAX_INTERVAL_S
    state.fresh = ProbeVerdict("ok")
    assert (await refresh_graph_schema(state, now=now + REPROBE_MAX_INTERVAL_S + 1)).status == "ok"
    assert state.graph_schema_reprobe_interval == REPROBE_INTERVAL_S


async def test_a_state_nobody_armed_keeps_its_first_answer():
    v = ProbeVerdict("stale", public="walk: unmigrated")
    assert (await refresh_graph_schema(SimpleNamespace(graph_schema=v))) is v
    assert (await refresh_graph_schema(SimpleNamespace())) is None


# ── saying it, and refusing ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("what", sorted(REPORTS))
def test_each_state_is_said_at_the_level_it_deserves(what, caplog):
    levels = {"ok": "INFO", "absent": "INFO", "unverified": "WARNING", "stale": "ERROR"}
    assert set(levels) == set(SCHEMA_STATES)
    for status, level in levels.items():
        caplog.clear()
        with caplog.at_level(logging.INFO):
            REPORTS[what](ProbeVerdict(status, public="p", detail="the words"), previous="stale",
                          note="Run it.")
        [record] = caplog.records
        said = record.getMessage()
        assert record.levelname == level
        assert said.startswith(f"stage=boot event={what}_schema_{status} previous=stale")
        assert ("reason=the words" in said) is (said.endswith("Run it.")) is (level != "INFO")


def test_only_stale_refuses():
    for status in ("ok", "absent", "unverified"):
        enforce_store_schema(ProbeVerdict(status, public="probe: timeout"), dsn=DSN)
    with pytest.raises(StaleSchemaError) as refused:
        enforce_store_schema(ProbeVerdict("stale", public="recent_turns: unmigrated"), dsn=DSN,
                             redact_dsn=_hide, migrate_command=COMMAND, skip_switch="APP_SKIP_CHECK")
    message = str(refused.value)
    assert message.splitlines()[0] == ("REFUSING TO START: this database cannot answer a read that "
                                       "every turn makes (recent_turns: unmigrated).")
    assert f"run:      {COMMAND}" in message and "set APP_SKIP_CHECK=1." in message
    assert SECRET not in message


def test_the_next_step_is_the_one_the_reason_asks_for():
    def why(reason):
        return stale_schema_message(ProbeVerdict("stale", public=reason and f"recent_turns: {reason}"),
                                    migrate_command=COMMAND)
    assert "running it is the fix" in why("unmigrated")
    assert "PRIVILEGE" in why("denied") and "will not fix it" in why("denied")
    assert "ERROR line" in why("error") and "(unknown read)" in why("")
    assert all(COMMAND in why(reason) for reason in ("unmigrated", "denied", "error", ""))


def test_the_message_has_a_neutral_default_for_the_command_and_offers_no_switch_it_was_not_given():
    message = stale_schema_message(ProbeVerdict("stale", public="recent_turns: unmigrated"))
    assert "run:      the schema migration (ensure_schema)" in message
    assert "To start regardless" not in message


def test_the_way_out_starts_the_process_and_leaves_a_trail(caplog):
    v = ProbeVerdict("stale", public="recent_turns: unmigrated")
    with caplog.at_level(logging.WARNING):
        enforce_store_schema(v, dsn=DSN, skip=True, migrate_command=COMMAND, skip_switch="APP_SKIP_CHECK")
        enforce_store_schema(v, dsn=DSN, skip=True)
    first, second = [r.getMessage() for r in caplog.records]
    assert first.startswith("event=schema_check_skipped APP_SKIP_CHECK=set "
                            "reason=recent_turns: unmigrated") and COMMAND in first
    assert second.startswith("event=schema_check_skipped skip=set")
    assert SECRET not in caplog.text


@pytest.mark.parametrize("skip", ["0", "false", "", "1", 1, None, object()],
                         ids=["text-0", "text-false", "empty", "text-1", "int-1", "none", "bare-object"])
def test_only_the_literal_true_starts_on_a_stale_store(skip, caplog):
    with pytest.raises(StaleSchemaError):
        enforce_store_schema(ProbeVerdict("stale", public="recent_turns: unmigrated"), skip=skip)
    assert "schema_check_skipped" not in caplog.text


def test_the_public_names_are_the_ones_the_module_declares():
    assert all(hasattr(schema_probe, n) for n in schema_probe.__all__)
