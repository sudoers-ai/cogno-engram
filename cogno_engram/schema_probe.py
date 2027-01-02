"""cogno_engram.schema_probe — can this database answer the reads a conversation makes?

A library that begins to read a column needs a migration, and nothing forces it to have run. The
reply path usually survives a graph that fails, which is right for the person waiting and dangerous
for the operator: the graph is simply absent, in silence, for as long as nobody looks. This module
asks once, when a process starts, and again while the answer is bad.

**It EXERCISES, it does not enumerate.** A list of "the columns this code needs" would copy a
requirement that lives in the adapters and moves with them. The probe runs the reads themselves
against a scope that holds nothing: a healthy schema answers empty, a stale one raises exactly what a
real read would. The one thing written down is the set of METHODS (:func:`graph_reads`,
:func:`store_reads`), public so a caller can hold it against the reads it makes. It only READS: a
start-up check that wrote rows would be worse than the fault it looks for. So it says nothing of a
column that only a write names, of a changed type or of a constraint an empty scope never touches.

**Four verdicts** (:data:`SCHEMA_STATES`), because they need different reactions. ``stale``: the
database answered and refused a read; a migration is the usual fix. ``unverified``: nothing is known,
it did not answer in time or could not be reached; pointing somebody at a migration would send them
the wrong way. ``absent``: nothing is wired, a choice and not a fault. ``ok``.

**Two audiences, two texts.** ``public`` is a closed vocabulary (:data:`PUBLIC_REASONS`) plus the
name of the read, fit for a health endpoint nobody has to log in to. ``detail`` is for the operator's
log and may hold the database's own words. **It never holds a connection string.** An error that
carries a SQLSTATE was written by the SERVER, about this library's own statements over an empty scope,
and is quoted, through the caller's ``redact`` when there is one. An error without one was raised on
this side, where a driver quotes whatever part of the connection string it could not use, so it is
reported by its class. And a text that looks like a connection string is not quoted whoever wrote it,
and whatever ``redact`` made of it: the class and the SQLSTATE stand in its place.

**The bound is HARD.** ``asyncio.wait_for`` alone is not one: a driver may catch the cancellation and
then wait, without a limit, for a server that never answers. So the probe runs in a task of its own,
has ONE deadline for all its reads, and on expiry it is cancelled and LEFT to unwind. The price is
said here so nobody reads the cancel as a clean-up: in exactly that case one connection may stay open
on the server, per abandoned probe. That is why the re-ask backs off.

**A verdict that is not ``ok`` is asked again** (:func:`refresh_schema`), because one answer at start
is one blip's worth of evidence: after :data:`REPROBE_INTERVAL_S`, doubling while it stays bad up to
:data:`REPROBE_MAX_INTERVAL_S`. A migration run live clears ``stale`` without a restart. ``ok`` is
never asked again.

**Refusing to start is the caller's to choose**, and :func:`enforce_store_schema` is the refusal for
the store: turns are saved and read on every message, so a stale store is not a degraded service, it
is every turn failing. Only ``stale`` refuses. Refusing on ``unverified`` would take a healthy
deployment down over a blip. This module never migrates: several workers starting together would run
the statements together, and the unique index of the graph is designed to fail when a person must
decide which nodes to merge.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from cogno_engram.types import RetrievalQuery, audience_for

logger = logging.getLogger("cogno_engram.schema_probe")

__all__ = [
    "ProbeVerdict", "SCHEMA_STATES", "PUBLIC_REASONS", "PROBE_SCOPE", "PROBE_LABEL",
    "DEFAULT_TIMEOUT_S", "REPROBE_INTERVAL_S", "REPROBE_MAX_INTERVAL_S", "REPROBE_TIMEOUT_S",
    "graph_reads", "store_reads",
    "probe_graph_schema", "probe_store_schema", "probe_documents_schema",
    "probe_cards_schema", "refresh_cards_schema", "report_cards_schema",
    "wants_reprobe", "refresh_schema", "refresh_graph_schema", "refresh_documents_schema",
    "report_graph_schema", "report_store_schema", "report_documents_schema",
    "StaleSchemaError", "stale_schema_message", "enforce_store_schema",
]

#: Takes the secret out of a text: a connection string, or what the server wrote.
Redact = Callable[[str], str]

#: One read of a probe: its name, and the call.
Read = tuple[str, Callable[[], Awaitable[Any]]]

#: A scope no caller owns. Nothing is written, so the reads come back empty.
PROBE_SCOPE = "__schema_probe__/__boot__"
PROBE_LABEL = "__no_such_node__"

# The probe reads with a CONTACT-shaped audience, never `AUDIENCE_STAFF`. A missing `audience` column
# raises either way, because every column reference is resolved before anything runs. What staff hides
# is the rest: the visibility predicate short-circuits for it, so a staff probe would never exercise
# the filter a contact's read goes through.
_PROBE_AUDIENCE = audience_for(PROBE_LABEL)

#: One deadline for the WHOLE probe, all reads together.
DEFAULT_TIMEOUT_S = 6.0

#: The re-ask: the first interval, the cap it doubles up to, and its own shorter deadline. 45 s is
#: deliberately out of phase with the usual 30 s of a container's health check: aligned periods make
#: EVERY poll pay for a probe.
REPROBE_INTERVAL_S = 45.0
REPROBE_MAX_INTERVAL_S = 600.0
REPROBE_TIMEOUT_S = 2.0

#: The closed vocabulary of a verdict's ``status``.
SCHEMA_STATES = ("ok", "stale", "unverified", "absent")

#: The closed vocabulary of the reason in ``ProbeVerdict.public`` (``"<read>: <reason>"``).
PUBLIC_REASONS = ("unmigrated", "unreachable", "denied", "timeout", "error")


@dataclass(frozen=True)
class ProbeVerdict:
    status: str
    public: str = ""      #: what anybody may read: ``"<read>: <PUBLIC_REASON>"``
    detail: str = ""      #: what the operator's log says, one line, never a connection string

    @property
    def stale(self) -> bool:
        return self.status == "stale"


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _classify(exc: BaseException) -> "tuple[str, str]":
    """``(status, public reason)`` for a read that raised. The driver is imported here: a caller with
    the in-memory adapters does not need it installed."""
    try:
        import psycopg
        from psycopg import errors as pgerr
    except Exception:  # noqa: BLE001 — no driver, no database classes to tell apart
        pass
    else:
        if isinstance(exc, (pgerr.UndefinedColumn, pgerr.UndefinedTable,
                            pgerr.UndefinedFunction, pgerr.UndefinedObject)):
            return "stale", "unmigrated"
        if isinstance(exc, pgerr.InsufficientPrivilege):
            return "stale", "denied"
        if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
            return "unverified", "unreachable"       # the database, not the schema
        if isinstance(exc, psycopg.DatabaseError):
            return "stale", "error"
    if isinstance(exc, (ConnectionError, OSError, asyncio.TimeoutError, TimeoutError)):
        return "unverified", "unreachable"
    if isinstance(exc, AttributeError):
        return "stale", "unmigrated"        # the installed adapter lacks a read the caller makes
    return "stale", "error"


_SQLSTATE = re.compile(r"[0-9A-Z]{5}\Z")

# What a connection string looks like inside a sentence: a scheme, a host after a password, or the
# ``key=value`` form.
_CONNECTION_STRING = re.compile(r"://|//\S*@|\bpass(?:word|wd)\s*=", re.IGNORECASE)


def _detail(read: str, exc: BaseException, redact: "Optional[Redact]") -> str:
    """One line for the operator, with no connection string in it (see the module docstring)."""
    kind = type(exc).__name__
    state = getattr(exc, "sqlstate", None)
    if not isinstance(state, str) or not _SQLSTATE.match(state):
        # Nobody but this side wrote it, and no redaction knows every shape of a PART of a connection
        # string: a host with the end of a password before it, a port that is a piece of one.
        return f"{read}: {kind}"
    try:
        words = str(exc)
        shown = words if redact is None else str(redact(words))
    except Exception:  # noqa: BLE001 — a text that could not be redacted is not written
        return f"{read}: {kind} ({state})"
    if _CONNECTION_STRING.search(words) or _CONNECTION_STRING.search(shown):
        return f"{read}: {kind} ({state})"
    return _one_line(f"{read}: {kind}: {shown}")


async def _run(reads: "list[Read]", redact: "Optional[Redact]") -> ProbeVerdict:
    for name, call in reads:
        try:
            await call()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — any failure here is the answer
            status, reason = _classify(exc)
            return ProbeVerdict(status, public=f"{name}: {reason}", detail=_detail(name, exc, redact))
    return ProbeVerdict("ok")


async def _bounded(coro: Any, *, timeout: float, subject: str) -> ProbeVerdict:
    """Run a probe under ONE hard deadline, and abandon it on expiry (see the module docstring)."""
    task = asyncio.ensure_future(coro)
    try:
        done, _pending = await asyncio.wait({task}, timeout=timeout)
    finally:
        # The deadline hit OR the caller itself was cancelled: cancel the read and DO NOT await the
        # unwind. `asyncio.wait` does not cancel what it waits on when the waiter is cancelled, so
        # without this the read, and the connection it holds, would outlive whoever asked.
        if not task.done():
            task.cancel()
    if task in done:
        return task.result()
    return ProbeVerdict("unverified", public="probe: timeout",
                        detail=f"{subject} did not answer within {timeout:.0f}s")


# ── the graph ────────────────────────────────────────────────────────────────────────────────

def graph_reads(kg: Any, embedding_dim: Optional[int] = None) -> "list[Read]":
    """The graph reads a probe makes, as ``(name, call)``, in order.

    ``count_nodes`` reads less than ``walk`` does and adds nothing about the columns; it is here for
    the OTHER failure, an installed adapter that does not have the method. The vector read earns its
    place by its COLUMN and is made only when the width is known. It does not vouch for the width: an
    empty scope never evaluates the distance."""
    reads: "list[Read]" = [
        ("walk", lambda: kg.walk(PROBE_SCOPE, PROBE_LABEL, audience=_PROBE_AUDIENCE, max_depth=1)),
        ("count_nodes", lambda: kg.count_nodes(PROBE_SCOPE, audience=_PROBE_AUDIENCE,
                                               label=PROBE_LABEL)),
        ("find_node", lambda: kg.find_node(PROBE_SCOPE, PROBE_LABEL, audience=_PROBE_AUDIENCE)),
    ]
    if embedding_dim:
        zero = [0.0] * int(embedding_dim)
        reads.append(("find_nodes_by_embedding",
                      lambda: kg.find_nodes_by_embedding(PROBE_SCOPE, zero, audience=_PROBE_AUDIENCE,
                                                         limit=1)))
    return reads


async def probe_graph_schema(kg: Optional[Any], *, timeout: float = DEFAULT_TIMEOUT_S,
                             embedding_dim: Optional[int] = None,
                             redact: "Optional[Redact]" = None) -> ProbeVerdict:
    """Exercise the graph's reads against an empty scope, under ONE hard deadline.

    Pass the CONFIGURED ``embedding_dim`` when the embedder did not answer: leaving the vector read
    out on that blip switches off the only read that touches ``knowledge_nodes.embedding``."""
    if kg is None:
        return ProbeVerdict("absent")
    return await _bounded(_run(graph_reads(kg, embedding_dim), redact), timeout=timeout,
                          subject="the graph")


# ── the documents ────────────────────────────────────────────────────────────────────────────

async def probe_documents_schema(store: Optional[Any], *, embed_model: str,
                                 timeout: float = DEFAULT_TIMEOUT_S,
                                 redact: "Optional[Redact]" = None) -> ProbeVerdict:
    """Exercise the document store's reads (:func:`cogno_engram.ingest.documents_probe`) against an
    owner that holds nothing, under ONE hard deadline."""
    if store is None:
        return ProbeVerdict("absent")
    from cogno_engram.ingest import documents_probe
    reads: "list[Read]" = [("documents", lambda: documents_probe(store, embed_model=embed_model))]
    return await _bounded(_run(reads, redact), timeout=timeout, subject="the document store")


async def probe_cards_schema(store: Optional[Any], *, timeout: float = DEFAULT_TIMEOUT_S,
                             redact: "Optional[Redact]" = None) -> ProbeVerdict:
    """Exercise the card store's reads (:func:`cogno_engram.cards.cards_probe`), under ONE hard deadline."""
    if store is None:
        return ProbeVerdict("absent")
    from cogno_engram.cards import cards_probe
    return await _bounded(_run([("cards", lambda: cards_probe(store))], redact), timeout=timeout,
                          subject="the card store")


# ── the store ────────────────────────────────────────────────────────────────────────────────

def store_reads(store: Any, embedding_dim: Optional[int] = None) -> "list[Read]":
    """The store reads a probe makes, as ``(name, call)``, in order. Reads ONLY.

    ``load_memories`` is given a zero vector when the width is known, because the branch that fuses
    vector and words is the one that names the most columns. Without a width it stays the word
    branch: a real read, not a skipped one."""
    query = (RetrievalQuery(text=PROBE_LABEL, embedding=[0.0] * int(embedding_dim))
             if embedding_dim else RetrievalQuery(text=PROBE_LABEL))
    return [
        ("recent_turns", lambda: store.recent_turns(PROBE_SCOPE, limit=1)),
        ("recent_sessions", lambda: store.recent_sessions(PROBE_SCOPE, limit=1)),
        ("load_memories", lambda: store.load_memories(PROBE_SCOPE, query=query, limit=1)),
    ]


async def probe_store_schema(store: Optional[Any], *, timeout: float = DEFAULT_TIMEOUT_S,
                             embedding_dim: Optional[int] = None,
                             redact: "Optional[Redact]" = None) -> ProbeVerdict:
    """Exercise the store's reads against an empty scope, under ONE hard deadline."""
    if store is None:
        return ProbeVerdict("absent")
    return await _bounded(_run(store_reads(store, embedding_dim), redact), timeout=timeout,
                          subject="the store")


# ── asking again ─────────────────────────────────────────────────────────────────────────────

def wants_reprobe(verdict: Optional[ProbeVerdict], *, probed_at: float, now: float,
                  interval: float = REPROBE_INTERVAL_S) -> bool:
    """Is this verdict worth asking again, now? Only a bad one, and only once per interval."""
    if verdict is None or verdict.status not in ("stale", "unverified"):
        return False
    return (now - probed_at) >= interval


async def refresh_schema(state: Any, *, key: str, report: Any,
                         now: Optional[float] = None) -> Optional[ProbeVerdict]:
    """Re-run the probe that was left on ``state``, when its verdict is bad and its interval passed.

    ``state`` is any object with attributes (a web application's state). ``key`` names the verdict on
    it, and four things sit beside it: ``<key>_probed_at`` (monotonic), ``<key>_reprobe_interval``
    (starts at :data:`REPROBE_INTERVAL_S`), ``<key>_reprobe`` (an async function with no arguments,
    bound to the same store and to :data:`REPROBE_TIMEOUT_S`) and ``<key>_lock``. ``report`` is the
    key's own log line, called only when a re-ask CHANGED the verdict.

    Concurrent callers share ONE probe: the clock advances before the read, so a second caller inside
    the interval gets the standing verdict instead of queueing a connection behind the first."""
    verdict = getattr(state, key, None)
    reprobe = getattr(state, f"{key}_reprobe", None)
    lock = getattr(state, f"{key}_lock", None)
    if reprobe is None or lock is None:
        return verdict                          # a state nobody armed: the first answer stands

    at: float = time.monotonic() if now is None else now

    def _due(v: Optional[ProbeVerdict]) -> bool:
        return wants_reprobe(v, probed_at=float(getattr(state, f"{key}_probed_at", at)),
                             now=at,
                             interval=getattr(state, f"{key}_reprobe_interval",
                                              REPROBE_INTERVAL_S))

    if not _due(verdict):
        return verdict
    async with lock:
        verdict = getattr(state, key, None)
        if not _due(verdict):
            return verdict                      # somebody else just did it
        setattr(state, f"{key}_probed_at", at)
        prior = verdict.status if verdict is not None else None
        fresh = await reprobe()
        if fresh.status in ("stale", "unverified"):
            # Still bad: back off. A silent server would otherwise cost one abandoned connection per
            # interval, for as long as it stays silent.
            current = getattr(state, f"{key}_reprobe_interval", REPROBE_INTERVAL_S)
            setattr(state, f"{key}_reprobe_interval", min(current * 2, REPROBE_MAX_INTERVAL_S))
        else:
            setattr(state, f"{key}_reprobe_interval", REPROBE_INTERVAL_S)
        if fresh.status != prior:
            report(fresh, stage="health", previous=prior)
        setattr(state, key, fresh)
        return fresh


async def refresh_graph_schema(state: Any, *, now: Optional[float] = None,
                               report: Any = None) -> Optional[ProbeVerdict]:
    """:func:`refresh_schema` with the graph's key, ``graph_schema``."""
    return await refresh_schema(state, key="graph_schema", report=report or report_graph_schema,
                                now=now)


async def refresh_documents_schema(state: Any, *, now: Optional[float] = None,
                                   report: Any = None) -> Optional[ProbeVerdict]:
    """:func:`refresh_schema` with the document store's key, ``documents_schema``."""
    return await refresh_schema(state, key="documents_schema",
                                report=report or report_documents_schema, now=now)


async def refresh_cards_schema(state: Any, *, now: Optional[float] = None,
                               report: Any = None) -> Optional[ProbeVerdict]:
    """:func:`refresh_schema` with the card store's key, ``cards_schema``."""
    return await refresh_schema(state, key="cards_schema", report=report or report_cards_schema, now=now)


# ── saying it ────────────────────────────────────────────────────────────────────────────────
#
# Once at start, and once more when a re-ask changes the answer, at the level the state deserves.
# `stale` is an ERROR on purpose: a warning is what each failed read already gives, and "one prompt
# lost some colour" is not "this deployment has no graph until somebody migrates".

def _report(what: str, verdict: ProbeVerdict, *, stage: str, previous: Optional[str], note: str,
            absent: str, unverified: str, stale: str) -> None:
    was = f" previous={previous}" if previous else ""
    tail = f". {note}" if note else ""
    if verdict.status == "ok":
        logger.info("stage=%s event=%s_schema_ok%s", stage, what, was)
    elif verdict.status == "absent":
        logger.info("stage=%s event=%s_schema_absent%s — %s", stage, what, was, absent)
    elif verdict.status == "unverified":
        logger.warning("stage=%s event=%s_schema_unverified%s reason=%s — %s%s", stage, what, was,
                       verdict.detail, unverified, tail)
    else:
        logger.error("stage=%s event=%s_schema_stale%s reason=%s — %s%s", stage, what, was,
                     verdict.detail, stale, tail)


def report_graph_schema(verdict: ProbeVerdict, *, stage: str = "boot",
                        previous: Optional[str] = None, note: str = "") -> None:
    """The graph's line. ``note`` is the caller's own sentence, added to a line that reports a fault
    (where else the state is served, which command to run)."""
    _report("graph", verdict, stage=stage, previous=previous, note=note,
            absent="no graph configured",
            unverified="the graph did not answer or could not be reached; nothing is known about its "
                       "schema",
            stale="the graph cannot answer a read a turn makes; every turn will answer WITHOUT the "
                  "graph until this is fixed (a pending migration is the usual cause)")


def report_documents_schema(verdict: ProbeVerdict, *, stage: str = "boot",
                            previous: Optional[str] = None, note: str = "") -> None:
    """The document store's line. ``note``: see :func:`report_graph_schema`."""
    _report("documents", verdict, stage=stage, previous=previous, note=note,
            absent="no document store wired",
            unverified="the document store did not answer; nothing is known about its schema",
            stale="the document store cannot answer a read; no document is served until this is "
                  "fixed (a pending migration is the usual cause)")


def report_cards_schema(verdict: ProbeVerdict, *, stage: str = "boot", previous: Optional[str] = None,
                        note: str = "") -> None:
    """The card store's line. ``note``: see :func:`report_graph_schema`."""
    _report("cards", verdict, stage=stage, previous=previous, note=note, absent="no card store wired",
            unverified="the card store did not answer; nothing is known about its schema",
            stale="the card store cannot answer a read; no card is given until this is fixed (tables that "
                  "were never created are the usual cause)")


def report_store_schema(verdict: ProbeVerdict, *, stage: str = "boot",
                        previous: Optional[str] = None, note: str = "") -> None:
    """The store's line. ``note``: see :func:`report_graph_schema`."""
    _report("store", verdict, stage=stage, previous=previous, note=note,
            absent="no store configured",
            unverified="the store did not answer or could not be reached; nothing is known about its "
                       "schema, so the boot proceeds",
            stale="the store cannot answer a read EVERY turn makes; serving would fail every turn")


# ── refusing to start ────────────────────────────────────────────────────────────────────────

class StaleSchemaError(RuntimeError):
    """The process refuses to start: the database cannot answer a read every turn makes."""


def _password_left(dsn: str, shown: str) -> bool:
    """Is the password of ``dsn``, or the end of one that holds an ``@``, still in ``shown``? The
    host begins after the LAST ``@``, so a second one in what is shown is a piece of the password. It
    is looked for in its own place, because a password may also be the name of the user."""
    password = dsn.partition("://")[2].rpartition("@")[0].partition(":")[2]
    return bool(password) and (f":{password}@" in shown or shown.count("@") > 1)


def _shown(dsn: str, redact_dsn: "Optional[Redact]") -> str:
    """The DSN as an operator may read it, or a word saying it is not shown. Never the DSN itself."""
    if not dsn:
        return "(not given)"
    if redact_dsn is None:
        return "(not shown)"
    try:
        shown = str(redact_dsn(dsn) or "")
    except Exception:  # noqa: BLE001 — a DSN that could not be redacted is not shown
        return "(not shown)"
    return "(not shown)" if not shown or _password_left(dsn, shown) else shown


def stale_schema_message(verdict: ProbeVerdict, *, dsn: str = "",
                         redact_dsn: "Optional[Redact]" = None,
                         migrate_command: str = "", skip_switch: str = "") -> str:
    """What the operator reads when the process refuses to start. It never carries a password: the
    DSN is written only through ``redact_dsn``, and not at all without that function or when a part
    of the password is still in what it returned.

    The next step is named from the verdict's own reason, because a migration is not the fix of a
    missing privilege. ``migrate_command`` is printed in every case and is not asserted to be the
    fix; write it with a variable in the place of the DSN. ``skip_switch`` is the name of the setting
    that starts the process anyway, when the caller has one."""
    reason = verdict.public.split(": ", 1)[-1] if verdict.public else ""
    if reason == "unmigrated":
        why = ("The installed libraries read a column this database does not have. This is the "
               "pending migration; running it is the fix.")
    elif reason == "denied":
        why = ("The database refused the read on PRIVILEGE, not on shape. A migration will not "
               "fix it: grant the role its rights (and check it is the role you meant).")
    else:
        why = ("The database refused a read a turn makes. The reason is in the ERROR line logged "
               "just above.")
    lines = ["REFUSING TO START: this database cannot answer a read that every turn makes "
             f"({verdict.public or 'unknown read'}).",
             f"  {why}",
             f"  database: {_shown(dsn, redact_dsn)}",
             f"  run:      {migrate_command or 'the schema migration (ensure_schema)'}",
             "  Serving anyway would fail EVERY turn."]
    if skip_switch:
        lines[-1] += f" To start regardless (emergency only), set {skip_switch}=1."
    return "\n".join(lines)


def enforce_store_schema(verdict: ProbeVerdict, *, dsn: str = "", skip: bool = False,
                         redact_dsn: "Optional[Redact]" = None,
                         migrate_command: str = "", skip_switch: str = "") -> None:
    """Refuse to start on a stale store schema: raises :class:`StaleSchemaError`.

    Only ``stale`` refuses, and that discrimination is the whole safety of the gate: ``stale`` means
    the database ANSWERED and refused, ``unverified`` means nothing is known.

    ``skip`` is the operator's way out, and only the literal ``True`` takes it: a setting handed over
    as text, ``"0"`` included, still refuses. It does not suppress the probe or its ERROR line: it turns
    the refusal into a WARNING that names the verdict, so the log of the process that used it says
    so. The other parameters are the ones of :func:`stale_schema_message`."""
    if not verdict.stale:
        return
    if skip is True:
        logger.warning("event=schema_check_skipped %s=set reason=%s — the store schema is STALE and "
                       "this boot is proceeding ANYWAY because the escape hatch is set. Turns that "
                       "touch the missing column WILL fail. Run: %s",
                       skip_switch or "skip", verdict.public,
                       migrate_command or "the schema migration (ensure_schema)")
        return
    raise StaleSchemaError(stale_schema_message(
        verdict, dsn=dsn, redact_dsn=redact_dsn, migrate_command=migrate_command,
        skip_switch=skip_switch))
