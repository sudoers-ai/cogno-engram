"""``portraits`` over a real Postgres: the rows of a portrait are the ones of ONE person of ONE company, and the server
never holds a portrait.

The package has no statement of its own. Its rows come from the two stores of this library, so what is run here is every
read a portrait is written from, on the server: the traces, the sessions, the walk of the graph and both erasures. The
same person id lives in two companies, beside a person whose id begins the same and a scope under theirs.

Gated like ``test_postgres_integration.py``: it DROPs and recreates the tables, so it runs only in the databases
``conftest.py`` names. There is no model and no network.
"""

from __future__ import annotations

import pytest

psycopg = pytest.importorskip("psycopg")

from cogno_engram import portraits as p                                                         # noqa: E402
from cogno_engram.adapters.postgres import PostgresKnowledgeGraph, PostgresStore, ensure_schema  # noqa: E402
from cogno_engram.types import GraphEdge, GraphNode, audience_for                               # noqa: E402

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from portraits_support import (LABELS, PROFILE_TEXTS, RELATION_TEXTS, RULES, Model, edge, no_pii,  # noqa: E402
                               profile_answer, scope_of, turn)

DSN = resolve_test_dsn()      # ENGRAM_TEST_DSN, else `engram_test` on the local server

TABLES = ("knowledge_edges", "knowledge_nodes", "turn_traces", "memories", "turns", "sessions")
LABEL = "Lena Quill"
#: Who is on the server: the same id in two companies, one that begins the same, and a scope under the first.
SCOPES = ("acme/p-17", "acme-2/p-17", "acme/p-170", "acme/p-17/notes")
SESSIONS = {scope: f"00000000-0000-4000-8000-00000000000{n}" for n, scope in enumerate(SCOPES, 1)}
#: What only that company's graph says of them.
WORK = {"acme": "Zarpa Works", "acme-2": "Orla Mill"}


@pytest.fixture
async def db():
    """A second connection, for what a test looks at, on fresh tables."""
    if not DSN:
        pytest.skip("no test database")
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=3)
    try:
        for table in TABLES:
            await conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
        await ensure_schema(conn, embedding_dim=8)
        yield conn
    finally:
        await conn.close()


@pytest.fixture
async def stores(db):
    store, graph = PostgresStore(dsn=DSN), PostgresKnowledgeGraph(dsn=DSN)
    for scope, session in SESSIONS.items():
        for n in (1, 2):
            assert await store.save_turn_trace(turn(n, scope=scope, session=session))
        await store.close_session(session, summary=f"spoke in {scope.replace('/', ' ')}", scope=scope)
    for company, work in WORK.items():
        for label, kind in ((LABEL, "PERSON"), (work, "ORG"), ("Oto Prado", "PERSON"), ("Secret Club", "ORG")):
            await graph.upsert_node(GraphNode(company, label, kind))
        for other, relation, who in ((work, "WORKS_AT", "p-17"), ("Secret Club", "KNOWS", "p-18")):
            await graph.upsert_edge(GraphEdge(company, LABEL, other, relation, 0.9, audience=audience_for(who)))
        await graph.upsert_edge(GraphEdge(company, "Oto Prado", LABEL, "TEACHES", 0.9, audience=audience_for("p-17")))
    return store, graph


def edges_of(graph):
    """A ``read`` over the graph: the edges of the person that the person may read, seen from their side."""
    async def read(company, person):
        groups: "dict[str, list]" = {}
        for found in await graph.walk(company, LABEL, audience=audience_for(person), max_depth=1):
            out = found.source == LABEL
            groups.setdefault(found.relation, []).append(
                edge(found.target if out else found.source, sense="out" if out else "in", sure=found.confidence))
        return p.RelationRows(company, person, LABEL, [
            {"relation": relation, "edges": edges} for relation, edges in sorted(groups.items())])
    return read


class Both:
    """The two engines over one shelf, and what their model read."""

    def __init__(self, store, graph):
        self.model, self.graph, self.shelf = Model(), edges_of(graph), p.PortraitShelf(ttl_s=600)
        self.history = p.stored_history(store, scope_of=scope_of, turns=50, sessions=10)
        parts = p.PortraitParts(may_read=p.only_roles("MANAGER"), quota=p.no_quota, guard=p.as_written,
                                model_for=lambda *a: self.model, on_usage=p.unmetered, shelf=self.shelf)
        self.relations = p.RelationPortraits(parts, texts_for=RELATION_TEXTS.get, find_pii=no_pii)
        self.profiles = p.ProfilePortraits(parts, texts_for=PROFILE_TEXTS.get, scope_of=scope_of, labels=LABELS,
                                           rules=RULES, find_pii=no_pii)

    async def write(self, engine, company, said, *, person="p-17", role="MANAGER"):
        self.model.script = [said]
        return await engine.write(company=company, person=person, role=role, actor="kim", language="en",
                                  read=self.graph if engine is self.relations else self.history)


async def everything_on_the_server(db) -> str:
    """Every row of every table of the schema, as text."""
    cur = await db.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema() "
                           "AND table_type = 'BASE TABLE' ORDER BY table_name")
    rows = []
    for (table,) in await cur.fetchall():
        found = await db.execute(f'SELECT t::text FROM "{table}" t')
        rows += [f"{table}: {row[0]}" for row in await found.fetchall()]
    return "\n".join(rows)


async def tables(db) -> "set[str]":
    cur = await db.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()")
    return {row[0] for row in await cur.fetchall()}


async def test_a_profile_is_written_from_the_turns_of_one_person_of_one_company(stores):
    both = Both(*stores)
    for company in ("acme", "acme-2"):
        history = await both.history(company, "p-17")
        assert {row.scope for row in (*history.turns, *history.recaps)} == {f"{company}/p-17"}
        assert len(history.turns) == 2 and [row.summary for row in history.recaps] == [f"spoke in {company} p-17"]
        out = await both.write(both.profiles, company, profile_answer())
        assert (out.company, out.cached, out.counts) == (company, False, {"turns": 2, "sessions": 1})
        read = both.model.seen[-1][1]
        assert f"spoke in {company} p-17" in read and read.count("spoke in") == 1


async def test_a_paragraph_is_written_from_the_edges_of_one_company_that_the_person_may_read(stores):
    both = Both(*stores)
    for company, work in WORK.items():
        out = await both.write(both.relations, company, f"Lena Quill works at {work}. Oto Prado teaches Lena.")
        assert (out.written_by, out.cached, out.counts["edges"]) == ("model", False, 2), out.refused
        read = both.model.seen[-1][1]
        assert work in read and "Secret Club" not in read
        assert not [other for name, other in WORK.items() if name != company and other in read]
    out = await both.write(both.relations, "acme-3", "x")
    assert not out                                    # a company with no such person has nothing to tell


async def test_a_name_of_the_other_company_is_refused_in_the_answer(stores):
    both = Both(*stores)
    out = await both.write(both.relations, "acme", "Lena Quill works at Orla Mill.")
    assert (out.written_by, out.refused) == ("code", ("unknown_name",)) and "Orla" not in out.paragraph


async def test_a_role_that_may_not_read_is_refused_also_when_the_portrait_is_kept(stores):
    both = Both(*stores)
    for engine, said in ((both.profiles, profile_answer()), (both.relations, "Lena Quill works at Zarpa Works.")):
        assert await both.write(engine, "acme", said)
        with pytest.raises(p.PortraitRefused) as refused:
            await both.write(engine, "acme", said, role="GUEST")
        assert refused.value.reason == "role_refused"


async def test_the_server_never_holds_a_portrait(db, stores):
    """No table is made for it, and no row of any table has a word of it: what is not there need not be erased."""
    both, before = Both(*stores), (await tables(db), await everything_on_the_server(db))
    assert "Zarpa Works" in before[1] and "spoke in acme p-17" in before[1]      # it does read what is there
    out = await both.write(both.profiles, "acme", profile_answer(observed="writes like a lighthouse keeper."))
    assert "lighthouse" in out.sections["observed"]
    assert (await both.write(both.relations, "acme", "Lena Quill works at Zarpa Works.")).written_by == "model"
    after = await tables(db), await everything_on_the_server(db)
    assert after == before and "lighthouse" not in after[1]


async def test_forgetting_a_person_leaves_nothing_of_them_and_the_other_company_whole(stores):
    """The order of the page: the rows first, and then the portraits."""
    store, graph = stores
    both = Both(store, graph)
    for company, work in WORK.items():
        await both.write(both.profiles, company, profile_answer())
        await both.write(both.relations, company, f"Lena Quill works at {work}.")
    assert (both.shelf.held("acme", "p-17"), both.shelf.held("acme-2", "p-17")) == (2, 2)
    assert await store.purge_scope("acme/p-17") > 0 and await graph.purge_scope("acme") > 0
    done = await p.forget_person(company="acme", person="p-17",
                                 holders={"relations": both.relations, "profiles": both.profiles})
    assert done == p.Forgotten("complete", removed=2)
    for engine in (both.profiles, both.relations):
        asked = len(both.model.seen)
        assert not await both.write(engine, "acme", "x") and len(both.model.seen) == asked
        assert (await both.write(engine, "acme-2", "x")).cached
