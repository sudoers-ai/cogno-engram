"""An old version of a document stays, for whoever asks for it by its number: on BOTH stores.

``keep_old_versions`` is how many of them stay beside the one in use. At 0, the default, a publication takes
out what it replaces, as it always did. Above it there are three promises:

* **no read that was there before gives an old version.** Each of them is asked by name (``READS``, which one
  test holds against the port), and a walk of random publications, failures and removals is told to two
  stores, one that keeps and one that does not: they answer the same;
* **``read_version`` gives one to whoever may read the document now**, and one ``None`` to everybody else, and
  for everything else;
* **what is kept ends**: the oldest goes when there is no more room, each of them when somebody says so, and
  every one of them with the document, with the person and with the company.

The Postgres leg runs when a test database answers (``tests/conftest.py``). Every name and every text is
invented.
"""

from __future__ import annotations

import logging
import random
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import product
from types import SimpleNamespace
from uuid import uuid4

import pytest

import cogno_engram
from cogno_engram import documents as kb
from cogno_engram import ports
from cogno_engram.adapters.in_memory import InMemoryDocumentStore
from cogno_engram.documents import (COMMIT_READY, COMMIT_SUPERSEDED, DISCARD_MISSING, DISCARD_NOT_A_DRAFT,
                                    KB_READY, MEDIA_PDF)
from cogno_engram.ingest import commit, documents_probe, ingest, prepare, reindex
from cogno_engram.marked import without_marked

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from documents_support import EMB_DIM, MODEL_A, MODEL_B, StubEmbedder, store_factory, vec
from old_versions_support import (NOTHING, READS, WORDS, attempt, begin, chain, digest, file_of, full, notice,
                                  passages_of, plain, publish, rows, stones, text, told)

DSN = resolve_test_dsn()      # module-level: the Postgres leg DROPs the kb_* tables

ANA = "acme/ana-example"
LATER = datetime(2031, 3, 1, tzinfo=timezone.utc)


@pytest.fixture(params=["memory", "postgres"])
async def make(request):
    return store_factory(request.param, DSN)


@pytest.fixture
async def keeps(make):
    return await make(keep_old_versions=3)


# ── the option ───────────────────────────────────────────────────────────────────────

@pytest.fixture(params=["memory", "postgres"])
def built(request):
    """How each store is built. To build one opens nothing, so this needs no database."""
    if request.param == "memory":
        return InMemoryDocumentStore
    pytest.importorskip("psycopg")
    from cogno_engram.adapters.postgres import PostgresDocumentStore
    return partial(PostgresDocumentStore, dsn="postgresql://nowhere.example/db")


@pytest.mark.parametrize("bad", [True, False, -1, 101, 10 ** 9, 1.0, float("nan"), "secret-3", None, [2]],
                         ids=["true", "false", "negative", "over", "huge", "float", "nan", "text", "none",
                              "list"])
def test_what_is_not_a_number_of_versions_is_refused(built, bad):
    with pytest.raises(ValueError) as refused:
        built(keep_old_versions=bad)
    assert "0 to 100" in str(refused.value) and "secret" not in str(refused.value)


def test_it_is_off_unless_it_is_asked_for(built):
    assert type(built()).keep_old_versions == 0          # the CLASS says that this library knows the option
    assert built().keep_old_versions == 0
    for room in (0, 1, kb.MAX_OLD_VERSIONS):
        assert built(keep_old_versions=room).keep_old_versions == room


async def test_by_default_a_publication_leaves_nothing_of_what_it_replaces(make):
    store = await make()
    d = await notice(store, ANA, "copper", "willow")
    assert await rows(store, d) == full(1) and await stones(store, ANA) == [("superseded", (1,))]
    assert await chain(store, ANA, d) == [2] and await text(store, ANA, d, 1) is None


async def test_it_is_a_capability_of_its_own_and_the_health_probe_asks_only_who_has_it(keeps, monkeypatch):
    names = ["embedding_dim", *(name for name in vars(ports.DocumentStore) if not name.startswith("_"))]
    before = SimpleNamespace(**{name: getattr(keeps, name) for name in names})  # a store written before this
    assert isinstance(keeps, ports.DocumentStore)
    assert isinstance(keeps, cogno_engram.SupportsOldVersions)
    assert isinstance(before, ports.DocumentStore) and not isinstance(before, ports.SupportsOldVersions)
    asked, real = [], type(keeps).read_version

    async def spy(self, *args, **how):
        asked.append(args)
        return await real(self, *args, **how)
    monkeypatch.setattr(type(keeps), "read_version", spy)
    await documents_probe(before, embed_model=MODEL_A)
    assert asked == []
    await documents_probe(keeps, embed_model=MODEL_A)
    assert len(asked) == 1


# ── no read that was there before gives an old version ───────────────────────────────────

def test_every_read_of_the_port_is_in_the_list():
    """A read that the port gains later fails here, until somebody says what it does with an old version."""
    writes = {"create_document", "set_profiles", "begin_version", "add_chunks", "commit_version",
              "fail_version", "save_draft", "claim_draft", "expire_drafts", "discard_draft",
              "interrupt_stale", "delete_document", "purge_owner_subtree", "prune_tombstones"}
    counts = {"stored_original_bytes", "tombstones"}        # what is STORED, and what went: the old ones too
    there = {name for name, what in vars(ports.DocumentStore).items()
             if callable(what) and not name.startswith("_")}
    assert there == writes | counts | {name.split(":")[0] for name in READS}


@pytest.mark.parametrize("name", list(READS))
async def test_no_read_that_was_there_gives_an_old_version(keeps, name):
    """Versions 1 and 2 are kept and 3 is in use: what is read has the word or the digest of 3 alone."""
    d = await notice(keeps, ANA, "copper", "willow", "saffron")
    assert await chain(keeps, ANA, d) == [3, 2, 1] and await rows(keeps, d) == full(3)   # CONTROL: they stay
    if name == "pending_drafts":
        await prepare(keeps, ANA, d, data=file_of("marble"), embed_model=MODEL_A)
    answer = repr(await READS[name](keeps, ANA, d, 3))
    for old in ("copper", "willow"):
        assert old not in answer and digest(old) not in answer
    its_own = ("version=4",) if name == "pending_drafts" else ("saffron", digest("saffron"))
    assert any(mark in answer for mark in its_own)                                       # CONTROL: it answers
    if name == "get_version" or name.endswith(":number"):
        assert [await READS[name](keeps, ANA, d, number) for number in (1, 2)] == [None, None]


async def test_to_what_writes_an_old_version_is_one_that_is_gone(keeps):
    d = await notice(keeps, ANA, "copper", "willow")
    before = [await rows(keeps), await stones(keeps, ANA)]
    assert await keeps.commit_version(ANA, d, 1, pages=0) == COMMIT_SUPERSEDED
    assert await keeps.discard_draft(ANA, d, 1) == DISCARD_MISSING
    assert not await keeps.fail_version(ANA, d, 1, reason="timeout")
    assert not await keeps.add_chunks(ANA, d, 1, passages_of("marble"))
    assert not await keeps.save_draft(ANA, d, 1, chunks=[], pages=0, estimated_tokens=1, expires_at=LATER)
    assert await keeps.claim_draft(ANA, d, 1, now=LATER) == ("missing", None)
    assert [await rows(keeps), await stones(keeps, ANA)] == before
    assert "copper" in await text(keeps, ANA, d, 1)


async def _happens(store, owner, d, what, word, model, number):
    """One thing of the walk, and what the store answers to it."""
    if what in ("publish", "begin"):
        v = await begin(store, owner, d, word, model)
        if v is None or v.state == KB_READY:
            return v
        staged = await store.add_chunks(owner, d, v.version, passages_of(word))
        return v, staged, what == "publish" and await store.commit_version(owner, d, v.version, pages=0)
    return await {
        "commit": lambda: store.commit_version(owner, d, number, pages=0),
        "fail": lambda: store.fail_version(owner, d, number, reason="timeout"),
        "draft": lambda: store.save_draft(owner, d, number, chunks=passages_of(word), pages=0,
                                          estimated_tokens=7, expires_at=LATER),
        "claim": lambda: store.claim_draft(owner, d, number, now=LATER - timedelta(days=1)),
        "discard": lambda: store.discard_draft(owner, d, number),
        "profiles": lambda: store.set_profiles(owner, d, ["STAFF", "GUEST"][number % 3:]),
        "delete": lambda: store.delete_document(owner, d),
    }[what]()


@pytest.mark.parametrize("seed", range(3))
async def test_whether_it_keeps_or_not_they_all_answer_the_same(make, seed):
    """The same random things happen to two documents of a store that keeps and of one that does not. Each
    answer is compared, and then every read: for one number at each step and, at the end, for all of them."""
    off = await make()
    on = await make(keep_old_versions=2) if isinstance(off, InMemoryDocumentStore) else told(off, 2)
    sides = []
    for store, owner in ((off, "drops/x"), (on, "keeps/x")):
        docs = [await notice(store, owner) for _ in range(2)]
        while docs != sorted(docs):          # a tie goes by the id, and each store draws its own
            await store.purge_owner_subtree(owner)
            docs = [await notice(store, owner) for _ in range(2)]
        sides.append((store, owner, docs, {owner: "owner", docs[0]: "first", docs[1]: "second"}))

    async def same(question):
        answers = [plain(await question(store, owner, docs), names) for store, owner, docs, names in sides]
        assert answers[0] == answers[1]

    rng, most = random.Random(seed), 0
    for _ in range(20):
        what = rng.choice(["publish"] * 9 + ["begin", "begin", "commit", "fail", "draft", "claim", "discard",
                                             "profiles", "delete"])
        which, word, number = rng.randrange(2), rng.choice(WORDS[:4]), rng.randint(1, 8)
        model = MODEL_B if rng.random() < 0.2 else MODEL_A
        if what != "delete" or rng.random() < 0.2:
            await same(lambda s, o, docs: _happens(s, o, docs[which], what, word, model, number))
        for ask in READS.values():
            await same(lambda s, o, docs: ask(s, o, docs[which], number))
        held = [(await rows(store, docs[which]))["kb_versions"] for store, _, docs, _ in sides]
        most = max(most, held[1] - held[0])
    for name in ("get_version", "get_original:number", "version_text:number"):
        for which, number in product(range(2), range(1, 12)):
            await same(lambda s, o, docs: READS[name](s, o, docs[which], number))
    assert most == 2, "nothing was kept, so the walk compared nothing"          # CONTROL


# ── the one read that gives an old version ───────────────────────────────────────────────

async def test_a_version_is_read_by_its_number_with_its_dates_and_the_one_before_it(keeps):
    await notice(keeps, "acme-2/bruno-example", *WORDS[3:6])          # the same numbers, of somebody else
    d, seen = await notice(keeps, ANA), {}
    for n, word in enumerate(WORDS[:3], start=1):
        await publish(keeps, ANA, d, word)
        seen[n] = word, await keeps.get_version(ANA, d, n)                    # as it was while it was in use
    for n, (word, was) in seen.items():
        one = await keeps.read_version(ANA, d, n, profile="GUEST")
        assert isinstance(one, kb.KbPublishedText)
        assert (one.document_id, one.version, one.title, one.pages) == (d, n, "Notice", None)
        assert (one.in_use, one.previous) == (n == 3, n - 1 or None)
        assert (one.created_at, one.finished_at) == (was.created_at, was.finished_at)
        assert [(c.ordinal, c.heading_path, c.text) for c in one.chunks] == [
            (i, ("Notice", f"{word} part {i}"), f"The word is {word}.") for i in range(2)]
        assert (one.has_more, one.next_after) == (False, None)
    assert len({was.finished_at for _, was in seen.values()} - {None}) == 3          # CONTROL


async def test_an_old_version_has_its_own_pages(keeps):
    d = (await keeps.create_document(ANA, title="Notice", profiles=["GUEST"], media_type=MEDIA_PDF)).id
    for word, pages in (("copper", 3), ("willow", 5)):
        v = await begin(keeps, ANA, d, word)
        paged = [replace(c, page=pages - n) for n, c in enumerate(passages_of(word))]
        assert await keeps.add_chunks(ANA, d, v.version, paged)
        assert await keeps.commit_version(ANA, d, v.version, pages=pages) == COMMIT_READY
    for number, pages in ((1, 3), (2, 5)):
        one = await keeps.read_version(ANA, d, number, profile="GUEST")
        assert isinstance(one, cogno_engram.KbPublishedText)
        assert (one.pages, [c.page for c in one.chunks]) == (pages, [pages, pages - 1])


async def test_one_none_for_everything_that_may_not_be_read(keeps):
    d = await notice(keeps, ANA, "copper", "willow")
    staff = await notice(keeps, ANA, "saffron", "marble", profiles=("STAFF",))
    empty = await notice(keeps, ANA)
    assert "copper" in await text(keeps, ANA, d, 1, profile=" GUEST ")          # CONTROL
    assert "saffron" in await text(keeps, ANA, staff, 1, profile="STAFF")          # CONTROL
    for number in (1, 2):
        assert await text(keeps, ANA, staff, number) is None                       # published to others
        assert await text(keeps, ANA, d, number, profile="guest") is None          # a label is exact
        for owner in ("acme", "acme/ana", "acme/ana-example/x", "ACME/ana-example"):
            assert await text(keeps, owner, d, number) is None                     # another owner's
        for nowhere in (empty, str(uuid4()), "not-an-id", "", d + "'"):
            assert await text(keeps, ANA, nowhere, number) is None
    for number in (0, -1, 3, 2 ** 31, 2 ** 63):          # the last two are in no integer column
        assert await text(keeps, ANA, d, number) is None


async def test_who_reads_the_old_ones_is_who_reads_the_document_now(keeps):
    d = await notice(keeps, ANA, "copper", "willow", profiles=("STAFF",))
    for labels in (["STAFF"], ["GUEST"], []):
        await keeps.set_profiles(ANA, d, labels)
        for label in ("STAFF", "GUEST"):
            reads = [await text(keeps, ANA, d, number, profile=label) is not None for number in (1, 2)]
            assert reads == [label in labels] * 2, (labels, label)


async def test_what_was_never_in_use_is_no_version_to_read_and_does_not_stay(keeps):
    d = await notice(keeps, ANA, "copper")
    failed = await attempt(keeps, ANA, d, "willow")
    assert await keeps.fail_version(ANA, d, failed, reason="timeout")
    draft = (await prepare(keeps, ANA, d, data=file_of("saffron"), embed_model=MODEL_A)).version
    built = await attempt(keeps, ANA, d, "marble")
    assert [failed, draft, built] == [2, 3, 4]
    assert [await text(keeps, ANA, d, n) for n in (2, 3, 4)] == [None] * 3
    assert await chain(keeps, ANA, d) == [1]
    assert await keeps.commit_version(ANA, d, built, pages=0) == COMMIT_READY
    assert await chain(keeps, ANA, d) == [4, 1] and await rows(keeps, d) == full(2)
    assert await stones(keeps, ANA) == [("superseded", (2, 3)), ("failed", (2,))]


async def test_it_gives_the_passages_and_never_the_file(keeps):
    """What a publication left out of the passages is still in the file, and no read opens an old file."""
    d = await notice(keeps, ANA, "copper", "willow")
    assert b"willow-aside" in await keeps.get_original(ANA, d)          # CONTROL
    opened = getattr(keeps, "original_reads", None)
    for number, word in ((1, "copper"), (2, "willow")):
        found = repr(await keeps.read_version(ANA, d, number, profile="GUEST"))
        assert word in found and "aside" not in found and "original" not in found
    assert getattr(keeps, "original_reads", None) == opened
    assert await keeps.get_original(ANA, d, version=1) is None
    # it is stored all the same, and the count that an erasure is checked with says so
    both = len(file_of("copper")) + len(file_of("willow"))
    assert await keeps.stored_original_bytes("acme") == both


async def test_no_version_tells_what_was_withheld_but_an_old_one_tells_what_was_not(keeps):
    """A passage marked before it was first published is in no version. Marked later, it is still in the old
    one, until somebody takes that one out. Before the publication is too early for it."""
    keep_back = partial(without_marked, marks=("KEEPSAKE",), says=())

    async def send(store, d, fee, mark):
        said = f"# Notice\n\nThe fee is {fee}.\n\n{mark} the lantern is under the step.\n"
        done = await ingest(store, ANA, d, data=said.encode(), embedder=StubEmbedder(), embed_model=MODEL_A,
                            withhold=keep_back)
        assert done.status == "ready"

    async def tells(d):
        return [number for number in (1, 2, 3) if "lantern" in (await text(keeps, ANA, d, number) or "")]

    early, late = await notice(keeps, ANA), await notice(keeps, ANA)
    await send(keeps, early, "ten", "KEEPSAKE:")
    await send(keeps, early, "twelve", "KEEPSAKE:")
    assert await chain(keeps, ANA, early) == [2, 1] and await tells(early) == []
    await send(keeps, late, "ten", "And")
    assert await keeps.delete_old_versions(ANA, late) == 0
    await send(keeps, late, "ten", "KEEPSAKE:")
    assert await chain(keeps, ANA, late) == [2, 1] and await tells(late) == [1]
    assert await keeps.delete_old_versions(ANA, late) == 1
    assert await chain(keeps, ANA, late) == [2] and await tells(late) == []


async def test_it_goes_by_the_cursor_and_the_ceiling_of_read_served(keeps):
    d = await notice(keeps, ANA, "copper", "willow", count=205)
    shared = [f.name for f in fields(kb.KbServedText)]
    for window in ({}, dict(limit=90), dict(after=100, limit=90), dict(after=203), dict(after=204),
                   dict(limit=10 ** 6)):
        served = await keeps.read_served(ANA, d, profile="GUEST", **window)
        for number, word in ((2, "willow"), (1, "copper")):
            found = await keeps.read_version(ANA, d, number, profile="GUEST", **window)
            assert found is not None                  # past the end there are no passages, and no None
            assert [c.ordinal for c in found.chunks] == [c.ordinal for c in served.chunks]
            assert (found.has_more, found.next_after) == (served.has_more, served.next_after)
            assert all(word in c.text for c in found.chunks)
            if number == 2:
                assert all(getattr(found, name) == getattr(served, name) for name in shared)


async def test_what_is_asked_badly_is_refused_and_not_guessed(keeps):
    d = await notice(keeps, ANA, "copper", "willow")
    with pytest.raises(TypeError):
        await keeps.read_version(ANA, d, 1)                                       # there is no default reader
    for wrong in ("secret", "1", 1.0, True, None):
        with pytest.raises(ValueError) as refused:
            await keeps.read_version(ANA, d, wrong, profile="GUEST")
        assert "secret" not in str(refused.value)
    for owner, how in ((" ", dict(profile="GUEST")), (ANA, dict(profile=" ")),
                       (ANA, dict(profile="GUEST", limit=0)), (ANA, dict(profile="GUEST", after="1"))):
        with pytest.raises(ValueError):
            await keeps.read_version(owner, d, 1, **how)


async def test_no_owner_reads_the_old_versions_of_another(keeps):
    """Every owner has a document of one title and of the same two texts, and asks for the others' by id."""
    owners = ["a", "ab", "a/b", "a%", "a_", "a\\", "A", "á", "a'b", "a--", "%", "a/b/c"]
    docs = {owner: await notice(keeps, owner, "copper", "willow") for owner in owners}
    for me in owners:
        for other, d in docs.items():
            for number in (1, 2):
                assert (await text(keeps, me, d, number) is not None) is (me == other), (me, other, number)
    under = ("a", "a/b", "a/b/c")
    assert await keeps.purge_owner_subtree("a") == len(under)
    for owner, d in docs.items():
        assert await rows(keeps, d) == (NOTHING if owner in under else full(2)), owner


# ── what stays, and what goes ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("room", [1, 2, 100])
async def test_the_oldest_goes_when_there_is_no_room_and_a_stone_has_its_number(make, room):
    store = await make(keep_old_versions=room)
    d = await notice(store, ANA, *WORDS[:5])
    kept = [n for n in (5, 4, 3, 2, 1) if n >= 5 - room]
    gone = [n for n in (4, 3, 2, 1) if n not in kept]
    assert await chain(store, ANA, d) == kept and await rows(store, d) == full(len(kept))
    assert await stones(store, ANA) == [("superseded", (n,)) for n in gone]
    assert [await text(store, ANA, d, n) for n in gone] == [None] * len(gone)


async def test_an_old_text_sent_again_is_a_new_version_and_the_old_one_stays(keeps):
    """To go back is to publish the old text again: «unchanged» would leave the other in use, in silence."""
    d = await notice(keeps, ANA, "copper", "willow")
    back = await ingest(keeps, ANA, d, data=file_of("copper"), embedder=StubEmbedder(), embed_model=MODEL_A)
    assert (back.status, back.version) == ("ready", 3)
    assert await chain(keeps, ANA, d) == [3, 2, 1] and await stones(keeps, ANA) == []
    for number, word in ((3, "copper"), (2, "willow"), (1, "copper")):
        assert word in await text(keeps, ANA, d, number)
    # and so it is for a store that no longer keeps any, while the old ones are still there
    off = told(keeps, 0)
    back = await ingest(off, ANA, d, data=file_of("willow"), embedder=StubEmbedder(), embed_model=MODEL_A)
    assert (back.status, back.version) == ("ready", 4) and "willow" in await text(off, ANA, d, 4)


async def test_the_file_in_use_sent_again_changes_nothing(keeps):
    d = await notice(keeps, ANA, "copper", "willow")
    embedder = StubEmbedder()
    again = await ingest(keeps, ANA, d, data=file_of("willow"), embedder=embedder, embed_model=MODEL_A)
    assert (again.status, again.version, embedder.calls) == ("unchanged", 2, 0)
    assert await keeps.commit_version(ANA, d, 2, pages=0) == COMMIT_READY          # and its commit, repeated
    assert await keeps.discard_draft(ANA, d, 2) == DISCARD_NOT_A_DRAFT
    assert await chain(keeps, ANA, d) == [2, 1] and await rows(keeps, d) == full(2)


async def test_a_re_index_keeps_no_second_copy_of_the_same_file(make):
    """Another model over the same file is the same version of the document. If it stayed, one change of model
    would fill the room with copies, and what had really changed would be the first to go."""
    store = await make(keep_old_versions=1)
    d = await notice(store, ANA, "copper", "willow")
    done = await reindex(store, ANA, d, embedder=StubEmbedder(), embed_model=MODEL_B)
    assert (done.status, done.version) == ("ready", 3)
    assert await chain(store, ANA, d) == [3, 1] and await stones(store, ANA) == [("superseded", (2,))]
    # the old one is in the space of the other model: it degrades no search, and nobody has to re-index it
    found = await store.search(ANA, profile="GUEST", text="", vector=vec(1.0), embed_model=MODEL_B)
    assert found.models_unavailable == () and {hit.version for hit in found.hits} == {3}
    assert await store.stale_documents(embed_model=MODEL_B) == []
    # CONTROL: the same file, when what it replaces is ANOTHER one, is a version like any other
    more = told(store, 5)
    await publish(more, ANA, d, "saffron", "willow")
    assert await chain(more, ANA, d) == [5, 4, 3, 1]


async def test_of_two_sent_at_once_only_what_was_in_use_stays(keeps):
    d = await notice(keeps, ANA, "copper")
    slow, fast = await attempt(keeps, ANA, d, "willow"), await attempt(keeps, ANA, d, "saffron")
    assert await keeps.commit_version(ANA, d, slow, pages=0) == COMMIT_SUPERSEDED
    assert await keeps.commit_version(ANA, d, fast, pages=0) == COMMIT_READY
    slow, fast = await attempt(keeps, ANA, d, "marble"), await attempt(keeps, ANA, d, "juniper")
    assert await keeps.commit_version(ANA, d, fast, pages=0) == COMMIT_READY                 # the other order
    assert await keeps.commit_version(ANA, d, slow, pages=0) == COMMIT_SUPERSEDED
    assert await chain(keeps, ANA, d) == [5, 3, 1] and await rows(keeps, d) == full(3)
    assert await stones(keeps, ANA) == [("superseded", (4,)), ("superseded", (2,))]


async def test_turned_on_over_what_was_there_it_keeps_from_then_on(make):
    off = await make()
    d = await notice(off, ANA, "copper", "willow")
    on = told(off, 2)
    assert await chain(on, ANA, d) == [2]
    await publish(on, ANA, d, "saffron")
    assert await chain(on, ANA, d) == [3, 2] and "willow" in await text(on, ANA, d, 2)


async def test_told_to_keep_less_it_hides_the_rest_at_once_and_the_next_publication_removes_it(make):
    store = await make(keep_old_versions=3)
    d = await notice(store, ANA, "copper", "willow", "saffron", "marble")
    for room, seen in ((2, [4, 3, 2]), (1, [4, 3]), (0, [4])):
        less = told(store, room)
        assert await chain(less, ANA, d) == seen
        for number in (1, 2, 3, 4):
            assert (await text(less, ANA, d, number) is not None) is (number in seen)
    assert await rows(store, d) == full(4)                                     # CONTROL: nothing is gone yet
    await publish(told(store, 1), ANA, d, "juniper")
    assert await rows(store, d) == full(2) and await stones(store, ANA) == [("superseded", (1, 2, 3))]
    await publish(told(store, 0), ANA, d, "velvet")
    assert await rows(store, d) == full(1) and await chain(store, ANA, d) == [6]


async def test_somebody_takes_one_of_them_out_or_all_and_a_stone_says_who(keeps):
    d = await notice(keeps, ANA, *WORDS[:5])
    was = await keeps.get_document(ANA, d)
    assert await chain(keeps, ANA, d) == [5, 4, 3, 2]                             # CONTROL
    assert await keeps.delete_old_versions(ANA, d, version=3, actor="clerk") == 1
    assert await chain(keeps, ANA, d) == [5, 4, 2] and await rows(keeps, d) == full(3)
    assert await keeps.delete_old_versions(ANA, d, actor="clerk") == 2
    assert await chain(keeps, ANA, d) == [5] and await rows(keeps, d) == full(1)
    assert await keeps.stored_original_bytes(ANA) == len(file_of(WORDS[4]))
    assert await keeps.delete_old_versions(ANA, d, actor="clerk") == 0            # a repeat leaves no stone
    left = [(stone.kind, stone.versions, stone.actor) for stone in await keeps.tombstones(ANA)]
    assert left == [("superseded", (2, 4), "clerk"), ("superseded", (3,), "clerk"), ("superseded", (1,), "")]
    assert await keeps.get_document(ANA, d) == was and WORDS[4] in await text(keeps, ANA, d, 5)
    await publish(keeps, ANA, d, "velvet")                                        # and it goes on keeping
    assert await chain(keeps, ANA, d) == [6, 5]


async def test_nothing_else_goes_with_them(keeps):
    """Not the version in use, nor one being made, nor those of another document; and nobody else asks."""
    d, other = await notice(keeps, ANA, "copper", "willow"), await notice(keeps, ANA, "copper", "willow")
    unpublished = await notice(keeps, ANA)
    await attempt(keeps, ANA, unpublished, "marble")
    draft = (await prepare(keeps, ANA, d, data=file_of("saffron"), embed_model=MODEL_A)).version
    before = [await rows(keeps), await stones(keeps, ANA)]
    for number in (2, draft, 0, -1, 9, 2 ** 31, 2 ** 63):          # the last two are in no integer column
        assert await keeps.delete_old_versions(ANA, d, version=number) == 0, number
    for owner in ("acme", "acme/ana", "acme/ana-example/x", "ACME/ana-example", "acme/%"):
        for number in (None, 1):
            assert await keeps.delete_old_versions(owner, d, version=number) == 0, (owner, number)
    for nothing in (unpublished, str(uuid4()), "not-an-id", ""):
        assert await keeps.delete_old_versions(ANA, nothing) == 0
    for wrong in ("secret", "1", 1.0, True, [1]):
        with pytest.raises(ValueError) as refused:
            await keeps.delete_old_versions(ANA, d, version=wrong)
        assert "secret" not in str(refused.value)
    with pytest.raises(ValueError):
        await keeps.delete_old_versions(" ", d)
    assert [await rows(keeps), await stones(keeps, ANA)] == before
    assert await keeps.delete_old_versions(ANA, d) == 1                           # CONTROL
    assert (await chain(keeps, ANA, d), await chain(keeps, ANA, other)) == ([2], [2, 1])
    done = await commit(keeps, ANA, d, draft, embedder=StubEmbedder(), embed_model=MODEL_A)
    assert done.status == "ready" and await chain(keeps, ANA, d) == [3, 2]


async def test_they_go_from_a_store_that_hides_them_too(make):
    """Turned off, or told to keep fewer, a store still has them: what takes them out counts what is there."""
    store = await make(keep_old_versions=3)
    d = await notice(store, ANA, "copper", "willow", "saffron", "marble")
    assert await told(store, 1).delete_old_versions(ANA, d, version=1) == 1
    off = told(store, 0)
    assert await chain(off, ANA, d) == [4] and await rows(store, d) == full(3)    # CONTROL: hidden, and there
    assert await off.delete_old_versions(ANA, d) == 2 and await rows(store, d) == full(1)


@pytest.mark.parametrize("what", ["document", "person", "company"])
async def test_nothing_is_left_of_any_version(keeps, what):
    people = (ANA, "acme/bruno-example", "acme-2/ana-example")
    docs = [await notice(keeps, who, "copper", "willow", "saffron") for who in people]
    other = await notice(keeps, ANA, "marble", "juniper")
    for who, d in zip(people, docs):
        await prepare(keeps, who, d, data=file_of("velvet"), embed_model=MODEL_A)      # and one not confirmed
    whole = {**full(3), "kb_versions": 4, "kb_originals": 4, "kb_drafts": 1}
    assert await rows(keeps, docs[0]) == whole and await rows(keeps, other) == full(2)          # CONTROL

    gone = {"document": [docs[0]], "person": [docs[0], other], "company": [docs[0], other, docs[1]]}[what]
    eraser = told(keeps, 0)                # whoever erases may have the option off: what it hides goes as well
    if what == "document":
        assert await eraser.delete_document(ANA, docs[0])
    else:
        assert await eraser.purge_owner_subtree(ANA if what == "person" else "acme") == len(gone)
    for who, d in (*zip(people, docs), (ANA, other)):
        assert await rows(keeps, d) == (NOTHING if d in gone else full(2) if d == other else whole)
        assert (await text(keeps, who, d, 1) is None) is (d in gone)
    named = {stone.document_id: stone.versions for stone in await keeps.tombstones("acme")}
    assert named == {d: (1, 2) if d == other else (1, 2, 3, 4) for d in gone}           # every one of them
    if what == "company":
        assert await keeps.stored_original_bytes("acme") == 0
        assert await keeps.stored_original_bytes("acme-2") > 0


async def test_no_text_reaches_the_log(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_engram")
    store = InMemoryDocumentStore(embedding_dim=EMB_DIM, keep_old_versions=1)
    d = await notice(store, ANA, "copper", "willow", "saffron")
    failed = await ingest(store, ANA, d, data=file_of("marble"), embedder=StubEmbedder(fail_after=0),
                          embed_model=MODEL_A)
    assert failed.status == "error" and "kb_embed_failed" in caplog.text          # CONTROL
    assert await text(store, ANA, d, 2) and await text(store, ANA, d, 1) is None
    await reindex(store, ANA, d, embedder=StubEmbedder(), embed_model=MODEL_B)
    await store.purge_owner_subtree("acme")
    assert not [word for word in (*WORDS, "Notice", "ana-example") if word in caplog.text]
