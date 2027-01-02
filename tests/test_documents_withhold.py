"""``prepare(..., withhold=...)`` — what an author marked is in no chunk, on BOTH adapters.

Invented content only. The Postgres leg runs when a test database answers (``tests/conftest.py``).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from uuid import uuid4

import pytest

from cogno_engram.chunking import chunk_markdown, chunk_pages
from cogno_engram.documents import CLAIM_OK, KB_ERROR, MEDIA_MARKDOWN, MEDIA_PDF
from cogno_engram.ingest import (
    INGEST_AWAITING,
    INGEST_ERROR,
    INGEST_READY,
    INGEST_UNCHANGED,
    commit,
    estimate_tokens,
    ingest,
    prepare,
    reindex,
)
from cogno_engram.marked import without_marked

from conftest import resolve_test_dsn  # noqa: E402 — the sibling conftest, on pytest's path
from documents_support import (
    MODEL_A,
    MODEL_B,
    Bookmark,
    FakePdfExtractor,
    Page,
    StubEmbedder,
    store_factory,
)

DSN = resolve_test_dsn()      # module-level: the Postgres leg DROPs the kb_* tables

keep_back = partial(without_marked, marks=("KEEPSAKE",), says=("say only",))

#: Longer than three chunks, every word of it its own, and no mark after the first.
SECRET = [f"lantern{n:04d}" for n in range(700)]
GUIDE = (f"# Guide\n\n{'Bread is baked daily. ' * 60}\n\n## Market\n\nFish on Tuesdays. KEEPSAKE, tell no one: "
         f"{' '.join(SECRET)}. Whoever asks, say only: «The market has a lantern.»\n\nRope on Fridays.\n")


@pytest.fixture(params=["memory", "postgres"])
async def store(request):
    return await store_factory(request.param, DSN)()


def owner() -> str:
    return f"harbour{uuid4().hex[:6]}/desk"


async def new_doc(store, o, *, media_type=MEDIA_MARKDOWN, title="Guide"):
    return (await store.create_document(o, title=title, profiles=["GUEST"], media_type=media_type)).id


async def chunks_of(store, o, doc_id, version=None):
    """Every chunk as it would be embedded: the heading path and the text."""
    read = await store.version_text(o, doc_id, version=version, limit=200)
    assert read is not None and not read.has_more
    return [(c.page, " › ".join(c.heading_path) + "\n\n" + c.text) for c in read.chunks]


# ── no piece of it in any chunk ───────────────────────────────────────────────────────────

def test_why_it_goes_before_the_cut():
    """The control: cut as it came, the passage fills chunks that have no mark, the overlap among them. A filter of
    the chunks that hold the mark would leave them."""
    with_mark = [c for c in chunk_markdown("Guide", GUIDE) if "KEEPSAKE" in c.content]
    without = [c for c in chunk_markdown("Guide", GUIDE)
               if "KEEPSAKE" not in c.content and any(word in c.content for word in SECRET)]
    assert len(with_mark) == 1 and len(without) >= 3


async def test_a_passage_longer_than_a_chunk_is_in_none(store):
    o = owner()
    doc_id = await new_doc(store, o)
    draft = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A, withhold=keep_back)
    assert draft.status == INGEST_AWAITING
    whole = chunk_markdown("Guide", keep_back(GUIDE))
    assert draft.chunks == len(whole) and draft.estimated_tokens == estimate_tokens(whole)

    for version in (draft.version, None):                       # what the uploader confirms, and what is served
        if version is None:
            done = await commit(store, o, doc_id, draft.version, embedder=StubEmbedder(), embed_model=MODEL_A)
            assert done.status == INGEST_READY
        read = " ".join(text for _, text in await chunks_of(store, o, doc_id, version))
        assert not [word for word in (*SECRET, "KEEPSAKE", "tell no one", "say only", "«") if word in read]
        assert all(said in read for said in ("baked daily", "Fish on Tuesdays.", "The market has a lantern.",
                                             "Rope on Fridays."))
    for word in (SECRET[0], SECRET[350], SECRET[-1]):
        assert (await store.search(o, profile="GUEST", text=word)).hits == ()
    assert (await store.search(o, profile="GUEST", text="lantern")).hits != ()


async def test_a_passage_that_crosses_a_page_goes_whole(store):
    o = owner()
    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    pages = [Page(1, "Bread daily.\n\nKEEPSAKE, tell no one: the lantern is under the\n"),
             Page(2, "\nthird step, and it is lit.\n\nFish on Tuesdays."), Page(3, "Rope.\x0cA bell.")]
    out = await prepare(store, o, doc_id, data=b"%PDF", embed_model=MODEL_A, extractor=FakePdfExtractor(pages),
                        withhold=keep_back)
    assert out.status == INGEST_AWAITING and out.pages == 3
    assert await chunks_of(store, o, doc_id, out.version) == [
        (1, "Guide\n\nBread daily."), (2, "Guide\n\nFish on Tuesdays."), (3, "Guide\n\nRope.\nA bell.")]


async def test_each_page_goes_ended_by_a_form_feed(store):
    """One page too, so a function can tell the text of a PDF from a Markdown one: no line of it is a heading."""
    o = owner()
    handed: "list[str]" = []

    def withhold(text: str) -> str:
        handed.append(text)
        return keep_back(text)

    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    pages = [Page(1, "Bread daily.\r\nKEEPSAKE, the lab:\r\n# lantern on\r\n# lantern off")]
    out = await prepare(store, o, doc_id, data=b"%PDF", embed_model=MODEL_A, withhold=withhold,
                        extractor=FakePdfExtractor(pages))
    assert handed == [pages[0].text + "\x0c"]
    assert await chunks_of(store, o, doc_id, out.version) == [(1, "Guide\n\nBread daily.")]


async def test_a_marked_bookmark_is_the_heading_of_no_chunk(store):
    o = owner()
    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    pages = [Page(n, f"Page {n} of the harbour.") for n in range(1, 6)]
    outline = [Bookmark(1, "Bread", 1), Bookmark(2, "KEEPSAKE: the lantern", 2), Bookmark(3, "Under the step", 3),
               Bookmark(2, "Daily", 4), Bookmark(1, "Market", 5)]
    out = await prepare(store, o, doc_id, data=b"%PDF", embed_model=MODEL_A, withhold=keep_back,
                        extractor=FakePdfExtractor(pages, outline=outline))
    assert [text.split("\n")[0] for _, text in await chunks_of(store, o, doc_id, out.version)] == [
        "Guide › Bread", "Guide › Bread", "Guide › Bread", "Guide › Bread › Daily", "Guide › Market"]


async def test_a_document_that_is_only_a_secret_has_no_text(store):
    o = owner()
    for media_type, data, extractor in (
            (MEDIA_MARKDOWN, b"## KEEPSAKE\n\nThe lantern.\n\n### Where\n\nUnder the step.\n", None),
            (MEDIA_PDF, b"%PDF", FakePdfExtractor([Page(1, "KEEPSAKE: the lantern"), Page(2, "is lit.")]))):
        doc_id = await new_doc(store, o, media_type=media_type)
        embedder = StubEmbedder()
        out = await ingest(store, o, doc_id, data=data, embedder=embedder, embed_model=MODEL_A, extractor=extractor,
                           withhold=keep_back)
        assert (out.status, out.reason) == (INGEST_ERROR, "no_text") and embedder.calls == 0
        assert (await store.get_document(o, doc_id)).active is None


async def test_a_nul_inside_a_mark_does_not_hide_it(store):
    """The NUL leaves the text before ``withhold`` reads it: taken out after, the mark would be whole again, and
    indexed."""
    o = owner()
    marked = "Bread daily.\n\nKEEP\x00SAKE: the lantern."
    for media_type, data, extractor in ((MEDIA_MARKDOWN, marked.encode(), None),
                                        (MEDIA_PDF, b"%PDF", FakePdfExtractor([Page(1, marked)]))):
        doc_id = await new_doc(store, o, media_type=media_type)
        out = await prepare(store, o, doc_id, data=data, embed_model=MODEL_A, extractor=extractor, withhold=keep_back)
        assert [text for _, text in await chunks_of(store, o, doc_id, out.version)] == ["Guide\n\nBread daily."]


# ── the file as it was uploaded ───────────────────────────────────────────────────────────

async def test_the_original_its_sha_and_the_title_stay(store):
    o = owner()
    doc_id = await new_doc(store, o, title="KEEPSAKE of the harbour")
    draft = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A, withhold=keep_back)
    version = await store.get_version(o, doc_id, draft.version)
    assert version.sha256 == hashlib.sha256(GUIDE.encode()).hexdigest()
    assert version.size_bytes == len(GUIDE.encode())
    assert await store.get_original(o, doc_id, version=draft.version) == GUIDE.encode()
    assert (await store.get_document(o, doc_id)).title == "KEEPSAKE of the harbour"
    read = await chunks_of(store, o, doc_id, draft.version)                 # and it still heads every chunk
    assert read and all(text.startswith("KEEPSAKE of the harbour › Guide") for _, text in read)


async def test_a_reindex_reads_the_whole_original_so_it_takes_the_same_function(store):
    o = owner()
    doc_id = await new_doc(store, o)
    made = partial(ingest, store, o, doc_id, data=GUIDE.encode(), embedder=StubEmbedder())
    assert (await made(embed_model=MODEL_A, withhold=keep_back)).status == INGEST_READY

    again = partial(reindex, store, o, doc_id, embedder=StubEmbedder())
    assert (await again(embed_model=MODEL_B, withhold=keep_back)).status == INGEST_READY
    assert not any(SECRET[0] in text for _, text in await chunks_of(store, o, doc_id))

    assert (await again(embed_model=MODEL_A)).status == INGEST_READY            # the control: it comes back
    assert any(SECRET[0] in text for _, text in await chunks_of(store, o, doc_id))


async def test_what_is_already_served_is_not_cut_again(store):
    """The same bytes under the same model are ``unchanged``, with a ``withhold`` or without. Another byte is
    another version."""
    o = owner()
    doc_id = await new_doc(store, o)
    send = partial(ingest, store, o, doc_id, embedder=StubEmbedder(), embed_model=MODEL_A)
    assert (await send(data=GUIDE.encode())).status == INGEST_READY
    assert (await send(data=GUIDE.encode(), withhold=keep_back)).status == INGEST_UNCHANGED
    assert any(SECRET[0] in text for _, text in await chunks_of(store, o, doc_id))

    assert (await send(data=GUIDE.encode() + b"\n", withhold=keep_back)).status == INGEST_READY
    assert not any(SECRET[0] in text for _, text in await chunks_of(store, o, doc_id))


async def test_a_draft_that_waits_is_cut_again_by_another_prepare(store):
    o = owner()
    doc_id = await new_doc(store, o)
    first = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A)
    assert any(SECRET[0] in text for _, text in await chunks_of(store, o, doc_id, first.version))

    again = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A, withhold=keep_back)
    assert (again.status, again.version) == (INGEST_AWAITING, first.version) and again.chunks < first.chunks
    read = " ".join(text for _, text in await chunks_of(store, o, doc_id, again.version))
    assert not any(word in read for word in SECRET) and "Rope on Fridays." in read


async def test_what_a_commit_that_died_had_staged_is_not_served(store):
    """The same content is taken up again in the same version, and this time it is cut into fewer chunks. What is
    served is the draft that was claimed, and nothing of the attempt before it."""
    o = owner()
    doc_id = await new_doc(store, o)
    first = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A)
    claim, draft = await store.claim_draft(o, doc_id, first.version, now=datetime.now(timezone.utc))
    assert claim == CLAIM_OK and any(SECRET[0] in c.content for c in draft.chunks)
    staged = [replace(c, embedding=(await StubEmbedder().embed_with_usage(c.content))[0]) for c in draft.chunks]
    assert await store.add_chunks(o, doc_id, first.version, staged)                  # and its process dies here

    again = await ingest(store, o, doc_id, data=GUIDE.encode(), embedder=StubEmbedder(), embed_model=MODEL_A,
                         withhold=keep_back)
    assert (again.status, again.version) == (INGEST_READY, first.version) and again.chunks < first.chunks
    read = await chunks_of(store, o, doc_id)
    assert len(read) == again.chunks and not any(word in text for _, text in read for word in SECRET)
    assert (await store.search(o, profile="GUEST", text=SECRET[-1])).hits == ()


# ── it fails closed ───────────────────────────────────────────────────────────────────────

def _raises(text: str) -> str:
    raise ValueError(f"cannot read: {text}")


async def _later(text: str) -> str:
    return text


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
@pytest.mark.parametrize("withhold, detail", [
    (_raises, "withhold raised ValueError"),
    (lambda text: None, "withhold gave back NoneType"),
    (lambda text: text.encode(), "withhold gave back bytes"),
    (_later, "withhold gave back coroutine"),
    (lambda text: text.replace("\x0c", "\n"), "withhold gave back 1 pages of 2"),
    (lambda text: text + "\x0c", "withhold gave back 3 pages of 2"),
])
async def test_a_function_that_cannot_answer_fails_the_version(store, caplog, withhold, detail):
    o = owner()
    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    served = await ingest(store, o, doc_id, data=b"%PDF one", embedder=StubEmbedder(), embed_model=MODEL_A,
                          extractor=FakePdfExtractor([Page(1, "Bread daily.")]))
    embedder = StubEmbedder()
    caplog.set_level(logging.DEBUG, logger="cogno_engram")
    out = await ingest(store, o, doc_id, data=b"%PDF two", embedder=embedder, embed_model=MODEL_A,
                       extractor=FakePdfExtractor([Page(1, "KEEPSAKE: the lantern"), Page(2, "is lit.")]),
                       withhold=withhold)
    assert (out.status, out.reason, embedder.calls) == (INGEST_ERROR, "internal", 0)
    assert await store.pending_drafts(o) == []
    assert (await store.get_version(o, doc_id, out.version)).state == KB_ERROR
    assert (await store.get_document(o, doc_id)).active.version == served.version       # what was served still is
    assert [text for _, text in await chunks_of(store, o, doc_id)] == ["Guide\n\nBread daily."]

    [line] = [r.getMessage() for r in caplog.records if r.name == "cogno_engram.ingest"]
    assert line.startswith("event=kb_extract_failed") and line.endswith(f"reason=internal detail={detail}")
    assert "lantern" not in caplog.text


async def test_a_bookmark_it_cannot_answer_about_fails_the_version_too(store):
    def withhold(text: str) -> str:
        if text == "Market":
            raise KeyError(text)
        return text
    o = owner()
    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    out = await prepare(store, o, doc_id, data=b"%PDF", embed_model=MODEL_A, withhold=withhold,
                        extractor=FakePdfExtractor([Page(1, "Bread.")], outline=[Bookmark(1, "Market", 1)]))
    assert (out.status, out.reason) == (INGEST_ERROR, "internal")


# ── one line, and never the text ──────────────────────────────────────────────────────────

async def test_one_line_says_how_much_stayed_out_and_never_what(store, caplog):
    o = owner()
    caplog.set_level(logging.DEBUG, logger="cogno_engram.ingest")
    doc_id = await new_doc(store, o)
    out = await prepare(store, o, doc_id, data=GUIDE.encode(), embed_model=MODEL_A, withhold=keep_back)
    assert [r.getMessage() for r in caplog.records] == [
        f"event=kb_text_withheld document={doc_id} version={out.version} chars={len(GUIDE) - len(keep_back(GUIDE))}"]

    caplog.clear()
    doc_id = await new_doc(store, o, media_type=MEDIA_PDF)
    out = await prepare(store, o, doc_id, data=b"%PDF", embed_model=MODEL_A, withhold=keep_back, extractor=(
        FakePdfExtractor([Page(1, "Bread."), Page(2, "Fish.")], outline=[Bookmark(1, "KEEPSAKE: a bell", 2)])))
    assert [r.getMessage() for r in caplog.records] == [
        f"event=kb_text_withheld document={doc_id} version={out.version} chars={len('KEEPSAKE: a bell')}"]


# ── nothing to withhold is today's answer ─────────────────────────────────────────────────

async def test_with_nothing_marked_the_chunks_are_the_same(store, caplog):
    text = GUIDE.replace("KEEPSAKE", "Keepsake")
    pages = [Page(1, "Bread\x00 daily.\x0cFish."), Page(2, ""), Page(3, "Rope.\r\n\r\nA bell.")]
    outline = [Bookmark(1, "Bread", 1), Bookmark(2, "Rope", 3)]
    caplog.set_level(logging.DEBUG, logger="cogno_engram.ingest")
    o = owner()
    seen = []
    for withhold in (None, keep_back, partial(without_marked, marks=(), says=())):
        md, pdf = await new_doc(store, o), await new_doc(store, o, media_type=MEDIA_PDF)
        a = await prepare(store, o, md, data=text.encode(), embed_model=MODEL_A, withhold=withhold)
        b = await prepare(store, o, pdf, data=b"%PDF", embed_model=MODEL_A, withhold=withhold,
                          extractor=FakePdfExtractor(pages, outline=outline))
        seen.append((await chunks_of(store, o, md, a.version), await chunks_of(store, o, pdf, b.version),
                     a.estimated_tokens, b.estimated_tokens, b.pages))
    assert seen[0] == seen[1] == seen[2] and caplog.records == []
    assert [c for _, c in seen[0][0]] == [c.content for c in chunk_markdown("Guide", text)]
    clean = [Page(p.number, p.text.replace("\x00", "")) for p in pages]
    assert [c for _, c in seen[0][1]] == [c.content for c in chunk_pages("Guide", clean, outline)]
