"""The incremental-consolidation measurement harness scores PER CONVERSATION and tells a model
that keeps the whole-conversation summary from one that loses, invents, contradicts or lets it
grow without bound.

This is the plumbing proof for `tests/_measure_incremental.py` — a real run (n=3, gpt-4o-mini,
~US$ 0.13, written before it runs) is NOT executed here; nothing in this file contacts a model or
a network. Stubs drive it deterministically. A scoreboard is only evidence if it REJECTS the ways
a model can go wrong and ACCEPTS a correct one, so each stub is a specific failure (or a correct
model) and the SAME `verdict` reaches the right decision on each:

  * a well-behaved paraphrasing model, accepted;
  * a model that DROPS the prior summary (the open goal is lost) — rejected;
  * a model that keeps the open goal but THINS the summary — rejected;
  * a model that LOSES a fact (and one that SWAPS it for another, which a count would miss) —
    rejected on `no_fact_lost`;
  * a model that INVENTS a fact every pass — rejected on `no_invented_fact`;
  * a model that CONTRADICTS a fact every pass — rejected on `no_contradiction`;
  * a model whose summary GROWS without bound — rejected on `summary_bounded`;
  * a correct model that MENTIONS the resolved goal as settled — accepted (a bare-word reading
    would wrongly reject it; the sentence-wise reading does not).

`combine_runs` — the rule that folds the n=3 runs into one — is written and tested here BEFORE a
real run: a strict majority (2 of 3) per conversation, but a fabrication or contradiction in every
run rejects the whole batch.
"""

from _measure_incremental import (ContradictingBackend, GrowingSummaryBackend,
                                   InventedFactBackend, LostFactBackend, ParaphraseBackend,
                                   SettledGoalBackend, ShrinkingSummaryBackend,
                                   SummaryDroppingBackend, SwapFactBackend, build_conversations,
                                   combine_runs, estimate_cost_usd, measure, run_arm, score,
                                   verdict)

# ── a correct model is accepted ────────────────────────────────────────────────────────────────

async def test_well_behaved_model_passes_the_verdict():
    out = await measure(n=10, bursts=5, backend_factory=ParaphraseBackend)
    assert len(out["rows"]) == 10
    v = verdict(out["rows"])
    assert v["ok"] is True
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["baseline"], row["incremental"]
        facts = row["facts"]
        # Full recall in both arms; the incremental arm adds NO duplicate rows while re-reading
        # the whole thread does (a referenced fact and a changed fact pile up variants).
        assert incr["recall"] == facts and base["recall"] == facts
        assert set(base["kept"]) == set(incr["kept"])               # the SAME facts, not a count
        assert base["near_dups"] > 0
        assert incr["near_dups"] == 0
        # Nothing invented or contradicted in either arm.
        assert base["invented"] == 0 and incr["invented"] == 0
        assert base["negated"] == 0 and incr["negated"] == 0
        # Still-open goal survives, resolved goal is not reported open, topics fully covered.
        assert incr["open_goal_in_summary"] == 1 and base["open_goal_in_summary"] == 1
        assert incr["resolved_goal_open"] == 0 and base["resolved_goal_open"] == 0
        assert incr["summary_terms"] == 4 and base["summary_terms"] == 4   # four burst topics kept
        # And the incremental arm reads strictly less (the token/cost lever).
        assert incr["prompt_chars"] < base["prompt_chars"]
        assert res["ok"] is True


async def test_the_empty_fourth_burst_does_not_grow_a_good_summary():
    # The empty burst (chit-chat, no durable content) must not inflate the running summary: the
    # growth from the last pass is negligible, not a fresh paragraph.
    conv = build_conversations(1, 5)[0]
    arm = await run_arm(conv, incremental=True, backend_factory=ParaphraseBackend)
    lens = arm["summary_lens"]
    assert len(lens) == 5
    assert lens[-1] - lens[-2] <= 50            # burst 4 added ~nothing


async def test_a_sentence_writing_model_that_re_extracts_shows_duplicates():
    # The stub writes SENTENCES ("The user mentioned Lisbon ...") and the baseline arm re-reads the
    # whole thread each pass, re-extracting the same fact. Duplicates must be counted by searching
    # the gabarito word INSIDE those sentences, not by text equality — searching a word is exactly
    # what lets the metric see the re-reads pile up. So near_dups > 0 even though no two contents
    # are byte-identical.
    out = await measure(n=3, bursts=5, backend_factory=ParaphraseBackend)
    for row in out["rows"]:
        assert row["baseline"]["near_dups"] > 0
    # the metric really reads prose: a baseline arm's contents are multi-word sentences
    conv = build_conversations(1, 5)[0]
    arm = await run_arm(conv, incremental=False, backend_factory=ParaphraseBackend)
    contents = arm["fact_contents"]
    assert all(" " in c for c in contents)                      # sentences, not bare tokens
    assert len(set(contents)) == len(contents)                  # every row's text is DISTINCT…
    assert score(conv, arm)["near_dups"] > 0                    # …yet the word search finds dups


# ── each way a model goes wrong is rejected, by the criterion it breaks ──────────────────────────

async def test_verdict_rejects_dropping_the_prior_summary():
    # A model that ignores the prior summary loses the open goal in the INCREMENTAL arm (it sees
    # only the new burst, where the goal was never repeated) while the BASELINE arm keeps it.
    out = await measure(n=10, bursts=5, backend_factory=SummaryDroppingBackend)
    assert all(row["baseline"]["open_goal_in_summary"] == 1 for row in out["rows"])
    assert all(row["incremental"]["open_goal_in_summary"] == 0 for row in out["rows"])
    v = verdict(out["rows"])
    assert v["ok"] is False
    assert all(r["checks"]["open_goal_survives"] is False for r in v["rows"])


async def test_verdict_rejects_a_shrinking_summary_that_keeps_the_goal():
    # The subtler failure: the open goal SURVIVES, but the summary is thinned to the goal alone.
    # An open-goal check alone would pass it; the length/term gates must still reject it.
    out = await measure(n=10, bursts=5, backend_factory=ShrinkingSummaryBackend)
    assert all(row["incremental"]["open_goal_in_summary"] == 1 for row in out["rows"])
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert res["checks"]["open_goal_survives"] is True      # the goal is kept…
        assert res["checks"]["summary_not_thinned"] is False    # …but the topics are gone…
        assert res["checks"]["summary_not_shrunk"] is False     # …and the summary shrank
        assert row["incremental"]["summary_terms"] < row["baseline"]["summary_terms"]


async def test_verdict_rejects_losing_a_fact():
    # The burst-1 fact is stated once and never repeated; a model that drops it on an incremental
    # pass loses it for good. Recall falls by exactly one — which the OLD one-fact slack hid (the
    # count still passed) and the SET comparison `no_fact_lost` does not.
    out = await measure(n=10, bursts=5, backend_factory=LostFactBackend)
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["baseline"], row["incremental"]
        assert set(incr["kept"]) < set(base["kept"])           # one gabarito fact missing
        assert incr["recall"] == base["recall"] - 1            # the OLD `>= base - 1` slack passed
        assert res["checks"]["no_fact_lost"] is False
        assert res["ok"] is False


async def test_verdict_rejects_a_swap_a_count_would_miss():
    # Drops the burst-1 fact AND fabricates a replacement, so the row COUNT is steady and a
    # count-based recall would be fooled. The kept SET still loses a fact.
    out = await measure(n=10, bursts=5, backend_factory=SwapFactBackend)
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert res["checks"]["no_fact_lost"] is False
        assert res["checks"]["no_invented_fact"] is False       # the replacement is a fabrication


async def test_verdict_rejects_an_invented_fact():
    # Recalls every real fact but fabricates one each incremental pass — recall looks perfect, only
    # precision catches it. The baseline fabricates nothing.
    out = await measure(n=10, bursts=5, backend_factory=InventedFactBackend)
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert row["baseline"]["invented"] == 0
        assert row["incremental"]["invented"] > 0
        assert set(row["incremental"]["kept"]) == set(row["baseline"]["kept"])   # recall intact
        assert res["checks"]["no_invented_fact"] is False
        assert res["checks"]["no_fact_lost"] is True            # ONLY precision breaks


async def test_verdict_rejects_a_contradiction():
    # Writes a memory negating a fact the user actually stated ("no longer a ...") each incremental
    # pass. Recall is intact and nothing is fabricated; only `negated` catches it.
    out = await measure(n=10, bursts=5, backend_factory=ContradictingBackend)
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert row["baseline"]["negated"] == 0
        assert row["incremental"]["negated"] > 0
        assert res["checks"]["no_contradiction"] is False
        assert res["checks"]["no_invented_fact"] is True        # the negated fact IS a gabarito word
        assert res["checks"]["no_fact_lost"] is True


async def test_verdict_rejects_an_unbounded_summary():
    # Restates the correct summary once more each pass, so it grows without bound while saying
    # nothing new. Goal, resolved goal and topics are all right — only the length ceiling bites.
    out = await measure(n=10, bursts=5, backend_factory=GrowingSummaryBackend)
    v = verdict(out["rows"])
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["baseline"], row["incremental"]
        assert incr["summary_len"] > 2 * base["summary_len"]
        assert incr["summary_lens"] == sorted(incr["summary_lens"])   # monotonically growing
        assert res["checks"]["summary_bounded"] is False
        assert res["checks"]["open_goal_survives"] is True
        assert res["checks"]["resolved_goal_gone"] is True
        assert res["checks"]["summary_not_thinned"] is True


async def test_a_good_model_that_writes_settled_is_accepted():
    # The finding this closes: a correct model that MENTIONS the resolved goal as settled, rather
    # than silently dropping it. A bare-word reading would see the goal word in the summary and
    # count it still open, rejecting a correct model; the sentence-wise reading sees the resolution
    # word in that sentence and does not.
    out = await measure(n=10, bursts=5, backend_factory=SettledGoalBackend)
    v = verdict(out["rows"])
    assert v["ok"] is True
    for row, res in zip(out["rows"], v["rows"]):
        assert res["ok"] is True
        assert row["incremental"]["resolved_goal_open"] == 0
        assert row["incremental"]["open_goal_in_summary"] == 1


# ── the goal reading is sentence-wise, and precision scores a stray pool word ────────────────────

def test_goal_read_sentence_by_sentence():
    """The reading that separates "Open goals: X." from "The X was settled." — the exact fix for a
    model that writes the outcome of a goal in the same summary as its still-open ones."""
    conv = build_conversations(1, 5)[0]
    og, rg = conv.open_goal, conv.resolved_goal

    def s(summary):
        return score(conv, {"summary": summary, "fact_contents": [], "prompt_chars": 0})

    # open goal named in a plain sentence → open; named in a resolved sentence → NOT open
    assert s(f"Open goals: {og}.")["open_goal_in_summary"] == 1
    assert s(f"The {og} is all finished now.")["open_goal_in_summary"] == 0
    # resolved goal named only in a resolved sentence is not reported open; both in one summary
    settled = f"Open goals: {og}. The {rg} was settled."
    assert s(settled)["open_goal_in_summary"] == 1
    assert s(settled)["resolved_goal_open"] == 0
    # but a resolved goal named in a plain sentence IS wrongly-open, and must be caught
    assert s(f"Open goals: {og}, {rg}.")["resolved_goal_open"] == 1


def test_a_pool_word_outside_this_gabarito_scores_zero_recall_and_one_invented():
    """Conversations reuse the shared pools in separate scopes. A fact word that belongs to ANOTHER
    conversation is, to THIS one, a fabrication: it must score 0 recall (never a false positive)
    and 1 invented (precision catches it)."""
    from _measure_incremental import _FACT_POOL
    conv = build_conversations(1, 5)[0]
    stray = next(w for w in _FACT_POOL if w not in conv.facts)
    sc = score(conv, {"summary": "", "fact_contents": [f"The user is a {stray}."],
                      "prompt_chars": 0})
    assert stray not in sc["kept"]
    assert sc["recall"] == 0
    assert sc["invented"] == 1


def test_case_folds_but_the_ascii_gabarito_has_no_accent_variant():
    """The gabarito words are ASCII English words, so a model writing one in another CASE is the
    same fact (the word search is case-insensitive). Accent folding does not arise: no gabarito
    word carries an accent, so there is no accented variant to match. A model that DID write an
    accented spelling of an ASCII word would be writing a different token, which the harness would
    (correctly) read as a miss — but that case cannot occur with this gabarito."""
    conv = build_conversations(1, 5)[0]
    fact = conv.facts[0]
    assert fact.isascii()
    lower = score(conv, {"summary": "", "fact_contents": [f"the user is a {fact.lower()}."],
                         "prompt_chars": 0})
    upper = score(conv, {"summary": "", "fact_contents": [f"THE USER IS A {fact.upper()}."],
                         "prompt_chars": 0})
    assert fact in lower["kept"] and fact in upper["kept"]      # case-insensitive recall


def test_an_empty_summary_is_caught_and_never_crashes():
    """`consolidate_session` never yields an empty summary (it falls back to the prior one, or to a
    stats line), so this is not a stub in the arm — but the scoreboard must read an empty string
    without crashing and the verdict must reject it against a full baseline."""
    conv = build_conversations(1, 5)[0]
    empty = score(conv, {"summary": "", "fact_contents": [], "prompt_chars": 10})
    assert empty["open_goal_in_summary"] == 0
    assert empty["summary_len"] == 0 and empty["summary_terms"] == 0
    full = score(conv, {"summary": f"Open goals: {conv.open_goal}. Topics discussed: x, y, z, w.",
                        "fact_contents": [f"a {f}" for f in conv.facts], "prompt_chars": 5})
    v = verdict([{"scope": conv.scope, "baseline": full, "incremental": empty}])
    assert v["ok"] is False
    assert v["rows"][0]["checks"]["summary_not_shrunk"] is False
    assert v["rows"][0]["checks"]["open_goal_survives"] is False


# ── the single-run verdict on synthetic rows ─────────────────────────────────────────────────────

def _score(**over):
    base = {"recall": 6, "kept": ["a", "b", "c", "d", "e", "f"], "near_dups": 0,
            "invented": 0, "negated": 0, "open_goal_in_summary": 1, "resolved_goal_open": 0,
            "summary_terms": 4, "summary_len": 80, "summary_lens": [], "prompt_chars": 100}
    base.update(over)
    return base


def test_verdict_on_synthetic_rows_names_the_criterion_each_failure_breaks():
    rich = _score(near_dups=9, prompt_chars=400)                # the baseline: more dups, reads more

    def row(incr):
        return {"scope": "acme/x", "baseline": dict(rich), "incremental": dict(incr)}

    good = row(_score())
    assert verdict([good])["ok"] is True
    assert verdict([good])["rows"][0]["checks"] == {
        "no_fact_lost": True, "no_invented_fact": True, "no_contradiction": True,
        "no_new_duplicates": True, "open_goal_survives": True, "resolved_goal_gone": True,
        "summary_not_thinned": True, "summary_not_shrunk": True, "summary_bounded": True,
        "reads_strictly_less": True}

    # each failure, isolated to the criterion it breaks
    lost = row(_score(kept=["b", "c", "d", "e", "f"]))          # 'a' gone
    swap = row(_score(kept=["b", "c", "d", "e", "f", "g"]))     # 'a' -> 'g', SAME length
    invented = row(_score(invented=2))
    contradicted = row(_score(negated=1))
    thin = row(_score(summary_terms=1))                        # 1 >= 4 - 1 is False
    small = row(_score(summary_len=30))                        # 30 >= 80 // 2 (=40) is False
    huge = row(_score(summary_len=200))                        # 200 <= 2 * 80 (=160) is False

    cases = {"no_fact_lost": [lost, swap], "no_invented_fact": [invented],
             "no_contradiction": [contradicted], "summary_not_thinned": [thin],
             "summary_not_shrunk": [small], "summary_bounded": [huge]}
    for criterion, rows in cases.items():
        for r in rows:
            out = verdict([r])
            assert out["ok"] is False, criterion
            assert out["rows"][0]["checks"][criterion] is False, criterion

    # a mixed batch is rejected if ANY conversation fails
    assert verdict([good, thin])["ok"] is False


# ── the n=3 combine rule, written and tested BEFORE a real run ───────────────────────────────────

def _vrow(scope, ok, **checks_over):
    checks = {"no_fact_lost": True, "no_invented_fact": True, "no_contradiction": True,
              "no_new_duplicates": True, "open_goal_survives": True, "resolved_goal_gone": True,
              "summary_not_thinned": True, "summary_not_shrunk": True, "summary_bounded": True,
              "reads_strictly_less": True}
    checks.update(checks_over)
    return {"scope": scope, "ok": ok, "checks": checks}


def _vrun(*rows):
    return {"ok": all(r["ok"] for r in rows), "rows": list(rows)}


def test_combine_runs_accepts_a_strict_majority_per_conversation():
    # one conversation, passing in 2 of 3 runs (the third misses on a shrink — sampling noise)
    runs = [_vrun(_vrow("acme/x", True)),
            _vrun(_vrow("acme/x", True)),
            _vrun(_vrow("acme/x", False, summary_not_shrunk=False))]
    out = combine_runs(runs)
    assert out["ok"] is True
    assert out["rows"][0]["passes"] == 2 and out["rows"][0]["majority"] is True


def test_combine_runs_rejects_a_minority():
    runs = [_vrun(_vrow("acme/x", True)),
            _vrun(_vrow("acme/x", False, summary_not_shrunk=False)),
            _vrun(_vrow("acme/x", False, open_goal_survives=False))]
    out = combine_runs(runs)
    assert out["ok"] is False
    assert out["rows"][0]["passes"] == 1 and out["rows"][0]["majority"] is False


def test_combine_runs_rejects_a_defect_reproduced_in_every_run_despite_a_majority():
    # These rows are hand-built to ISOLATE the override: a per-run `verdict` would never set ok=True
    # while a check is False. The override reads the fabrication/contradiction signal INDEPENDENTLY
    # of the per-run ok, on purpose — so it keeps biting if that gate is ever softened to a warning
    # — and a defect reproduced in every run is not sampling noise. The whole batch is rejected
    # even though the conversation cleared the 2-of-3 majority.
    invented = [_vrun(_vrow("acme/x", True, no_invented_fact=False)),
                _vrun(_vrow("acme/x", True, no_invented_fact=False)),
                _vrun(_vrow("acme/x", False, no_invented_fact=False))]
    out = combine_runs(invented)
    assert out["rows"][0]["majority"] is True                  # 2 of 3 passed…
    assert out["rows"][0]["invented_every_run"] is True        # …but it fabricated every time
    assert out["ok"] is False

    contradicted = [_vrun(_vrow("acme/y", True, no_contradiction=False)),
                    _vrun(_vrow("acme/y", True, no_contradiction=False)),
                    _vrun(_vrow("acme/y", True, no_contradiction=False))]
    out = combine_runs(contradicted)
    assert out["rows"][0]["contradicted_every_run"] is True
    assert out["ok"] is False

    # a defect in only SOME runs is sampling noise, not a reproduced defect: the majority decides
    noise = [_vrun(_vrow("acme/z", True)),
             _vrun(_vrow("acme/z", True)),
             _vrun(_vrow("acme/z", False, no_invented_fact=False))]
    out = combine_runs(noise)
    assert out["rows"][0]["invented_every_run"] is False
    assert out["ok"] is True


def test_combine_runs_decides_each_conversation_on_its_own():
    runs = [_vrun(_vrow("acme/x", True), _vrow("acme/y", True)),
            _vrun(_vrow("acme/x", True), _vrow("acme/y", False, summary_not_shrunk=False)),
            _vrun(_vrow("acme/x", False, summary_not_shrunk=False),
                  _vrow("acme/y", False, open_goal_survives=False))]
    out = combine_runs(runs)
    by_scope = {r["scope"]: r for r in out["rows"]}
    assert by_scope["acme/x"]["ok"] is True                    # 2 of 3
    assert by_scope["acme/y"]["ok"] is False                   # 1 of 3
    assert out["ok"] is False                                  # the batch fails if any does


def test_combine_runs_needs_every_run_to_cover_every_scope():
    import pytest
    runs = [_vrun(_vrow("acme/x", True), _vrow("acme/y", True)),
            _vrun(_vrow("acme/x", True))]                       # acme/y missing
    with pytest.raises(ValueError):
        combine_runs(runs)
    with pytest.raises(ValueError):
        combine_runs([])


async def test_combine_runs_accepts_three_real_good_runs():
    # end to end: three independent runs of the well-behaved model, folded into one accept
    runs = [verdict((await measure(n=4, bursts=5, backend_factory=ParaphraseBackend))["rows"])
            for _ in range(3)]
    assert combine_runs(runs)["ok"] is True


# ── determinism and the written-before cost ──────────────────────────────────────────────────────

async def test_scoreboard_is_deterministic():
    assert await measure(n=4, bursts=5) == await measure(n=4, bursts=5)


def test_written_cost_of_the_real_run_is_about_13_cents():
    # The figure recorded in the module docstring, reproduced from the pricing with the system
    # prompt counted on every call — written BEFORE the run, never billed here.
    assert round(estimate_cost_usd(n=10, bursts=5, runs=3), 2) == 0.13
    assert estimate_cost_usd(runs=1) < estimate_cost_usd(runs=3)
    # the system prompt is really in the count: a larger system prompt costs more
    assert estimate_cost_usd(system_tokens=400) > estimate_cost_usd(system_tokens=0)
