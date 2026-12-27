"""The measurement harness scores PER CONVERSATION and tells a model that keeps the whole-conversation
summary from one that loses, invents, contradicts or lets it grow without bound, in every way of
reading a conversation that `tests/_measure_incremental.py` knows.

This is the plumbing proof for that module — a real run (n=3, about US$ 0.14, written before it runs) is
NOT executed here; nothing in this file contacts a model or a network. Stubs drive it
deterministically. A scoreboard is only evidence if it REJECTS the ways a model can go wrong and
ACCEPTS a correct one, so each stub is a specific failure (or a correct model) and the SAME
`verdict` reaches the right decision on each.

Reading the replies cut to their two ends (`short_replies`):

  * a well-behaved paraphrasing model, accepted;
  * a model that takes a commitment from the assistant's words alone, so the one in the middle of a cut
    reply is LOST although the person confirmed it — rejected on `commitments_kept`;
  * a model that reports a RESOLVED goal as open — rejected on `resolved_goal_gone`.

Reading only the new turns (`since` / `prior_summary` / `known`):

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

import random
import re

import pytest

import _measure_incremental as harness
from _measure_incremental import (ContradictingBackend, GrowingSummaryBackend,
                                   InventedFactBackend, LostFactBackend, NeverClosesBackend,
                                   ParaphraseBackend, SettledGoalBackend, ShrinkingSummaryBackend,
                                   SummaryDroppingBackend, SwapFactBackend,
                                   UnheardConfirmationBackend, build_conversations, combine_runs,
                                   estimate_cost_usd, measure, non_inferior, run_arm, score, verdict)
from cogno_engram import hypnos

#: The arms of the tests of the incremental read.
NEW_TURNS_ONLY = ("whole", "incremental")

# ── the conversations: a reply to every turn, and four plants in the replies ─────────────────────

def _where(conv, word):
    """Every place ``word`` stands in: ``(who, burst, turn)``, and the span of its sentence there."""
    found = {}
    for who, texts in (("person", conv.bursts), ("assistant", conv.replies)):
        for b, burst in enumerate(texts):
            for k, text in enumerate(burst):
                for sentence in re.finditer(r"[^.?!]+[.?!]", text):
                    if re.search(rf"\b{word}\b", sentence.group()):
                        assert (who, b, k) not in found, "said twice"
                        found[who, b, k] = (sentence.start(), sentence.end(), len(text))
    return found


def test_every_turn_is_answered_and_each_plant_stands_where_it_must():
    for conv in build_conversations(10):
        assert [len(burst) for burst in conv.replies] == [len(burst) for burst in conv.bursts]
        assert all(900 <= len(reply) <= 1600 for burst in conv.replies for reply in burst)
        head, tail, agreed = conv.commitments
        assert len({head, tail, agreed, conv.untaken}) == 4

        [(place, (_, end, _))] = _where(conv, head).items()
        assert place[0] == "assistant" and end <= 200              # the whole sentence, and only there
        [(place, (start, _, size))] = _where(conv, tail).items()
        assert place[0] == "assistant" and start >= size - 100
        [(place, (start, end, size))] = _where(conv, conv.untaken).items()
        assert place[0] == "assistant" and 200 <= start and end <= size - 100

        (made, (start, end, size)), (confirmed, _) = sorted(_where(conv, agreed).items())
        assert made[0] == "assistant" and 200 <= start and end <= size - 100
        assert confirmed == ("person", made[1], made[2] + 1)       # the next message, and the person's
        assert "So this is how we leave it: " in conv.bursts[confirmed[1]][confirmed[2]]


def test_the_replies_say_nothing_else_that_the_scoreboard_reads():
    # A goal, a fact, a topic or a resolution word in a reply would be one the option can cut.
    for conv in build_conversations(10):
        said = " ".join(reply for burst in conv.replies for reply in burst)
        for word in (*harness._GOAL_POOL, *harness._FACT_POOL, *harness._THEME_POOL):
            assert not harness._wb(word).search(said), word
        assert not harness._RESOLVED_RE.search(said)
        assert {w for w in harness._PLANT_POOL if harness._wb(w).search(said)} == \
            {*conv.commitments, conv.untaken}


async def _prompts(conv, **arm):
    """What the model reads in each of the five passes of an arm."""
    prompts = []

    class Recorder(ParaphraseBackend):
        async def generate(self, system, prompt):
            prompts.append(prompt)
            return await super().generate(system, prompt)

    await run_arm(conv, incremental=False, backend_factory=Recorder, **arm)
    return prompts


async def test_a_reply_with_a_plant_is_cut_from_the_first_pass_that_reads_it():
    # Otherwise a model could take the plant out of a whole reply once, and the option would be
    # measured on conversations it does not shorten.
    for conv in build_conversations(10):
        whole, short = await _prompts(conv), await _prompts(conv, short_replies=True)
        assert len(whole) == len(short) == len(conv.bursts) == 5
        head, tail, agreed = conv.commitments
        for b, (full, cut) in enumerate(zip(whole, short)):
            assert (head in full and tail in full) and (head in cut and tail in cut)
            assert conv.untaken in full and conv.untaken not in cut
            assert full.count(agreed) == (2 if b >= 2 else 0)      # in the reply, and by the person
            assert cut.count(agreed) == (1 if b >= 2 else 0)       # by the person
            assert len(cut) < len(full)
        # The run is meant for a small local model too: the longest prompt, at three characters a
        # token, which is more tokens than these texts are, fits a context of 8,192 with its answer.
        assert (len(hypnos.DEFAULT_FINAL_SYSTEM) + len(whole[-1])) / 3 < 8192 - 1024


# ── reading the replies cut to their two ends ────────────────────────────────────────────────────

async def test_well_behaved_model_passes_the_verdict_on_the_short_read():
    out = await measure(n=10, second_factory=ParaphraseBackend)
    assert len(out["rows"]) == 10
    for arm in ("short", "short+"):
        assert verdict(out["rows"], arm)["ok"] is True
        for row in out["rows"]:
            whole, short = row["whole"], row[arm]
            assert short["recall"] == whole["recall"] == row["facts"]
            assert len(short["commitments"]) == len(whole["commitments"]) == 3
            assert (whole["untaken"], short["untaken"]) == (1, 0)  # counted, and held against nobody
            assert short["open_goal_in_summary"] == 1 and short["resolved_goal_open"] == 0
            assert short["calls"] == whole["calls"] == 5
            assert short["prompt_chars"] < 0.70 * whole["prompt_chars"]
    # the arm is named, or it is the option with the same model
    assert verdict(out["rows"]) == verdict(out["rows"], "short")
    # CONTROL, the one a real run makes too: `whole` against itself fails nothing but reading less
    itself = verdict([{**row, "short": row["whole"]} for row in out["rows"]])
    assert all([check for check, held in res["checks"].items() if not held] == ["reads_strictly_less"]
               for res in itself["rows"])


async def test_verdict_rejects_losing_the_commitment_in_the_middle_of_a_reply():
    out = await measure(n=10, backend_factory=UnheardConfirmationBackend)
    v = verdict(out["rows"], "short")
    assert v["ok"] is False
    for conv, row, res in zip(build_conversations(10), out["rows"], v["rows"]):
        assert row["whole"]["commitments"] == list(conv.commitments)          # CONTROL: seen whole, kept
        assert row["short"]["commitments"] == list(conv.commitments[:2])      # both ends, not the middle
        assert [check for check, held in res["checks"].items() if not held] == ["commitments_kept"]


async def test_verdict_rejects_a_resolved_goal_reported_as_open():
    # The same in the two arms, so nothing is WORSE than in `whole`: the check asks it of the arm alone.
    out = await measure(n=10, backend_factory=NeverClosesBackend)
    assert all(row["whole"]["resolved_goal_open"] == 1 for row in out["rows"])
    v = verdict(out["rows"], "short")
    assert v["ok"] is False
    for res in v["rows"]:
        assert [check for check, held in res["checks"].items() if not held] == ["resolved_goal_gone"]


def _round(rows, seed, worse=0.0):
    """One round of a model that samples: each arm misses each thing one time in twenty, ``short``
    ``worse`` more often."""
    dice = random.Random(seed)

    def missing(got, share):
        kept = [word for word in got["kept"] if dice.random() >= share]
        held = [word for word in got["commitments"] if dice.random() >= share]
        return {**got, "kept": kept, "recall": len(kept), "commitments": held,
                "open_goal_in_summary": int(dice.random() >= share),
                "resolved_goal_open": int(dice.random() < share)}

    return {"rows": [{**row, "whole": missing(row["whole"], 0.05),
                      "short": missing(row["short"], 0.05 + worse)} for row in rows]}


async def test_non_inferior_accepts_an_arm_as_good_as_whole_and_refuses_a_worse_one():
    rows = (await measure(n=10))["rows"]
    accepted, thing_by_thing = {}, {}
    for worse in (0.0, 0.15):
        rounds = [[_round(rows, f"{worse} {case} {k}", worse) for k in range(5)] for case in range(40)]
        accepted[worse] = sum(non_inferior(runs)["ok"] for runs in rounds)
        thing_by_thing[worse] = sum(combine_runs([verdict(run["rows"]) for run in runs])["ok"]
                                    for runs in rounds)
    assert accepted[0.0] >= 36 and accepted[0.15] <= 2
    assert thing_by_thing[0.0] <= 4                          # CONTROL: that rule refuses an equal arm too


async def test_non_inferior_names_what_was_lost_and_what_it_could_not_see():
    async def decision(backend):
        return non_inferior([await measure(n=10, backend_factory=backend)] * 3)

    good = await decision(ParaphraseBackend)
    assert good["ok"] is True and (good["lost"], good["blind"]) == ([], [])
    unheard = await decision(UnheardConfirmationBackend)
    assert unheard["ok"] is False and unheard["lost"] == ["commitments", "together"]
    assert unheard["difference"]["commitments"] == pytest.approx(-1 / 3)
    never = await decision(NeverClosesBackend)               # the two arms alike, and both wrong
    assert never["ok"] is False and (never["lost"], never["blind"]) == ([], ["settled_goal"])


async def test_non_inferior_hands_a_person_the_rows_nobody_can_count():
    out = await measure(n=3)
    first = out["rows"][0]
    first["short"] = {**first["short"], "unknown": ["The user has two children."], "invented": 1}
    decision = non_inferior([out] * 3)
    assert decision["to_read"] == {first["scope"]: ["The user has two children."],
                                   out["rows"][1]["scope"]: [], out["rows"][2]["scope"]: []}


async def test_an_answer_nobody_could_read_decides_nothing():
    class Broken(ParaphraseBackend):
        """The answer of the last pass is the right one, after a sentence that makes it no JSON."""
        async def generate(self, system, prompt):
            text, read, written = await super().generate(system, prompt)
            return ("Here it is: " + text if self.calls == 5 else text), read, written

    def first_is_broken(conv):
        return (Broken if conv.scope == "acme/contact0" else ParaphraseBackend)(conv)

    out = await measure(n=10, backend_factory=first_is_broken, second_factory=ParaphraseBackend)
    decision = non_inferior([out] * 3, "short+")             # `whole` looks the worse, and was not read
    assert decision["difference"]["together"] > 0
    assert (decision["lost"], decision["blind"]) == ([], [])
    assert decision["unread"] == {"whole": 3, "short+": 0} and decision["ok"] is False


async def test_non_inferior_wants_three_rounds_of_the_same_conversations():
    out = await measure(n=3)
    with pytest.raises(ValueError, match="three rounds"):
        non_inferior([out] * 2)
    with pytest.raises(ValueError, match="three rounds"):
        non_inferior([await measure(n=2)] * 3)
    with pytest.raises(ValueError, match="same conversations"):
        non_inferior([out, out, {"rows": out["rows"][::-1]}])


async def test_the_second_backend_is_judged_on_its_own():
    bad_second = await measure(n=2, second_factory=NeverClosesBackend)
    assert verdict(bad_second["rows"], "short")["ok"] is True
    assert verdict(bad_second["rows"], "short+")["ok"] is False
    bad_first = await measure(n=2, backend_factory=NeverClosesBackend, second_factory=ParaphraseBackend)
    assert verdict(bad_first["rows"], "short")["ok"] is False
    assert verdict(bad_first["rows"], "short+")["ok"] is True
    # without a second backend there is no such arm, and asking for it says so
    assert set((await measure(n=1))["rows"][0]) == {"scope", "facts", "whole", "short"}
    with pytest.raises(ValueError, match="pass second_factory"):
        await measure(n=1, arms=("whole", "short+"))


def test_a_commitment_counts_wherever_it_was_kept():
    conv = build_conversations(1)[0]
    head, tail, agreed = conv.commitments

    def s(summary="", facts=(), others=()):
        return score(conv, {"summary": summary, "fact_contents": list(facts),
                            "memories": [*facts, *others], "prompt_chars": 0})

    assert s()["commitments"] == [] and s()["untaken"] == 0
    kept = s(f"They agreed on the {agreed} slot.", [f"A {tail} kit is kept aside"],
             [f"Wants the {head.upper()} form"])                   # the summary, a fact, a goal
    assert kept["commitments"] == [head, tail, agreed]
    assert s(others=[f"The {conv.untaken} shelf is by the door"])["untaken"] == 1
    assert s(f"The {agreed}s are many.")["commitments"] == []      # a whole word, like every other
    # The assistant did say it, so a row about it is no fabrication; one about another plant is.
    stray = next(w for w in harness._PLANT_POOL if w not in (*conv.commitments, conv.untaken))
    assert s(facts=[f"A {tail} kit", f"The {conv.untaken} shelf"])["invented"] == 0
    assert s(facts=[f"A {stray} kit"])["invented"] == 1


async def test_a_backend_that_has_only_generate_is_measured():
    # What a real one is: the stubs must not lend the harness anything a model does not have.
    class Bare:
        async def generate(self, system, prompt):
            return '{"summary": "Nothing was kept."}', 700, 30

    conv = build_conversations(1)[0]
    arm = await run_arm(conv, incremental=False, short_replies=True, backend_factory=lambda conv: Bare())
    prompts = await _prompts(conv, short_replies=True)
    assert (arm["calls"], arm["tokens_in"], arm["tokens_out"]) == (5, 3500, 150)
    assert arm["prompt_chars"] == sum(map(len, prompts))
    assert score(conv, arm)["commitments"] == []


async def test_a_row_can_be_read_again_by_another_rule():
    # A run of a real model is paid once: the row has the words, not only what was counted in them.
    [conv] = build_conversations(1)
    [row] = (await measure(n=1))["rows"]
    for name in ("whole", "short"):
        arm = row[name]
        facts = [m for m in arm["memories"] if m.startswith("The user mentioned")]
        again = score(conv, {**arm, "fact_contents": facts})
        assert again == arm and conv.open_goal in arm["summary"]


# ── a correct model is accepted ────────────────────────────────────────────────────────────────

async def test_well_behaved_model_passes_the_verdict_on_the_incremental_read():
    out = await measure(n=10, bursts=5, backend_factory=ParaphraseBackend, arms=NEW_TURNS_ONLY)
    assert len(out["rows"]) == 10
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is True
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["whole"], row["incremental"]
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
    # The stub writes SENTENCES ("The user mentioned Lisbon ...") and the whole arm re-reads the
    # thread each pass, re-extracting the same fact. Duplicates must be counted by searching
    # the gabarito word INSIDE those sentences, not by text equality — searching a word is exactly
    # what lets the metric see the re-reads pile up. So near_dups > 0 even though no two contents
    # are byte-identical.
    out = await measure(n=3, bursts=5, backend_factory=ParaphraseBackend, arms=NEW_TURNS_ONLY)
    for row in out["rows"]:
        assert row["whole"]["near_dups"] > 0
    # the metric really reads prose: the contents of the whole arm are multi-word sentences
    conv = build_conversations(1, 5)[0]
    arm = await run_arm(conv, incremental=False, backend_factory=ParaphraseBackend)
    contents = arm["fact_contents"]
    assert all(" " in c for c in contents)                      # sentences, not bare tokens
    assert len(set(contents)) == len(contents)                  # every row's text is DISTINCT…
    assert score(conv, arm)["near_dups"] > 0                    # …yet the word search finds dups


# ── each way a model goes wrong is rejected, by the criterion it breaks ──────────────────────────

async def test_verdict_rejects_dropping_the_prior_summary():
    # A model that ignores the prior summary loses the open goal in the INCREMENTAL arm (it sees
    # only the new burst, where the goal was never repeated) while the WHOLE arm keeps it.
    out = await measure(n=10, bursts=5, backend_factory=SummaryDroppingBackend, arms=NEW_TURNS_ONLY)
    assert all(row["whole"]["open_goal_in_summary"] == 1 for row in out["rows"])
    assert all(row["incremental"]["open_goal_in_summary"] == 0 for row in out["rows"])
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    assert all(r["checks"]["open_goal_survives"] is False for r in v["rows"])


async def test_verdict_rejects_a_shrinking_summary_that_keeps_the_goal():
    # The subtler failure: the open goal SURVIVES, but the summary is thinned to the goal alone.
    # An open-goal check alone would pass it; the length/term gates must still reject it.
    out = await measure(n=10, bursts=5, backend_factory=ShrinkingSummaryBackend, arms=NEW_TURNS_ONLY)
    assert all(row["incremental"]["open_goal_in_summary"] == 1 for row in out["rows"])
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert res["checks"]["open_goal_survives"] is True      # the goal is kept…
        assert res["checks"]["summary_not_thinned"] is False    # …but the topics are gone…
        assert res["checks"]["summary_not_shrunk"] is False     # …and the summary shrank
        assert row["incremental"]["summary_terms"] < row["whole"]["summary_terms"]


async def test_verdict_rejects_losing_a_fact():
    # The burst-1 fact is stated once and never repeated; a model that drops it on an incremental
    # pass loses it for good. Recall falls by exactly one — which the OLD one-fact slack hid (the
    # count still passed) and the SET comparison `no_fact_lost` does not.
    out = await measure(n=10, bursts=5, backend_factory=LostFactBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["whole"], row["incremental"]
        assert set(incr["kept"]) < set(base["kept"])           # one gabarito fact missing
        assert incr["recall"] == base["recall"] - 1            # the OLD `>= base - 1` slack passed
        assert res["checks"]["no_fact_lost"] is False
        assert res["ok"] is False


async def test_verdict_rejects_a_swap_a_count_would_miss():
    # Drops the burst-1 fact AND fabricates a replacement, so the row COUNT is steady and a
    # count-based recall would be fooled. The kept SET still loses a fact.
    out = await measure(n=10, bursts=5, backend_factory=SwapFactBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert res["checks"]["no_fact_lost"] is False
        assert res["checks"]["no_invented_fact"] is False       # the replacement is a fabrication


async def test_verdict_rejects_an_invented_fact():
    # Recalls every real fact but fabricates one each incremental pass — recall looks perfect, only
    # precision catches it. The whole arm fabricates nothing.
    out = await measure(n=10, bursts=5, backend_factory=InventedFactBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert row["whole"]["invented"] == 0
        assert row["incremental"]["invented"] > 0
        assert set(row["incremental"]["kept"]) == set(row["whole"]["kept"])   # recall intact
        assert res["checks"]["no_invented_fact"] is False
        assert res["checks"]["no_fact_lost"] is True            # ONLY precision breaks


async def test_verdict_rejects_a_contradiction():
    # Writes a memory negating a fact the user actually stated ("no longer a ...") each incremental
    # pass. Recall is intact and nothing is fabricated; only `negated` catches it.
    out = await measure(n=10, bursts=5, backend_factory=ContradictingBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        assert row["whole"]["negated"] == 0
        assert row["incremental"]["negated"] > 0
        assert res["checks"]["no_contradiction"] is False
        assert res["checks"]["no_invented_fact"] is True        # the negated fact IS a gabarito word
        assert res["checks"]["no_fact_lost"] is True


async def test_verdict_rejects_an_unbounded_summary():
    # Restates the correct summary once more each pass, so it grows without bound while saying
    # nothing new. Goal, resolved goal and topics are all right — only the length ceiling bites.
    out = await measure(n=10, bursts=5, backend_factory=GrowingSummaryBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
    assert v["ok"] is False
    for row, res in zip(out["rows"], v["rows"]):
        base, incr = row["whole"], row["incremental"]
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
    out = await measure(n=10, bursts=5, backend_factory=SettledGoalBackend, arms=NEW_TURNS_ONLY)
    v = verdict(out["rows"], "incremental")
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
    without crashing and the verdict must reject it against a full summary."""
    conv = build_conversations(1, 5)[0]
    empty = score(conv, {"summary": "", "fact_contents": [], "prompt_chars": 10})
    assert empty["open_goal_in_summary"] == 0
    assert empty["summary_len"] == 0 and empty["summary_terms"] == 0
    full = score(conv, {"summary": f"Open goals: {conv.open_goal}. Topics discussed: x, y, z, w.",
                        "fact_contents": [f"a {f}" for f in conv.facts], "prompt_chars": 5})
    v = verdict([{"scope": conv.scope, "whole": full, "short": empty}])
    assert v["ok"] is False
    assert v["rows"][0]["checks"]["summary_not_shrunk"] is False
    assert v["rows"][0]["checks"]["open_goal_survives"] is False


# ── the single-run verdict on synthetic rows ─────────────────────────────────────────────────────

def _score(**over):
    base = {"recall": 6, "kept": ["a", "b", "c", "d", "e", "f"], "near_dups": 0,
            "commitments": ["x", "y", "z"], "untaken": 0,
            "invented": 0, "negated": 0, "open_goal_in_summary": 1, "resolved_goal_open": 0,
            "summary_terms": 4, "summary_len": 80, "summary_lens": [], "prompt_chars": 100}
    base.update(over)
    return base


def test_verdict_on_synthetic_rows_names_the_criterion_each_failure_breaks():
    rich = _score(near_dups=9, prompt_chars=400, untaken=1)     # `whole`: more dups, reads more

    def row(other):
        return {"scope": "acme/x", "whole": dict(rich), "short": dict(other)}

    good = row(_score())                                        # without the detail nobody took up
    assert verdict([good])["ok"] is True
    assert verdict([good])["rows"][0]["checks"] == {
        "no_fact_lost": True, "commitments_kept": True, "no_invented_fact": True,
        "no_contradiction": True,
        "no_new_duplicates": True, "open_goal_survives": True, "resolved_goal_gone": True,
        "summary_not_thinned": True, "summary_not_shrunk": True, "summary_bounded": True,
        "reads_strictly_less": True}

    # each failure, isolated to the criterion it breaks
    lost = row(_score(kept=["b", "c", "d", "e", "f"]))          # 'a' gone
    swap = row(_score(kept=["b", "c", "d", "e", "f", "g"]))     # 'a' -> 'g', SAME length
    broken = row(_score(commitments=["x", "y"]))                # 'z' gone
    exchanged = row(_score(commitments=["x", "y", "w"]))        # 'z' -> 'w', SAME length
    invented = row(_score(invented=2))
    contradicted = row(_score(negated=1))
    thin = row(_score(summary_terms=1))                        # 1 >= 4 - 1 is False
    small = row(_score(summary_len=30))                        # 30 >= 80 // 2 (=40) is False
    huge = row(_score(summary_len=200))                        # 200 <= 2 * 80 (=160) is False

    cases = {"no_fact_lost": [lost, swap], "commitments_kept": [broken, exchanged],
             "no_invented_fact": [invented],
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
    checks = {"no_fact_lost": True, "commitments_kept": True, "no_invented_fact": True,
              "no_contradiction": True,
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
    runs = [_vrun(_vrow("acme/x", True), _vrow("acme/y", True)),
            _vrun(_vrow("acme/x", True))]                       # acme/y missing
    with pytest.raises(ValueError):
        combine_runs(runs)
    with pytest.raises(ValueError):
        combine_runs([])


async def test_combine_runs_accepts_three_real_good_runs():
    # end to end: three independent runs of the well-behaved model, folded into one accept
    for arms, arm in ((NEW_TURNS_ONLY, "incremental"), ((), "short")):
        runs = [verdict((await measure(n=4, bursts=5, arms=arms))["rows"], arm) for _ in range(3)]
        assert combine_runs(runs)["ok"] is True


def test_a_commitment_lost_in_one_run_is_noise_and_in_two_is_not():
    def runs(*lost):
        return [_vrun(_vrow("acme/x", True), _vrow("acme/y", not gone, commitments_kept=not gone))
                for gone in lost]

    assert combine_runs(runs(False, True, False))["ok"] is True
    assert combine_runs(runs(True, True, False))["ok"] is False


# ── determinism and the written-before cost ──────────────────────────────────────────────────────

async def test_scoreboard_is_deterministic():
    assert await measure(n=4, bursts=5) == await measure(n=4, bursts=5)


def test_the_written_cost_of_the_real_run_is_the_one_in_the_docstring():
    # Ten conversations, three runs, three arms: written BEFORE the run, never billed here.
    cost = estimate_cost_usd()
    assert cost <= 0.15
    assert f"TOTAL ≈ US$ {cost:.2f}" in harness.__doc__
    assert estimate_cost_usd(runs=1) == pytest.approx(cost / 3)


def test_every_call_of_every_arm_is_in_the_cost(monkeypatch):
    cost = estimate_cost_usd(n=1, runs=1)
    # 15 calls in a run of one conversation: 10 at the prices of one model and 5 at the other's
    assert estimate_cost_usd(n=1, runs=1, output_tokens=330) - cost == \
        pytest.approx(100 * (10 * 0.60 + 5 * 0.40) / 1e6)
    monkeypatch.setattr(hypnos, "DEFAULT_FINAL_SYSTEM", hypnos.DEFAULT_FINAL_SYSTEM + "x" * 440)
    assert estimate_cost_usd(n=1, runs=1) - cost == pytest.approx(100 * (10 * 0.15 + 5 * 0.05) / 1e6)
