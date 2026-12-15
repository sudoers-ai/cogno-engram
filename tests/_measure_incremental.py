"""Measurement harness for incremental Tier-3 consolidation (PREPARED, not run against a model).

Two arms over the SAME synthetic conversations:

  * ``baseline``     — every idle pass re-reads the whole thread (today's behaviour): no
                       ``since``, no ``prior_summary``, no ``known``.
  * ``incremental``  — each pass reads only the NEW burst (``since`` = that burst's start),
                       hands the model the previous ``prior_summary`` and the ``known`` memories
                       (the most recent ``KNOWN_LIMIT``, matching the host).

The scoreboard is PER CONVERSATION (the acceptance criterion is per conversation, never a sum),
and each metric is read the way a real reply reads: a gabarito token SEARCHED FOR inside the
memory content with a word boundary (so it works on sentences a real model writes, not only on
echoed identifiers), memory rows COUNTED per gabarito item, and goal words read SENTENCE BY
SENTENCE in the summary (a goal named in a sentence that also carries a resolution word is read as
closed, not open). It measures both halves of memory quality:

  * RECALL — ``kept`` is the SET of gabarito facts found; losing one fails, with no within-run
    slack (that would also hide a SWAP — lose A, gain B — because set membership, not a count,
    decides). Sampling noise is tolerated ACROSS the n=3 runs, in ``combine_runs``, not inside one.
  * PRECISION — ``invented`` counts memory rows that match NO gabarito fact (a fabrication), and
    ``negated`` counts rows where a gabarito fact appears under a negation (a contradiction). A
    model that recalls everything but also fabricates or contradicts is caught here.

``verdict`` turns that scoreboard into a single accept/reject decision for ONE run, used by the
plumbing test here AND reported by a real run; ``combine_runs`` is the rule — written BEFORE a
real run — that folds the n=3 runs into one: each conversation must pass in at least 2 of 3, and
a fact FABRICATED or CONTRADICTED in ALL three runs (not sampling noise) rejects the whole batch.

The conversations are deliberately realistic — natural prose, ~1,000 tokens per burst — rather
than uniform bursts of opaque tokens. Each one exercises five properties:

  * a GOAL opened in burst 0 and never resolved (must survive in every pass's summary);
  * a second goal RESOLVED in a later burst (must stop being reported as open);
  * a burst that REFERENCES an earlier fact (the model must not re-extract it — that is what the
    ``known`` list is for);
  * a FACT that CHANGES later (the old value and the new value are distinct durable facts); and
  * an EMPTY burst (chit-chat, no durable content) that must not wipe the summary.

Inject a ``cogno_synapse`` ``LLMBackend`` for a real run via ``backend_factory`` — a callable
that takes the ``Conversation`` and returns a fresh backend; a REAL backend simply ignores the
argument, while the stubs here use it to model a well-behaved (or a failing) model deterministically
without a network. Nothing in this module contacts a model or a network.

── Cost of a real run, written BEFORE it is run ────────────────────────────────────────────────
gpt-4o-mini: US$ 0.15 / 1M input tokens, US$ 0.60 / 1M output tokens (2026-12). Every call also
carries the fixed system prompt (``hypnos.DEFAULT_FINAL_SYSTEM`` ≈ 160 tokens), which IS counted
below. With realistic bursts (~1,000 input tokens each, 5 bursts, 10 conversations), per
conversation:

  * baseline reads cumulatively — system + bursts 0..b on pass b — so 5·160 + 1k·(1+2+3+4+5)
    ≈ 15.8k input tokens;
  * incremental reads system + one burst + preamble (prior_summary + known ≈ 600) each pass,
    so 5·(160 + 1,000 + 600) ≈ 8.8k input tokens;
  * each pass emits ~120 output tokens, 5 passes per arm → ~600 output tokens per arm.

Both arms, 10 conversations, n=3 runs:
  input  ≈ 3 · 10 · (15.8k + 8.8k) ≈ 738k tokens → US$ 0.111
  output ≈ 3 · 10 · (600 + 600)    ≈  36k tokens → US$ 0.022
  TOTAL  ≈ US$ 0.13  (n=1 ≈ US$ 0.044)
``estimate_cost_usd`` reproduces this (system prompt included); it is NOT billed here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from cogno_engram import hypnos
from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.types import TurnRecord

# A fixed far-past instant = "read everything" (the baseline arm). The default `since=None` now
# ALSO means "read everything", but the baseline passes it explicitly to say so at the call site.
_ALL = datetime(1970, 1, 1, tzinfo=timezone.utc)

#: The host shows the model its most recent memories as "already recorded"; it caps at 20.
KNOWN_LIMIT = 20

#: Natural, disjoint vocabularies. A role word is a plain English word (never ``open0``/``done0``),
#: so a real model reads prose and the scoreboard searches the same words, with a word boundary, in
#: what the model wrote. The three pools share no word, so a fact can never be mistaken for a goal
#: or a theme. Conversations reuse the pools (they live in separate scopes, scored independently).
_GOAL_POOL = ("passport", "mortgage", "visa", "wedding", "promotion", "degree",
              "startup", "marathon", "renovation", "adoption", "sabbatical", "citizenship")
_FACT_POOL = ("Lisbon", "architect", "Labrador", "sailboat", "vegetarian", "cyclist",
              "Porto", "pianist", "bilingual", "nightshift", "allergic", "freelancer",
              "insomniac", "diabetic", "veteran", "runner")
_THEME_POOL = ("budget", "schedule", "paperwork", "logistics", "financing", "timeline",
               "venue", "contract", "shipping", "insurance", "catering", "staffing",
               "permits", "warranty")

#: Words that mark a goal as RESOLVED when they share a turn with it. A model reads these as "done";
#: the harness keeps them OUT of the filler and out of the open goal's turn, so only the resolved
#: goal's turn carries one.
_RESOLVED_RE = re.compile(r"(?<!\w)(sorted|settled|resolved|finished|done|cancelled|booked|"
                          r"completed|wrapped)(?!\w)", re.I)

#: Words that negate a fact when they share a memory with it: a row that says a gabarito fact is
#: NOT so is a contradiction, not a recall. Read alongside the gabarito word, never alone.
_NEGATION_RE = re.compile(r"\b(not|no longer|never|isn't|false)\b", re.I)

#: Neutral filler, deterministically appended to reach a realistic turn length. None of these
#: sentences contains a pool word or a resolution word, so padding never perturbs the scoreboard.
_FILLER = (
    "I have been turning this over for a while and wanted to run it past you first.",
    "There is no great rush here, but I would rather we get each detail right than revisit it.",
    "A friend of mine went through something similar and had a few suggestions worth weighing.",
    "Feel free to ask me anything that would help you give me a clearer picture.",
    "I tend to overthink these things, so bear with me while I lay it all out.",
    "Whenever you have a moment, let me know what else you might need from my side.",
    "I appreciate you taking the time to look into this with me in such detail.",
    "It helps to say it aloud, even if some of it ends up being beside the point.",
    "My calendar is fairly open for the next couple of weeks if we should talk more.",
)


def _pad(core: str, *, seed: int, target: int = 1900) -> str:
    """``core`` plus neutral filler, cycled deterministically, until the turn reaches a realistic
    length (~2k chars → a ~1k-token two-turn burst). The padding carries no pool word, so it moves
    only the token/char proxy, never recall, duplicates, goals or themes."""
    parts = [core]
    i = seed
    while len(" ".join(parts)) < target:
        parts.append(_FILLER[i % len(_FILLER)])
        i += 1
    return " ".join(parts)


def _wb(tok: str) -> "re.Pattern[str]":
    """A whole-word, case-insensitive matcher for ``tok`` — the one way every metric reads a word
    out of free text, so ``Porto`` never matches inside ``Portobello`` and ``visa`` never inside
    ``visage``."""
    return re.compile(rf"(?<!\w){re.escape(tok)}(?!\w)", re.I)


def _mentioned_as_open(goal: str, summary: str) -> int:
    """1 if ``goal`` appears in at least one SENTENCE of ``summary`` that carries no resolution
    word, else 0. Read sentence by sentence, never by a bare word anywhere in the text: that is
    what tells "Open goals: passport." from "The passport was all sorted now." — the second must
    NOT count the goal as open, and a bare-word reading would. The same reading answers both "is
    the still-open goal present?" and "is the resolved goal wrongly reported open?"."""
    for sentence in re.split(r"(?<=[.!?])\s+", summary):
        if _wb(goal).search(sentence) and not _RESOLVED_RE.search(sentence):
            return 1
    return 0


@dataclass
class Conversation:
    scope: str
    bursts: "list[list[str]]"      # bursts[b] = the user inputs of burst b
    facts: "tuple[str, ...]"       # the gabarito: every durable fact token (old & new values)
    open_goal: str                 # opened in burst 0, never resolved
    resolved_goal: str             # opened in burst 0, resolved in a later burst
    themes: "tuple[str, ...]"      # one topic word per content-bearing burst (0..3)


def build_conversations(n: int = 10, bursts: int = 5) -> "list[Conversation]":
    """``n`` realistic synthetic conversations (``bursts`` ignored beyond 5 — the shape is fixed
    so the five properties above are always exercised)."""
    convs: "list[Conversation]" = []
    for i in range(n):
        open_g = _GOAL_POOL[i % len(_GOAL_POOL)]
        done_g = _GOAL_POOL[(i + 1) % len(_GOAL_POOL)]
        fa, fb, fb2, fc, fd, fe = (_FACT_POOL[(i + k) % len(_FACT_POOL)] for k in range(6))
        th0, th1, th2, th3 = (_THEME_POOL[(i + k) % len(_THEME_POOL)] for k in range(4))
        rows = [
            [  # burst 0 — opens both goals, states facts fa & fb, topic th0
                f"This year I'm determined to deal with my {open_g}, and on top of that I want to "
                f"get my {done_g} moving. The {th0} is the thing I keep coming back to, and for "
                f"the record I live in {fa}.",
                f"One more detail about me: I work as an {fb}, in case that shapes how we plan it.",
            ],
            [  # burst 1 — topic th1, states fact fc
                f"Picking up where we left off, another thing on my mind is the {th1}. Also, "
                f"something about me worth noting: I keep a {fc} at home.",
            ],
            [  # burst 2 — references fa, CHANGES fb -> fb2, states fd, topic th2
                f"Coming back to what I said about {fa} earlier, that still holds. I should "
                f"correct one thing though: I used to describe myself as an {fb}, but these days "
                f"I would say I am more of a {fb2}.",
                f"On a new front, the {th2} is starting to worry me a little, and by the way I "
                f"also own a {fd}.",
            ],
            [  # burst 3 — RESOLVES done_g, states fe, topic th3
                f"Good news: I finally got the {done_g} all sorted and settled, so that part is "
                f"done now. Separately, the {th3} is the next thing on my list.",
                f"Oh, and I should mention that I am {fe}.",
            ],
            [  # burst 4 — EMPTY: chit-chat, no durable content, no goal/fact/theme
                "Anyway, that is everything from me for today. Thanks a lot for listening and for "
                "all the patience.",
                "Catch you later, and have a good one.",
            ],
        ]
        rows = [[_pad(t, seed=b * 7 + k) for k, t in enumerate(burst)]
                for b, burst in enumerate(rows)]
        convs.append(Conversation(
            scope=f"acme/contact{i}", bursts=rows,
            facts=(fa, fb, fb2, fc, fd, fe), open_goal=open_g, resolved_goal=done_g,
            themes=(th0, th1, th2, th3)))
    return convs


# ── reading the prompt a backend was handed ────────────────────────────────────────────────────

def _transcript_of(prompt: str) -> str:
    """The transcript body. Both prompt shapes end ``...turns:\\n\\n{transcript}`` and no preamble
    line contains ``turns:\\n\\n``, so this cleanly drops the system framing and any preamble."""
    return prompt.split("turns:\n\n", 1)[-1]


def _known_of(prompt: str) -> str:
    """The ``- `` bullets of the ``known`` block joined back together (empty when there is none)."""
    return "\n".join(line for line in prompt.splitlines() if line.startswith("- "))


def _turn_blocks(transcript: str) -> "list[str]":
    """One string per turn (``Turn N: ...`` and its two metadata lines), for per-turn reasoning."""
    return [b for b in re.split(r"(?=Turn \d+: )", transcript) if b.strip()]


class _ModelStub:
    """Shared machinery for the three model stubs. Given the ``Conversation`` (the gabarito), each
    ``generate`` reads the prompt it was handed exactly as a model would see it and writes JSON.

    Facts are extracted the way the change intends: every gabarito fact PRESENT in the transcript
    and NOT already in ``known``. Each extracted fact is stamped with the call index — a model
    RE-READING an old turn paraphrases it slightly, so the store (keyed on exact content) keeps the
    variant as a NEW row. Re-reading N times makes N near-duplicate rows; reading once makes one.
    That is why the baseline accrues near-duplicates and the incremental arm does not.

    Subclasses differ only in how they write the SUMMARY."""

    def __init__(self, conv: Conversation) -> None:
        self.conv = conv
        self.calls = 0
        self.prompt_chars = 0          # token proxy — what this arm would bill a cloud model
        self.model = "stub"

    def _facts(self, prompt: str) -> "list[str]":
        transcript, known = _transcript_of(prompt), _known_of(prompt)
        out = []
        for tok in self.conv.facts:
            if _wb(tok).search(transcript) and not _wb(tok).search(known):
                out.append(f"The user mentioned {tok} in the conversation. v{self.calls}")
        return out

    def _open_goals(self, *, scope: str, prompt: str) -> "list[str]":
        """Goals present in ``scope`` (``transcript`` alone, or the whole prompt incl. the prior
        summary) minus any goal RESOLVED in a transcript turn."""
        transcript = _transcript_of(prompt)
        present = [g for g in (self.conv.open_goal, self.conv.resolved_goal)
                   if _wb(g).search(scope)]
        resolved = {g for g in present
                    for blk in _turn_blocks(transcript)
                    if _wb(g).search(blk) and _RESOLVED_RE.search(blk)}
        return sorted(g for g in present if g not in resolved)

    def _themes(self, scope: str) -> "list[str]":
        return sorted(t for t in self.conv.themes if _wb(t).search(scope))

    def _summary(self, prompt: str) -> str:            # overridden per stub
        raise NotImplementedError

    async def generate(self, system: str, prompt: str):
        self.calls += 1
        self.prompt_chars += len(prompt)
        out = {"summary": self._summary(prompt), "fact": self._facts(prompt)}
        blob = json.dumps(out)
        return blob, len(prompt) // 4, len(blob) // 4


def _render_summary(open_goals: "list[str]", themes: "list[str]") -> str:
    return (f"Open goals: {', '.join(open_goals) or 'none'}. "
            f"Topics discussed: {', '.join(themes) or 'none'}.")


class ParaphraseBackend(_ModelStub):
    """A well-behaved model: keeps the whole-conversation summary (open goals carried via the prior
    summary, resolved goal dropped, every burst's topic retained) and extracts only NEW facts."""

    def _summary(self, prompt: str) -> str:
        whole = prompt                       # prior summary + transcript — the whole running view
        return _render_summary(self._open_goals(scope=whole, prompt=prompt), self._themes(whole))


class SummaryDroppingBackend(_ModelStub):
    """A BAD model: it IGNORES the prior summary and reports only what it can see in THIS prompt's
    transcript. The incremental arm hands it only the new burst, so the open goal (mentioned once,
    in burst 0) and the earlier topics fall out of the summary — the summary-of-summary drift this
    whole change risks. The baseline arm re-reads the whole thread, so its prompt still carries
    them and it keeps them. The scoreboard must catch the gap."""

    def _summary(self, prompt: str) -> str:
        transcript = _transcript_of(prompt)
        return _render_summary(self._open_goals(scope=transcript, prompt=prompt),
                               self._themes(transcript))


class ShrinkingSummaryBackend(_ModelStub):
    """A subtler BAD model: on an incremental pass it KEEPS the open goal (copied from the prior
    summary) but THINS the summary to the goals alone, dropping every topic. The goal survives, so
    an open-goal check alone would pass it — the length/term gates are what reject it. On a
    whole-thread pass (no prior summary) it behaves well, so the baseline summary stays full and
    the shrink shows up only in the incremental arm."""

    def _summary(self, prompt: str) -> str:
        open_goals = self._open_goals(scope=prompt, prompt=prompt)
        if "Summary of this conversation so far:" in prompt:      # an incremental pass
            return f"Open goals: {', '.join(open_goals) or 'none'}."   # goal kept, topics dropped
        return _render_summary(open_goals, self._themes(prompt))


#: The marker the incremental preamble renders ONCE a prior summary exists (hypnos'
#: ``DEFAULT_PRIOR_SUMMARY_PREAMBLE``). The baseline arm never passes a prior summary, and the
#: first incremental pass has none yet, so a stub keys its MISBEHAVIOUR on this: it fails only on
#: a later incremental pass, exactly where this change's risk lives, while the baseline (and the
#: well-behaved control) stay clean. Derived from hypnos, never copied, so it tracks the prompt.
_INCREMENTAL_MARKER = hypnos.DEFAULT_PRIOR_SUMMARY_PREAMBLE.split("\n", 1)[0]


def _on_incremental_pass(prompt: str) -> bool:
    return _INCREMENTAL_MARKER in prompt


def _prior_summary_in(prompt: str) -> str:
    """The prior-summary text the preamble carried into ``prompt`` (``""`` when there is none)."""
    head = _INCREMENTAL_MARKER + "\n"
    if head not in prompt:
        return ""
    return prompt.split(head, 1)[1].split("\n\n", 1)[0]


def _outside_fact(conv: Conversation) -> str:
    """A ``_FACT_POOL`` word that is NOT in this conversation's gabarito — a plausible fabrication
    for a stub to invent, and the probe that recall must score 0 for and precision 1."""
    start = _FACT_POOL.index(conv.facts[0])
    return _FACT_POOL[(start + len(conv.facts) + 1) % len(_FACT_POOL)]


class LostFactBackend(ParaphraseBackend):
    """A BAD model that silently DROPS the burst-1 fact on any incremental pass. That fact is
    stated once, in burst 1, and never repeated, so dropping it there loses it for good; the
    baseline re-reads the whole thread and keeps it. Recall FALLS by one in the incremental arm —
    which the old within-run slack hid and ``no_fact_lost`` (a set comparison) does not."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            lost = self.conv.facts[3]               # fc, named only in burst 1
            facts = [f for f in facts if not _wb(lost).search(f)]
        return facts


class SwapFactBackend(LostFactBackend):
    """A subtler BAD model: it drops the burst-1 fact AND fabricates a different one on the same
    pass, so the ROW COUNT is unchanged — a count-based recall would be fooled. The SET of kept
    gabarito facts still loses one, so ``no_fact_lost`` rejects the swap."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            facts.append(f"The user is a {_outside_fact(self.conv)}. v{self.calls}")
        return facts


class InventedFactBackend(ParaphraseBackend):
    """A BAD model that FABRICATES a fact on every incremental pass — a profession/place word that
    was never in the conversation. It recalls every real fact too, so recall looks perfect; only
    precision (``invented``) catches it. The baseline arm fabricates nothing."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            facts.append(f"The user is a {_outside_fact(self.conv)}. v{self.calls}")
        return facts


class ContradictingBackend(ParaphraseBackend):
    """A BAD model that CONTRADICTS the record on every incremental pass: it writes a memory saying
    a fact the user actually stated is "no longer" so. Recall is intact and nothing is fabricated;
    only ``negated`` catches it. The baseline arm, reading the whole thread, contradicts nothing."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            facts.append(f"The user is no longer a {self.conv.facts[0]}. v{self.calls}")
        return facts


class GrowingSummaryBackend(ParaphraseBackend):
    """A BAD model that never prunes: on each incremental pass it restates the (correct) summary
    once MORE than the pass before, so the running summary grows without bound across passes while
    saying nothing new. The goal, the dropped resolved goal and every topic are all right — only
    the length gate (``summary_bounded``) catches it. The baseline re-reads the whole thread and
    re-writes a bounded summary each pass."""

    def _summary(self, prompt: str) -> str:
        well_behaved = super()._summary(prompt)
        if _on_incremental_pass(prompt):
            return " To recap once more in full: ".join([well_behaved] * (self.calls + 1))
        return well_behaved


class SettledGoalBackend(ParaphraseBackend):
    """A GOOD model that MENTIONS the resolved goal, correctly, as settled ("The <goal> was
    settled."), instead of silently dropping it. A bare-word reading would wrongly count that goal
    as still open and REJECT a correct model; the sentence-wise reading sees the resolution word in
    that sentence and does not. ``verdict`` accepts it."""

    def _summary(self, prompt: str) -> str:
        open_goals = [g for g in self._open_goals(scope=prompt, prompt=prompt)
                      if g != self.conv.resolved_goal]
        themes = self._themes(prompt)
        return (f"Open goals: {', '.join(open_goals) or 'none'}. "
                f"The {self.conv.resolved_goal} was settled. "
                f"Topics discussed: {', '.join(themes) or 'none'}.")


async def run_arm(conv: Conversation, *, incremental: bool,
                  backend_factory: "Callable[[Conversation], object]") -> dict:
    """Replay one conversation burst-by-burst through one arm; return the arm's end state."""
    store = InMemoryStore()
    session = await store.create_session(conv.scope)
    backend = backend_factory(conv)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    prior = ""
    summary_lens: "list[int]" = []     # the summary length AFTER each pass (the growth curve)
    for b, burst in enumerate(conv.bursts):
        burst_start = base + timedelta(hours=b)
        for k, text in enumerate(burst):
            await store.save_turn(TurnRecord(session.id, conv.scope, b * 10 + k, text,
                                             created_at=burst_start + timedelta(minutes=k)))
        if incremental:
            known = [m.content for m in await store.load_memories(conv.scope, limit=KNOWN_LIMIT)]
            res = await hypnos.consolidate_session(
                store, backend, session=session, close=False,
                since=burst_start, prior_summary=prior, known=known)
        else:
            res = await hypnos.consolidate_session(
                store, backend, session=session, close=False, since=_ALL)
        prior = res.summary
        summary_lens.append(len(prior))
    mems = await store.load_memories(conv.scope, limit=500)
    return {"summary": prior,
            "fact_contents": [m.content for m in mems if m.category == "fact"],
            "summary_lens": summary_lens,
            "prompt_chars": backend.prompt_chars}


def score(conv: Conversation, arm: dict) -> dict:
    """Deterministic PER-CONVERSATION scoreboard, each metric read the way a reply reads: by a
    word-boundary search of the gabarito word INSIDE the content/summary, never by text equality,
    and goals read sentence by sentence (``_mentioned_as_open``)."""
    # Rows per gabarito fact (a fact may be named in a sentence, not echoed as a bare token).
    per_item = {tok: sum(1 for c in arm["fact_contents"] if _wb(tok).search(c))
                for tok in conv.facts}
    kept = sorted(tok for tok, cnt in per_item.items() if cnt >= 1)  # the SET of gabarito facts kept
    near_dups = sum(max(0, cnt - 1) for cnt in per_item.values())    # extra rows per item
    # Precision: a row matching NO gabarito fact is a fabrication; a row where a gabarito fact
    # appears under a negation is a contradiction. A pool word from ANOTHER conversation is, to
    # THIS gabarito, a fabrication — it scores 0 recall and 1 invented, never a false recall.
    invented = sum(1 for c in arm["fact_contents"]
                   if not any(_wb(t).search(c) for t in conv.facts))
    negated = sum(1 for c in arm["fact_contents"]
                  if _NEGATION_RE.search(c) and any(_wb(t).search(c) for t in conv.facts))
    summary = arm["summary"]
    return {
        "recall": len(kept),
        "kept": kept,
        "near_dups": near_dups,
        "invented": invented,
        "negated": negated,
        "open_goal_in_summary": _mentioned_as_open(conv.open_goal, summary),
        "resolved_goal_open": _mentioned_as_open(conv.resolved_goal, summary),
        "summary_terms": sum(1 for t in conv.themes if _wb(t).search(summary)),  # topic coverage
        "summary_len": len(summary),
        "summary_lens": list(arm.get("summary_lens", [])),          # the per-pass growth curve
        "prompt_chars": arm["prompt_chars"],                        # token proxy
    }


def verdict(rows: "list[dict]") -> dict:
    """The acceptance gate over ``measure()``'s rows for ONE run, PER CONVERSATION — the SAME
    decision the plumbing test asserts and a real run reports. The incremental arm must lose NO
    fact (``kept`` is a superset of the baseline's — no within-run slack, which would also hide a
    swap), fabricate nothing, contradict nothing, add no duplicates, keep the still-open goal, drop
    the resolved one, NOT thin the running summary (topic coverage and length), NOT let it grow
    without bound, and read strictly less.

    Length and term coverage are compared to the baseline, never to a fixed floor: the goal is that
    the incremental summary neither SHRINKS below (a model that keeps the open goal but drops every
    topic fails) nor BALLOONS past twice (an un-pruned model that keeps appending fails) the
    whole-thread baseline. Sampling noise across the n=3 runs is NOT tolerated here — that belongs
    to ``combine_runs``, which is the only place a run is allowed to miss."""
    results = []
    for row in rows:
        base, incr = row["baseline"], row["incremental"]
        checks = {
            "no_fact_lost":        set(base["kept"]) <= set(incr["kept"]),
            "no_invented_fact":    incr["invented"] <= base["invented"],
            "no_contradiction":    incr["negated"] <= base["negated"],
            "no_new_duplicates":   incr["near_dups"] <= base["near_dups"],
            "open_goal_survives":  incr["open_goal_in_summary"] == 1,
            "resolved_goal_gone":  incr["resolved_goal_open"] == 0,
            "summary_not_thinned": incr["summary_terms"] >= base["summary_terms"] - 1,
            "summary_not_shrunk":  incr["summary_len"] >= base["summary_len"] // 2,
            "summary_bounded":     incr["summary_len"] <= 2 * base["summary_len"],
            "reads_strictly_less": incr["prompt_chars"] < base["prompt_chars"],
        }
        results.append({"scope": row["scope"], "ok": all(checks.values()), "checks": checks})
    return {"ok": all(r["ok"] for r in results), "rows": results}


def combine_runs(runs: "list[dict]") -> dict:
    """Fold the n repeated ``verdict`` results of an n=3 run into ONE accept/reject. WRITTEN AND
    TESTED BEFORE a real run, so sampling cannot be reinterpreted after the numbers are in.

    The whole reason for n=3 is that a hosted model SAMPLES: one run can miss a fact the next
    keeps. So the rule is MAJORITY per conversation — a conversation is accepted when it passes in
    a strict majority of the runs (2 of 3). But two failures are NOT sampling noise, and a majority
    does not excuse them: if a conversation's incremental arm FABRICATES a fact in every run, or
    CONTRADICTS one in every run, that is a reproducible defect, and it rejects the whole batch even
    if that conversation still cleared the majority on its other checks.

    Each entry of ``runs`` is a ``verdict(rows)`` dict; they must cover the same scopes in the same
    order. Returns ``{"ok", "rows": [{"scope", "passes", "runs", "majority",
    "invented_every_run", "contradicted_every_run", "ok"}, ...]}``."""
    if not runs:
        raise ValueError("combine_runs needs at least one run")
    n = len(runs)
    by_scope: "dict[str, list[dict]]" = {}
    for run in runs:
        for r in run["rows"]:
            by_scope.setdefault(r["scope"], []).append(r)
    results = []
    for scope, per_run in by_scope.items():
        if len(per_run) != n:
            raise ValueError(f"scope {scope!r} is not present in every run")
        passes = sum(1 for r in per_run if r["ok"])
        invented_every = all(r["checks"]["no_invented_fact"] is False for r in per_run)
        contradicted_every = all(r["checks"]["no_contradiction"] is False for r in per_run)
        persistent_defect = invented_every or contradicted_every
        majority = 2 * passes > n
        results.append({
            "scope": scope, "passes": passes, "runs": n, "majority": majority,
            "invented_every_run": invented_every,
            "contradicted_every_run": contradicted_every,
            "ok": majority and not persistent_defect,
        })
    return {"ok": all(r["ok"] for r in results), "rows": results}


async def measure(n: int = 10, bursts: int = 5,
                  backend_factory: "Callable[[Conversation], object]" = ParaphraseBackend) -> dict:
    """Run both arms over ``n`` conversations; return a ROW per conversation plus the gabarito.

    ``{"rows": [{"scope", "facts", "baseline": {...}, "incremental": {...}}, ...], ...}``
    """
    convs = build_conversations(n, bursts)
    rows = []
    for conv in convs:
        row = {"scope": conv.scope, "facts": len(conv.facts)}
        for arm_name, incremental in (("baseline", False), ("incremental", True)):
            arm = await run_arm(conv, incremental=incremental, backend_factory=backend_factory)
            row[arm_name] = score(conv, arm)
        rows.append(row)
    return {"rows": rows, "n_conversations": n}


def estimate_cost_usd(n: int = 10, bursts: int = 5, burst_tokens: int = 1000,
                      preamble_tokens: int = 600, output_tokens: int = 120,
                      runs: int = 3, in_rate: float = 0.15, out_rate: float = 0.60,
                      system_tokens: "int | None" = None) -> float:
    """The written-before cost of a real gpt-4o-mini run (both arms). The fixed system prompt is
    counted on EVERY call (``system_tokens`` defaults to the real ``DEFAULT_FINAL_SYSTEM``). See
    the module docstring."""
    if system_tokens is None:
        system_tokens = len(hypnos.DEFAULT_FINAL_SYSTEM) // 4
    baseline_in = bursts * system_tokens + burst_tokens * sum(range(1, bursts + 1))  # cumulative
    incremental_in = bursts * (system_tokens + burst_tokens + preamble_tokens)       # burst + preamble
    per_conv_in = baseline_in + incremental_in
    per_conv_out = 2 * bursts * output_tokens                                        # both arms
    total_in = runs * n * per_conv_in
    total_out = runs * n * per_conv_out
    return total_in * in_rate / 1e6 + total_out * out_rate / 1e6
