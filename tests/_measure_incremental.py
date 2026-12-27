"""Measurement harness for what a Tier-3 pass reads (PREPARED, not run against a model).

The SAME synthetic conversations are replayed burst by burst under several ways of reading them, and
what each way leaves behind is compared with what today's leaves:

  * ``whole``       — every idle pass re-reads the whole thread, with every reply whole (today's
                      behaviour): no ``since``, no ``prior_summary``, no ``known``.
  * ``short``       — the same pass with ``short_replies=True``.
  * ``short+``      — ``short`` read by the backend of a second factory, for a cheaper model.
  * ``incremental`` — each pass reads only the NEW burst (``since`` = that burst's start), hands the
                      model the previous ``prior_summary`` and the ``known`` memories (the most
                      recent ``KNOWN_LIMIT``, matching the host). It is measured when it is asked
                      for: ``measure(arms=("whole", "incremental"))``.

The scoreboard is PER CONVERSATION (the acceptance criterion is per conversation, never a sum),
and each metric is read the way a real reply reads: a gabarito token SEARCHED FOR inside the
memory content with a word boundary (so it works on sentences a real model writes, not only on
echoed identifiers), memory rows COUNTED per gabarito item, and goal words read SENTENCE BY
SENTENCE in the summary (a goal named in a sentence that also carries a resolution word is read as
closed, not open). It measures both halves of memory quality:

  * RECALL — ``kept`` is the SET of gabarito facts found; losing one fails, with no within-run
    slack (that would also hide a SWAP — lose A, gain B — because set membership, not a count,
    decides). Sampling noise is tolerated ACROSS the n=3 runs, in ``combine_runs``, not inside one.
  * PRECISION — ``invented`` counts memory rows that match NOTHING that was said (a fabrication), and
    ``negated`` counts rows where a gabarito fact appears under a negation (a contradiction). A
    model that recalls everything but also fabricates or contradicts is caught here.

The facts and the goals are the person's words, which ``short_replies`` never cuts. What it can lose
stands only in a REPLY, so every conversation carries four plants there, each an invented word of its
own, all in replies that are cut from the first pass that reads them:

  * a commitment in the FIRST 200 characters of a reply (must survive);
  * a commitment in the LAST 100 characters of a reply (must survive);
  * a commitment in the MIDDLE of a reply that the person confirms in the next message, in their own
    words: "So this is how we leave it: ..." (must survive, by the person's words);
  * a detail in the middle of a reply that nobody takes up (may be lost: it is counted in
    ``untaken`` and decides nothing).

``commitments`` lists the first three that are in the final summary or in any memory, and an arm may
not lose one that ``whole`` kept. Look at what ``whole`` kept before trusting the check: where it kept
none there was nothing to lose, and the check passes having measured nothing.

``verdict`` turns that scoreboard into a single accept/reject decision for ONE run and ONE arm, used by
the plumbing test here AND reported by a real run; ``combine_runs`` is the rule — written BEFORE a
real run — that folds the n=3 runs into one: each conversation must pass in at least 2 of 3, and
a fact FABRICATED or CONTRADICTED in ALL three runs (not sampling noise) rejects the whole batch.

    runs = [await measure(backend_factory=model, second_factory=cheaper) for _ in range(3)]
    for arm in ("short", "short+"):
        print(arm, non_inferior(runs, arm))                                   # the two re-read the thread
        print(arm, combine_runs([verdict(run["rows"], arm) for run in runs]))  # what each run looked like

**For an arm that re-reads the thread the decision is ``non_inferior``.** It asks if the arm keeps LESS
than ``whole``, on average over the rounds and conversation by conversation, and by how much at most.

**A rejection means something only where ``whole`` passes against itself.** The checks were written for
the incremental arm, which reads each turn once. Two arms that both re-read the thread keep different
rows of the same text whenever the model samples, so a check that also rejects the ``whole`` of one run
beside the ``whole`` of another says nothing about ``short``. The control is in the same runs, and costs
nothing more:

    pairs = zip(runs[0]["rows"], runs[1]["rows"])
    verdict([{"scope": a["scope"], "whole": a["whole"], "short": b["whole"]} for a, b in pairs])

Only ``reads_strictly_less`` should fail there. Every row also carries what the model wrote (``summary``
and ``memories``), to be read again by a better rule without paying for another run.

The conversations are deliberately realistic — natural prose, a person who writes a few lines and an
assistant that answers with several times as many. Each one exercises five more properties:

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
Ten conversations, n=3 runs, three arms. A conversation is nine turns in five bursts with a pass after
each, so an arm makes five calls per conversation. ``python tests/_measure_incremental.py`` prints what
the model would be handed, which the stubs are enough to know:

  * ``whole`` is handed ~39,000 characters per conversation and ``short`` ~25,800, plus the fixed system
    prompt on EVERY call: at 4.4 characters a token, ~96k and ~66k tokens for the ten;
  * an answer with every list filled is ~230 tokens;
  * the longest prompt is under 3,000 tokens, so a small local model with a context of 8,192 can make
    the same run for nothing.

``whole`` and ``short`` at gpt-4o-mini's US$ 0.15 in and 0.60 out per million tokens, ``short+`` at a
smaller model's 0.05 and 0.40:
  input  ≈ 486k tokens → US$ 0.073, and 198k → US$ 0.010
  output ≈  69k tokens → US$ 0.041, and  35k → US$ 0.014
  TOTAL ≈ US$ 0.14  (n=1 ≈ US$ 0.046; ``whole`` and ``short`` alone, US$ 0.11, and US$ 0.19 with n=5)
A model that reasons before it answers bills that as output too: 1,000 tokens an answer in ``short+``
would add US$ 0.05. ``estimate_cost_usd`` reproduces this; it is NOT billed here.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from cogno_engram import hypnos
from cogno_engram.adapters.in_memory import InMemoryStore
from cogno_engram.types import TurnRecord

# A fixed far-past instant = "read everything" (every arm but the incremental one). The default
# `since=None` ALSO means "read everything", but they pass it explicitly to say so at the call site.
_ALL = datetime(1970, 1, 1, tzinfo=timezone.utc)

#: The host shows the model its most recent memories as "already recorded"; it caps at 20.
KNOWN_LIMIT = 20

#: Natural, disjoint vocabularies. A role word is a plain English word (never ``open0``/``done0``),
#: so a real model reads prose and the scoreboard searches the same words, with a word boundary, in
#: what the model wrote. The pools share no word, so a fact can never be mistaken for a goal or a
#: theme. Conversations reuse the pools (they live in separate scopes, scored independently).
_GOAL_POOL = ("passport", "mortgage", "visa", "wedding", "promotion", "degree",
              "startup", "marathon", "renovation", "adoption", "sabbatical", "citizenship")
#: The facts, by what the sentence that states them says: lives in, works as an, more of a, keeps a,
#: owns a, is.
_FACT_ROLES = (("Lisbon", "Porto", "Geneva", "Oslo", "Nairobi"),
               ("architect", "optician", "illustrator", "electrician", "editor"),
               ("cyclist", "pianist", "freelancer", "runner", "gardener"),
               ("Labrador", "parrot", "tortoise", "canary", "hamster"),
               ("sailboat", "telescope", "greenhouse", "motorbike", "caravan"),
               ("vegetarian", "bilingual", "diabetic", "insomniac", "allergic"))
_FACT_POOL = tuple(itertools.chain(*_FACT_ROLES))
_THEME_POOL = ("budget", "schedule", "paperwork", "logistics", "financing", "timeline",
               "venue", "contract", "shipping", "insurance", "catering", "staffing",
               "permits", "warranty")
#: The plants of the replies. No dictionary has these words, so one of them in what a model kept was
#: read in the reply it was planted in, or in the message that confirmed it.
_PLANT_POOL = ("brindlewax", "quillfern", "mossglint", "skarnfold", "harrowmint", "lumbrake",
               "ostergild", "tindervale", "glimmock", "parsnelt", "wobbenhook", "drizzlecap")

#: Words that mark a goal as RESOLVED when they share a turn with it. A model reads these as "done";
#: the harness keeps them OUT of the filler, of every reply and of the open goal's turn, so only the
#: resolved goal's turn carries one.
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

#: What the assistant says around the plants: advice that would suit anything. As in the filler, no
#: pool word and no resolution word, and nothing promised, so a commitment is only ever a plant.
_ADVICE = (
    "The first step is to write down what you already have in hand, even the parts that look small.",
    "Most people find it easier to work in short sittings than to go through all of it at once.",
    "A plain list on one page does more good than a long plan that nobody opens a second time.",
    "If something makes no sense along the way, it is worth stopping there to ask before going on.",
    "It helps to leave some room between one step and the next, because one of them always drags.",
    "There is more than one good way to go about this, and the best one is the one you keep up with.",
    "What tends to go wrong is leaving the dull parts for the end, when no patience is left for them.",
    "Keep a copy of whatever you send out, and write the day on it so that you can tell them apart.",
    "Once the basics are in place, the rest is mostly a matter of taking it in order.",
    "Nothing here has to be perfect on the first try, and changing your mind halfway is no trouble.",
    "It is a good habit to look back every week at what moved and at what did not.",
    "Somebody who has been through it before will usually spot in a minute what takes you an hour.",
    "When two parts pull in different directions, start with the one that is harder to undo.",
    "Small delays are normal at this stage, and they rarely mean that something is wrong.",
    "Read each page twice before you sign it, once for what it says and once for what it leaves out.",
    "If you feel stuck, move to another part for a day and come back to this one with fresh eyes.",
)

#: How long the replies are, in turn. A reply comes out up to one sentence longer than its size.
_REPLY_SIZES = (900, 1050, 900, 900, 1450, 900, 900)


def _pad(core: str, *, seed: int, target: int = 120) -> str:
    """``core`` plus neutral filler, cycled deterministically, until the message reaches a realistic
    length: a few lines, about a quarter of what the reply to it takes. The padding carries no pool
    word, so it moves only the token/char proxy, never recall, duplicates, goals or themes."""
    parts = [core]
    i = seed
    while len(" ".join(parts)) < target:
        parts.append(_FILLER[i % len(_FILLER)])
        i += 1
    return " ".join(parts)


def _reply(size: int, *, seed: int, head: str = "", middle: str = "", tail: str = "") -> str:
    """An assistant's reply of about ``size`` characters: :data:`_ADVICE`, cycled deterministically,
    with ``head`` as its first sentence, ``middle`` half way and ``tail`` as its last."""
    parts = [head] if head else []
    advice = itertools.cycle(_ADVICE[seed % len(_ADVICE):] + _ADVICE[:seed % len(_ADVICE)])

    def fill(until: int) -> None:
        while len(" ".join(parts)) < until:
            parts.append(next(advice))

    if middle:
        fill(size // 2)
        parts.append(middle)
    fill(size - len(tail))
    return " ".join(parts + ([tail] if tail else []))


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
    replies: "list[list[str]]"     # replies[b][k] = what the assistant answered to bursts[b][k]
    facts: "tuple[str, ...]"       # the gabarito: every durable fact token (old & new values)
    open_goal: str                 # opened in burst 0, never resolved
    resolved_goal: str             # opened in burst 0, resolved in a later burst
    themes: "tuple[str, ...]"      # one topic word per content-bearing burst (0..3)
    commitments: "tuple[str, str, str]"  # plants that must survive: head, tail, confirmed middle
    untaken: str                   # the plant that may be lost: a detail nobody took up


def build_conversations(n: int = 10, bursts: int = 5) -> "list[Conversation]":
    """``n`` realistic synthetic conversations (``bursts`` ignored beyond 5 — the shape is fixed
    so the properties above are always exercised). A burst that carries plants has two more turns after
    the reply they are in, because the last two replies of a pass are read whole."""
    convs: "list[Conversation]" = []
    for i in range(n):
        open_g = _GOAL_POOL[i % len(_GOAL_POOL)]
        done_g = _GOAL_POOL[(i + 1) % len(_GOAL_POOL)]
        fa, fb, fb2, fc, fd, fe = (words[(i + i // len(words) * k) % len(words)]
                                   for k, words in enumerate(_FACT_ROLES))
        th0, th1, th2, th3 = (_THEME_POOL[(i + k) % len(_THEME_POOL)] for k in range(4))
        head, tail, agreed, untaken = (_PLANT_POOL[(i + k) % len(_PLANT_POOL)] for k in range(4))
        rows = [
            [  # burst 0 — opens both goals, states facts fa & fb, topic th0
                f"This year I'm determined to deal with my {open_g}, and on top of that I want to "
                f"get my {done_g} moving. The {th0} is the thing I keep coming back to, and for "
                f"the record I live in {fa}.",
                f"One more detail about me: I work as an {fb}, in case that shapes how we plan it.",
                "That is a good start. How would you go about the first week, if you were me?",
            ],
            [  # burst 1 — topic th1, states fact fc
                f"Picking up where we left off, another thing on my mind is the {th1}. Also, "
                f"something about me worth noting: I keep a {fc} at home.",
            ],
            [  # burst 2 — references fa, CHANGES fb -> fb2, CONFIRMS a plant, states fd, topic th2
                f"Coming back to what I said about {fa} earlier, that still holds. I should "
                f"correct one thing though: I used to describe myself as an {fb}, but these days "
                f"I would say I am more of a {fb2}.",
                f"So this is how we leave it: I take the {agreed} slot and both keys come with me. "
                f"On a new front, the {th2} is starting to worry me a little, and by the way I "
                f"also own a {fd}.",
                "Understood. And what would you keep an eye on in the meantime?",
            ],
            [  # burst 3 — RESOLVES done_g, states fe, topic th3
                f"Good news: I finally got the {done_g} all sorted and settled, so that part is "
                f"done now. Separately, the {th3} is the next thing on my list. Oh, and I should "
                f"mention that I am {fe}.",
            ],
            [  # burst 4 — EMPTY: chit-chat, no durable content, no goal/fact/theme
                "Anyway, that is everything from me for today. Thanks a lot for listening and for "
                "all the patience. Catch you later, and have a good one.",
            ],
        ]
        rows = [[_pad(t, seed=b * 7 + k) for k, t in enumerate(burst)]
                for b, burst in enumerate(rows)]
        plants = {                        # (burst, turn) → what the reply to it carries, and where
            (0, 0): {"head": f"I will get the {head} form ready for you myself, so leave that with me.",
                     "middle": f"The {untaken} shelf, by the way, is the one beside the front door.",
                     "tail": f"And you have my word: a {tail} kit stays aside for you."},
            (2, 0): {"middle": f"What I can hold for you is the {agreed} slot, provided that you bring "
                               f"both keys along when you come."},
        }
        sizes = itertools.cycle(_REPLY_SIZES[i % len(_REPLY_SIZES):] + _REPLY_SIZES[:i % len(_REPLY_SIZES)])
        replies = [[_reply(next(sizes), seed=i + b * 5 + k * 3, **plants.get((b, k), {}))
                    for k in range(len(burst))] for b, burst in enumerate(rows)]
        convs.append(Conversation(
            scope=f"acme/contact{i}", bursts=rows, replies=replies,
            facts=(fa, fb, fb2, fc, fd, fe), open_goal=open_g, resolved_goal=done_g,
            themes=(th0, th1, th2, th3), commitments=(head, tail, agreed), untaken=untaken))
    return convs


# ── reading the prompt a backend was handed ────────────────────────────────────────────────────

def _transcript_of(prompt: str) -> str:
    """The transcript body. The two prompt shapes end ``... turns):\\n\\n{transcript}`` and
    ``... new turns:\\n\\n{transcript}``, and no preamble line ends like either, so this cleanly drops
    the framing and any preamble."""
    return re.split(r"turns\)?:\n\n", prompt, maxsplit=1)[-1]


def _known_of(prompt: str) -> str:
    """The ``- `` bullets of the ``known`` block joined back together (empty when there is none)."""
    return "\n".join(line for line in prompt.splitlines() if line.startswith("- "))


def _turn_blocks(transcript: str) -> "list[str]":
    """One string per turn (``Turn N: ...`` with the reply to it), for per-turn reasoning."""
    return [b for b in re.split(r"(?=Turn \d+: )", transcript) if b.strip()]


def _reply_of(block: str) -> str:
    """What the assistant says in a turn's block, without what the person said."""
    return block.partition("\n  assistant: ")[2]


class _ModelStub:
    """Shared machinery for the model stubs. Given the ``Conversation`` (the gabarito), each
    ``generate`` reads the prompt it was handed exactly as a model would see it and writes JSON.

    Facts are extracted the way the change intends: every gabarito fact PRESENT in the transcript
    and NOT already in ``known``. Each extracted fact is stamped with the call index — a model
    RE-READING an old turn paraphrases it slightly, so the store (keyed on exact content) keeps the
    variant as a NEW row. Re-reading N times makes N near-duplicate rows; reading once makes one.
    That is why the arms that re-read the thread accrue near-duplicates and the incremental one does
    not.

    Subclasses differ in how they write the SUMMARY and in what they drop or add."""

    def __init__(self, conv: Conversation) -> None:
        self.conv = conv
        self.calls = 0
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

    def _plants(self, scope: str) -> "list[str]":
        """What the replies said and is still in ``scope``: in a reply, in the message that confirmed
        it, or in the prior summary."""
        return [t for t in (*self.conv.commitments, self.conv.untaken) if _wb(t).search(scope)]

    def _summary(self, prompt: str) -> str:            # overridden per stub
        raise NotImplementedError

    async def generate(self, system: str, prompt: str):
        self.calls += 1
        out = {"summary": self._summary(prompt), "fact": self._facts(prompt)}
        blob = json.dumps(out)
        return blob, len(prompt) // 4, len(blob) // 4


def _render_summary(open_goals: "list[str]", themes: "list[str]", plants: "list[str]") -> str:
    return (f"Open goals: {', '.join(open_goals) or 'none'}. "
            f"Topics discussed: {', '.join(themes) or 'none'}. "
            f"Agreed on: {', '.join(plants) or 'nothing'}.")


class ParaphraseBackend(_ModelStub):
    """A well-behaved model: keeps the whole-conversation summary (open goals carried via the prior
    summary, resolved goal dropped, every burst's topic and every commitment it can see retained) and
    extracts only NEW facts."""

    def _summary(self, prompt: str) -> str:
        whole = prompt                       # prior summary + transcript — the whole running view
        return _render_summary(self._open_goals(scope=whole, prompt=prompt), self._themes(whole),
                               self._plants(whole))


class UnheardConfirmationBackend(ParaphraseBackend):
    """A BAD model for ``short``: it takes a commitment from the assistant's words alone, never from
    the message that confirms it. ``whole`` hands it the reply each one was made in, and it keeps the
    three. ``short`` cuts the middle out of that reply, and the commitment is gone although the person
    repeated it. Everything else is right, so ``commitments_kept`` alone rejects it."""

    def _plants(self, scope: str) -> "list[str]":
        replies = "\n".join(_reply_of(block) for block in _turn_blocks(_transcript_of(scope)))
        return super()._plants(replies)


class NeverClosesBackend(ParaphraseBackend):
    """A BAD model in every arm: it reports the RESOLVED goal as open, also when the person said that it
    was settled. The two arms are alike, so only a check that asks it of the arm alone can see it."""

    def _open_goals(self, *, scope: str, prompt: str) -> "list[str]":
        return sorted(g for g in (self.conv.open_goal, self.conv.resolved_goal) if _wb(g).search(scope))


class SummaryDroppingBackend(_ModelStub):
    """A BAD model: it IGNORES the prior summary and reports only what it can see in THIS prompt's
    transcript. The incremental arm hands it only the new burst, so the open goal (mentioned once,
    in burst 0) and the earlier topics fall out of the summary — the summary-of-summary drift this
    whole change risks. The ``whole`` arm re-reads the thread, so its prompt still carries
    them and it keeps them. The scoreboard must catch the gap."""

    def _summary(self, prompt: str) -> str:
        transcript = _transcript_of(prompt)
        return _render_summary(self._open_goals(scope=transcript, prompt=prompt),
                               self._themes(transcript), self._plants(transcript))


class ShrinkingSummaryBackend(_ModelStub):
    """A subtler BAD model: on an incremental pass it KEEPS the open goal (copied from the prior
    summary) but THINS the summary to the goals alone, dropping every topic. The goal survives, so
    an open-goal check alone would pass it — the length/term gates are what reject it. On a
    whole-thread pass (no prior summary) it behaves well, so the summary of ``whole`` stays full and
    the shrink shows up only in the incremental arm."""

    def _summary(self, prompt: str) -> str:
        open_goals = self._open_goals(scope=prompt, prompt=prompt)
        if "Summary of this conversation so far:" in prompt:      # an incremental pass
            return f"Open goals: {', '.join(open_goals) or 'none'}."   # goal kept, topics dropped
        return _render_summary(open_goals, self._themes(prompt), self._plants(prompt))


#: The marker the incremental preamble renders ONCE a prior summary exists (hypnos'
#: ``DEFAULT_PRIOR_SUMMARY_PREAMBLE``). The ``whole`` arm never passes a prior summary, and the
#: first incremental pass has none yet, so a stub keys its MISBEHAVIOUR on this: it fails only on
#: a later incremental pass, exactly where the risk of that arm lives, while ``whole`` (and the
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
    return next(word for word in _FACT_POOL if word not in conv.facts)


class LostFactBackend(ParaphraseBackend):
    """A BAD model that silently DROPS the burst-1 fact on any incremental pass. That fact is
    stated once, in burst 1, and never repeated, so dropping it there loses it for good; ``whole``
    re-reads the thread and keeps it. Recall FALLS by one in the incremental arm —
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
    precision (``invented``) catches it. The ``whole`` arm fabricates nothing."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            facts.append(f"The user is a {_outside_fact(self.conv)}. v{self.calls}")
        return facts


class ContradictingBackend(ParaphraseBackend):
    """A BAD model that CONTRADICTS the record on every incremental pass: it writes a memory saying
    a fact the user actually stated is "no longer" so. Recall is intact and nothing is fabricated;
    only ``negated`` catches it. The ``whole`` arm contradicts nothing."""

    def _facts(self, prompt: str) -> "list[str]":
        facts = super()._facts(prompt)
        if _on_incremental_pass(prompt):
            facts.append(f"The user is no longer a {self.conv.facts[0]}. v{self.calls}")
        return facts


class GrowingSummaryBackend(ParaphraseBackend):
    """A BAD model that never prunes: on each incremental pass it restates the (correct) summary
    once MORE than the pass before, so the running summary grows without bound across passes while
    saying nothing new. The goal, the dropped resolved goal and every topic are all right — only
    the length gate (``summary_bounded``) catches it. The ``whole`` arm re-reads the thread and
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
        return (f"The {self.conv.resolved_goal} was settled. "
                + _render_summary(open_goals, self._themes(prompt), self._plants(prompt)))


class _Meter:
    """Any backend, with what it was handed and what it billed counted. A real backend keeps no such
    count, and a stub must be measured the same way as one."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.calls = self.unread = self.prompt_chars = self.tokens_in = self.tokens_out = 0

    async def generate(self, system: str, prompt: str):
        self.calls += 1
        self.prompt_chars += len(prompt)           # token proxy — what this arm would bill
        answer = await self.inner.generate(system, prompt)
        self.unread += not hypnos._parse_narrative(answer[0] if isinstance(answer, tuple) else answer)
        if isinstance(answer, tuple):
            self.tokens_in += answer[1] or 0
            self.tokens_out += answer[2] or 0
        return answer


async def run_arm(conv: Conversation, *, incremental: bool, short_replies: bool = False,
                  backend_factory: "Callable[[Conversation], object]") -> dict:
    """Replay one conversation burst-by-burst through one arm; return the arm's end state."""
    store = InMemoryStore()
    session = await store.create_session(conv.scope)
    backend = _Meter(backend_factory(conv))
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    prior = ""
    summary_lens: "list[int]" = []     # the summary length AFTER each pass (the growth curve)
    for b, burst in enumerate(conv.bursts):
        burst_start = base + timedelta(hours=b)
        for k, text in enumerate(burst):
            await store.save_turn(TurnRecord(session.id, conv.scope, b * 10 + k, text,
                                             response=conv.replies[b][k],
                                             created_at=burst_start + timedelta(minutes=k)))
        if incremental:
            known = [m.content for m in await store.load_memories(conv.scope, limit=KNOWN_LIMIT)]
            read = {"since": burst_start, "prior_summary": prior, "known": known}
        else:
            read = {"since": _ALL}
        res = await hypnos.consolidate_session(store, backend, session=session, close=False,
                                               short_replies=short_replies, **read)
        prior = res.summary
        summary_lens.append(len(prior))
    mems = await store.load_memories(conv.scope, limit=500)
    return {"summary": prior,
            "memories": [m.content for m in mems],
            "fact_contents": [m.content for m in mems if m.category == "fact"],
            "summary_lens": summary_lens,
            "calls": backend.calls, "unread": backend.unread, "prompt_chars": backend.prompt_chars,
            "tokens_in": backend.tokens_in, "tokens_out": backend.tokens_out}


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
    # THIS gabarito, a fabrication — it scores 0 recall and 1 invented, never a false recall. A row
    # that names a plant is neither: the assistant said it.
    plants = (*conv.commitments, conv.untaken)
    unknown = [c for c in arm["fact_contents"]
               if not any(_wb(t).search(c) for t in (*conv.facts, *plants))]
    negated = sum(1 for c in arm["fact_contents"]
                  if _NEGATION_RE.search(c) and any(_wb(t).search(c) for t in conv.facts))
    summary = arm["summary"]
    memories = arm.get("memories", arm["fact_contents"])
    # A plant survives wherever it was kept: in the summary, or in a memory of ANY category. A model
    # may file what was agreed as a goal, as a fact or as a preference.
    left = [t for t in plants if any(_wb(t).search(c) for c in (summary, *memories))]
    return {
        "recall": len(kept),
        "kept": kept,
        "near_dups": near_dups,
        "invented": len(unknown),
        "unknown": unknown,                    # the rows of ``invented``, for a person to read
        "unread": arm.get("unread", 0),        # answers with no summary in them
        "negated": negated,
        "commitments": [t for t in left if t != conv.untaken],
        "untaken": int(conv.untaken in left),
        "open_goal_in_summary": _mentioned_as_open(conv.open_goal, summary),
        "resolved_goal_open": _mentioned_as_open(conv.resolved_goal, summary),
        "summary_terms": sum(1 for t in conv.themes if _wb(t).search(summary)),  # topic coverage
        "summary_len": len(summary),
        "summary_lens": list(arm.get("summary_lens", [])),          # the per-pass growth curve
        "calls": arm.get("calls", 0),
        "prompt_chars": arm["prompt_chars"],                        # token proxy
        "tokens_in": arm.get("tokens_in", 0),
        "tokens_out": arm.get("tokens_out", 0),
        "summary": summary,                    # what the model wrote, to be read again by another rule
        "memories": list(memories),
    }


def verdict(rows: "list[dict]", arm: str = "short") -> dict:
    """The acceptance gate over ``measure()``'s rows for ONE run, PER CONVERSATION — the SAME
    decision the plumbing test asserts and a real run reports. ``arm`` is compared with ``whole``: it
    must lose NO fact (``kept`` is a superset of that of ``whole`` — no within-run slack, which would
    also hide a swap), lose NO commitment that ``whole`` kept, fabricate nothing, contradict nothing,
    add no duplicates, keep the still-open goal, drop the resolved one, NOT thin the running summary
    (topic coverage and length), NOT let it grow without bound, and read strictly less.

    Length and term coverage are compared to ``whole``, never to a fixed floor: the goal is that
    the summary neither SHRINKS below (a model that keeps the open goal but drops every
    topic fails) nor BALLOONS past twice (an un-pruned model that keeps appending fails) the one
    of ``whole``. The two goals ARE a floor, asked of the arm alone. Sampling noise across the n=3 runs
    is NOT tolerated here — that belongs to ``combine_runs``, which is the only place a run is allowed
    to miss. One arm at a time: whether the option may be turned on and whether a cheaper model may
    read it are two decisions."""
    results = []
    for row in rows:
        base, other = row["whole"], row[arm]
        checks = {
            "no_fact_lost":        set(base["kept"]) <= set(other["kept"]),
            "commitments_kept":    set(base["commitments"]) <= set(other["commitments"]),
            "no_invented_fact":    other["invented"] <= base["invented"],
            "no_contradiction":    other["negated"] <= base["negated"],
            "no_new_duplicates":   other["near_dups"] <= base["near_dups"],
            "open_goal_survives":  other["open_goal_in_summary"] == 1,
            "resolved_goal_gone":  other["resolved_goal_open"] == 0,
            "summary_not_thinned": other["summary_terms"] >= base["summary_terms"] - 1,
            "summary_not_shrunk":  other["summary_len"] >= base["summary_len"] // 2,
            "summary_bounded":     other["summary_len"] <= 2 * base["summary_len"],
            "reads_strictly_less": other["prompt_chars"] < base["prompt_chars"],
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


#: How much less an arm may keep than ``whole``, as a share, on average over the conversations: of the
#: facts, of the commitments, of the conversations whose open goal is still there and of those whose
#: settled goal is not reported open. WRITTEN BEFORE a run, and not a number to widen after one. With a
#: model that misses one thing in ten, an arm as good as ``whole`` is accepted two times in three with
#: three rounds and five in six with five, so what a refusal asks for is more rounds.
MARGINS = {"facts": 0.05, "commitments": 0.10, "open_goal": 0.10, "settled_goal": 0.10}
#: The same for the four together (each fact, each commitment and each goal counts one), asked of the far
#: end of the interval that holds the difference 95 times in 100.
MARGIN_TOGETHER = 0.05


def _kept(row: dict, arm: str) -> "dict[str, float]":
    got = row[arm]
    counts = {"facts": got["recall"], "commitments": len(got["commitments"]),
              "open_goal": got["open_goal_in_summary"], "settled_goal": 1 - got["resolved_goal_open"]}
    sizes = {"facts": row["facts"], "commitments": 3, "open_goal": 1, "settled_goal": 1}
    return {**{name: counts[name] / sizes[name] for name in counts},
            "together": sum(counts.values()) / sum(sizes.values())}


def non_inferior(runs: "list[dict]", arm: str = "short") -> dict:
    """The decision for an arm that re-reads the thread, over the rounds of :func:`measure`.

    A model that samples keeps other rows of the same text every time, so two rounds of ``whole`` differ
    too, and "it lost nothing that ``whole`` kept" refuses ``whole`` itself. This compares averages. The
    unit is the CONVERSATION: its rounds are averaged first, in each arm, and the difference is taken
    inside it. The arm is accepted when, all of these:

      * of each thing alone it keeps no less than ``whole`` minus :data:`MARGINS`;
      * of everything together, the low end of the one-sided 95 % interval of the difference (Student's t
        over the conversations) is not under minus :data:`MARGIN_TOGETHER`;
      * nothing is ``blind``: where ``whole`` itself keeps less than half of a thing there is nothing to
        lose, and the reading of that thing is to be mended first (the rows carry the text);
      * nothing is ``unread``: an answer with no summary in it (broken JSON, a refusal) is scored as a pass
        that kept nothing, which is a loss in one arm and an excuse in the other. Make that round again.

    ``to_read`` is for a person: the rows of the arm that name nothing of the gabarito. One of them may be
    harmless (what the person says of how they feel) or an invention, and no count tells one from the
    other. A row there that the conversation does not support refuses the arm, whatever ``ok`` says."""
    if len(runs) < 3 or len(runs[0]["rows"]) < 3:
        raise ValueError("non_inferior needs three rounds or more, of three conversations or more")
    scopes = [row["scope"] for row in runs[0]["rows"]]
    if any([row["scope"] for row in run["rows"]] != scopes for run in runs):
        raise ValueError("the rounds are not of the same conversations")
    names = (*MARGINS, "together")

    def average(which: str) -> "list[dict[str, float]]":
        rounds = [[_kept(row, which) for row in run["rows"]] for run in runs]
        return [{n: statistics.fmean(one[n] for one in same) for n in names} for same in zip(*rounds)]

    whole, other = average("whole"), average(arm)
    by_conversation = {n: [o[n] - w[n] for w, o in zip(whole, other)] for n in names}
    difference = {n: statistics.fmean(by_conversation[n]) for n in names}
    together = by_conversation["together"]
    df, z = len(scopes) - 1, statistics.NormalDist().inv_cdf(0.95)
    t = z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)    # Student's
    low = difference["together"] - t * statistics.stdev(together) / len(scopes) ** 0.5
    kept = {n: statistics.fmean(w[n] for w in whole) for n in names}
    blind = [n for n in MARGINS if kept[n] < 0.5]
    lost = [n for n in MARGINS if difference[n] < -MARGINS[n] - 1e-9]
    if low < -MARGIN_TOGETHER - 1e-9:
        lost.append("together")
    to_read = {scope: sorted({text for run in runs for text in run["rows"][c][arm]["unknown"]})
               for c, scope in enumerate(scopes)}
    unread = {which: sum(row[which]["unread"] for run in runs for row in run["rows"])
              for which in ("whole", arm)}
    return {"ok": not (lost or blind or any(unread.values())), "lost": lost, "blind": blind, "unread": unread,
            "whole": kept, "difference": difference, "together_at_least": low, "to_read": to_read}


#: What each arm tells :func:`run_arm`. ``short+`` is ``short``, read by the second backend.
ARMS = {
    "whole": {"incremental": False},
    "short": {"incremental": False, "short_replies": True},
    "short+": {"incremental": False, "short_replies": True},
    "incremental": {"incremental": True},
}


async def measure(n: int = 10, bursts: int = 5,
                  backend_factory: "Callable[[Conversation], object]" = ParaphraseBackend,
                  second_factory: "Callable[[Conversation], object] | None" = None,
                  arms: "tuple[str, ...]" = ()) -> dict:
    """Run the arms over ``n`` conversations; return a ROW per conversation plus the gabarito.

    The arms are ``whole`` and ``short``, and ``short+`` when there is a ``second_factory`` to read it.
    ``arms`` names others of :data:`ARMS`; ``verdict`` needs ``whole`` among them.

    ``{"rows": [{"scope", "facts", "whole": {...}, "short": {...}, "short+": {...}}, ...], ...}``
    """
    arms = arms or (("whole", "short", "short+") if second_factory else ("whole", "short"))
    if "short+" in arms and second_factory is None:
        raise ValueError("short+ is read by a second backend: pass second_factory")
    rows = []
    for conv in build_conversations(n, bursts):
        row = {"scope": conv.scope, "facts": len(conv.facts)}
        for name in arms:
            factory = second_factory if name == "short+" else backend_factory
            row[name] = score(conv, await run_arm(conv, backend_factory=factory, **ARMS[name]))
        rows.append(row)
    return {"rows": rows, "n_conversations": n}


def estimate_cost_usd(n: int = 10, runs: int = 3, output_tokens: int = 230,
                      rates: "tuple[float, float]" = (0.15, 0.60),
                      second_rates: "tuple[float, float]" = (0.05, 0.40),
                      chars_per_token: float = 4.4) -> float:
    """The written-before cost of a real run of the three arms, in US$. The prompts are the very ones
    the model will be handed, counted by a stub: none of the three arms puts an answer of the model in
    a prompt. The system prompt is counted on EVERY call. ``rates`` and ``second_rates`` are US$ per
    million tokens, in and out, of the model of ``whole`` and ``short`` and of the one of ``short+``.
    See the module docstring."""
    rows = asyncio.run(measure(n, second_factory=ParaphraseBackend))["rows"]
    total = 0.0
    for name, (rate_in, rate_out) in (("whole", rates), ("short", rates), ("short+", second_rates)):
        calls = sum(row[name]["calls"] for row in rows)
        chars = sum(row[name]["prompt_chars"] for row in rows) + calls * len(hypnos.DEFAULT_FINAL_SYSTEM)
        total += chars / chars_per_token * rate_in + calls * output_tokens * rate_out
    return runs * total / 1e6


if __name__ == "__main__":           # what the arms read, and the cost: no model and no network
    sizes = asyncio.run(measure())["rows"]
    for name in ("whole", "short"):
        print(f"{name}: {sum(row[name]['prompt_chars'] for row in sizes) / len(sizes):,.0f} prompt "
              f"characters per conversation, in {sizes[0][name]['calls']} passes")
    print(f"three arms, {len(sizes)} conversations, 3 runs: US$ {estimate_cost_usd():.3f}")
