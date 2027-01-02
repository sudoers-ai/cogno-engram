"""
cogno_engram.hypnos — sleep-time memory consolidation (3-tier).

Named for Hypnos, the god of sleep: consolidation runs while a session "sleeps"
(idle/closing), turning episodic turns into semantic long-term memories. As with
the rest of the project, **engram provides the steps, the host runs the loop** —
there is no daemon here. The host's worker calls these functions on its own
cadence (and owns billing the LLM cost).

Three complementary tiers (ported from the parent's ConsolidationManager):

  * Tier 1 — ``micro_consolidate``  : synchronous, per-turn, **LLM-free**
                                       (goal transitions, sentiment spikes,
                                       PII leaks, new-domain interest).
  * Tier 2 — ``periodic_consolidate``: async, every N turns, LLM extraction
                                       (+ optional KG relation extraction).
  * Tier 3 — ``consolidate_session`` : async, on session close/idle, holistic
                                       LLM pass (+ feedback-driven KG pruning).

Tiers 2 and 3 take a ``cogno_synapse`` ``LLMBackend`` and (optionally) an
``Embedder``, both **duck-typed and host-injected** — engram never imports
cogno-synapse at runtime. The backend is called as
``await backend.generate(system, prompt) -> (text, tokens_in, tokens_out)``;
the embedder as ``await embedder.embed(text) -> list[float]``.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from cogno_engram.folding import fold_label, squeeze_label
from cogno_engram.ports import KnowledgeGraph, MemoryStore
from cogno_engram.relations import EdgeCandidate, EdgeDecision
from cogno_engram.types import (
    AUDIENCE_UNCLASSIFIED,
    EDGE_ACCEPTED,
    EDGE_PROPOSED,
    DEFAULT_CONFIDENCE,
    VALID_NODE_TYPES,
    GraphEdge,
    GraphNode,
    MemoryRecord,
    Session,
    SessionSummary,
    TurnRecord,
)
from cogno_engram.write_loss import scope_digest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from cogno_synapse import Embedder, LLMBackend

    from cogno_engram.origins import Origins

logger = logging.getLogger("cogno_engram.hypnos")


# ── Prompts (defaults; every consolidation fn accepts overrides) ──────────────

DEFAULT_PERIODIC_SYSTEM = """You are a memory analyst. Given a batch of recent \
conversation turns, extract NEW, durable insights about the user.

Return ONLY a JSON object (use empty lists if nothing new):
{
  "preference": ["new preference"],
  "fact": ["new fact about the user"],
  "goal": ["updated or new goal"],
  "behavior": ["communication pattern observed"]
}

Rules:
- Only NEW information that generalises beyond a single turn; look for patterns.
- One concise sentence per item.
- Respond with the JSON object only."""

DEFAULT_PERIODIC_PROMPT = "Analyse these {count} recent turns and extract new insights:\n\n{transcript}"

DEFAULT_FINAL_SYSTEM = """You are a memory analyst. Given a COMPLETE conversation \
transcript, extract durable structured memories about the user.

Return ONLY a JSON object (use empty lists if nothing found):
{
  "summary": "2-3 sentence recap: what was discussed, what was resolved, what was left open",
  "preference": ["..."],
  "fact": ["name, location, profession, relationships..."],
  "goal": ["things the user wanted but did not finish"],
  "behavior": ["how they communicate"]
}

Rules for "summary": topics and outcomes only — NO exact dates, times, amounts or \
identifiers (those must come from live data, never from a recap).

Respond with the JSON object only."""

DEFAULT_FINAL_PROMPT = "Analyse this complete conversation ({turn_count} turns):\n\n{transcript}"

#: Used in place of the final prompt when a PRIOR SUMMARY is present: the turns shown are only the
#: NEW ones since that summary, so the framing says so rather than claiming a complete transcript.
#: With only `known` (a first pass that has no prior summary yet) the turns ARE the whole
#: conversation so far, so the historical "complete conversation" line stands unchanged.
DEFAULT_INCREMENTAL_PROMPT = "Analyse these {turn_count} new turns:\n\n{transcript}"

# ── Incremental Tier-3 preamble (opt-in) ──────────────────────────────────────
# These two blocks are the ONLY new bytes a model reads when Tier 3 runs incrementally
# (`since` + `prior_summary`/`known`). They render ONLY when the caller passes a non-empty
# `prior_summary` or `known`; with both absent the final prompt is byte-for-byte the historical
# one, so existing prompt digests hold and nothing changes until a host opts in. Keep them
# MINIMAL: a prompt does not grow by a byte without a deliberate change.
DEFAULT_PRIOR_SUMMARY_PREAMBLE = (
    "Summary of this conversation so far:\n{prior_summary}\n\n"
    "Below are only the turns SINCE that summary. In \"summary\", revise it to still cover the "
    "whole conversation, keeping anything still open; extract only NEW memories.\n\n"
)
DEFAULT_KNOWN_PREAMBLE = (
    "Already recorded (do not repeat these unless the new turns change them):\n{known}\n\n"
)

#: A ``known`` item is capped here before it renders as a ``- `` bullet, so one item cannot crowd
#: out the turns the pass is actually about.
_KNOWN_ITEM_MAX = 300

#: What ``consolidate_session(short_replies=True)`` hands the model of a long assistant reply: its
#: first ``REPLY_HEAD`` characters and its last ``REPLY_TAIL``, each with the rest of the sentence it
#: stops in, up to ``REPLY_SENTENCE`` characters more. The replies of the last ``WHOLE_REPLIES`` turns
#: are never cut.
REPLY_HEAD = 200
REPLY_TAIL = 100
REPLY_SENTENCE = 120
WHOLE_REPLIES = 2

#: Stands where the middle of a cut reply was. The model is told of the cut by this and nothing else.
_REPLY_CUT = " […] "

#: Where a sentence or a line ends, in any language: a mark that ends one, with white space after it
#: (so not the ones inside "1.250,00", "14.30" or a link), a full-width mark, or a line break.
_SENTENCE_END = re.compile(r"[.!?…؟۔।][\"'”’»)\]*_]{0,3}(?=\s)|[。！？]|\n")


def _known_line(item: str) -> str:
    """One ``known`` item, safe to render as a ``- `` bullet: whitespace collapsed to single
    spaces (a multi-line item cannot break the list or imitate a header) and length capped."""
    return " ".join(item.split())[:_KNOWN_ITEM_MAX]

DEFAULT_RELATION_SYSTEM = """You extract a knowledge graph from a conversation. \
Return ONLY JSON:
{
  "nodes": [{"label": "José", "type": "PERSON"}],
  "edges": [{"source": "José", "target": "Rex", "relation": "OWNS", "confidence": 0.9}]
}
Allowed node types: PERSON, ANIMAL, PLACE, ORG, CONCEPT, OBJECT, EVENT.
Respond with the JSON object only."""

DEFAULT_RELATION_PROMPT = "Extract entities and relations from this conversation:\n\n{transcript}"


# ── Tier 1 — micro (deterministic, LLM-free) ──────────────────────────────────

#: The six sentences ``micro_consolidate`` writes, one name for each; after a colon comes the goal, the
#: kinds of data or the domain. They are STORED text, and the text is part of the key of a memory: with
#: one of them changed, a fact already recorded is recorded again beside itself, and
#: ``cogno_engram.recall.tidy``, which reads these names, no longer knows the rows there are.
STARTED_GOAL = "Started goal: "
COMPLETED_GOAL = "Completed goal: "
ABANDONED_GOAL = "Abandoned goal: "
BECAME_FRUSTRATED = "User became frustrated."
EXPOSED_PII = "User exposed PII: "
INTERESTED_IN_DOMAIN = "Interested in domain: "


def only_counts(content: str) -> bool:
    """Whether this is a sentence that ``micro_consolidate`` writes only to count: a domain somebody asked
    about, a kind of personal data, a frustration. Only its own sentences are: «Interested in domain-driven
    design» is not."""
    return content == BECAME_FRUSTRATED or content.startswith((EXPOSED_PII, INTERESTED_IN_DOMAIN))


def micro_consolidate(turn: TurnRecord, prev: Optional[TurnRecord] = None) -> list[MemoryRecord]:
    """Tier 1 — deterministic, LLM-free consolidation of a single turn.

    Reads the flat cognition signals the host mapped onto the turn (goal /
    goal_status / sentiment / domains / pii_types) and emits memories for the
    structural changes since the previous turn. Pure and cheap — same nature as
    cogno-anima's ID/Drift heuristics, but it writes I/O so it lives here.

    On an ``ABANDONED`` turn, ``prev.goal`` must be the goal that was active BEFORE this turn: it
    names the abandoned goal (``turn.goal`` is already the new one). Without it nothing is said.
    """
    mems: list[MemoryRecord] = []
    scope = turn.scope

    if turn.goal and turn.goal_status:
        changed = prev is None or prev.goal != turn.goal or prev.goal_status != turn.goal_status
        if changed:
            status = turn.goal_status.upper()
            if status == "NEW":
                mems.append(MemoryRecord(scope, "goal", f"{STARTED_GOAL}{turn.goal}",
                                         DEFAULT_CONFIDENCE["goal_started"],
                                         first_heard_by=turn.voiced_by))
            elif status == "COMPLETED":
                mems.append(MemoryRecord(scope, "goal", f"{COMPLETED_GOAL}{turn.goal}",
                                         DEFAULT_CONFIDENCE["goal_completed"],
                                         first_heard_by=turn.voiced_by))
            elif status == "ABANDONED":
                # The goal that was ABANDONED is the PREVIOUS turn's, not this one's.
                # By the time the router reports ABANDONED it has already switched the
                # turn's `goal` to the NEW objective, so `turn.goal` here names what the
                # user just moved TO, not what they left. The abandoned name must come
                # from `prev.goal`. With no known previous turn, or a blank previous
                # goal, or a previous goal identical to the new one, the thing abandoned
                # is not a fact we hold — and a fact we do not know, we do not write
                # (rather than record "abandoned <the new goal>", which a later recall
                # could surface to the user as a memory).
                if prev is not None and prev.goal and prev.goal != turn.goal:
                    mems.append(MemoryRecord(scope, "goal", f"{ABANDONED_GOAL}{prev.goal}",
                                             DEFAULT_CONFIDENCE["goal_abandoned"],
                                             first_heard_by=turn.voiced_by))

    if turn.sentiment.upper() == "FRUSTRATED" and (prev is None or prev.sentiment.upper() != "FRUSTRATED"):
        mems.append(MemoryRecord(scope, "sentiment", BECAME_FRUSTRATED,
                                 DEFAULT_CONFIDENCE["sentiment"],
                                 first_heard_by=turn.voiced_by))

    if turn.pii_types:
        mems.append(MemoryRecord(scope, "pii", f"{EXPOSED_PII}{', '.join(turn.pii_types)}",
                                 DEFAULT_CONFIDENCE["pii"],
                                 first_heard_by=turn.voiced_by))

    prev_domains = set(prev.domains) if prev else set()
    for domain in turn.domains:
        if domain not in prev_domains:
            mems.append(MemoryRecord(scope, "preference", f"{INTERESTED_IN_DOMAIN}{domain}",
                                     DEFAULT_CONFIDENCE["preference"],
                                     first_heard_by=turn.voiced_by))

    return mems


# ── shared helpers for the LLM tiers ──────────────────────────────────────────

async def _generate(backend: Any, system: str, prompt: str) -> str:
    resp = await backend.generate(system, prompt)
    return resp[0] if isinstance(resp, tuple) else resp


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _sole_voice(turns: "Sequence[TurnRecord]") -> str:
    """The one persona that spoke across these turns, or ``""`` when that is not a fact.

    The LLM tiers summarise a WHOLE SESSION, so unlike Tier 1 there is no single turn to read
    the voice from — and a session can change persona partway. Blank is returned whenever the
    turns disagree (or nobody recorded a voice), because ``first_heard_by`` is a field readers
    are meant to trust: picking the session's first or last persona would put a guess in it,
    and a guess is worse here than the honest "unknown" the column defaults to.

    So attribution is COMPLETE for Tier 1 and PARTIAL above it, by construction.

    **A blank turn counts AGAINST the answer, and that is the case this predicate was originally
    silent about.** Skipping the blanks would make ``[secretary, ""]`` answer ``secretary`` — a
    claim about the turn NOBODY RECORDED, which could as easily have been the bookkeeper. That is
    the same guess this function exists to refuse, arriving through a gap in the definition rather
    than through a choice: a predicate that answers the pure case and was never asked about the
    mixed one is not defined, it is UNDEFINED, and the next reader takes the pure answer for the
    rule.

    Blank is UNKNOWN, never ABSENT. One unrecorded turn is enough to make "this session had one
    voice" unprovable, so the honest answer is "".
    """
    voices = {t.voiced_by for t in turns}
    return next(iter(voices)) if len(voices) == 1 and all(voices) else ""


def _parse_memories(text: str, scope: str, confidence: float,
                    first_heard_by: str = "") -> list[MemoryRecord]:
    """Parse a ``{category: [item, ...]}`` JSON object into MemoryRecords.

    Tolerant: malformed JSON yields no memories (consolidation must not crash the
    host's background worker over a bad generation).
    """
    try:
        data = json.loads(_strip_fence(text))
    except (json.JSONDecodeError, ValueError):
        logger.warning("stage=hypnos event=parse_failed kind=memories scope_sha=%s",
                       scope_digest(scope))
        return []
    if not isinstance(data, dict):
        logger.warning("stage=hypnos event=parse_failed kind=memories reason=not_object "
                       "scope_sha=%s", scope_digest(scope))
        return []
    out: list[MemoryRecord] = []
    for category, items in data.items():
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, str) and item.strip():
                out.append(MemoryRecord(scope, str(category), item.strip(), confidence,
                                        first_heard_by=first_heard_by))
    return out


def _parse_narrative(text: str) -> str:
    """The optional ``"summary"`` string from the Tier-3 JSON (narrative session recap).

    Tolerant like ``_parse_memories``: malformed JSON or a missing/non-string key
    yields ``""`` (callers fall back to the stats line)."""
    try:
        data = json.loads(_strip_fence(text))
    except (json.JSONDecodeError, ValueError):
        return ""
    summary = data.get("summary") if isinstance(data, dict) else None
    return summary.strip() if isinstance(summary, str) else ""


def _transcript(turns: list[TurnRecord]) -> str:
    lines = []
    for t in turns:
        goal = f" [goal: {t.goal}]" if t.goal else ""
        lines.append(f"Turn {t.turn_n}: {t.user_input}\n  sentiment={t.sentiment or 'NEUTRAL'} "
                     f"domains={t.domains}{goal}\n  assistant: {t.response}")
    return "\n".join(lines)


def _between_words(text: str, at: int, step: int) -> int:
    """``at``, or the nearest place between two words up to 40 characters before it (``step`` -1) or
    after it (+1). White space with a digit on each side ("1 250,00", a phone number) is inside one."""
    for i in range(at, at + 41 * step, step):
        if text[i - 1].isspace() or text[i].isspace():
            space = i - 1 if text[i - 1].isspace() else i
            if not (text[space - 1].isdigit() and text[space + 1:space + 2].isdigit()):
                return i
    return at


def _short_reply(reply: str) -> str:
    """The two ends of a long reply, with nothing of a sentence left out of the one it is in.

    A cut inside a sentence says something else: "it cannot be moved" ends in "be moved", and the
    end of "R$ 1.250,00" is "250,00". So each end goes on to where its sentence ends or begins. Where
    that is further than :data:`REPLY_SENTENCE` it stops between two words, and in a text with no
    white space, at the character.
    """
    if len(reply) <= REPLY_HEAD + len(_REPLY_CUT) + REPLY_TAIL:
        return reply
    ends = [found.end() for found in _SENTENCE_END.finditer(reply)]
    tail_at = len(reply) - REPLY_TAIL
    head = next((e for e in ends if REPLY_HEAD <= e <= REPLY_HEAD + REPLY_SENTENCE), None)
    tail = next((e for e in reversed(ends) if tail_at - REPLY_SENTENCE <= e <= tail_at), None)
    head = _between_words(reply, REPLY_HEAD, -1) if head is None else head
    tail = _between_words(reply, tail_at, 1) if tail is None else tail
    if tail - head <= len(_REPLY_CUT):
        return reply
    return reply[:head].rstrip(" ") + _REPLY_CUT + reply[tail:].lstrip(" ")


def _short_transcript(turns: list[TurnRecord]) -> str:
    """The turns as ``consolidate_session(short_replies=True)`` reads them.

    Beside :func:`_transcript`, a long reply is cut to its two ends (:func:`_short_reply`) and the
    line of the sentiment and the domains is not there. What the person wrote is whole, in every
    turn. The cut looks for the end of a sentence and never for a word, so it is the same in any
    language.
    """
    lines = []
    cut_before = len(turns) - WHOLE_REPLIES
    for i, t in enumerate(turns):
        goal = f" [goal: {t.goal}]" if t.goal else ""
        reply = t.response or ""
        if i < cut_before:
            reply = _short_reply(reply)
        lines.append(f"Turn {t.turn_n}: {t.user_input}{goal}\n  assistant: {reply}")
    return "\n".join(lines)


async def _embed_and_save(store: MemoryStore, mems: list[MemoryRecord], embedder: Any,
                          origins: "Optional[Origins]" = None, turns: Sequence[TurnRecord] = (),
                          notes: bool = False) -> None:
    """Save what a pass found in ``turns``. Each memory leaves with the id of its row, and with a link to those
    turns when there is an ``origins`` to write it. ``notes``: the model was handed more than the turns."""
    read = None
    if origins is not None:
        from cogno_engram.origins import READ_SET, READ_WITH_NOTES, TurnsRead     # which reads this module
        read = TurnsRead.of(turns, READ_WITH_NOTES if notes else READ_SET)
    for m in mems:
        if embedder is not None:
            vec = await embedder.embed(m.content)
            m.embedding = vec or None
        if origins is None:
            await store.save_memory(m)
        else:
            await origins.keep(store, m, read)
    if origins is not None and mems:
        logger.info("stage=hypnos event=memories_linked scope_sha=%s origin=%d again=%d known=%d unlinked=%d",
                    scope_digest(mems[0].scope), *(origins.outcomes[word] for word in
                                                   ("origin", "again", "known", "unlinked")))


def _node_type(node: dict) -> str:
    """The type of a node the model listed, coerced to one the graph has."""
    ntype = str(node.get("type", "CONCEPT")).upper()
    return ntype if ntype in VALID_NODE_TYPES else "CONCEPT"


async def _extract_relations(kg: KnowledgeGraph, backend: Any, *, scope: str, session_id: str,
                             turns: list[TurnRecord], embedder: Any,
                             system: str, prompt: str,
                             edge_filter: Optional[Callable[[str, str, str], bool]] = None,
                             status: "Union[str, Callable[[str, str, str], str]]" =
                             EDGE_ACCEPTED,
                             audience: str = AUDIENCE_UNCLASSIFIED,
                             node_filter: Optional[Callable[[str], bool]] = None,
                             edge_rule: "Optional[Callable[[EdgeCandidate], Optional[EdgeDecision]]]"
                             = None) -> int:
    """LLM relation extraction → upsert nodes + edges (source_session tagged).

    ``edge_filter(source, target, relation) -> bool`` (optional) vetoes edges before upsert
    — the caller decides which relations are worth persisting (e.g. a host dropping volatile
    domain state that belongs to a live read, not the durable graph). Default keeps all.

    ``node_filter(label) -> bool`` (optional) vetoes labels, before any node is written, and
    ``edge_rule(candidate)`` (optional) decides what each edge becomes. See
    ``periodic_consolidate``."""
    text = await _generate(backend, system, prompt.format(transcript=_transcript(turns)))
    try:
        data = json.loads(_strip_fence(text))
    except (json.JSONDecodeError, ValueError):
        logger.warning("stage=hypnos event=parse_failed kind=relations scope_sha=%s",
                       scope_digest(scope))
        return 0
    if not isinstance(data, dict):
        logger.warning("stage=hypnos event=parse_failed kind=relations reason=not_object "
                       "scope_sha=%s", scope_digest(scope))
        return 0

    # What `edge_rule` is told: each node of the answer, and the type of each end.
    nodes = tuple((str(n["label"]), _node_type(n)) for n in data.get("nodes", []) or []
                  if isinstance(n, dict) and n.get("label"))
    declared: "dict[str, str]" = {}
    for label, kind in nodes:
        declared.setdefault(fold_label(squeeze_label(label)), kind)

    def _decided(src: str, tgt: str, rel: str, conf: float) -> Optional[EdgeDecision]:
        if edge_rule is None:
            return EdgeDecision(src, tgt, rel)
        try:
            decision = edge_rule(EdgeCandidate(
                src, tgt, rel, declared.get(fold_label(squeeze_label(src)), ""),
                declared.get(fold_label(squeeze_label(tgt)), ""), conf, tuple(turns), nodes))
        except Exception as exc:  # noqa: BLE001 — an edge nobody could judge is not written
            logger.warning("stage=hypnos event=edge_rule_failed scope_sha=%s error=%s",
                           scope_digest(scope), type(exc).__name__)
            return None
        return decision if isinstance(decision, EdgeDecision) else None

    def _wanted_edges() -> "Iterator[tuple[EdgeDecision, float]]":
        for edge in data.get("edges", []) or []:
            if not isinstance(edge, dict) or not (edge.get("source") and edge.get("target")
                                                  and edge.get("relation")):
                continue
            src, tgt, rel = str(edge["source"]), str(edge["target"]), str(edge["relation"])
            if node_filter is not None and not (node_filter(src) and node_filter(tgt)):
                continue                      # `upsert_edge` would create the vetoed endpoint
            if edge_filter is not None and not edge_filter(src, tgt, rel):
                continue                      # caller vetoed (e.g. volatile domain state)
            try:
                conf = float(edge.get("confidence", 1.0))
            except (TypeError, ValueError):
                conf = 1.0
            decision = _decided(src, tgt, rel, conf)
            if decision is not None:
                yield decision, conf

    # With a node filter or an edge rule the edges are decided FIRST, because a node is only
    # written when one of them survives to link it. Without either the order is the historical
    # one: nodes, then edges.
    wanted: "Iterable[tuple[EdgeDecision, float]]" = _wanted_edges()
    linked: Optional[set[str]] = None
    if node_filter is not None or edge_rule is not None:
        wanted = list(wanted)
        linked = {fold_label(squeeze_label(end)) for d, _ in wanted for end in (d.source, d.target)}

    for node in data.get("nodes", []) or []:
        if not isinstance(node, dict) or not node.get("label"):
            continue
        if linked is not None and fold_label(squeeze_label(str(node["label"]))) not in linked:
            continue                          # vetoed, or no surviving edge touches it
        gn = GraphNode(scope, str(node["label"]), _node_type(node))
        if embedder is not None:
            gn.embedding = (await embedder.embed(gn.label)) or None
        await kg.upsert_node(gn)

    edges = 0
    for d, conf in wanted:
        # `status` is a value (every edge the same) or a decision PER RELATION. The failure
        # mode lives with the decision, in `_status_rule` — not duplicated here, where a second
        # guard would be a branch the public path can never reach.
        # An `edge_rule` that named a status of its own has decided already.
        st = d.status if d.status is not None else (
            status(d.source, d.target, d.relation) if callable(status) else status)
        await kg.upsert_edge(GraphEdge(scope, d.source, d.target, d.relation,
                                       conf if d.confidence is None else d.confidence,
                                       source_session=session_id, attributes=dict(d.attributes),
                                       status=st, audience=audience))
        edges += 1
    return edges


# ── Tier 2 — periodic (LLM) ───────────────────────────────────────────────────

def _accepts_three(params: "Any") -> bool:
    """Can this signature take three positional arguments?"""
    kinds = [p.kind for p in params.values()]
    if any(k is inspect.Parameter.VAR_POSITIONAL for k in kinds):
        return True
    # A REQUIRED keyword-only parameter is as fatal as a wrong arity: the call site passes three
    # positionals and nothing else, so `lambda s, t, r, *, flag` raises on every single edge.
    if any(p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty
           for p in params.values()):
        return False
    positional = [k for k in kinds if k in (inspect.Parameter.POSITIONAL_ONLY,
                                            inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    required = [p for p in params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty]
    return len(positional) >= 3 and len(required) <= 3


def _status_rule(
    propose: "Union[bool, Callable[[str, str, str], bool]]",
    *,
    scope: str = "",
) -> "Union[str, Callable[[str, str, str], str]]":
    """`propose_relations` (bool or predicate) → what `_extract_relations` should stamp.

    A bool keeps the original meaning exactly (every edge the same), so nothing changes for a
    host that never passes a predicate. A callable is forwarded, and the per-edge decision plus
    its failure mode live at the single site that applies it.

    ``scope`` is the graph the edges belong to. It only reaches the log, as a digest, so a
    predicate that fails can be traced to a conversation.
    """
    if not callable(propose):
        return EDGE_PROPOSED if propose else EDGE_ACCEPTED

    # Validate the callable ONCE, here, and refuse it loudly. Both mistakes below are silent
    # and identical in effect if left to the per-edge guard: every edge becomes `proposed`,
    # so the host's graph block quietly EMPTIES — which is the regression the opt-in default
    # exists to prevent, arriving through the option meant to avoid it. A wrong predicate is a
    # programming error at wiring time; it must not be discovered as a slow leak in prod.
    # `iscoroutinefunction` is False for an OBJECT whose `__call__` is async, and such an object
    # is just as callable — and just as silently wrong, since the call returns a truthy coroutine.
    if inspect.iscoroutinefunction(propose) or \
            inspect.iscoroutinefunction(getattr(propose, "__call__", None)):
        raise TypeError("propose_relations must be a sync predicate: a coroutine function is "
                        "callable, so every edge would be judged on a truthy coroutine object")
    try:
        params = inspect.signature(propose).parameters
    except (TypeError, ValueError):      # builtins/C callables expose no signature
        params = None
    if params is not None and not _accepts_three(params):
        raise TypeError("propose_relations must take (source, target, relation); got "
                        f"{tuple(params)} — a wrong arity would raise on every edge and hold "
                        "the whole graph for review")

    def _decide(source: str, target: str, relation: str) -> str:
        # A predicate that raises yields `proposed`, never `accepted`: an edge nobody could
        # classify waits for a human rather than being spoken as fact. Defaulting the other way
        # would let one broken classifier publish exactly the class it exists to hold back.
        try:
            hold = propose(source, target, relation)
        except Exception as exc:  # noqa: BLE001 — an unclassifiable edge is held, not lost
            logger.warning("stage=hypnos event=status_predicate_failed error=%s scope_sha=%s",
                           type(exc).__name__, scope_digest(scope))
            return EDGE_PROPOSED
        return EDGE_PROPOSED if hold else EDGE_ACCEPTED

    return _decide


async def periodic_consolidate(
    store: MemoryStore,
    backend: "LLMBackend",
    *,
    scope: str,
    session_id: str,
    batch_n: int = 10,
    embedder: Optional["Embedder"] = None,
    kg: Optional[KnowledgeGraph] = None,
    kg_scope: Optional[str] = None,
    extract_relations: bool = True,
    system: str = DEFAULT_PERIODIC_SYSTEM,
    prompt: str = DEFAULT_PERIODIC_PROMPT,
    confidence: float = DEFAULT_CONFIDENCE["llm"],
    relation_system: str = DEFAULT_RELATION_SYSTEM,
    relation_prompt: str = DEFAULT_RELATION_PROMPT,
    edge_filter: Optional[Callable[[str, str, str], bool]] = None,
    propose_relations: "Union[bool, Callable[[str, str, str], bool]]" = False,
    audience: str = AUDIENCE_UNCLASSIFIED,
    node_filter: Optional[Callable[[str], bool]] = None,
    edge_rule: "Optional[Callable[[EdgeCandidate], Optional[EdgeDecision]]]" = None,
    relation_goal: str = "",
    origins: "Optional[Origins]" = None,
) -> list[MemoryRecord]:
    """Tier 2 — periodic LLM extraction over the last ``batch_n`` (non-disliked) turns.

    Extracts durable memories (embedding + upserting them) and, if a graph is
    given, KG relations tagged with ``session_id`` (for later feedback pruning).
    With ``origins`` (``cogno_engram.origins.Origins``, one for each pass) every memory
    is linked to the last of the turns this pass read. ``None`` links nothing.
    The graph is often shared at a BROADER scope than the memories (e.g. the host
    keeps memories per identity but the knowledge graph per tenant) — pass
    ``kg_scope`` to aim the graph writes there; default is ``scope``.

    ``edge_filter(source, target, relation) -> bool`` (optional) vetoes relations before they
    are persisted — the caller owns the domain judgement of what belongs in the durable graph
    (e.g. dropping volatile state like an appointment/status that a live tool read should own).

    ``node_filter(label) -> bool`` (optional) vetoes LABELS: a price, a date or a generic noun the
    model listed as an entity. A vetoed label is not written as a node, and neither is an edge that
    names it, because writing the edge would create the node. With a filter given, a node is also
    written only when a surviving edge touches it, so no unlinked node is left behind. ``None``
    (the default) writes every node the model listed, linked or not.

    ``edge_rule(candidate) -> EdgeDecision | None`` (optional) decides what each edge BECOMES,
    after ``edge_filter`` let it through: its relation, its direction, its status, its confidence
    and its attributes. It receives an ``EdgeCandidate``, with the node type the model declared for
    each end and the turns the model read. ``None``, anything that is not an ``EdgeDecision`` and an
    exception all mean "not written". A ``relations.RelationVocabulary`` is a rule: the closed list
    of relations a graph accepts. With a rule given, a node is written only when a surviving edge
    touches it, as with ``node_filter``. The status the decision leaves open is still
    ``propose_relations``', asked about the decided relation.

    ``relation_goal`` is text appended to ``relation_system``, verbatim: what this extraction is
    for. It is never put through ``str.format``, so a brace in it is only a brace. Empty (the
    default) leaves the prompt byte for byte as it was.

    ``propose_relations`` writes the extracted edges as ``proposed`` instead of ``accepted``, so
    they wait for a human before a walk can speak them (``KnowledgeGraph.pending_edges`` /
    ``set_edge_status``). **Opt-in, and deliberately so.** An edge here becomes a sentence the
    agent states about a person as if it knew — "your son Pedro" is either a kindness or an
    invention — which argues for review; but flipping the default would, on the next deploy,
    silently empty the graph block of every host already running, with nothing in the logs
    saying why. The host that has somewhere to review them turns it on.

    ``audience`` is stamped on every edge this extraction writes — the CONTACT whose
    conversation it came from, as ``audience_for(identity)``. It defaults to unclassified, and
    that default is a real cost, not a formality: an edge written without it is visible to staff
    and to NOBODY else, so a host that does not pass one gives the contact a graph that never
    mentions their own life. The default is still the safe direction (a missing declaration must
    not become a tenant-wide fact), and the host is the only layer that knows whose turn it is.

    **It also takes a PREDICATE** — ``propose_relations(source, target, relation) -> bool`` —
    because "review everything or review nothing" is the wrong granularity for the thing being
    protected. The edges that become a sentence about a PERSON ("your wife Maria") are a small,
    nameable class; the rest ("the clinic accepts Unimed") are domain facts a walk should keep
    stating. All-or-nothing forces a host to choose between speaking unreviewed claims about
    someone's family and losing its whole knowledge block — and the first host to meet that
    choice took the first option without noticing. The predicate lets proximity wait for a human
    while domain relations stay ``accepted``. Same shape and same seam as ``edge_filter``, which
    already decides per relation what is worth persisting at all.

    **Turning it on does NOT reach rows that are already there.** ``upsert_edge`` only ever
    PROMOTES a status (a review nobody would redo must not expire), so an edge already stamped
    ``accepted`` stays ``accepted`` when the next extraction re-emits it. A host that flips this
    on believing its existing proximity edges now wait for a human is wrong, and wrong in the
    direction that matters: it keeps speaking every one of them. Migrating them is a deliberate
    act — walk the affected nodes and ``set_edge_status(..., "proposed")`` — and there is no
    enumeration shortcut, because ``pending_edges`` lists proposals, which is precisely what
    these are not.
    """
    # Scope the read: session_id is a host-derived uuid5 that can collide across scopes, and the
    # extract below is written back into THIS scope — an un-scoped read would fold another tenant's
    # turns into this tenant's memories.
    turns = [t for t in await store.load_turns(session_id, scope=scope)
             if t.feedback != -1][-batch_n:]
    if not turns:
        return []
    text = await _generate(backend, system, prompt.format(count=len(turns), transcript=_transcript(turns)))
    mems = _parse_memories(text, scope, confidence, _sole_voice(turns))
    await _embed_and_save(store, mems, embedder, origins, turns)
    if extract_relations and kg is not None:
        await _extract_relations(kg, backend, scope=kg_scope or scope, session_id=session_id,
                                 turns=turns, embedder=embedder,
                                 system=(f"{relation_system}\n\n{relation_goal.strip()}"
                                         if relation_goal.strip() else relation_system),
                                 prompt=relation_prompt,
                                 edge_filter=edge_filter,
                                 status=_status_rule(propose_relations, scope=kg_scope or scope),
                                 audience=audience, node_filter=node_filter,
                                 edge_rule=edge_rule)
    logger.info("stage=hypnos tier=2 event=periodic_done turns=%d extracted=%d",
                len(turns), len(mems))
    return mems


# ── Tier 3 — final (LLM) ──────────────────────────────────────────────────────

async def consolidate_session(
    store: MemoryStore,
    backend: "LLMBackend",
    *,
    session: Session,
    kg: Optional[KnowledgeGraph] = None,
    kg_scope: Optional[str] = None,
    embedder: Optional["Embedder"] = None,
    close: bool = True,
    system: str = DEFAULT_FINAL_SYSTEM,
    prompt: str = DEFAULT_FINAL_PROMPT,
    confidence: float = DEFAULT_CONFIDENCE["goal_abandoned"],   # 0.85
    since: Optional[datetime] = None,
    prior_summary: str = "",
    known: Sequence[str] = (),
    short_replies: bool = False,
    origins: "Optional[Origins]" = None,
) -> SessionSummary:
    """Tier 3 — holistic consolidation at session close/idle.

    Loads the turns of a session (dropping disliked ones), runs a holistic LLM pass, writes a
    summary to the session, and prunes KG edges asserted by this session when any
    turn was disliked (feedback-driven cleanup). ``kg_scope`` mirrors Tier 2:
    when the graph lives at a broader scope than the session (host keeps it per
    tenant), pass it so the feedback pruning hits the edges Tier 2 actually
    wrote; default is ``session.scope``.

    **Incremental read (``since`` / ``prior_summary`` / ``known``).** A host that keeps ONE
    long-lived session per contact re-reads the whole thread on every idle pass; these three
    bound that read to what is NEW without losing the whole-conversation summary:

      * ``since`` — keep only turns with ``created_at`` at or after this instant (an UNDATEABLE
        turn is KEPT: a turn we cannot place is never silently dropped from the pass). ``None``
        means NO cut — the whole history is read, exactly as a non-incremental pass does.
      * ``prior_summary`` — the summary of the turns BEFORE ``since`` (what the host saved on the
        previous pass). Rendered into the prompt so the model can revise it to still cover the
        whole conversation, not just the new turns.
      * ``known`` — recent memory contents the host already holds, so the model does not
        re-extract them.

    ``prior_summary`` and ``known`` add the only new bytes a model reads here; with both empty
    the prompt is byte-for-byte the historical one.

    **Shorter replies (``short_replies``).** The assistant's replies are usually most of the text
    this pass reads. With ``short_replies=True`` a long one reaches the model as its first
    ``REPLY_HEAD`` characters and its last ``REPLY_TAIL``, each with the rest of its sentence, and
    ``[…]`` between them; the line of each turn's sentiment and domains is left out. **Never cut:**
    what the person wrote, the goal of a turn, the replies of the last ``WHOLE_REPLIES`` turns read,
    and a reply that the cut would not make shorter. The saved turns do not change, only what the
    model reads does.

    What only the middle of an older reply said, and the person did not repeat, is lost to this pass,
    so a host measures before turning it on. It goes with ``since``, ``prior_summary`` and ``known``
    or without them, and changes none of the three. Only the value ``True`` turns it on: with anything
    else the prompt is byte-for-byte the one without the option.

    **What each memory was made of (``origins``).** With a ``cogno_engram.origins.Origins``, one for each
    pass, every memory is linked to the last of the turns this pass read. It changes nothing the model
    reads. Three things it cannot tell: in which of those turns the memory was said; that a memory which is
    there already was said again, when the pass reads the whole conversation once more; and that the person
    said again what is ``known``, when the model is told not to repeat it.
    """
    all_turns = await store.load_turns(session.id, scope=session.scope)   # isolate to this session's scope
    # ``since`` narrows ONLY what the LLM reads and extracts: an undateable turn is KEPT (never
    # silently dropped from the pass) and a dated one is kept when it is at or after the cut.
    # ``None`` means NO cut — the whole history, exactly as a non-incremental pass. The host's
    # `close_session` still stamps `consolidated_at` on every turn up to `ended_at`, so the
    # erasure/idle bookkeeping is untouched by this filter.
    turns = (all_turns if since is None
             else [t for t in all_turns if t.created_at is None or t.created_at >= since])
    active = [t for t in turns if t.feedback != -1]
    # Feedback pruning reads the WHOLE session, not just the cut: a 👎 given LATER to a reply from
    # an already-consolidated burst must still prune the edges that burst asserted, even though the
    # disliked turn is no longer in the incremental window.
    disliked = sum(1 for t in all_turns if t.feedback == -1)

    mems: list[MemoryRecord] = []
    narrative = ""
    if active:
        preamble = ""
        if prior_summary.strip():
            preamble += DEFAULT_PRIOR_SUMMARY_PREAMBLE.format(prior_summary=prior_summary.strip())
        known_items = [_known_line(k) for k in known if k and k.strip()]
        if known_items:
            preamble += DEFAULT_KNOWN_PREAMBLE.format(
                known="\n".join(f"- {k}" for k in known_items))
        body = prompt
        if prior_summary.strip() and prompt is DEFAULT_FINAL_PROMPT:
            # Only a PRIOR SUMMARY makes the turns "new" (new SINCE that summary). With just
            # `known` and no prior summary — a first pass included — the turns are the whole
            # conversation so far, so the historical "complete conversation" line stands.
            body = DEFAULT_INCREMENTAL_PROMPT
        # `is True`: a "false" out of a configuration file is a truthy string.
        render = _short_transcript if short_replies is True else _transcript
        text = await _generate(backend, system, preamble + body.format(
            turn_count=len(active), transcript=render(active)))
        mems = _parse_memories(text, session.scope, confidence, _sole_voice(active))
        narrative = _parse_narrative(text)
        await _embed_and_save(store, mems, embedder, origins, active, notes=bool(preamble))

    # The narrative recap (same LLM call) is what a host can inject as EARLIER CONTEXT on the next
    # session. When the model omits/garbles the summary, the saved summary falls back to the PRIOR
    # one — a whole-conversation summary is NEVER shrunk to a burst-only or empty stats line — and
    # only to the stats line when there is no prior summary either.
    domains = sorted({d for t in active for d in t.domains})
    summary = narrative or prior_summary.strip() or (
        f"Session with {len(turns)} turns. "
        f"Domains: {', '.join(domains) or 'general'}. Memories: {len(mems)}.")

    if disliked and kg is not None:
        # The prune REFUSES a blank session id (a blank is not a wildcard). Check it HERE rather
        # than catching the raise: by this line the LLM pass has run and the memories are saved,
        # and `close_session` is still ahead — letting it out would leave the session OPEN and
        # the janitor would re-consolidate it every tick, duplicating memories. And an
        # `except ValueError` around the call would also swallow `_require_scope`'s, reporting a
        # bad SCOPE as a blank session id — a wrong diagnosis is worse than none.
        if not (session.id or "").strip():
            logger.warning("stage=hypnos tier=3 event=prune_skipped reason=blank_session_id "
                           "scope_sha=%s — feedback pruning needs a real session id",
                           scope_digest(session.scope))
        else:
            await kg.delete_edges_by_session(kg_scope or session.scope, session.id)
    if close:
        # scope the WRITE too: the sessions table is keyed by id alone, so without it a colliding
        # id from another tenant would receive this scope's LLM-generated summary.
        await store.close_session(session.id, summary=summary, scope=session.scope)

    logger.info("stage=hypnos tier=3 event=session_done turns=%d memories=%d disliked=%d",
                len(turns), len(mems), disliked)
    return SessionSummary(session_id=session.id, summary=summary, memories=mems)
