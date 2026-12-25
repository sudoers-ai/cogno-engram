"""
cogno_engram.reranker — two-pass reranking for retrieved memories.

Ported from the parent's ``reranker.py``. Composable: the host fetches
candidates via ``MemoryStore.load_memories`` (already relevance-ordered) and
passes them here to refine the ordering before injecting the top-k. A store that
returns its scores (``load_memories_scored``) hands them over as ``base_scores``,
and ``rerank_scores`` answers the numbers, for ``retrieval.apply_rerank``.

  Pass 1 (always, pure): ``score = sim·w_sim + recency·w_recency + category·w_cat``
      - sim       — base relevance (explicit ``base_scores`` if the caller has
                    them, else a position heuristic since the input is ranked);
      - recency   — exponential decay from ``created_at`` (half-life configurable);
      - category  — a static boost per memory category (preferences > behaviour).

  Pass 2 (optional): a cross-encoder. To keep cogno-engram dependency-free, the
      cross-encoder is a **host-injected callable** ``(query, [content]) -> [score]``
      (e.g. wrapping ``sentence-transformers``), not a bundled model.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional, Sequence

from cogno_engram.types import MemoryRecord

logger = logging.getLogger("cogno_engram.reranker")

DEFAULT_HALF_LIFE_DAYS = 7.0

# Static category boosts — higher surfaces more readily (preferences/facts first).
DEFAULT_CATEGORY_BOOST: dict[str, float] = {
    "preference": 1.00, "preferences": 1.00,
    "fact": 0.95, "facts": 0.95,
    "pii": 0.95,
    "goal": 0.90, "goals": 0.90,
    "personality": 0.80,
    "behavior": 0.70, "behaviour": 0.70,
    "sentiment": 0.60,
}
DEFAULT_BOOST = 0.50

# A cross-encoder: scores each (query, content) pair; higher = more relevant.
CrossEncoder = Callable[[str, list[str]], Sequence[float]]


@dataclass
class RerankConfig:
    w_sim: float = 0.60
    w_recency: float = 0.25
    w_category: float = 0.15
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS
    category_boost: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CATEGORY_BOOST))
    default_boost: float = DEFAULT_BOOST


def recency_score(created_at: Optional[datetime], now: Optional[datetime] = None,
                  *, half_life_days: float = DEFAULT_HALF_LIFE_DAYS) -> float:
    """Exponential decay: 1.0 brand-new, ~0.5 at half-life, →0 for old."""
    if created_at is None:
        return 0.5
    now = now or datetime.now(timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - created_at).total_seconds() / 86400.0)
    return math.exp(-math.log(2) / half_life_days * age_days)


def _measured(base: Optional[float]) -> Optional[float]:
    """A base score as a finite float, ``None`` where there is none: NaN and an infinity are no
    measurement either."""
    number = None if base is None else float(base)
    return number if number is not None and math.isfinite(number) else None


def rerank_scores(
    memories: Sequence[MemoryRecord],
    *,
    now: Optional[datetime] = None,
    config: Optional[RerankConfig] = None,
    base_scores: Optional[Sequence[Optional[float]]] = None,
) -> list[Optional[float]]:
    """The Pass-1 score of each of ``memories``, in the order given: what :func:`rerank` orders by.

    A base score that is ``None``, NaN or infinite was not measured, and beside ones that were its
    memory answers ``None``: a place in the list is not a measurement, and it would outrank them. A
    memory past the end of a shorter ``base_scores`` was not measured either. The position heuristic
    stands in only where no entry was measured, and there is nothing to outrank."""
    memories = list(memories)
    cfg = config or RerankConfig()
    given = [] if base_scores is None else [
        _measured(base) for base, _ in zip(base_scores, memories)]
    given += [None] * (len(memories) - len(given))
    mixed = None in given and any(base is not None for base in given)
    out: list[Optional[float]] = []
    for idx, mem in enumerate(memories):
        sim = given[idx]
        if sim is None:
            if mixed:
                out.append(None)
                continue
            sim = max(0.0, 1.0 - idx * 0.05)
        rec = recency_score(mem.created_at, now, half_life_days=cfg.half_life_days)
        cat = cfg.category_boost.get(mem.category.lower(), cfg.default_boost)
        out.append(sim * cfg.w_sim + rec * cfg.w_recency + cat * cfg.w_category)
    return out


def rerank(
    memories: list[MemoryRecord],
    *,
    query_text: Optional[str] = None,
    top_k: int = 5,
    now: Optional[datetime] = None,
    config: Optional[RerankConfig] = None,
    base_scores: Optional[Sequence[Optional[float]]] = None,
    cross_encoder: Optional[CrossEncoder] = None,
) -> list[MemoryRecord]:
    """Two-pass rerank ``memories`` (already relevance-ordered) → top-k.

    ``base_scores`` (parallel to ``memories``) supplies explicit relevance; when
    absent, a position heuristic is used (1st=1.0, 2nd=0.95, …). A memory with no base
    score among others that have one goes last, in the order it had (:func:`rerank_scores`),
    and so does one past the end of a shorter ``base_scores``.
    ``cross_encoder``, if given with ``query_text``, runs Pass 2 over the Pass-1 shortlist.
    """
    memories = list(memories)
    if not memories:
        return []
    pass1_scores = rerank_scores(memories, now=now, config=config, base_scores=base_scores)
    scored = [(score, idx, mem) for idx, (score, mem) in enumerate(zip(pass1_scores, memories))]

    # Descending by score, no score last; ties broken toward the earlier (more relevant) position.
    scored.sort(key=lambda t: (t[0] is not None, t[0] or 0.0, -t[1]), reverse=True)
    pass1 = [mem for _, _, mem in scored]
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("stage=reranker pass=1 candidates=%d top_score=%.3f",
                     len(scored), scored[0][0] if scored else 0.0)

    if cross_encoder is not None and query_text:
        shortlist = pass1[: max(top_k * 2, 20)]
        ce_scores = cross_encoder(query_text, [m.content for m in shortlist])
        order = sorted(range(len(shortlist)), key=lambda i: ce_scores[i], reverse=True)
        logger.debug("stage=reranker pass=2 event=cross_encoder shortlist=%d top_k=%d",
                     len(shortlist), top_k)
        return [shortlist[i] for i in order][:top_k]

    return pass1[:top_k]
