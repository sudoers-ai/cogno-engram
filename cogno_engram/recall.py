"""cogno_engram.recall — the few memories one turn is given.

A caller that gives a model five memories tends to ask the store for five and to drop afterwards what
may not be shown. Each one it drops leaves a place empty, and the sixth, which could be shown, was never
asked for. A sentence recorded twice takes two of the places. And with no day beside it, an old value and
the new one look the same. :func:`recall` puts the steps in the order that loses none:

1. the store is asked ONCE, for more than will be shown;
2. what the caller's rule refuses is dropped;
3. nothing is said twice (:func:`tidy`);
4. only then comes the cut.

:func:`lines` writes each of them on one line, with its day.

No clock and no log line here: a day comes from its record, and the text of a memory goes only to who
asked for it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import datetime, timezone, tzinfo
from typing import Any, Optional

from cogno_engram.hypnos import (
    ABANDONED_GOAL,
    BECAME_FRUSTRATED,
    COMPLETED_GOAL,
    EXPOSED_PII,
    INTERESTED_IN_DOMAIN,
    STARTED_GOAL,
)
from cogno_engram.ports import MemoryStore
from cogno_engram.types import HybridWeights, MemoryRecord, RetrievalQuery

__all__ = ["lines", "recall", "tidy"]

#: How a sentence that says the state of a goal begins; what follows is the goal.
_GOAL_STATES = (STARTED_GOAL, COMPLETED_GOAL, ABANDONED_GOAL)
#: An ellipsis that opens a sentence. One dot alone is not one: «.5» is not «5».
_ELLIPSIS_FIRST = re.compile(r"^(?:\s|…|\.{2,})+")
#: The quotation marks that may stand AROUND a sentence, each with the one that closes it.
_AROUND = frozenset(('""', "''", "“”", "‘’", "«»", "‹›", "„“", "‚‘"))
#: The square brackets of a line are for its day; those of the text, in any of their forms, become round.
_ROUND = str.maketrans("[]［］﹇﹈", "()()()")


def _when(record: MemoryRecord) -> Optional[datetime]:
    """When the store first recorded it. A time with no zone is UTC, as in the rest of the library."""
    at = record.created_at
    return at.replace(tzinfo=timezone.utc) if at is not None and at.tzinfo is None else at


def _later(one: MemoryRecord, other: MemoryRecord) -> bool:
    """Whether ``one`` was recorded after ``other``. Of one instant, or with a date missing: no."""
    mine, theirs = _when(one), _when(other)
    return mine is not None and theirs is not None and mine > theirs


def _bare(text: str) -> str:
    """``text`` without what its two ends carry and it does not say: spaces, an ellipsis, a full stop."""
    return _ELLIPSIS_FIRST.sub("", text).rstrip(" .…")


def _sentence(content: str) -> tuple[bool, str]:
    """What makes two memories the same one: whether it says the state of a goal, and the sentence (of a
    goal, the goal) without its case, its spaces and the marks of its ENDS, which are a full stop, an
    ellipsis and quotation marks around it all.

    Nothing else goes, so this is not ``textfold.fold``: an accent, a symbol or a sign is what tells two
    memories apart. Case is ``lower`` and not ``casefold``, which spells «Maße» as «Masse»; NFC only makes
    one of the two ways to encode the same letter."""
    state = next((state for state in _GOAL_STATES if content.startswith(state)), "")
    said = _bare(" ".join(unicodedata.normalize("NFC", content[len(state):].lower()).split()))
    if len(said) > 1 and said[0] + said[-1] in _AROUND:
        said = _bare(said[1:-1])
    return bool(state), said


def tidy(records: Iterable[MemoryRecord]) -> list[MemoryRecord]:
    """The memories of one scope, the best first, with nothing said twice. PURE: the same records, fewer.

    * A sentence ``hypnos.micro_consolidate`` writes only to count (a domain somebody asked about, a kind
      of personal data, a frustration) is not given back. Only its own sentences go: «Interested in
      domain-driven design» stays.
    * One goal is given once, in the last state recorded: «Completed goal: X», without «Started goal: X».
    * One SENTENCE is given once, the most recent. Case, spaces, a full stop or an ellipsis at an end and
      quotation marks around it all do not make another. Everything else does: an accent («avó», «avô»), a
      symbol («C++», «C#»), a sign («€50», «$50»), the order («Ana owes Bea», «Bea owes Ana»).

    The one that stays takes the place of the better ranked. Of two of one instant, or when one of them
    has no date, the better ranked stays. Which is the last is read in ``created_at``, and :func:`lines`
    says what that day is not.

    Two limits. Only the records given are compared: a state that is not among them is not known here.
    And of two that may be one, both stay: «São Paulo» typed as «Sao Paulo» is two lines."""
    kept: dict[tuple[bool, str], MemoryRecord] = {}
    for record in records:
        content = record.content or ""
        if content == BECAME_FRUSTRATED or content.startswith((EXPOSED_PII, INTERESTED_IN_DOMAIN)):
            continue
        sentence = _sentence(content)
        if sentence not in kept or _later(record, kept[sentence]):
            kept[sentence] = record                         # a key written again keeps its first place
    return list(kept.values())


def _said_yes(answer: Any) -> bool:
    """What a rule said of one memory: ``True`` is a yes, ``False`` is a no, and so is ``None``, which is
    what a rule that said nothing answers. Any other answer is refused. The promise of an ``async`` rule, a
    generator, a function nobody called and the text of a category are all true: read as a yes, each would
    show everything the rule is there to hold back."""
    if answer is None or isinstance(answer, bool):
        return answer is True
    raise TypeError(f"keep must answer True or False, not {type(answer).__name__}: what is neither, such as the "
                    "promise of an async rule, is always true, and nothing would be dropped")


async def recall(store: MemoryStore, scope: str, query: Optional[RetrievalQuery], *,
                 limit: int = 5, pool: int = 40,
                 keep: Optional[Callable[[MemoryRecord], bool]] = None,
                 weights: Optional[HybridWeights] = None) -> list[MemoryRecord]:
    """The best ``limit`` memories of ``scope`` for this question among those that may be shown, in the
    order of the store.

    The store is asked once, for ``pool`` rows, and ONE word of the question is enough to find a memory
    unless the query says otherwise (``RetrievalQuery.any_term``). With no query they are the newest.

    ``keep(record)`` is the caller's rule of what may be shown, and what it refuses is dropped before the
    cut. There is no default one. It answers ``True`` or ``False``, and ``None`` is a no. A rule that fails
    has not said yes: if it raises, this raises, and any other answer is a ``TypeError``, that of an
    ``async`` rule too, because it would always be true. A rule that refuses most of the pool leaves fewer
    than ``limit``, never one it refused. What is left goes through :func:`tidy`, so a memory that may not
    be shown never takes the place of one that may.

    ``weights`` are those of ``load_memories``. The word score of a search that any word satisfies is not
    the one of a search that needs them all, so weights tuned for one are not tuned for the other.

    A ``limit`` under 1, or a ``pool`` under the ``limit``, is a ``ValueError``, and the store is not
    asked."""
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if pool < limit:
        raise ValueError(f"pool must be at least the limit ({limit}), got {pool}")
    if query is not None and query.any_term is None:
        query = replace(query, any_term=True)               # a copy: the caller's query stays as it was
    found = await store.load_memories(scope, query=query, limit=pool, weights=weights)
    if keep is not None:
        found = [record for record in found if _said_yes(keep(record))]
    return tidy(found)[:limit]


def lines(records: Iterable[MemoryRecord], *, dated: bool = True,
          tz: Optional[tzinfo] = timezone.utc) -> list[str]:
    """Each memory on ONE line, with the day the store first recorded it: «keeps a copper lute
    [2026-03-09]».

    The line breaks of a memory become spaces and its square brackets become round ones. So its text opens no
    second line, does not begin with a label such as ``[KNOWLEDGE GRAPH]``, and ends with no day of its own:
    what stands in square brackets is the store's. Nothing else of it is changed: it is still what a person
    said, and it goes through the caller's guard before a model reads it.

    Without a ``created_at`` there are no square brackets, nor with ``dated=False``. The day is the one of
    ``tz``, or of UTC when there is none, never the one of the machine.

    **What the day is not**: the last time the person said it. ``created_at`` is not renewed when the same
    sentence is said again. An address given in January, changed in February and given again in March
    still reads January, and a goal finished and then started again reads finished."""
    written = []
    for record in records:
        line, at = " ".join((record.content or "").translate(_ROUND).split()), _when(record)
        if dated and at is not None:
            line = f"{line} [{at.astimezone(tz or timezone.utc).date().isoformat()}]"
        written.append(line)
    return written
