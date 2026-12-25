"""cogno_engram.relations_grouping — ONE way to group the edges around a person: by relation, then
by the name at the other end. Pure, and only a read: nothing in a store is merged, renamed or
deleted.

A walk returns one row per edge, so one name arrives many times in one relation whenever the edges
that reach it start from different labels. Shown as they come, eight rows can be three names. This
module makes them one line per ``(relation, name, type, direction)`` with a COUNT, so that every
reader of a graph (a table, a summary, a prompt) means the same thing by "the same".

**What "the same NAME" is.** :func:`label_key`: the store's own fold,
:func:`cogno_engram.folding.fold_label`, the one ``knowledge_nodes`` is unique on, with runs of
whitespace collapsed and the ends trimmed. It is delegated and never derived again: a second fold
parts from the store's in both directions. One without the transliteration shows the single node
«Bjørn»/«Bjorn» as two names; one with the compatibility letters (NFKD) shows two nodes as one.
The whitespace step is the one declared departure: the store may keep «Ana  Prado» (two spaces) and
«Ana Prado» as two nodes, and here they are one line. Outside whitespace, grouping cannot join two
namesakes the graph kept apart: two people of the same name and type are already ONE node when they
are written. So the count is how many EDGES of this relation reach this label. It is never a number
of people, and a text built from it must not say so.

**What "the same RELATION" is: the label, exactly.** One relation written in two inflections
(``INTEGRATES_WITH`` beside ``INTEGRATE_WITH``) stays two groups. A lexical fold of the inflection
also merges ``MEAN`` and ``MEANS``, two meanings. An under-merge shows a relation twice; an
over-merge reports two as one. Closing the list of relations is another module's work
(:mod:`cogno_engram.relations`).

The spelling shown for a merged label is one the graph holds: the most frequent, the smallest string
on a tie, never a spelling this module produced. The ``confidence`` of a merged line is the MAXIMUM
of its edges: each one is the graph's own certainty about this pair, and a weaker duplicate does not
make the stronger edge less certain.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from cogno_engram.folding import fold_label

__all__ = ["GroupedOther", "GroupedRelation", "group_edges", "label_key"]


def label_key(label: "str | None") -> str:
    """The key under which two labels are the same name: ``fold_label``, the graph's own node key,
    with whitespace runs collapsed and the ends trimmed (the one declared departure, see the module
    docstring). ``None`` is the empty key: :func:`group_edges` reads rows that may not carry the
    field."""
    return " ".join(fold_label(str(label or "")).split())


def _field(edge: Any, name: str) -> Any:
    if isinstance(edge, Mapping):
        return edge.get(name)
    return getattr(edge, name, None)


def _display(spellings: "Counter[str]") -> str:
    """The most frequent observed spelling; on a tie the smallest string, NOT the first seen, so
    the same graph displays the same way whatever order its rows arrived in."""
    top = max(spellings.values())
    return min(s for s, n in spellings.items() if n == top)


@dataclass(frozen=True)
class GroupedOther:
    """One line: every edge of one relation, in one DIRECTION, that reaches one label of one type.

    ``direction`` is seen from the person the rows are about: ``out`` when their side is the SOURCE
    ("the contact teaches X"), ``in`` when it is the TARGET ("X teaches the contact"), ``""`` when
    the caller did not say, and then nothing downstream may assert a sense."""

    other: str
    other_type: str
    confidence: float
    count: int
    direction: str = ""
    #: The label on the person's side of the edge, and whether it IS that person's own node.
    #: ``None`` when the row did not say: then it may not be asserted of anybody.
    self_label: str = ""
    self_is_contact: "Optional[bool]" = None

    def to_dict(self) -> "dict[str, Any]":
        return {"other": self.other, "other_type": self.other_type,
                "direction": self.direction, "self": self.self_label,
                "self_is_contact": self.self_is_contact,
                "confidence": round(self.confidence, 2), "count": self.count}


@dataclass(frozen=True)
class GroupedRelation:
    """One relation group: every line of one relation label."""

    relation: str
    others: "tuple[GroupedOther, ...]"

    @property
    def count(self) -> int:
        """How many EDGES the group holds: the sum over its lines, not the number of lines."""
        return sum(o.count for o in self.others)


def group_edges(edges: "Iterable[Any]") -> "list[GroupedRelation]":
    """Edge rows → one group per relation label (exact, stripped), one line per
    ``(label_key(other), other_type, direction, the person's side)``.

    A row is a mapping or an object with ``relation``, ``other``, ``other_type`` and
    ``confidence``, and optionally ``direction`` (``in``/``out``), ``self`` (or ``self_label``) and
    ``self_is_contact``.

    The direction is part of the line on purpose: "the contact teaches X" and "X teaches the
    contact" are opposite facts about one pair, and one line would hand the reader a sense the
    graph does not hold. Two DIFFERENT labels are never one line, however alike they look: «Lina»
    and «Lina Barros» are two nodes, and joining them is not a read's job.

    Order is first appearance, of the group and of the line inside it, so a caller that sorted its
    rows keeps its order. A row with no ``other`` names nobody and is skipped."""
    rel_order: "list[str]" = []
    line_order: "dict[str, list[tuple[str, str, str, str]]]" = {}
    line_spell: "dict[tuple[str, tuple[str, str, str, str]], Counter[str]]" = {}
    line_self: "dict[tuple[str, tuple[str, str, str, str]], tuple[str, Optional[bool]]]" = {}
    line_conf: "dict[tuple[str, tuple[str, str, str, str]], float]" = {}
    line_count: "Counter[tuple[str, tuple[str, str, str, str]]]" = Counter()
    for edge in edges or ():
        other = str(_field(edge, "other") or "").strip()
        if not other:
            continue
        relation = str(_field(edge, "relation") or "").strip()
        other_type = str(_field(edge, "other_type") or "").strip()
        direction = str(_field(edge, "direction") or "").strip().lower()
        if direction not in ("in", "out"):
            direction = ""
        self_label = str(_field(edge, "self") or _field(edge, "self_label") or "").strip()
        raw_is = _field(edge, "self_is_contact")
        self_is_contact: "Optional[bool]" = raw_is if isinstance(raw_is, bool) else None
        # The person's own node is ONE line whatever label it arrived under; any other node on that
        # side is its own line: "Teacher teaches Student A" and "… Student B" never merge.
        self_key = "@contact" if self_is_contact else label_key(self_label)
        try:
            confidence = float(_field(edge, "confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if relation not in line_order:
            rel_order.append(relation)
            line_order[relation] = []
        lk = (label_key(other), other_type, direction, self_key)
        key = (relation, lk)
        if key not in line_spell:
            line_order[relation].append(lk)
            line_spell[key] = Counter()
            line_conf[key] = confidence
            line_self[key] = (self_label, self_is_contact)
        line_spell[key][other] += 1
        line_conf[key] = max(line_conf[key], confidence)
        line_count[key] += 1
    groups: "list[GroupedRelation]" = []
    for rel in rel_order:
        others = tuple(
            GroupedOther(other=_display(line_spell[(rel, lk)]), other_type=lk[1],
                         direction=lk[2], confidence=line_conf[(rel, lk)],
                         count=line_count[(rel, lk)],
                         self_label=line_self[(rel, lk)][0],
                         self_is_contact=line_self[(rel, lk)][1])
            for lk in line_order[rel])
        groups.append(GroupedRelation(relation=rel, others=others))
    return groups
