"""
cogno_engram.relations — a closed vocabulary of relations, decided after the model answered.

The Tier-2 extraction lets a model name relations freely, and a graph fed that way collects many
names for one relation, both directions of it, and relations between ends that cannot carry them.
This module is the mechanism a host closes that with; the list itself is the host's.

  * :class:`RelationVocabulary` — the relations a graph accepts, which node types each one links,
    and the free names that translate into one of them.
  * :class:`EdgeCandidate` / :class:`EdgeDecision` — what ``hypnos.periodic_consolidate`` hands its
    ``edge_rule`` for each edge the model proposed, and what the rule answers.

A vocabulary is itself a rule: ``periodic_consolidate(..., edge_rule=vocabulary)``. A host with a
judgement of its own calls :meth:`RelationVocabulary.resolve` inside its rule.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional, Union

from cogno_engram.folding import fold_label
from cogno_engram.types import TurnRecord

#: Why :meth:`RelationVocabulary.resolve` placed nothing. A closed set, safe to count and to log:
#: the relation's NAME is not, because a model writes it freely.
UNKNOWN_RELATION = "unknown_relation"    # no entry and no translation
UNTYPED_END = "untyped_end"              # the model linked a label it did not declare as a node
WRONG_TYPES = "wrong_types"              # the relation exists, but not between these node types


def relation_key(name: object) -> str:
    """``name`` as a vocabulary compares it: folded, upper case, ``_`` for anything else."""
    return re.sub(r"[^A-Z0-9]+", "_", fold_label(str(name or "")).upper()).strip("_")


@dataclass(frozen=True)
class RelationType:
    """One relation of the closed list, and the node types it links."""
    name: str
    sources: "Collection[str]"
    targets: "Collection[str]"


@dataclass(frozen=True)
class EdgeCandidate:
    """One edge the model proposed, before anything is written."""
    source: str
    target: str
    relation: str
    #: The node type the model declared for each end in the same answer; ``""`` when it declared none.
    source_type: str = ""
    target_type: str = ""
    confidence: float = 1.0
    #: The turns the model read (not disliked, the last ``batch_n``).
    turns: "Sequence[TurnRecord]" = ()
    #: Every node the model declared in the same answer, as ``(label, node type)``.
    declared: "Sequence[tuple[str, str]]" = ()


@dataclass(frozen=True)
class EdgeDecision:
    """What is written for a candidate. A field left ``None`` keeps what the pass would write."""
    source: str
    target: str
    relation: str
    status: Optional[str] = None
    confidence: Optional[float] = None
    #: Stored on the edge. A key that begins with ``_`` is provenance: it is stored and read back,
    #: and never rendered into text a model reads (``types.rendered_attributes``).
    attributes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Resolution:
    """Where a proposed relation landed. ``relation`` is ``""`` when it has no place, and
    ``reason`` then says why. ``swapped`` means the two ends trade places."""
    relation: str = ""
    swapped: bool = False
    reason: str = ""


class RelationVocabulary:
    """A closed list of relations, and what becomes of a name outside it.

    ``aliases`` translates a free name into a listed relation; ``inverted`` does the same and swaps
    the ends (``EMPLOYS`` → ``WORKS_AT``). Either value may be a sequence, tried in order until the
    node types fit (``ATTENDS`` → a course or a school). A listed name may also have aliases: they
    are tried after the name itself.

    ``fallback`` is the listed relation that takes what fits nowhere, when its own node types
    accept the ends. ``None`` (the default) means it does not enter: a catch-all relation says
    nothing, and a model that is offered one uses it.
    """

    def __init__(self, types: "Sequence[RelationType]", *,
                 aliases: "Optional[Mapping[str, Union[str, Sequence[str]]]]" = None,
                 inverted: "Optional[Mapping[str, Union[str, Sequence[str]]]]" = None,
                 fallback: Optional[str] = None) -> None:
        self._types = {relation_key(t.name): t for t in types}
        if len(self._types) != len(types):
            raise ValueError("a relation is listed twice")
        self._aliases = self._table(aliases)
        self._inverted = self._table(inverted)
        self._fallback = self._listed(fallback) if fallback else ""

    def _listed(self, name: str) -> str:
        key = relation_key(name)
        if key not in self._types:
            raise ValueError(f"{name!r} is not in the vocabulary")
        return key

    def _table(self, table: "Optional[Mapping[str, Union[str, Sequence[str]]]]"
               ) -> "dict[str, tuple[str, ...]]":
        return {relation_key(name): tuple(self._listed(n) for n in
                                          ([to] if isinstance(to, str) else to))
                for name, to in (table or {}).items()}

    @property
    def names(self) -> "tuple[str, ...]":
        """The listed relations, in the order they were given."""
        return tuple(t.name for t in self._types.values())

    def _fits(self, key: str, source_type: str, target_type: str) -> bool:
        listed = self._types[key]
        return source_type in listed.sources and target_type in listed.targets

    def resolve(self, source_type: str, relation: str, target_type: str) -> Resolution:
        """The listed relation this one is, given the node types of its ends."""
        key = relation_key(relation)
        straight = ((key,) if key in self._types else ()) + self._aliases.get(key, ())
        turned = self._inverted.get(key, ())
        if not (source_type and target_type):
            return Resolution(reason=UNTYPED_END)
        for name in straight:
            if self._fits(name, source_type, target_type):
                return Resolution(self._types[name].name)
        for name in turned:
            if self._fits(name, target_type, source_type):
                return Resolution(self._types[name].name, swapped=True)
        if self._fallback and self._fits(self._fallback, source_type, target_type):
            return Resolution(self._types[self._fallback].name)
        return Resolution(reason=WRONG_TYPES if straight or turned else UNKNOWN_RELATION)

    def __call__(self, edge: EdgeCandidate) -> Optional[EdgeDecision]:
        """The vocabulary as an ``edge_rule``: translated and turned, or not written."""
        found = self.resolve(edge.source_type, edge.relation, edge.target_type)
        if not found.relation:
            return None
        ends = (edge.target, edge.source) if found.swapped else (edge.source, edge.target)
        return EdgeDecision(*ends, found.relation)
