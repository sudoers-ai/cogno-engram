"""cogno_engram.graph_cited — which stored nodes a message NAMES, and the order their relations are
read in.

A graph block that starts from the nodes nearest the message's embedding always has something to
say, whatever the message is about. Starting from the nodes whose label is WRITTEN in the message
has the other failure, and it is the honest one: a message that names nothing known gets no block. A
search tool can still fall back to the nearest nodes, because for a tool «no node named» is not
«nothing recorded».

A label is named when ALL its words appear, in order and as whole words, in the message; both sides
go through :func:`cogno_engram.textfold.fold`. So «Ana» does not start from «Ana Prado» (two people
may share a first name), and «Ana Prado» does not start from «Ana» either: the longest label wins. A
value or a bare generic word names nothing (:func:`cogno_engram.graph_durability.is_non_entity`),
nor does a label made only of stopwords.

``house`` is the deployment's own names (its assistants, the company, the product). «<assistant>,
good morning» calls somebody, it asks nothing about them, so a block may be told to leave them out.
A tool passes none: there, asking about the company is asking.

:func:`in_reading_order` puts what was found in order: facts before what happened in a conversation
(:func:`cogno_engram.graph_durability.is_event_relation`), the newest first, alternating between the
named nodes so one with many relations does not take the whole block.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from cogno_engram.graph_durability import is_event_relation, is_non_entity
from cogno_engram.lexical import query_terms
from cogno_engram.textfold import fold

__all__ = ["MAX_STARTS", "MAX_WALKS", "WALK_DEPTH", "SCAN_PAGE",
           "named_in", "cited_labels", "in_reading_order"]

#: Named nodes whose relations enter one block, and named labels walked to find them (a node with no
#: relation is walked for nothing).
MAX_STARTS = 3
MAX_WALKS = 8
#: One hop: the named node's own relations.
WALK_DEPTH = 1
#: How many nodes :func:`cited_labels` asks the store for at a time. A page, not a cap.
SCAN_PAGE = 1000

_WORD = re.compile(r"\w+")
#: A message that names a person and a loose concept is about the person.
_LAST_TYPES = {"EVENT": 1, "CONCEPT": 2}
_NEVER = datetime.min.replace(tzinfo=timezone.utc)


def _words(text: Any) -> "tuple[str, ...]":
    return tuple(_WORD.findall(fold(str(text or ""))))


def _can_be_named(label: str) -> bool:
    return (any(c.isalpha() for c in label) and bool(query_terms(label))
            and not is_non_entity(label))


def named_in(text: str, nodes: "Iterable[Any]", *, house: "Iterable[str]" = ()) -> "list[str]":
    """The labels of ``nodes`` that ``text`` names, people and things before events and concepts,
    then in the order of the message. A name in ``house`` takes its words and gives no label."""
    asked = _words(text)
    present = set(asked)
    ours = {words for words in map(_words, house) if words}
    known: "dict[tuple[str, ...], dict[str, tuple[int, str]]]" = {words: {} for words in ours}
    for node in nodes:
        label = str(getattr(node, "label", "") or "")
        words = _words(label)
        if not words or words in ours or not present.issuperset(words) or not _can_be_named(label):
            continue
        rank = _LAST_TYPES.get(str(getattr(node, "node_type", "") or ""), 0)
        same = known.setdefault(words, {})
        key = fold(label)
        if key not in same or rank < same[key][0]:
            same[key] = (rank, label)
    found: "list[tuple[int, int, str]]" = []
    taken: set = set()
    longest = max((len(w) for w in known), default=0)
    at = 0
    while at < len(asked):
        for size in range(min(longest, len(asked) - at), 0, -1):
            words = asked[at:at + size]
            if words in known:
                if words not in taken:
                    found.extend((rank, at, label) for rank, label in known[words].values())
                taken.add(words)
                break
        else:
            size = 1
        at += size
    return [label for _, _, label in sorted(found)]


async def cited_labels(kg: Any, scope: str, text: str, *, audience: str,
                       house: "Iterable[str]" = ()) -> "list[str]":
    """The labels ``text`` names among ALL the nodes of ``scope`` that ``audience`` may see, read
    page by page, at most :data:`MAX_WALKS` of them. ``kg`` is a ``KnowledgeGraph``; ``audience`` is
    required, as on every read of it. ``house``: see :func:`named_in`."""
    if not _words(text):
        return []
    nodes: "list[Any]" = []
    after = None
    while True:
        page = await kg.scan_nodes(scope, audience=audience, after_id=after, limit=SCAN_PAGE)
        nodes.extend(page)
        if len(page) < SCAN_PAGE:
            return named_in(text, nodes, house=house)[:MAX_WALKS]
        after = page[-1].id


def _age(edge: Any) -> "tuple[datetime, int]":
    return (getattr(edge, "created_at", None) or _NEVER, getattr(edge, "id", None) or 0)


def in_reading_order(groups: "Sequence[Sequence[Any]]") -> "list[Any]":
    """The relations of each named node as one list: facts, then events; the newest first; one from
    each node in turn; a relation two nodes share appears once."""
    out: "list[Any]" = []
    seen: set = set()
    for events in (False, True):
        queues = [sorted((e for e in group if is_event_relation(e.relation) is events),
                         key=_age, reverse=True) for group in groups]
        for turn in range(max(map(len, queues), default=0)):
            for queue in queues:
                if turn >= len(queue):
                    continue
                edge = queue[turn]
                key = (fold(edge.source), edge.relation, fold(edge.target))
                if key not in seen:
                    seen.add(key)
                    out.append(edge)
    return out
