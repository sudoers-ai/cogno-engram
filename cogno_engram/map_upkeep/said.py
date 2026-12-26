"""What may stand as a relation of the graph: what the PERSON said, and nothing a model added.

An extraction reads the last turns, the replies included, and proposes relations. A reply that lists names
becomes relations nobody stated. The proof asked for here is one message of the person that writes both ends:

* both ends are written, WHOLE, in one message (:func:`said_together`). The person is the one speaking, so
  an end that is their own name is excused; the other one never is;
* a relation that says two names are the same one (:data:`SAMENESS`) is not proved by a message;
* one that only says that two ends talked (``graph_durability.is_event_relation``) is not a fact.

:func:`said_filter` puts the three on an ``edge_filter`` of ``hypnos``, where a relation ENTERS. The
clean-up of a stored graph (:mod:`~cogno_engram.map_upkeep.cleanup`) asks the same proof before a
relation LEAVES, and there «it cannot be told» is an answer of its own (:meth:`Ends.said_in`): it keeps
the relation.

What the proof costs: a relation only the assistant said, one confirmed with a bare «yes», one said with a
pronoun, one split over two messages. What it does not see: two names in one message with a relation the model
made up between them."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from cogno_engram.graph_durability import is_event_relation
from cogno_engram.map_upkeep._common import UNREADABLE, UpkeepRefused
from cogno_engram.textfold import fold

logger = logging.getLogger("cogno_engram.map_upkeep")

#: Relations that make two names one. A graph joins twins by its own rule, never by an extraction.
SAMENESS = frozenset({"IS", "SAME_PERSON", "SAME_AS", "ALIAS_OF"})

_WORD = re.compile(r"\w+")


class SearchName(Protocol):
    """The caller's one rule for a name: ``cogno_engram.names.search_name`` with its policy bound, or
    anything of the same shape. Of the answer, ``chosen`` (with its ``id``) is the entry it is sure of, and
    ``options`` what it may be. A look-alike is only ever an option, and nothing here deletes by one."""

    def __call__(self, query: str, entries: "list[tuple[str, str]]", said: str = "") -> Any: ...


#: The id of the one entry a name is compared with. It cannot be typed as a name.
_ENTRY = "\x00entry"


def name_is(search_name: "Optional[SearchName]", name: str, label: str) -> "Optional[bool]":
    """Is ``label`` the thing called ``name``? ``None`` = the search only finds them alike.

    With no ``search_name`` it is ``True`` for the same text and for nothing else. An answer that cannot be
    read is a refusal: taken for «no», it would let a rule delete."""
    if not name.strip() or not label.strip():
        return False
    if name == label:
        return True
    if search_name is None:
        return False
    try:
        found = search_name(name, [(_ENTRY, label)], said="")
        chosen, options = found.chosen, found.options
        if chosen is None:
            return None if len(options) else False
        same = chosen.id == _ENTRY
    except Exception:                             # noqa: BLE001 — an exception could quote the name
        raise UpkeepRefused(UNREADABLE, "the search by name gave no answer") from None
    return True if same is True else None


@dataclass(frozen=True)
class ProofRules:
    """How a stored message is read as proof.

    ``media_mark`` finds where, in a stored message, what a MODEL read off an attachment begins. From there on
    nobody said it. It has no default: ``None`` states that messages hold only what people typed. A mark that
    is found in an empty text would leave no message with a word in it, and is a ``ValueError``.

    ``search_name`` says when an end is the name of who is speaking.

    ``judge_unreadable`` also answers «nobody said it» where nobody could have been found saying it: when the
    speaker has no name of their own, so that no end can be excused, and when an end has no word to look for.
    A clean-up then DELETES those relations. Only the literal ``True`` turns it on."""

    media_mark: "Optional[re.Pattern[str]]"
    search_name: "Optional[SearchName]" = None
    judge_unreadable: bool = False

    def __post_init__(self) -> None:
        if self.media_mark is not None and (not isinstance(self.media_mark, re.Pattern)
                                            or self.media_mark.search("") is not None):
            raise ValueError("media_mark is a compiled pattern that finds nothing in an empty text, or None")


def words(text: Any) -> "tuple[str, ...]":
    """The folded whole words of ``text``: how a label is looked for in a message."""
    return tuple(_WORD.findall(fold(str(text or ""))))


def said_words(message: Any, rules: ProofRules) -> "tuple[str, ...]":
    """The words the PERSON wrote in a stored message: the one reading of a message as proof. What a model
    read off an attachment is cut from its mark to the end, because where it stops is not marked."""
    text = str(message or "")
    mark = rules.media_mark.search(text) if rules.media_mark is not None else None
    return words(text if mark is None else text[:mark.start()])


def _line(run: "Sequence[str]") -> str:
    """Words as one text in which a whole run of them is found by one plain search."""
    return f" {' '.join(run)} "


class Ends:
    """The two ends of one relation, and who is speaking: compared once, asked of many messages."""

    def __init__(self, source: Any, target: Any, contact: str, rules: ProofRules) -> None:
        ends = words(source), words(target)
        self._readable = all(ends)
        self._blank: "Optional[bool]" = False if rules.judge_unreadable is True else None
        self._lines = [_line(end) for end in ends]
        speaker: "list[Optional[bool]]" = [False, False]
        if self._readable:
            speaker = [self._speaks(label, end, contact, rules)
                       for label, end in zip((source, target), ends)]
        #: Every reading of «which end is the speaker» that is still possible.
        self._readings = {(a, b) for a in _possible(speaker[0]) for b in _possible(speaker[1])}

    def _speaks(self, label: Any, end: "Sequence[str]", contact: str, rules: ProofRules) -> "Optional[bool]":
        me = words(contact)
        if not me:
            return self._blank
        same = name_is(rules.search_name, contact, str(label or ""))
        if same is False and rules.search_name is None and set(end) & set(me):
            return None                           # with no rule for names, a shared word is a doubt
        return same

    def said_in(self, line: str) -> "Optional[bool]":
        """Does this message (:meth:`message`) say the relation? ``None`` = it cannot be told: it would, if
        an end were the speaker, and whether it is was not settled."""
        if not self._readable:
            return self._blank
        first, second = (end in line for end in self._lines)
        if first and second:
            return True
        answers = {(b and first) or (a and second) for a, b in
                   ((a and not b, b and not a) for a, b in self._readings)}
        return answers.pop() if len(answers) == 1 else None

    def said_in_any(self, lines: "Iterable[str]", so_far: "Optional[bool]" = False) -> "Optional[bool]":
        """:meth:`said_in` over many messages, going on from ``so_far``: ``True`` when one says it, else
        ``None`` when one may, else ``False``."""
        answer = self.nothing_said if so_far is False else so_far
        for line in lines if answer is not True else ():
            here = self.said_in(line)
            if here is True:
                return True
            answer = None if here is None else answer
        return answer

    @property
    def nothing_said(self) -> "Optional[bool]":
        """The answer over no message at all."""
        return False if self._readable else self._blank

    @staticmethod
    def message(message: Any, rules: ProofRules) -> str:
        """A stored message as :meth:`said_in` reads it."""
        return _line(said_words(message, rules))


def _possible(speaks: "Optional[bool]") -> "tuple[bool, ...]":
    return (True, False) if speaks is None else (speaks,)


def said_together(source: str, target: str, messages: "Iterable[Sequence[str]]", contact: str = "", *,
                  rules: ProofRules) -> bool:
    """Are both ends written, whole, in ONE of the person's ``messages`` (each through :func:`said_words`)?
    An end that is ``contact``, the name of who is speaking, is excused; when both are, both have to be
    written. ``True`` only when it is certain."""
    return Ends(source, target, contact, rules).said_in_any(_line(m) for m in messages) is True


def is_sameness(relation: Any) -> bool:
    return re.sub(r"[^A-Z0-9]+", "_", fold(str(relation or "")).upper()).strip("_") in SAMENESS


class HeardTurns:
    """The store of an extraction, remembering what the PERSON said in the turns it reads.

    The window is the extraction's own (``hypnos.periodic_consolidate``: not disliked, the last ``batch_n``),
    taken from the same ``load_turns`` answer, so a turn the model did not read proves nothing."""

    def __init__(self, store: Any, batch_n: int, *, rules: ProofRules) -> None:
        if isinstance(batch_n, bool) or not isinstance(batch_n, int) or batch_n < 1:
            raise ValueError("batch_n is a whole number from 1 up")
        self._store, self._batch, self._rules = store, batch_n, rules
        self.messages: "list[tuple[str, ...]]" = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    async def load_turns(self, session_id: str, *, scope: str = "") -> "list[Any]":
        turns = list(await self._store.load_turns(session_id, scope=scope))
        window = [t for t in turns if getattr(t, "feedback", 0) != -1][-self._batch:]
        self.messages = [said_words(getattr(t, "user_input", ""), self._rules) for t in window]
        return turns


def said_filter(keep: "Callable[[str, str, str], bool]", heard: HeardTurns, contact: str = "", *,
                rules: ProofRules) -> "Callable[[str, str, str], bool]":
    """``keep`` and the three rules of this module, as an ``edge_filter``. It never raises: an exception in it
    would take the whole extraction down, so what cannot be judged does not enter."""
    def _keep(source: str, target: str, relation: str) -> bool:
        try:
            return (keep(source, target, relation) is True and not is_sameness(relation)
                    and not is_event_relation(relation)
                    and said_together(source, target, heard.messages, contact, rules=rules))
        except Exception as exc:                  # noqa: BLE001 — a rule that breaks keeps the relation out
            logger.debug("stage=map_upkeep event=graph_edge_not_judged error=%s", type(exc).__name__)
            return False

    return _keep
