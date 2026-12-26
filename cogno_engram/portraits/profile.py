"""How a person communicates: what was observed, counted, and the profile a model writes from it. Pure.

A profile is easy to write and hard to trust. So a model never sees the conversations: it sees COUNTS, out of
closed lists, of what the pipeline already noted on each turn, and the recaps of the last sessions, guarded.
And what it writes is read by code:

* :func:`aggregate`: the noted turns → :class:`Signals`. A label outside the lists is not counted;
* :func:`read_profile`: the answer of a model → the sections of the rules, all of them and no other, or the
  reason there is no profile;
* :func:`ungrounded`: the figures of the text that are not in the data;
* :func:`clinical`: the words of a diagnosis. A profile says how to serve somebody well, and never what they
  have.

By default a text with any of these is REFUSED. The lists, the sections and the words are the caller's."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from functools import cached_property
from typing import Any, Optional

from cogno_engram.portraits import reply
from cogno_engram.portraits._common import (EMPTY, FLAGGED, INCOMPLETE, NOT_PROSE, NOT_READABLE,
                                            PII_UNREADABLE, TOO_LONG, Prompt, gate_failed, is_number, switch,
                                            whole, whole_or_none)
from cogno_engram.portraits.relations import cut_at_a_word
from cogno_engram.textfold import fold

__all__ = [
    "FindPii", "History", "ProfileRules", "ProfileTexts", "Sections", "SignalLabels", "Signals", "aggregate",
    "clinical", "figures_in", "newest_turn", "read_profile", "still_shown", "ungrounded",
]


# ── what the caller says ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalLabels:
    """The closed lists of what a turn may be noted with, in capitals. What is in none of them is a row that
    was written wrong, and is not counted: it would write itself into the profile."""

    #: ``{sentiment: valence}``, from -1 to 1.
    valence: "Mapping[str, float]"
    negative: "frozenset[str]"
    positive: "frozenset[str]"
    registers: "frozenset[str]"
    intents: "frozenset[str]"
    temporal: "frozenset[str]"
    speech_acts: "frozenset[str]"
    modalities: "frozenset[str]"
    goals: "frozenset[str]"
    pii_levels: "frozenset[str]"
    #: What an adjustment of the voice begins with («TONE:»). The rest of it is one word.
    adjustments: "tuple[str, ...]" = ()
    #: From how many turns on a person's own neutral is used.
    baseline_turns: int = 1

    def __post_init__(self) -> None:
        if not self.valence or not all(is_number(v) and -1 <= v <= 1 for v in self.valence.values()):
            raise ValueError("valence is a number from -1 to 1 for each sentiment")
        if not (self.negative | self.positive) <= set(self.valence):
            raise ValueError("negative and positive are sentiments of valence")
        whole(self.baseline_turns, "baseline_turns", 1, 10 ** 6)


_SECTION = re.compile(r"[a-z][a-z0-9_]{0,39}")


@dataclass(frozen=True)
class ProfileRules:
    """What a profile is made of, and what is refused.

    ``sections`` is the closed schema: the keys of the answer, in the order they are shown. ``clinical_stems``
    is how the words of a diagnosis begin, in the languages the profile may be written in; ``not_clinical`` are
    the ordinary words that begin the same («manicure» beside «manic»), and ``unscanned`` the sections whose
    job is to say those words («this is not a diagnosis»).

    ``take_incomplete`` accepts an answer with a section missing, one that is no text, or one too long, which is
    cut. Unsafe: whoever reads half a profile does not know that it is half. ``take_flagged`` accepts a text with
    a figure nobody counted, a clinical word or personal data in it, and only FLAGS it. Unsafe where the reader
    may not look at the flags. Without it such a text is refused."""

    sections: "tuple[str, ...]"
    clinical_stems: "tuple[str, ...]"
    not_clinical: "tuple[str, ...]" = ()
    unscanned: "frozenset[str]" = frozenset()
    section_chars: int = 1000
    #: How many recaps the model reads, and how much of each.
    recaps: int = 0
    recap_chars: int = 1000
    #: How many of the last turns with a sentiment are «recent», and how many bad ones in a row are a streak.
    recent_turns: int = 8
    streak: int = 3
    max_adjustments: int = 12
    take_incomplete: bool = False
    take_flagged: bool = False

    def __post_init__(self) -> None:
        if not self.sections or isinstance(self.sections, str) or len(set(self.sections)) != len(self.sections) \
                or not all(_SECTION.fullmatch(key) for key in self.sections):
            raise ValueError("sections are the keys of the answer: different words in lower case")
        if isinstance(self.clinical_stems, str) or not self.clinical_stems \
                or not all(fold(stem).strip() for stem in self.clinical_stems):
            raise ValueError("clinical_stems is at least one: a rule nobody checks is a promise")
        if {fold(word) for word in self.not_clinical} & {fold(stem) for stem in self.clinical_stems}:
            raise ValueError("a word of not_clinical is a stem: it would never be found")
        if not self.unscanned < set(self.sections):
            raise ValueError("unscanned are some of the sections, and not all of them")
        for name, high in (("section_chars", 10_000), ("recap_chars", 100_000), ("recent_turns", 1000),
                           ("streak", 1000), ("max_adjustments", 1000)):
            whole(getattr(self, name), name, 1, high)
        whole(self.recaps, "recaps", 0, 100)
        switch(self.take_incomplete, "take_incomplete")
        switch(self.take_flagged, "take_flagged")

    @cached_property
    def clinical_patterns(self) -> "Mapping[str, re.Pattern[str]]":
        """``{stem: how it is found}``: at the start of a word that is not one of ``not_clinical``."""
        out = {}
        for stem in self.clinical_stems:
            begins = fold(stem)
            rest = [re.escape(fold(word)[len(begins):]) for word in self.not_clinical
                    if fold(word).startswith(begins)]
            out[stem] = re.compile(rf"\b{re.escape(begins)}" + (f"(?!{'|'.join(rest)})" if rest else ""))
        return out


@dataclass(frozen=True)
class ProfileTexts:
    """The prompt of one language, and its name as the prompt says it."""

    prompt: Prompt
    language: str

    def __post_init__(self) -> None:
        self.prompt.check("turns", "data")


#: ``(text) -> does it hold personal data?`` Only a literal ``False`` says that there is none.
FindPii = Callable[[str], bool]


# ── the signals ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class History:
    """What a reader of the store hands over: whose rows these are, and the rows.

    ``turns`` are shaped as :class:`~cogno_engram.types.TurnTrace`, in any order, and ``recaps`` as
    :class:`~cogno_engram.types.Session`, the newest first. Each says its ``scope``, which has to be the
    person's. ``asked`` is how many turns were asked for, and ``baseline`` the person's own neutral,
    ``{"valence_ema": …, "arousal_ema": …, "n": …}``. ``cut`` says that fewer were found because the reader
    stopped looking, and not because there are no more: the portrait then says it, in ``withheld``."""

    company: str
    person: str = field(repr=False)
    turns: "Sequence[Any]" = field(repr=False)
    recaps: "Sequence[Any]" = field(default=(), repr=False)
    asked: int = 0
    baseline: Any = field(default=None, repr=False)
    cut: bool = False


@dataclass
class Signals:
    """What was observed about one person, as counts. A profile may say no figure that is not here."""

    turns: int = 0
    window_start: str = ""
    window_end: str = ""
    sentiments: "dict[str, int]" = field(default_factory=dict)
    sentiment_pct: "dict[str, int]" = field(default_factory=dict)
    registers: "dict[str, int]" = field(default_factory=dict)
    dominant_register: str = ""
    #: Runs of bad turns, of :attr:`ProfileRules.streak` or more, and the longest run of any length.
    frustration_streaks: int = 0
    longest_frustration_streak: int = 0
    intents: "dict[str, int]" = field(default_factory=dict)
    goal_statuses: "dict[str, int]" = field(default_factory=dict)
    temporal: "dict[str, int]" = field(default_factory=dict)
    speech_acts: "dict[str, int]" = field(default_factory=dict)
    modalities: "dict[str, int]" = field(default_factory=dict)
    pii_risk: "dict[str, int]" = field(default_factory=dict)
    emotional_overrides: int = 0
    voice_adjustments: "dict[str, int]" = field(default_factory=dict)
    #: Over the turns with a sentiment, from -1 to 1; ``None`` when there is none.
    valence_mean: "Optional[float]" = None
    recent_valence_mean: "Optional[float]" = None
    baseline: "Optional[dict[str, Any]]" = None
    #: The recaps: somebody's own words, retold.
    sessions: "list[dict[str, str]]" = field(default_factory=list)
    evidence: "dict[str, int]" = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"<Signals of {self.turns} turns>"

    def to_dict(self) -> "dict[str, Any]":
        return asdict(self)

    def prompt_dict(self) -> "dict[str, Any]":
        """What the model is sent: the same, with every moment reduced to its day. The hour of a turn is no
        signal, and its digits would make room for figures nobody counted."""
        out = self.to_dict()
        for held in (out, *out["sessions"]):
            for key in ("window_start", "window_end", "started_at", "ended_at"):
                if key in held:
                    held[key] = held[key][:10]
        return out

    def data(self) -> str:
        """The block of the prompt."""
        return json.dumps(self.prompt_dict(), ensure_ascii=False, indent=1)


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_MOMENT = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ][\d:.]{1,20}(?:Z|[+-][\d:]{2,9})?)?", re.ASCII)


def _figure(token: str) -> str:
    """One spelling for each figure: «70», «70.0» and «70,0» are one, and every digit counts."""
    exact = f"{Decimal(token.replace(',', '.')):f}"
    whole_part, _, rest = exact.partition(".")
    return (whole_part.lstrip("0") or "0") + (f".{rest.rstrip('0')}" if rest.rstrip("0") else "")


def figures_in(text: str) -> "set[str]":
    """The figures of a text: a whole day (``YYYY-MM-DD``) is one, and then every other number."""
    return {_figure(token) for token in _NUMBER.findall(_DAY.sub(" ", text))} | set(_DAY.findall(text))


def _moment(value: Any) -> str:
    """A moment as it is written, or "": only a moment goes to a prompt as one."""
    if isinstance(value, datetime):
        return value.isoformat()
    return value if isinstance(value, str) and _MOMENT.fullmatch(value) else ""


def _in_order(row: Any) -> "tuple[float, str, int]":
    """Where a turn stands. One with no moment is the oldest: it must not pass for the newest."""
    at, turn = getattr(row, "created_at", None), getattr(row, "turn_n", 0)
    try:
        when = at.timestamp() if isinstance(at, datetime) else float("-inf")
    except (OverflowError, ValueError, OSError):
        when = float("-inf")
    return when, str(getattr(row, "session_id", "")), turn if isinstance(turn, int) else 0


def newest_turn(turns: "Sequence[Any]") -> str:
    """Which turn is the last one. It is another one as soon as the person writes again."""
    if not turns:
        return ""
    last = max(turns, key=_in_order)
    return (f"{getattr(last, 'session_id', '')}:{getattr(last, 'turn_n', 0)}:"
            f"{_moment(getattr(last, 'created_at', None))}")


def _label(value: Any) -> str:
    return str(value or "").strip().upper()


def _ranked(counted: "Counter[str]", most: "Optional[int]" = None) -> "dict[str, int]":
    """The most frequent first, by name on a tie."""
    return dict(sorted(counted.items(), key=lambda item: (-item[1], item[0]))[:most])


def _baseline(state: Any, labels: SignalLabels) -> "Optional[dict[str, Any]]":
    """The person's own neutral, or ``None`` when it is not a number of a number of turns."""
    if not isinstance(state, Mapping):
        return None
    valence, arousal, n = state.get("valence_ema"), state.get("arousal_ema"), whole_or_none(state.get("n") or 0)
    if not is_number(valence) or n is None:
        return None
    return {"valence_ema": round(float(valence), 3),                      # type: ignore[arg-type]
            "arousal_ema": round(float(arousal), 3) if is_number(arousal) else None,  # type: ignore[arg-type]
            "n": n, "in_use": n >= labels.baseline_turns}


def _mean(values: "Sequence[float]") -> "Optional[float]":
    return round(sum(values) / len(values), 3) if values else None


_ONE_WORD = re.compile(r"[A-Z0-9_:.\-]{1,80}", re.ASCII)


def aggregate(turns: "Sequence[Any]", *, labels: SignalLabels, rules: ProfileRules,
              recaps: "Iterable[Any]" = (), baseline: Any = None) -> Signals:
    """The noted turns, counted. A turn is its ``trace``, a mapping with ``ner``, ``id`` and ``superego``.

    A turn whose sentiment is not in the list neither makes a streak longer nor ends it: nobody read it. The
    recaps are taken as they are given, and only those with a text."""
    counted: "dict[str, Counter[str]]" = {name: Counter() for name in (
        "sentiment", "parole", "intent", "temporal", "speech_act", "modality", "pii_risk", "goal", "adjustment")}
    listed = {"parole": labels.registers, "intent": labels.intents, "temporal": labels.temporal,
              "speech_act": labels.speech_acts, "modality": labels.modalities, "pii_risk": labels.pii_levels}
    valences: "list[float]" = []
    moments: "list[str]" = []
    seen = overrides = streaks = longest = run = 0
    for row in sorted(turns, key=_in_order):
        trace = getattr(row, "trace", None)
        if not isinstance(trace, Mapping):
            continue
        seen += 1
        if moment := _moment(getattr(row, "created_at", None)):
            moments.append(moment)
        ner, goal, voice = (part if isinstance(part := trace.get(key), Mapping) else {}
                            for key in ("ner", "id", "superego"))
        sentiment = _label(ner.get("sentiment"))
        if sentiment in labels.valence:
            counted["sentiment"][sentiment] += 1
            valences.append(labels.valence[sentiment])
            run = run + 1 if sentiment in labels.negative else 0
            longest = max(longest, run)
            streaks += run == rules.streak                         # counted once, when it becomes one
        for key, allowed in listed.items():
            if (label := _label(ner.get(key))) in allowed:
                counted[key][label] += 1
        if (label := _label(goal.get("goal_status"))) in labels.goals:
            counted["goal"][label] += 1
        overrides += bool(goal.get("emotional_override"))
        adjustments = voice.get("adjustments")
        for made in adjustments if isinstance(adjustments, (list, tuple)) else ():
            if (label := _label(made)).startswith(labels.adjustments) and _ONE_WORD.fullmatch(label):
                counted["adjustment"][label] += 1
    read = sum(counted["sentiment"].values())
    registers, goals, pii = _ranked(counted["parole"]), counted["goal"], counted["pii_risk"]
    sessions = [{"started_at": _moment(getattr(recap, "started_at", None)),
                 "ended_at": _moment(getattr(recap, "ended_at", None)), "summary": text}
                for recap in recaps if (text := str(getattr(recap, "summary", "") or "").strip())]
    return Signals(
        turns=seen, window_start=min(moments, default=""), window_end=max(moments, default=""),
        sentiments=_ranked(counted["sentiment"]),
        sentiment_pct=_ranked(Counter({k: int(round(100 * n / read)) for k, n in counted["sentiment"].items()})),
        registers=registers, dominant_register=next(iter(registers), ""),
        frustration_streaks=streaks, longest_frustration_streak=longest,
        intents=_ranked(counted["intent"]), goal_statuses=_ranked(goals), temporal=_ranked(counted["temporal"]),
        speech_acts=_ranked(counted["speech_act"]), modalities=_ranked(counted["modality"]),
        pii_risk=_ranked(pii), emotional_overrides=overrides,
        voice_adjustments=_ranked(counted["adjustment"], rules.max_adjustments),
        valence_mean=_mean(valences), recent_valence_mean=_mean(valences[-rules.recent_turns:]),
        baseline=_baseline(baseline, labels), sessions=sessions,
        evidence={
            "turns": seen, "turns_with_sentiment": read,
            "negative_turns": sum(counted["sentiment"][s] for s in labels.negative),
            "positive_turns": sum(counted["sentiment"][s] for s in labels.positive),
            "frustration_streaks": streaks, "longest_frustration_streak": longest,
            "emotional_overrides": overrides, "pii_high_or_critical": pii["HIGH"] + pii["CRITICAL"],
            "goals_completed": goals["COMPLETED"], "goals_abandoned": goals["ABANDONED"],
            "sessions_with_summary": len(sessions)})


# ── the answer of the model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Sections:
    """The sections of a profile that may be shown, or why there is none."""

    texts: "Mapping[str, str]" = field(default_factory=dict, repr=False)
    flags: "tuple[str, ...]" = field(default=(), repr=False)
    reason: str = ""
    detail: str = ""


def ungrounded(sections: "Mapping[str, str]", signals: Signals) -> "list[str]":
    """The figures of the text that are not in what the model was sent, in the order they are read. The data
    is the text of the prompt itself, so what is allowed is what was seen."""
    allowed = figures_in(json.dumps(signals.prompt_dict(), ensure_ascii=False))
    return list(dict.fromkeys(figure for text in sections.values() for figure in sorted(figures_in(text))
                              if figure not in allowed))


def clinical(sections: "Mapping[str, str]", rules: ProfileRules) -> "list[str]":
    """The stems of :attr:`ProfileRules.clinical_stems` the text uses, outside the unscanned sections."""
    text = fold(" ".join(value for key, value in sections.items() if key not in rules.unscanned))
    return [stem for stem, pattern in rules.clinical_patterns.items() if pattern.search(text)]


def _section_text(value: Any) -> str:
    """One section as one line. A list is joined: it is the same text in another shape."""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(item).strip() for item in value)
    return "" if value is None or isinstance(value, (Mapping, bool)) else " ".join(str(value).split())


def _is_text(value: Any) -> bool:
    return isinstance(value, str) or (isinstance(value, list) and all(isinstance(item, str) for item in value))


def read_profile(answer: str, signals: Signals, rules: ProfileRules, find_pii: FindPii) -> Sections:
    """The answer of a model as the sections of ``rules``, or the reason it is no profile.

    It is a JSON object with every section and a text in each. A key that is not a section is dropped and
    counted, and what it held is nowhere in the answer of this function. The thinking is looked for in the
    answer, in its envelope and in each section, because JSON may hold it escaped. An address, a link or a tag
    refuses it whatever the rules take. Then the three checks of the text."""
    if len(answer) > reply.MAX_REPLY_CHARS:
        return Sections(reason=TOO_LONG)
    text, thought = reply.strip_thinking(answer)
    unread = reply.unfinished_thinking(text)
    if (inside := reply.open_envelope(text)) is not None:
        text, hidden = reply.strip_thinking(inside)       # what was escaped in the JSON can be read only now
        thought, unread = thought or hidden, unread or reply.unfinished_thinking(text)
    found: Any = None if unread else reply.json_object(text)
    if found is None:
        return Sections(reason=NOT_READABLE)
    if len(found) == 1 and isinstance(inner := next(iter(found.values())), Mapping) \
            and any(key.strip().lower() in rules.sections for key in inner):
        found = inner                             # {"profile": {the sections}}
    held = {key.strip().lower(): value for key, value in found.items()}
    texts, short = {}, 0
    for key in rules.sections:
        value, hidden = reply.strip_thinking(_section_text(held.get(key)))
        if reply.unfinished_thinking(value):
            return Sections(reason=NOT_READABLE)
        value, thought = " ".join(value.split()), thought or hidden
        if not value:
            continue
        cut = cut_at_a_word(value, rules.section_chars)
        short += cut != value or not _is_text(held[key])
        texts[key] = cut
    flags = (["cot_stripped"] if thought else []) + (["json_unwrapped"] if inside is not None else [])
    if unknown := len(set(held) - set(rules.sections)):
        flags.append(f"unknown_sections_dropped:{unknown}")
    if not texts:
        return Sections(reason=EMPTY)
    missing = [key for key in rules.sections if key not in texts]
    if (missing or short) and rules.take_incomplete is not True:
        return Sections(reason=INCOMPLETE, detail=f"missing={len(missing)} not_whole={short}")
    if any(reply.live_marks(text) for text in texts.values()):
        return Sections(reason=NOT_PROSE)
    flags += [f"section_missing:{key}" for key in missing]
    return _checked(texts, flags, signals, rules, find_pii)


def _checked(texts: "dict[str, str]", flags: "list[str]", signals: Signals, rules: ProfileRules,
             find_pii: FindPii) -> Sections:
    figures, stems = ungrounded(texts, signals), clinical(texts, rules)
    personal = _holds_personal_data(texts, find_pii)
    if personal is None:
        return Sections(reason=PII_UNREADABLE)
    if (figures or stems or personal) and rules.take_flagged is not True:
        return Sections(reason=FLAGGED,
                        detail=f"figures={len(figures)} clinical={len(stems)} pii={int(personal)}")
    flags += [f"ungrounded_figure:{figure}" for figure in figures] + [f"clinical_term:{s}" for s in stems]
    if personal:
        flags.append(_PERSONAL)
    return Sections(texts=texts, flags=tuple(flags))


_PERSONAL = "pii:flagged_in_output"


def _holds_personal_data(texts: "Mapping[str, str]", find_pii: FindPii) -> "Optional[bool]":
    """What ``find_pii`` says of the whole text, or ``None`` when nobody could check it."""
    try:
        return find_pii(" ".join(texts.values())) is not False
    except Exception as exc:                      # noqa: BLE001 — a text nobody could check is not shown
        gate_failed("pii", exc)
        return None


def still_shown(texts: "Mapping[str, str]", flags: "tuple[str, ...]", rules: ProfileRules,
                find_pii: FindPii) -> Sections:
    """A profile that was written before, about to be handed to one more reader. It is checked for personal data
    again, by the check of whoever hands it out: the one that let it be kept may have known less."""
    personal = _holds_personal_data(texts, find_pii)
    if personal is None:
        return Sections(reason=PII_UNREADABLE)
    if personal and rules.take_flagged is not True:
        return Sections(reason=FLAGGED, detail="figures=0 clinical=0 pii=1")
    return Sections(texts=texts, flags=flags + ((_PERSONAL,) if personal and _PERSONAL not in flags else ()))
