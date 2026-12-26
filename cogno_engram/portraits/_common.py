"""What every portrait shares: whose it is, who may read it, who pays for it, and why it is refused."""

from __future__ import annotations

import inspect
import logging
import math
import string
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from typing import Any, Optional

logger = logging.getLogger("cogno_engram.portraits")

#: The two portraits: a paragraph about who somebody is related to, and a profile of how they communicate.
RELATIONS, PROFILE = "relations", "profile"

# ── the refusals ─────────────────────────────────────────────────────────────────────────

COMPANY_MISSING, PERSON_MISSING, ACTOR_MISSING = "company_missing", "person_missing", "actor_missing"
ROLE_REFUSED = "role_refused"
QUOTA_REFUSED, QUOTA_UNREADABLE = "quota_refused", "quota_unreadable"
LANGUAGE_UNKNOWN = "language_unknown"
ROWS_UNREADABLE, FOREIGN_ROWS = "rows_unreadable", "foreign_rows"
MODEL_FAILED = "model_failed"
NOT_READABLE, NOT_PROSE, EMPTY, INCOMPLETE, TOO_LONG = (
    "not_readable", "not_prose", "empty", "incomplete", "too_long")
UNKNOWN_NAME, UNKNOWN_RELATION = "unknown_name", "unknown_relation"
FLAGGED, PII_UNREADABLE = "flagged", "pii_unreadable"
FORGOTTEN = "forgotten"

#: Why the ANSWER of a model is not a portrait. None of them ever keeps or shows what it wrote.
ANSWER_REFUSALS = (NOT_READABLE, NOT_PROSE, EMPTY, INCOMPLETE, TOO_LONG, UNKNOWN_NAME, UNKNOWN_RELATION,
                   FLAGGED, PII_UNREADABLE)

#: The closed list of reasons there is no portrait.
REFUSALS = (COMPANY_MISSING, PERSON_MISSING, ACTOR_MISSING, ROLE_REFUSED, QUOTA_REFUSED, QUOTA_UNREADABLE,
            LANGUAGE_UNKNOWN, ROWS_UNREADABLE, FOREIGN_ROWS, MODEL_FAILED, *ANSWER_REFUSALS, FORGOTTEN)

#: Why a block did not go to the model: the caller gave no guard, or the guard did not answer text.
NO_GUARD, GUARD_FAILED = "no_guard", "guard_failed"


@dataclass(frozen=True)
class Spend:
    """What one request cost, in counts. ``actor`` is who asked, never the person the portrait is of."""

    actor: str = field(repr=False)
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    #: Calls that were made, and how many of them came back with an answer.
    calls: int = 0
    answered: int = 0
    #: ``False`` when an answer came with a count that is not a number: the total is then short.
    measured: bool = True
    #: ``False`` when ``on_usage`` failed: the tokens were spent and the ledger does not have them.
    recorded: bool = True


class PortraitRefused(RuntimeError):
    """There is no portrait. ``reason`` is one of :data:`REFUSALS`; ``detail`` is counts and words of closed
    lists. Neither quotes a name, an id, a message or what a model wrote.

    ``spend`` is what the refused answer cost, when a model was asked. ``note`` is what the caller's own quota
    check wanted to say (:class:`QuotaAnswer`): it is handed back as it came and is in no text of this one."""

    def __init__(self, reason: str, detail: str = "", *, spend: "Optional[Spend]" = None,
                 note: Any = None) -> None:
        if reason not in REFUSALS:
            raise ValueError("not a reason of the list")
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail, self.spend, self.note = reason, detail, spend, note

    def __reduce__(self) -> "tuple[Any, ...]":
        """It travels between processes with its reason and what it cost; the caller's note stays."""
        return _refused_again, (self.reason, self.detail, self.spend)


def _refused_again(reason: str, detail: str, spend: "Optional[Spend]") -> PortraitRefused:
    return PortraitRefused(reason, detail, spend=spend)


# ── the values a caller gives ────────────────────────────────────────────────────────────

#: Above this an id is a mistake, not an id.
MAX_ID_CHARS = 512


def required(value: object, reason: str) -> str:
    """The id of a company, a person or an actor, or a refusal. A blank one names nobody, and a portrait of
    nobody is somebody else's."""
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > MAX_ID_CHARS or not text.isprintable():
        raise PortraitRefused(reason)
    return text


def whole(value: object, name: str, low: int, high: int) -> int:
    """A whole number from ``low`` to ``high``. ``True`` is not 1 here."""
    if not is_whole(value, low, high):
        raise ValueError(f"{name} is a whole number from {low} to {high}")
    return value                                                          # type: ignore[return-value]


def is_whole(value: object, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def is_number(value: object) -> bool:
    """A finite number. ``True``, NaN and infinity are not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:                         # an int with more digits than a float holds
        return False


def number(value: object, name: str, low: float, high: float) -> float:
    if not is_number(value) or not low <= value <= high:                  # type: ignore[operator]
        raise ValueError(f"{name} is a number from {low:g} to {high:g}")
    return float(value)                                                   # type: ignore[arg-type]


def switch(value: object, name: str) -> bool:
    """A switch is the literal ``True`` or ``False``: a text or a 1 arms nothing."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} is True or False")
    return value


async def answer_of(called: "Callable[..., Any]", *args: Any) -> Any:
    """What ``called`` answers, awaited when it is awaitable."""
    result = called(*args)
    return await result if inspect.isawaitable(result) else result


# ── who may read ─────────────────────────────────────────────────────────────────────────

#: ``(role, company, person, kind) -> may this role read it?`` Only a literal ``True`` is a yes.
MayRead = Callable[[str, str, str, str], Any]


async def require_reader(may_read: "Optional[MayRead]", role: object, company: str, person: str,
                         kind: str) -> None:
    """Refuse, unless the caller's check says the literal ``True`` for this role. A blank role, no check, a
    check that fails and any other answer are all a no. It is asked on EVERY read, a kept portrait included."""
    if not isinstance(role, str) or not role.strip() or not callable(may_read):
        raise PortraitRefused(ROLE_REFUSED)
    allowed: Any = None
    try:
        allowed = await answer_of(may_read, role, company, person, kind)
    except Exception as exc:                      # noqa: BLE001 — whatever it was, it did not say yes
        gate_failed("role", exc)
    if allowed is not True:
        raise PortraitRefused(ROLE_REFUSED)


def only_roles(*roles: str) -> MayRead:
    """A ``may_read`` that lets these roles in, compared as they are written, and nobody else."""
    if not roles or not all(isinstance(role, str) and role.strip() for role in roles):
        raise ValueError("name at least one role")
    allowed = frozenset(roles)

    def may_read(role: str, company: str, person: str, kind: str) -> bool:
        return role in allowed
    return may_read


def any_role(role: str, company: str, person: str, kind: str) -> bool:
    """A ``may_read`` that lets EVERY role in. Unsafe on its own: a portrait is what a company thinks of a
    person. It is for a caller whose own door checked the reader before it called."""
    return True


# ── who pays ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QuotaAnswer:
    """The quota's answer. ``limits`` goes to ``model_for`` as it came; ``note`` goes back to the caller on
    :attr:`PortraitRefused.note`, and is never logged."""

    allowed: bool
    limits: Any = field(default=None, repr=False)
    note: Any = field(default=None, repr=False)


#: ``(company, actor, kind) -> may this one spend?`` A :class:`QuotaAnswer`, or a literal ``True`` or ``False``.
Quota = Callable[[str, str, str], Any]


async def ask_quota(quota: "Optional[Quota]", company: str, actor: str, kind: str) -> "tuple[str, QuotaAnswer]":
    """``("", answer)`` when the spend is allowed, else the reason it is not. No quota, one that fails and one
    that answers anything else are unreadable, and an unreadable quota runs no model."""
    no = QuotaAnswer(False)
    if not callable(quota):
        return QUOTA_UNREADABLE, no
    said: Any = None
    try:
        said = await answer_of(quota, company, actor, kind)
    except Exception as exc:                      # noqa: BLE001 — an unreadable quota is a no
        gate_failed("quota", exc)
    if isinstance(said, bool):
        said = QuotaAnswer(said)
    if not isinstance(said, QuotaAnswer) or not isinstance(said.allowed, bool):
        return QUOTA_UNREADABLE, no
    return ("", said) if said.allowed else (QUOTA_REFUSED, said)


def no_quota(company: str, actor: str, kind: str) -> bool:
    """A ``quota`` that allows EVERYTHING. Unsafe where somebody pays for the model: nothing stops a page that
    reloads by itself."""
    return True


@dataclass(frozen=True)
class Usage:
    """One answer of a model, to be paid for. It names who asked and never the person the portrait is of:
    reading about somebody must not use up what that person may spend. No text is carried."""

    kind: str
    company: str
    actor: str = field(repr=False)
    model: str
    tokens_in: int
    tokens_out: int
    #: ``False`` when the model gave no count that is a number: the zeros are then unknown, not free.
    measured: bool = True


#: The caller's ledger. What it raises is logged, costs nobody the portrait, and is on :attr:`Spend.recorded`.
OnUsage = Callable[[Usage], Any]


async def unmetered(usage: Usage) -> None:
    """The ``on_usage`` of a caller that keeps no ledger. There is no default for it, because a call nobody
    counts is a bill nobody can explain: passing this one says it was meant."""


async def report_usage(on_usage: OnUsage, usage: Usage) -> bool:
    try:
        await answer_of(on_usage, usage)
    except Exception as exc:                      # noqa: BLE001 — the work is done; the bill is short
        logger.warning("stage=portraits event=portrait_usage_lost kind=%s error=%s", usage.kind,
                       type(exc).__name__)
        return False
    return True


def whole_or_none(value: object) -> "Optional[int]":
    """A count, or ``None`` when that is not one."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if is_whole(value, 0, 10 ** 12) else None                # type: ignore[return-value]


# ── what somebody wrote, on its way to a prompt ──────────────────────────────────────────

#: Where a text a person wrote is about to stand: their name in a sentence of the prompt, a name inside a
#: fact, or the recap of a conversation.
IN_SENTENCE, IN_FACT, IN_RECAP = "sentence", "fact", "recap"

#: ``(text, place) -> the text a prompt may carry``. Every text a person wrote goes through it.
Guard = Callable[[str, str], str]


def as_written(text: str, place: str) -> str:
    """A ``guard`` that guards NOTHING. Unsafe: a name or a recap may hold an order, and the model reads it as
    it was written. It is for a caller that guarded the texts before it handed them over."""
    return text


def guarded(guard: "Optional[Guard]", texts: "Iterable[tuple[str, str]]") -> "tuple[list[str], str]":
    """``(every text, guarded, "")``, or ``([], why)``: with no guard, or one that fails on a single text, none
    of them goes to a prompt."""
    if not callable(guard):
        return [], NO_GUARD
    out: "list[str]" = []
    for text, place in texts:
        try:
            safe = guard(text, place)
        except Exception as exc:                  # noqa: BLE001 — a text that was not guarded does not go
            gate_failed("guard", exc)
            return [], GUARD_FAILED
        if not isinstance(safe, str):
            return [], GUARD_FAILED
        out.append(safe)
    return out, ""


#: ``(text) -> does it hold personal data?`` Only a literal ``False`` says that there is none.
FindPii = Callable[[str], bool]


def personal_data(text: str, find_pii: FindPii) -> "Optional[bool]":
    """What ``find_pii`` says of the text, or ``None`` when nobody could check it."""
    try:
        return find_pii(text) is not False
    except Exception as exc:                      # noqa: BLE001 — a text nobody could check is not shown
        gate_failed("pii", exc)
        return None


def gate_failed(gate: str, exc: BaseException) -> None:
    logger.warning("stage=portraits event=portrait_gate_failed gate=%s error=%s", gate, type(exc).__name__)


# ── the prompt ───────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Prompt:
    """The two texts a model reads, written by the caller. They are used byte for byte, and only the fields
    in braces are filled in (a brace of the text itself is written twice).

    ``system`` takes ``{language}``. ``user`` takes ``{data}``, which it has to hold, and ``{contact}`` in the
    paragraph or ``{turns}`` in the profile."""

    system: str = field(repr=False)
    user: str = field(repr=False)

    def check(self, *user_fields: str) -> None:
        """Refuse a text with a field nobody fills in, or a ``user`` that never shows the data."""
        if _fields(self.system) - {"language"}:
            raise ValueError("the system text takes {language} and no other field")
        fields = _fields(self.user)
        if fields - set(user_fields) or "data" not in fields:
            raise ValueError("the user text takes " + ", ".join(f"{{{f}}}" for f in user_fields)
                             + ", and has to hold {data}")

    def render(self, language: str, **values: Any) -> "tuple[str, str]":
        return self.system.format(language=language), self.user.format(**values)


def digest_of(*texts: str) -> str:
    """Which texts these are, each told apart from the next. A portrait is kept under the text it was written
    from: one byte of it that changes, or that was erased, is another portrait."""
    whole_text = "".join(f"{len(text)}:{text}" for text in texts)
    return sha256(whole_text.encode("utf-8", "surrogatepass")).hexdigest()


def _fields(text: str) -> "set[str]":
    fields = set()
    for _, name, spec, conversion in string.Formatter().parse(text):
        if name is not None:
            fields.add(name + (f":{spec}" if spec else "") + (f"!{conversion}" if conversion else ""))
    return fields


# ── the portrait ─────────────────────────────────────────────────────────────────────────

#: Who wrote it: a model, code (from the same facts), or nobody, because there is nothing to tell.
BY_MODEL, BY_CODE, BY_NOBODY = "model", "code", "nobody"


@dataclass(frozen=True)
class Portrait:
    """One portrait. Its text, whose it is and what was found in it are left out of its ``repr``.

    It is DATA about a person, and names other people. A caller that puts one in a prompt guards it first."""

    kind: str
    company: str
    person: str = field(repr=False)
    written_by: str
    language: str
    at: datetime
    #: The paragraph of the relations; "" in a profile.
    paragraph: str = field(default="", repr=False)
    #: The sections of a profile, in the order of its rules; empty in the relations.
    sections: "Mapping[str, str]" = field(default_factory=dict, repr=False)
    #: What a profile was written from (:class:`~cogno_engram.portraits.profile.Signals`).
    signals: Any = field(default=None, repr=False)
    #: What was found in the text, or done to it, in words of a closed list.
    flags: "tuple[str, ...]" = field(default=(), repr=False)
    #: What did not go to the model, and why: ``"facts:no_guard"``, ``"recaps:guard_failed"``, ``"turns:cut"``.
    withheld: "tuple[str, ...]" = ()
    #: Why each answer of the model was refused, in order. Then the paragraph was written by code.
    refused: "tuple[str, ...]" = ()
    model: str = ""
    counts: "Mapping[str, int]" = field(default_factory=dict)
    #: Of the facts of a paragraph, to tell that they changed; "" in a profile.
    digest: str = field(default="", repr=False)
    #: It was kept, or somebody else's request for the same one was already running: it cost nothing.
    cached: bool = False
    spend: "Optional[Spend]" = None

    def __bool__(self) -> bool:
        """``False`` when there was nothing to tell."""
        return self.written_by != BY_NOBODY


#: ``(company, person) -> the rows a portrait is written from``. It is asked only after the role was let in.
Read = Callable[[str, str], "Awaitable[Any]"]
