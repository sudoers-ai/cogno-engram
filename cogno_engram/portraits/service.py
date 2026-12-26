"""The two portraits, from the question to the answer.

Every request goes the same way, and each step can only stop it:

1. the company, the person and who asks are named, and the ROLE is let in. Nothing was read yet;
2. the rows are read, and have to be the ones of that person of that company;
3. a portrait kept from the same text is served, after it was checked for this reader. One that is being
   written is waited for, not paid for twice;
4. what a person wrote goes through the guard, or does not go to the model;
5. the QUOTA is asked, then the model, and the answer is paid for whatever it says;
6. the answer is read, and is a portrait or is nothing. A portrait is kept. Why there was none is remembered
   for ``fresh_every_s``, so that a page that asks again at once does not pay for the same answer.

Somebody who is forgotten in the middle of it has no portrait at the end: :meth:`_Desk.forget`."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Generic, Optional, TypeVar

from cogno_engram.portraits import profile, relations
from cogno_engram.portraits._common import (ACTOR_MISSING, BY_CODE, BY_MODEL, BY_NOBODY, COMPANY_MISSING,
                                            FLAGGED, FOREIGN_ROWS, FORGOTTEN, IN_FACT, IN_RECAP,
                                            IN_SENTENCE, LANGUAGE_UNKNOWN, MODEL_FAILED, PERSON_MISSING,
                                            PII_UNREADABLE, PROFILE, QUOTA_REFUSED, QUOTA_UNREADABLE, RELATIONS,
                                            ROWS_UNREADABLE, FindPii, Guard, MayRead, OnUsage, Portrait,
                                            PortraitRefused, Quota, Read, Spend, Usage, answer_of, ask_quota,
                                            digest_of, gate_failed, guarded, logger, number, personal_data,
                                            report_usage, require_reader, required, switch, whole_or_none)
from cogno_engram.portraits.history import ScopeOf, scope_for
from cogno_engram.portraits.profile import History, ProfileRules, ProfileTexts, SignalLabels
from cogno_engram.portraits.relations import EdgeFact, RelationRows, RelationRules, RelationTexts
from cogno_engram.portraits.shelf import PortraitShelf, Refusal

__all__ = ["FRESH_THROTTLED", "ModelFor", "PortraitParts", "ProfilePortraits", "RelationPortraits"]

#: ``(company, limits) -> the model that writes for it``: anything with an awaitable ``generate(system, prompt)``
#: that answers ``(text, tokens in, tokens out)``. ``limits`` is what the quota answered with.
ModelFor = Callable[[str, Any], Any]

#: The flag of a kept portrait that was served to somebody who asked for a fresh one too soon.
FRESH_THROTTLED = "fresh_throttled"

#: Before the key of a portrait: what stands there is why the last answer was none.
_REFUSED = "refused"

_Texts = TypeVar("_Texts", RelationTexts, ProfileTexts)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, kw_only=True)
class PortraitParts:
    """What the caller brings, for either portrait.

    ``may_read``, ``quota`` and ``guard`` have to be said, and may be ``None``: then nobody reads, no model
    runs, and nothing a person wrote goes to a prompt."""

    #: ``(role, company, person, kind)`` → the literal ``True``, or the request is refused.
    may_read: "Optional[MayRead]"
    #: ``(company, actor, kind)`` → a :class:`QuotaAnswer`. Asked before every call of a model.
    quota: "Optional[Quota]"
    #: ``(text, place)`` → the text a prompt may carry.
    guard: "Optional[Guard]"
    model_for: ModelFor
    #: Told of every answer of a model, the refused ones too, and the ones that came while the person was being
    #: forgotten: they cost the same.
    on_usage: OnUsage
    #: Where portraits are kept. The two kinds may share one.
    shelf: PortraitShelf
    #: Somebody who asks for a fresh one sooner than this after the last one is served the last one. So is
    #: whoever asks again this soon after a model was asked and there was no portrait: they are told the same
    #: reason, or given the same paragraph written by code, and no model runs. 0 asks a model every time.
    fresh_every_s: float = 60.0
    #: Two requests for one portrait at the same time are one call of the model. ``False`` pays for each.
    share_in_flight: bool = True
    #: How long :meth:`forget` waits for the requests it stopped.
    forget_wait_s: float = 5.0
    now: "Callable[[], datetime]" = _utc_now

    def __post_init__(self) -> None:
        if not callable(self.model_for):
            raise TypeError("model_for is a callable")
        if not callable(self.on_usage):
            raise TypeError("on_usage is a callable; pass unmetered to keep no ledger")
        number(self.fresh_every_s, "fresh_every_s", 0, 86_400)
        number(self.forget_wait_s, "forget_wait_s", 0, 60)
        switch(self.share_in_flight, "share_in_flight")


class _Void(Exception):
    """The person was forgotten while this request was going."""


class _Errand:
    """One request that is going. Forgetting the person makes it void and stops the step it is in."""

    def __init__(self) -> None:
        self.void = False
        self.ended = asyncio.Event()
        self._step: "Optional[asyncio.Future[Any]]" = None

    def stop(self) -> None:
        self.void = True
        if self._step is not None:
            self._step.cancel()

    def check(self) -> None:
        if self.void:
            raise _Void

    async def wait(self, step: "Awaitable[Any]",
                   came: "Optional[Callable[[Any], Awaitable[None]]]" = None) -> Any:
        """What ``step`` answers, unless the person is forgotten meanwhile. ``came`` is told of every answer that
        came, and before anything else is decided: it was spent, also when the person was forgotten or the caller
        gave up in the same moment. It does not raise."""
        task = asyncio.ensure_future(step)
        self._step = task
        try:
            answer = await task
        except (asyncio.CancelledError, Exception):
            if came is not None and task.done() and not task.cancelled() and task.exception() is None:
                await came(task.result())         # it had answered, and it is the caller that gave up
            if self.void:                         # whatever the step made of being stopped
                raise _Void from None
            raise                                 # it failed by itself, or it is the caller that gave up
        finally:
            self._step = None
        if came is not None:
            await came(answer)
        self.check()
        return answer


@dataclass(repr=False)
class _Flight:
    """A portrait that is being written, and those who wait for it. With no portrait and no reason, whoever was
    writing gave up or could not pay, and the next one writes."""

    landed: asyncio.Event = field(default_factory=asyncio.Event)
    portrait: "Optional[Portrait]" = None
    refused: "Optional[PortraitRefused]" = None


@dataclass(repr=False)
class _Work:
    """What one portrait is written from: what it is kept under, what the model reads, and the portrait as it is
    before anybody wrote it."""

    blank: Portrait
    key: "tuple[Any, ...]"
    texts: Any = None
    system: str = ""
    prompt: str = ""
    #: What the model reads, guarded: the paragraph is checked against these.
    facts: "Sequence[EdgeFact]" = ()
    label: str = ""
    #: The same as the graph has them, for the paragraph code writes: a guard's marks are for a model.
    plain: "Sequence[EdgeFact]" = ()
    name: str = ""
    dropped: int = 0


class _Desk(Generic[_Texts]):
    """What the two portraits share."""

    kind: str

    def __init__(self, parts: PortraitParts, texts_for: "Callable[[str], Optional[_Texts]]",
                 find_pii: FindPii) -> None:
        if not callable(texts_for):
            raise TypeError("texts_for is a callable: the texts of a language, or None")
        if not callable(find_pii):
            raise TypeError("find_pii is a callable: a portrait nobody checks for personal data is not shown")
        self._find_pii = find_pii
        self._parts, self._shelf = parts, parts.shelf
        self._texts_for: "Callable[[str], Optional[_Texts]]" = texts_for
        self._flights: "dict[tuple[Any, ...], _Flight]" = {}

    # ── forgetting ───────────────────────────────────────────────────────────────────────

    async def forget(self, company: str, person: str) -> int:
        """Let go of all that the SHELF holds of this person of this company, and answer how much there was: the
        portraits that were kept, and the requests that were going, of every engine over that shelf. Those stop
        where they are and end as ``forgotten``, with nothing kept. It waits for them for ``forget_wait_s``; one
        that does not end by then still counts in :meth:`held`."""
        whose = required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
        gone = self._shelf.forget(*whose)
        await self._shelf.settled(*whose, wait_s=self._parts.forget_wait_s)
        return gone

    def held(self, company: str, person: str) -> int:
        """How much is held of this person of this company: portraits kept, and requests still going."""
        return self._shelf.held(company, person)

    # ── one request ──────────────────────────────────────────────────────────────────────

    async def _write(self, **asked: Any) -> Portrait:
        """The request, and a refusal that carries nothing but itself. A task written in Python resumes a request
        inside its own ``except``, and Python would then chain to the refusal what the caller's piece raised,
        which may quote a name or the prompt."""
        try:
            return await self._answer(**asked)
        except PortraitRefused as exc:
            exc.__cause__ = exc.__context__ = None
            raise

    async def _answer(self, *, company: str, person: str, role: str, actor: str, language: str, read: Read,
                      fresh: bool) -> Portrait:
        company, person = required(company, COMPANY_MISSING), required(person, PERSON_MISSING)
        await require_reader(self._parts.may_read, role, company, person, self.kind)
        actor = required(actor, ACTOR_MISSING)
        texts = self._texts(language)
        errand, ledger = _Errand(), _Ledger(Spend(actor))
        self._shelf.enter(company, person, errand)
        try:
            rows = await self._rows(errand, read, company, person)
            work = self._read(rows, company, person, language, texts)
            if not work.key:
                return work.blank
            return await self._serve(work, errand, ledger, fresh is True)
        except _Void:
            pass
        finally:
            self._shelf.leave(company, person, errand)
            errand.ended.set()
        raise PortraitRefused(FORGOTTEN, spend=ledger.told())

    def _texts(self, language: str) -> _Texts:
        texts: Any = None
        try:
            texts = self._texts_for(language)
        except Exception as exc:                  # noqa: BLE001 — a language with no texts is unknown
            gate_failed("texts", exc)
        if not isinstance(texts, (RelationTexts, ProfileTexts)):
            raise PortraitRefused(LANGUAGE_UNKNOWN)
        return texts                              # type: ignore[return-value]

    async def _rows(self, errand: _Errand, read: Read, company: str, person: str) -> Any:
        rows: Any = None
        refused: "Optional[PortraitRefused]" = None
        try:
            rows = await errand.wait(answer_of(read, company, person))
        except PortraitRefused as exc:
            refused = exc
        except _Void:
            raise
        except Exception as exc:                  # noqa: BLE001 — with no rows there is nothing to tell
            gate_failed("rows", exc)
        if refused is not None:
            raise refused
        if not isinstance(rows, (RelationRows, History)):
            raise PortraitRefused(ROWS_UNREADABLE)
        if (rows.company, rows.person) != (company, person):
            raise PortraitRefused(FOREIGN_ROWS)
        return rows

    def _read(self, rows: Any, company: str, person: str, language: str, texts: _Texts) -> _Work:
        """What the rows say, or a refusal: rows that cannot be read are not told by halves."""
        try:
            return self._work(rows, company, person, language, texts)
        except (AttributeError, TypeError, ValueError, LookupError, ArithmeticError) as exc:
            gate_failed("rows", exc)
        raise PortraitRefused(ROWS_UNREADABLE)

    def _work(self, rows: Any, company: str, person: str, language: str, texts: _Texts) -> _Work:
        raise NotImplementedError

    async def _generate(self, work: _Work, errand: _Errand, ledger: "_Ledger") -> Portrait:
        raise NotImplementedError

    def _shown(self, work: _Work, portrait: Portrait) -> Portrait:
        """A portrait that was written for an earlier request, as this reader may have it, or a refusal."""
        raise NotImplementedError

    def _kept(self, work: _Work, fresh: bool) -> "Optional[Portrait]":
        """What an earlier request left for this one, or ``None`` when a model has to be asked. A refusal that is
        remembered is raised, with its reason."""
        company, person, soon = work.blank.company, work.blank.person, self._parts.fresh_every_s
        kept = self._shelf.get(company, person, work.key)
        if kept is None or (fresh and kept.age >= soon):
            kept = self._shelf.get(company, person, (_REFUSED, *work.key))
            if kept is None or kept.age >= soon:
                return None
        if isinstance(kept.portrait, Refusal):
            raise PortraitRefused(kept.portrait.reason, kept.portrait.detail)
        flags = kept.portrait.flags + ((FRESH_THROTTLED,) if fresh else ())
        return self._shown(work, replace(kept.portrait, flags=flags, cached=True, spend=None))

    async def _serve(self, work: _Work, errand: _Errand, ledger: "_Ledger", fresh: bool) -> Portrait:
        while True:
            kept = self._kept(work, fresh)
            if kept is not None:
                return kept
            flight = self._flights.get((work.blank.company, work.blank.person, *work.key))
            if flight is None:
                return await self._lead(work, errand, ledger)
            await errand.wait(flight.landed.wait())
            if flight.portrait is not None:
                return self._shown(work, replace(copy.deepcopy(flight.portrait), cached=True, spend=None))
            if flight.refused is not None:        # the same failure, and not the same bill
                raise PortraitRefused(flight.refused.reason, flight.refused.detail)

    async def _lead(self, work: _Work, errand: _Errand, ledger: "_Ledger") -> Portrait:
        company, person = work.blank.company, work.blank.person
        flight, key = _Flight(), (company, person, *work.key)
        if self._parts.share_in_flight:
            self._flights[key] = flight
        try:
            portrait = await self._generate(work, errand, ledger)
            errand.check()
            if portrait.written_by == BY_MODEL:
                self._shelf.put(company, person, work.key, portrait)
            else:
                self._remember(work, portrait, ledger)
            flight.portrait = copy.deepcopy(portrait)
            return portrait
        except PortraitRefused as exc:
            errand.check()
            if exc.reason not in (QUOTA_REFUSED, QUOTA_UNREADABLE):
                flight.refused = exc              # a quota is of who asked: the next one has their own
                self._remember(work, Refusal(company, person, exc.reason, exc.detail), ledger)
            raise
        finally:
            if self._parts.share_in_flight:
                del self._flights[key]
            flight.landed.set()

    def _remember(self, work: _Work, instead: "Portrait | Refusal", ledger: "_Ledger") -> None:
        """What came instead of a portrait, for as long as another one may not be asked for. Only when a model was
        asked: what cost nothing is tried again."""
        if ledger.told() is not None and self._parts.fresh_every_s:
            self._shelf.put(work.blank.company, work.blank.person, (_REFUSED, *work.key), instead,
                            for_s=self._parts.fresh_every_s)

    # ── the model ────────────────────────────────────────────────────────────────────────

    async def _allowed(self, errand: _Errand, company: str, ledger: "_Ledger") -> "tuple[str, Any]":
        return await errand.wait(ask_quota(self._parts.quota, company, ledger.spent.actor, self.kind))

    async def _model(self, errand: _Errand, company: str, limits: Any) -> Any:
        """The company's model, or ``None`` when there is none to ask."""
        model: Any = None
        try:
            model = await errand.wait(answer_of(self._parts.model_for, company, limits))
        except _Void:
            raise
        except Exception as exc:                  # noqa: BLE001 — no model is one closed reason
            self._model_failed(exc)
        return model

    async def _ask(self, errand: _Errand, model: Any, work: _Work, ledger: "_Ledger") -> "Optional[str]":
        """The answer, already paid for, or ``None``. Whatever a model raises may quote the prompt it was sent,
        so its class is all that is kept of it."""
        name = str(getattr(model, "model", "") or "unknown")
        said: "list[Any]" = []

        async def came(answer: Any) -> None:
            try:
                text, tokens_in, tokens_out = answer
            except Exception as exc:              # noqa: BLE001 — an answer of another shape is none
                self._model_failed(exc)
                return
            asked, answered = whole_or_none(tokens_in), whole_or_none(tokens_out)
            usage = Usage(self.kind, work.blank.company, ledger.spent.actor, name, asked or 0, answered or 0,
                          measured=asked is not None and answered is not None)
            ledger.answered(usage, await report_usage(self._parts.on_usage, usage))
            said.append(text)
        ledger.calling(name)
        try:
            await errand.wait(answer_of(model.generate, work.system, work.prompt), came)
        except _Void:
            raise
        except Exception as exc:                  # noqa: BLE001 — every failure of a model is one reason
            self._model_failed(exc)
        if not said:
            return None
        return said[0] if isinstance(said[0], str) else ""

    def _model_failed(self, exc: BaseException) -> None:
        logger.warning("stage=portraits event=portrait_model_failed kind=%s error=%s", self.kind,
                       type(exc).__name__)

    def _answer_refused(self, reason: str, detail: str, attempt: int) -> None:
        """``attempt`` is 0 for a portrait that was written before, and is refused to one more reader."""
        logger.warning("stage=portraits event=portrait_answer_refused kind=%s reason=%s attempt=%d detail=%s",
                       self.kind, reason, attempt, detail or "-")


class _Ledger:
    """What one request has cost so far."""

    def __init__(self, spent: Spend) -> None:
        self.spent = spent

    def calling(self, model: str) -> None:
        self.spent = replace(self.spent, model=model, calls=self.spent.calls + 1)

    def answered(self, usage: Usage, recorded: bool) -> None:
        self.spent = replace(
            self.spent, answered=self.spent.answered + 1, tokens_in=self.spent.tokens_in + usage.tokens_in,
            tokens_out=self.spent.tokens_out + usage.tokens_out,
            measured=self.spent.measured and usage.measured, recorded=self.spent.recorded and recorded)

    def told(self) -> "Optional[Spend]":
        """What it cost, or ``None`` when no model was asked."""
        return self.spent if self.spent.calls else None


class RelationPortraits(_Desk[RelationTexts]):
    """One paragraph about who a person is related to (:mod:`~cogno_engram.portraits.relations`).

    There is always a paragraph when there are facts: a model that fails, or whose answer is refused, is
    replaced by :func:`~cogno_engram.portraits.relations.facts_paragraph`, and ``written_by`` says so. Neither
    holds personal data: ``find_pii`` is asked of every answer, and of every name that code writes."""

    kind = RELATIONS

    def __init__(self, parts: PortraitParts, *, texts_for: "Callable[[str], Optional[RelationTexts]]",
                 find_pii: FindPii, rules: RelationRules = RelationRules()) -> None:
        super().__init__(parts, texts_for, find_pii)
        self._rules = rules

    async def write(self, *, company: str, person: str, role: str, actor: str, language: str, read: Read,
                    fresh: bool = False) -> Portrait:
        """The portrait of ``person``, of ``company``, for somebody of ``role``.

        ``read(company, person)`` answers the :class:`RelationRows`. ``actor`` is who asks, and who pays. A kept
        portrait is served unless ``fresh`` is ``True``. Raises :class:`PortraitRefused`; a portrait that is
        ``False`` is of somebody the graph knows nothing about, and cost nothing."""
        return await self._write(company=company, person=person, role=role, actor=actor, language=language,
                                 read=read, fresh=fresh)

    def _work(self, rows: Any, company: str, person: str, language: str, texts: RelationTexts) -> _Work:
        rules = self._rules
        facts, dropped = relations.edge_facts(rows.groups, max_edges=rules.max_edges)
        safe, why = guarded(self._parts.guard, [
            (rows.label, IN_SENTENCE), (rows.label, IN_FACT),
            *((text, IN_FACT) for fact in facts for text in (fact.other, fact.self_label))])
        plain, name, label, shown = facts, " ".join(rows.label.split()), rows.label, ""
        if not why:
            shown, label, *names = safe
            told = [(fact, other, own) for fact, other, own in zip(facts, names[::2], names[1::2]) if other.strip()]
            dropped += len(facts) - len(told)
            facts = [replace(fact, other=other, self_label=own) for fact, other, own in told]
            # a name the guard took away is told to nobody; the others are told to a reader as they are
            plain = [replace(fact, self_label=fact.self_label if own.strip() else "") for fact, _, own in told]
            name = name if shown.strip() else ""
        digest = relations.facts_digest(plain)
        total = whole_or_none(rows.total)
        blank = Portrait(
            kind=RELATIONS, company=company, person=person, written_by=BY_NOBODY, language=language,
            at=self._parts.now(), withheld=(f"facts:{why}",) if why else (), digest=digest,
            counts={"edges": len(facts), "dropped": dropped, "groups": len({fact.relation for fact in facts}),
                    "total": len(facts) + dropped if total is None else total})
        if not facts:
            return _Work(replace(blank, withheld=()), ())
        system = prompt = ""
        if not why:
            data = relations.prompt_data(facts, label, texts.words, low_confidence=rules.low_confidence)
            system, prompt = texts.prompt.render(
                texts.language, contact=shown, data=json.dumps(data, ensure_ascii=False, indent=1))
        # how many are missing too: another reader may be told these facts and be allowed to read more of them
        key = (RELATIONS, rules, language, digest, digest_of(rows.label, label), digest_of(system, prompt),
               dropped, blank.counts["total"])
        return _Work(blank, key, texts, system, prompt, facts=facts, label=label, plain=plain, name=name,
                     dropped=dropped)

    async def _generate(self, work: _Work, errand: _Errand, ledger: _Ledger) -> Portrait:
        blank, rules, texts = work.blank, self._rules, work.texts
        refused: "list[str]" = []
        if not blank.withheld:
            vocab = relations.vocabulary(work.facts, work.label, texts.words)
            model: Any = None
            for attempt in range(1, rules.attempts + 1):
                why, quota = await self._allowed(errand, blank.company, ledger)
                if why and attempt > 1:
                    break                         # it ended between the two calls
                if why:
                    raise PortraitRefused(why, note=quota.note)
                if attempt == 1:
                    model = await self._model(errand, blank.company, quota.limits)
                answer = await self._ask(errand, model, work, ledger) if model is not None else None
                if answer is None:
                    refused.append(MODEL_FAILED)
                    break                         # one that is down is not waited for twice
                said = relations.read_paragraph(answer, vocab, texts.words, self._find_pii,
                                                max_chars=rules.max_chars, cut_long_text=rules.cut_long_text)
                if not said.reason:
                    return replace(blank, written_by=BY_MODEL, paragraph=said.text, flags=said.flags,
                                   refused=tuple(refused), model=ledger.spent.model, spend=ledger.told())
                self._answer_refused(said.reason, said.detail, attempt)
                refused.append(said.reason)
                if said.reason == PII_UNREADABLE:
                    break                         # nobody could check the next one either
        return replace(
            blank, written_by=BY_CODE, language=texts.wording.language, refused=tuple(refused),
            paragraph=self._by_code(work), spend=ledger.told())

    def _shown(self, work: _Work, portrait: Portrait) -> Portrait:
        """There is always a paragraph: when the check of whoever hands it out finds personal data in the one a
        model wrote, or fails, this reader is given the one of code. The names in that one are checked again too."""
        if portrait.written_by == BY_MODEL:
            why = relations.personal_refusal(portrait.paragraph, self._find_pii)
            if not why:
                return portrait
            self._answer_refused(why, "pii=1" if why == FLAGGED else "", 0)
            portrait = replace(portrait, written_by=BY_CODE, language=work.texts.wording.language, model="",
                               flags=tuple(flag for flag in portrait.flags if flag == FRESH_THROTTLED),
                               refused=(*portrait.refused, why))
        return replace(portrait, paragraph=self._by_code(work))

    def _by_code(self, work: _Work) -> str:
        """The paragraph written by code. A name with personal data in it, or that nobody could check, is told to
        nobody, and its fact is one of the missing."""
        told: "set[str]" = {""}
        for name in dict.fromkeys(" ".join(name.split()) for name in (
                work.name, *(name for fact in work.plain for name in (fact.other, fact.self_label)))):
            personal = personal_data(name, self._find_pii) if name else False
            if personal is None:
                break                             # nor could it check the names after this one
            if not personal:
                told.add(name)

        def said(name: str) -> str:
            return name if " ".join(name.split()) in told else ""
        facts = [replace(fact, self_label=said(fact.self_label)) for fact in work.plain if said(fact.other)]
        return relations.facts_paragraph(
            facts, said(work.name), work.texts.wording, low_confidence=self._rules.low_confidence,
            max_chars=self._rules.max_chars, dropped=work.dropped + len(work.plain) - len(facts))


class ProfilePortraits(_Desk[ProfileTexts]):
    """How a person communicates (:mod:`~cogno_engram.portraits.profile`). An answer that is not a whole profile
    is refused, and nothing takes its place."""

    kind = PROFILE

    def __init__(self, parts: PortraitParts, *, texts_for: "Callable[[str], Optional[ProfileTexts]]",
                 scope_of: ScopeOf, labels: SignalLabels, rules: ProfileRules, find_pii: FindPii) -> None:
        super().__init__(parts, texts_for, find_pii)
        self._scope_of, self._labels, self._rules = scope_of, labels, rules

    async def write(self, *, company: str, person: str, role: str, actor: str, language: str, read: Read,
                    fresh: bool = False) -> Portrait:
        """The portrait of ``person``, of ``company``, for somebody of ``role``.

        ``read(company, person)`` answers the :class:`History`; each row of it says its ``scope``, and one of
        another scope refuses all of them. ``actor`` is who asks, and who pays. A kept portrait is served unless
        ``fresh`` is ``True``. Raises :class:`PortraitRefused`; a portrait that is ``False`` is of somebody who
        never spoke, and cost nothing."""
        return await self._write(company=company, person=person, role=role, actor=actor, language=language,
                                 read=read, fresh=fresh)

    def _work(self, rows: Any, company: str, person: str, language: str, texts: ProfileTexts) -> _Work:
        rules = self._rules
        scope = scope_for(self._scope_of, company, person)
        if any(getattr(row, "scope", None) != scope for row in (*rows.turns, *rows.recaps)):
            raise PortraitRefused(FOREIGN_ROWS)
        told = [recap for recap in rows.recaps if str(getattr(recap, "summary", "") or "").strip()][:rules.recaps]
        safe, why = guarded(self._parts.guard, [
            (relations.cut_at_a_word(str(recap.summary).strip(), rules.recap_chars), IN_RECAP) for recap in told]
        ) if told else ([], "")
        recaps = [_Recap(getattr(recap, "started_at", None), getattr(recap, "ended_at", None), text)
                  for recap, text in zip(told, safe)]
        signals = profile.aggregate(rows.turns, labels=self._labels, rules=rules, recaps=recaps,
                                    baseline=rows.baseline)
        withheld = ((f"recaps:{why}",) if why else ()) + (("turns:cut",) if rows.cut else ())
        blank = Portrait(
            kind=PROFILE, company=company, person=person, written_by=BY_NOBODY, language=language,
            at=self._parts.now(), signals=signals, withheld=withheld,
            counts={"turns": signals.turns, "sessions": len(signals.sessions)})
        if not signals.turns:
            return _Work(blank, ())
        system, prompt = texts.prompt.render(texts.language, turns=signals.turns, data=signals.data())
        # the signals too: a portrait hands them out, and they hold the hours that the prompt does not say
        read = digest_of(system, prompt, json.dumps(signals.to_dict(), ensure_ascii=False))
        return _Work(blank, (PROFILE, rules, language, read, profile.newest_turn(rows.turns),
                             whole_or_none(rows.asked), withheld), texts, system, prompt)

    def _shown(self, work: _Work, portrait: Portrait) -> Portrait:
        said = profile.still_shown(portrait.sections, portrait.flags, self._rules, self._find_pii)
        if said.reason:
            self._answer_refused(said.reason, said.detail, 0)
            raise PortraitRefused(said.reason, said.detail)
        return replace(portrait, flags=said.flags)

    async def _generate(self, work: _Work, errand: _Errand, ledger: _Ledger) -> Portrait:
        why, quota = await self._allowed(errand, work.blank.company, ledger)
        if why:
            raise PortraitRefused(why, note=quota.note)
        model = await self._model(errand, work.blank.company, quota.limits)
        answer = await self._ask(errand, model, work, ledger) if model is not None else None
        if answer is None:
            raise PortraitRefused(MODEL_FAILED, spend=ledger.told())
        said = profile.read_profile(answer, work.blank.signals, self._rules, self._find_pii)
        if said.reason:
            self._answer_refused(said.reason, said.detail, 1)
            raise PortraitRefused(said.reason, said.detail, spend=ledger.told())
        return replace(work.blank, written_by=BY_MODEL, sections=said.texts, flags=said.flags,
                       model=ledger.spent.model, spend=ledger.told())


@dataclass(frozen=True)
class _Recap:
    started_at: Any
    ended_at: Any
    summary: str = field(repr=False)
