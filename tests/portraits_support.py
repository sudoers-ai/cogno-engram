"""What the tests of ``portraits`` share: invented texts, tables and people, and a model that says what it is told."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from cogno_engram import portraits as p
from cogno_engram.types import Session, TurnTrace

NOW = datetime(2031, 5, 5, 12, 0, tzinfo=timezone.utc)
COMPANY, PERSON, ACTOR, ROLE = "acme", "p-17", "kim", "MANAGER"
LABEL = "Lena Quill"

WORDS = p.RelationWords(
    phrases={
        "WORKS_AT": ("works at", "is employed by"),
        "TEACHES": ("teaches", "gives lessons to"),
        "SPOUSE_OF": ("is the spouse of", "is married to"),
        "MARRIED_TO": ("is the wife or husband of",),
        "KNOWS": ("knows",),
        "TIED_TO": ("is tied to", "are linked"),
    },
    pair="{one} and {other} are linked", contact="the person", loose=("are linked", "is tied to"),
    same={"MARRIED_TO": "SPOUSE_OF"}, openers=("the", "she", "also", "may", "in"), names_too=("may", "works"),
    articles=("the",), particles=("de", "of"))
WORDING = p.FactsWording(
    language="en",
    phrases={"WORKS_AT": "works at", "TEACHES": "teaches", "SPOUSE_OF": "is the spouse of", "KNOWS": "knows"},
    contact="the person", link="is linked to", joined=" and ", uncertain="Not certain: ",
    one_more="And one more.", more="And {n} more.")
RELATIONS_PROMPT = p.Prompt(
    system="Tell {language} readers, in lower case, what the facts say. Braces stay: {{}}.",
    user="Facts about «{contact}»:\n{data}\nWrite.")
PROFILE_PROMPT = p.Prompt(system="Describe in {language}. Answer {{\"observed\": …}}.",
                          user="From {turns} turns:\n{data}\nWrite.")
RELATION_TEXTS = {"en": p.RelationTexts(RELATIONS_PROMPT, "plain English", WORDS, WORDING)}
PROFILE_TEXTS = {"en": p.ProfileTexts(PROFILE_PROMPT, "plain English")}

LABELS = p.SignalLabels(
    valence={"GLAD": 1.0, "CALM": 0.0, "UPSET": -0.8, "ANGRY": -1.0}, negative=frozenset({"UPSET", "ANGRY"}),
    positive=frozenset({"GLAD"}), registers=frozenset({"FORMAL", "CASUAL"}), intents=frozenset({"ASK", "BUY"}),
    temporal=frozenset({"NOW"}), speech_acts=frozenset({"ORDER"}), modalities=frozenset({"SURE"}),
    goals=frozenset({"COMPLETED", "ABANDONED", "OPEN"}), pii_levels=frozenset({"LOW", "HIGH", "CRITICAL"}),
    adjustments=("TONE:", "VOICE:"), baseline_turns=4)
SECTIONS = ("observed", "approach", "limits")
RULES = p.ProfileRules(sections=SECTIONS, clinical_stems=("anxi", "manic", "diagnos"), not_clinical=("manicure",),
                       unscanned=frozenset({"limits"}), recaps=2, streak=2)


def scope_of(company: str, person: str) -> str:
    return f"{company}/{person}"


def bracketed(text: str, place: str) -> str:
    """A guard whose work can be seen: nothing a person wrote is in a prompt without its brackets."""
    return f"[{place}:{text}]"


def no_pii(text: str) -> bool:
    """The personal data of these tests is where somebody lives."""
    return " lane" in text


#: What a page or a mail program makes live, or shows as if it were written the plain way.
LIVE = {
    "an address": "write to lena@example.com", "a handle": "she is @lena", "a wide @": "write to lena\uff20example.com",
    "a link": "see http://example.com/a", "a link in capitals": "see HTTP://EXAMPLE.COM", "one slash": "see http:/example.com",
    "no scheme": "see //example.com/a", "a host alone": "see //shop", "www": "see www.example.com", "wide www": "see \uff57\uff57\uff57\uff0eexample.com",
    "a domain and a path": "see example.com/pay", "a short link": "see ex.test/a1", "a link of markdown": "see [her page](example.com)",
    "markdown that runs": "see [her page](javascript:alert(1))", "a picture of markdown": "see ![x](//example.com/p.png)",
    "a link with nothing in it": "see http:\u200b/\u200b/example.com", "a wide link": "see http\uff1a\uff0f\uff0fexample.com",
    "a tag": "she is <b>kind</b>", "half a tag": "a < b", "a wide tag": "she is \uff1cb\uff1ekind", "a tag by its name": "&lt;b>kind",
    "a tag by its number": "&#60;b>kind", "a tag by its other number": "&#x3C;b>kind", "a tag as JSON has it": "\\u003cb>kind",
    "an @ by its number": "write to lena&#64;example.com"}
#: What is nobody's link.
NOT_LIVE = ("and/or so", "on 5/7", "24 / 7", "a & b", "r&d; and more", "(so) [it seems] (to her)", "at 9:30", "1.5/2 of it")


class Model:
    """The model of a test. It says each of ``script`` in turn: a text, a whole answer, or what it raises."""

    model = "stub:one"

    def __init__(self, *script: object, then: "object | None" = None) -> None:
        self.script, self.then, self.seen = list(script), then, []

    async def generate(self, system: str, prompt: str) -> object:
        self.seen.append((system, prompt))
        said = self.script.pop(0) if self.script else self.then
        if isinstance(said, BaseException):
            raise said
        return (said, 100, 20) if isinstance(said, str) else said


class Desk:
    """One engine with everything it was asked for written down."""

    def __init__(self, *script: object, kind: str = p.RELATIONS, **over: object) -> None:
        self.model, self.used, self.asked, self.quota = Model(*script), [], [], []
        self.clock = [0.0]
        shelf = over.pop("shelf", None)              # an empty one is false, and is still the one to use
        self.shelf = p.PortraitShelf(ttl_s=600, clock=lambda: self.clock[0]) if shelf is None else shelf
        rules, find_pii = over.pop("rules", None), over.pop("find_pii", no_pii)
        given = dict(may_read=p.only_roles(ROLE), quota=self._quota, guard=p.as_written, model_for=self._model_for,
                     on_usage=self.used.append, shelf=self.shelf, now=lambda: NOW)
        parts = p.PortraitParts(**{**given, **over})
        if kind == p.RELATIONS:
            self.engine = p.RelationPortraits(parts, texts_for=RELATION_TEXTS.get, rules=rules or p.RelationRules(),
                                              find_pii=find_pii)
        else:
            self.engine = p.ProfilePortraits(parts, texts_for=PROFILE_TEXTS.get, scope_of=scope_of, labels=LABELS,
                                             rules=rules or RULES, find_pii=find_pii)

    def _quota(self, company: str, actor: str, kind: str) -> p.QuotaAnswer:
        self.quota.append((company, actor, kind))
        return p.QuotaAnswer(True, limits={"plan": "small"})

    async def _model_for(self, company: str, limits: object) -> Model:
        self.asked.append((company, limits))
        return self.model

    async def write(self, read: object, **over: object) -> p.Portrait:
        asked = dict(company=COMPANY, person=PERSON, role=ROLE, actor=ACTOR, language="en", read=read)
        return await self.engine.write(**{**asked, **over})


def edge(other: str, *, sense: str = "out", sure: float = 0.9, kind: str = "PERSON", own: str = "",
         mine: "bool | None" = True) -> "dict[str, object]":
    return {"other": other, "other_type": kind, "confidence": sure, "direction": sense, "self": own,
            "self_is_contact": mine}


def group(relation: str, *edges: "dict[str, object]") -> "dict[str, object]":
    return {"relation": relation, "edges": list(edges)}


GROUPS = (group("WORKS_AT", edge("Zarpa Works", kind="ORG")), group("TEACHES", edge("Oto Prado", sense="in")))


def relations_of(*groups: "dict[str, object]", label: str = LABEL, total: "int | None" = None):
    """A ``read`` that answers these groups for whoever is asked."""
    async def read(company: str, person: str) -> p.RelationRows:
        return p.RelationRows(company, person, label, groups or GROUPS, total)
    return read


def turn(n: int, *, at: "datetime | None" = None, scope: str = "acme/p-17", session: str = "s1", ner: object = None,
         goal: object = None, voice: object = None) -> TurnTrace:
    noted = {"sentiment": "CALM", "parole": "FORMAL", "intent": "ASK"} if ner is None else ner
    return TurnTrace(session, scope, n, {"ner": noted, "id": goal or {}, "superego": voice or {}},
                     at or datetime(2031, 5, 1, 9, 0, tzinfo=timezone.utc) + timedelta(minutes=n))


def recap(text: str, *, scope: str = "acme/p-17", day: int = 2) -> Session:
    start = datetime(2031, 5, day, 9, 30, tzinfo=timezone.utc)
    return Session(f"r{day}", scope, start, start + timedelta(hours=1), text)


def history_of(*turns: TurnTrace, recaps: "tuple[Session, ...]" = (), baseline: object = None, asked: int = 50):
    async def read(company: str, person: str) -> p.History:
        return p.History(company, person, turns or (turn(1), turn(2)), recaps, asked, baseline)
    return read


def sections(**over: object) -> "dict[str, object]":
    return {"observed": "writes in a formal way.", "approach": "be brief.", "limits": "it is a small sample.",
            **over}


def profile_answer(**over: object) -> str:
    return json.dumps(sections(**over), ensure_ascii=False)


PARAGRAPH = "Lena Quill works at Zarpa Works, and Oto Prado teaches Lena Quill."
