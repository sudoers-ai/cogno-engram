"""cogno_engram.portraits: what a model writes ABOUT a person, from what is already stored of them.

Two portraits. The RELATIONS are one paragraph about who the person is related to, from the knowledge graph
(:mod:`.relations`). The PROFILE is how they communicate, from the signals noted on their turns
(:mod:`.profile`). :mod:`.service` takes a request from the question to the answer, :mod:`.shelf` keeps an
answer for a while, :mod:`.history` reads the rows of a profile, and :mod:`.forgetting` takes every portrait
of a person out.

This is the most personal thing a company can keep of somebody, so one rule holds everywhere: what is missing
or cannot be read is a NO. Company and person are arguments of every read and write. A role nobody vouches for
reads nothing, a quota that does not answer runs no model, a text with no guard goes to no prompt, and an answer
that is not a whole portrait is nothing at all. Nothing here writes a portrait to a database or a log.

The caller brings the model, the prompts, the words of each language, the lists and the ledger. ``docs/PORTRAITS.md``
is the contract."""

from cogno_engram.portraits._common import (
    ANSWER_REFUSALS,
    BY_CODE,
    BY_MODEL,
    BY_NOBODY,
    IN_FACT,
    IN_RECAP,
    IN_SENTENCE,
    PROFILE,
    REFUSALS,
    RELATIONS,
    Guard,
    MayRead,
    OnUsage,
    Portrait,
    PortraitRefused,
    Prompt,
    Quota,
    QuotaAnswer,
    Read,
    Spend,
    Usage,
    any_role,
    as_written,
    no_quota,
    only_roles,
    unmetered,
)
from cogno_engram.portraits.forgetting import Forgotten, PortraitHolder, forget_person
from cogno_engram.portraits.history import ScopeOf, stored_history
from cogno_engram.portraits.profile import (
    FindPii,
    History,
    ProfileRules,
    ProfileTexts,
    SignalLabels,
    Signals,
)
from cogno_engram.portraits.relations import (
    FactsWording,
    RelationRows,
    RelationRules,
    RelationTexts,
    RelationWords,
)
from cogno_engram.portraits.service import ModelFor, PortraitParts, ProfilePortraits, RelationPortraits
from cogno_engram.portraits.shelf import PortraitShelf

__all__ = [
    "ANSWER_REFUSALS", "BY_CODE", "BY_MODEL", "BY_NOBODY", "IN_FACT", "IN_RECAP", "IN_SENTENCE", "PROFILE",
    "REFUSALS", "RELATIONS",
    "FactsWording", "FindPii", "Forgotten", "Guard", "History", "MayRead", "ModelFor", "OnUsage", "Portrait",
    "PortraitHolder", "PortraitParts", "PortraitRefused", "PortraitShelf", "ProfilePortraits", "ProfileRules",
    "ProfileTexts", "Prompt", "Quota", "QuotaAnswer", "Read", "RelationPortraits", "RelationRows",
    "RelationRules", "RelationTexts", "RelationWords", "ScopeOf", "SignalLabels", "Signals", "Spend", "Usage",
    "any_role", "as_written", "forget_person", "no_quota", "only_roles", "stored_history", "unmetered",
]
