"""cogno_engram.graph_durability — which extracted edges are worth keeping, and which labels are not
things. Pure.

A knowledge graph is for who is who, not for what is true this afternoon. An extraction by a model
writes both: beside ``WORKS_AT`` it emits ``HAS_APPOINTMENT``, ``BLOCKED_DATE`` or the status of an
invoice, and read back a week later a stale one is a false statement with the graph's authority.
This module is the filter, in two parts:

* **The CORE, always on:** the signals that hold in any domain — an end that is a date or an hour,
  an end that is a bare generic word, and a relation that names a state
  (``STATUS|PENDING|CONFIRM|CANCEL|REMIND``).
* **One veto per DOMAIN, the caller's:** what is perishable in a calendar (a booking) is not what is
  perishable in a ledger (a payment). Each is a function ``(source, target, relation) -> bool``, and
  the caller hands over the registry of them.

:func:`make_edge_filter` composes ``core ∪ the vetoes of the active modules`` into one
``edge_filter(source, target, relation) -> bool`` (True = keep it), the shape
``hypnos.periodic_consolidate`` takes. Use the vetoes of the conversation's own modules where an
edge is WRITTEN. Where one is READ the module may not be known yet, and the union of all of them is
the defensive choice.

**A value is not an entity.** :func:`is_non_entity` asks a narrower question, of the WHOLE label: is
this an amount, a date, an hour, a relative day, a duration or a bare generic word? It is a rule for
the WRITE side only (:func:`make_ingestion_edge_filter`): a word added to it must not hide an edge
that is already stored from whoever reads the graph.

The word lists are LANGUAGE data, in English and in Portuguese, the two languages an extraction
reads here: the conversation and its English rewrite. They are matched against folded text (lower
case, no accents), so they are written that way.
"""

from __future__ import annotations

import re
from typing import Callable, Mapping, Sequence

from cogno_engram.textfold import fold

__all__ = [
    "EdgeVeto", "EdgeFilter", "make_edge_filter", "make_ingestion_edge_filter",
    "is_core_perishable", "is_event_relation", "is_non_entity", "is_value_label",
    "DATETIME_RE", "MONTH_PATTERN", "WEEKDAY_PATTERN",
]

EdgeVeto = Callable[[str, str, str], bool]     #: (source, target, relation) -> is it perishable
EdgeFilter = Callable[[str, str, str], bool]   #: (source, target, relation) -> is it kept

# ── the core: signals that hold in any domain ────────────────────────────────────────────
# State verbs: an appointment, an invoice and a task can all be pending or cancelled.
_CORE_PERISHABLE_REL = re.compile(r"STATUS|PENDING|CONFIRM|CANCEL|REMIND", re.IGNORECASE)
#: A date or an hour anywhere in a text: dd/mm, ISO, hh:mm, "16h", or a month by its name. An end
#: that holds one is live state, not a lasting entity.
DATETIME_RE = re.compile(
    r"\b\d{1,2}[/.\-]\d{1,2}(?:[/.\-]\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?h\b|"
    r"\b(?:janeiro|fevereiro|mar[çc]o|abril|maio|junho|julho|agosto|setembro|outubro|"
    r"novembro|dezembro|january|february|march|april|june|july|august|september|october|"
    r"november|december)\b", re.IGNORECASE)
# Words that name a bare concept, not somebody or something worth a relation.
_GENERIC_NODE = frozenset({
    "user", "usuario", "help", "ajuda", "week", "semana", "schedule", "agenda", "appointment",
    "appointments", "agendamento", "agendamentos", "consulta", "consultas", "cancellation",
    "cancelamento", "time", "tempo", "time scheduling", "time booking", "booking", "horario",
    "horarios", "pending status", "pending appointments", "pending", "status", "reminder",
})

# Generic words refused at WRITE time only. Kept apart from ``_GENERIC_NODE`` on purpose: that set
# is also what a READ filters by, so a word added there hides edges that are already stored.
_GENERIC_NODE_WRITE_ONLY = frozenset({
    "cliente", "clientes", "client", "clients", "customer", "customers",
    "reuniao", "reunioes", "meeting", "meetings",
    "compromisso", "compromissos", "lembrete", "lembretes", "reminders",
    "mensagem", "mensagens", "message", "messages",
    "data", "datas", "date", "dates", "dia", "dias", "day", "days",
    "hora", "horas", "hour", "hours", "valor", "valores", "preco", "precos", "price", "prices",
    # what a conversation is made of, not who or what it is about
    "problem", "problems", "problema", "problemas", "issue", "issues",
    "question", "questions", "pergunta", "perguntas", "duvida", "duvidas",
    "answer", "answers", "resposta", "respostas", "request", "requests",
    "solicitacao", "solicitacoes", "information", "info", "informacao", "informacoes",
    "detail", "details", "detalhe", "detalhes", "thing", "things", "coisa", "coisas",
    "subject", "subjects", "topic", "topics", "assunto", "assuntos",
    "option", "options", "opcao", "opcoes", "example", "examples", "exemplo", "exemplos",
    "situation", "situations", "situacao", "situacoes", "conversation", "conversations",
    "conversa", "conversas", "person", "people", "pessoa", "pessoas",
    "contact", "contacts", "contato", "contatos", "name", "names", "nome", "nomes",
    "number", "numbers", "numero", "numeros", "users", "usuarios",
})

# ── a label that IS a value ───────────────────────────────────────────────────────────────
# Every alternative is matched with ``fullmatch`` against the FOLDED label (lower case, no accents,
# single spaces), so a name that only CONTAINS a date or an hour («Bakery 24 Hours») never matches.
# A bare number, a phone, an e-mail and a link are deliberately NOT here.
_NUM = r"\d+(?:[.,]\d+)*"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH_NUM = r"(?:0?[1-9]|1[0-2])"
#: A month by its name, as a regular expression over folded text.
MONTH_PATTERN = (r"(?:janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|"
                 r"dezembro|january|february|march|april|may|june|july|august|september|october|"
                 r"november|december)")
#: A day of the week by its name, as a regular expression over folded text.
WEEKDAY_PATTERN = (r"(?:(?:segunda|terca|quarta|quinta|sexta)(?:[- ]feira)?|sabado|domingo|"
                   r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)")
_UNIT = (r"(?:h|hs|hrs?|horas?|hours?|min|mins|minutos?|minutes?|seg|segundos?|seconds?|"
         r"dias?|days?|semanas?|weeks?|mes|meses|months?|anos?|years?)")
_VALUE_LABEL_RE = re.compile("|".join((
    # money
    rf"(?:r\$|us\$|u\$|\$|€|£|brl|usd|eur) ?{_NUM}(?: ?(?:k|mil|thousand|milhao|milhoes|million))?",
    rf"{_NUM}(?: (?:mil|thousand|milhao de|milhoes de|million))? ?"
    r"(?:reais|real|centavos?|dolar(?:es)?|dollars?|cents?|euros?|brl|usd|eur)",
    # date: dd/mm, dd/mm/yyyy (also with "-" and "."), ISO, "14 de dezembro (de 2026)", "dia 14"
    rf"(?:dia )?{_DAY}/{_MONTH_NUM}(?:/(?:\d{{4}}|\d{{2}}))?",
    rf"{_DAY}([.-]){_MONTH_NUM}\1\d{{4}}",
    rf"\d{{4}}-{_MONTH_NUM}-{_DAY}",
    rf"(?:dia )?(?:{_DAY}|1o)(?: de)? {MONTH_PATTERN}(?:(?: de|,)? \d{{4}})?",
    rf"{MONTH_PATTERN} {_DAY}(?:st|nd|rd|th)?(?:,? \d{{4}})?",
    rf"dia {_DAY}",
    # hour
    r"(?:as )?(?:[01]?\d|2[0-4]) ?h(?: ?[0-5]\d)?(?: ?min)?",
    r"(?:as )?(?:[01]?\d|2[0-4]):[0-5]\d(?::[0-5]\d)?(?: ?(?:h|hs|am|pm))?",
    r"(?:1[0-2]|0?[1-9]) ?(?:am|pm)",
    # relative day
    r"(?:hoje|amanha|ontem)(?: (?:cedo|de manha|a tarde|a noite))?",
    r"depois de amanha|anteontem|antes de ontem",
    r"today|tonight|tomorrow|yesterday|(?:the )?day (?:after tomorrow|before yesterday)",
    rf"(?:(?:proxim[ao]|ess[ae]|est[ae]|next|this|last) )?{WEEKDAY_PATTERN}(?: (?:que vem|passad[ao]))?",
    r"(?:proxim[ao]|ess[ae]|est[ae]) (?:semana|mes|ano)|(?:semana|mes|ano) que vem",
    r"(?:next|this|last) (?:week|month|year)",
    # duration
    rf"{_NUM} ?{_UNIT}(?:(?: e | and | )?{_NUM} ?{_UNIT})?",
    r"meia hora|half an hour",
)))


def _norm_label(label: str) -> str:
    """Folded, with the whitespace collapsed. ``str()`` first: a label is not always a string, and
    the fold takes only strings."""
    return fold(str(label), collapse_whitespace=True)


def is_core_perishable(source: str, target: str, relation: str) -> bool:
    """The veto that holds in any domain: a relation that names a state, an end with a date or an
    hour in it, or an end that is a bare generic word."""
    if _CORE_PERISHABLE_REL.search(relation or ""):
        return True
    if DATETIME_RE.search(target or "") or DATETIME_RE.search(source or ""):
        return True
    if _norm_label(source) in _GENERIC_NODE or _norm_label(target) in _GENERIC_NODE:
        return True
    return False


#: A relation that says two ends TALKED, not what one is to the other. It is matched at the start of a
#: word of the relation's name, so ``HAS_TASK`` is not ``ASK``.
_EVENT_REL = re.compile(
    r"(?:^|_)(?:MENTION|NOTIF|TRANSFER|CONTACTED|SPEAK|SPOKE|TALK|CONVERS|ASK|ANSWER|RESPOND|REPL(?:Y|IE)|"
    r"REFERENC|INTERACT|SEND|SENT|MESSAGE|REQUEST|INFORM|TELL|TOLD|SAY|SAID|SHARED|GREET|"
    r"COMMUNICAT|DISCUSS|INVIT|FORWARD|QUESTION|THANK|INQUIR|"
    r"AVISOU|MENCION|PERGUNT|RESPONDEU|FALOU|ENVIOU|PEDIU|CONVERSOU|ENCAMINH|TRANSFERIU)")


def is_event_relation(relation: str) -> bool:
    """Does ``relation`` name something that happened in a conversation (told, mentioned,
    transferred) and not a fact about the two ends? It is for ORDERING what is read
    (:func:`cogno_engram.graph_cited.in_reading_order`), not a reason to drop an edge."""
    name = re.sub(r"[^A-Z0-9]+", "_", fold(str(relation or "")).upper())
    return _EVENT_REL.search(name) is not None


def is_value_label(label: str) -> bool:
    """Is the WHOLE ``label`` an amount, a date, an hour, a relative day or a duration? The value half
    of :func:`is_non_entity`, without its generic words: the half precise enough to clean up nodes
    that are already stored."""
    return _VALUE_LABEL_RE.fullmatch(_norm_label(label)) is not None


def is_non_entity(label: str) -> bool:
    """Is the WHOLE ``label`` a value or a bare generic word, not a thing worth a node?

    For the WRITE side only (see the module docstring). It reads the text and nothing else, so it
    cannot tell a person called «Domingo» from the day (Sunday, in Portuguese): a caller that KNOWS
    the label names a person must not ask."""
    norm = _norm_label(label)
    return (norm in _GENERIC_NODE or norm in _GENERIC_NODE_WRITE_ONLY
            or is_value_label(label))


def make_edge_filter(modules: "Sequence[str]", registry: "Mapping[str, EdgeVeto]") -> EdgeFilter:
    """Compose ``core ∪ the vetoes of modules`` into ``edge_filter(source, target, relation)``: True
    when neither the core nor any active veto calls the edge perishable.

    ``registry`` maps a module's name to its veto, and it is required: a filter composed without the
    vetoes looks exactly like one that found nothing to refuse. A module with no entry has nothing
    perishable of its own and adds nothing. No modules at all is the core alone."""
    vetoes = [registry[m] for m in modules if m in registry]

    def _keep(source: str, target: str, relation: str) -> bool:
        if is_core_perishable(source, target, relation):
            return False
        return not any(v(source, target, relation) for v in vetoes)

    return _keep


def make_ingestion_edge_filter(modules: "Sequence[str]",
                               registry: "Mapping[str, EdgeVeto]") -> EdgeFilter:
    """:func:`make_edge_filter` for the WRITE side: the same composite, and neither end may be a
    non-entity (:func:`is_non_entity`). Never use it to READ: an edge stored before a word was
    added to the rule must keep rendering as it did."""
    keep = make_edge_filter(modules, registry)

    def _keep(source: str, target: str, relation: str) -> bool:
        return (not is_non_entity(source) and not is_non_entity(target)
                and keep(source, target, relation))

    return _keep
