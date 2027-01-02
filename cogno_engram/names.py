"""cogno_engram.names — how a NAME becomes a stable id, and when a name is only CLOSE. Pure.

A store, a directory and a list of rooms are all asked for by name, and the usual rules for it are
several and disagree: one compares the folded strings, another accepts a name whose words are a
SUBSET of the label's. The subset is the dangerous one: «Ana» is a subset of «Ana Beatriz Prado»,
so a first name reaches a stranger's record. This module is one rule for each question, and it
reads no store: the caller hands over the candidates.

**Which one was named** — :func:`resolve`:

1. A STABLE id is the authority. When the query is itself a candidate's id, that candidate wins; a
   name never overrides an id.
2. A name is matched only after that, and by token-SET EQUALITY, never a proper subset. One
   matching label is :class:`Resolved`; several are :class:`Ambiguous`, and the caller ASKS; none is
   :data:`NOT_FOUND`.

**Which ones are close** — :func:`close_matches`, and :func:`resolve_close` for a name somebody
typed. A close name is never an identity. Reading two spellings as one entity in silence is what
sends a message to the wrong person, so proximity PROPOSES a real label and a person confirms it:
nothing here returns a :class:`Resolved` from proximity.

**Is it the one the person typed** — :func:`resolve_said`, for a name that a MODEL wrote: it is looked
up as above and then read beside the message. A model that drops the last word of a name may still
name an entry, the wrong one, and only what was typed shows it.

**What separates the WORDS of a name** — :func:`name_tokens`: a hyphen, a dash or a dot typed where
a space belongs separates words («north-sales» is «North Sales»), an e-mail address is never split,
the apostrophe is kept. Not everybody reads it: a lookup of a PERSON also reads ids beside names,
and an id is never cut into pieces, so :func:`resolve` applies it only to the kinds in
:data:`PUNCTUATION_SPLIT_KINDS`.

**All of it at once, for a caller with one question** — :func:`search_name`: who is this, out of
these entries? It answers «sure», «ask» or «none» by the caller's :class:`Policy`, whose default is
the strictest, and a look-alike can only ever be an :class:`Option` to ask about.

**Which of these names did a text write** — :func:`names_written_in`, :func:`written_span`,
:func:`single_written` and :func:`said_spelling`. And what the sentence does with each of them, asks
for it or leaves it out: :func:`asked_and_left_out`.

Every comparison goes through one fold, :func:`cogno_engram.textfold.fold` (compatibility letters,
accents and case removed, whitespace collapsed), so «João» and «Joao» are one name by the rule every
other lexicon already follows. It is NOT the graph's key fold: ``ø`` stays ``ø`` here. For the key a
label is stored under, see :func:`cogno_engram.folding.fold_label`.
"""

from __future__ import annotations

import difflib
import enum
import itertools
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Iterable, Literal, NamedTuple, NoReturn, Optional, TypeVar, Union, final, get_args)

from cogno_engram.textfold import fold
from cogno_engram.write_loss import scope_digest

__all__ = [
    "Kind", "PUNCTUATION_SPLIT_KINDS", "Candidate", "Resolved", "Ambiguous", "NOT_FOUND",
    "Resolution", "Close", "resolve", "resolve_close", "resolve_said",
    "fold_name", "name_tokens", "name_token_set",
    "names_written_in", "written_span", "asked_and_left_out", "LEAVES_OUT", "single_written",
    "said_spelling",
    "CLOSE_NAME_MIN", "PREFILTER_BIGRAM_MIN", "bigram_jaccard", "token_ratio", "maybe_close",
    "close_matches", "word_diff", "MAX_NAME_WORDS", "MAX_WORD_CHARS",
    "search_name", "Entry", "Policy", "NameSearch", "Chosen", "Option",
    "Outcome", "Reading", "SureTier", "NearTier", "SURE_TIERS", "NEAR_TIERS",
    "one_letter_apart", "same_sound", "sound_key",
    "MIN_NEAR_LETTERS", "LOWEST_CUT", "MAX_SAID_WORDS", "MAX_NEAR_WORK",
]

_T = TypeVar("_T")


class Kind(enum.Enum):
    """What a query names. The matching rule is the same for every kind except where
    :data:`PUNCTUATION_SPLIT_KINDS` says otherwise; the kind is carried so a rule of one kind has
    somewhere to live without a new signature."""

    PERSON = "person"
    HOST = "host"            # a room or a place that takes bookings
    GROUP = "group"
    PROFESSIONAL = "professional"
    CLIENT = "client"
    COURSE = "course"
    POLL = "poll"


#: The kinds whose NAMES are cut into words at punctuation too (:func:`name_tokens`), in
#: :func:`resolve` and :func:`resolve_close`. A CLOSED table. A PERSON is deliberately not in it: a
#: person lookup reads ids beside names, and an id read in pieces is close to things it is not.
PUNCTUATION_SPLIT_KINDS: "frozenset[Kind]" = frozenset({Kind.GROUP})


@dataclass(frozen=True)
class Candidate:
    """One entry of the directory: a STABLE id and the label it is displayed under. The label is the
    only thing a name match reads; the id is the only thing a resolution returns as the
    authority."""

    stable_id: str
    label: str


@dataclass(frozen=True)
class Resolved:
    """Exactly one entity. ``stable_id`` is the authority; ``label`` is for display only."""

    stable_id: str
    label: str


@dataclass(frozen=True)
class Ambiguous:
    """More than one entity matched by name. The caller ASKS which; it does not pick one."""

    candidates: "tuple[Candidate, ...]"


class _NotFound:
    """No entity matched. A singleton (:data:`NOT_FOUND`): an absence is one value, not many."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NOT_FOUND"


NOT_FOUND = _NotFound()

Resolution = Union[Resolved, Ambiguous, _NotFound]


# ── a name as words ──────────────────────────────────────────────────────────────────────────

def fold_name(text: "str | None") -> str:
    """THE ONE normalisation a name is compared on: case and accents folded, whitespace collapsed.

    People type names without their accents, and with ``.lower()`` alone a missing accent weighs
    more than a typo. It is applied to BOTH sides and in EVERY comparison: a rule that folds while
    its neighbour does not is a ladder whose rungs disagree about what a name is. It strips accents
    and case-folds, nothing else: ``ł`` and ``ø`` stay, ``ß`` becomes ``ss``."""
    return fold(text, collapse_whitespace=True)


# What separates the WORDS of a name, besides whitespace: the hyphen-minus, the hyphen (U+2010), the
# non-breaking hyphen (U+2011), the en dash (U+2013), the em dash (U+2014), ``_``, ``/``, ``,``,
# parentheses, and the dot EXCEPT between two digits: there it is part of a code or a version
# («B3.12», «Release 9.1»), and cutting it would take the suggestion away from whoever mistypes one
# digit. The apostrophe is not here, on purpose.
_NAME_SEPARATORS = re.compile(
    r"(?:[\s\-\u2010\u2011\u2013\u2014_/,()]|(?<!\d)\.|\.(?!\d))+")


def name_tokens(text: Any) -> "list[str]":
    """THE ONE split of a name into its WORDS: folded (:func:`fold_name`), then cut at whitespace
    AND at the punctuation people type where a space belongs.

    «north-sales», «North–Sales» and «north.sales» are the words of «North Sales»; cut at whitespace
    alone, «north-sales» is ONE word, equal to no registered name and close to none. The one dot
    that does not separate is the dot between two digits.

    It is for NAMES, asked for by the reader that has one (:data:`PUNCTUATION_SPLIT_KINDS`; a caller
    of :func:`close_matches` that passes ``" ".join(name_tokens(name))``), never for an id. Two
    things it does not do: **an e-mail address is never split** (text with an ``@`` keeps the plain
    whitespace split), and **the apostrophe does not separate** («O'Neil» is one word). A name
    without such punctuation gives exactly ``fold_name(text).split()``."""
    f = fold_name(text)
    return f.split() if "@" in f else [t for t in _NAME_SEPARATORS.split(f) if t]


def name_token_set(text: Any) -> "frozenset[str]":
    """The folded token SET of a name, cut at whitespace only. A set, because identity by name is
    order-free («Ana Beatriz» is «Beatriz Ana» in a register) and EQUALITY of the set is the rule; a
    proper subset is not equality."""
    return frozenset(fold(text).split())


def _kind_tokens(kind: Kind, text: Any) -> "frozenset[str]":
    if kind in PUNCTUATION_SPLIT_KINDS:
        return frozenset(name_tokens(text))
    return name_token_set(text)


# ── which one was named ──────────────────────────────────────────────────────────────────────

def _distinct(cands: "Iterable[Candidate]") -> "list[Candidate]":
    """The entities of a list, in its order. Two candidates with the SAME stable id are ONE entity
    listed twice, not an ambiguity. An empty id is NO id, so those stay distinct."""
    seen: "set[str]" = set()
    out: "list[Candidate]" = []
    for c in cands:
        if c.stable_id and c.stable_id in seen:
            continue
        seen.add(c.stable_id)
        out.append(c)
    return out


def resolve(kind: "Kind | str", query: Any, directory: "Iterable[Candidate]",
            *, identity: Optional[Any] = None) -> Resolution:
    """The ONE entity of ``kind`` that ``query`` names in ``directory``, by the rule in the module
    docstring: a stable id is the authority, a name is matched after it by token-SET equality,
    several matches are :class:`Ambiguous`, none is :data:`NOT_FOUND`.

    ``kind`` is validated, so a typo fails loudly instead of resolving by the wrong rule.
    ``identity`` (who is asking) is accepted and not read: no rule here depends on it."""
    k = Kind(kind)
    q = str(query or "").strip()
    cands = [c for c in (directory or []) if isinstance(c, Candidate)]
    if not q:
        return NOT_FOUND
    # 1) A stable id is the authority: a name never overrides it.
    by_id = [c for c in cands if c.stable_id and c.stable_id == q]
    if by_id:
        return Resolved(by_id[0].stable_id, by_id[0].label)
    # 2) A name, by token-SET EQUALITY, never a proper subset.
    want = _kind_tokens(k, q)
    if not want:
        return NOT_FOUND
    hits = _distinct(c for c in cands if _kind_tokens(k, c.label) == want)
    if len(hits) == 1:
        return Resolved(hits[0].stable_id, hits[0].label)
    return Ambiguous(tuple(hits)) if hits else NOT_FOUND


# ── which names did a text write ─────────────────────────────────────────────────────────────

#: SENTENCE punctuation: what people write around a name in a MESSAGE, which :func:`name_tokens`
#: (made for the name itself) does not cut, so «painting?» would keep the «?». It becomes a space
#: BEFORE the sentence is cut into words, so the split of a name stays the only one. The ASCII
#: apostrophe is not here: «O'Neil» is one word on both sides.
_SENTENCE_PUNCT = re.compile("[?!:;\"«»“”’…]")


def _contiguous_sublist(hay: "list[str]", needle: "list[str]") -> bool:
    """Whether ``needle`` occurs in ``hay`` as a contiguous run of whole words."""
    if not needle or len(needle) > len(hay):
        return False
    first = needle[0]
    for i in range(len(hay) - len(needle) + 1):
        if hay[i] == first and hay[i:i + len(needle)] == needle:
            return True
    return False


def names_written_in(text: Any, names: "Iterable[Any]") -> "list[str]":
    """The members of ``names`` whose words appear in ``text`` as a CONTIGUOUS run of whole words,
    in the order of ``names``.

    Both sides are cut by :func:`name_tokens`, so «north-sales» is found as «North Sales» and
    «B3.12» stays one word. A name contained in a longer name that was also found loses: with
    «Sales» and «North Sales» registered, «… North Sales …» names only the second. A lone «North» is
    not «northern».

    A match here offers a candidate; a caller that ACTS on one asks for exactly one
    (:func:`single_written`)."""
    hay = name_tokens(_SENTENCE_PUNCT.sub(" ", str(text or "")))
    found: "list[tuple[list[str], str]]" = []
    for name in names:
        toks = name_tokens(str(name or ""))
        if toks and _contiguous_sublist(hay, toks):
            found.append((toks, str(name)))
    kept: "list[str]" = []
    for i, (toks, name) in enumerate(found):
        inside_longer = any(j != i and len(other) > len(toks)
                            and _contiguous_sublist(other, toks)
                            for j, (other, _) in enumerate(found))
        if not inside_longer:
            kept.append(name)
    return kept


def _word_spans(cleaned: str) -> "list[tuple[int, int]]":
    """The WORDS of a text already clean of :data:`_SENTENCE_PUNCT`, as offsets in it: the runs
    BETWEEN the separators :func:`name_tokens` cuts on, so the boundaries are the ones
    :func:`names_written_in` compares by. Where a word begins is written here and nowhere else."""
    spans: "list[tuple[int, int]]" = []
    pos = 0
    for sep in _NAME_SEPARATORS.finditer(cleaned):
        if sep.start() > pos:
            spans.append((pos, sep.start()))
        pos = sep.end()
    if pos < len(cleaned):
        spans.append((pos, len(cleaned)))
    return spans


def written_span(text: Any, name: Any) -> "Optional[tuple[int, int]]":
    """The ``(start, end)`` characters of ``text`` where ``name`` is first written, or ``None``.

    The same match as :func:`names_written_in`, with the span in the ORIGINAL text, so a caller can
    replace exactly what was written: «João» is found where the text wrote «Joao», and «painting?»
    gives the span of the word without the «?»."""
    needle = name_tokens(name)
    if not needle:
        return None
    cleaned = _SENTENCE_PUNCT.sub(" ", str(text or ""))
    spans = _word_spans(cleaned)
    folded = [fold_name(cleaned[a:b]) for a, b in spans]
    n = len(needle)
    for i in range(len(folded) - n + 1):
        if folded[i] == needle[0] and folded[i:i + n] == needle:
            return spans[i][0], spans[i + n - 1][1]
    return None


# What a sentence DOES with a name it writes. The tables are words people type, in Portuguese, Spanish
# and English together, because one conversation mixes them. They are DATA: folded, as `fold_name`
# leaves a word, except `_ASKS`, which is read as typed («é», is, asks; «e», and, only joins).

#: Words that leave OUT the name they come before («except Sales», «sem contar o Sales»: without
#: counting Sales).
LEAVES_OUT = frozenset((
    "sem exceto excepto menos fora afora salvo tirando tire tira retirando retire excluindo exclua exclui "
    "excluir descontando desconte desconsiderando desconsidere desconsidera desconsiderar ignorando ignore "
    "ignora ignorar nao nem inves sin excluyendo "
    "without except excluding exclude minus not don't ignoring instead ni neither nor quitando").split())
#: Words that may stand between such a word and the name: articles, prepositions, «group», «team»,
#: «room», and the verbs of counting and including («without counting the group Sales»).
_BETWEEN = frozenset((
    "o a os as ao aos um uma do da dos das de no na nos nas com em el la los las del the of in for from "
    "grupo grupos sala salas turma turmas equipe equipes al group groups room rooms team teams "
    "contar conte conta contando incluir inclua inclui incluindo considerar considere considera considerando "
    "somar some soma somando ser seja count counting include including").split())
#: More of the same, which may stand there but do not make a «not» AFTER a name close over it: «North not
#: considering Finance» still wants North.
_ALSO_BETWEEN = frozenset((
    "equipo equipos clase clases class classes departamento departamentos department departments "
    "setor setores sector sectores sectors area areas "
    "cuente cuentes incluya incluyas incluyendo consideres sume sumes sumar sumando sea "
    "consider considering adding").split())
#: «Time» is a team in Portuguese and not in English («without the time North spent»), so it may stand
#: there only right after one of these.
_TIME, _TIME_AFTER = frozenset({"time", "times"}), frozenset("o os do dos ao aos sem exceto menos".split())
#: Two of the words that leave out only compare («menos», less) or place («fora», out) when an «in»
#: follows them: «gastou menos no Sales» is «spent less in Sales».
_COMPARES, _PLACES = frozenset({"menos", "fora"}), frozenset({"no", "na", "nos", "nas", "em"})
#: The words right before a «menos» that says HOW MUCH: «mais ou menos» (more or less), «pelo menos»,
#: «ao menos», «por lo menos», «al menos» (at least). «Más o menos» is read beside them, because a lone
#: «o» is no such word: it is also an article.
_HOW_MUCH = frozenset({"ou", "pelo", "ao", "a", "lo", "al"})
#: Words that join a second name to the first one.
_JOINS = frozenset({"e", "ou", "y", "and", "or", "&"})
#: Words that say nothing more right after a joining word («and also»).
_TOO = frozenset({"also", "tambem", "tambien"})
#: Words that ASK for what follows them: «not A but B», «não é o A, é o B» (it is not A, it is B).
_ASKS = frozenset({"é", "eh", "sim", "mas", "so", "somente", "apenas", "quero", "queria", "only", "but", "want", "is",
                   "quiero", "quería", "quisiera"})
#: Where a sentence pauses: a mark, or a dash between spaces. The dash of «north-sales» is none, and
#: neither is the dot that begins a name («without .net»).
_PAUSE = re.compile(r"[,;:!?…()\n]|(?<!\s)\.|\.(?=\s)|\s[\-\u2013\u2014]\s")
#: What may stand beside a colon or an opening parenthesis that only INTRODUCES the name («except: A»).
_QUIET = frozenset(" \t\r\n\"«»“”-")
#: The words that still leave out when the colon follows them at once. Not «menos» («quem gastou menos: A
#: ou B?», who spent less), «fora», «salvo» (also «saved»), «instead» or a «not»: «no: A» answers.
_BEFORE_A_COLON = frozenset((
    "sem exceto excepto tirando excluindo descontando desconsiderando ignorando sin excluyendo quitando "
    "without except excluding exclude ignoring ignore").split())

# What leaves a name out only together with the words around it.

#: Two words that leave out what follows them. «Apart» only separates after a name or one of `_FAR`:
#: «tell A apart from B», «how far apart from A».
_PAIRS = frozenset({("apart", "from"), ("aside", "from"), ("other", "than"), ("aparte", "de"), ("aparte", "del")})
_FAR = frozenset({"far", "set", "keep"})
#: «With the exception of», «com exceção de», «con excepción de», «a excepción de», «à exceção de».
_EXCEPTION = frozenset({"exception", "excecao", "excepcao", "excepcion"})
# The same words as `cogno_homeo.vocabulary.names`: OF_EN | OF_PT | OF_ES.
_OF = frozenset({"of", "de", "do", "da", "dos", "das", "del"})
_WITH, _WITH_THE = frozenset({"with", "com", "con"}), frozenset({"the", "a", "la"})
#: «But» leaves out after a word for ALL or for ANY («everything but A», «every group but A»); anywhere
#: else it joins two sentences («I like A but B is cheaper»). So it does in «not at all but A».
_ALL = frozenset("all every everything everyone everybody tudo todo toda todos todas".split())
_ANY = frozenset("any anything anyone anybody".split())
_ALL_OF = frozenset((
    "group groups room rooms team teams class classes department departments sector sectors area areas").split())
_NOT_ALL = frozenset({"at", "after", "above"})
#: With one of these before them, all of the above ask for the name and for nothing else: «nothing but
#: A», «no quiero nada aparte de A», «don't show anything other than A».
_NOTHING = frozenset("nothing none nobody nada nadie ninguem".split())
_NEGATES = frozenset("not don't never cannot can't without no nao nunca sem sin".split())
#: «Leave A out», «deixa o A de fora», «deja A fuera»: the verb, and the word that closes it.
_LEAVE = frozenset("leave leaving deixa deixe deixes deixar deixando deja deje dejar dejando".split())
_OUT = frozenset({"out", "fora", "fuera"})
#: The Spanish «no» leaves out only right before one of these verbs («no quiero A»). Alone it is an answer
#: («no, A»), and in Portuguese it is «in the».
_AFTER_NO = frozenset((
    "quiero queria quisiera cuente cuentes contar contando incluya incluyas incluir incluyendo "
    "considere consideres considerar sume sumes sumar sumando sea").split())
#: The verbs that may follow it after the name: «A no entra», «A no cuenta».
_NO_COUNTS = frozenset({"entra", "cuenta"})
#: «Em vez de», and in Spanish «en vez de», is «instead of».
_INSTEAD = frozenset({"em", "en"})
#: «Quitando» leaves nothing out when somebody IS doing it («¿quién está quitando A?»), nor before a
#: Portuguese article, where it pays a debt off («quitando o A»).
_DOING, _PAID_OFF = frozenset("esta estan estoy estou estao".split()), frozenset({"o", "os", "as"})
#: With a «not» right before them, these want the name in: «don't exclude A», «sem ignorar o A», «not
#: without A».
_DENIABLE = frozenset((
    "tirando tire tira retirando retire excluindo exclua exclui excluir descontando desconte "
    "desconsiderando desconsidere desconsidera desconsiderar ignorando ignore ignora ignorar excluyendo "
    "quitando excluding exclude ignoring without sem sin").split())
#: After a word for NOTHING these ask for the name alone: «nothing except A», «ninguém menos o A», «nada
#: sem o A».
_EXCEPTS = frozenset("exceto excepto menos salvo fora afora sem sin except without".split())
_NONE_OF = frozenset({"nenhum", "nenhuma", "ningun", "ninguna"})
#: «Not only A» asks for A, and for more.
_NOT, _ONLY = frozenset({"not", "nao"}), frozenset({"only", "so", "somente", "apenas"})
#: «A não inclua o B», «A not counting B»: before another name, the «not» is of that one.
_COUNTING = frozenset((
    "contar conte contando incluir inclua incluindo considerar considere considerando somar some somando "
    "count counting include including").split())
#: «Quem gastou menos o A ou o B?»: who spent less.
_WHO = frozenset("quem qual quais quien quienes cual cuales".split())
#: «Quiero A y no B», «A pero no B».
_AND_NO = frozenset({"y", "pero"})
#: The apostrophe of «don’t» as phones and foreign keyboards write it.
_APOSTROPHE = re.compile("[\u2019\u2018\u02bc\u00b4`]")


class _Sentence(NamedTuple):
    """A text as the words of :func:`names_written_in`. ``plain`` is the same words as the tables spell
    them, ``typed`` as the person did. ``gaps[i]`` is what stands before word ``i`` and the last one what
    stands after them all; ``pause[i]`` is whether the sentence pauses there."""
    words: "list[str]"
    plain: "list[str]"
    typed: "list[str]"
    gaps: "list[str]"
    pause: "list[bool]"


def _cut(folded: str) -> "list[tuple[int, int]]":
    """:func:`_word_spans` of a folded text, with what carries an ``@`` left whole."""
    if "@" not in folded:
        return _word_spans(folded)
    spans: "list[tuple[int, int]]" = []
    for run in re.finditer(r"\S+", folded):
        a = run.start()
        spans += [run.span()] if "@" in run.group() else [(a + x, a + y) for x, y in _word_spans(run.group())]
    return spans


def _read_sentence(raw: str) -> _Sentence:
    """The words of ``raw``, cut AFTER the fold, as a name is: the fold opens some characters into a
    separator («O´Neil», with an acute accent, is two words on both sides)."""
    opened = {ch: " " if _SENTENCE_PUNCT.match(ch) else fold(ch) for ch in set(raw)}
    folded = "".join(opened[ch] for ch in raw)
    at = [i for i, ch in enumerate(raw) for _ in opened[ch]]
    words: "list[str]" = []
    plain: "list[str]" = []
    typed: "list[str]" = []
    gaps: "list[str]" = []
    end = 0
    for a, b in _cut(folded):
        start = at[a]
        between = raw[end:start]
        gaps.append(fold(between))
        end = at[b - 1] + 1
        while end < len(raw) and not opened[raw[end]]:      # the marks that the fold drops
            end += 1
        word = _APOSTROPHE.sub("'", folded[a:b]).lstrip("¿¡")
        if word == "t" and words and words[-1].endswith("n") and _APOSTROPHE.fullmatch(between):
            word, plain[-1] = plain[-1] + "'t", ""         # «don’t», cut in two by its apostrophe
        words.append(folded[a:b])
        plain.append(word)
        typed.append(raw[start:end].lower().lstrip("¿¡"))
    gaps.append(fold(raw[end:]))
    return _Sentence(words, plain, typed, gaps, [False] + [bool(_PAUSE.search(g)) for g in gaps[1:]])


def _introduces(gap: str) -> bool:
    """Whether a pause is only the colon or the parenthesis that opens onto the name."""
    marks = set(gap) - _QUIET
    return bool(marks) and marks <= {":", "("}


def asked_and_left_out(text: Any, names: "Iterable[Any]") -> "tuple[list[str], list[str]]":
    """``(asked, left_out)``: the members of ``names`` written in ``text``
    (:func:`names_written_in`), told apart by what the sentence does with them, in the order of
    ``names``.

    «North Sales, without counting Painting» ASKS for the first and LEAVES OUT the second, and a
    caller that takes whatever name was written answers about the very thing it was told to skip.

    * **Left out**: a word that leaves things out (:data:`LEAVES_OUT`), or a phrase that does
      («everything but», «apart from», «com exceção de», «no quiero»), comes before the name with only
      function words, a colon or a parenthesis between; or the name is joined to one that is left out
      («without A and B»); or a «not», or the Portuguese «fora» (out), closes over it («A não, B»); or
      it stands inside «leave … out».
    * **Asked for**: any other written name.
    * **In NEITHER list**: a name after a pause that may or may not continue what is left out
      («without A, B spent how much?»). Do not pick it, and do not refuse it: ask.

    A name written twice is left out when one of the two is. A comparison leaves nothing out («gastou
    menos no A»: spent less in A), and neither does «how much» («mais ou menos», more or less), «but»
    between two sentences, «nothing but A» or «don't leave A out».

    It reads the words of its tables and no grammar, so a sentence that leaves a name out in other
    words is read as ASKING for it: the known cases are in ``docs/NAMES.md``. Pure; never raises: a
    text or a name that is not a string is blank."""
    raw = text if isinstance(text, str) else ""
    written = names_written_in(
        raw, [n for n in names if isinstance(n, str)] if isinstance(names, Iterable) else [])
    if not written:
        return [], []
    said = _read_sentence(raw)
    pause, gaps = said.pause, said.gaps
    found: "list[tuple[int, int, str]]" = []
    for name in written:
        folded = fold_name(name)
        toks = [folded[a:b] for a, b in _cut(folded)]
        found += [(i, i + len(toks), name) for i in range(len(said.words) - len(toks) + 1)
                  if said.words[i] == toks[0] and said.words[i:i + len(toks)] == toks]
    begins: "dict[int, int]" = {}               # where a written name ends: where does it begin?
    for start, end, _ in found:
        begins[end] = min(start, begins.get(end, start))
    starts = {start for start, _, _ in found}
    words = said.plain
    free = list(words)                          # the same words, blank where they are part of a name
    for start, end, _ in found:
        free[start:end] = [""] * (end - start)
    ends: "dict[int, Optional[bool]]" = {}      # where a written name ends: is it left out?
    out: "dict[str, list[Optional[bool]]]" = {name: [] for name in written}

    def near(i: int, back: int = 1) -> str:
        """The word ``back`` words before word ``i``, when no pause stands between."""
        return free[i - back] if i >= back and not any(pause[i - back + 1:i + 1]) else ""

    def may_stand_between(i: int) -> bool:
        word = words[i]
        return (word in _BETWEEN or word in _JOINS or word in _ALSO_BETWEEN
                or word in _TIME and near(i) in _TIME_AFTER or word in _TOO and near(i) in _JOINS)

    def negated(i: int) -> bool:
        return near(i) in _NEGATES or near(i) == "to" and near(i, 2) in _NEGATES

    def nothing_else(i: int) -> bool:
        """Whether what stands before word ``i``, in the same sentence, makes «other than A» mean A alone."""
        everything, anything, same_clause = False, False, True
        portuguese = any(w in {"excecao", "excepcao"} for w in words[i:i + 3])   # its «no» is «in the»
        for k in range(i - 1, -1, -1):
            if k + 1 in ends or set(gaps[k + 1]) & set(".?!;\n"):
                return False
            same_clause = same_clause and not pause[k + 1]
            if free[k] in _NOTHING:
                return same_clause or not everything
            everything = everything or free[k] in _ALL and near(k) not in _NOT_ALL
            anything = anything or free[k] in _ANY
            if (free[k] in _NEGATES and not everything and not pause[k + 1] and (same_clause or anything)
                    and not (portuguese and free[k] == "no")):
                return True
        return False

    def nothing_except(i: int) -> bool:
        """Whether word ``i``, an «except», comes right after a word for nothing («nada, exceto o A» too)."""
        if (i and set(gaps[i]) <= {",", " "} and free[i - 1] in _NOTHING
                and words[i] not in {"sem", "sin", "without"}):
            return True
        before, second = near(i), near(i, 2)
        return (before in _NOTHING | _NONE_OF or before in _BETWEEN and second in _NONE_OF
                or second == "no" and (before == "one" or before in _ALL_OF)
                or before in _ANY and nothing_else(i))

    def of_the_next(i: int) -> bool:
        """Whether only function words, and none that joins, stand between word ``i`` and a name after it:
        in «A fora e B» the «fora» is still of A."""
        while i < len(words) and not pause[i] and "/" not in gaps[i] and i not in starts:
            if words[i] in _JOINS or not may_stand_between(i):
                return False
            i += 1
        return i in starts and not pause[i] and "/" not in gaps[i]

    def phrase(i: int) -> "Optional[bool]":
        """Whether the phrase that ends at word ``i`` leaves out what follows it. None: it is no phrase."""
        word, before = free[i], near(i)
        if word in _OUT:
            verb = i - 2 if before == "de" and near(i, 2) else i - 1
            return not negated(verb) if near(i, i - verb) in _LEAVE else None
        first = -1
        if (before, word) in _PAIRS:
            if before in {"apart", "aparte"} and (near(i, 2) in _FAR or i - 1 in ends and not pause[i - 1]):
                return None
            first = i - 1
        elif word in _OF and before in _EXCEPTION:
            opens = near(i, 2)
            if opens in _WITH or opens in _WITH_THE and near(i, 3) in _WITH:
                first = i - 2
            elif opens == "a" and (before == "excepcion" or said.typed[i - 2] != "a"):
                first = i - 2
        elif word == "but":
            second = near(i, 2)
            if before in _ALL_OF:
                before, second = near(i, 3) if second == "the" else second, ""
            if before in _ALL and second not in _NOT_ALL and (second, near(i, 3)) != ("of", "first"):
                return True
            if before in _ANY:
                first = i
        elif word == "no" and not pause[i + 1] and free[i + 1] in _AFTER_NO:
            if (near(i, 2), before) == ("por", "que"):      # «¿por qué no incluir A?» proposes A
                return None
            if free[i + 1] != "sea":
                return True
            first = i
        return None if first < 0 or nothing_else(first) else True

    # «Leave A and B out»: what stands between the two words, a list with commas too. In «leave A in and
    # B out» only the second one is.
    framed: "dict[int, bool]" = {}
    for i, word in enumerate(free):
        inside, kept, j = [], False, i
        while word in _OUT and j > 0 and (not pause[j] or set(gaps[j]) <= _QUIET | set(",()")):
            if j in begins:
                if not kept:
                    inside.append(j)
                j = begins[j]
            elif free[j - 1] in _LEAVE and "," not in gaps[j]:
                framed.update(dict.fromkeys(inside, not negated(j - 1)))
                break
            elif free[j - 1] and may_stand_between(j - 1):
                kept = kept or free[j - 1] == "in"
                j -= 1
            else:
                break

    def left_out(start: int, end: int) -> "Optional[bool]":
        """True: left out. False: asked for. None: a list that may have ended."""
        if end in framed:
            return framed[end]
        # What closes over the name: «A fora», «A deve ficar de fora» (A should stay out), «A não».
        after = [w for w in words[end:end + 4] if w not in {"fica", "fique", "ficar", "deve", "de", "esta"}]
        if end < len(words) and not pause[end] and after and not (
                (words[end] == "fora" or words[end] in _NOT and words[min(end + 1, len(words) - 1)] in _COUNTING)
                and of_the_next(end + 1)) and (
                after[0] == "fora" or after[0] in _NOT
                and (end + 1 == len(words) or pause[end + 1] or words[end + 1] in _BETWEEN | {"entra"})):
            return True
        # The Spanish one, «A no, B». «A no?» asks for a yes, and «A no…» is a Portuguese «A in the…».
        if end < len(words) and not pause[end] and words[end] == "no":
            follows = gaps[end + 1]
            if "?" not in follows and ".." not in follows and (
                    end + 1 == len(words) or pause[end + 1] or words[end + 1] in _NO_COUNTS):
                return True
        # What comes before it, word by word, up to a pause, another name or a word of no table.
        joined, asks, introduced = "/" in gaps[start], False, False
        for j in range(start, 0, -1):
            if pause[j]:
                if j in ends or asks or joined or not _introduces(gaps[j]):
                    return None if ends.get(j) is not False and j in ends and not asks else False
                introduced = True
            if j in ends:
                return ends[j] if joined and not asks and not introduced else False
            word, typed = words[j - 1], said.typed[j - 1]
            if word in _COMPARES and words[j] in _PLACES:
                return False
            if word == "menos" and j > 1 and not pause[j - 1] and (
                    words[j - 2] in _HOW_MUCH or words[max(j - 3, 0):j - 1] == ["mas", "o"]):
                return False
            left = phrase(j - 1)
            if left is not None:
                return left
            if word == "quitando" and (near(j - 1) in _DOING or words[j] in _PAID_OFF or nothing_else(j - 1)):
                return False
            if word == "no" and j > 1:
                if near(j - 1) in _AND_NO:
                    return True
                if pause[j - 1] and j - 1 in ends and not pause[j]:     # «A, no B»: Spanish «not», or «in the»
                    return None
            if (word in _DENIABLE and near(j - 1) != word and negated(j - 1) or word in _EXCEPTS and nothing_except(j - 1)
                    or word == "menos" and near(j - 1, 2) in _WHO
                    and near(j - 1) not in _BETWEEN | _ALSO_BETWEEN | _TIME
                    or word in _NOT and (free[j] in _ONLY or near(j - 1) == "why"
                                         or (near(j - 1, 2), near(j - 1)) == ("por", "que"))):
                return False
            if word in LEAVES_OUT or (word == "vez" and j > 1 and words[j - 2] in _INSTEAD):
                return (not pause[j] or word in _BEFORE_A_COLON
                        or word in {"menos", "fora", "salvo"} and near(j - 1) in _ALL)
            asks = asks or typed in _ASKS
            joined = joined or word in _JOINS
            if not may_stand_between(j - 1) and typed not in _ASKS:
                return False
        return False

    for start, end, name in sorted(found):
        ends[end] = left_out(start, end)
        out[name].append(ends[end])
    return ([n for n in written if True not in out[n] and (not out[n] or False in out[n])],
            [n for n in written if True in out[n]])


def single_written(text: Any, names: "Iterable[Any]") -> "Optional[str]":
    """The ONE member of ``names`` written in ``text``; ``None`` when none or several are."""
    written = names_written_in(text, names)
    return written[0] if len(written) == 1 else None


# ── when a name is CLOSE: close enough to OFFER, never to act on ─────────────────────────────

#: Similarity at or above which a name is worth OFFERING. THE ONE cut-off, and it is readable only
#: next to the metric it cuts, which is PER TOKEN (:func:`token_ratio`). Under it «Rafael»/«Rafaela»
#: score 0.92 and «Luis»/«Luisa» 0.89: both offered, and both ordinary DISTINCT people, which is why
#: a close name never acts on its own. «Marcos»/«Marcus» (0.83) are not even offered, and the same
#: arithmetic is the declared limit for ONE short word with one wrong letter.
CLOSE_NAME_MIN = 0.85

#: The PRE-FILTER's threshold, on the SAME AXIS as the decision (per token, bigram Jaccard). Its only
#: job is to skip the expensive ratio: it may never veto a pair the decision would accept.
PREFILTER_BIGRAM_MIN = 0.20


#: The most words of a SEARCH, and the most characters of each, that proximity reads. Comparing by
#: proximity costs words times words times characters, for every entry of a directory, and what is
#: typed as a name may be a whole message. No name comes near either number, and one within both is
#: compared whole. The exact match reads everything: it is one pass over the text.
MAX_NAME_WORDS = 16
MAX_WORD_CHARS = 64


def _bigrams(token: str) -> "frozenset[str]":
    """Character bigrams of ONE token. A token of one character stands for itself."""
    if not token:
        return frozenset()
    if len(token) == 1:
        return frozenset({token})
    return frozenset(token[i:i + 2] for i in range(len(token) - 1))


def bigram_jaccard(a: str, b: str) -> float:
    """Jaccard over the bigrams of two TOKENS: set operations, no alignment."""
    sa, sb = _bigrams(a), _bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def token_ratio(wanted_tokens: "list[str]", label_tokens: "list[str]") -> float:
    """THE DECISION. Each token of the SEARCH against its best token in the label, averaged.

    Per token, because the abbreviation is the common case and a whole-string metric cannot see it:
    two names said of a person registered under four read as distance. The typo, meanwhile, lives
    INSIDE a word, which is why a Jaccard over the token set does not work either: it scores one
    pair that must match below another. ``SequenceMatcher`` per token sees both: the dropped middle
    name costs nothing and the one-letter slip costs a little.

    Asymmetric BY DESIGN: the average runs over the SEARCH's tokens, so a label is not penalised for
    the names nobody said."""
    if not wanted_tokens or not label_tokens:
        return 0.0
    return sum(max(difflib.SequenceMatcher(None, w, cand).ratio() for cand in label_tokens)
               for w in wanted_tokens) / len(wanted_tokens)


def word_diff(a: "list[str]", b: "list[str]") -> "tuple[float, list[tuple[str, int, int, int, int]]]":
    """``(ratio, the opcodes that are not «equal»)`` between two WORD lists: how far a text moved,
    and where. It decides nothing about a name; it is here so that the sequence comparison has one
    home."""
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sm.ratio(), [op for op in sm.get_opcodes() if op[0] != "equal"]


def maybe_close(wanted_tokens: "list[str]", label_tokens: "list[str]") -> bool:
    """THE PRE-FILTER, on the decision's OWN AXIS: a cheap question before the expensive ratio.

    ``SequenceMatcher`` is O(n*m) and a lookup runs over a whole directory. A pre-filter is only
    defensible if it NEVER drops a pair the decision would accept, and the way to get that is to ask
    the cheap question on the same axis as the expensive one. A gate on another axis (the length of
    the whole string, its first letter) rejects the abbreviation before any comparison runs.

    Sound by construction, and the quantifier is where that is won. The decision is a MEAN over the
    search's tokens, so a mean at or above 0.85 forces at least ONE token to score 0.85 or better:
    therefore ANY, not ALL. A pair of tokens with ``ratio >= 0.85`` never falls below 0.25 bigram
    Jaccard, and the cut sits under that floor, at 0.20. ALL looks natural and is unsound: a search
    whose surnames all match a label's and whose first name does not has a token close to nothing
    and a mean that still passes."""
    if not wanted_tokens or not label_tokens:
        return False
    return any(bigram_jaccard(w, cand) >= PREFILTER_BIGRAM_MIN
               for w in wanted_tokens for cand in label_tokens)


def close_matches(wanted_tokens: "list[str]", entries: "Iterable[_T]",
                  texts: "Callable[[_T], Iterable[str]]") -> "list[tuple[float, _T]]":
    """The entries CLOSE to a search, as ``(score, entry)``, the highest score first and, on a tie,
    in the order given.

    ``wanted_tokens`` is the search, folded and split (:func:`fold_name`). ``texts(entry)`` gives
    the FOLDED strings an entry may be named by: for a person, the label and the id. An entry is
    close when the pre-filter lets one of its texts through and its best :func:`token_ratio` reaches
    :data:`CLOSE_NAME_MIN`. A search longer than :data:`MAX_NAME_WORDS` words is compared by its first
    ones, and a word by its first :data:`MAX_WORD_CHARS` characters.

    Each text is cut at WHITESPACE only, deliberately: a text may be an id. A caller whose texts are
    NAMES and who wants punctuation to separate words passes the search as :func:`name_tokens` and
    each name as ``" ".join(name_tokens(name))``.

    It SUGGESTS. Nothing a caller builds on it may treat a close entry as the entity that was named:
    show the real label and ask."""
    wanted = [w[:MAX_WORD_CHARS] for w in wanted_tokens[:MAX_NAME_WORDS]]
    scored: "list[tuple[float, _T]]" = []
    for entry in entries:
        tokens = [str(t or "").split() for t in texts(entry)]
        if not any(maybe_close(wanted, t) for t in tokens):
            continue
        score = max(token_ratio(wanted, t) for t in tokens)
        if score >= CLOSE_NAME_MIN:
            scored.append((score, entry))
    scored.sort(key=lambda pair: -pair[0])
    return scored


@dataclass(frozen=True)
class Close:
    """No entity matched by id or by its exact name, and these are CLOSE by name, best first. NOT a
    resolution: with ONE candidate the caller PROPOSES it under its real ``label`` and acts only
    once a person confirmed that label; with several it ASKS which."""

    candidates: "tuple[Candidate, ...]"


def resolve_close(kind: "Kind | str", query: Any, directory: "Iterable[Candidate]",
                  *, identity: Optional[Any] = None) -> "Union[Resolution, Close]":
    """:func:`resolve`, and when that finds nothing, the candidates whose label is CLOSE to
    ``query``: for a lookup by a name somebody TYPED.

    The order is the rule: an id wins; then the exact name; only then proximity, which never yields
    a :class:`Resolved`. :data:`NOT_FOUND` when nothing is close either."""
    cands = [c for c in (directory or []) if isinstance(c, Candidate)]
    exact = resolve(kind, query, cands, identity=identity)
    if exact is not NOT_FOUND:
        return exact
    if Kind(kind) in PUNCTUATION_SPLIT_KINDS:
        # the search and each label as WORDS: names only, never an id
        tokens = name_tokens(str(query or ""))
        close = close_matches(tokens, cands, lambda c: (" ".join(name_tokens(c.label)),))
    else:
        tokens = fold_name(str(query or "")).split()
        close = close_matches(tokens, cands, lambda c: (fold_name(c.label),))
    if not close:
        return NOT_FOUND
    return Close(tuple(c for _score, c in close))


#: What stands at the edges of a word and is no letter and no digit.
_EDGES = re.compile(r"^[\W_]+|[\W_]+$")


def _seen(text: Any) -> str:
    """A text without the marks that nobody sees in it (:data:`_INVISIBLE`)."""
    return _INVISIBLE.sub("", str(text or ""))


def _to_the_letter(said: Any, labels: "Iterable[str]") -> "list[str]":
    """Which of these labels :func:`names_written_in` finds in a message, each with every mark that is seen in it."""
    shown = {label: _seen(label) for label in labels}
    found = set(names_written_in(_seen(said), shown.values()))
    return [label for label, name in shown.items() if name in found]


class _Plain(NamedTuple):
    """The words of a name or of a message, and which of them come after a pause."""
    words: "tuple[str, ...]"
    pauses: "tuple[bool, ...]"


def _plain(text: Any) -> _Plain:
    """A name, or a message, for telling whether one is written WHOLE in the other. Both are cut in the same
    way, by :func:`name_tokens` after the punctuation of a sentence, or «Class 7: Morning» would be written
    nowhere. What people leave out of a name, or put around it, is no part of it: an emoji, the stars of a
    bold text, which key wrote the apostrophe, a mark that nobody sees."""
    read = _read_sentence(_APOSTROPHE.sub("'", _seen(text)))
    words: "list[str]" = []
    pauses: "list[bool]" = []
    paused = False
    for word, pause in zip(read.words, read.pause):
        word, paused = _EDGES.sub("", word), paused or pause
        if word:
            words.append(word)
            pauses.append(paused)
            paused = False
    return _Plain(tuple(words), tuple(pauses))


def _standing_apart(text: _Plain, names: "Iterable[_Plain]") -> "dict[tuple[str, ...], list[int]]":
    """Which of ``names`` are written whole in ``text``, and at which of its words each one starts, without
    the places that a longer one covers: «tell North Sales» does not write «Sales», and «tell Sales that
    North Sales moved» does. Read across a pause that it does not have, a name covers nothing: «tell
    Class 7: morning is off» may be for «Class 7» and for «Class 7 Morning»."""
    breaks: "dict[tuple[str, ...], set[int]]" = {}
    for name in names:
        if name.words:
            breaks.setdefault(name.words, set()).update(k for k, pause in enumerate(name.pauses) if pause)
    heads: "dict[tuple[str, ...], list[tuple[str, ...]]]" = {}
    for words in breaks:
        heads.setdefault(words[:MAX_NAME_WORDS], []).append(words)
    found: "dict[int, list[tuple[int, bool]]]" = {}         # by its first word: where it ends, whether it covers
    for size in {len(head) for head in heads}:
        for i in range(len(text.words) - size + 1):
            for words in heads.get(text.words[i:i + size], ()):
                end = i + len(words)
                if text.words[i:end] == words:
                    found.setdefault(i, []).append((end, all(
                        k in breaks[words] for k in range(1, len(words)) if text.pauses[i + k])))
    apart: "dict[tuple[str, ...], list[int]]" = {}
    reach = 0                                               # how far the ones that start before it go
    for i in sorted(found):
        longest = max((end for end, covers in found[i] if covers), default=0)
        for end, _ in found[i]:
            if end > reach and end >= longest:
                apart.setdefault(text.words[i:end], []).append(i)
        reach = max(reach, longest)
    return apart


def _one_holds_another(names: "list[tuple[str, ...]]") -> bool:
    """Whether one of these names is inside another one, or is the same words."""
    every, sizes = set(names), {len(name) for name in names}
    return len(every) < len(names) or any(
        run in every for name in every for run in _runs(list(name), sizes - {len(name)}))


def resolve_said(kind: "Kind | str", query: Any, directory: "Iterable[Candidate]", *, said: Any,
                 kind_words: "Iterable[str]" = (), taken: "Iterable[str]" = ()) -> "Union[Resolution, Close]":
    """:func:`resolve_close` for a name that a MODEL wrote, with what the person typed as the second
    witness. The model that writes «Class 7» for «Class 7 Morning» names another entry, which exists:
    ``query`` alone cannot show it, and the message can.

    ``said`` is the person's own message, never a model's rendering of it. ``kind_words`` are the words
    people type for WHAT the thing is («group»), in the caller's languages; there is no default list.
    ``taken`` are the registered names that other requests of the same message already have. The answers
    are the four of :func:`resolve_close`, and the caller does with each what it does there.

    1. ``query`` is looked up by itself. One that opens with a kind word, with one word before it or none
       («the group Sales»), and is a registered name without them, is :class:`Close` to it and no more.
    2. The typed names are the ones written whole in ``said``, at a place that no longer one covers:
       «tell Sales that North Sales moved» has both, «tell North Sales» has one. One that is ``taken`` is
       another request's: it counts in 5 alone, and only for an entry that contains it, or is inside it,
       and whose own name was not typed whole. «Tell North Sales» is no second request, for «Sales».
    3. ``query`` is ambiguous, or close to several, or there is no typed name: the answer of 1.
    4. ``query`` is nobody: the only typed name is :class:`Resolved`, or :class:`Close` when the entries are
       people, because a message also names people it is not for. It is no answer when the sentence leaves it
       out («everybody but Sales», :func:`asked_and_left_out`). Several are :class:`Ambiguous` when one is
       inside another, and otherwise :data:`NOT_FOUND`.
    5. ``query`` is one entry, or near one. Another typed name that contains its name, or is inside it, makes
       it :class:`Ambiguous`, the entry of the query first; so does ANY other one when it was only near.
       With none it is that entry: :class:`Resolved` when its whole name was typed, else the answer of 1.
       Beside the whole name of the entry, a typed name of ONE word is a word like the others («tell North
       Sales that sales are up»), and counts only next to a kind word («the group Sales», «the Sales group»).

    Two entries with one name are two, and never one of them; and so are two that look the same, because one
    has a mark that nobody sees. Two names that only a mark tells apart («Sales», «Sales 🚀») are told by the
    one typed to the letter, if one was.

    A message of more than :data:`MAX_SAID_WORDS` words is not read AT ALL, as in :func:`search_name`. Nobody
    checked the name then, so an entry that ``query`` names is only :class:`Close`: shown before it is acted on.

    What the sentence DOES with a name is read in 4 alone, and only to take an answer away: in «everybody but
    Sales», «Sales» is a typed name for the rest. What else it does not see is in ``docs/NAMES.md``."""
    if isinstance(kind_words, str) or isinstance(taken, str):
        raise ValueError("kind_words and taken are collections, not one string")
    k, cands = Kind(kind), [c for c in (directory or []) if isinstance(c, Candidate)]
    cut = [name_tokens(word) for word in kind_words]
    if any(len(word) != 1 for word in cut):
        raise ValueError("kind_words holds something that is not one word")
    kinds = {word[0] for word in cut}
    found = resolve_close(k, query, cands)
    if isinstance(found, (_NotFound, Close)):
        asked = name_tokens(str(query or "")) if k in PUNCTUATION_SPLIT_KINDS else fold_name(str(query or "")).split()
        bare = next((frozenset(asked[i + 1:]) for i in (0, 1) if i < len(asked) and asked[i] in kinds), None)
        named = _distinct(c for c in cands if bare and _kind_tokens(k, c.label) == bare)
        if named:
            found = Close((named[0],)) if len(named) == 1 else Ambiguous(tuple(named))
    if isinstance(found, Ambiguous) or isinstance(found, Close) and len(found.candidates) > 1:
        return found
    one = found.candidates[0] if isinstance(found, Close) else found
    if not isinstance(one, _NotFound) and one.stable_id != str(query or "").strip():
        shown = _kind_tokens(k, _seen(one.label))
        same = _distinct(c for c in cands if _kind_tokens(k, _seen(c.label)) == shown)
        if len(same) > 1:                                   # they look the same, and whoever is shown one cannot tell
            return Ambiguous(tuple(same))

    text = _plain(said)
    if len(text.words) > MAX_SAID_WORDS:
        return Close((Candidate(found.stable_id, found.label),)) if isinstance(found, Resolved) else found
    if not text.words:
        return found
    names = {c.label: _plain(c.label) for c in cands}
    apart = _standing_apart(text, names.values())
    alike: "dict[tuple[str, ...], list[str]]" = {}          # the labels of the same words
    for label, name in names.items():
        if name.words in apart:
            alike.setdefault(name.words, []).append(label)
    wrote: "set[str]" = set()
    for words, labels in alike.items():
        to_the_letter = _to_the_letter(said, labels) if len(labels) > 1 == len(apart[words]) else []
        wrote.update(to_the_letter or labels)
    if not wrote:                                           # a name with no word in it («🚀») is its marks
        wrote.update(_to_the_letter(said, [label for label, name in names.items() if not name.words]))
    left = {tuple(name_tokens(name)) for name in taken}
    typed = _distinct(c for c in cands if c.label in wrote)
    free = [c for c in typed if tuple(name_tokens(c.label)) not in left]
    if isinstance(found, _NotFound):
        if len(free) == 1:
            if free[0].label in asked_and_left_out(said, names)[1]:
                return found                                # «everybody but Sales» does not ask for «Sales»
            return Close((free[0],)) if k in _KINDS_OF_PEOPLE else Resolved(free[0].stable_id, free[0].label)
        return Ambiguous(tuple(free)) if _one_holds_another([names[c.label].words for c in free]) else found
    if not typed:
        return found

    lead = found.candidates[0] if isinstance(found, Close) else Candidate(found.stable_id, found.label)
    own = names[lead.label].words
    others = [c for c in typed if c.stable_id != lead.stable_id or not c.stable_id and c.label != lead.label]
    whole = len(others) < len(typed)

    def counts(name: "tuple[str, ...]", is_taken: bool) -> bool:
        beside = {text.words[j] for i in apart.get(name, ()) for j in (i - 1, i + 1) if 0 <= j < len(text.words)}
        if whole and (is_taken or len(name) == 1 and name != own and not beside & kinds):
            return False                                    # another request's, or a word like the others
        return isinstance(found, Close) and not is_taken or _one_holds_another([name, own])
    others = [c for c in others if counts(names[c.label].words, c not in free)]
    if others:
        return Ambiguous((lead, *others))
    return Resolved(lead.stable_id, lead.label) if whole else found


#: Sentence punctuation trimmed from a word before it is read as the spelling of a name: the accents
#: and the case are KEPT, only what frames the word is dropped (the ASCII apostrophe and an inner
#: hyphen stay).
_SAID_EDGE = "?!:;,.\"«»“”‘’…()[]{}"


def said_spelling(said: Any, name: Any) -> str:
    """The spelling of ``name`` as its owner WROTE it in ``said``, or ``name`` unchanged.

    A name that went through a translation arrives without its accents («João» → «Joao») or in
    another language's form («Vitória» → «Victoria»). A contiguous run of words of ``said`` whose
    fold equals the fold of ``name`` restores the accents and the case; failing that, the ONE run of
    the same number of words CLOSE to it restores the near spelling. None of these, two close runs,
    an empty ``said``, or a ``name`` past :data:`MAX_NAME_WORDS` words give ``name`` back, and one with
    a word past :data:`MAX_WORD_CHARS` characters is matched by its fold only. It changes how a name
    is stored, never which name."""
    original = str(name or "")
    want = fold_name(original)
    words = [w for w in (raw.strip(_SAID_EDGE) for raw in str(said or "").split()) if w]
    n = len(want.split())
    if not want or n == 0 or n > min(len(words), MAX_NAME_WORDS):
        return original
    want_toks = want.split()
    # 1) a contiguous run whose fold equals the argument's: the accents and case restored.
    for i in range(len(words) - n + 1):
        span = words[i:i + n]
        if fold_name(" ".join(span)) == want:
            return " ".join(span)
    if any(len(w) > MAX_WORD_CHARS for w in want_toks):
        return original
    # 2) the UNIQUE run of the same word count that is CLOSE: a near spelling restored.
    close: "list[str]" = []
    for i in range(len(words) - n + 1):
        span = words[i:i + n]
        span_toks = fold_name(" ".join(span)).split()
        if (len(span_toks) == n and maybe_close(want_toks, span_toks)
                and token_ratio(want_toks, span_toks) >= CLOSE_NAME_MIN):
            close.append(" ".join(span))
    uniq = list(dict.fromkeys(close))
    return uniq[0] if len(uniq) == 1 else original


# ── ONE entry point: a typed name against the entries it may be ──────────────────────────────

Outcome = Literal["sure", "ask", "none"]
#: What a rung that reads WHOLE words may do with the one entry it finds.
Reading = Literal["no", "ask", "sure"]
#: Why an entry matched, when every word compared was the same word. Only these may be CHOSEN.
SureTier = Literal["id", "words", "part", "contained", "written"]
#: Why an entry matched, when it only LOOKS like the name typed. These are only ever OFFERED.
NearTier = Literal["one_letter", "same_sound", "close"]

SURE_TIERS: "frozenset[str]" = frozenset(get_args(SureTier))
NEAR_TIERS: "frozenset[str]" = frozenset(get_args(NearTier))

#: The letters a word needs before one wrong letter, or the same sound, is worth asking about. One
#: letter of three is another name («Ana»/«Ane», «Eli»/«Ely»), and there are too many of those.
MIN_NEAR_LETTERS = 4
#: The lowest cut a :class:`Policy` takes. Under it a third of the letters may be wrong.
LOWEST_CUT = 0.70
#: How close EACH word typed must be to a word of the label, whatever the cut on their average is. Equal
#: words hide the one that differs: «Rice Cake with Nuts» and «Rice Cake without Nuts» average 0.93.
MIN_NEAR_WORD = 0.75
#: The words of the asker's own message :func:`search_name` reads. A longer one is not read AT ALL:
#: half a message could show one name of the two it wrote.
MAX_SAID_WORDS = 2_000
#: The work proximity may do in one lookup, in characters compared (a pair of words costs their
#: lengths added for the cheap bound and multiplied for the ratio). A directory of some twenty
#: thousand ordinary names fits. Past it the lookup stops comparing and its record says ``capped``;
#: a match by whole words reads every entry whatever its length.
MAX_NEAR_WORK = 4_000_000

#: Words that join the words of a name and name nobody alone: «da» is a part of «Jonas da Dorvelo»
#: and is not Jonas.
# The same words as `cogno_homeo.vocabulary.names`: THE, OF and AND, each in EN, PT and ES.
_PARTICLES = frozenset("a o as os e y da das de do dos del la las los the of and".split())

#: The kinds whose entries are people, or are named after one.
_KINDS_OF_PEOPLE = frozenset({Kind.PERSON, Kind.PROFESSIONAL, Kind.CLIENT})


@dataclass(frozen=True)
class Entry:
    """One thing a name may be, as the caller lists it, which is also the one that comes back: list what the
    asker may see (:func:`search_name`). ``id`` is compared by EQUALITY only, never in part and never by
    proximity. ``names`` is every name it is registered under, the one to show
    first. ``quals`` are registered facts people type beside a name to tell two apart (a class, a
    channel): a word typed that is one of them is set aside for THIS entry."""

    id: str = field(repr=False)
    names: "tuple[str, ...]" = field(repr=False)
    quals: "frozenset[str]" = field(default=frozenset(), repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.names, str) or isinstance(self.quals, str):
            raise TypeError("Entry.names and Entry.quals are collections of strings, not one string")


@dataclass(frozen=True)
class Policy:
    """What one caller's lookup may do. The default is the STRICTEST: the id or the whole name, and
    nothing is offered. Everything else is asked for by name, and a value outside the table is a
    ``ValueError``: a switch is armed by the literal ``True`` alone.

    * ``part``: the words typed are SOME of a registered name's («Dalmo» for «Dalmo Fidral»).
      ``"sure"`` CHOOSES WITHOUT ASKING the one entry that has them, but only for two words or more and with no number of
      the name left out: ONE word, or a number alone, is a question for every policy. It is unsafe where
      a stranger may share those words with somebody who is not listed.
    * ``contained``: a registered name of two words or more is inside a LONGER one typed. ``"sure"``
      CHOOSES WITHOUT ASKING too, and is unsafe for the same reason: the extra surname may be another person's.
    * ``written``: nothing matched, and the asker's own message (``said``) wrote ONE registered name
      where the query, which came through a translation, has another. A message also names people it is
      not for, so for entries that are ``people``, or of a ``kind`` that is, ``"sure"`` does not build: show
      the registered name and ask. For any other it is unsafe where a message names a thing it is not about.
    * ``cut``: offer what is as close as this (:func:`token_ratio`; ``CLOSE_NAME_MIN`` is the
      measured one). ``one_letter`` / ``same_sound``: offer them for a name typed as ONE word
      (:func:`one_letter_apart`, :func:`same_sound`). There is no value that ACTS on any of the
      three.
    * ``people``: the entries are PEOPLE. Two steps are about people's names and need it said, so that no
      other label (a group, a document, a product) is ever read by them: ``same_sound`` above, and
      ``titles``, words dropped from the FRONT of both names, whole words only («Dra. Serena»). Two titles
      that differ are a question.
    * ``kind_words``: the words people type to say WHAT they are naming («group», «class»). They are
      dropped from both ends of what was typed («the group Sales», «Sales group»), unless a label has
      every word typed: «Study Group» keeps its own.
    * ``siblings``: when nothing was found, say which entries have the same words and OTHER numbers
      («Class 2» and «Class 3» for «Class 4»). They come apart (:attr:`NameSearch.siblings`), never as
      options: none of them is what was typed.
    * ``max_options``: how many are offered. Two is the least, so that a list of one is never a tie
      cut short.
    * ``door``, ``kind``: constants of the caller for the record: a lower-case identifier and a
      :class:`Kind`. ``record_ids`` puts a digest of each id there (see :func:`search_name`)."""

    part: Reading = "no"
    contained: Reading = "no"
    written: Reading = "no"
    cut: Optional[float] = None
    one_letter: bool = False
    people: bool = False
    same_sound: bool = False
    titles: "frozenset[str]" = frozenset()
    kind_words: "frozenset[str]" = frozenset()
    siblings: bool = False
    max_options: int = 5
    door: str = ""
    kind: "Kind | str | None" = None
    record_ids: bool = False

    def __post_init__(self) -> None:
        for name in ("part", "contained", "written"):
            if getattr(self, name) not in get_args(Reading):
                raise ValueError(f"Policy.{name} is not one of {get_args(Reading)}")
        for name in ("one_letter", "people", "same_sound", "siblings", "record_ids"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"Policy.{name} is not a bool")
        if self.cut is not None and not (isinstance(self.cut, float) and LOWEST_CUT <= self.cut <= 1.0):
            raise ValueError(f"Policy.cut is not None or a float from {LOWEST_CUT} to 1.0")
        if not isinstance(self.max_options, int) or self.max_options < 2:
            raise ValueError("Policy.max_options is not an int of 2 or more")
        if not (isinstance(self.door, str) and re.fullmatch(r"(?:[a-z][a-z_]{0,31})?", self.door)):
            raise ValueError("Policy.door is not a lower-case identifier")
        for name in ("titles", "kind_words"):
            given = getattr(self, name)
            if isinstance(given, str):
                raise ValueError(f"Policy.{name} is a collection of words, not one string")
            words = [_name_words(text) for text in given]
            if any(len(w) != 1 for w in words):
                raise ValueError(f"Policy.{name} holds something that is not one word")
            object.__setattr__(self, name, frozenset(w[0] for w in words))
        if (self.titles or self.same_sound) and not self.people:
            raise ValueError("Policy.titles and Policy.same_sound are for entries that are people")
        if self.kind is not None:
            object.__setattr__(self, "kind", Kind(self.kind))
        if self.written == "sure" and (self.people or self.kind in _KINDS_OF_PEOPLE):
            raise ValueError("Policy.written is never «sure» for entries that are people")


@final
@dataclass(frozen=True, init=False)
class Chosen:
    """The ONE entry that was named: what a caller may act on. Its ``tier`` is one of :data:`SURE_TIERS`.

    Only :func:`search_name` makes one. The constructor, ``dataclasses.replace`` and a subclass raise a
    ``TypeError`` whatever the ``tier`` written, because a tier written by hand is how a look-alike
    would come to be acted on. Code that needs one (a test double) searches a list of one entry."""

    id: str = field(repr=False)
    label: str = field(repr=False)
    score: float
    tier: SureTier

    def __init__(self, *_args: NoReturn, **_fields: NoReturn) -> None:
        raise TypeError("a Chosen comes from search_name alone: offer a look-alike as an Option")

    def __init_subclass__(cls, **_kwargs: Any) -> None:
        raise TypeError("Chosen has no subclasses")


@dataclass(frozen=True)
class Option:
    """One entry to ASK about, under its registered ``label``. ``score`` says how alike the letters
    are and ``tier`` why it is here. The score is NOT a probability: 0.86 does not mean right 86
    times in 100."""

    id: str = field(repr=False)
    label: str = field(repr=False)
    score: float
    tier: "Union[SureTier, NearTier]"


@dataclass(frozen=True)
class Sibling:
    """An entry with the same words as what was typed and OTHER numbers or lone letters. It is for the
    sentence that says nothing was found, and it is not an :class:`Option`: it answers to nothing."""

    id: str = field(repr=False)
    label: str = field(repr=False)


@dataclass(frozen=True)
class NameSearch:
    """What :func:`search_name` found.

    * ``"sure"``: ``chosen`` is the one entry, and there is nothing to ask;
    * ``"ask"``: ``chosen`` is ``None`` and ``options`` holds who it may be, the most alike first. ONE
      option is still a question;
    * ``"none"``: nothing. Say so; do not list the directory. ``siblings`` holds the entries that differ
      by a number, for a policy that asks for them: «there is no Class 4; there are Class 2 and Class 3».

    The three cannot be mixed: a value that says otherwise does not build."""

    outcome: Outcome
    chosen: Optional[Chosen]
    options: "tuple[Option, ...]"
    record: "dict[str, Any]" = field(default_factory=dict, compare=False)
    siblings: "tuple[Sibling, ...]" = ()

    def __post_init__(self) -> None:
        if self.outcome not in get_args(Outcome):
            raise ValueError(f"NameSearch.outcome is not one of {get_args(Outcome)}")
        if (self.outcome == "sure") != isinstance(self.chosen, Chosen) or \
                (self.outcome != "sure" and self.chosen is not None) or \
                (self.outcome == "ask") != bool(self.options) or \
                (self.outcome != "none" and self.siblings):
            raise ValueError("NameSearch: «sure» has a Chosen, «ask» has options, «none» has neither, "
                             "and only «none» has siblings")


# What is written and not seen: the zero-width and directional marks, the soft hyphen, the variation
# selectors. A name pasted from a page or a phone brings them.
_INVISIBLE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u20dd-\u20e4"
    "\ufe00-\ufe0f\ufeff\U000e0000-\U000e0fff]")
#: The marks that make an ordinal of the number before them, «1ª», «1.º», «IIº», and the degree sign people
#: type for one. Read as the letters they look like, «1ª» would be «1A», which is another thing. After a
#: lone «C», «D» or «M» they are an abbreviation instead: «Cª», «Dª», «Mª».
_ORDINAL = re.compile("((?<=\\d)|(?<![^\\W_])(?:[ivxl]|[ivxlcdm]{2,}))[\\s.]*[ªº°ᵃᵒ]", re.IGNORECASE)
#: The same mark written in letters: «1a turma», «2.o andar», «3rd floor», «1ra clase», «2do grado». One letter
#: after a number is also how a code is written, «Turma 1A», so it is read both ways (:class:`_Text`).
_LETTER_ORDINAL = re.compile(
    r"(?<![^\W_])(?<!\d[.,])(\d+)[.\-]?([ao]s?|st|nd|rd|th|eme|e?re|er|[rdtvn][ao]|(?:(?<=7)|(?<=\b10))m[ao])"
    r"(?![^\W_])", re.IGNORECASE)
_APART_ORDINAL = re.compile(r"^(\W*\d+)\s+([ao])(?=\s+[^\W\d_]{2})", re.IGNORECASE)    # «1 a turma»
# What frames a name in a message, beside the punctuation `name_tokens` cuts at.
_FRAME = re.compile("[?!:;\"«»“”‘…*~`<>|{}¡¿\\[\\]]")
_LATIN = "a-z\u00df-\u00f6\u00f8-\u024f\u0259\u02b0-\u02ff\u1e00-\u1eff"
_LATIN_WORD = re.compile(f"[{_LATIN}]+")
#: A letter of a script that is not Latin, in folded text.
_OTHER_SCRIPT = re.compile(f"(?![{_LATIN}])[^\\W\\d_]")


def _is_accent(ch: str) -> bool:
    """Whether a combining mark is an ACCENT, which people leave out, and not part of the letter. The
    classes 7 to 9 and 84 to 199 spell the letter in their scripts: the voicing of a kana (は/ば), a
    virama, a Thai vowel. Dropping one of those reads another name."""
    c = unicodedata.combining(ch)
    return c != 0 and not (7 <= c <= 9 or 84 <= c <= 199)


#: A letter and the mark that makes it ANOTHER letter of its alphabet, typed on purpose: «ñ», «й».
_OWN_LETTERS = frozenset({("n", "\u0303"), ("\u0438", "\u0306")})


_Accents = dict[str, "Counter[frozenset[tuple[int, str]]]"]


def _accents(text: str) -> _Accents:
    """The runs of letters of ``text``, folded, and the ways each was written, counted: which accent is on
    which letter."""
    out: _Accents = {}
    for run in unicodedata.normalize("NFKD", _INVISIBLE.sub("", text.casefold())).split():
        letters, marks = "", set()
        for ch in run + " ":
            if _is_accent(ch):
                marks.add((len(letters), ch))
            elif ch.isalpha():
                letters += ch
            else:
                if letters:
                    out.setdefault(letters, Counter())[frozenset(marks)] += 1
                letters, marks = "", set()
    return out


def _accents_apart(typed: _Accents, label: str) -> bool:
    """Whether a word typed WITH accents (:func:`_accents`) has others in ``label``: «Vovó» for «Vovô». An
    accent that one of the two left out says nothing, «Vovo» or «Liçao», but for a letter of its own: «Cuña»
    is not «Cuna». Of a word that is there twice, what both wrote alike is set aside first."""
    def clash(word: str, mine: "frozenset[tuple[int, str]]", theirs: "frozenset[tuple[int, str]]") -> bool:
        return not (mine <= theirs or theirs <= mine) or any(
            (word[at - 1:at], mark) in _OWN_LETTERS for at, mark in mine - theirs)
    return any(clash(word, mine, theirs) for word, others in _accents(label).items() if word in typed
               for mine in typed[word] - others for theirs in others - typed[word])


# Where a number meets a letter inside a word: «300ml» is «300 ml», and «3B» is not «B3».
_NUMBER_EDGE = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")               # «1,5 L» is «1.5 L»
_NOT_ALNUM = re.compile(r"[\W_]+")
#: What is typed for something else: the plus of a keyboard of emoji, the sharp of a score, and two marks
#: that are no part of any name.
_LOOKS_LIKE = str.maketrans({"➕": "+", "♯": "#", "™": " ", "℠": " "})
#: A sign that belongs to the word before it, with a space between them or not: «Premium +», «C #».
_SIGN = re.compile("[+#%$€£]+")
#: A minus belongs to the number it touches: «Piso -1» is below «Piso 1». After a word or a space it is the
#: dash that separates, «Piso-1» and «Piso - 1», and only another reading says minus. «2026-03» has none.
_DASH = "[\\-\u2010-\u2015\u2212]"
_MINUS = re.compile(f"(?<![^\\W_])(?<!{_DASH}){_DASH}(?=\\d)")
_LOOSE_MINUS = re.compile(f"(?<!\\d){_DASH}\\s*(?=\\d)")
_ZEROS = re.compile(r"(\u2212?)0+(\d+)")
_PERCENT = re.compile(r"(?<=\d)\s+(?=%)")                   # «50 % off» is «50% off»
#: A word that is a NUMBER: it holds a digit, or it is a roman numeral up to XXXIX or a size (XS, XXL).
_NUMBER = re.compile(r".*\d.*|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})|x{1,4}[sl]", re.DOTALL)

#: A roman numeral of any size. Past XXXIX it may as well be a word («Mix», «Liv»), so it is no
#: :data:`_NUMBER` by itself, and only tells two names apart when both have one (:func:`_numerals`).
_ROMAN = re.compile("(?=..)m{0,4}(?:cm|cd|d?c{0,4})(?:xc|xl|l?x{0,4})(?:ix|iv|v?i{0,4})")
#: The numbers people spell out, one row for each, folded: DATA in Portuguese, Spanish and English, which
#: other languages are read without. The first word of a row stands for its number. «dos» is not here,
#: because it joins the words of a name.
_SPELLED_ROWS = """
um uma un uno one primeiro primero primer first; dois duas two segundo second;
tres three terceiro tercero third; quatro cuatro four quarto cuarto fourth; cinco five quinto fifth;
seis six sexto sixth;
sete siete seven setimo septimo seventh; oito ocho eight oitavo octavo eighth; nove nueve nine nono ninth;
dez diez ten decimo tenth; onze once eleven eleventh; doze doce twelve twelfth;
treze trece thirteen thirteenth;
quatorze catorze catorce fourteen fourteenth; quinze quince fifteen fifteenth;
dezesseis dezasseis dieciseis sixteen sixteenth; dezessete dezassete diecisiete seventeen seventeenth;
dezoito dieciocho eighteen eighteenth; dezenove dezanove diecinueve nineteen nineteenth;
vinte veinte twenty vigesimo twentieth; veintiuno; veintidos; veintitres; veinticuatro; veinticinco;
veintiseis; veintisiete; veintiocho; veintinueve; trinta treinta thirty trigesimo thirtieth;
quarenta cuarenta forty quadragesimo cuadragesimo fortieth; cinquenta cincuenta fifty quinquagesimo fiftieth;
sessenta sesenta sixty sexagesimo sixtieth; setenta seventy septuagesimo setuagesimo seventieth;
oitenta ochenta eighty octogesimo eightieth; noventa ninety nonagesimo ninetieth;
cem cento cien ciento hundred centesimo hundredth; duzentos doscientos; trezentos trescientos;
quatrocentos cuatrocientos; quinhentos quinientos; seiscentos seiscientos; setecentos setecientos;
oitocentos ochocientos; novecentos novecientos; mil thousand milesimo thousandth;
milhao milhoes millon millones million"""


def _number_words() -> "dict[str, str]":
    """Each spelling, with its plural and its feminine, and the word that stands for its number."""
    out: "dict[str, str]" = {}
    for row in (row.split() for row in _SPELLED_ROWS.split(";")):
        for word in row:
            stem = word.removesuffix("s").removesuffix("o")
            feminine = (stem + "a", stem + "as") if word.endswith(("o", "os")) else ()
            out.update(dict.fromkeys((word, word + "s", *feminine), row[0]))
    return out


_SPELLED = _number_words()


def _is_numeral(word: str) -> bool:
    """Whether a word is a number written in LETTERS."""
    return word in _SPELLED or bool(_ROMAN.fullmatch(word))


def _visible(text: Any) -> str:
    """Text as :func:`search_name` reads it: compatibility letters, no accent, nothing invisible, and an
    ordinal as its number."""
    plain = text if isinstance(text, str) else ""
    if plain.isascii():
        return plain
    plain = _ORDINAL.sub(r"\1", _INVISIBLE.sub("", plain)).translate(_LOOKS_LIKE)
    plain = unicodedata.normalize("NFKD", plain)
    return _INVISIBLE.sub("", "".join(ch for ch in plain if not _is_accent(ch)))


def _name_words(text: Any) -> "list[str]":
    """The words of a label for :func:`search_name`: :func:`name_tokens` for text a person TYPED. On
    ordinary names the two are the same words. Here what is invisible is dropped first, ``’`` is
    ``'``, an emoji and what frames a name in a message («*Serena*?») separate, a number and the
    letters glued to it are two words, «01» is «1», «1ª» is «1», a word with no letter and no digit is
    no word, and a mark that spells a letter stays (:func:`_is_accent`). A sign that belongs to a word
    stays too: «C++» is not «C», and «C ++» is «C++»."""
    return _Text(text).readings[0]


class _Text:
    """What somebody wrote, as words. ``readings`` holds the way it is read first and then the OTHER ways
    it may be read: «Premium + 2026» is «Premium» and «2026», or it is «Premium+» and «2026». What is found
    only by another reading is a question. ``signs`` are the signs the first reading dropped.

    «1a» is the NUMBER of what comes after it («1a turma») and a CODE at the end («turma 1a»), and the other
    way round it is only another reading. In the middle of what somebody typed, in capitals at its start or
    alone it may be either, and it is not ``certain``; nor is a text of more than :data:`MAX_SAID_WORDS`
    words that has another reading, which is read once. A capital at the end is a code («Turma 1A»), and so is
    any capital in a ``label``."""

    __slots__ = ("readings", "signs", "certain")

    def __init__(self, text: Any, label: bool = False) -> None:
        plain = _visible(text)
        if not plain.isascii():
            plain = plain.replace("’", "'").replace("ʼ", "'")
            plain = "".join(" " if unicodedata.category(ch) in ("So", "Sk") else ch for ch in plain)
        plain = _PERCENT.sub("", plain)
        texts, self.certain = _ordinals(plain, label)
        words, self.signs = _split(texts[0])
        self.readings = [words]
        signs, minus = (False, True) if _SIGN.search(plain) else (False,), \
            (False, True) if _LOOSE_MINUS.search(plain) else (False,)
        others = [*itertools.product(signs, minus, texts)][1:]
        if others and len(words) > MAX_SAID_WORDS:          # too long to be read twice: nobody is sure
            self.certain, others = False, []
        for ways in others:
            words = _split(ways[2], *ways[:2])[0]
            if words not in self.readings:
                self.readings.append(words)


def _ordinals(plain: str, label: bool) -> "tuple[list[str], bool]":
    """A visible text with each «1a» as its number, as the code it is written as, or both, the way it is read
    first at the front; and whether that one is certain."""
    if not label:
        plain = _APART_ORDINAL.sub(r"\1\2", plain)
    marks = list(_LETTER_ORDINAL.finditer(plain))
    if not marks:
        return [plain], True
    capital = any(m.group(2) in ("A", "O") for m in marks) and (label or plain != plain.upper())
    last = not _split(plain[marks[-1].end():])[0]
    if capital and (label or last):
        return [plain], True
    first = not last and not _split(plain[:marks[0].start()])[0]
    number = _LETTER_ORDINAL.sub(r"\1 ", plain)
    if first and not capital:
        return [number, plain], True
    return [plain, number], last


def _split(plain: str, glued: bool = False, minus: bool = False) -> "tuple[list[str], frozenset[str]]":
    """The words of a visible text, and the signs between two of them that are read as no part of either:
    «Mask + Comb». A sign after the last word belongs to it, and so do two together («C ++ course»). With
    ``glued``, every sign belongs to the word before it; with ``minus``, a dash before a number is a minus."""
    plain = _FRAME.sub(" ", plain.casefold())
    out: "list[str]" = []
    for run in plain.split() if "@" in plain else [plain]:
        if "@" in run:                                      # an address is one word, its neighbours not
            out.append(run)
        else:
            run = (_LOOSE_MINUS if minus else _MINUS).sub(" \u2212", run)
            run = _NUMBER_EDGE.sub(" ", _DECIMAL_COMMA.sub(".", run))
            out += _NAME_SEPARATORS.split(run)
    words: "list[str]" = []
    loose: "list[str]" = []                                 # the signs after the last of `words`
    dropped: "set[str]" = set()
    for w in (w.strip("'") for w in out):
        if _SIGN.fullmatch(w):
            loose.append(w)
        elif any(map(str.isalnum, w)):
            sign, loose = "".join(loose), []
            if glued and words and w[0] == "#":
                sign += "#"
            w = w.lstrip("#")
            if words and sign and (glued or len(sign) > 1):
                words[-1] += sign
            elif words and sign:
                dropped.add(sign)
            elif not words:
                w = sign.lstrip("#") + w                    # «+ Yard» is «+Yard», and «# promo» is «promo»
            words.append(_ZEROS.sub(r"\1\2", w) if _ZEROS.fullmatch(w) else w)
    if words:
        words[-1] += "".join(loose)
    return words, frozenset(dropped)


def _text(text: Any) -> str:
    """A whole label as one text: how a label with no word in it («🚀», «!!!») is compared, and which of
    two labels of the same words is shown first."""
    return " ".join(_visible(text).casefold().split())


def _emoji(text: Any) -> "frozenset[str]":
    plain = _visible(text)
    return frozenset() if plain.isascii() else frozenset(
        ch for ch in plain if unicodedata.category(ch) == "So")


def _marks(words: "list[str]", letters: int) -> "tuple[str, ...]":
    """The words that TELL two labels apart, in order: a number, in digits or in letters, and a word of at
    most ``letters`` letters. «Class 2» and «Class 3», «Team A» and «Team B» are two things, however
    alike the rest is. «de» and its like join words and tell nothing; alone, «a» may be the name of a
    team."""
    return tuple(w for w in words if _NUMBER.fullmatch(w) or _is_numeral(w)
                 or len(_NOT_ALNUM.sub("", w)) <= letters and (len(w) == 1 or w not in _PARTICLES))


def _in_order(some: "tuple[str, ...]", every: "tuple[str, ...]") -> bool:
    """Whether ``some`` appears in ``every`` in the same order: 03/04 is not a part of 04/03/2026."""
    rest = iter(every)
    return all(mark in rest for mark in some)


def one_letter_apart(a: str, b: str) -> bool:
    """Whether ONE slip of the keyboard turns a folded word into the other: a letter changed, added
    or missing, or two neighbours swapped. Equal words are not one letter apart. One pass."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    short, long = sorted((a, b), key=len)
    return short[i:] == long[i + 1:]


# Spellings of one sound in Portuguese names, most of them shared by Spanish and English ones. The
# key is DATA of that language: it reads a folded word of the letters a to z and nothing else.
_SPELLINGS = {"ph": "f", "th": "t", "sh": "x", "ch": "x", "qu": "k", "ck": "k", "w": "v", "y": "i",
              "z": "s", "h": "", "q": "k"}
_SPELLING = re.compile("ph|th|sh|ch|qu|ck|c(?=[eiy])|g(?=[eiy])|[cwyzhq]")
_TWICE = re.compile(r"(.)\1+")


def _spelled(match: "re.Match[str]") -> str:
    letters = match.group()
    if letters in _SPELLINGS:
        return _SPELLINGS[letters]
    soft = match.string[match.end():match.end() + 1] in ("e", "i", "y")
    return ("s" if soft else "k") if letters == "c" else "j"


def sound_key(word: str) -> str:
    """How a folded word SOUNDS, for comparing two spellings of one name: ``ph`` is ``f``, ``th``
    is ``t``, ``ch`` and ``sh`` are ``x``, ``qu``, ``ck`` and a hard ``c`` are ``k``, a soft ``c``
    and ``z`` are ``s``, a soft ``g`` is ``j``, ``w`` is ``v``, ``y`` is ``i``, ``h`` is silent, a
    doubled letter counts once and a final ``m`` is ``n``.

    ``""`` for a word it does not understand: any character outside a to z, so no rule of sound is
    invented for another script."""
    if not re.fullmatch("[a-z]+", word):
        return ""
    key = _TWICE.sub(r"\1", _SPELLING.sub(_spelled, word))
    return key[:-1] + "n" if key.endswith("m") else key


def same_sound(a: str, b: str) -> bool:
    """Whether two folded words are spellings of one sound (:func:`sound_key`). It is a reason to
    ASK: «Hana» and «Anna» sound the same and are two people."""
    key = sound_key(a)
    return bool(key) and key == sound_key(b)


class _Name:
    """One label as words: ``whole``, and ``bare`` without the titles at its front. ``order`` holds
    the marks (:func:`_marks`) whose ORDER is part of the name: numbers and lone letters. ``shown``:
    it is the name its entry is shown under. ``again``: how many times a word that it repeats is there.
    ``others``: the same label by its other readings (:class:`_Text`)."""

    __slots__ = ("whole", "bare", "core", "order", "emoji", "shown", "signs", "titles", "again",
                 "others", "text")

    def __init__(self, words: "list[str]", titles: "frozenset[str]", text: Any = "", shown: bool = False,
                 signs: "frozenset[str]" = frozenset(), others: "Iterable[list[str]]" = ()) -> None:
        self.text, self.emoji, self.shown, self.signs = text, _emoji(text), shown, signs
        self.others = [_Name(other, titles, text) for other in others]
        self.whole = frozenset(words)
        self.bare = _untitled(words, titles) or words      # a name made of titles is still a name
        self.titles = frozenset(words[:len(words) - len(self.bare)])
        self.core = frozenset(self.bare)
        self.again = {} if len(self.core) == len(self.bare) else {
            w: n for w, n in Counter(self.bare).items() if n > 1 and not _joins(w)}
        self.order = _marks(self.bare, 1)

    def sizes(self) -> "tuple[int, int]":
        """How many words, and how many without «de» and its like, which a translation drops."""
        return len(self.bare), sum(len(w) == 1 or w not in _PARTICLES for w in self.bare)

    def letters(self) -> "list[str]":
        """The words as proximity compares them: the first ones, cut short, and no sign counted."""
        return [(w if _OTHER_SCRIPT.search(w) else _NOT_ALNUM.sub("", w))[:MAX_WORD_CHARS]
                for w in self.bare[:MAX_NAME_WORDS]]

    def is_another(self, theirs: "tuple[str, ...]", letters: int) -> bool:
        """Whether what was asked is a DIFFERENT thing than this one, however alike. ``theirs`` are its
        marks, and one is a number this name has not, or each side has a short word (of at most
        ``letters``) the other has not. So are two numbers in letters that are not the same one: «Sixty» for
        «Sixty Six», «LVII» for «LVIII»; «first» and «one» are the same. More marks than this name has words
        is another thing too."""
        if not theirs or len(theirs) > len(self.bare):
            return bool(theirs)
        mine, asked = (Counter(_SPELLED.get(w, w) for w in marks)
                       for marks in (_marks(self.bare, letters), theirs))
        extra = asked - mine
        if any(_NUMBER.fullmatch(w) for w in extra) or (extra and mine - asked):
            return True
        numbers = [{w: n for w, n in marks.items() if _is_numeral(w)} for marks in (mine, asked)]
        return all(numbers) and numbers[0] != numbers[1]


class _Listed:
    """One entry of a lookup, with every name it was listed under: as one text, and as words."""

    __slots__ = ("id", "label", "names", "texts", "quals")

    def __init__(self, id_: str, label: str) -> None:
        self.id, self.label = id_, label
        self.names: "list[_Name]" = []
        self.texts: "set[str]" = set()
        self.quals: "set[str]" = set()


@dataclass(frozen=True)
class _Hit:
    score: float
    tier: "Union[SureTier, NearTier]"
    entry: _Listed
    firm: bool = True                                       # False: found, and never enough to act


def _choose(hit: _Hit) -> Chosen:
    """The one place where a :class:`Chosen` is made. It reads the hit again: a look-alike, one that was
    found and is not enough to act on, or an entry with no id to act on raises."""
    if hit.tier not in SURE_TIERS or not hit.firm or not hit.entry.id:
        raise ValueError("this entry is not chosen: offer it as an Option")
    one = object.__new__(Chosen)
    for name, value in (("id", hit.entry.id), ("label", hit.entry.label), ("score", hit.score),
                        ("tier", hit.tier)):
        object.__setattr__(one, name, value)
    return one


def _untitled(words: "list[str]", titles: "frozenset[str]") -> "list[str]":
    at = 0
    while at < len(words) and words[at] in titles:
        at += 1
    return words[at:]


def _listed(entries: Any, titles: "frozenset[str]") -> "list[_Listed]":
    """The entries, read once. An id listed twice is ONE entry with both names; an entry with no id
    stays apart from every other. What cannot be read raises and is named by its position: skipping
    it could turn two candidates into one."""
    out: "list[_Listed]" = []
    by_id: "dict[str, _Listed]" = {}
    for at, item in enumerate(entries or ()):
        names: "tuple[Any, ...]"
        quals: "Iterable[Any]" = ()
        if isinstance(item, Entry):
            id_, names, quals = item.id, tuple(item.names), item.quals
        elif isinstance(item, Candidate):
            id_, names = item.stable_id, (item.label,)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            id_, names = item[0], (item[1],)
        else:
            raise TypeError(f"entries[{at}] is not an Entry, a Candidate or an (id, name) pair")
        id_ = "" if id_ is None else id_
        names = tuple(n for n in names if n is not None)
        if not all(isinstance(text, str) for text in (id_, *names, *quals)):
            raise TypeError(f"entries[{at}] has an id, a name or a qualifier that is not a string")
        entry = by_id.get(id_) if id_ else None
        if entry is None:
            entry = _Listed(id_, names[0] if names else "")
            out.append(entry)
            if id_:
                by_id[id_] = entry
        for name in names:
            read = _Text(name, label=True)
            if _text(name):
                entry.texts.add(_text(name))
            if read.readings[0]:
                entry.names.append(_Name(read.readings[0], titles, name, name == entry.label, read.signs,
                                         read.readings[1:]))
        entry.quals.update(w for q in quals for w in _name_words(q))
    return out


def _beside(hits: "list[_Hit]", more: "list[_Hit]") -> "list[_Hit]":
    """The hits of ``more`` about entries that are not in ``hits``, each entry once."""
    found = {id(hit.entry) for hit in hits}
    return list({id(hit.entry): hit for hit in more if id(hit.entry) not in found}.values())


def _joins(word: str) -> bool:
    return len(word) > 1 and word in _PARTICLES             # «class A» keeps its A


def _readings(words: "list[str]", kinds: "frozenset[str]", used: "frozenset[str]"
              ) -> "list[list[str]]":
    """What was typed, and then the same without the words at its ends that say the KIND of thing, one
    at a time: «the group of Sales» is «group of Sales» and then «Sales».

    A number or a lone letter alone is no reading when some label uses that kind word (``used``): «class
    4» is then a class or nothing."""
    first = next((i for i, w in enumerate(words) if w not in _PARTICLES), 0)
    if words and words[first] not in kinds:                 # «a group …» loses its article, «A Night» none
        first = next((i for i, w in enumerate(words) if not _joins(w)), 0) if words[-1] in kinds else 0
    rest = words = words[first:]
    out = [words]
    while rest and (rest[0] in kinds or rest[-1] in kinds) and len(out) < MAX_NAME_WORDS:
        rest = rest[1:] if rest[0] in kinds else rest[:-1]
        while rest and _joins(rest[0]):
            rest = rest[1:]
        while rest and _joins(rest[-1]):
            rest = rest[:-1]
        only_marks = all(_NUMBER.fullmatch(w) or w in _SPELLED or len(w) < 3 for w in rest)
        if only_marks and (not rest or used & (frozenset(words) - frozenset(rest))):
            break
        out.append(rest)
    return out


class _Nearness:
    """How close each entry's letters are to the words typed, with the work counted."""

    def __init__(self, asked: _Name) -> None:
        self.wanted = asked.letters()
        self.one = self.wanted[0] if len(asked.bare) == 1 else ""
        self.sound = sound_key(self.one)
        self.work = 0
        self._letters = [None if _OTHER_SCRIPT.search(w) else list(Counter(w).items())
                         for w in self.wanted]

    def words_of(self, name: _Name) -> "list[str]":
        """The words of ``name`` to compare with. One word against «da» or «de» would compare a name
        with what joins two others."""
        return [w for w in name.letters() if w not in _PARTICLES] if self.one else name.letters()

    def bound(self, label: "list[str]") -> float:
        """The most :meth:`score` can be, from the letters the words share in ANY order: an alignment
        never matches more of them, so what this rules out needs no alignment."""
        total = 0.0
        for w, letters in zip(self.wanted, self._letters):
            best = 0.0
            for cand in label:
                both = len(w) + len(cand)
                self.work += both
                if w == cand:
                    best = 1.0
                elif letters is not None and 2.0 * min(len(w), len(cand)) / both > best:
                    shared = 0
                    for ch, n in letters:
                        shared += min(n, cand.count(ch))
                    best = max(best, 2.0 * shared / both)
            total += best
        return total / len(self.wanted)

    def score(self, label: "list[str]") -> "tuple[float, float]":
        """:func:`token_ratio`, except that a word with a letter of a script that is not Latin
        matches the same word or nothing: one letter of an Arabic or a Chinese name is much of it.
        And the ratio of the word typed that is LEAST like any of the label, joining words aside."""
        latin = [c for c in label if not _OTHER_SCRIPT.search(c)]
        total, least = 0.0, 1.0
        for w, letters in zip(self.wanted, self._letters):
            if letters is not None:
                self.work += sum(len(w) * len(c) for c in latin)
                ratio = token_ratio([w], latin)
            else:
                ratio = float(w in label)
            total += ratio
            if w not in _PARTICLES:
                least = min(least, ratio)
        return total / len(self.wanted), least

    def spelling(self, label: "list[str]", policy: Policy) -> "Optional[NearTier]":
        """The rule about ONE word typed that a word of ``label`` answers to. The word itself is
        ``close``: a caller that offers its slips and never acts on a part offers it too."""
        def fits(word: str) -> bool:
            # a word cut at the limit was longer: what follows may be another word
            return MIN_NEAR_LETTERS <= len(word) < MAX_WORD_CHARS and bool(_LATIN_WORD.fullmatch(word))
        if self.one and self.one in label:
            return "close"
        if not self.one or not fits(self.one):
            return None
        words = [w for w in label if fits(w)]
        if policy.one_letter and any(one_letter_apart(self.one, w) for w in words):
            return "one_letter"
        if policy.same_sound and self.sound and any(sound_key(w) == self.sound for w in words):
            return "same_sound"
        return None


@dataclass(frozen=True)
class _Near:
    """The entries offered by proximity, and the two best scores among ALL that were compared:
    ``None`` where there was none to compare."""

    hits: "tuple[_Hit, ...]" = ()
    top: Optional[float] = None
    second: Optional[float] = None
    capped: bool = False


def _near(asked: _Name, pool: "list[_Listed]", policy: Policy) -> _Near:
    if policy.cut is None and not policy.one_letter and not policy.same_sound:
        return _Near()
    near = _Nearness(asked)
    marks = _marks(asked.bare, 2)
    hits: "list[_Hit]" = []
    best: "list[float]" = []                                # the two best scores, the best first
    for entry in pool:
        here: "Optional[float]" = None
        offered: "Optional[_Hit]" = None
        for name in entry.names:
            if near.work > MAX_NEAR_WORK:
                return _Near(tuple(hits), *_two(best), capped=True)
            label = near.words_of(name)
            if not label:
                continue
            here = here or 0.0
            other = name.is_another(marks, 2)
            spelled = None if other else near.spelling(label, policy)
            bound = near.bound(label)
            if spelled is None and bound < (policy.cut or 1.0) and len(best) == 2 and bound <= best[1]:
                continue                                    # neither offered nor among the best two
            score, least = near.score(label)
            here = max(here, score)
            tier: "Optional[NearTier]" = spelled
            if (tier is None and not other and policy.cut is not None and score >= policy.cut
                    and (near.one or least >= MIN_NEAR_WORD)):
                tier = "close"
            if tier is not None and (offered is None or score > offered.score):
                offered = _Hit(score, tier, entry)
        if here is not None:
            best = sorted((*best, here), reverse=True)[:2]
        if offered is not None:
            hits.append(offered)
    return _Near(tuple(hits), *_two(best))


def _siblings(asked: _Name, pool: "list[_Listed]") -> "list[_Listed]":
    """The entries with the words of what was asked and other marks: «Class 2» for «Class 4»."""
    marks = frozenset(_marks(asked.bare, 2))
    words = asked.core - marks - _PARTICLES
    if not marks or not words:
        return []
    return [e for e in pool
            if any(n.core - frozenset(_marks(n.bare, 2)) - _PARTICLES == words for n in e.names)]


def _two(scores: "list[float]") -> "tuple[Optional[float], Optional[float]]":
    return (scores[0] if scores else None, scores[1] if len(scores) > 1 else None)


def _runs(words: "list[str]", lengths: "Iterable[int]") -> "set[tuple[str, ...]]":
    return {tuple(words[i:i + n]) for n in lengths for i in range(len(words) - n + 1)}


def _written(asked: _Name, text: Any, said: "list[list[str]]", pool: "list[_Listed]"
             ) -> "tuple[list[_Listed], bool]":
    """The entries whose name ``text`` wrote where the query has other words, and whether it wrote
    that ONE name and no other, by any of its readings (``said``, :class:`_Text`) and with no other accents.

    A name can also be CITED: «tell her that Dalmo Fidral is late». So the name written has as many
    words as the query (:meth:`_Name.sizes`) and no other number, and every word of the query that
    the asker typed is a word of it: a query they typed themselves is what they meant, however
    unknown. As in :func:`names_written_in`, a name inside a longer one that was also written loses."""
    names = {tuple(n.bare) for e in pool for n in e.names if len(n.bare) <= MAX_NAME_WORDS}
    lengths = {len(n) for n in names}
    found = {run for words in said for run in names & _runs(words, lengths)}
    found -= {run for n in found for run in _runs(list(n), range(1, len(n)))}
    typed = (asked.core & frozenset(w for words in said for w in words)) - _PARTICLES
    wrote = [e for e in pool if any(tuple(n.bare) in found for n in e.names)]

    def fits(name: _Name) -> bool:
        # two languages share the numbers and the lone letters of a name, not its short words
        return (tuple(name.bare) in found and typed <= name.core and not name.is_another(asked.order, 1)
                and any(a == b for a, b in zip(name.sizes(), asked.sizes())))
    accents = _accents(text) if wrote else {}
    return [e for e in wrote if any(map(fits, e.names))], len(wrote) == 1 and any(
        fits(n) and not _accents_apart(accents, n.text) for n in wrote[0].names)


def search_name(query: Any, entries: "Iterable[Any]", said: Any = "",
                policy: Policy = Policy()) -> NameSearch:
    """Which of ``entries`` a typed name is: THE one entry point, whatever is looked for. A person, a
    group, a document, a product, a course, a tag: nothing here assumes a person's name, and the two
    steps that are about one run only for a policy that says ``people``.

    ``entries`` are :class:`Entry`, :class:`Candidate` or plain ``(id, name)`` pairs. ``said`` is the
    asker's own message, for a ``query`` that came through a translation. ``policy`` is the caller's
    (:class:`Policy`), usually bound once with ``functools.partial``; without one only the id or the
    whole name counts and nothing is offered.

    The first rung that finds anything decides. Two entries on one rung are always a question, and so is an
    entry found by its id, or by a name other than the one it is shown under, when the words typed are in
    the name of another: the code «lia» of one person is not chosen in silence over somebody called Lia.

    1. the query IS an id; 2. the same words in any order, without titles and registered qualifiers;
    3. a part of one name; 4. one name inside what was typed; 5. the name the asker wrote; 6. the
    look-alikes, which are ONLY offered: no :class:`Chosen` is made from one.

    A number or a lone letter that differs is another thing on every rung: «Class 2» is never taken
    for «Class 3», nor offered in its place. What contradicts a name whose words were typed (another accent,
    title or emoji, a word that one side repeats), and what only another reading of the text finds («1a» as
    the number 1 and as the code 1A), is a question on every rung too, whatever the policy.

    It compares what it is GIVEN and nothing else. It knows no company, no scope and no permission, so the
    caller MUST list only the entries the asker may see, and MUST cut the list BEFORE the call. Cutting
    the answer is too late: an option or a sibling is shown, and a choice that became a question already
    says that somebody else is there. What comes back is always an entry of the list, by the ``id`` and
    the registered label it was given with, never by its position and never by a name the caller did not
    pass. An ``id`` that a person sees MUST be an opaque code: no position, no name, nothing about whom
    it is.

    ``record`` is the lookup in numbers and closed labels, for a trace: no query, name, message or
    id, whatever they were. With ``policy.record_ids`` each entry also carries twelve characters of
    a digest of its id, which is a PSEUDONYM and not a secret: whoever can guess the id can compute
    it. ``top`` and ``second`` are the two best scores compared, offered or not, so a «none» can be
    read; ``None`` is «not measured». Nothing here logs."""
    if not isinstance(policy, Policy):
        raise TypeError("policy is not a Policy")
    pool = _listed(entries, policy.titles)
    typed = query.strip() if isinstance(query, str) else ""
    read = _Text(typed)
    words = read.readings[0]
    asked = _Name(words, policy.titles, typed, signs=read.signs, others=read.readings[1:])
    near = _Near()

    def answer(hits: "Iterable[_Hit]" = (), take: Reading = "ask", capped: bool = False) -> NameSearch:
        """The answer of one rung. This is the only place that chooses (:func:`_choose`)."""
        ranked = sorted(hits, key=lambda hit: -hit.score)    # stable: a tie keeps the order given
        chosen: Optional[Chosen] = None
        if take == "sure" and len(ranked) == 1 and ranked[0].firm and ranked[0].entry.id:
            chosen = _choose(ranked[0])
        options = () if chosen else tuple(Option(h.entry.id, h.entry.label, h.score, h.tier)
                                          for h in ranked[:policy.max_options])
        outcome: Outcome = "sure" if chosen else "ask" if options else "none"
        others = _siblings(asked, pool) if policy.siblings and outcome == "none" else []
        top, second = ((near.top, near.second) if near.top is not None
                       else _two([h.score for h in ranked]))
        kind = policy.kind.value if isinstance(policy.kind, Kind) else None

        def line(match: "Union[Chosen, Option]") -> "dict[str, Any]":
            out: "dict[str, Any]" = {"score": round(match.score, 3), "tier": match.tier}
            return {"id": scope_digest(match.id), **out} if policy.record_ids else out

        return NameSearch(outcome, chosen, options, {
            "door": policy.door or None, "kind": kind,
            "from": None if not ranked else "said" if ranked[0].tier == "written" else "argument",
            "words": len(words), "pool": len(pool), "outcome": outcome,
            "tier": ranked[0].tier if ranked else None, "found": len(ranked), "shown": len(options),
            "top": None if top is None else round(top, 3),
            "second": None if second is None else round(second, 3), "cut": policy.cut,
            "options": [line(o) for o in options], "chosen": line(chosen) if chosen else None,
            "siblings": len(others), "capped": capped or near.capped},
            tuple(Sibling(e.id, e.label) for e in others[:policy.max_options]))

    def agrees(a: _Name, name: _Name) -> bool:
        """Whether nothing that was typed CONTRADICTS ``name``, whose words it has. One that does was found
        and is only asked about: another emoji than the label's («Launch 🎉» for «Launch 🚀»), a sign
        between two words that the label has not («Premium + 2026» for «Premium 2026»), another title («Dra.
        Serena» for «Prof. Serena»), a word that one of the two repeats («Lia Vuel Vuel» for «Lia Vuel»), and
        other accents («Vovó» for «Vovô»)."""
        return ((not asked.emoji or not name.emoji or asked.emoji == name.emoji)
                and asked.signs <= name.signs
                and (a.titles <= name.titles or name.titles <= a.titles)
                and all(a.again.get(w) == name.again.get(w) for w in a.again.keys() | name.again.keys()
                        if w in a.core and w in name.core)
                and (typed.isascii() or not _accents_apart(_accents(typed), name.text)))

    def same(tier: SureTier, fits: "Callable[[_Name, _Name, _Listed], bool]",
             enough: "Callable[[_Name, _Name, _Listed], bool]" = lambda _a, _n, _e: True,
             score: "Callable[[_Name, _Name], float]" = lambda _a, _n: 1.0) -> "list[_Hit]":
        """The entries of a rung of WHOLE words. ``fits`` and ``enough`` read what was asked, one name and its
        entry. One is not firm when what was typed is not ``enough`` for any of its names, when it does not
        agree (:func:`agrees`), or when only another reading of either side fits (:class:`_Text`): the name
        typed letter by letter is the name, however it is read."""
        hits: "list[_Hit]" = []
        for entry in pool:
            fit = [(a, n, a is asked and n is name) for name in entry.names for n in (name, *name.others)
                   for a in (asked, *asked.others) if fits(a, n, entry)]
            if fit:
                whole = text in entry.texts
                hits.append(_Hit(max(score(a, n) for a, n, _ in fit), tier, entry,
                                 any((whole or first and read.certain) and enough(a, n, entry) and agrees(a, n)
                                     for a, n, first in fit)))
        return hits

    def without_quals(a: _Name, name: _Name, entry: _Listed) -> "frozenset[str]":
        """What was typed, without the qualifiers of this entry that are no word of its name. Nothing
        when it has more words than the name and the qualifiers together."""
        if len(a.bare) > len(name.bare) + len(entry.quals):
            return frozenset()
        return a.core - (entry.quals - name.core)

    def is_name(a: _Name, name: _Name, entry: _Listed) -> bool:
        """Whether every word is the same, a title in front of either aside. Two entries that are, say
        «Serena Dorvelo» and «Dra. Serena Dorvelo», are two whoever typed one of them may mean, even
        when one was typed letter by letter."""
        if name.whole == a.whole and name.order == a.order:
            return True
        rest = without_quals(a, name, entry)
        return rest == name.core and tuple(m for m in a.order if m in rest) == name.order

    def is_part(a: _Name, name: _Name, entry: _Listed) -> bool:
        rest = without_quals(a, name, entry)                # all of them for «Report 10» and «Report 10/10»
        return (rest <= name.core and bool(rest - _PARTICLES)
                and _in_order(tuple(m for m in a.order if m in rest), name.order))

    def is_enough(a: _Name, name: _Name, entry: _Listed) -> bool:
        """Whether a part of ``name`` may be ACTED on: two words of it at least, that are not all numbers or
        short, and no number and no lone letter left out. «Dalmo» may be another Dalmo, «2» whatever has
        a 2, and «Class 1» is not «Class 1A»."""
        rest = without_quals(a, name, entry)
        said = [w for w in rest if not _joins(w)]
        return (1 < len(said) > len(_marks(said, 2))
                and len(name.order) == sum(mark in rest for mark in a.order))

    def is_inside(a: _Name, name: _Name, _entry: _Listed) -> bool:
        return name.core < a.core and len(name.core - _PARTICLES) >= 2 and _in_order(name.order, a.order)

    def is_shown(hit: _Hit) -> bool:
        """Whether an entry was found by the name it is shown under, and may be acted on."""
        return hit.firm and any(n.shown and is_name(asked, n, hit.entry) for n in hit.entry.names)

    code = [_Hit(1.0, "id", e) for e in pool if typed and e.id == typed]
    text = _text(typed)
    if typed and not words:                                 # with no word in it, the text is the name
        return answer(code + _beside(code, [_Hit(1.0, "words", e) for e in pool if text in e.texts]), "sure")
    used = frozenset(k for k in policy.kind_words if any(k in n.whole for e in pool for n in e.names))
    readings = _readings(words, policy.kind_words, used)
    # what was typed exactly as a name is registered has no other reading
    others = [] if any(n.text.strip() == typed for e in pool for n in e.names) else [
        _readings(other, policy.kind_words, used) for other in read.readings[1:]]
    longer: "list[_Hit]" = []                               # the labels that have every word of `kept`
    kept: Optional[_Name] = None
    for at, left in enumerate(readings):
        asked = _Name(left, policy.titles, typed, signs=read.signs, others=[o[at] for o in others if at < len(o)])
        hits = same("words", is_name)
        if hits:
            hits.sort(key=lambda hit: (text not in hit.entry.texts, not hit.firm))    # the one typed as it is, first
            hits = code + _beside(code, hits)
            if len(hits) == 1 and not is_shown(hits[0]):
                longer += same("part", is_part)
            # «study group» is the group Study, unless a «Study Group of Finance» is there too
            longer = _beside(hits, longer)
            return answer(hits + (longer if policy.part != "no" else []), "ask" if longer else "sure")
        if len(readings) > 1 and not longer:
            every = frozenset(w for w in left if not _joins(w))
            longer = same("part", lambda _a, n, _e: every <= n.whole)
            kept = asked if longer else None
    if code:                                                # and what is read is the shortest reading
        longer = _beside(code, same("part", is_part))
        return answer(code + (longer if policy.part != "no" else []), "ask" if longer else "sure")
    asked = kept or asked
    core = asked.core
    if any(core <= idle for idle in (policy.titles, policy.kind_words, _PARTICLES)):
        return answer()                                     # «Dr.», «group» and «de» name nobody alone
    if policy.part != "no":
        hits = same("part", is_part, is_enough)
        if hits:
            return answer(hits, policy.part)
    if policy.contained != "no" and len(asked.bare) <= MAX_NAME_WORDS:
        # a number or a lone letter more is «Class 3 B» for «Class 3»: enough to ask
        hits = same("contained", is_inside, lambda a, n, _e: len(n.order) == len(a.order),
                    lambda a, n: len(n.core) / len(a.core))
        if hits:
            return answer(hits, policy.contained)

    said_words = _Text(said).readings if policy.written != "no" else [[]]
    too_long = len(said_words[0]) > MAX_SAID_WORDS
    wrote, alone = ([], False) if too_long else _written(asked, said, said_words, pool)
    near = _near(asked, pool, policy)
    if wrote:
        # The query may also be a slip for somebody ELSE's name: then neither is what was meant
        # for certain, and both are asked about.
        named = set(map(id, wrote))
        also = [h for h in near.hits if id(h.entry) not in named]
        sure = alone and not also and not near.capped
        return answer([*(_Hit(1.0, "written", e) for e in wrote), *also],
                      policy.written if sure else "ask")
    return answer(near.hits, capped=too_long)
