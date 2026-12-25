"""cogno_engram.testing.name_cases — one corpus of typed names that EVERY lookup by name passes.

An application finds a person in one place, a group, a document or a product in another. The corpus
says what the answer to a typing is, once, for all of them: :data:`NAME_CASES` is about people and
rooms, :data:`LABEL_CASES` about everything else that has a name. A door runs
it with its own policy, and may differ from another door only where the policy says so::

    from functools import partial
    from cogno_engram.names import Policy, search_name
    from cogno_engram.testing.name_cases import CASE_TITLES, failures

    policy = Policy(part="ask", cut=0.85, one_letter=True, people=True, titles=CASE_TITLES)
    assert failures(partial(search_name, policy=policy), policy) == []

A door that wraps the search in something of its own passes that callable instead: it is called as
``door(typed, entries, said=...)`` and read by attribute (``outcome``, ``chosen``, ``options``, and the
``id`` and ``label`` of each). The ``label`` is what the door SHOWS, and it is the registered name.

**The answers are written by hand**, rung by rung, and :meth:`NameCase.expected` only picks the first
rung the policy has on. They are not taken from the function under test. Every name is invented."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from cogno_engram.names import CLOSE_NAME_MIN, Entry, Policy

__all__ = ["CASE_TITLES", "CASE_KINDS", "CASE_POLICY", "LABEL_POLICY", "Near", "NameCase", "NAME_CASES",
           "LABEL_CASES", "ALL_CASES", "failures"]

#: The titles the corpus types, folded. A door whose policy leaves one of them out is not asked the
#: cases that need it (:attr:`NameCase.titled`).
CASE_TITLES = frozenset({"dr", "dra", "prof", "professora"})

#: The words of the corpus that say what kind of thing is named (:attr:`NameCase.kinded`).
CASE_KINDS = frozenset({"group", "document"})

#: A policy with every rung on, and what :func:`failures` expects of a door that names none: the whole name
#: is chosen, and all the rest is asked about. A door that acts on less says so by passing its own.
CASE_POLICY = Policy(part="ask", contained="ask", written="ask", cut=CLOSE_NAME_MIN,
                     one_letter=True, people=True, same_sound=True, titles=CASE_TITLES)

#: A policy for things that are not people, which most often share words: a part of a label asks.
LABEL_POLICY = Policy(part="ask", contained="ask", written="ask", cut=CLOSE_NAME_MIN, one_letter=True,
                      kind_words=CASE_KINDS, siblings=True)


@dataclass(frozen=True)
class Near:
    """An entry that looks like the name typed: the ratio of its letters, to three places, and the
    rules about one word it also answers to (``one_letter``, ``same_sound``). ONE word typed that
    is a word of the name answers to both (:func:`_word`)."""

    id: str
    score: float
    rules: str = ""


@dataclass(frozen=True)
class NameCase:
    """One typing and who it is. Each rung holds the ids it finds, and is read only when the ones
    before it are empty or off. ``near`` lists every entry whose letters score 0.70 or more, except
    the ones in ``apart``: alike as they are, a number, a short word or a word like none of theirs makes
    them ANOTHER thing, and no policy offers them as a look-alike. ``doubt``: what was typed differs by a
    number, a lone letter or an emoji, or leaves one out, or is ONE word of a longer name: enough to ask and
    never to act. ``coded``: found by its id, or by a name it is not shown under, with the words typed in
    the name of somebody else, who is in ``part``: always asked about, and beside ``part`` when the policy
    reads parts. ``siblings``: the entries with the same words and other numbers, for when nothing is
    found."""

    name: str
    family: str
    typed: str
    entries: "tuple[Entry, ...]"
    said: str = ""
    titled: bool = False
    kinded: bool = False
    doubt: bool = False
    exact: "tuple[str, ...]" = ()
    coded: "tuple[str, ...]" = ()
    part: "tuple[str, ...]" = ()
    contained: "tuple[str, ...]" = ()
    written: "tuple[str, ...]" = ()
    near: "tuple[Near, ...]" = ()
    apart: "tuple[str, ...]" = ()
    siblings: "tuple[str, ...]" = ()

    def expected(self, policy: Policy) -> "Optional[tuple[str, frozenset[str]]]":
        """``(outcome, ids)`` under ``policy``, or ``None`` when it does not have the titles, or the
        kind words, that this case types."""
        if (self.titled and not CASE_TITLES <= policy.titles) or \
                (self.kinded and not CASE_KINDS <= policy.kind_words):
            return None
        near = {n.id for n in self.near
                if (policy.cut is not None and n.score >= policy.cut)
                or (policy.one_letter and "one_letter" in n.rules)
                or (policy.same_sound and "same_sound" in n.rules)}
        for ids, take in ((self.exact, "sure"), (self.coded, "ask"), (self.part, policy.part),
                          (self.contained, policy.contained), (self.written, policy.written)):
            if not ids or take == "no":
                continue
            found = set(ids) | (near if ids is self.written else set())
            if ids is self.coded and policy.part != "no":
                found |= set(self.part)
            sure = take == "sure" and len(found) == 1 and "" not in found and not self.doubt
            return "sure" if sure else "ask", frozenset(found)
        return ("ask", frozenset(near)) if near else ("none", frozenset())


def _word(id_: str) -> Near:
    """The entry that HAS the one word typed: whatever offers a slip of a word offers the word."""
    return Near(id_, 1.0, "one_letter same_sound")


def _people(*names: str) -> "tuple[Entry, ...]":
    return tuple(Entry(f"p{at}", (name,)) for at, name in enumerate(names, 1))


_STAFF = _people("Serena Dorvelo", "Dalmo Fidral", "Otília Bravudim", "Jonas Zolvuk")
_ANE = _people("Ane Talverne", "André Talverne")
_ANDRE = _ANE[1:]
_ROOMS = _people("Compras", "Logística", "Obras Norte", "Obras Sul")
_ARTS = _people("Pintura", "Escultura", "Pintura em Tela")
_TITLED = _people("Serena Dorvelo", "Dra. Serena Dorvelo", "Dalmo Fidral")
_TWINS = (Entry("t1", ("Rosa Zolvuk",), frozenset({"morning"})),
          Entry("t2", ("Rosa Zolvuk",), frozenset({"evening"})))

NAME_CASES: "tuple[NameCase, ...]" = (
    # ── the same words ──
    NameCase("the name as registered", "same words", "Serena Dorvelo", _STAFF, exact=("p1",)),
    NameCase("no accent", "same words", "Otilia Bravudim", _STAFF, exact=("p3",)),
    NameCase("an accent nobody registered", "same words", "Sérena Dorvelo", _STAFF, exact=("p1",)),
    # ── two accents that contradict are two names; one that somebody left out says nothing ──
    NameCase("another accent on the same letter", "contradictory accents", "Vovó", _people("Vovô"),
             exact=("p1",), doubt=True),
    NameCase("another accent, and a longer name with the one typed", "contradictory accents", "Vovó",
             _people("Vovô", "Vovó Dorvelo"), coded=("p1",), part=("p2",)),
    NameCase("neither accent typed", "contradictory accents", "vovo", _people("Vovô"), exact=("p1",)),
    NameCase("the accent and its rival", "contradictory accents", "Vovó", _people("Vovô", "Vovó"),
             exact=("p1", "p2")),
    NameCase("the accent on another letter, in Spanish", "contradictory accents", "jardín publicó",
             _people("Jardín Público"), exact=("p1",), doubt=True),
    NameCase("other accents, in French", "contradictory accents", "La Pêche", _people("La Péché"),
             exact=("p1",), doubt=True),
    NameCase("a word in two ways, one of them another", "contradictory accents", "Vovó Vovó",
             _people("Vovó Vovô"), exact=("p1",), doubt=True),
    NameCase("a word three times, one of them another", "contradictory accents", "Vovó Vovó Vovô",
             _people("Vovó Vovô Vovô"), exact=("p1",), doubt=True),
    NameCase("a word in the same two ways", "contradictory accents", "Cuña Cuna", _people("Cuna Cuña"),
             exact=("p1",)),
    NameCase("one accent of two", "contradictory accents", "liçao", _people("Lição"), exact=("p1",)),
    NameCase("one accent on each side", "contradictory accents", "Lía Dorvelo", _people("Lia Dörvelo"),
             exact=("p1",)),
    NameCase("an accent typed as two marks", "contradictory accents", "Vovo\u0301", _people("Vovó"),
             exact=("p1",)),
    NameCase("an eñe typed, and none registered", "contradictory accents", "Cuña", _people("Cuna"),
             exact=("p1",), doubt=True),
    NameCase("an eñe registered, and none typed", "contradictory accents", "cuna", _people("Cuña"),
             exact=("p1",)),
    NameCase("a Cyrillic letter of its own", "contradictory accents", "чай", _people("Чаи"),
             exact=("p1",), doubt=True),
    NameCase("another case", "same words", "DALMO fidral", _STAFF, exact=("p2",)),
    NameCase("another order", "same words", "Fidral Dalmo", _STAFF, exact=("p2",)),
    NameCase("a hyphen for the space", "same words", "Dalmo-Fidral", _STAFF, exact=("p2",)),
    NameCase("underscores", "same words", "jonas_zolvuk", _STAFF, exact=("p4",)),
    NameCase("framed as in a message", "same words", " *Serena  Dorvelo*? ", _STAFF, exact=("p1",)),
    NameCase("the apostrophe of a phone", "same words", "Lia D’Orvane", _people("Lia D'Orvane"),
             exact=("p1",)),
    NameCase("another name of the same entry", "aliases", "Tila",
             (Entry("a1", ("Otília Bravudim", "Tila")), Entry("a2", ("Jonas Zolvuk",))), exact=("a1",)),
    NameCase("one entry listed twice", "same words", "Jonas Zolvuk",
             (Entry("p1", ("Jonas Zolvuk",)), Entry("p1", ("Zolvuk Jonas",))), exact=("p1",)),
    NameCase("two people of one name", "same words", "jonas zolvuk",
             _people("Jonas Zolvuk", "Jonas Zolvuk"), exact=("p1", "p2")),
    NameCase("two people an accent apart", "same words", "Tais Zolvuk",
             _people("Taís Zolvuk", "Tais Zolvuk"), exact=("p1", "p2")),
    NameCase("an entry with no id", "no id", "Jonas Zolvuk", (Entry("", ("Jonas Zolvuk",)),),
             exact=("",)),
    # ── what is written and not seen, and other forms of a letter ──
    NameCase("a zero-width space inside", "unicode", "Ser\u200bena\u2060 Dorvelo", _STAFF, exact=("p1",)),
    NameCase("a soft hyphen registered", "unicode", "Dalmo Fidral", _people("Dal\u00admo Fidral"),
             exact=("p1",)),
    NameCase("combining marks", "unicode", "Oti\u0301lia Bravudim", _STAFF, exact=("p3",)),
    NameCase("full-width letters", "unicode", "Ｄａｌｍｏ Fidral", _STAFF, exact=("p2",)),
    NameCase("a flower in the name", "unicode", "Serena Dorvelo 🌸", _STAFF, exact=("p1",)),
    # ── titles ──
    NameCase("a title with a dot", "titles", "Dra. Serena Dorvelo", _STAFF, titled=True, exact=("p1",)),
    NameCase("two titles", "titles", "Prof. Dr. Dalmo Fidral", _STAFF, titled=True, exact=("p2",)),
    NameCase("the title is registered", "titles", "Dalmo Fidral", _people("Dr. Dalmo Fidral"),
             titled=True, exact=("p1",)),
    NameCase("a title in front of a first name", "titles", "Professora Serena", _STAFF, titled=True,
             part=("p1",), doubt=True, near=(_word("p1"),)),
    NameCase("a title in front of a slip", "titles", "Dr Dalno", _STAFF, titled=True,
             near=(Near("p2", 0.8, "one_letter"),)),
    NameCase("a code made of a title and a name", "titles", "dr_dalmo_fidral", _STAFF, titled=True,
             exact=("p2",)),
    NameCase("the same name with a title and without", "titles", "Serena Dorvelo", _TITLED, titled=True,
             exact=("p1", "p2")),
    NameCase("the title of one of two", "titles", "Dra. Serena Dorvelo", _TITLED, titled=True,
             exact=("p1", "p2")),
    NameCase("a title neither has", "titles", "Prof. Dorvelo Serena", _TITLED, titled=True,
             exact=("p1", "p2")),
    NameCase("a title alone", "titles", "Dra.", _people("Dra. Serena Dorvelo"), titled=True),
    NameCase("a title that is the whole name", "titles", "professora",
             _people("Professora", "Professora Serena"), titled=True, exact=("p1",)),
    NameCase("another title than the registered one", "contradictory titles", "Dra. Serena Dorvelo",
             _people("Prof. Serena Dorvelo"), titled=True, exact=("p1",), doubt=True),
    NameCase("the title of another gender", "contradictory titles", "Dr. Serena Dorvelo",
             _people("Dra. Serena Dorvelo"), titled=True, exact=("p1",), doubt=True),
    NameCase("one title of two", "contradictory titles", "Prof. Dalmo Fidral",
             _people("Prof. Dr. Dalmo Fidral"), titled=True, exact=("p1",)),
    NameCase("two titles, one of them another", "contradictory titles", "Prof. Dra. Serena Dorvelo",
             _people("Prof. Dr. Serena Dorvelo"), titled=True, exact=("p1",), doubt=True),
    # ── a word that is repeated is part of the name ──
    NameCase("a surname typed twice", "repeated words", "Lia Vuel Vuel", _people("Lia Vuel"),
             exact=("p1",), doubt=True),
    NameCase("a surname registered twice", "repeated words", "Lia Vuel", _people("Lia Vuel Vuel"),
             exact=("p1",), doubt=True),
    NameCase("a surname twice on both sides", "repeated words", "lia vuel vuel", _people("Lia Vuel Vuel"),
             exact=("p1",)),
    NameCase("a surname twice, and two people", "repeated words", "Lia Vuel Vuel",
             _people("Lia Vuel", "Lia Vuel Vuel"), exact=("p1", "p2")),
    NameCase("the word that joins, twice", "repeated words", "Lia da Vuel Dorvelo",
             _people("Lia da Vuel da Dorvelo"), exact=("p1",)),
    NameCase("Ane is not André", "short names", "Ane Talverne", _ANE, exact=("p1",)),
    NameCase("the other person is not registered", "short names", "Ane Talverne", _ANDRE,
             near=(Near("p2", 0.875),)),
    NameCase("nor is one short word", "short names", "Ane", _ANDRE, near=(Near("p2", 0.75),)),
    NameCase("San is not Sandra", "short names", "San Talverne", _people("Sandra Talverne"),
             apart=("p1",)),
    NameCase("Aiana is not Adriana", "short names", "Aiana", _people("Adriana Zolvuk"),
             near=(Near("p1", 0.833),)),
    # ── ids ──
    NameCase("an id", "ids", "p3", _STAFF, exact=("p3",)),
    NameCase("an id over somebody of that name", "ids", "ana",
             (Entry("ana", ("Jonas Zolvuk",)), Entry("x9", ("Ana",))), exact=("ana", "x9")),
    NameCase("an id that is a word of somebody's name", "ids", "lia",
             (Entry("lia", ("Jonas Zolvuk",)), Entry("x9", ("Lia Dorvelo",))), coded=("lia",), part=("x9",)),
    NameCase("an id that is also the name shown", "ids", "Lia",
             (Entry("Lia", ("Lia",)), Entry("x9", ("Lia Dorvelo",))), exact=("Lia",)),
    NameCase("another name of one, a word of somebody's name", "aliases", "Tila",
             (Entry("a1", ("Otília Bravudim", "Tila")), Entry("a2", ("Tila Zolvuk",))), coded=("a1",),
             part=("a2",)),
    NameCase("another name of one, the name of somebody", "aliases", "Tila",
             (Entry("a1", ("Otília Bravudim", "Tila")), Entry("a2", ("Tila",))), exact=("a1", "a2")),
    NameCase("a piece of an id", "ids", "acct", (Entry("acct-4471", ("Jonas Zolvuk",)),)),
    NameCase("an id one letter off", "ids", "acct-4472", (Entry("acct-4471", ("Jonas Zolvuk",)),)),
    # ── a part of the name: one word of it is a question, whoever asks ──
    NameCase("a first name only one has", "part", "Serena", _STAFF, part=("p1",), doubt=True,
             near=(_word("p1"),)),
    NameCase("a surname only one has", "part", "fidral", _STAFF, part=("p2",), doubt=True,
             near=(_word("p2"),)),
    NameCase("two words of a longer name", "part", "Lia Corbane", _people("Lia Noronte Corbane", "Lia Vuel"),
             part=("p1",), near=(Near("p1", 1.0),)),
    NameCase("a number alone", "part", "2", _people("Dalmo Fidral 2", "Serena Dorvelo"), part=("p1",),
             doubt=True, near=(_word("p1"),)),
    NameCase("a surname two have", "part", "Talverne", _ANE, part=("p1", "p2"),
             near=(_word("p1"), _word("p2"))),
    NameCase("a short name beside its neighbour", "part", "Ane", _ANE, part=("p1",), doubt=True,
             near=(_word("p1"), Near("p2", 0.75))),
    NameCase("a word two rooms share", "part", "obras", _ROOMS, part=("p3", "p4"),
             near=(_word("p3"), _word("p4"))),
    NameCase("the word that joins a name", "part", "da", _people("Jonas da Dorvelo")),
    # ── more than the name ──
    NameCase("a surname more than registered", "contained", "Dalmo Quilante Fidral", _STAFF,
             contained=("p2",), apart=("p2",)),
    NameCase("two names inside a longer one", "contained", "Lia Noronte Corbane Vuel",
             _people("Lia Corbane", "Lia Noronte Corbane"), contained=("p1", "p2"),
             apart=("p1", "p2")),
    NameCase("one registered word inside", "contained", "Pintura Moderna", _people("Pintura")),
    # ── registered qualifiers ──
    NameCase("two people of one name, told apart", "qualifiers", "Rosa Zolvuk (Morning)", _TWINS,
             exact=("t1",)),
    NameCase("two people of one name, not told apart", "qualifiers", "Rosa Zolvuk", _TWINS,
             exact=("t1", "t2")),
    NameCase("a first name and a qualifier", "qualifiers", "Rosa, Evening", _TWINS, part=("t2",), doubt=True),
    # ── one wrong letter in one word ──
    NameCase("a letter changed", "one letter", "Serina", _STAFF,
             near=(Near("p1", 0.833, "one_letter"),)),
    NameCase("a letter missing", "one letter", "Dalm", _STAFF, near=(Near("p2", 0.889, "one_letter"),)),
    NameCase("a letter more", "one letter", "Jonnas", _STAFF,
             near=(Near("p4", 0.909, "one_letter same_sound"),)),
    NameCase("two neighbours swapped", "one letter", "Dlamo", _STAFF,
             near=(Near("p2", 0.8, "one_letter"),)),
    NameCase("a slip in the surname", "one letter", "Zolvuc", _STAFF,
             near=(Near("p4", 0.833, "one_letter same_sound"),)),
    NameCase("a slip in a room", "one letter", "Conpras", _ROOMS,
             near=(Near("p1", 0.857, "one_letter"),)),
    NameCase("the singular of a room", "one letter", "Compra", _ROOMS,
             near=(Near("p1", 0.923, "one_letter"),)),
    NameCase("a slip in another name of the entry", "aliases", "Tilla",
             (Entry("a1", ("Otília Bravudim", "Tila")), Entry("a2", ("Jonas Zolvuk",))),
             near=(Near("a1", 0.889, "one_letter same_sound"),)),
    NameCase("two people one letter away", "one letter", "Marina",
             _people("Marino Zolvuk", "Marine Vuel", "Jonas Fidral"),
             near=(Near("p1", 0.833, "one_letter"), Near("p2", 0.833, "one_letter"))),
    NameCase("four people one letter away", "one letter", "Lucia",
             _people("Lucio Zolvuk", "Lucia-Ane Vuel", "Lusia Dorvelo", "Lucca Fidral", "Lucix Orvane",
                     "Lucea Bravudim", "Luzia Talverne"),
             part=("p2",), doubt=True,
             near=(Near("p1", 0.8, "one_letter"), _word("p2"), Near("p3", 0.8, "one_letter same_sound"),
                   Near("p4", 0.8, "one_letter"), Near("p5", 0.8, "one_letter"),
                   Near("p6", 0.8, "one_letter"), Near("p7", 0.8, "one_letter same_sound"))),
    NameCase("seven people one letter away", "one letter", "Lucia",
             _people("Lucio Zolvuk", "Lusia Dorvelo", "Lucca Fidral", "Lucix Orvane", "Lucea Bravudim",
                     "Luzia Talverne", "Ducia Vuel"),
             near=(Near("p1", 0.8, "one_letter"), Near("p2", 0.8, "one_letter same_sound"),
                   Near("p3", 0.8, "one_letter"), Near("p4", 0.8, "one_letter"),
                   Near("p5", 0.8, "one_letter"), Near("p6", 0.8, "one_letter same_sound"),
                   Near("p7", 0.8, "one_letter"))),
    NameCase("two letters wrong", "two letters", "Sirina", _STAFF),
    NameCase("two letters wrong in a room", "two letters", "Cunpras", _ROOMS, near=(Near("p1", 0.714),)),
    NameCase("a slip in a full name", "two words", "Serina Dorvelo", _STAFF, near=(Near("p1", 0.917),)),
    NameCase("a slip in each word", "two words", "Jonaz Zolvuc", _STAFF, near=(Near("p4", 0.817),)),
    # ── two people whose names are neighbours ──
    NameCase("Rafael is not Rafaela", "neighbours", "Rafael", _people("Rafaela Zolvuk"),
             near=(Near("p1", 0.923, "one_letter"),)),
    NameCase("Luis is not Luisa", "neighbours", "Luis Zolvuk", _people("Luisa Zolvuk"),
             near=(Near("p1", 0.944),)),
    NameCase("each neighbour is themselves", "neighbours", "Luisa", _people("Luis Vuel", "Luisa Zolvuk"),
             part=("p2",), doubt=True, near=(Near("p1", 0.889, "one_letter"), _word("p2"))),
    NameCase("Marcos is not the plural of Marco", "neighbours", "Marcos Zolvuk", _people("Marco Zolvuk"),
             near=(Near("p1", 0.955),)),
    NameCase("Marcos is not Marcus", "neighbours", "Marcos", _people("Marcus Vuel"),
             near=(Near("p1", 0.833, "one_letter"),)),
    NameCase("Paulo is not Paula", "neighbours", "Paulo", _people("Paula Vuel"),
             near=(Near("p1", 0.8, "one_letter"),)),
    # ── names too short to be near ──
    NameCase("three letters, one of them another", "short names", "Ana", _people("Ane Zolvuk")),
    NameCase("three letters inside a name", "short names", "Ana", _people("Mariana Zolvuk")),
    NameCase("three letters and their sound", "short names", "Ely", _people("Eli Zolvuk")),
    # ── the same sound ──
    NameCase("ph and f", "same sound", "Raphael", _people("Rafael Zolvuk"),
             near=(Near("p1", 0.769, "same_sound"),)),
    NameCase("k and qu", "same sound", "Keila", _people("Queila Vuel"),
             near=(Near("p1", 0.727, "same_sound"),)),
    NameCase("th and t", "same sound", "Thais", _people("Taís Vuel"),
             near=(Near("p1", 0.889, "one_letter same_sound"),)),
    NameCase("c and s, twice", "same sound", "Sesilia", _people("Cecília Vuel"),
             near=(Near("p1", 0.714, "same_sound"),)),
    NameCase("g and j", "same sound", "lojistica", _ROOMS,
             near=(Near("p2", 0.889, "one_letter same_sound"),)),
    NameCase("one sound, two people", "same sound", "Hana", _people("Anna Zolvuk", "Jonas Vuel"),
             near=(Near("p1", 0.75, "same_sound"),)),
    # ── the name the asker wrote ──
    NameCase("the query was translated", "written", "painting", _ARTS, said="quanto custa a pintura?",
             written=("p1",)),
    NameCase("the asker wrote two", "written", "arts", _ARTS, said="pintura ou escultura?",
             written=("p1", "p2")),
    NameCase("the longer name written wins", "written", "canvas in paint", _ARTS,
             said="a de pintura em tela", written=("p3",)),
    NameCase("a name only cited", "written", "Zenilda Karpone", _STAFF,
             said="avise a Zenilda Karpone que a Serena Dorvelo faltou"),
    NameCase("a name cited beside one nobody registered", "written", "Zenild Karpon", _STAFF,
             said="avise a Zenilda Karpone que a Serena Dorvelo faltou", written=("p1",)),
    NameCase("a name of another length", "written", "cleaning", _STAFF,
             said="chame a limpeza, a Serena Dorvelo pediu"),
    NameCase("the query is a slip for somebody else", "written", "Serina Dorvelo", _STAFF,
             said="avise que o Dalmo Fidral chegou", written=("p2",), near=(Near("p1", 0.917),)),
    # ── other scripts: the whole word, or nothing ──
    NameCase("an Arabic name with its vowels", "scripts", "كَرِيم دورفيلو", _people("كريم دورفيلو"),
             exact=("p1",)),
    NameCase("an Arabic name one letter away", "scripts", "كريم", _people("كريمة دورفيلو")),
    NameCase("a Chinese name", "scripts", "多维洛", _people("多维罗", "多维洛"), exact=("p2",)),
    NameCase("a Chinese name one character away", "scripts", "多维洛", _people("多维罗")),
    NameCase("a voiced kana is another letter", "scripts", "かくた", _people("がくた")),
    NameCase("a Cyrillic name one letter away", "scripts", "Марина", _people("Марино")),
    NameCase("a Latin letter beside its Cyrillic twin", "scripts", "S\u0435rena", _STAFF),
    # ── nobody ──
    NameCase("nothing typed", "nobody", "", _STAFF),
    NameCase("only spaces", "nobody", "   ", _STAFF, said="fale com a Serena Dorvelo"),
    NameCase("only punctuation", "nobody", "?? ...", _STAFF),
    NameCase("only marks", "nobody", "\u0301\u200b", _STAFF),
    NameCase("somebody unknown", "nobody", "Zenilda Karpone", _STAFF),
    NameCase("nobody registered", "nobody", "Serena", ()),
)


_GROUPS = _people("Sales 2026 🚀", "Sales 2025", "Class 3 - SQL", "Class 2 - SQL", "Finance | Team A",
                  "Finance | Team B", "Night Course of Web Design - Team A", "🎉 Friends of the Yard 🎉")
_DOCUMENTS = _people("Student Handbook v2", "Student Handbook v3", "Minutes 2026-03-04",
                     "Minutes 2026-04-03", "Price List (March/2026).pdf")
_PRODUCTS = _people("Shampoo 300 ml", "Shampoo 500 ml", "Shampoo 300 g", "Mango Juice 1.5 L",
                    "Hair Mask + Comb")
_SHORT = _people("CRM", "HR", "Ops", "API REST", "C++", "C#")
_PLANS = _people("Premium+", "Premium", "C++ Course", "C Course", "Discount 100", "Discount 100%")
_YEARLY = _people("Premium 2026", "Premium+ 2026")
_TRACKS = _people("Data Track II", "Data Track III", "Web Track", "Level 1A", "#promo")
_SIGNS = _people("🚀", "🎉", "!!!", "Launch 🚀")
_SCRIPTS = _people("Équipe Örvane 1", "Команда 7", "東京 Team 1", "فريق الشمال 2")

_MENU = _people("Rice Cake with Nuts", "Rice Cake Large", "Blue Pencil Case M", "Lemon Soda 1 L")
_PAGES = _people("Price Table March 2026", "Field Guide for Indoor Use")
_TWIN_LABELS = _people("Sales - North", "Sales/North", "Launch 🚀", "Launch 🎉")
_CHAPTERS = _people("Chapter LVIII", "Aula Setenta", "Class Seventeen", "Primeira Turma")
_LESSONS = _people("Lesson 1", "Lesson 02", "Lesson 10", "Report 03/04")
_TEAMS = _people("Sales", "Night Shift", "Study Group", "Study", "Group B")
_YEARS = _people("Turma 1", "Turma 1A", "2.º Andar", "Turma B - Manhã")
_FLOORS = _people("Floor 1", "Floor 2", "Floor 3", "Floor 4", "Floor 1O")

LABEL_CASES: "tuple[NameCase, ...]" = (
    # ── groups: years, numbers, emoji, separators ──
    NameCase("a group as registered", "groups", "Sales 2026 🚀", _GROUPS, exact=("p1",)),
    NameCase("a group without its emoji", "groups", "sales 2026", _GROUPS, exact=("p1",)),
    NameCase("an emoji glued to the word", "groups", "SALES🚀2026", _GROUPS, exact=("p1",)),
    NameCase("another separator", "groups", "finance – team a", _GROUPS, exact=("p5",)),
    NameCase("the words of a group in another order", "groups", "Team B Finance", _GROUPS,
             exact=("p6",)),
    NameCase("a group framed by emoji", "groups", "friends of the yard", _GROUPS, exact=("p8",)),
    NameCase("a word two groups share", "groups", "Sales", _GROUPS, part=("p1", "p2"),
             near=(_word("p1"), _word("p2"))),
    NameCase("the start of two groups", "groups", "finance team", _GROUPS, part=("p5", "p6"),
             near=(Near("p5", 1.0), Near("p6", 1.0))),
    NameCase("a number only one group has", "groups", "class 3", _GROUPS, part=("p3",),
             near=(Near("p3", 1.0),)),
    NameCase("a slip beside the right year", "groups", "Salez 2026", _GROUPS, near=(Near("p1", 0.9),),
             apart=("p2",)),
    NameCase("a slip beside the right number", "groups", "Clas 3 SQL", _GROUPS,
             near=(Near("p3", 0.963),)),
    NameCase("a slip alone, two years", "groups", "Salez", _GROUPS,
             near=(Near("p1", 0.8, "one_letter same_sound"), Near("p2", 0.8, "one_letter same_sound"))),
    NameCase("a group and more", "groups", "Finance Team A Reports", _GROUPS, contained=("p5",),
             apart=("p5",)),
    NameCase("a group and another number", "groups", "Finance Team A 2026", _GROUPS, contained=("p5",),
             doubt=True, apart=("p5",), siblings=("p5", "p6")),
    # ── a number or a lone letter is another thing ──
    NameCase("another year", "another thing", "Sales 2027", _GROUPS, apart=("p1", "p2"),
             siblings=("p1", "p2")),
    NameCase("another class", "another thing", "Class 4 - SQL", _GROUPS, siblings=("p3", "p4")),
    NameCase("another team", "another thing", "Finance Team C", _GROUPS, apart=("p5", "p6"),
             siblings=("p5", "p6")),
    NameCase("another team of a long name", "another thing", "Night Course of Web Design - Team B",
             _GROUPS, apart=("p7",), siblings=("p7",)),
    NameCase("class two for class three", "another thing", "Class 2", _people("Class 3"),
             siblings=("p1",)),
    NameCase("team A for team B", "another thing", "Team A", _people("Team B"), apart=("p1",),
             siblings=("p1",)),
    NameCase("the number twice", "another thing", "Room 1 1", _people("Room 1"), apart=("p1",),
             siblings=("p1",)),
    NameCase("the letter before the number", "another thing", "Level A1", _people("Level 1A"),
             near=(Near("p1", 1.0),), siblings=("p1",)),
    NameCase("letter and number as registered", "another thing", "level 1 a", _TRACKS, exact=("p4",)),
    # ── the sign of a number is part of it ──
    NameCase("a floor below", "signed numbers", "Piso -1", _people("Piso 1"), apart=("p1",),
             siblings=("p1",)),
    NameCase("a floor above", "signed numbers", "piso 1", _people("Piso -1"), apart=("p1",),
             siblings=("p1",)),
    NameCase("a floor below, as registered", "signed numbers", "piso -1", _people("Piso 1", "Piso -1"),
             exact=("p2",)),
    NameCase("a floor below with another dash", "signed numbers", "piso \u22121", _people("Piso 1", "Piso (-01)"),
             exact=("p2",)),
    NameCase("a dash that may be a minus", "signed numbers", "piso - 1", _people("Piso 1", "Piso -1"),
             exact=("p1", "p2")),
    NameCase("a hyphen that may be a minus", "signed numbers", "piso-1", _people("Piso -1"), coded=("p1",)),
    NameCase("a dash that may be a minus, exactly as registered", "signed numbers", "Piso - 1",
             _people("Piso - 1", "Piso -1"), exact=("p1",)),
    NameCase("a minus, and a label with a dash", "signed numbers", "piso -1", _people("Piso - 1"),
             coded=("p1",)),
    NameCase("two hyphens that separate", "signed numbers", "piso--1", _people("Piso 1"), exact=("p1",)),
    NameCase("the hyphens of a date", "signed numbers", "report 2026-03", _people("Report 2026/03", "Report 2026 -3"),
             exact=("p1",)),
    NameCase("a dash that separates", "signed numbers", "piso - 1", _people("Piso 1", "Piso 2"), exact=("p1",)),
    NameCase("a slip beside a number of another sign", "signed numbers", "Pizo -1", _people("Piso 1"),
             apart=("p1",)),
    # ── documents: versions and dates ──
    NameCase("a document and its version", "documents", "student handbook v3", _DOCUMENTS, exact=("p2",)),
    NameCase("a document without its version", "documents", "Student Handbook", _DOCUMENTS,
             part=("p1", "p2"), near=(Near("p1", 1.0), Near("p2", 1.0))),
    NameCase("a version nobody has", "documents", "Student Handbook v4", _DOCUMENTS, apart=("p1", "p2"),
             siblings=("p1", "p2")),
    NameCase("a slip beside the right version", "documents", "Student Handbok V2", _DOCUMENTS,
             near=(Near("p1", 0.983),), apart=("p2",)),
    NameCase("a date", "documents", "minutes 2026/03/04", _DOCUMENTS, exact=("p3",)),
    NameCase("a date written the other way round", "documents", "Minutes 04/03/2026", _DOCUMENTS,
             near=(Near("p3", 1.0), Near("p4", 1.0)), siblings=("p3", "p4")),
    NameCase("a date nobody has", "documents", "Minutes 2026-03-05", _DOCUMENTS, apart=("p3", "p4"),
             siblings=("p3", "p4")),
    NameCase("a title and its file extension", "documents", "price list march 2026 pdf", _DOCUMENTS,
             exact=("p5",)),
    # ── products: units ──
    NameCase("the unit glued to the number", "products", "shampoo 300ml", _PRODUCTS, exact=("p1",)),
    NameCase("another size", "products", "Shampoo 400 ml", _PRODUCTS, apart=("p1", "p2"),
             siblings=("p1", "p2", "p3")),
    NameCase("another unit", "products", "Shampoo 500 g", _PRODUCTS, apart=("p3",),
             siblings=("p1", "p2", "p3")),
    NameCase("a product without its size", "products", "shampoo", _PRODUCTS, part=("p1", "p2", "p3"),
             near=(_word("p1"), _word("p2"), _word("p3"))),
    NameCase("a slip and no size", "products", "Shanpoo", _PRODUCTS,
             near=(Near("p1", 0.857, "one_letter"), Near("p2", 0.857, "one_letter"),
                   Near("p3", 0.857, "one_letter"))),
    NameCase("a comma for the decimal point", "products", "mango juice 1,5L", _PRODUCTS, exact=("p4",)),
    NameCase("a sign between two words", "products", "hair mask comb", _PRODUCTS, exact=("p5",)),
    # ── acronyms and labels of one short word ──
    NameCase("an acronym in small letters", "acronyms", "crm", _SHORT, exact=("p1",)),
    NameCase("another acronym", "acronyms", "CRN", _SHORT),
    NameCase("two letters", "acronyms", "HQ", _SHORT),
    NameCase("one short word", "acronyms", "ops", _SHORT, exact=("p3",)),
    NameCase("one letter of a short word", "acronyms", "Opt", _SHORT),
    NameCase("an acronym in capitals and a hyphen", "acronyms", "API-REST", _SHORT, exact=("p4",)),
    NameCase("a sign that is part of the name", "acronyms", "c++", _SHORT, exact=("p5",)),
    NameCase("the letter without its sign", "acronyms", "C", _SHORT, apart=("p5", "p6")),
    # ── a sign belongs to the word before it, with a space between them or not ──
    NameCase("a plus after a space", "signs of a name", "premium +", _PLANS, exact=("p1",)),
    NameCase("a plus and what frames it", "signs of a name", "«Premium +»?", _PLANS, exact=("p1",)),
    NameCase("a plus from the emoji", "signs of a name", "premium ➕", _PLANS, exact=("p1",)),
    NameCase("the name without its plus", "signs of a name", "premium", _PLANS, exact=("p2",)),
    NameCase("a plus nobody typed", "signs of a name", "premium", _PLANS[:1], near=(_word("p1"),)),
    NameCase("a plus nobody registered", "signs of a name", "premium +", _PLANS[1:2], near=(_word("p2"),)),
    NameCase("a hash after a space", "signs of a name", "c #", _SHORT, exact=("p6",)),
    NameCase("two signs in the middle", "signs of a name", "c ++ course", _PLANS, exact=("p3",)),
    NameCase("a percent after a space", "signs of a name", "discount 100 %", _PLANS, exact=("p6",)),
    NameCase("a percent before another word", "signs of a name", "50 % off", _people("50% Off"), exact=("p1",)),
    NameCase("the price of a plan", "signs of a name", "plan 50 €", _people("Plan 50", "Plan 50€"),
             exact=("p2",)),
    NameCase("a sharp for the hash", "signs of a name", "c ♯", _SHORT, exact=("p6",)),
    NameCase("a plus between two words, exactly as registered", "signs of a name", "Premium + 2026",
             _people("Premium + 2026", "Premium+ 2026"), exact=("p1",)),
    NameCase("a plus in front", "signs of a name", "+ yard", _people("Yard", "+Yard"), exact=("p2",)),
    NameCase("a plus that may join two words", "signs of a name", "premium + 2026", _YEARLY,
             exact=("p1", "p2")),
    NameCase("a plus between two words, and none registered", "signs of a name", "premium + 2026",
             _YEARLY[:1], exact=("p1",), doubt=True),
    NameCase("a plus between two words, registered with the first", "signs of a name", "premium + 2026",
             _YEARLY[1:], exact=("p2",), doubt=True),
    NameCase("a plus, a dash and a number", "signs of a name", "premium + - 2026", _YEARLY, exact=("p1", "p2")),
    NameCase("a hash that may be of either word", "signs of a name", "track c #2",
             _people("Track C# 2", "Track C 2"), exact=("p1", "p2")),
    NameCase("a plus that joins two words, as registered", "signs of a name", "mask + comb",
             _people("Mask + Comb"), exact=("p1",)),
    NameCase("a hash for the word number", "signs of a name", "room #3", _people("Room 3"), exact=("p1",)),
    NameCase("a hash apart from both words", "signs of a name", "room # 3", _people("Room 3"),
             exact=("p1",), doubt=True),
    NameCase("a tag and a space", "signs of a name", "# promo", _TRACKS, exact=("p5",)),
    # ── courses, tracks, tags ──
    NameCase("a roman numeral", "tracks and tags", "data track iii", _TRACKS, exact=("p2",)),
    NameCase("another roman numeral", "tracks and tags", "Data Track IV", _TRACKS, apart=("p1", "p2"),
             siblings=("p1", "p2")),
    NameCase("a number for a roman numeral", "tracks and tags", "Data Track 2", _TRACKS,
             siblings=("p1", "p2")),
    NameCase("a roman numeral for a number", "tracks and tags", "Class II", _people("Class 2"),
             siblings=("p1",)),
    NameCase("a tag without its sign", "tracks and tags", "Promo", _TRACKS, exact=("p5",)),
    NameCase("a slip in a tag", "tracks and tags", "#pronto", _TRACKS, near=(Near("p5", 0.727),)),
    NameCase("a slip in a track", "tracks and tags", "Web Trak", _TRACKS, near=(Near("p3", 0.944),)),
    # ── a label the asker wrote and a translation changed ──
    NameCase("a translated group", "written labels", "Sales Team", _people("Equipe de Vendas", "Suporte"),
             said="avise a equipe de vendas", written=("p1",)),
    NameCase("a translated product", "written labels", "Cut and Sewing Kit",
             _people("Kit Corte e Costura", "Kit Pintura"), said="quanto é o kit corte e costura?",
             written=("p1",)),
    NameCase("a translated number is another number", "written labels", "Class 4",
             _people("Turma 3", "Turma 5"), said="a turma 3 abriu?"),
    NameCase("a label of another length", "written labels", "painting", _people("Team A", "Suporte"),
             said="o Team A pediu a pintura"),
    # ── one word that differs, among words that are the same ──
    NameCase("without for with", "one word", "Rice Cake without Nuts", _MENU, apart=("p1",)),
    NameCase("another size in words", "one word", "Rice Cake Small", _MENU, apart=("p1", "p2")),
    NameCase("another flavour", "one word", "Mango Soda 1 L", _MENU, apart=("p4",)),
    NameCase("a thing named like the start of another", "one word", "Blue Pen", _MENU, apart=("p3",)),
    NameCase("another month", "one word", "Price Table May 2026", _PAGES, apart=("p1",)),
    NameCase("another use", "one word", "Field Guide for Outdoor Use", _PAGES, apart=("p2",)),
    NameCase("two slips, each near its word", "one word", "Feild Guide for Indor Use", _PAGES,
             near=(Near("p2", 0.942),)),
    NameCase("a word much like the other", "one word", "Bakery Vuqo", _people("Bakery Vuqa"),
             near=(Near("p1", 0.875),)),
    # ── two labels of the same words: which one is a question, however one of them was typed ──
    NameCase("a twin as registered", "twins", "Sales/North", _TWIN_LABELS, exact=("p1", "p2")),
    NameCase("its twin as registered", "twins", "Sales - North", _TWIN_LABELS, exact=("p1", "p2")),
    NameCase("a twin in capitals", "twins", "SALES/NORTH", _TWIN_LABELS, exact=("p1", "p2")),
    NameCase("the words of two twins", "twins", "north sales", _TWIN_LABELS, exact=("p1", "p2")),
    NameCase("the emoji that tells two apart", "twins", "launch 🎉", _TWIN_LABELS, exact=("p3", "p4")),
    NameCase("the label with no emoji", "twins", "Launch", _TWIN_LABELS, exact=("p3", "p4")),
    NameCase("another emoji than the label's", "twins", "Launch 🎈", _TWIN_LABELS[2:3], exact=("p3",),
             doubt=True),
    # ── one number, two ways to write it ──
    NameCase("a zero in front", "zeros", "Lesson 01", _LESSONS, exact=("p1",)),
    NameCase("a zero nobody typed", "zeros", "lesson 2", _LESSONS, exact=("p2",)),
    NameCase("a zero that is part of the number", "zeros", "Lesson 100", _LESSONS, apart=("p1", "p3"),
             siblings=("p1", "p2", "p3")),
    NameCase("a number the label has twice", "zeros", "Lesson 8", _people("Lesson 8/8"), part=("p1",),
             doubt=True, near=(Near("p1", 1.0),), siblings=("p1",)),
    NameCase("a date with no zeros", "zeros", "Report 3/4", _LESSONS, exact=("p4",)),
    # ── a number in letters is a number: in Portuguese, Spanish and English, and in roman numerals ──
    NameCase("a long roman numeral", "numbers in letters", "Chapter LVII", _CHAPTERS, apart=("p1",),
             siblings=("p1",)),
    NameCase("a number spelled out", "numbers in letters", "Aula Sessenta", _CHAPTERS, apart=("p2",),
             siblings=("p2",)),
    NameCase("a number spelled out in English", "numbers in letters", "Class Seventy", _CHAPTERS,
             apart=("p3",), siblings=("p3",)),
    NameCase("one number of two spelled out", "numbers in letters", "Nigth Class Sixty",
             _people("Night Class Sixty Six"), apart=("p1",)),
    NameCase("the same number in another gender", "numbers in letters", "Primeiro Turma", _CHAPTERS,
             near=(Near("p4", 0.938),), siblings=("p4",)),
    NameCase("a slip in a number spelled out", "numbers in letters", "Aula Setemta", _CHAPTERS,
             near=(Near("p2", 0.929),)),
    # ── an ordinal is its number, and never the letter its mark looks like ──
    NameCase("a feminine ordinal", "ordinals", "1ª turma", _YEARS, exact=("p1",)),
    NameCase("an ordinal with its dot", "ordinals", "1.ª Turma", _YEARS, exact=("p1",)),
    NameCase("a degree sign for the ordinal", "ordinals", "1° turma", _YEARS, exact=("p1",)),
    NameCase("an ordinal and a letter", "ordinals", "turma 1º A", _YEARS, exact=("p2",)),
    NameCase("the ordinal is registered", "ordinals", "andar 2", _YEARS, exact=("p3",)),
    NameCase("an ordinal in roman numerals", "ordinals", "VIIª Turma", _people("Turma VII", "Turma VIII"),
             exact=("p1",)),
    NameCase("another ordinal in roman numerals", "ordinals", "VIIª Turma", _people("Turma VIII"),
             siblings=("p1",)),
    NameCase("an ordinal nobody has", "ordinals", "3ª turma", _YEARS, siblings=("p1", "p2")),
    NameCase("an ordinal and a class of that number", "ordinals", "1ª turma", _YEARS[1:], part=("p2",),
             doubt=True, near=(Near("p2", 1.0),), siblings=("p2",)),
    NameCase("a number and a class of that number", "ordinals", "Turma 1", _YEARS[1:], part=("p2",),
             doubt=True, near=(Near("p2", 1.0),), siblings=("p2",)),
    # ── the mark of an ordinal in letters is the number, and never the code it looks like ──
    NameCase("an ordinal with a letter for its mark", "ordinals in letters", "1a turma", _YEARS[:1],
             exact=("p1",)),
    NameCase("an ordinal that may be a code", "ordinals in letters", "1a turma", _YEARS, coded=("p1", "p2")),
    NameCase("an ordinal, and only the code", "ordinals in letters", "1a turma", _YEARS[1:], coded=("p2",)),
    NameCase("an ordinal in capitals", "ordinals in letters", "1A TURMA", _YEARS, coded=("p1", "p2")),
    NameCase("an ordinal in capitals, and one of the two", "ordinals in letters", "1A Turma", _YEARS[:1],
             coded=("p1",)),
    NameCase("an ordinal and its letter apart", "ordinals in letters", "1 a turma", _YEARS, coded=("p1", "p2")),
    NameCase("an ordinal after its noun", "ordinals in letters", "turma 1a", _YEARS, coded=("p1", "p2")),
    NameCase("an ordinal after its noun, and one of the two", "ordinals in letters", "turma 1a", _YEARS[:1],
             coded=("p1",)),
    NameCase("an ordinal and what frames it", "ordinals in letters", "«1a turma»?", _YEARS[:1], exact=("p1",)),
    NameCase("a code in capitals like the rest", "ordinals in letters", "TURMA 1A", _YEARS, coded=("p1", "p2")),
    NameCase("a label that ends in an ordinal", "ordinals in letters", "3ª yard", _people("Yard 3a"),
             coded=("p1",)),
    NameCase("an ordinal after another word, and only the code", "ordinals in letters", "manhã 1a turma",
             _people("Turma 1A Manhã"), coded=("p1",)),
    NameCase("a code in small letters, in another order", "ordinals in letters", "manhã turma 1a",
             _people("Turma 1A Manhã"), exact=("p1",)),
    NameCase("a code in small letters", "ordinals in letters", "turma 1a", _YEARS[1:], exact=("p2",)),
    NameCase("a code with its capital", "ordinals in letters", "turma 1A", _YEARS, exact=("p2",)),
    NameCase("a code as registered", "ordinals in letters", "Turma 1A", _YEARS, exact=("p2",)),
    NameCase("an ordinal after another word", "ordinals in letters", "manhã 1a turma",
             _people("Turma 1 Manhã", "Turma 1A Manhã"), coded=("p1", "p2")),
    NameCase("an ordinal with a dot and a letter", "ordinals in letters", "1.o floor", _FLOORS[:4],
             exact=("p1",)),
    NameCase("a masculine ordinal that may be a code", "ordinals in letters", "1o floor", _FLOORS,
             coded=("p1", "p5")),
    NameCase("an ordinal in English", "ordinals in letters", "1st floor", _FLOORS, exact=("p1",)),
    NameCase("the second in English", "ordinals in letters", "2nd Floor", _FLOORS, exact=("p2",)),
    NameCase("the third in English", "ordinals in letters", "3RD FLOOR", _FLOORS, exact=("p3",)),
    NameCase("the fourth in English", "ordinals in letters", "4th floor", _FLOORS, exact=("p4",)),
    NameCase("an ordinal in Spanish", "ordinals in letters", "1ra clase", _people("Clase 1", "Clase 1A"),
             exact=("p1",)),
    NameCase("a masculine ordinal in Spanish", "ordinals in letters", "1er piso", _people("Piso 1", "Piso 1A"),
             exact=("p1",)),
    NameCase("another ordinal in letters", "ordinals in letters", "3a turma", _YEARS, siblings=("p1", "p2")),
    NameCase("a label that starts with a code", "ordinals in letters", "3a yard", _people("3A Yard"),
             exact=("p1",)),
    NameCase("a mark that registers an ordinal", "ordinals in letters", "turma 1", _people("1a Turma"),
             exact=("p1",)),
    # ── the word that says what is named ──
    NameCase("the kind in front", "kind words", "group Sales", _TEAMS, kinded=True, exact=("p1",)),
    NameCase("the kind behind", "kind words", "Night Shift group", _TEAMS, kinded=True, exact=("p2",)),
    NameCase("the kind and what joins it", "kind words", "the group of Sales", _TEAMS, kinded=True,
             exact=("p1",)),
    NameCase("the kind twice", "kind words", "document group Sales", _TEAMS, kinded=True, exact=("p1",)),
    NameCase("the kind is part of the name", "kind words", "study group", _TEAMS, kinded=True,
             exact=("p3",)),
    NameCase("the name without its kind", "kind words", "Study", _TEAMS, kinded=True, exact=("p4",)),
    NameCase("the kind and a lone letter", "kind words", "group B", _TEAMS, kinded=True, exact=("p5",)),
    NameCase("the kind and a sign read in two ways", "kind words", "group premium + 2026", _YEARLY, kinded=True,
             exact=("p1", "p2")),
    NameCase("the kind and a slip", "kind words", "group Salez", _TEAMS, kinded=True,
             near=(Near("p1", 0.8, "one_letter same_sound"),)),
    NameCase("the kind alone", "kind words", "the group", _TEAMS, kinded=True),
    NameCase("the kind and a part", "kind words", "group Night", _TEAMS, kinded=True, part=("p2",),
             doubt=True, near=(_word("p2"),)),
    NameCase("the kind and a number", "kind words", "group 4", _people("Class 4 - SQL"), kinded=True,
             part=("p1",), doubt=True, near=(_word("p1"),)),
    NameCase("a number of that kind", "kind words", "document 4", _people("Document 2", "Invoice 4"),
             kinded=True, siblings=("p1",)),
    NameCase("a translated group and its kind", "kind words", "Night Class Group",
             _people("Turma da Noite", "Suporte"), said="avise o grupo turma da noite", kinded=True,
             written=("p1",)),
    # ── labels that are only signs ──
    NameCase("only an emoji", "only signs", "🚀", _SIGNS, exact=("p1",)),
    NameCase("an emoji nobody registered", "only signs", "🎈", _SIGNS),
    NameCase("an emoji twice", "only signs", "🚀🚀", _SIGNS),
    NameCase("only punctuation, registered", "only signs", "!!!", _SIGNS, exact=("p3",)),
    NameCase("other punctuation", "only signs", "??", _SIGNS),
    NameCase("a word beside an emoji", "only signs", "launch", _SIGNS, exact=("p4",)),
    # ── labels in other scripts ──
    NameCase("a label without its accents", "label scripts", "Equipe Orvane 1", _SCRIPTS, exact=("p1",)),
    NameCase("an accented label, another number", "label scripts", "Équipe Örvane 2", _SCRIPTS,
             siblings=("p1",)),
    NameCase("a Cyrillic label", "label scripts", "команда 7", _SCRIPTS, exact=("p2",)),
    NameCase("a Cyrillic label, another number", "label scripts", "Команда 8", _SCRIPTS, siblings=("p2",)),
    NameCase("a label in two scripts", "label scripts", "東京 team 1", _SCRIPTS, exact=("p3",)),
    NameCase("a label in two scripts, another number", "label scripts", "東京 Team 2", _SCRIPTS,
             siblings=("p3",)),
    NameCase("an Arabic label", "label scripts", "فريق الشمال 2", _SCRIPTS, exact=("p4",)),
)

ALL_CASES = NAME_CASES + LABEL_CASES


def failures(door: "Callable[..., Any]", policy: Policy = CASE_POLICY,
             cases: "Iterable[NameCase]" = ALL_CASES) -> "list[str]":
    """What ``door`` answers against the corpus under ``policy``: one line per case that differs, and
    ``[]`` when none does. Pass the policy of the door: without one it is held to :data:`CASE_POLICY`, which
    asks about every part of a name. The entry is right and its ``label`` too: a door shows the name an entry is
    registered under, the first of :attr:`Entry.names`. One that repeats what was typed asks somebody to
    confirm a name that nobody has. A door that cannot hold what a family needs (``aliases``, ``qualifiers``,
    ``ids``, ``no id``, ``written``) passes the cases without it, and says why there."""
    wrong: "list[str]" = []
    for case in cases:
        expected = case.expected(policy)
        if expected is None:
            continue
        outcome, ids = expected
        found = door(case.typed, case.entries, said=case.said)
        chosen = getattr(found.chosen, "id", None)
        options = [o.id for o in found.options]
        registered: "dict[str, str]" = {}
        for entry in case.entries:
            registered.setdefault(entry.id, next(iter(entry.names), ""))
        others = tuple(getattr(found, "siblings", ()))
        shown = [*([found.chosen] if found.chosen else []), *found.options, *others]
        if found.outcome != outcome:
            wrong.append(f"{case.name}: answered {found.outcome}, expected {outcome}")
        elif chosen != (next(iter(ids)) if outcome == "sure" else None):
            wrong.append(f"{case.name}: chose the wrong entry")
        elif outcome == "ask" and not (set(options) <= ids
                                       and len(options) == min(len(ids), policy.max_options)):
            wrong.append(f"{case.name}: offered {len(options)} of {len(ids)}, or the wrong ones")
        elif outcome != "ask" and options:
            wrong.append(f"{case.name}: offered somebody with nothing to ask")
        elif outcome == "none" and policy.siblings and \
                [e.id for e in others] != list(case.siblings[:policy.max_options]):
            wrong.append(f"{case.name}: {len(others)} siblings of {len(case.siblings)}, or the wrong ones")
        elif any(getattr(one, "label", None) != registered.get(one.id) for one in shown):
            wrong.append(f"{case.name}: shows a name that is not the registered one")
    return wrong
