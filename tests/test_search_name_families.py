"""``names.search_name`` over generated lists: the answers a rule must never give, counted.

A family writes the list and the typing together, so it knows who was meant without asking the function:
who is there, who was taken out of the list, and which two entries nobody could tell apart. Every name is
invented and every seed is fixed. The other side is counted too: the right name, typed whole, that the search
asked about instead of choosing.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter

from cogno_engram.names import (
    CLOSE_NAME_MIN, NEAR_TIERS, Entry, Kind, Policy, search_name)

TITLES = {"dr", "dra", "prof"}
_ASK = dict(part="ask", contained="ask", written="ask", cut=CLOSE_NAME_MIN, one_letter=True)
PEOPLE = Policy(**_ASK, people=True, same_sound=True, titles=TITLES, kind=Kind.PERSON)
LABELS = Policy(**_ASK, siblings=True, kind_words={"grupo", "group"}, kind=Kind.GROUP)
#: What a policy may still act on beyond a whole name.
LOOSE_PEOPLE = Policy(**{**_ASK, "part": "sure", "contained": "sure", "cut": 0.7}, people=True,
                      same_sound=True, titles=TITLES)
LOOSE_LABELS = Policy(**{**_ASK, "part": "sure", "contained": "sure", "written": "sure", "cut": 0.7},
                      kind_words={"grupo", "group"}, siblings=True)
STRICT = Policy()

FIRST = ("Ana Ane Anna Hana Lia Lía Lea Léa Luís Luísa Luiza Rafael Rafaela Raphael Marco Marcos Marcus Paula "
         "Paulo Keila Queila Taís Thaís Eli Ely Mário Maria Mariana Marina Serena Serina Sirena Dalmo Otília Jonas "
         "Jonatas Zenilda Liv Bo").split()
LAST = ("Dorvelo Dorvela Fidral Fidrel Zolvuk Zolvuc Talverne Talverna Orvane Orvana Bravudim Vuel Corbane "
        "Noronte Karpone").split()
WORDS = ("Vendas Venda Turma Curso Noite Manhã Obras Obra Finanças Design Quintal Estoque Pintura Escultura "
         "Norte Sul Sales Night Yard Course Team").split()
SPELLED = [("um", "one", "primeira"), ("dois", "two", "segunda"), ("três", "three", "terceira"),
           ("quatro", "four", "quarta"), ("cinco", "five", "quinta"), ("seis", "six", "sexta"),
           ("sete", "seven", "sétima"), ("oito", "eight", "oitava"), ("nove", "nine", "nona"),
           ("dez", "ten", "décima"), ("treze", "thirteen", "thirteenth"),
           ("dezesseis", "sixteen", "sixteenth"),
           ("dezessete", "seventeen", "seventeenth"), ("sessenta", "sixty", "sixtieth"),
           ("setenta", "seventy", "seventieth")]


def _roman(number):
    out = ""
    for value, letters in ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
                           (5, "V"), (4, "IV"), (1, "I")):
        out, number = out + letters * (number // value), number % value
    return out


def _plain(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _another_hand(rng, name):
    """The same name as somebody else would type it."""
    words = name.split()
    for change in rng.sample(range(7), rng.randint(0, 3)):
        if change == 0:
            words = [_plain(w) for w in words]
        elif change == 1:
            words = [rng.choice((str.upper, str.lower))(w) for w in words]
        elif change == 2 and len(words) == 2:
            words = words[::-1]
        elif change == 3 and len(words) > 1:
            words = [rng.choice(("-", " - ", "_", ", ", "/")).join(words)]
        elif change == 4:
            words = [rng.choice(("*{}*", "«{}»", "{}?", " {}  ", "\u200b{}", "{} 🌸")).format(" ".join(words))]
        elif change == 5:
            words = [unicodedata.normalize("NFD", w) for w in words]
    return " ".join(words)


def _slip(rng, name):
    at = rng.randrange(len(name))
    letter = rng.choice("aeioumnrstlk")
    return rng.choice((name[:at] + name[at + 1:], name[:at] + letter + name[at:],
                       name[:at] + letter + name[at + 1:], name[:at] + name[at:at + 2][::-1] + name[at + 2:]))


def _words(name):
    return re.findall(r"[^\W\d_]+|\d+", _plain(name).casefold())


def _key(name):
    """Who a name is, written apart from the module: its words with no accent, no case and no title."""
    words = _words(name)
    while len(words) > 1 and words[0] in TITLES:
        words = words[1:]
    return frozenset(words)


def _same(one, other):
    return _key(one) == _key(other) or set(_words(one)) == set(_words(other))


def _person(rng):
    words = [rng.choice(FIRST), *rng.sample(LAST, rng.choice((1, 1, 1, 2)))]
    return " ".join(([rng.choice(("Dra.", "Dr.", "Prof."))] if rng.random() < 0.15 else []) + words)


def _label(rng):
    words = rng.sample(WORDS, rng.randint(1, 3))
    if rng.random() < 0.6:
        mark = rng.choice((str(rng.randint(1, 12)), rng.choice("AB"), _roman(rng.randint(1, 12)),
                           str(rng.randint(2024, 2027))))
        words.insert(rng.randint(1, len(words)), mark)
    return " ".join(words + ([rng.choice("🚀🎉")] if rng.random() < 0.2 else []))


def _list(rng, make, size):
    """Names that nobody could take for each other: one for each :func:`_key`."""
    out = {}
    while len(out) < size:
        name = make(rng)
        out.setdefault(_key(name), name)
    return list(out.values())


def _entries(names, rng):
    ids = rng.sample(range(1_000, 9_999), len(names))
    return [(f"k{i}", name) for i, name in zip(ids, names)]


def _found(typed, entries, policy, said=""):
    found = search_name(typed, entries, said, policy)
    return found, found.chosen and dict((i, n) for i, n, *_ in entries)[found.chosen.id]


# ── who is chosen ────────────────────────────────────────────────────────────────────────────

def chosen_wrong(seed, count):
    """One name is meant, and it may not be in the list. What was typed is that name in another hand, with a
    slip, a word less or a word more. Whoever is chosen has the words typed, or, for a policy that acts on
    more, shares two of them at least. Gives ``(calls, wrong, right, left)``: ``right`` counts the names typed
    whole that were chosen, and ``left`` the ones that were not, by the answer they got."""
    rng, calls, right, wrong, left = random.Random(seed), 0, 0, [], Counter()
    for turn in range(count):
        people = turn % 2 == 0
        make, policies = ((_person, (STRICT, PEOPLE, LOOSE_PEOPLE)) if people
                          else (_label, (STRICT, LABELS, LOOSE_LABELS)))
        names = _list(rng, make, rng.randint(2, 9))
        meant, there = names[0], rng.random() < 0.6
        listed = names if there else names[1:]
        rng.shuffle(listed)
        entries = _entries(listed, rng)
        shape, words = rng.choice(("whole", "whole", "slip", "less", "more")), meant.split()
        typed = {"whole": meant, "slip": _slip(rng, meant), "less": " ".join(words[:-1]) or meant,
                 "more": " ".join([*words, rng.choice(LAST if people else WORDS)])}[shape]
        name_typed = typed = _another_hand(rng, typed)
        if not people and shape == "whole" and rng.random() < 0.2:
            typed, policies = f"grupo {typed}", (LABELS, LOOSE_LABELS)
        for policy in policies:
            if policy is STRICT and people and words[0].endswith("."):
                continue                                    # a title it was not told of
            calls += 1
            found, name = _found(typed, entries, policy)
            if name is not None:
                asked, is_ = _key(name_typed), _key(name)
                more = policy in (LOOSE_PEOPLE, LOOSE_LABELS) and (asked < is_ or is_ < asked)
                if not _same(name_typed, name) and not (more and len(asked & is_) > 1):
                    wrong.append((typed, name, found.chosen.tier))
            if there and shape == "whole":
                right += name == meant
                left[found.outcome, found.record["tier"]] += name != meant
                if found.outcome == "ask" and meant not in [o.label for o in found.options]:
                    wrong.append((typed, "the right one is not even offered"))
    return calls, wrong, right, left


def test_nobody_is_chosen_whose_words_were_not_typed_and_the_right_one_is_not_lost():
    calls, wrong, right, left = chosen_wrong(2512, 3_000)
    assert wrong == [] and calls > 8_000 and right > 2_000
    # the only reason to ask about a name typed whole here: an emoji typed that is another than the label's
    assert set(+left) == {("ask", "words")} and left["ask", "words"] < right / 100, left


# ── two entries of the same words ────────────────────────────────────────────────────────────

def _twin(rng, name, people):
    """Another way to register the same name."""
    title = rng.choice(("Dra.", "Prof.", "Dr."))
    ways = [_another_hand(rng, name),
            " ".join(name.split()[::-1]) if len(name.split()) == 2 else name.upper(), name.replace(" ", "-", 1), f"{title} {name}" if people else f"{name} 🚀"]
    number = re.search(r"\b\d+\b", name)
    if number:
        ways += [name.replace(number[0], "0" + number[0]), name.replace(number[0], number[0] + "ª")]
    return rng.choice(ways)


def same_key(seed, count):
    """Two entries of one name, among others. Gives ``(calls, chosen, not offered)``."""
    rng, calls, chosen, lost = random.Random(seed), 0, [], []
    for turn in range(count):
        people = turn % 2 == 0
        make, policies = ((_person, (PEOPLE, LOOSE_PEOPLE)) if people
                          else (_label, (STRICT, LABELS, LOOSE_LABELS)))
        names = _list(rng, make, rng.randint(1, 6))
        one = names[0]
        other = _twin(rng, one.split(" ", 1)[1] if one.split()[0].endswith(".") else one, people)
        listed = [*names, other]
        rng.shuffle(listed)
        entries = _entries(listed, rng)
        typed = rng.choice((one, other, one, other, _another_hand(rng, one)))
        for policy in policies:
            calls += 1
            found, name = _found(typed, entries, policy)
            if name is not None:
                chosen.append((typed, one, other, name))
            elif not {one, other} <= {o.label for o in found.options}:
                lost.append((typed, one, other, found.outcome))
    return calls, chosen, lost


def test_of_two_entries_of_the_same_name_none_is_ever_chosen():
    calls, chosen, lost = same_key(1021, 2_000)
    assert chosen == [] and lost == [] and calls > 4_500


# ── numbers ──────────────────────────────────────────────────────────────────────────────────

FRAMES = ("Turma {}", "{} Turma", "Night Course of Web Design {}", "Obras {} Norte", "Sala {} do Quintal Sul",
          "Curso de Pintura {} Manhã")


def _number(rng):
    """``(value, how it is written)``: in digits, as an ordinal, in roman numerals or spelled out."""
    way = rng.randrange(5)
    if way == 0:
        at = rng.randrange(len(SPELLED))
        return (*range(1, 11), 13, 16, 17, 60, 70)[at], rng.choice(SPELLED[at])
    value = rng.choice((rng.randint(1, 20), rng.randint(1, 99), rng.randint(2020, 2030)))
    if way == 1:
        return value, _roman(value) + rng.choice(("", "", "ª", "º")) if value < 2000 else str(value)
    return value, f"{value}{rng.choice('ªº°')}" if way == 2 else str(value)


def numbers_offered(seed, count):
    """The number typed is in no entry, or in one; a word of the rest may have a slip. Gives ``(calls,
    offered for another number, chosen with another number, right)``."""
    rng, calls, offered, chosen, right = random.Random(seed), 0, [], [], 0
    for turn in range(count):
        frame, (value, written) = rng.choice(FRAMES), _number(rng)
        labels = {}
        for _ in range(rng.randint(1, 6)):
            other, text = _number(rng)
            if other != value:
                labels[frame.format(text)] = other
        if turn % 3 == 0:
            labels[frame.format(written)] = value
        entries = _entries(rng.sample(sorted(labels), len(labels)), rng)
        words = [w if w == "{}" or rng.random() < 0.6 or len(w) < 5 else _slip(rng, w) for w in frame.split()]
        typed = " ".join(words).format(written)
        for policy in (LABELS, LOOSE_LABELS, LOOSE_PEOPLE):
            calls += 1
            found, name = _found(typed, entries, policy)
            offered += [(typed, o.label) for o in found.options
                        if o.tier in NEAR_TIERS and labels[o.label] != value]
            if name is not None:
                right += labels[name] == value
                chosen += [(typed, name)] if labels[name] != value else []
    return calls, offered, chosen, right


def test_no_number_is_offered_or_chosen_for_another_one():
    calls, offered, chosen, right = numbers_offered(39, 2_000)
    assert offered == [] and chosen == [] and calls == 6_000 and right > 800


def test_an_ordinal_is_its_number_in_every_label():
    rng = random.Random(716)
    for _ in range(400):
        frame, value = rng.choice(FRAMES), rng.randint(1, 60)
        labels = [frame.format(text) for text in (value, f"{value}A", f"{value} O", value + 1, f"{value}1")]
        for mark in "ªº°":
            for policy in (STRICT, LABELS, LOOSE_LABELS, LOOSE_PEOPLE):
                found, name = _found(frame.format(f"{value}{mark}"), _entries(labels, rng), policy)
                assert name == labels[0]
                found, name = _found(frame.format(f"{value}{mark}"), _entries(labels[1:], rng), policy)
                assert name is None and not [o for o in found.options if o.tier in NEAR_TIERS]


# ── what looks like the name and is not: each family writes the wrong entry next to the typing ──────────

ACCENTED = [("Vovó", "Vovô"), ("Publicó", "Público"), ("Pêche", "Péché"), ("Sábia", "Sabiá"), ("Cuña", "Cuna"),
            ("Dörvelo", "Dôrvelo"), ("Líquido", "Liquidó"), ("Fidrál", "Fídral"), ("Zolvük", "Zolvûk")]


def _marked(rng, number):
    """``number`` as an ordinal whose mark is typed in letters."""
    english = "th" if number % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    spanish = {1: ("ra", "er", "ro"), 2: ("da", "do"), 3: ("ra", "er", "ro"), 8: ("va", "vo"), 9: ("na", "no")}
    return f"{number}" + rng.choice(("a", "a", "o", "o", ".a", ".o", " a", english, *spanish.get(number, ())))


def _forced(rng, family):
    """``(typed, right, wrong)``: ``wrong`` is what a lookup must not choose, and ``right`` the entry that was
    meant, which may not be in the list."""
    first, last, word = rng.choice(FIRST), rng.choice(LAST), rng.choice(WORDS)
    number, sign = rng.randint(1, 30), rng.choice(("+", "+", "#", "++", "%"))
    if family == "repeated":
        name = rng.choice((f"{first} {last}", f"{word} {number} {last}", word))
        twice = name + " " + name.split()[-1] if not name[-1].isdigit() else name
        return rng.choice(((twice, twice, name), (name, name, twice)))
    if family == "ordinal":
        code = f"{number}{rng.choice('AOB')}"
        wrong = rng.choice((f"{word} {code}", f"{word} {code[:-1]} {code[-1]}", f"{word} {number + 1}"))
        return f"{_marked(rng, number)} {word}", f"{word} {number}", wrong
    if family == "signed":
        plain, minus = f"{word} {number}", f"{word} -{number}"
        return rng.choice(((minus, minus, plain), (plain, plain, minus), (minus.replace("-", "\u2212"), minus, plain)))
    if family == "trailing sign":
        glued = rng.choice(("", f"{first} ")) + word + sign
        apart = f"{glued.removesuffix(sign)}{rng.choice(('', ' ', '  ', '-'))}{sign}"
        more = rng.choice(("", " 2026")) if apart != f"{glued.removesuffix(sign)}-{sign}" else ""
        right, wrong = glued + more, glued.removesuffix(sign) + more
        return rng.choice(((apart + more, right, wrong), (wrong, wrong, right)))
    if family == "title":
        one, other = rng.sample(("Dra.", "Dr.", "Prof."), 2)
        return f"{one} {first} {last}", f"{one} {first} {last}", f"{other} {first} {last}"
    one, other = rng.choice(ACCENTED)
    if rng.random() < 0.5 and (one, other) != ("Cuña", "Cuna"):
        one, other = other, one
    name = rng.choice(("{}", "{} " + last, word + " {}"))
    return name.format(one), name.format(one), name.format(other)


FAMILIES = ("repeated", "ordinal", "signed", "trailing sign", "title", "accents")


def forced(seed, count):
    """Gives ``(calls, chosen wrong, a number offered as a slip, the right one lost, right by family)``."""
    rng, calls, right = random.Random(seed), 0, Counter()
    wrong, slips, lost = [], [], []
    titled = Policy(people=True, titles=TITLES)
    for turn in range(count):
        family = FAMILIES[turn % len(FAMILIES)]
        typed, meant, other = _forced(rng, family)
        there = rng.random() < 0.5
        listed = list(dict.fromkeys([other, *([meant] if there else []), "Zenilda Karpone"]))
        rng.shuffle(listed)
        typed = rng.choice((typed, typed, typed.lower(), typed.upper(), f"*{typed}*?", f" {typed}  🌸"))
        entries = _entries(listed, rng)
        for policy in (titled if family == "title" else STRICT, PEOPLE, LABELS, LOOSE_PEOPLE, LOOSE_LABELS):
            if family == "title" and policy in (LABELS, LOOSE_LABELS):
                continue
            calls += 1
            found, name = _found(typed, entries, policy)
            offered = [o.label for o in found.options]
            if name is not None and name != meant:
                wrong.append((family, typed, name, found.chosen.tier))
            if family == "signed":
                slips += [(typed, o.label) for o in found.options if o.tier in NEAR_TIERS]
            if there and name != meant and meant not in offered:
                lost.append((family, typed, meant, offered))
            right[family] += name == meant
    return calls, wrong, slips, lost, right


def test_what_only_looks_like_the_name_is_never_chosen_whatever_the_policy():
    calls, wrong, slips, lost, right = forced(2512, 3_000)
    assert wrong == [] and slips == [] and lost == [] and calls == 14_000
    # when both are there and the typing says which one, it is still chosen; two of the same words are asked about
    assert all(right[family] > 100 for family in ("ordinal", "signed", "trailing sign")), right


# ── codes, second names, and the name the asker wrote ────────────────────────────────────────

def test_a_code_or_a_second_name_never_wins_in_silence_over_a_name_with_those_words():
    rng, asked, took = random.Random(1202), 0, 0
    for turn in range(1_500):
        names = _list(rng, _person, rng.randint(2, 7))
        code = rng.choice([_plain(w).casefold() for w in names[1].split() if not w.endswith(".")])
        others = names[1:] if turn % 2 else [n for n in names[1:] if code not in _key(n)]
        coded = Entry(code, (names[0],)) if turn % 4 < 2 else Entry("x1", (names[0], code))
        entries = [coded, *_entries(others, rng)]
        rng.shuffle(entries)
        rivals = [n for n in others if code in _key(n)]
        for policy in (STRICT, PEOPLE, LOOSE_PEOPLE):
            found = search_name(code, entries, policy=policy)
            if rivals:
                assert found.chosen is None and found.options[0].label == names[0]
                assert {o.label for o in found.options[1:]} <= set(rivals)
                asked += 1
            else:
                assert found.chosen.id == coded.id
                took += 1
    assert asked > 1_500 and took > 1_000


def test_a_person_the_message_wrote_is_never_acted_on():
    rng, shown = random.Random(1999), 0
    for _ in range(1_000):
        names = [n for n in _list(rng, _person, rng.randint(3, 8)) if not n.split()[0].endswith(".")]
        if len(names) < 2:
            continue
        missing, cited, entries = names[0], names[1], _entries(names[1:], rng)
        translated = " ".join("X" + w[1:] + "y" for w in missing.split())
        for policy in (PEOPLE, LOOSE_PEOPLE):
            found, name = _found(translated, entries, policy, f"avise {missing} que {cited} faltou")
            assert name is None
            shown += cited in [o.label for o in found.options]
    assert shown > 300
