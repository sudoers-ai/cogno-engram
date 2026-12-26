"""``names.asked_and_left_out``: the names left out by a phrase, by a mark or by two words around them.

«Everything but A», «except: A», «leave A out». Each of those words also stands in sentences that leave
nothing out («I like A but B is cheaper», «nothing but A», «don't leave A out»), so every shape here has
its opposite beside it: reading a name as left out when somebody asked for it drops it in silence.

Every name here is invented.
"""

from __future__ import annotations

import time

import pytest

from cogno_engram.names import asked_and_left_out, names_written_in

NORTH, MONEY = "North support", "Finance 2"
BOTH = [NORTH, MONEY]


def _reads(said: str, asked: "list[str]", left_out: "list[str]", names: "list[str]" = BOTH) -> None:
    assert asked_and_left_out(said, names) == (asked, left_out)


# ── left out ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("said", [
    # but
    *(f"{word} but {{}}" for word in (
        "all", "every", "everything", "everyone", "everybody", "any", "anything", "anyone", "anybody")),
    *(f"every {word} but {{}}" for word in (
        "group", "room", "team", "class", "department", "sector", "area")),
    *(f"all {word} but {{}}" for word in (
        "groups", "rooms", "teams", "classes", "departments", "sectors", "areas")),
    "there is nothing wrong, show everything but {}", "nothing is wrong, show all groups other than {}",
    "I don't know what all groups apart from {} spent", "all the teams but the {} team", "everything but for {}", "the cost of all but {}",
    # apart from, other than
    "apart from {}", "aside from the {} group", "everything other than {}", "any group other than {}",
    "todo aparte de {}", "todo aparte del grupo {}", "todo lo que no sea {}",
    # with the exception of
    "all with the exception of {}", "with exception of {}", "tudo com exceção do {}", "tudo com excecao de {}",
    "com exceção da {}", "com exceção dos {}", "com exceção das {}", "com a exceção do {}", "com excepção do {}",
    "tudo à exceção do {}", "todo con excepción de {}", "con la excepción del {}", "todo a excepción de {}",
    # quitando, no quiero
    "quitando {}", "todo quitando a {}", "quitando la sala {}",
    *(f"no {word} {{}}" for word in (
        "quiero", "quería", "queria", "quisiera", "cuente", "cuentes", "contar", "contando", "incluya", "incluyas",
        "incluir", "incluyendo", "considere", "consideres", "considerar", "sume", "sumes", "sumar", "sumando", "sea")),
    "ya no quiero el grupo {}", "en vez de {}",
    # leave … out
    "leave {} out", "leaving {} out", "leave the {} group out", "leave {} out of the total", "leave out {}",
    "leaving out the {} group", "deixa o {} de fora", "deixe {} fora", "deixar o {} de fora", "deixando de fora o {}",
    "deja {} fuera", "deje {} fuera", "dejar a {} fuera", "dejando fuera a {}", "deja fuera el grupo {}",
    # a colon or a parenthesis between
    *(f"{word}: {{}}" for word in (
        "sem", "exceto", "excepto", "tirando", "excluindo", "descontando", "desconsiderando", "ignorando", "sin",
        "excluyendo", "quitando", "without", "except", "excluding", "exclude", "ignoring", "ignore")),
    "except ({})", "exceto ({})", "excepto ({})", "except: ({})", "except (the {} group)", "exceto: o {}",
    "excepto el grupo ({})", "except: «{}»", 'except: "{}"', "except: “{}”", "except:\t{}", "except:\r\n{}", "except:\n- {}", "don't include: {}", "não inclua ({})",
    "todos menos: {}", "tudo fora: {}", "todos salvo ({})", "everything but: {}", "apart from ({})",
    "todo menos: {}", "toda menos: {}", "todas menos: {}", "tudo menos: {}",
    # a common noun between
    *(f"sem {word} {{}}" for word in (
        "o time", "os times", "contar do time", "contar dos times", "contar ao time", "contar aos times",
        "o setor", "os setores", "o departamento", "a area", "time")),
    "exceto time {}", "menos time {}",
    *(f"sin {word} {{}}" for word in (
        "el equipo", "los equipos", "la clase", "las clases", "el sector", "los sectores", "los departamentos",
        "contar al")),
    *(f"without the {word} {{}}" for word in (
        "class", "classes", "department", "departments", "sectors", "areas")),
    "without considering {}", "don't consider {}", "without adding {}",
    # the apostrophes of phones and foreign keyboards
    "don’t include {}", "DON’T include {}", "don‘t include {}", "donʼt include {}", "don´t include {}",
    "don`t include {}", "I don’t want {}",
    # the mark that opens a Spanish question
    "¿sin {}", "¿todos menos {}",
])
def test_the_name_is_left_out(said):
    _reads(said.format(MONEY), [], [MONEY])
    if not said.startswith("¿"):
        _reads(f"how much did North support spend? {said.format(MONEY)}", [NORTH], [MONEY])


@pytest.mark.parametrize("said", [
    "without {} & {}", "sem {} & {}", "sin {} & {}",
    "without {} and also {}", "sem o {} e também o {}", "sem o {} e tambem o {}", "sin {} y también {}",
    "neither {} nor {}", "ni {} ni {}", "no quiero {} ni {}", "I want neither {} & {}",
    "everything but {} and {}", "everything other than {} or {}", "com exceção do {} e do {}", "quitando {} y {}",
    "leave {} and {} out", "leave {}, {} out", "leave ({}) and ({}) out", "deixa o {} e o {} de fora", "deixando o {} e o {} de fora", "deja {} y {} fuera",
    "leave «{}», «{}» out", "leave “{}”, “{}” out",
    "except: {} and {}", "exceto (o {} e o {})",
])
def test_both_names_are_left_out(said):
    _reads(said.format(NORTH, MONEY), [], BOTH)


@pytest.mark.parametrize("said", [
    "no quiero {}, quiero {}", "no quería {}, quería {}", "no quisiera {}, quisiera {}",
    "{} no, {}", "¿el {} no, {}?", "{} no entra, {}", "{} no cuenta, {}", "no quiero {} sino {}",
    "leave {} out, show {}", "everything but {}; show {}", "don’t show me everything. Leave {} out. And {}?",
])
def test_the_first_is_left_out_and_the_second_is_asked_for(said):
    _reads(said.format(NORTH, MONEY), [MONEY], [NORTH])


def test_a_list_that_may_have_ended_is_still_in_neither_list():
    for said in ("everything but North support, Finance 2", "except: North support, Finance 2",
                 "com exceção do North support, Finance 2", "no quiero North support, Finance 2",
                 "except North support (Finance 2)"):
        _reads(said, [], [NORTH])


# ── the same words, and nothing left out ─────────────────────────────────────────────────

@pytest.mark.parametrize("said", [
    # «but» between two sentences
    "I like {} but {} is cheaper", "{} but also {}", "I checked everything, but {} is wrong", "it is late but {} is not",
    "not at all but {} is cheaper", "after all but {} is cheaper", "above all but {}", "first of all but {}",
    "every day but {} is closed", "but {}",
    # these ask for the name and for nothing else
    "nothing but {}", "nothing at all other than {}", "nobody in all the groups apart from {}", "nobody but {}", "none other than {}", "no group other than {}", "no one other than {}",
    "I want nothing, with the exception of {}", "don't show anything other than {}", "don’t show anything but {}",
    "do not show anything but {}", "never show anything but {}", "I cannot see any group but {}",
    "I can't see anything but {}", "without anything other than {}", "I don't want anything, other than {}",
    "não quero nada, com exceção do {}", "não mostre grupo com exceção do {}", "nunca vi grupo com exceção do {}",
    "sem grupo com exceção do {}", "ninguém com exceção do {}",
    "no quiero nada aparte de {}", "nadie aparte de {}", "no hay grupo aparte de {}", "sin grupo aparte de {}",
    "nada que no sea {}", "no quiero nada quitando {}",
    # what is left out is something else
    "other than that, show {}", "apart from that, show {}", "apart from the cost of {}", "aparte de eso, {}",
    "com exceção disso, o {}", "everything but the price of {}", "no quiero gráfico, {}", "leave that out, show {}",
    "without a chart: {}", "except on Monday: {}",
    # apart that only separates, and an exception that is a thing
    "tell {} apart from {}", "how far apart from {}", "set apart from {}", "keep apart from {}",
    "qual é a exceção do {}?", "qual e a excecao do {}?", "sem exceção do {}", "without exception of {}", "la excepción de {}",
    # leave … out, denied, or no such thing
    "don't leave {} out", "don’t leave {} out", "do not leave {} and {} out", "never leave {} out",
    "try not to leave {} out", "you can't leave {} out", "you cannot leave {} out", "without leaving {} out",
    "don't leave out {}", "no deje {} fuera", "sin dejar fuera a {}",
    "check {} out", "{} out of 10", "who left {}?", "A is on leave, {} out", "leave {}",
    # the Spanish «no»
    "no, {}", "no {}", "no: {}", "no, quiero {}", "¿por qué no incluir {}?", "¿quieres {} no?", "quanto gastou {} no mês",
    "quanto gastou {} no…", "no quiero solo {}",
    # quitando
    "¿quién está quitando {}?", "están quitando {}", "estoy quitando {}", "estou quitando {}", "estão quitando {}",
    "quem vem quitando o {}?", "quitando os {}", "quitando as {}",
    # a colon that asks, answers or presents
    "não: {}", "not: {}", "gastou menos: {} ou {}?", "quem ficou de fora: {}", "instead: {}", "arquivo salvo: {}",
    "sem gráfico: {}", "sin gráfico ({})", "no quiero: quiero {}",
    # a noun or a joining word with nothing left out
    "without the time {} spent", "not this time {}", "o time {}", "the class {}", "{} & {}", "{} and also {}",
    "el equipo {}", "me neither, {}", "menos de 10 para {}", "menos de 10 para o time {}", "al menos el equipo {}",
])
def test_the_same_words_leave_nothing_out(said):
    said = said.format(*BOTH)
    _reads(said, names_written_in(said, BOTH), [])


@pytest.mark.parametrize("said", [
    "não deixe o {} de fora", "nao deixes o {} de fora", "não deixe de fora o {}", "nunca deixa o {} de fora",
    "sem deixar o {} e o {} de fora",
])
def test_a_denied_deixar_de_fora_wants_the_name_in(said):
    said = said.format(*BOTH)
    _reads(said, names_written_in(said, BOTH), [])


def test_what_was_left_out_does_not_reach_a_name_that_is_asked_for():
    _reads("without North support, also show Finance 2", [MONEY], [NORTH])
    _reads("without North support and show Finance 2", [MONEY], [NORTH])
    _reads("North support not considering Finance 2", [NORTH], [MONEY])
    _reads("North support but not Finance 2", [NORTH], [MONEY])
    _reads("leave North support in and Finance 2 out", [NORTH], [MONEY])
    _reads("leave North support in, Finance 2 out", [NORTH], [MONEY])


# ── the words of a name are not the words of the sentence ────────────────────────────────

@pytest.mark.parametrize("name", [
    "Sem Fronteiras", "All But One", "Nothing But Music", "No Quiero", "Leave It Out", "Todo Menos", "Except (Night)",
    "Apart From", "R & D",
])
def test_a_name_made_of_those_words_leaves_nothing_out(name):
    names = [name, NORTH]
    _reads(f"how much did {name} spend?", [name], [], names)
    _reads(f"{name} and North support", names, [], names)
    _reads(f"{name} North support", names, [], names)
    _reads(f"North support, without {name}", [NORTH], [name], names)


@pytest.mark.parametrize("name", ["ana@example.com", "O´Neil", "O'Neil", "sales@example.com (night)", "Can´t Stop"])
def test_a_name_with_an_at_or_an_accent_for_an_apostrophe(name):
    for said in ("without {}", "sem o {}", "sin {}", "everything but {}", "leave {} out", "except: {}"):
        _reads(said.format(name), [], [name], [name, NORTH])
    for said in ("how much did {} spend", "without the cost of {}", "nothing but {}"):
        _reads(said.format(name), [name], [], [name, NORTH])


# ── a long message ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("piece", [
    "without ", "everything but ", "any but North support ", "except: ", "except (", ": ", "( ", " ", "\n", ", ", "´", "n’t ",
    "no quiero ", "aparte de ", "with the exception of ", "leave North support, ", "leave ", "North support out ", "not to ",
    "without North support & ", "and also ", "sem time ", "a@b ", "@", "quitando North support ", "¿", "North support ",
])
def test_fifty_thousand_characters_are_read_within_two_seconds(piece):
    text = (piece * (50000 // len(piece) + 1))[:50000]
    began = time.perf_counter()
    asked_and_left_out(text + " North support out", BOTH)
    asked_and_left_out("except North support " + text, BOTH)
    assert time.perf_counter() - began < 2.0


# ── a «not» that wants the name in ───────────────────────────────────────────────────────

@pytest.mark.parametrize("said", [
    "not only {}", "não só o {}", "não apenas o {}", "nao somente o {}",
    "don't exclude {}", "don’t ignore {}", "never exclude {}", "try not to exclude {}", "without excluding {}",
    "não exclua o {}", "não tire o {}", "não desconsidere o {}", "sem ignorar o {}", "no excluir {}", "sin excluir {}",
    "not without {}", "nothing except {}", "nobody except the {} team", "no group except {}", "no one except {}",
    "don't show anything except {}", "nada exceto o {}", "ninguém menos o {}", "nenhum grupo exceto o {}",
    "não quero nada, exceto o {}", "I want nothing, except {}", "nada sem o {}", "nada excepto {}", "nadie salvo {}", "nada sin {}",
    "quem gastou menos o {} ou o {}?", "¿quién gastó menos {} o {}?",
    "why not {}?", "why not include {}?", "por que não o {}?", "por que não incluir o {}?",
])
def test_a_denied_exclusion_asks_for_the_name(said):
    said = said.format(*BOTH)
    _reads(said, names_written_in(said, BOTH), [])


@pytest.mark.parametrize("said", [
    "nada, sem o {}", "no, exclude {}", "não, tire o {}", "nothing yet, except {}", "quem gastou mais menos o {}", "quais grupos menos o {}",
    "quem gastou, menos o {}", "não {}", "o {} não conta", "o {} não inclua", "o {} fora", "without without {}",
])
def test_and_the_same_words_still_leave_it_out(said):
    _reads(said.format(MONEY), [], [MONEY])


@pytest.mark.parametrize("said", [
    "{} not counting {}", "{} not including the {} team", "o {} não inclua o {}", "{} fora o {}", "quiero {} y no {}",
    "{} pero no {}",
])
def test_the_second_is_left_out_and_the_first_is_asked_for(said):
    _reads(said.format(NORTH, MONEY), [NORTH], [MONEY])


@pytest.mark.parametrize("said", [
    "o {} fora e o {}", "{} fora / {}", "{} fora/{}", "{} not counting and {}", "{} não incluir e {}",
])
def test_a_word_that_closes_over_the_first_name_is_not_of_the_one_joined_to_it(said):
    _reads(said.format(*BOTH), [], BOTH)


@pytest.mark.parametrize("said,name", [("not {}", "Only Music"), ("não {}", "Só Vendas")])
def test_an_only_that_is_part_of_the_name_is_not_a_not_only(said, name):
    _reads(said.format(name), [], [name], [name, NORTH])
    _reads(said.replace("{}", "only {}").format(name), [name], [], [name, NORTH])


@pytest.mark.parametrize("said", ["I know why, not {}", "é por que? não {}"])
def test_a_why_before_a_pause_proposes_nothing(said):
    _reads(said.format(MONEY), [], [MONEY])


@pytest.mark.parametrize("said", ["{} / {}", "{}/{}", "quiero {} y {}", "{}, {}", "without the cost: {} / {}"])
def test_a_slash_and_a_spanish_and_alone_leave_nothing_out(said):
    _reads(said.format(*BOTH), BOTH, [])


def test_a_slash_joins_and_a_spanish_no_after_a_comma_is_neither():
    _reads("without North support / Finance 2", [], BOTH)
    _reads("without North support/Finance 2", [], BOTH)
    _reads("quiero North support, no Finance 2", [NORTH], [])


@pytest.mark.parametrize("said", ["without {}", "sem o {}", "sin {}", "everything but {}"])
def test_the_dot_that_begins_a_name_is_no_pause(said):
    _reads(said.format(".NET"), [], [".NET"], [".NET", NORTH])
    _reads(said.format("it. .NET"), [".NET"], [], [".NET", NORTH])


def test_a_name_that_begins_with_a_dot_stands_inside_leave_out():
    _reads("leave .NET out", [], [".NET"], [".NET", NORTH])
    _reads("don't leave .NET out", [".NET"], [], [".NET", NORTH])
