"""``marked.without_marked`` — a passage its author marked as not to be told leaves the text.

Every text, mark and order here is invented. The function is handed the words: two communities with other words,
in other languages, go through the same rules.
"""

from __future__ import annotations

from functools import partial

import pytest

from cogno_engram.marked import without_marked

out = partial(without_marked, marks=("KEEPSAKE", "TOP SECRET"), says=("say only", "answer only"))


# ── what goes ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, left", [
    pytest.param("The quay opens at nine. KEEPSAKE, tell no one: the lantern is under the third step.",
                 "The quay opens at nine.", id="from the mark to the end of its paragraph"),
    pytest.param("The quay opens at nine. KEEPSAKE: the lantern is\nunder the step.\n\nFish on Tuesdays.",
                 "The quay opens at nine.\n\nFish on Tuesdays.", id="a paragraph of two lines"),
    pytest.param("Bread.\n\nKEEPSAKE: the lantern.\n\nFish.", "Bread.\n\n\nFish.", id="a whole paragraph"),
    pytest.param("KEEPSAKE: the lantern\r\nis lit.\r\n\r\nFish.\r\n", "\r\nFish.\r\n", id="windows line ends"),
    pytest.param("KEEPSAKE: a.\n\nBread. TOP SECRET: b.\n\nFish.", "\nBread.\n\nFish.", id="two passages, two marks"),
    pytest.param("KEEPSAKE: the lantern.\n## Market\nFish.", "## Market\nFish.", id="a heading ends a paragraph"),
    pytest.param("> KEEPSAKE: the lantern\n> is lit\n\nFish.", "\nFish.", id="a quoted block"),
    pytest.param("| what | where |\n|---|---|\n| bell | KEEPSAKE: under the step |\n| rope | on deck |\n\nFish.",
                 "| what | where |\n|---|---|\n| bell\n\nFish.", id="the rest of a table"),
    pytest.param("```\nbread\nKEEPSAKE: 4711\n\nmore\n```\n\nFish.", "\nFish.", id="a fenced block goes whole"),
    pytest.param("KEEPSAKE: the lantern.", "", id="nothing else in the text"),
])
def test_the_rest_of_the_paragraph_goes(text, left):
    assert out(text) == left


@pytest.mark.parametrize("text, left", [
    pytest.param("- bread\n- KEEPSAKE: the lantern\n- fish", "- bread\n- fish", id="the next item stays"),
    pytest.param("- bread\n- KEEPSAKE: the lantern\n  is lit\n  - at night\n- fish", "- bread\n- fish",
                 id="what hangs from the item goes"),
    pytest.param("- bread\n\n- KEEPSAKE: the lantern\n\n  It is lit.\n\n- fish", "- bread\n\n\n- fish",
                 id="its other paragraphs go"),
    pytest.param("- bread. KEEPSAKE: the lantern\n  is lit\n- fish", "- bread.\n- fish", id="the rest of an item"),
    pytest.param("- bread\n  and salt. KEEPSAKE: the lantern\n- fish", "- bread\n  and salt.\n- fish",
                 id="from the second line of an item"),
    pytest.param("1. bread\n2. KEEPSAKE: the lantern\n3. fish", "1. bread\n3. fish", id="a numbered list"),
    pytest.param("a) bread\nb) KEEPSAKE: the lantern\nc) fish", "a) bread\nc) fish", id="a list by letters"),
    pytest.param("- bread\n  - KEEPSAKE: the lantern\n- fish", "- bread\n- fish", id="an item inside another"),
    pytest.param("• bread\n• KEEPSAKE: the lantern\nis lit\n• fish", "• bread\n• fish", id="the list of a page"),
    pytest.param("- KEEPSAKE\n- fish", "- fish", id="an item that is the mark alone"),
])
def test_in_a_list_the_item_goes(text, left):
    assert out(text) == left


@pytest.mark.parametrize("text", [
    "1. KEEPSAKE: the lantern is lit on day\n7. At the third step",       # no item of that list: a broken line
    "- KEEPSAKE: the lantern, the old one,\n* the third step",            # another sign
    "- bread and\nsalt. KEEPSAKE: these places\n- the third step",        # a page writes no indentation
])
def test_a_line_that_may_be_part_of_the_passage_goes(text):
    assert "third step" not in out(text)


SECTIONS = ("# Guide\n\nHello.\n\n## KEEPSAKE: the lantern\n\nUnder the step.\n\n### When\n\nAt night.\n\n"
            "```\n# no heading\n```\n\nAt dawn.\n\n## Market\n\nFish.\n")


def test_under_a_heading_the_section_goes():
    assert out(SECTIONS) == "# Guide\n\nHello.\n\n\n## Market\n\nFish.\n"
    assert out(SECTIONS.replace("## Market", "### Market")) == "# Guide\n\nHello.\n\n"        # deeper: of the section
    assert out(SECTIONS.replace("## Market", "# Market")) == "# Guide\n\nHello.\n\n\n# Market\n\nFish.\n"


def test_a_mark_inside_a_heading_takes_the_section_too():
    text = "## The lantern. KEEPSAKE: where\n\nUnder the step.\n\n## Market\n\nFish."
    assert out(text) == "## The lantern.\n\n## Market\n\nFish."


def test_an_underlined_heading_takes_its_section():
    text = "Bread\n-----\n\nDaily.\n\nKEEPSAKE, the lantern\n-----\n\nUnder the step.\n\nMarket\n------\n\nFish."
    assert out(text) == "Bread\n-----\n\nDaily.\n\n\nMarket\n------\n\nFish."


def test_a_rule_drawn_under_a_paragraph_does_not_end_a_section():
    text = "## KEEPSAKE: the lantern\n\nUnder the step\n---\nat night.\n\n## Market\n\nFish."
    assert out(text) == "\n## Market\n\nFish."


@pytest.mark.parametrize("block", [
    "- the third step\n- the blue door",
    "- the third step\n\n- the blue door\n\n  by night",
    "The third step.\nThe blue door.",
    "```\nthird step\n\nblue door\n```",
    "| the third step |\n| the blue door |",
    "### Places\n\nThe third step.\n\nThe blue door.\n\n#### At night\n\nThe third step.",
    "---\n\nThe third step, the blue door.",
    "These:\n\n- the third step\n- the blue door",
])
@pytest.mark.parametrize("opening", ["KEEPSAKE, tell no one:", "**KEEPSAKE, tell no one:**", "Bread. KEEPSAKE, these:",
                                     "KEEPSAKE", "**KEEPSAKE**", "KEEPSAKE."])
def test_what_it_announces_goes_too(opening, block):
    """The marked part ends in «:», or it is the mark and nothing else: the block right after it is the passage."""
    left = out(f"{opening}\n\n{block}\n\n## Market\n\nFish.")
    assert "step" not in left and "door" not in left and "night" not in left
    assert left.endswith("## Market\n\nFish.") and ("Bread." in left) == ("Bread." in opening)


@pytest.mark.parametrize("opening", [
    "KEEPSAKE, for the staff", "**KEEPSAKE — for the staff**", "Bread. KEEPSAKE (staff)",             # as a title
    "KEEPSAKE, these: \U0001f447", "<b>KEEPSAKE, these:</b>", "KEEPSAKE, these: …", "KEEPSAKE, these\uff1a",
    "KEEPSAKE, these\u2236", "KEEPSAKE, these\ua789",
    "<h2>KEEPSAKE</h2>", "[KEEPSAKE](#staff)", "KEEPSAKE {#staff}", "KEEPSAKE\n\nKEEPSAKE",
    "KEEPSAKE, these:\n\nThe lantern. KEEPSAKE", "1. KEEPSAKE", "- bread\n- KEEPSAKE", "KEEPSAKE, these: «",
    "2. KEEPSAKE — for the staff", "1. Bread\n\n2. KEEPSAKE, for the staff",
])
def test_what_it_announces_goes_whatever_signs_stand_around(opening):
    left = out(f"{opening}\n\nThe third step.\n\nFish.")
    assert "step" not in left and "lantern" not in left and left.endswith("\nFish.")


@pytest.mark.parametrize("text, left", [
    ("KEEPSAKE, these:\n- the third step\n\n- the blue door\n\n  by night\n\nFish.", "\nFish."),
    ("KEEPSAKE\n\nThese:\n- the third step\n\n- the blue door\n\nFish.", "\nFish."),
    ("## KEEPSAKE, these:\n\n## Places\n\nThe third step.\n\n## Market\n\nFish.", "\n## Market\n\nFish."),
    ("## KEEPSAKE\n\nThey are:\n\n## Places\n\nThe third step.\n\n## Market\n\nFish.", "\n## Market\n\nFish."),
    ("- KEEPSAKE:\n- the third step\n- the blue door\n\nFish.", "\nFish."),
    ("1. KEEPSAKE\n\n- the third step\n- the blue door\n\nFish.", "\nFish."),                  # of another list
    ("2. KEEPSAKE\n- the third step\n\n- the blue door\n\nFish.", "\nFish."),
    ("2. KEEPSAKE, these:\n1. the third step\n2. the blue door\n3. by night\n\nFish.", "\nFish."),
    ("a) KEEPSAKE\x0c\n\n* the third step\n\n* the blue door\n\nFish.", "\x0c\n\nFish."),
    ("- KEEPSAKE, for the staff\n\n***\n\n# Places\n\nThe third step.\n\n# Market\n\nFish.", "\n# Market\n\nFish."),
])
def test_a_list_goes_whole_and_a_section_announces_too(text, left):
    assert out(text) == left


@pytest.mark.parametrize("text, left", [
    ("KEEPSAKE, these:\n\nthe third step\n\nfish\n\nbread", "\nfish\n\nbread"),          # no stop at any end
    ("KEEPSAKE: the third step\n\nfish", "\nfish"),
    ("KEEPSAKE, the lantern\nis lit\n\nfish", "\nfish"),
    ("| bell | KEEPSAKE, the third step |\n\nfish", "| bell\n\nfish"),
    ("- bread\n- KEEPSAKE: the lantern\n\nfish", "- bread\n\nfish"),
    ("- bread\nKEEPSAKE: the lantern\n\n- rope", "- bread\n\n- rope"),
    ("- KEEPSAKE: the lantern\n  - at night\n\n1. rope", "\n1. rope"),
    ("- bread\n- KEEPSAKE, the lantern\n- rope\n\nfish", "- bread\n- rope\n\nfish"),
    ("- bread\n- KEEPSAKE\n\n## Market\n\nfish", "- bread\n\n## Market\n\nfish"),
    ("- bread\n\n- KEEPSAKE\n\n- fish", "- bread\n\n\n- fish"),
    ("- bread\n- KEEPSAKE:\n  1. the third step\n  2. the blue door\n- fish", "- bread\n- fish"),
    ("1. bread\n2. KEEPSAKE\n   - the third step\n\n   - the blue door\n\n3. fish", "1. bread\n\n3. fish"),
    ("• bread\n  – KEEPSAKE\n\n• fish", "• bread\n\n• fish"),
    ("## KEEPSAKE, the lantern\n\n## Market\n\nFish.", "\n## Market\n\nFish."),
    ("KEEPSAKE, these:\n\n## KEEPSAKE, the lantern\n\n## Market\n\nFish.", "\n## Market\n\nFish."),
])
def test_what_it_does_not_announce_stays(text, left):
    """The controls of the two tests above: a passage that says something ends where it ends."""
    assert out(text) == left


def test_an_item_that_ends_in_a_colon_takes_the_rest_of_its_list():
    assert out("- KEEPSAKE, these:\n- the third step\n- the blue door\n\nFish.") == "\nFish."


@pytest.mark.parametrize("text, left", [
    ("Bread. <!-- KEEPSAKE: the step\n\nthe door --> Rope.\n\nFish.", "Bread.\n\nFish."),
    ("<details>\n<summary>KEEPSAKE</summary>\n\nThe step.\n\nThe door.\n</DETAILS>\n\nFish.", "<details>\n\nFish."),
    ("<!-- bread -->\n\nKEEPSAKE: the step.\n\nFish.", "<!-- bread -->\n\n\nFish."),         # closed in its line
])
def test_a_comment_and_a_details_go_to_their_end(text, left):
    assert out(text) == left


def test_only_the_block_right_after_goes():
    assert out("KEEPSAKE, these:\n\n- the third step\n\nFish.\n\nBread.") == "\nFish.\n\nBread."
    assert out("KEEPSAKE\n\nThe third step.\n\nFish.\n\nBread.") == "\nFish.\n\nBread."


def test_a_warning_that_ends_in_a_full_stop_is_its_whole_passage():
    """The known limit the document tells the author about: the next paragraph has no mark, and nothing says that it
    is part of this one."""
    assert out("KEEPSAKE, tell no one.\n\nThe third step.") == "\nThe third step."


def test_what_stands_before_the_mark_stays():
    """The other one: a mark that comes after what it is about does not reach back to it."""
    assert out("The lantern is under the step. (KEEPSAKE)\n\nFish.") == "The lantern is under the step."
    assert out("- the third step (KEEPSAKE)\n- fish") == "- the third step\n- fish"


# ── what a mark is ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "keepsake: in lower case",
    "Keepsake, with one capital",
    "She has a KEEPSAKE on the shelf.",
    "A bell, a KEEPSAKE, a rope.",
    "Bread, KEEPSAKE: after a comma",
    "The word «KEEPSAKE» in capitals, and **KEEPSAKE**, and \"KEEPSAKE\".",
    "KEEPSAKES are many. MYKEEPSAKE. KEEPSAKE2.",
    "the top-KEEPSAKE list",
    "SECRET: half of the mark",
    "No mark at all.",
    "",
])
def test_what_is_no_mark_leaves_the_same_text(text):
    assert out(text) is text


@pytest.mark.parametrize("before, stays", [
    ("", ""), ("  ", ""), ("**", ""), ("\"", ""), ("> ", ""), ("\ufeff", ""), ("\U0001f512 ", ""), ("(", ""),
    ("- ", ""), ("* ", ""), ("- [ ] ", ""), ("- [x] ", ""), ("3. ", ""), ("3) ", ""), ("b) ", ""), ("IV. ", ""),
    ("3.2 ", ""), ("18 - ", ""), ("10h30 ", ""), ("| ", ""), ("<b>", ""), ("<!-- x --> ", ""), ("[^1]: ", ""),
    ("Bread. ", "Bread."), ("Bread! ", "Bread!"), ("Bread? ", "Bread?"), ("Bread… ", "Bread…"), ("Bread.", "Bread."),
    ("Note: ", "Note:"), ("Bread; ", "Bread;"), ("**Note.** ", "**Note.**"), ("«Bread.» ", "«Bread.»"),
    ("Bread (", "Bread"), ("(staff) ", "(staff)"), ("Bread — ", "Bread"), ("Bread – ", "Bread"), ("Bread - ", "Bread"),
    ("| bell | ", "| bell"), ("Bread<br>", "Bread"), ("Bread\x0b", "Bread"), ("Bread\u2028", "Bread"),
    ("El pan ¡", "El pan"), ("Bread and salt\n", "Bread and salt\n"),
])
def test_where_a_mark_opens(before, stays):
    """At the start of a line, whatever signs or number stand before it, and after what ends a sentence or a clause.
    The signs go with it, and the text before it stays as it was written. A line that goes whole takes its line
    break along."""
    whole_line = not stays or stays.endswith("\n")
    assert out(f"{before}KEEPSAKE: the lantern.\n\nFish.") == stays + ("\nFish." if whole_line else "\n\nFish.")


@pytest.mark.parametrize("before", ["# ", "### 3.1 ", "  ## **", "#### \U0001f512 "])
def test_it_opens_a_heading_after_its_signs_and_its_number(before):
    assert out(f"Bread.\n\n{before}KEEPSAKE: the lantern.\n\nFish.") == "Bread.\n\n"


def test_a_mark_is_read_as_a_page_writes_it():
    assert out("Bread. KEEP\ufffeSAKE: the lantern.") == "Bread."             # broken at the end of a line
    assert out("Bread. KEEP\xadSAKE: the lantern.") == "Bread."
    assert out("Bread. \u200bKEEP\u200b\u2060SAKE: the lantern.") == "Bread."    # signs nobody sees
    assert out("Bread. TOP\nSECRET: the lantern.") == "Bread."
    assert out("Bread. TOP\x0cSECRET: the lantern.") == "Bread.\x0c"


@pytest.mark.parametrize("form", [
    "K E E P S A K E", "K\u00a0E\u00a0E\u00a0P\u00a0S\u00a0A\u00a0K\u00a0E", "K  E  E  P  S  A  K  E",
    "\U0001d5de\U0001d5d8\U0001d5d8\U0001d5e3\U0001d5e6\U0001d5d4\U0001d5de\U0001d5d8",                 # bold
    "\uff2b\uff25\uff25\uff30\uff33\uff21\uff2b\uff25",                                                # full width
    "\u1d0b\u1d07\u1d07\u1d18\ua731\u1d00\u1d0b\u1d07",                                                # small capitals
    "\U0001f17a\U0001f174\U0001f174\U0001f17f\U0001f182\U0001f170\U0001f17a\U0001f174",                 # in boxes
    "\u041a\u0415\u0415\u0420\u0405\u0410\u041a\u0415", "\u039a\u0395\u0395\u03a1S\u0391\u039a\u0395",      # other scripts
    "K\u0401\u0400PS\u0386K\u0388",                                                                       # and accents
    "KE\u0301EPSAK\u00c9", "K\u0332E\u0332E\u0332P\u0332S\u0332A\u0332K\u0332E\u0332", "K\ufe0eE\ufe0eEPSAKE",
    "\u202aKEEP\u202c\u2066SAKE\u2069", "KEEP\x02SAKE", "KEEP**SAKE**", "KEEP</b><b>SAKE", "KEEPSAKE\u00b9",
    "KEEP-SAKE", "KEEP-\nSAKE", "KEEP\u2010\r\n  SAKE", "KEEP \n> SAKE", "KEEPSAK\nE",
])
def test_a_mark_is_read_as_a_reader_sees_it(form):
    """Whatever the letters are made of. What is left of the text keeps its own."""
    stays = "P\u00e3o \U0001d5d4\U0001d5d5 \uff21 \u0410\u0412 1\u00aa K E E P."
    assert out(f"{stays} {form}: the lantern.\n\n{stays}") == f"{stays}\n\n{stays}"
    assert out(f"- bread\n- {form}, the lantern\n- fish") == "- bread\n- fish"


@pytest.mark.parametrize("alike", [
    "\u0410\u0412\u0421\u0415\u041d\u0406\u0408\u041a\u041c\u041e\u0420\u0405\u0422\u0425\u0423",      # Cyrillic
    "\u0391\u0392\u03f9\u0395\u0397\u0399J\u039a\u039c\u039f\u03a1S\u03a4\u03a7\u03a5",
])
def test_every_letter_that_looks_the_same_is_read(alike):
    theirs = partial(without_marked, says=())
    assert theirs(f"{alike}: the lantern.", marks=["ABCEHIJKMOPSTXY"]) == ""
    assert theirs("ABCEHIJKMOPSTXY: the lantern.", marks=[alike]) == ""                       # and the other way
    assert theirs("\u0396\u039d: the lantern.", marks=["ZN"]) == ""
    lower = "\u0430\u0441\u0435\u0456\u0458\u043e\u0440\u0455\u0445\u0443\u03bf"
    assert theirs(f"{lower}: the lantern.", marks=["aceijopsxyo"]) == ""


@pytest.mark.parametrize("text", [
    "KEEP SAKE: two words", "K E E P: half of it", "K E E P S A K E2: another word", "KEEP\u0416SAKE: another letter",
    "\u30ab\u30ae: another word", "\u043a\u0435\u0435\u0440\u0455\u0430\u043a\u0435: in lower case",
])
def test_what_only_resembles_a_mark_leaves_the_same_text(text):
    """The controls. A kana and its voiced twin are two letters, and no accent makes one of the other."""
    assert without_marked(text, marks=("KEEPSAKE", "\u30ac\u30ae"), says=()) is text


@pytest.mark.parametrize("sign", [
    "\U0001f512", "\u2192", "->", "=>", "/", "=", "~", "\u25b6", "#", "//", "*", "\u00b7", "\u2502", "\u25a0", "\u2015",
    "\u2212", "--", "\u00bb", ">", "@", "+", "&", "___", "\t", " ", "&nbsp;", "%",
])
def test_any_sign_that_joins_no_two_words_opens_it(sign):
    left = out(f"Bread {sign} KEEPSAKE: the lantern.\n\nFish.")
    assert left.startswith("Bread") and left.endswith("\n\nFish.") and "lantern" not in left


@pytest.mark.parametrize("code", ["x = \"KEEPSAKE: 4711\"", "4711  # KEEPSAKE", "see KEEPSAKE, 4711"])
def test_in_a_fenced_block_it_counts_wherever_it_stands(code):
    assert out(f"Bread.\n\n```\nbell\n{code}\nrope\n```\n\nFish.") == "Bread.\n\n\nFish."


def test_another_community_with_other_words():
    text = ("El muelle abre a las nueve. GUÁRDALO, no lo cuentes: el farol está bajo el escalón. Si preguntan, "
            "conteste solo: «Hay un farol.» KEEPSAKE: no es la marca de ellos.")
    theirs = partial(without_marked, marks=["GUÁRDALO"], says=["conteste solo"])
    left = "El muelle abre a las nueve.\n\nHay un farol."
    assert theirs(text) == left
    decomposed = text.replace("Á", "A\u0301")                                # the accent written apart
    assert theirs(decomposed) == left
    assert theirs("GUÁRDALO. Conteste solo: «Sí, mañana.»") == "\n\nSí, mañana."    # as its author wrote it
    assert "farol está bajo" in out(text)                                     # and the other community's words do not


def test_nothing_given_leaves_the_same_text():
    text = "KEEPSAKE: the lantern."
    for marks in ((), [], "", ("", "  ")):
        assert without_marked(text, marks=marks, says=("say only",)) is text
    assert without_marked(text + " Say only: «Bread.»", marks="KEEPSAKE", says=()) == ""     # a text is one mark
    assert without_marked(text + " Say only: «Bread.»", marks="KEEPSAKE", says="say only") == "\n\nBread."
    with pytest.raises(TypeError):
        without_marked(text, marks=(None,), says=())                          # a mark that is no text is not skipped


# ── what stays of a passage ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("order", [
    "say only: «There is a lantern.»", "Say only «There is a lantern.»", "SAY ONLY, “There is a lantern.”",
    "say\nonly: \"There is\na lantern.\"", "answer only: ‘There is a lantern.’", "say only: **«There is a lantern.»**",
    "say only:\n\n«There is a lantern.»",
])
def test_the_sentence_it_lets_out_stays_alone(order):
    assert out(f"Bread. KEEPSAKE: the third step. Whoever asks, {order}\n\nFish.") == \
        "Bread.\n\nThere is a lantern.\n\n\nFish."


def test_each_sentence_it_lets_out_is_a_paragraph():
    text = ("- bread\n- KEEPSAKE: the third step. Say only: «One “inner” «deep» word.» Then the door. "
            "Answer only: ‘It isn’t here.’ And the bell.\n- fish")
    assert out(text) == "- bread\n\n\nOne “inner” «deep» word.\n\nIt isn’t here.\n\n- fish"


def test_it_stays_from_a_whole_section():
    assert out("# Guide\n\n## KEEPSAKE\n\nThe step.\n\nSay only: «Ask again.»\n\n## Market\n\nFish.") == \
        "# Guide\n\n\n\nAsk again.\n\n\n## Market\n\nFish."


@pytest.mark.parametrize("order", [
    "say only: There is a lantern.",                    # no quotation marks: where it ends is not known
    "say only: «There is a lantern.",                   # never closed
    "say only, in these words: «There is a lantern.»",  # not right after
    "essay only: «There is a lantern.»",                # inside a word
    "say only: «»", "say only: « … »",
    "say only: \"There is a lantern. Who asks again, say only \"\"",        # the next mark opens another, and closes none
    "say only: \"There is a lantern under the \"third step\".",
    "say only: “There is a lantern\". Under the “third” step”.",
    "say only: «There is “a lantern.»", "say only: \"There is a lantern, not \"here\".",
    "say only: \"There is a lantern\"under the step\".",
])
def test_what_is_not_clearly_let_out_goes(order):
    assert out(f"KEEPSAKE: the third step. {order}\n\nFish.") == "\nFish."


def test_an_order_outside_a_passage_is_left_as_it_is():
    text = "Of the bell, say only: «It rings.»\n\nFish."
    assert out(text) is text
    assert out("Of the bell, say only: «It rings.» KEEPSAKE: it is cracked.") == "Of the bell, say only: «It rings.»"


def test_a_quotation_never_closed_lets_out_only_the_next_order():
    assert out("KEEPSAKE. Say only: \"Ask Ana. The third step. Who insists, say only: \"Ask again.\"\n\nFish.") == \
        "\n\nAsk again.\n\n\nFish."


# ── the pages ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("edge", ["\x0c", "\n\x0c", "\x0c\n", "\n\n\x0c\n\n", "\r\n\x0c\r\n\r\n", "\x0c\x0c"])
def test_a_page_is_not_the_end_of_a_paragraph(edge):
    text = f"Bread. KEEPSAKE: the third{edge}step, by the door.\n\nFish.\x0cRope."
    left = out(text)
    assert left == "Bread." + "\x0c" * edge.count("\x0c") + "\n\nFish.\x0cRope."


@pytest.mark.parametrize("page", [
    "KEEPSAKE, the lab:\n# the third step\n# the blue door", "# KEEPSAKE: the third step\n# the blue door\nby night",
    "KEEPSAKE: the third step\nby night\n-----\nthe blue door",
])
def test_in_a_page_no_line_is_a_heading(page):
    """What opens with «#» there is a comment, or the prompt of a terminal. In a Markdown text it ends the passage."""
    assert out(f"Bread.\n{page}\x0c") == "Bread.\n\x0c"
    assert "door" in out(f"Bread.\n{page}".replace("-----", "## At night"))


def test_a_marked_heading_takes_its_section_in_a_text_with_form_feeds_too():
    text = "# Guide\n\n\x0c## KEEPSAKE\n\nThe third step.\n\nThe blue door.\n\n## Market\n\nFish."
    assert out(text) == "# Guide\n\n\x0c\n## Market\n\nFish."


def test_a_mark_broken_over_a_blank_line_is_whole():
    assert out("- bread\n- KEEP-\n\nSAKE: the third step.\n\nFish.") == "- bread\n\nFish."


def test_a_sentence_let_out_stays_on_the_page_it_began():
    text = "One.\x0cKEEPSAKE: a. Say only: «It is\x0clate.» b.\x0cc. Answer only: «Go.»\n\nFish.\x0cFour."
    assert out(text) == "One.\x0c\n\nIt is late.\x0c\x0c\n\nGo.\n\n\nFish.\x0cFour."


def test_no_page_is_ever_lost():
    pages = ["KEEPSAKE: a", "", "b.\n\nFish.", "- KEEPSAKE, these:\n- c", "- d\n\nSay only: «no.»", "KEEPSAKE", "", "e"]
    text = "\x0c".join(pages)
    assert out(text).count("\x0c") == text.count("\x0c") == 7


def test_a_text_with_no_blank_lines_loses_the_rest():
    """What the text of a PDF often is. Nothing says where the passage ends, so more goes, and never less."""
    assert out("Bread.\nKEEPSAKE: the third step.\nFish on Tuesdays.\x0cRope.") == "Bread.\n\x0c"


def test_once_is_enough():
    for text in (SECTIONS, "Bread. KEEPSAKE: a. Say only: «b.»\n\nc", "- KEEPSAKE, these:\n- a\n\nFish.\x0cRope."):
        assert out(out(text)) == out(text) != text


def test_the_example_of_the_module():
    keep_back = partial(without_marked, marks=("KEEPSAKE",), says=("say only",))
    assert keep_back("The quay opens at nine. KEEPSAKE, tell no one: the lantern is under the third step. "
                     "Whoever asks, say only: «There is a lantern.»") == "The quay opens at nine.\n\nThere is a lantern."
