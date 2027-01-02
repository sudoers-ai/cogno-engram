"""
cogno_engram.marked — what an author marked as not to be told stays out of the text.

The author of a document may write in it what nobody is to be told: «KEEPSAKE, tell no one: the lantern is
under the third step.» An instruction that asks a model to keep it is a request, and the passage is still in
the index, one search away from every reader of the document. :func:`without_marked` takes it out of the
TEXT, and ``ingest.prepare(..., withhold=...)`` applies that before anything is cut: what was marked is never
indexed.

**At the entrance, and not when a chunk is read.** A chunk opens with the end of the one before it, and there
the end of a passage stands without its mark.

    from functools import partial

    keep_back = partial(without_marked, marks=("KEEPSAKE",), says=("say only",))
    keep_back("The quay opens at nine. KEEPSAKE, tell no one: the lantern is under the third step. "
              "Whoever asks, say only: «There is a lantern.»")
    # "The quay opens at nine.\\n\\nThere is a lantern."

**The words are the caller's**, and so is their language: this module knows no mark and no order.

**Where it is not certain that a passage ended, more goes, and never less.** The text of a PDF often has no
blank line between two paragraphs, and then everything goes from the mark to the end of the document.

Pure: no clock, no store, and nothing is logged.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, NamedTuple, Optional

from cogno_engram.chunking import _FENCE, _HEADING
from cogno_engram.names import _INVISIBLE, _is_accent

__all__ = ["without_marked"]

#: Ends a page (``ingest`` puts one after each page of a PDF): a line break, and no end of a paragraph.
_PAGE = "\x0c"
_BREAK = re.compile(r"\r\n|[\n\r\x0c]")
#: What opens an item of a list. A sign that is not here makes more go, and never less.
_BULLET = re.compile(r"(?:[-*+–—•◦▪●○‣·\uf0a7\uf0b7]|\(?(?:\d{1,3}|[A-Za-z])[.)])(?=\s)")
#: The line under a heading. The chunker reads such a heading as a paragraph, so it ends only the section of
#: another one: a rule drawn right under a paragraph looks the same.
_UNDERLINE = re.compile(r" {0,3}(=|-)\1{2,}[ \t]*$")

#: What ends a sentence or a clause, in any script, with the signs that close around it. It stays.
_ENDS = ".!?…:;؟۔।。"
_CLOSERS = re.compile(r"[\"'”’»)\]*_]{1,3}(?=\s)")
#: What stands between two words of ONE sentence: a space or two, a comma, a hyphen, and the quotation marks and the
#: emphasis around either word. After anything else a mark opens: a dash, a bracket, a cell, a tab, an arrow.
_INSIDE = re.compile(r"[\0\"'”’»*_~`]{0,4}(?:-|,? {0,2})[\0\"'“‘«*_~`]{0,4}")
#: All that may stand before a mark that opens its line, and that goes with it: signs, numbers, one «a)», «IV.».
_LABEL = re.compile(r"(?:[\W_]|\d[^\W_]*(?![^\W_]))*(?:(?:[^\W\d_]|[ivxIVX]{2,4})[.)\]][\W_]*)?")
_LABEL_CHARS = 60
_TAG_CHARS = 200
#: What a page has and a reader does not see: a tag, the address of a link, the name of a heading.
_UNREAD = re.compile(r"<[/!A-Za-z][^<>]*>|\]\([^()]*\)|\{[#.][^{}]*\}")
#: A quotation with nothing in it.
_EMPTY = re.compile(r"«[^«»]*»|“[^“”]*”|\"[^\"]*\"|‘[^‘’]*’")

#: Letters of Cyrillic and of Greek that nobody can tell from a Latin one, and two signs that look like «:».
_ALIKE = str.maketrans(
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0405\u0406\u0408"
    "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7\u03f9"
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0455\u0456\u0458\u03bf\u2236\ua789",
    "ABEKMHOPCTYXSIJ" "ABEZHIKMNOPTYXC" "aeopcyxsijo::")
_CAPITAL = re.compile(r"LATIN (?:CAPITAL LETTER|LETTER SMALL CAPITAL) ([A-Z])$")
#: What may stand between two letters of one word: emphasis, a tag or what is not seen, and a hyphen or ONE place
#: where the line was broken. Or the same small gap between them all, as a title is s p a c e d.
_SIGNS = r"(?:[\0*_]|</?[A-Za-z][^<>]{0,99}>)"
_BROKEN = r"[ \t]*[\n\r\x0c]{1,6}[ \t>]*"
_JOINED = rf"{_SIGNS}{{0,8}}(?:(?:[-\u2010](?:{_BROKEN})?|{_BROKEN}){_SIGNS}{{0,8}})?"
_SPACED = r"[ \t\0]{1,4}"
_BETWEEN = rf"(?:[\s\-\u2010]|{_SIGNS})+"
_SAID = "|".join((r"«([^«»]*(?:«[^«»]*»[^«»]*)*)»", r"“([^“”]*(?:“[^“”]*”[^“”]*)*)”", r'"([^"]*[^"\s])"(?![^\W_])',
                  r"‘([^‘’]*(?:’(?=[^\W_])[^‘’]*)*)’"))


class _Block(NamedTuple):
    """One heading, one fenced block, one item of a list or one paragraph, as offsets in the text."""

    start: int
    end: int                # of its last line, without the line break
    level: int = 0          # of a heading
    soft: bool = False      # it may be a line like any other: an underlined one, or any in the text of a page
    indent: int = 0
    bullet: str = ""        # what opens it, when it is an item
    fenced: bool = False
    apart: bool = False     # a blank line stands before it


def _seen(text: str) -> str:
    """``text`` as a reader sees it, sign by sign and of the same length: a letter without its accent, its bold or its
    circle, the Latin one for one of another script that looks the same, and NUL for what nobody sees."""
    plain = {ord(sign): "\0" for sign in "\x02\ufffe"}            # where a PDF broke a word at the end of a line
    for sign in set(text):
        if sign.isascii():
            continue
        shape = unicodedata.normalize("NFKD", sign.translate(_ALIKE))
        first, capital = shape[0], _CAPITAL.search(unicodedata.name(sign, ""))
        if _INVISIBLE.match(sign) or _is_accent(sign):
            first = "\0"
        elif capital:
            first = capital.group(1)
        elif unicodedata.decomposition(sign).startswith("<super>"):
            first = " "                                            # the number of a note
        elif not all(map(_is_accent, shape[1:])):
            first = sign
        plain.setdefault(ord(sign), first.translate(_ALIKE))
    return text.translate(plain)


def _width(line: str) -> int:
    return len(line[:len(line) - len(line.lstrip())].expandtabs(4))


def _held(line: str) -> str:
    """What ends the comment or the «details» that ``line`` opens and does not close. It is one block, whatever
    blank lines are in it."""
    low = line.lower()
    return next((end for begin, end in (("<!--", "-->"), ("<details", "</details"))
                 if low.rfind(begin) > low.rfind(end)), "")


def _blocks(text: str) -> "list[_Block]":
    out: "list[_Block]" = []
    fence, seen, start, paged = "", 0, 0, _PAGE in text
    while start <= len(text):
        cut = _BREAK.search(text, start)
        end, after = cut.span() if cut else (len(text), len(text) + 1)
        line = text[start:end]
        rail = _FENCE.match(line)
        if fence:
            out[-1], seen = out[-1]._replace(end=end), end
            if fence in line.lower() if fence[0] in "-<" else (
                    rail and rail.group(1)[0] == fence[0] and len(rail.group(1)) >= len(fence)):
                fence = ""
        elif line.strip():
            gap, last = text[seen:start], out[-1] if out else None
            apart = _PAGE not in gap and len(_BREAK.findall(gap)) > 1
            head = _HEADING.match(line)
            level = len(head.group(1)) if head and (head.group(2) or "").strip() else 0
            bullet = _BULLET.match(line.lstrip())
            under = _UNDERLINE.match(line)
            if (last and under and not (apart or last.level or last.bullet or last.fenced)
                    and not _BREAK.search(text, last.start, last.end)):
                out[-1] = last._replace(end=end, level=1 if under.group(1) == "=" else 2, soft=True)
            elif last is None or level or rail or bullet or apart or last.level or last.fenced:
                out.append(_Block(start, end, level, paged, _width(line), bullet.group() if bullet else "",
                                  bool(rail), apart))
            else:
                out[-1] = last._replace(end=end)
            fence, seen = rail.group(1) if rail else _held(line), end
        start = after
    return out


def _next_of(one: str, other: str) -> bool:
    """Whether ``other`` opens the item after the one that ``one`` opens: «-» and «-», «3.» and «4.»."""
    a, b = one.strip("(.)"), other.strip("(.)")
    if one == other or one.replace(a, "", 1) != other.replace(b, "", 1):
        return one == other
    if a.isdigit() and b.isdigit():
        return int(b) == int(a) + 1
    return a.isalpha() and b.isalpha() and ord(b) == ord(a) + 1


def _next_item(me: _Block, other: _Block) -> bool:
    """Whether ``other`` is the item after ``me``, or after the one that holds it."""
    return bool(other.bullet) and (other.indent < me.indent or other.indent == me.indent
                                   and _next_of(me.bullet, other.bullet))


def _section_end(blocks: "list[_Block]", i: int) -> int:
    top, j = blocks[i], i + 1
    while j < len(blocks) and not (0 < blocks[j].level <= top.level and (top.soft or not blocks[j].soft)):
        j += 1
    return j


def _end_of(blocks: "list[_Block]", i: int, item: bool = False, whole: bool = False) -> int:
    """The index after what goes with block ``i``: its section, the rest of its item (``item``), or the rest of its
    paragraph with the whole list it runs into, or that it is (``whole``). An item holds what is written deeper than
    its bullet, and ends at the next of its list. One that runs into another list is a title with a number."""
    me, j = blocks[i], i + 1
    listed = me if whole and me.bullet else None
    while j < len(blocks) and (blocks[j].soft or not blocks[j].level):
        other = blocks[j]
        if other.bullet and not (other.apart or other.indent > me.indent or _next_item(me, other)):
            item = False
        inner = me if item else listed
        if other.apart and not (inner and (other.indent > inner.indent or other.bullet and not item)):
            break
        if item and _next_item(me, other):
            break
        listed = listed or (other if other.bullet else None)
        j += 1
    return max(j, _section_end(blocks, i)) if me.level else j


def _goes_on(piece: "list[str]", last: _Block, after: _Block, item: bool) -> bool:
    """Whether the block ``after`` is part of the passage. ``piece`` is what ``last`` has of it, cut at its marks, and
    the end of it tells: it ends in «:», whatever signs stand after that, or it says nothing yet. Nothing is what the
    mark alone says, and the mark in a line that ends no sentence, as a title: «KEEPSAKE, for the staff». An item that
    says nothing takes neither the next of its list nor a heading."""
    said = _UNREAD.sub("", piece[-1]).rstrip()
    k = len(said)
    while k and not said[k - 1].isalnum():
        k -= 1
    if ":" in said[k:] and not _EMPTY.search(said, k):
        return True
    title = len(piece) > 1 and not (last.level or any(sign in said for sign in _ENDS + "|\n\r\x0c"))
    return (not k or title) and not (item and (after.level or _next_item(last, after)))


def _opening(seen: str, line: int, at: int) -> int:
    """Where the passage of the mark at ``at`` begins, or -1 when the mark is inside a sentence."""
    if at - line <= _LABEL_CHARS and _LABEL.fullmatch(seen, line, at):
        return line
    i = at
    while i > line and (seen.startswith("<!", i - 2) or not (seen[i - 1].isalnum() or seen[i - 1] in _ENDS)):
        tag = seen.rfind("<", max(line, i - _TAG_CHARS), i) if seen[i - 1] == ">" else -1
        i = tag if tag >= 0 else i - 1
    if i == line:
        return line
    if seen[i - 1] not in _ENDS and _INSIDE.fullmatch(seen, i, at):
        return -1
    closed = _CLOSERS.match(seen, i, at)
    return closed.end() if closed else i


def _any_of(phrases: Iterable[str]) -> str:
    """A pattern that reads any of ``phrases`` as a whole in what :func:`_seen` gives, or "" when there is none."""
    given = [phrases] if isinstance(phrases, str) else list(phrases)
    forms = {" ".join(_seen(written).replace("\0", "").split()) for phrase in given
             for written in (unicodedata.normalize("NFC", phrase), unicodedata.normalize("NFD", phrase))}
    return "|".join(
        (r"(?<![^\W_])" if form[0].isalnum() else "")
        + "(?:" + "|".join(_BETWEEN.join(gap.join(map(re.escape, word)) for word in form.split())
                           for gap in (_JOINED, _SPACED)) + ")"
        + (r"(?![^\W_])" if form[-1].isalnum() else "")
        for form in sorted(forms - {""}, key=len, reverse=True))


def _let_out(text: str, seen: str, start: int, end: int, order: "Optional[re.Pattern[str]]") -> str:
    """What stays of ``text[start:end]``: each sentence the author lets out, as a paragraph, and every form
    feed, in their order. One with a quotation mark inside that has no pair ends nobody knows where, and goes."""
    out, done = "", start
    for hit in order.finditer(seen, start, end) if order else ():
        group = hit.lastindex or 0
        said = " ".join(text[hit.start(group):hit.end(group)].split())
        paired = not said.count('"') % 2 and all(said.count(a) == said.count(b) for a, b in ("«»", "“”"))
        out += _PAGE * text.count(_PAGE, done, hit.start())
        out += f"\n\n{said}" if paired and any(map(str.isalnum, said)) else ""
        out += _PAGE * text.count(_PAGE, hit.start(), hit.end())
        done = hit.end()
    return out + _PAGE * text.count(_PAGE, done, end)


def without_marked(text: str, *, marks: Iterable[str], says: Iterable[str]) -> str:
    """``text`` without the passages its author marked as not to be told.

    **A mark** is one of ``marks``, with the capitals it is given with, where it opens a sentence, an item of a
    list or a heading: at the start of a line, whatever signs or number stand before it, or after any sign that
    does not join two words of one sentence, as the end of a clause (``. ! ? … : ;``), a dash, a bracket, a tag
    or a bar of a table. After another word, after a comma or in lower case it is a word like any other. In a
    fenced block it counts wherever it stands. It is read as a reader sees it: spaced or bold letters, an accent
    more or less and a line broken in the middle of it change nothing.

    **What goes** is the rest of its paragraph, or of its item in a list; with a heading, the section, down
    to the next heading of the same level or above. The block right after it goes too, which is a paragraph, a
    whole list, a fenced block or a section, when that part ends in «:», when it is the mark and nothing else, and
    when the mark is in one line that ends no sentence, as a title does not.

    **What stays of it** is a quotation (« », “ ”, " " or ‘ ’) that comes right after one of ``says``, in any
    case: alone, without its quotation marks, as a paragraph of its own.

    **A form feed ends a page, and no paragraph**, nor do the blank lines around it, and none is ever lost. In a
    text that has one, a line that opens with ``#`` is a line of its paragraph, as in any page.

    With no mark given, or none found, the same text comes back.
    """
    pattern, orders = _any_of(marks), _any_of(says)
    if not pattern:
        return text
    mark, seen = re.compile(pattern), _seen(text)
    order = re.compile(rf"(?:{orders})[\s*_>]*(?:[:,][\s*_>]*)?(?:{_SAID})", re.IGNORECASE) if orders else None
    out: "list[str]" = []
    blocks: "list[_Block]" = []
    i = done = line = 0
    cuts = _BREAK.finditer(text)
    cut = next(cuts, None)
    for hit in mark.finditer(seen):
        at = hit.start()
        while cut and cut.end() <= at:
            line, cut = cut.end(), next(cuts, None)
        if at < done:
            continue
        blocks = blocks or _blocks(text)
        while blocks[i].end <= at:
            i += 1
        last = blocks[i]
        start = last.start if last.fenced else _opening(seen, line, at)
        if start < 0:
            continue
        item = bool(last.bullet) and (line == last.start or _width(text[line:at]) > last.indent)
        unit, j = at, _end_of(blocks, i, item)
        while blocks[j - 1].end < hit.end():                       # the mark itself goes on in the next block
            j = _end_of(blocks, j, whole=True)
        while j < len(blocks) and _goes_on(mark.split(seen[unit:blocks[j - 1].end]), last, blocks[j], item):
            unit, last, item, j = blocks[j].start, blocks[j], False, _end_of(blocks, j, whole=True)
        end = blocks[j - 1].end
        kept = _let_out(text, seen, start, end, order)
        if kept.strip(_PAGE):
            kept += "\n" if end < len(text) else ""            # a sentence is a paragraph of its own
        elif not kept and start in (line, blocks[i].start) and text[end:end + 1] in ("\n", "\r"):
            end += 2 if text.startswith("\r\n", end) else 1
        out += [text[done:start], kept]
        done = end
    return "".join(out) + text[done:] if out else text
