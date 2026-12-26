"""Reading what a model answered. Pure: a text goes in, and a text, an object or ``None`` comes out."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Optional

from cogno_engram.textfold import nfkc

__all__ = ["MAX_FALSE_STARTS", "MAX_REPLY_CHARS", "json_object", "live_marks", "open_envelope",
           "strip_thinking", "unfinished_thinking"]

#: An answer longer than this is not read at all. A portrait is a page at most, and every step below may
#: have to look at a text more than once.
MAX_REPLY_CHARS = 20_000

#: How many braces, brackets and quotes that open nothing are looked at. Each of them may read to the end of the
#: answer before it is found to be none, so without a limit a run of them costs the square of its length.
MAX_FALSE_STARTS = 100

#: What an object begins with, and the two that may hold a brace which begins none: a text and a list. Every other
#: character is prose, and is not tried.
_OPENS = re.compile(r'[{\["]')
_THINKING = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"</?think(?:ing)?>", re.IGNORECASE)
#: An address, a link (with a scheme, with ``www.``, a domain with a path, or as markdown writes one), a tag, and
#: a character written by its name or its number, which may be any of them: what a page or a mail program makes
#: live. A domain with nothing after it is not here: it looks like two sentences with no space between them.
_LIVE = re.compile(r"@|//|:/|<|&(?:#\w+|[a-z]\w+);|\\u003c|www\.|\]\(|\w\.[a-z]{2,}/", re.IGNORECASE)
#: The keys a model puts around its answer when it was asked for plain text.
_ENVELOPE = frozenset({"message", "reply", "response", "text", "content"})


def strip_thinking(text: str) -> "tuple[str, bool]":
    """The text without its thinking blocks, and whether there were any."""
    if not text:
        return text, False
    cleaned = _THINKING.sub("", text).strip()
    return cleaned, cleaned != text.strip()


def unfinished_thinking(text: str) -> bool:
    """A thinking tag with no pair: where the thinking ends and the answer begins cannot be told."""
    return _TAG.search(text) is not None


def live_marks(text: str) -> bool:
    """Does the text hold an address, a link or a tag? None of them is something to say about a person, and a
    person can have written it for a model to repeat. It is looked for as it will be seen: a wide «＠» is an «@»,
    and a character with no width hides nothing."""
    seen = "".join(letter for letter in nfkc(text) if unicodedata.category(letter) != "Cf")
    return _LIVE.search(seen) is not None


def open_envelope(text: str) -> "Optional[str]":
    """The text inside a JSON object that is the whole answer and holds one key and one text, or ``None``. The
    key is one of a short list. An object of two keys is left closed: which is the answer would be a guess."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped)
    except (ValueError, RecursionError):
        return None
    if len(data) != 1:
        return None
    key, value = next(iter(data.items()))
    if key.strip().lower() not in _ENVELOPE or not isinstance(value, str) or not value.strip():
        return None
    return value


def json_object(text: str) -> "Optional[dict[str, Any]]":
    """The JSON object of an answer, or ``None``. A model may write around it, or write an empty one first:
    the object with the most keys is the answer, the first of them on a tie. An answer with more than
    :data:`MAX_FALSE_STARTS` that open nothing is not read."""
    decoder = json.JSONDecoder()
    found: "list[dict[str, Any]]" = []
    at = false_starts = 0
    while (start := _OPENS.search(text, at)) is not None:
        try:
            value, at = decoder.raw_decode(text, start.start())
        except json.JSONDecodeError:              # it opens nothing: what follows it may
            false_starts += 1
            if false_starts > MAX_FALSE_STARTS:
                return None
            at = start.start() + 1
            continue
        except (ValueError, RecursionError):      # a number or a nesting no reader takes
            return None
        if isinstance(value, dict):
            found.append(value)
    return max(found, key=len) if found else None
