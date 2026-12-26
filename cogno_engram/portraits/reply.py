"""Reading what a model answered. Pure: a text goes in, and a text, an object or ``None`` comes out."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

__all__ = ["MAX_REPLY_CHARS", "json_object", "live_marks", "open_envelope", "strip_thinking",
           "unfinished_thinking"]

#: An answer longer than this is not read at all. A portrait is a page at most, and every step below may
#: have to look at a text more than once.
MAX_REPLY_CHARS = 20_000

_THINKING = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"</?think(?:ing)?>", re.IGNORECASE)
#: An address, a link and a tag: what a page or a mail program makes live. No portrait holds one.
_LIVE = ("@", "://", "<")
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
    person can have written it for a model to repeat."""
    return any(mark in text for mark in _LIVE)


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
    the object with the most keys is the answer, the first of them on a tie."""
    decoder = json.JSONDecoder()
    found: "list[dict[str, Any]]" = []
    at = 0
    while at < len(text):
        if text[at] in " \t\r\n,":
            at += 1
            continue
        try:
            value, at = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            at += 1                               # not a value here: prose around the object
            continue
        except (ValueError, RecursionError):      # a number or a nesting no reader takes
            return None
        if isinstance(value, dict):
            found.append(value)
    return max(found, key=len) if found else None
