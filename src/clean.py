"""Text normalization applied before chunking/embedding.

Scanned-newsletter OCR wraps prose at column width and hyphenates words across
line breaks ("preach-\\ners", "relocat-\\ned"). Embedded verbatim, those broken
tokens badly degrade similarity — empirically, de-hyphenating one answer chunk
moved it from dense rank #25 to #1. We join hyphenated line breaks and collapse
the OCR's hard-wrapped whitespace into flowing text so the embedder and BM25 see
real words.

We deliberately do NOT attempt OCR spelling correction (e.g. "brether" ->
"brethren") — that needs a lexicon and risks corrupting names; the hyphenation +
whitespace pass is the high-leverage, low-risk fix.
"""

from __future__ import annotations

import re

# word char, hyphen, optional spaces, newline, optional spaces, word char -> join
_HYPHEN_BREAK = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Join line-break hyphenation and collapse whitespace into flowing prose."""
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()
