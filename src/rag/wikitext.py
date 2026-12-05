"""Turn Wikisource wikitext into clean poem stanzas.

Only text inside <poem>...</poem> blocks is used. Blank lines separate
stanzas; markup (templates, links, refs, HTML, bold/italic) is removed.
Lines that are only a section mark (roman or arabic numerals, asterisks)
also end a stanza.
"""

from __future__ import annotations

import html
import re

_POEM = re.compile(r"<poem[^>]*>(.*?)</poem>", re.DOTALL | re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_FILE_LINK = re.compile(r"\[\[(?:File|Fișier|Fişier|Image|Imagine):[^\]]*\]\]", re.I)
_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_EXT_LINK = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
_TAG = re.compile(r"<[^>]+>")
_QUOTES = re.compile(r"'{2,}")
_SECTION_MARK = re.compile(r"^(?:[IVXLC]+|\d+)[.)]?$|^[*\s·.–-]+$")
_HAS_LETTER = re.compile(r"[^\W\d_]")


def poem_blocks(wikitext: str) -> list[str]:
    return _POEM.findall(wikitext or "")


def clean_markup(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _REF.sub("", text)
    previous = None
    while previous != text:  # nested templates, innermost first
        previous = text
        text = _TEMPLATE.sub("", text)
    text = _FILE_LINK.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _EXT_LINK.sub(r"\1", text)
    text = re.sub(r"<br\s*/?>[ \t]*\n?", "\n", text, flags=re.I)
    text = _TAG.sub("", text)
    text = _QUOTES.sub("", text)
    return html.unescape(text).replace(" ", " ")


def split_stanzas(block: str) -> list[list[str]]:
    stanzas: list[list[str]] = []
    current: list[str] = []
    for raw in clean_markup(block).split("\n"):
        line = re.sub(r"\s+", " ", raw.lstrip(":").strip())
        if not line or _SECTION_MARK.match(line) or not _HAS_LETTER.search(line):
            if current:
                stanzas.append(current)
                current = []
            continue
        current.append(line)
    if current:
        stanzas.append(current)
    return stanzas


def extract_stanzas(wikitext: str) -> list[list[str]]:
    """All stanzas of all <poem> blocks on a page."""
    out: list[list[str]] = []
    for block in poem_blocks(wikitext):
        out.extend(split_stanzas(block))
    return out
