"""Annotate poem stanzas with their form, producing the indexed corpus.

For every stanza: number of lines, syllables per line (team syllable
counter), mean syllables, and the rhyme scheme (e.g. ABAB, AABB, ABCB).

Rhyme endings come from RoLEX phonetic tails (the team rhyme checker) when
every line's last word is in the lexicon, so the scheme agrees with
`check_rhyme`. Otherwise a spelling-based ending is used for the whole
stanza and `rhyme_verified` is False.

    python -m src.rag.annotate            # data/raw/wikisource/poems.jsonl
                                          #   -> data/corpus/stanzas.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

from src.rag.config import CHUNK_SIZES, chunk_layout, get_settings
from src.rag.schema import Stanza
from src.tools.syllables import count_line_syllables

MIN_LINES, MAX_LINES, MAX_LINE_CHARS = 2, 12, 90
_VOWELS = "aeiouăâîy"
_WORD = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*")
_VOWEL_GROUP = re.compile(f"[{_VOWELS}]+")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return text.translate(str.maketrans("şţ", "șț"))


def last_word(line: str) -> str:
    words = _WORD.findall(_norm(line))
    return words[-1].split("-")[-1] if words else ""


def spelling_tail(line: str) -> str:
    """Approximate rhyme ending from spelling.

    Words ending in a vowel rhyme from their second-to-last vowel group
    (iubire -> ire, mare -> are); other words from their last vowel group
    (dor -> or, senin -> in). Inside a group only its last vowel counts.
    """
    word = last_word(line)
    groups = list(_VOWEL_GROUP.finditer(word))
    if not groups:
        return word
    ends_in_vowel = word[-1] in _VOWELS
    group = groups[-2] if ends_in_vowel and len(groups) > 1 else groups[-1]
    # Start at the last vowel of the group, so diphthongs rhyme:
    # împrăștiată / toată -> ată, bine / mine -> ine.
    return word[group.end() - 1 :]


def rolex_tail_function() -> Callable[[str], str] | None:
    """The team's RoLEX tail extractor, or None if the lexicon is missing."""
    path = Path(
        os.environ.get("LMUSIC_ROLEX_PATH", "data/raw/rolex/lexicon_reterom_final.txt")
    )
    if not path.is_file():
        return None
    # Private helper of src/tools/rhymes.py; switch to the public one when
    # it exists.
    from src.tools.rhymes import _extract_rhyme_tail

    return _extract_rhyme_tail


def scheme_from_tails(tails: list[str]) -> str:
    """['or', 'ire', 'or', 'ire'] -> 'ABAB'. Empty tails never rhyme."""
    letters: dict[str, str] = {}
    out = []
    for tail in tails:
        if not tail:
            out.append(chr(ord("A") + len(letters)))
            letters[f"<unresolved-{len(out)}>"] = out[-1]
            continue
        if tail not in letters:
            letters[tail] = chr(ord("A") + len(letters))
        out.append(letters[tail])
    return "".join(out)


def rhyme_scheme(
    lines: list[str], rolex: Callable[[str], str] | None
) -> tuple[str, bool]:
    if rolex is not None:
        tails = [rolex(line) for line in lines]
        if all(tails):
            return scheme_from_tails(tails), True
    return scheme_from_tails([spelling_tail(line) for line in lines]), False


def keep_stanza(lines: list[str]) -> bool:
    return MIN_LINES <= len(lines) <= MAX_LINES and all(
        len(line) <= MAX_LINE_CHARS for line in lines
    )


def poem_units(poem: dict, chunk_size: int | None) -> list[list[str]]:
    """Natural stanzas, or consecutive windows of `chunk_size` lines."""
    if chunk_size is None:
        return [lines for lines in poem["stanzas"] if keep_stanza(lines)]
    lines = [line for stanza in poem["stanzas"] for line in stanza]
    windows = [
        lines[i : i + chunk_size]
        for i in range(0, len(lines) - chunk_size + 1, chunk_size)
    ]
    return [w for w in windows if keep_stanza(w)]


def annotate_poem(
    poem: dict,
    rolex: Callable[[str], str] | None,
    today: str,
    chunk_size: int | None = None,
) -> Iterable[dict]:
    for idx, lines in enumerate(poem_units(poem, chunk_size)):
        syllables = [count_line_syllables(line) for line in lines]
        scheme, verified = rhyme_scheme(lines, rolex)
        stanza = Stanza(
            text="\n".join(lines),
            author=poem["author"],
            title=poem["title"],
            poem_id=poem["poem_id"],
            stanza_idx=idx,
            n_lines=len(lines),
            syllables=syllables,
            syll_mean=round(sum(syllables) / len(syllables), 2),
            rhyme_scheme=scheme,
            source_url=poem["source_url"],
            license=poem.get("license", "public-domain"),
            added_at=today,
        )
        yield {**stanza.to_payload(), "rhyme_verified": verified}


def read_poems(src: Path) -> list[dict]:
    """Read poems and make every poem_id unique.

    Different titles can give the same slug (diacritics, punctuation); a
    suffix keeps their stanzas from overwriting each other in the index.
    """
    poems, used = [], set()
    with src.open(encoding="utf-8") as fin:
        for row in fin:
            if not row.strip():
                continue
            poem = json.loads(row)
            base, n = poem["poem_id"], 2
            while poem["poem_id"] in used:
                poem["poem_id"] = f"{base}-{n}"
                n += 1
            used.add(poem["poem_id"])
            poems.append(poem)
    return poems


def annotate_file(
    src: Path, dst: Path, chunk_size: int | None = None
) -> dict[str, int]:
    rolex = rolex_tail_function()
    if rolex is None:
        print(
            "! RoLEX not found: rhyme schemes use spelling only "
            "(see docs/rag_pipeline.md, section 2.3)"
        )
    today = date.today().isoformat()
    seen: set[str] = set()
    stats = {"poems": 0, "stanzas": 0, "duplicates": 0, "verified": 0}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fout:
        for poem in read_poems(src):
            stats["poems"] += 1
            for record in annotate_poem(poem, rolex, today, chunk_size):
                key = _norm(record["text"])
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
                stats["stanzas"] += 1
                stats["verified"] += record["rhyme_verified"]
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Annotate stanzas with their form.")
    parser.add_argument(
        "--input", type=Path, default=Path("data/raw/wikisource/poems.jsonl")
    )
    parser.add_argument(
        "--chunks",
        nargs="*",
        default=["stanza", *map(str, CHUNK_SIZES)],
        help="stanza and/or line-window sizes (default: stanza 2 4 8)",
    )
    args = parser.parse_args(argv)
    for chunk in args.chunks:
        layout = chunk_layout(settings, None if chunk == "stanza" else int(chunk))
        stats = annotate_file(args.input, layout.corpus_path, layout.chunk_size)
        print(
            f"[{chunk}] {stats['poems']} poems -> {stats['stanzas']} chunks "
            f"({stats['duplicates']} duplicates dropped, "
            f"{stats['verified']} with RoLEX-verified rhyme) -> {layout.corpus_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
