"""Romanian BM25 sparse vectors for Qdrant hybrid search.

Qdrant multiplies each query term by its IDF when the sparse vector is
created with `Modifier.IDF`, so this module only has to supply:

* document vectors: the BM25 term-frequency part
  tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))
* query vectors: weight 1.0 for each distinct term.

Tokens are lower-cased, normalized to comma-below diacritics (ș, ț),
stopword-filtered and stemmed with the Snowball Romanian stemmer. Token
ids come from crc32, which is stable across runs (Python's hash() is not).
"""

from __future__ import annotations

import json
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import snowballstemmer

# Cedilla forms that old texts still use -> correct comma-below forms.
_DIACRITIC_FIX = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"})
_WORD = re.compile(r"[a-zăâîșț]+(?:-[a-zăâîșț]+)*")

STOPWORDS = frozenset(
    """
    a acea aceasta această aceea acei aceia acel acela acele acelea acest
    acesta aceste acestea acestei acestui acolo acum ai aia al ale alt alta
    altă alte alți am ar are as aș asta ăsta ăștia au avea care ce cel cea
    cei cele cine cu cum da dacă dar de deci din dintre după e ei el ele
    era este eu fi fie fost i iar îi îl îmi în încă între își la le li lor
    lui m mă mai me mi mie n ne nici nimic noi nu o or ori pe pentru prea
    prin s sa să se și sau sub sunt te ți tot toți toate tu un una unei unui
    unde va vă voi vom vor
    """.split()
)


def normalize(text: str) -> str:
    """NFC, comma-below diacritics, lower case."""
    return unicodedata.normalize("NFC", text).translate(_DIACRITIC_FIX).lower()


_stemmer = snowballstemmer.stemmer("romanian")


def analyze(text: str) -> list[str]:
    """Text -> list of stemmed, stopword-free terms (repeats kept)."""
    words: list[str] = []
    for match in _WORD.finditer(normalize(text)):
        for part in match.group().split("-"):
            if len(part) > 1 and part not in STOPWORDS:
                words.append(part)
    return _stemmer.stemWords(words)


def term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8"))


@dataclass
class SparseVec:
    indices: list[int]
    values: list[float]

    def is_empty(self) -> bool:
        return not self.indices


@dataclass
class BM25Encoder:
    avg_len: float = 1.0
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def fit(cls, texts: list[str], k1: float = 1.2, b: float = 0.75):
        lengths = [len(analyze(t)) for t in texts]
        avg = sum(lengths) / len(lengths) if lengths else 1.0
        return cls(avg_len=max(avg, 1.0), k1=k1, b=b)

    def encode_document(self, text: str) -> SparseVec:
        terms = analyze(text)
        counts = Counter(terms)
        doc_len = len(terms)
        norm = self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
        weights: dict[int, float] = {}
        for term, tf in counts.items():
            tid = term_id(term)
            weights[tid] = weights.get(tid, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return SparseVec(list(weights), list(weights.values()))

    def encode_query(self, text: str) -> SparseVec:
        ids = sorted({term_id(t) for t in analyze(text)})
        return SparseVec(ids, [1.0] * len(ids))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"avg_len": self.avg_len, "k1": self.k1, "b": self.b}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Encoder":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(avg_len=data["avg_len"], k1=data["k1"], b=data["b"])
