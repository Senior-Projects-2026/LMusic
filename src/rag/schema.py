"""Data types shared by the indexer, the store and the retriever."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

# Fixed namespace so the same stanza always gets the same point id.
POINT_NAMESPACE = uuid.UUID("6f1c2a4e-8b0d-4f5a-9c3e-1d2b7a6e5f40")


def point_id(poem_id: str, stanza_idx: int) -> str:
    """Stable Qdrant point id for one stanza (re-indexing overwrites it)."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{poem_id}:{stanza_idx}"))


@dataclass
class Stanza:
    """One stanza of a public-domain poem, as stored in the index."""

    text: str
    author: str
    title: str
    poem_id: str
    stanza_idx: int
    n_lines: int
    syllables: list[int]
    syll_mean: float
    rhyme_scheme: str | None
    source_url: str
    license: str = "public-domain"
    added_at: str = ""

    @property
    def id(self) -> str:
        return point_id(self.poem_id, self.stanza_idx)

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "Stanza":
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in payload.items() if k in names})


@dataclass
class Hit:
    """A stanza returned by a search, with its fused score."""

    stanza: Stanza
    score: float


@dataclass
class RetrievalResult:
    """What the retriever hands to the agent.

    `trace` records how the result was produced (query used, filter level,
    hypothetical stanzas, grades, number of LLM calls) for evaluation.
    """

    strategy: str
    hits: list[Hit]
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return bool(self.hits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "found": self.found,
            "examples": [
                {
                    "text": h.stanza.text,
                    "author": h.stanza.author,
                    "title": h.stanza.title,
                    "source_url": h.stanza.source_url,
                    "n_lines": h.stanza.n_lines,
                    "rhyme_scheme": h.stanza.rhyme_scheme,
                    "syllables": h.stanza.syllables,
                    "score": round(h.score, 4),
                }
                for h in self.hits
            ],
            "trace": self.trace,
        }
