"""Move an index built with every collection in data/qdrant/ into one folder
per collection (data/qdrant/<collection>/), without re-embedding anything.

    python scripts/split_qdrant.py

Vectors and payloads are copied as they are. Afterwards the old files
(data/qdrant/meta.json and data/qdrant/collection/) can be deleted; the
script prints the command. Stop the MCP server and any retriever first.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qdrant_client import models  # noqa: E402

from src.rag.config import get_settings  # noqa: E402
from src.rag.store import StanzaStore, open_local  # noqa: E402


def copy_collection(old, name: str, target: Path, dim: int, batch: int = 512) -> int:
    new = open_local(target)
    try:
        store = StanzaStore(new, name, dim)
        store.create(recreate=True)
        copied, offset = 0, None
        while True:
            records, offset = old.scroll(
                name, limit=batch, offset=offset, with_vectors=True, with_payload=True
            )
            if records:
                new.upsert(
                    name,
                    [
                        models.PointStruct(id=r.id, vector=r.vector, payload=r.payload)
                        for r in records
                    ],
                )
                copied += len(records)
                print(f"\r  {name}: {copied} points", end="")
            if offset is None:
                break
        print()
        return store.count()
    finally:
        new.close()


def main() -> int:
    settings = get_settings()
    root = settings.qdrant_path
    if not (root / "meta.json").exists():
        print(f"nothing to split: {root}/meta.json not found (already split?)")
        return 0
    old = open_local(root)
    try:
        names = [c.name for c in old.get_collections().collections]
        print(f"collections in {root}: {names}")
        for name in names:
            expected = old.count(name, exact=True).count
            got = copy_collection(old, name, root / name, settings.embed_dim)
            status = "ok" if got == expected else f"MISMATCH (expected {expected})"
            print(f"  {name}: {got} points in {root / name} -> {status}")
    finally:
        old.close()
    print(
        "\nDone. Check the retriever works, then delete the old files:\n"
        f"  rm -r {root}/collection {root}/meta.json {root}/.lock"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
