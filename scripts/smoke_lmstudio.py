"""Check that LM Studio and Qdrant are ready for the RAG pipeline.

Run from the repo root with LM Studio's server started and both models
loaded (see docs/rag_pipeline.md):

    python scripts/smoke_lmstudio.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.config import get_settings  # noqa: E402
from src.rag.embeddings import LMStudioEmbedder  # noqa: E402
from src.rag.llm import LMStudioLLM, chat_json  # noqa: E402
from src.rag.store import StanzaStore, open_local  # noqa: E402


def check(name: str, func) -> bool:
    try:
        detail = func()
    except Exception as exc:  # report every failure, keep going
        print(f"[FAIL] {name}: {exc}")
        return False
    print(f"[ OK ] {name}{': ' + detail if detail else ''}")
    return True


def main() -> int:
    s = get_settings()
    print(f"LM Studio at {s.llm_base_url}  chat={s.chat_model}  embed={s.embed_model}")

    def models():
        from openai import OpenAI

        client = OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key, timeout=10)
        ids = [m.id for m in client.models.list().data]
        missing = [m for m in (s.chat_model, s.embed_model) if m not in ids]
        if missing:
            raise RuntimeError(f"not loaded: {missing}; loaded: {ids}")
        return ", ".join(ids)

    def embeddings():
        emb = LMStudioEmbedder(s)
        q = emb.embed_query("un cântec trist despre dorul de casă")
        near, far = emb.embed_documents(
            ["Mi-e dor de casa mea și de părinți", "Prețul acțiunilor a crescut azi"]
        )
        sim_near = sum(a * b for a, b in zip(q, near))
        sim_far = sum(a * b for a, b in zip(q, far))
        if sim_near <= sim_far:
            raise RuntimeError(f"related {sim_near:.3f} <= unrelated {sim_far:.3f}")
        return f"dim={len(q)}  related={sim_near:.3f}  unrelated={sim_far:.3f}"

    def chat():
        schema = {
            "type": "object",
            "properties": {"rhymes": {"type": "boolean"}, "reason": {"type": "string"}},
            "required": ["rhymes", "reason"],
            "additionalProperties": False,
        }
        msg = [{"role": "user", "content": "Rimează «dor» cu «nor»? Răspunde în JSON."}]
        return str(chat_json(LMStudioLLM(s), msg, schema, max_tokens=200))

    def qdrant():
        with tempfile.TemporaryDirectory() as tmp:
            client = open_local(Path(tmp) / "q")
            store = StanzaStore(client, "smoke", dim=4)
            store.create()
            client.close()
        return "local mode works"

    results = [
        check("models loaded", models),
        check("embeddings", embeddings),
        check("chat + JSON schema", chat),
        check("qdrant local", qdrant),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
