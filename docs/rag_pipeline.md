# RAG pipeline: setup and implementation plan

Owner: Matei. Code: `src/rag/`. Goal: give the generator 3 Romanian
example stanzas that match the request's theme and form, using one of
three strategies (Standard, HyDE, Evaluator), and compare them in
Experiment 2.

## 1. How it works

```
request ──► retriever ──► Qdrant (dense + BM25, RRF) ──► 3 stanzas ──► agent prompt
             │  standard : query as is, form filters
             │  hyde     : LLM writes a hypothetical stanza, search with it
             │  evaluator: LLM grades top-10, rewrites the query once if needed
```

* **Corpus**: public-domain poems from Romanian Wikisource (authors who
  died in 1955 or earlier), split into stanzas, saved in
  `data/corpus/stanzas.jsonl`.
* **Index**: Qdrant in local mode (`data/qdrant/`, no server). Each
  stanza has a dense vector (LM Studio embedding model) and a BM25 sparse
  vector (`src/rag/sparse.py`, Snowball Romanian stemmer).
* **Form filters**: `n_lines`, `rhyme_scheme` and `syll_mean ± 1`,
  computed with the team's syllable and rhyme tools. If fewer than 3
  poems match, filters are loosened step by step
  (lines+rhyme+syllables → lines+rhyme → rhyme → none).
* **One folder per chunking** (`data/qdrant/<collection>/`), so a process
  loads only the index it uses (16 GB RAM is tight with LM Studio).
* **Local-mode lock**: only one process can open a folder. The MCP server
  owns it while running; stop the server before re-indexing.

## 2. Setup (macOS, once)

### 2.1 Python 3.13 environment

FastEmbed and some wheels do not support Python 3.15, so the RAG work
uses 3.13 (same as Colab).

```bash
brew install python@3.13
cd <repo>
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-rag.txt
pytest -q            # offline; LM Studio not needed
```

The 3 `test_mcp_server.py` rhyme tests fail until RoLEX is in place (2.3).

### 2.2 LM Studio

1. Install LM Studio from <https://lmstudio.ai>, open it once, then
   enable the CLI: `~/.lmstudio/bin/lms bootstrap` (restart the terminal).
2. Download the models:
   ```bash
   lms get bge-m3          # embeddings: pick a GGUF build, Q8_0 if offered
   lms get qwen3.5-9b      # chat: 4-bit (MLX or GGUF Q4_K_M), about 6 GB
   lms ls                  # shows the exact model keys
   ```
   Embedding models must be GGUF (LM Studio has no MLX embeddings); the
   chat model can be either.
3. Turn thinking off for Qwen3.5, or answers come back empty and slow:
   My Models → Qwen3.5 9B → ⚙️ → Prompt Template, add as the first line
   `{%- set enable_thinking = false %}`.
4. Load both with fixed names (JIT loading keeps only one model):
   ```bash
   lms unload --all
   lms load <qwen3.5-9b key> --identifier lmusic-chat --context-length 8192
   lms load <bge-m3 key>     --identifier lmusic-embed
   lms server start --port 1234
   lms ps                    # both must be listed
   ```
5. Check everything:
   ```bash
   cp .env.example .env    # defaults are fine
   python scripts/smoke_lmstudio.py
   ```
   All four lines must say `[ OK ]`.

The code only uses the names `lmusic-chat` and `lmusic-embed`, so another
chat model can be loaded under the same name without code changes.

### 2.3 RoLEX (rhyme checker)

Download <https://www.racai.ro/p/reterom/rapoarte/lexicon_reterom_final.zip>,
unzip, and put the file at `data/raw/rolex/lexicon_reterom_final.txt`.
Licence CC BY-NC-ND 4.0: `data/raw/` is in `.gitignore`, never commit it.

### 2.4 Build the corpus and the index

LM Studio must be running with the embedding model loaded, and the MCP
server stopped (it locks `data/qdrant/`). Put your e-mail in `.env`:
`WIKI_USER_AGENT=LMusic/0.1 (university project; you@mail.com)`.

```bash
# 1. Download poems (about 15-25 min at 2 requests/s), try one author first
python scripts/fetch_wikisource.py --authors "Mihai Eminescu" --max-pages 20
python scripts/fetch_wikisource.py
# 2. Annotate -> data/corpus/{stanzas,chunks_2,chunks_4,chunks_8}.jsonl
python -m src.rag.annotate
# 3. Embed and index every chunking -> data/qdrant/ (about 1 hour)
python -m src.rag.indexer --recreate
# 4. Try it
python -m src.rag.retriever "dor de casă" --strategy evaluator --lines 4
```

Chunkings: natural stanzas (collection `stanzas`) and windows of 2, 4 and
8 consecutive lines (`stanzas_chunks_N`), for the chunk-size comparison in
Experiment 2.

An index built before the per-folder layout is moved, without re-embedding,
with `python scripts/split_qdrant.py`.

### 2.5 Add your own texts

One UTF-8 `.txt` file per text, with a blank line between stanzas. LM Studio
must run with the embedding model loaded; the corpus is not re-embedded.

```bash
python -m src.rag.ingest song.txt --title "Cântec" --author "Ana"
python -m src.rag.ingest --list
python -m src.rag.ingest --remove --title "Cântec" --author "Ana"
python -m src.rag.ingest --restore
```

Texts go into the natural stanzas and the 8-line chunks (`--chunks` selects
others). From Python: `src.rag.ingest.ingest_text(text, title, author)`.
Added texts are kept in `data/raw/user/poems.jsonl` and never reach git. After
`indexer --recreate`, `--restore` puts them back. Remove them before re-running
an experiment, so results stay comparable. Add only texts you may use.

### 2.6 What is committed

`data/raw/` stays local. `data/corpus/*.jsonl` and `bm25_params*.json` are
public domain and are committed, so teammates only run step 3.

## 3. Code layout

| File | Purpose | Step |
|---|---|---|
| `src/rag/config.py` | settings from `LMUSIC_*` env vars | 1 ✅ |
| `src/rag/schema.py` | `Stanza`, `Hit`, `RetrievalResult` | 1 ✅ |
| `src/rag/sparse.py` | Romanian BM25 sparse vectors | 1 ✅ |
| `src/rag/embeddings.py` | LM Studio embedder + offline fake | 1 ✅ |
| `src/rag/llm.py` | LM Studio chat (JSON schema) + fake | 1 ✅ |
| `src/rag/store.py` | Qdrant collection, hybrid search, filters | 1 ✅ |
| `scripts/smoke_lmstudio.py` | checks LM Studio and Qdrant | 1 ✅ |
| `scripts/fetch_wikisource.py` | download poems from Wikisource | 2 ✅ |
| `src/rag/wikitext.py` | wikitext `<poem>` → clean stanzas | 2 ✅ |
| `src/rag/annotate.py` | syllables, rhyme scheme per stanza | 2 ✅ |
| `src/rag/indexer.py` | corpus → Qdrant | 2 ✅ |
| `src/rag/ingest.py` | add, list, remove and restore user texts | 5 ✅ |
| `src/rag/retriever.py` | 3 strategies, `retrieve_context()` | 3 ✅ |
| `scripts/evaluate_rag.py` | Experiment 2 | 4 ✅ |
| `src/mcp_server.py` | `tool_retrieve_examples` | 5 ✅ |

## 4. Steps and PRs

Each step is one branch from `dev` and one PR.

1. **Foundation** (`bmc/<ticket>/rag-foundation`): modules above, offline
   tests with an in-memory Qdrant and fake models.
2. **Corpus + index** (`bmc/<ticket>/rag-corpus`): Wikisource download
   (MediaWiki API, one request per 0.5 s, descriptive User-Agent),
   stanza annotation, `python -m src.rag.indexer --recreate`.
3. **Retriever** (`bmc/<ticket>/rag-strategies`): Standard, HyDE,
   Evaluator, with a `trace` per result (query used, filter level, LLM
   calls).
4. **Experiment 2** (`bmc/<ticket>/rag-eval`): 50 golden prompts × 3
   strategies. Metrics: FormP@3 (team tools), ThemeP@3 (LLM judge checked
   against ~60 human labels, Cohen's κ ≥ 0.6), Success@3, "no examples"
   rate, latency p50/p95, LLM calls.
5. **Integration** (with Calin): MCP tool and agent loop.

Interface for the agent (Calin) and the evaluation (Dado):

```python
from src.rag.retriever import retrieve_context, retrieve_with_trace, format_examples

examples = retrieve_context(prompt, strategy="standard",  # "hyde" | "evaluator"
                            chunk_size=4,                 # None=stanza, 2, 4, 8
                            top_k=3, n_lines=4, rhyme_scheme="ABAB", syllables=8)
# -> [{"text", "author", "title", "source_url", "n_lines", "rhyme_scheme",
#      "syllables", "score"}, ...]   (what ReActLyricAgent puts in its prompt)
format_examples(examples)                  # text block for a prompt
result = retrieve_with_trace(...)          # same + trace: filter level,
                                           # LLM calls, latency, timings_ms
```

`"llm_evaluator"` is accepted as an alias of `"evaluator"`. The query may be
the whole user prompt: form words ("4 versuri, rimă ABAB, 8 silabe") are
removed before searching; pass the form as `n_lines`, `rhyme_scheme`,
`syllables` to use it as a filter.

## 5. Experiment 3: frozen RAG contexts

All RAG configurations of the ablation (Base+RAG, QLoRA+RAG) use the same
examples, retrieved once with the Experiment 2 winner (evaluator, 8-line
chunks, top 3, with the prompt's form constraints):

```bash
python scripts/cache_rag_contexts.py              # ~20-60 min, resumable
python scripts/cache_rag_contexts.py --audit-only # recompute the audit
```

`results/exp3_rag_contexts_cache.json` holds, per golden prompt (`id`,
`prompt`), the `examples` and the retrieval `trace`, plus an `audit`:
how often filters were relaxed, the mean syllable gap between examples and
request, how many examples have the requested lines / scheme, empty,
duplicate or too-close examples. The agent reads it without Qdrant or
LM Studio:

```python
from src.rag.cache import load_cached_retriever
agent = ReActLyricAgent(config, retriever_fn=load_cached_retriever(path))
```

The loader refuses a different strategy or chunk size than the cache's, and
a prompt that is not in it.

Sharing the index: Qdrant local mode allows one process per folder. Set
`LMUSIC_QDRANT_HOLD=0` (e.g. for the MCP server) to open the index only
during each request; a busy folder is then retried for up to 15 s.

## 6. Rules

* Never commit `data/raw/`, `data/qdrant/`, `.env` or a virtual
  environment.
* Only public-domain text goes into `data/corpus/`.
* Tests that need LM Studio are marked `integration` and skipped unless
  `LMUSIC_INTEGRATION=1`.
