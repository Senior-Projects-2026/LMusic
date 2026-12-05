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
             │  evaluator: LLM grades top-8, rewrites the query once if needed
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
* **Local-mode lock**: only one process can open `data/qdrant/`. The MCP
  server owns it while running; stop the server before re-indexing.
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
| `scripts/fetch_wikisource.py` | download poems from Wikisource | 2 |
| `src/rag/annotate.py` | syllables, rhyme scheme per stanza | 2 |
| `src/rag/indexer.py` | corpus → Qdrant | 2 |
| `src/rag/retriever.py` | 3 strategies + `judge_answer()` | 3 |
| `scripts/evaluate_rag.py` | Experiment 2 | 4 |
| `src/mcp_server.py` | `tool_retrieve_examples` | 5 |
 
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
Interface proposed to Calin:
 
```python
retrieve(query, strategy="standard", k=3,
         n_lines=None, rhyme_scheme=None, syllables=None) -> RetrievalResult
```
 
## 5. Rules
 
* Never commit `data/raw/`, `data/qdrant/`, `.env` or a virtual
  environment.
* Only public-domain text goes into `data/corpus/`.
* Tests that need LM Studio are marked `integration` and skipped unless
  `LMUSIC_INTEGRATION=1`.
 