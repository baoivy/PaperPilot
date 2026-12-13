# PaperPilot

PaperPilot is a local-first research-paper assistant for indexing PDFs, searching evidence, asking questions across papers, and comparing reported methods. It returns page-level citations and labels absent evidence rather than filling gaps with guesses.

## Current implementation

The app includes OpenAlex paper discovery, open-access PDF retrieval with abstract fallback, PDF extraction, persistent local paper records, BM25 + dense feature retrieval, reciprocal rank fusion, Ollama embeddings and Sentence Transformers reranking, Qdrant vector upserts, an LLM-based LangGraph planner and retrieval loop (maximum three passes), SQLite-backed session checkpoints, configurable OpenAI-compatible generation (including Ollama), extractive fallback answers, FastAPI endpoints, and a Streamlit interface. The planner requires the configured chat model to produce up to four focused retrieval questions plus a brief rationale; planning errors are surfaced instead of silently switching to a deterministic plan.

By default, dense embeddings come from Ollama's `qwen3-embedding:0.6b` through `POST /api/embed`. Pull it once with `ollama pull qwen3-embedding:0.6b` (about 639 MB for the Q8 weights). PaperPilot sends batches of eight texts and adds Qwen's retrieval instruction to queries only. Ollama must already be running with the model installed; the app does not pull it automatically. Embedding errors are surfaced rather than silently substituting hashing vectors.

Reranking uses `Qwen/Qwen3-Reranker-0.6B` through Sentence Transformers, loaded on the first hybrid search. Docker Compose persists its Hugging Face cache in the `model_cache` volume. It downloads the weights if needed, processes at most 20 candidates in batches of four, and caps inputs at 1024 tokens. Set `PAPERPILOT_ALLOW_MODEL_DOWNLOADS=false` to require cached Hugging Face weights, or `PAPERPILOT_RERANKER_ENABLED=false` to use BM25 + dense retrieval without reranking. If the reranker fails, lexical reranking remains available; the reason is logged and exposed as `reranker_error` in `/health`.

Existing local paper records are re-embedded at startup and backfilled into `paper_chunks_ollama_qwen3_0_6b`. This collection is separate from the earlier Sentence Transformers collection because quantized Ollama vectors should not be mixed with the previous vectors, even when dimensions match. Use a new collection name when changing embedding models or providers. Qdrant is used when available; otherwise vectors are searched in memory and rebuilt from persistent local JSON records at startup.

For embeddings entirely inside the Python process, set `PAPERPILOT_EMBEDDING_PROVIDER=sentence_transformers`, `PAPERPILOT_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B`, and `PAPERPILOT_QDRANT_COLLECTION=paper_chunks_qwen3_0_6b`. The explicit `hashing` provider is reserved for offline tests; it does not read or write Qdrant vectors.

## Quick start with Docker

1. Install Docker Desktop.
2. Copy `.env.example` to `.env` and review the settings.
3. Start the app with `docker compose up --build`.
4. Open the UI at [http://localhost:8501](http://localhost:8501), or the API docs at [http://localhost:8000/docs](http://localhost:8000/docs).
5. Upload text-based PDF papers, then search, ask, or compare them.

For Ollama on the host, install Ollama and run both `ollama pull qwen3.5:9b` and `ollama pull qwen3-embedding:0.6b`. The default configuration uses `PAPERPILOT_LLM_PROVIDER=ollama` and `PAPERPILOT_LLM_MODEL=qwen3.5:9b`. In Docker, `PAPERPILOT_LLM_BASE_URL` points to `http://host.docker.internal:11434/v1`; for a local non-Docker run, use `http://localhost:11434/v1`. Embeddings have a separate base URL: `PAPERPILOT_EMBEDDING_BASE_URL=http://host.docker.internal:11434` in Docker, or `http://localhost:11434` locally (without `/v1`). Keep API keys out of source control. For a hosted OpenAI-compatible endpoint set the provider, base URL, model, and API key through `.env`.

## Run locally without Docker

Use Python 3.11 or newer. Install the project and development dependencies, then start the API and UI in separate terminals:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# In .env, use localhost for Qdrant, the LLM URL, and the embedding URL.
uvicorn paperpilot.api:app --reload
```

```powershell
streamlit run frontend/app.py
```

The local JSON index persists under `./data`. To use Qdrant in this mode, start Qdrant separately and set `PAPERPILOT_QDRANT_URL=http://localhost:6333`.

## Deploy the API to Modal

The Modal deployment runs the complete backend on one L4 GPU: Ollama `qwen3.5:9b` for planning and answers, plus Qwen embedding and reranker 0.6B through Sentence Transformers. No external LLM API key or local GPU is required. Its image installs the dependencies from `pyproject.toml`, installs Ollama, and mounts the local `paperpilot` package so code changes do not reinstall model dependencies.

1. Install and authenticate the Modal CLI: `pip install modal` then `modal setup`.
2. Deploy: `modal deploy modal_app.py`. This deploys both the GPU API and a separate CPU Streamlit web app.
3. Open the printed `paperpilot_web` URL to upload PDFs, ask questions, search, and compare papers. The `paperpilot_api` URL with `/docs` is also available for direct API access. The first request starts Ollama, downloads the chat and retrieval weights, and checks all three models before serving requests. This cold start can take several minutes.
4. Optionally run the interface locally, pointing it at the deployed API:

   ```powershell
   $env:PAPERPILOT_API_URL = "https://YOUR-MODAL-API-URL"
   streamlit run frontend/app.py
   ```

Paper records, Hugging Face model weights, and Ollama model weights use separate persistent Modal Volumes. The API uses the persistent local index; Qdrant from Docker Compose is not deployed. Keep one container because the local index and SQLite sessions are not designed for multiple replicas.

The backend reserves 4 CPU cores, 16 GiB RAM, and one L4 GPU. The web app runs separately on 1 CPU core and 2 GiB RAM, with no GPU, and discovers the backend URL automatically. It keeps zero containers warm and uses a 60-second scale-down window. Compute is billed while the container runs, including model startup and waiting for external paper sources; persistent storage may also incur charges. Stop the app when finished and remove its volumes if their contents are no longer needed.

## Configuration

All settings use the `PAPERPILOT_` prefix. Main options are:

| Setting | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `./data` | Local persistent paper records and upload staging |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant HTTP endpoint |
| `QDRANT_COLLECTION` | `paper_chunks_ollama_qwen3_0_6b` | Separate collection for Ollama Qwen vectors |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama`, `sentence_transformers`, or explicit offline `hashing` |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Model name for the chosen embedding provider |
| `EMBEDDING_BASE_URL` | `http://localhost:11434` | Ollama server root, without `/v1` or `/api/embed` |
| `EMBEDDING_BATCH_SIZE` | `8` | Maximum texts per embedding request |
| `EMBEDDING_TIMEOUT_SECONDS` | `120` | Timeout per Ollama embedding request |
| `EMBEDDING_QUERY_INSTRUCTION` | Qwen's passage-retrieval instruction | Added to Ollama query inputs; set empty for models that do not need it |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` | Sentence Transformers reranker |
| `RERANKER_ENABLED` | `true` | Enable model reranking after hybrid retrieval |
| `RERANKER_BATCH_SIZE` | `4` | Passage pairs per inference batch |
| `RERANKER_TOP_N` | `20` | Maximum candidates sent to the reranker |
| `RERANKER_MAX_LENGTH` | `1024` | Maximum tokens per reranker input |
| `ALLOW_MODEL_DOWNLOADS` | `true` | Allow Hugging Face downloads; Ollama models must be pulled separately |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `openai_compatible` |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | local Ollama URL, blank key, `qwen3.5:9b` | OpenAI-compatible chat endpoint configuration |
| `PLANNER_TIMEOUT_SECONDS` | `60` | Chat request timeout for the retrieval planner |
| `MAX_ITERATIONS` | `3` | Agent retrieval-pass cap (values are capped at 3) |
| `MIN_EVIDENCE` | `2` | Minimum positive-scoring hits before the agent accepts evidence |
| `MAX_DISCOVERED_PAPERS` | `5` | Maximum discovered or locally indexed papers processed per question |
| `DISCOVERY_RESULTS_PER_QUERY` | `5` | OpenAlex results fetched for each planned query |
| `DISCOVERY_TIMEOUT_SECONDS` | `8` | OpenAlex request timeout |
| `MEMORY_DB_PATH` | `<DATA_DIR>/agent_memory.sqlite` | SQLite persistence for short-term LangGraph sessions |

## API

- `POST /papers/upload` — multipart PDF upload (`files`, max 50 MB each)
- `GET /papers` — indexed paper metadata
- `POST /search` — `{ "query": "...", "mode": "hybrid" }` (or `naive`)
- `POST /ask` accepts a question and optional `session_id`; it discovers papers, retrieves evidence, and returns the plan, paper access status, session ID, and citations.
- `POST /compare` — `{ "paper_ids": ["...", "..."] }`
- `GET /evidence/{paper_id}/{page}` — source chunks for a paper page
- `GET /health` — service and index counts

## Evaluation

The included synthetic cases can be run without a paid API:

```powershell
python -m evaluation.benchmark
```

The script compares Naive RAG, Hybrid RAG, and an additional-retrieval Agentic Hybrid configuration. It reports paper-retrieval Recall@5 and evidence-retrieval Recall@5 separately, along with MRR, nDCG@5, expected-term answer coverage, citation accuracy, mean latency, LLM calls, and estimated tokens. The included set is intentionally small and synthetic, so its scores are a reproducibility check and not a general quality claim. The benchmark uses explicit hashing embeddings, disabled model reranking, and a fixed test planner, with no network or LLM calls. It checks fixture behavior rather than the quality of the production LLM planner or Qwen retrieval models.

Last run (synthetic fixtures, explicit hashing, model reranking disabled, fixed test planner, no LLM calls):

| Configuration | Recall@5 | MRR | nDCG@5 | Answer term coverage | Citation accuracy | Mean latency | Retrieval passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive RAG | 1.00 | 0.75 | 0.82 | 1.00 | 0.50 | 0.7 ms | 1 |
| Hybrid RAG | 1.00 | 0.75 | 0.82 | 1.00 | 0.50 | 0.4 ms | 1 |
| Agentic Hybrid RAG | 1.00 | 0.75 | 0.82 | 1.00 | 0.50 | 12.8 ms | 1 |

Citation checks passed for all six generated reports. Citation accuracy is 0.50 because the tiny corpus returns both papers and the extractive answer cites a non-relevant passage alongside the relevant one. These measurements are highly sensitive to this two-case fixture set and the local machine.

## Tests

```powershell
pip install -e ".[dev]"
pytest
```

Tests generate a tiny synthetic PDF in memory and cover extraction, provenance, Ollama request batching and vector validation, embedding failure handling, Qdrant writes and startup backfill, bounded reranking, planner response parsing, agent routing, session isolation, and the API flow. Last run: **36 passed** (Python 3.12, Linux). Model APIs are mocked; these tests do not measure Qwen quality, inference latency, or RAM/VRAM usage. The test command needs dependencies from the development extra.

## Limits

- Text extraction does not perform OCR. Image-only or scanned PDFs are rejected with a clear error.
- PDF metadata and headings are inconsistent across publishers; fields that cannot be confidently extracted remain unknown.
- The no-LLM fallback assembles source excerpts and does not perform fluent multi-paper synthesis.
- Comparison dimensions show matching source excerpts when simple evidence cues are present and explicitly say when a dimension is absent from retrieved text. It does not claim normalized, cross-paper structured extraction.
- Citation verification validates that answer markers exist and citations point to retrieved passages. It is a guardrail, not an entailment model.
