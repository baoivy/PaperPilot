# PaperPilot

Agentic RAG for research papers: discover papers, chat across PDFs, and answer with page-level citations.

![PaperPilot frontend preview with synthetic sample data](image.png)

- **Agent:** An LLM controller chooses library search, online search, paper reading, clarification, or finish through LangGraph; bounded by decision and time budgets.
- **Retrieval:** BM25 + Qwen3 Embedding 0.6B → RRF → Qwen3 Reranker 0.6B.
- **Chat:** Streamlit conversation history and session switching; SQLite backend checkpoints.
- **Stack:** Python 3.11+, FastAPI, Streamlit, Ollama, and optional Qdrant.

## Run with Docker

Install Docker and start Ollama on the host, then run:

```powershell
ollama pull qwen3.5:9b
ollama pull qwen3-embedding:0.6b
Copy-Item .env.example .env
docker compose up --build
```

Open [PaperPilot](http://localhost:8501) or [API docs](http://localhost:8000/docs).
Configuration is in [.env.example](.env.example) and [config.py](paperpilot/config.py). The reranker downloads on its first use.
LLM requests use Ollama's native `/api/chat`; set `PAPERPILOT_OLLAMA_BASE_URL` to the server root URL.

## Deploy on Modal

```bash
pip install modal
modal setup
modal deploy modal_app.py
```

Open the printed `paperpilot_web` URL. The backend hosts Qwen3.5-9B through Ollama and both retrieval models through Sentence Transformers on one L4 GPU. The web UI runs separately on CPU. Initial startup can take several minutes; containers scale to zero when idle.

To stop: `modal app stop agenticrag-paperpilot --yes`.

## Evaluation

```bash
pip install -e .
python -m evaluation.benchmark
```

The benchmark uses synthetic fixtures and hashing embeddings; it does not measure production model quality.
