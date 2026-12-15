# PaperPilot

Agentic RAG for research papers: discover papers, chat across PDFs, and answer with page-level citations.

- **Agent:** LangGraph query planning and retrieval loop, capped at 3 passes.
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

## Deploy on Modal

```bash
pip install modal
modal setup
modal deploy modal_app.py
```

Open the printed `paperpilot_web` URL. The backend hosts Qwen3.5-9B through Ollama and both retrieval models through Sentence Transformers on one L4 GPU. The web UI runs separately on CPU. Initial startup can take several minutes; containers scale to zero when idle.

To stop: `modal app stop agenticrag-paperpilot --yes`.

## Tests

```bash
pip install -e ".[dev]"
pytest
python -m evaluation.benchmark
```

Tests mock model APIs. The benchmark uses synthetic fixtures and hashing embeddings; it does not measure production model quality.

## Notes

- Docker includes Qdrant. Modal uses vectors in RAM, rebuilt from paper records on persistent Volumes; it does not deploy Qdrant.
- Local embedding uses Ollama; Modal embedding uses Sentence Transformers.
- Visible chat history lasts for the browser session; refreshing does not restore it from SQLite.
- Text-based PDFs only; OCR is not included. Citation checks use rules and do not guarantee factual support.
