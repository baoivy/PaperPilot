"""Deploy PaperPilot with local Ollama chat and Qwen retrieval on a Modal GPU."""

import modal

APP_NAME = "agenticrag-paperpilot"

app = modal.App(APP_NAME)

image = (modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "curl", "zstd")
    .pip_install_from_pyproject("pyproject.toml")
    .run_commands("curl -fSL https://ollama.com/download/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst",
                  "tar --zstd -xf /tmp/ollama.tar.zst -C /usr && rm /tmp/ollama.tar.zst")
    .env(
    {
        "PAPERPILOT_DATA_DIR": "/app/data",
        # This deployment uses the persistent local JSON/vector index. Run a
        # separate managed Qdrant service and override this when needed.
        "PAPERPILOT_QDRANT_URL": "http://127.0.0.1:6333",
        # Modal cannot reach a host-local Ollama. Keep both retrieval models
        # in this container unless an external embedding endpoint is configured.
        "PAPERPILOT_EMBEDDING_PROVIDER": "sentence_transformers",
        "PAPERPILOT_EMBEDDING_MODEL": "Qwen/Qwen3-Embedding-0.6B",
        "PAPERPILOT_QDRANT_COLLECTION": "paper_chunks_qwen3_0_6b",
        "PAPERPILOT_ALLOW_MODEL_DOWNLOADS": "true",
        "HF_HOME": "/root/.cache/huggingface",
        "PAPERPILOT_LLM_PROVIDER": "ollama",
        "PAPERPILOT_LLM_BASE_URL": "http://127.0.0.1:11434/v1",
        "PAPERPILOT_LLM_MODEL": "qwen3.5:9b",
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_MODELS": "/root/.ollama/models",
        "OLLAMA_KEEP_ALIVE": "-1",
        "OLLAMA_CONTEXT_LENGTH": "8192",
        "OLLAMA_NUM_PARALLEL": "1",
    }
).add_local_python_source("paperpilot"))

paper_volume = modal.Volume.from_name(
    "paperpilot-data", create_if_missing=True, version=2
)
model_cache_volume = modal.Volume.from_name(
    "paperpilot-model-cache", create_if_missing=True, version=2
)
ollama_volume = modal.Volume.from_name("paperpilot-ollama-models", create_if_missing=True, version=2)

frontend_image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("streamlit>=1.39,<2", "requests>=2.32,<3")
    .add_local_dir("frontend", remote_path="/app/frontend"))


class CommitOnWrite:
    """Commit Modal Volume v2 after API requests that write persistent state."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        await self.asgi_app(scope, receive, send)
        if scope["type"] == "http" and scope.get("method") == "POST":
            if scope.get("path") in {"/ask", "/papers/upload"}:
                paper_volume.commit()


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    gpu="L4",
    timeout=900,
    min_containers=0,
    scaledown_window=60,
    max_containers=1,
    volumes={
        "/app/data": paper_volume,
        "/root/.cache/huggingface": model_cache_volume,
        "/root/.ollama": ollama_volume,
    },
)
@modal.asgi_app()
def paperpilot_api():
    from paperpilot.ollama_runtime import start_ollama
    start_ollama("qwen3.5:9b")
    ollama_volume.commit()
    from paperpilot.api import app as fastapi_app
    from paperpilot.api import store

    # Warm both models before serving and persist both sets of weights.
    store.vectorizer.encode(["Research paper retrieval readiness check."])
    from paperpilot.models import Chunk, SearchHit
    store._rerank("research", [SearchHit(chunk=Chunk(
        chunk_id="readiness", paper_id="readiness", title="Readiness", page=1,
        text="Research paper retrieval readiness check.",
    ), score=1.0)])
    if store.reranker_error:
        raise RuntimeError(f"Reranker readiness failed: {store.reranker_error}")
    model_cache_volume.commit()
    return CommitOnWrite(fastapi_app)


@app.function(image=frontend_image, cpu=1, memory=2048, timeout=900,
              min_containers=0, scaledown_window=60, max_containers=1)
@modal.concurrent(max_inputs=100)
@modal.web_server(8501, startup_timeout=120)
def paperpilot_web():
    import os
    import subprocess

    api_url = paperpilot_api.get_web_url()
    if not api_url:
        raise RuntimeError("The PaperPilot API has no deployed URL")
    subprocess.Popen([
        "streamlit", "run", "/app/frontend/app.py", "--server.address=0.0.0.0",
        "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false",
    ], env={**os.environ, "PAPERPILOT_API_URL": api_url})
