"""Start the container-local chat model for the self-contained Modal deployment."""
import subprocess
import time

import httpx


def start_ollama(model: str) -> subprocess.Popen:
    process = subprocess.Popen(["ollama", "serve"])
    try:
        with httpx.Client(base_url="http://127.0.0.1:11434", timeout=5) as client:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError("Ollama exited before becoming ready")
                try:
                    client.get("/api/tags").raise_for_status()
                    break
                except httpx.HTTPError:
                    time.sleep(1)
            else:
                raise RuntimeError("Ollama did not become ready within 60 seconds")
        subprocess.run(["ollama", "pull", model], check=True, timeout=900)
        with httpx.Client(base_url="http://127.0.0.1:11434", timeout=180) as client:
            response = client.post("/api/chat", json={
                "model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                "stream": False, "think": False, "options": {"num_predict": 8},
            })
            response.raise_for_status()
            if not response.json().get("message", {}).get("content"):
                raise RuntimeError("Ollama chat readiness check returned no answer")
            models = client.get("/api/ps")
            models.raise_for_status()
            if not any(item.get("size_vram", 0) > 0 for item in models.json().get("models", [])):
                raise RuntimeError("Ollama did not load the chat model onto the GPU")
        return process
    except Exception:
        process.terminate()
        raise
