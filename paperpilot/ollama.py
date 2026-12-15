"""Native Ollama chat requests and container-local model startup."""
import subprocess
import time

import httpx

from paperpilot import constants
from paperpilot.config import Settings
from paperpilot.prompts import OLLAMA_WARMUP_PROMPT


async def chat(messages: list[dict[str, str]], settings: Settings, *,
               schema: dict | None = None, num_predict: int = constants.ANSWER_MAX_OUTPUT_TOKENS,
               timeout: float = constants.ANSWER_TIMEOUT_SECONDS) -> str:
    body = {"model": settings.llm_model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": constants.GENERATION_TEMPERATURE, "num_predict": num_predict}}
    if schema is not None:
        body["format"] = schema
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{settings.ollama_base_url.rstrip('/')}/api/chat", json=body)
        response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Ollama returned an invalid chat response")
    if payload.get("error"):
        raise RuntimeError(f"Ollama chat failed: {payload['error']}")
    message = payload.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned no assistant message content")
    return content.strip()


def start_ollama(model: str) -> subprocess.Popen:
    process = subprocess.Popen(["ollama", "serve"])
    try:
        with httpx.Client(base_url="http://127.0.0.1:11434", timeout=constants.OLLAMA_READY_REQUEST_TIMEOUT_SECONDS) as client:
            for _ in range(constants.OLLAMA_READY_MAX_ATTEMPTS):
                if process.poll() is not None:
                    raise RuntimeError("Ollama exited before becoming ready")
                try:
                    client.get("/api/tags").raise_for_status()
                    break
                except httpx.HTTPError:
                    time.sleep(constants.OLLAMA_READY_POLL_INTERVAL_SECONDS)
            else:
                raise RuntimeError(f"Ollama did not become ready after {constants.OLLAMA_READY_MAX_ATTEMPTS} checks")
        subprocess.run(["ollama", "pull", model], check=True, timeout=constants.OLLAMA_MODEL_PULL_TIMEOUT_SECONDS)
        with httpx.Client(base_url="http://127.0.0.1:11434", timeout=constants.OLLAMA_WARMUP_TIMEOUT_SECONDS) as client:
            response = client.post("/api/chat", json={
                "model": model, "messages": [{"role": "user", "content": OLLAMA_WARMUP_PROMPT}],
                "stream": False, "think": False, "options": {"num_predict": constants.OLLAMA_WARMUP_MAX_OUTPUT_TOKENS},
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
