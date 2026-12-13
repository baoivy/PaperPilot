from types import SimpleNamespace

import httpx
import pytest

from paperpilot.ollama_runtime import start_ollama


@pytest.mark.parametrize("on_gpu", [True, False])
def test_ollama_startup_requires_successful_chat_and_gpu(monkeypatch, on_gpu):
    stopped, pulled = [], []
    process = SimpleNamespace(poll=lambda: None, terminate=lambda: stopped.append(True))
    monkeypatch.setattr("paperpilot.ollama_runtime.subprocess.Popen", lambda args: process)
    monkeypatch.setattr("paperpilot.ollama_runtime.subprocess.run", lambda args, **kwargs: pulled.append(args))
    original_client = httpx.Client

    def respond(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "OK"}})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"size_vram": 1024 if on_gpu else 0}]})
        return httpx.Response(200, json={"models": []})

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(transport=httpx.MockTransport(respond), **kwargs))
    if on_gpu:
        assert start_ollama("qwen3.5:9b") is process
        assert not stopped
    else:
        with pytest.raises(RuntimeError, match="GPU"):
            start_ollama("qwen3.5:9b")
        assert stopped == [True]
    assert pulled == [["ollama", "pull", "qwen3.5:9b"]]


def test_ollama_exits_before_readiness(monkeypatch):
    stopped = []
    process = SimpleNamespace(poll=lambda: 1, terminate=lambda: stopped.append(True))
    monkeypatch.setattr("paperpilot.ollama_runtime.subprocess.Popen", lambda args: process)
    with pytest.raises(RuntimeError, match="exited"):
        start_ollama("qwen3.5:9b")
    assert stopped == [True]
