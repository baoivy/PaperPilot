from pathlib import Path
from types import SimpleNamespace

import requests
import streamlit as st
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def response(payload):
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)


def test_web_renders_and_asks_after_backend_readiness(monkeypatch):
    st.cache_data.clear()
    calls = []

    def get(url, **kwargs):
        calls.append(("get", url))
        return response([] if url.endswith("/papers") else {"status": "ok"})

    def post(url, **kwargs):
        calls.append(("post", url))
        assert kwargs["json"]["session_id"]
        return response({"answer": "The reported recall is 0.72 [1].", "confidence": "medium", "iterations": 1})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    web = AppTest.from_file(str(APP)).run()
    assert not web.exception
    assert [tab.label for tab in web.tabs] == ["Ask", "Search", "Compare", "Library"]
    assert len(calls) == 1  # Compare and Library share the cached paper list.
    web.text_area[0].set_value("What recall is reported?").run()
    next(button for button in web.button if button.label == "Ask PaperPilot").click().run()
    assert not web.exception
    assert any("0.72" in item.value for item in web.markdown)
    assert calls[-2][0] == "get" and calls[-2][1].endswith("/health")
    assert calls[-1][0] == "post" and calls[-1][1].endswith("/ask")


def test_web_does_not_submit_question_when_backend_is_unavailable(monkeypatch):
    st.cache_data.clear()
    submitted = []

    def get(url, **kwargs):
        if url.endswith("/health"):
            raise requests.ConnectionError("Server unavailable")
        return response([])

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: submitted.append(args))
    web = AppTest.from_file(str(APP)).run()
    web.text_area[0].set_value("What recall is reported?").run()
    next(button for button in web.button if button.label == "Ask PaperPilot").click().run()
    assert not web.exception and not submitted
    assert any("Server unavailable" in item.value for item in web.error)
