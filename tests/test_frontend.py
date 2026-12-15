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
    web = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not web.exception
    assert [tab.label for tab in web.tabs] == ["Ask", "Search", "Compare", "Library"]
    assert len(calls) == 1  # Compare and Library share the cached paper list.
    web.chat_input[0].set_value("What recall is reported?").run()
    assert not web.exception
    assert any("0.72" in item.value for item in web.markdown)
    assert [message.name for message in web.chat_message] == ["user", "assistant"]
    post_index = next(i for i, call in enumerate(calls) if call[0] == "post")
    assert calls[post_index - 1][1].endswith("/health")
    assert calls[post_index][1].endswith("/ask")


def test_web_does_not_submit_question_when_backend_is_unavailable(monkeypatch):
    st.cache_data.clear()
    submitted = []

    def get(url, **kwargs):
        if url.endswith("/health"):
            raise requests.ConnectionError("Server unavailable")
        return response([])

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: submitted.append(args))
    web = AppTest.from_file(str(APP), default_timeout=15).run()
    web.chat_input[0].set_value("What recall is reported?").run()
    assert not web.exception and not submitted
    assert any("Server unavailable" in item.value for item in web.error)
    assert len(web.chat_message) == 2
    web.run()
    assert len(web.chat_message) == 2 and not submitted


def test_chat_history_and_backend_sessions_are_isolated(monkeypatch):
    st.cache_data.clear()
    submitted = []
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: response([] if url.endswith("/papers") else {}))

    def post(url, **kwargs):
        payload = kwargs["json"]
        submitted.append(payload.copy())
        return response({
            "answer": f"Answer to: {payload['question']}", "confidence": "medium", "iterations": 1,
            "plan": ["Find evidence"], "verification": "Evidence checked.",
            "citations": [{"paper_id": "p1", "title": "Study", "page": 2, "passage": "Reported recall is 0.72."}],
        })

    monkeypatch.setattr(requests, "post", post)
    web = AppTest.from_file(str(APP), default_timeout=15).run()
    web.chat_input[0].set_value("Find prompt tuning papers").run()
    first_session = submitted[-1]["session_id"]
    web.chat_input[0].set_value("What dataset did that paper use?").run()
    assert submitted[-1]["session_id"] == first_session
    assert [message.name for message in web.chat_message] == ["user", "assistant", "user", "assistant"]
    assert len([item for item in web.expander if item.label == "[1] Study — page 2"]) == 2
    web.run()
    assert len(submitted) == 2 and len(web.chat_message) == 4

    next(button for button in web.button if button.label == "New chat").click().run()
    assert not web.exception and not web.chat_message
    web.chat_input[0].set_value("Find graph retrieval papers").run()
    second_session = submitted[-1]["session_id"]
    assert second_session != first_session
    assert len(web.chat_message) == 2

    web.radio[0].set_value(first_session).run()
    assert not web.exception
    assert len(web.chat_message) == 4 and len(submitted) == 3
    assert any(item.value == "Find prompt tuning papers" for item in web.markdown)
    assert not any(item.value == "Find graph retrieval papers" for item in web.markdown)
    web.chat_input[0].set_value("And what recall did it report?").run()
    assert submitted[-1]["session_id"] == first_session
    assert len(web.chat_message) == 6


def test_chat_rejects_short_questions_without_submitting(monkeypatch):
    st.cache_data.clear()
    submitted = []
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: response([]))
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: submitted.append(args))
    web = AppTest.from_file(str(APP), default_timeout=15).run()
    web.chat_input[0].set_value("hi").run()
    assert not web.exception and not submitted and not web.chat_message
    assert any("at least 3 characters" in item.value for item in web.warning)
