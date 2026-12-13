from fastapi.testclient import TestClient
import pytest

import paperpilot.api as api
from paperpilot.agent import build_agent
from paperpilot.config import Settings
from paperpilot.models import Chunk, PaperMetadata
from paperpilot.retrieval import PaperStore

pytestmark = pytest.mark.usefixtures("fake_planner")


class EmptyDiscovery:
    async def search(self, query, limit=5):
        return []


def test_async_sqlite_sessions_through_api_lifespan(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, embedding_provider="hashing", reranker_enabled=False,
                        llm_provider="none", max_iterations=1)
    store = PaperStore(settings)
    monkeypatch.setattr(api, "settings", settings)
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "build_agent", lambda store, settings, **kwargs: build_agent(
        store, settings, discovery=EmptyDiscovery(), **kwargs))
    with TestClient(api.app) as client:
        first = client.post("/ask", json={"question": "Research graph retrieval"})
        assert first.status_code == 200, first.text
        session = first.json()["session_id"]
        followup = client.post("/ask", json={"question": "What about its results?", "session_id": session})
        assert followup.status_code == 200, followup.text
        assert "Research graph retrieval" in followup.json()["plan"][0]
    assert (tmp_path / "agent_memory.sqlite").exists()


def test_end_to_end_api_flow(tmp_path, pdf_bytes, monkeypatch):
    settings = Settings(data_dir=tmp_path, qdrant_url="http://127.0.0.1:1", min_evidence=1, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    monkeypatch.setattr(api, "settings", settings)
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "agent", build_agent(store, settings, discovery=EmptyDiscovery()))
    client = TestClient(api.app)
    health = client.get("/health").json()
    assert health["embedding_provider"] == "hashing"
    assert health["embedding_model_loaded"] is False
    assert health["reranker_enabled"] is False
    assert health["reranker_error"] is None
    response = client.post("/papers/upload", files=[("files", ("study.pdf", pdf_bytes, "application/pdf"))])
    assert response.status_code == 200, response.text
    paper = response.json()["ingested"][0]["paper"]
    assert paper["filename"] == "study.pdf"
    assert client.post("/search", json={"query": "graph recall"}).json()["results"]
    answer = client.post("/ask", json={"question": "What retrieval and metric are reported?"})
    assert answer.status_code == 200 and answer.json()["citations"]
    assert answer.json()["session_id"]
    followup = client.post("/ask", json={"question": "And what about its result?", "session_id": answer.json()["session_id"]})
    assert followup.status_code == 200 and followup.json()["session_id"] == answer.json()["session_id"]
    other = PaperMetadata(paper_id="other", title="Second Study", filename="second.pdf")
    store.upsert(other, [Chunk(chunk_id="other-chunk", paper_id="other", title=other.title, page=2,
                               text="The second method used a corpus dataset and reported precision results.")])
    comparison = client.post("/compare", json={"paper_ids": [paper["paper_id"], "other"]})
    assert comparison.status_code == 200 and len(comparison.json()["comparison"]) == 2
    missing = client.post("/compare", json={"paper_ids": [paper["paper_id"], "missing"]})
    assert missing.status_code == 404
    evidence = client.get(f"/evidence/{paper['paper_id']}/1")
    assert evidence.status_code == 200 and evidence.json()["passages"]
