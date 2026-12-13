import asyncio

from paperpilot.discovery import OpenAlexDiscovery, ingest_discovered
from paperpilot.models import DiscoveredPaper
from paperpilot.config import Settings
from paperpilot.retrieval import PaperStore


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self.payload = payload or {}
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_openalex_handles_missing_metadata_and_reconstructs_abstract(monkeypatch):
    work = {
        "id": "https://openalex.org/W123", "title": "Retrieval Study", "doi": "https://doi.org/10.1234/test",
        "publication_year": 2024, "authorships": [],
        "abstract_inverted_index": {"Evidence": [0], "retrieval": [1]},
        "best_oa_location": {"landing_page_url": "https://example.org", "pdf_url": None},
    }

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, *args, **kwargs): return FakeResponse({"results": [{"title": ""}, work]})

    monkeypatch.setattr("paperpilot.discovery.httpx.AsyncClient", Client)
    papers = asyncio.run(OpenAlexDiscovery().search("retrieval", 5))
    assert len(papers) == 1
    assert papers[0].paper_id == "openalex-W123"
    assert papers[0].doi == "10.1234/test"
    assert papers[0].abstract == "Evidence retrieval"
    assert papers[0].access_status == "abstract_only"


def test_open_access_pdf_is_ingested_with_page_provenance(tmp_path, pdf_bytes, monkeypatch):
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, *args, **kwargs): return FakeResponse(content=pdf_bytes)

    monkeypatch.setattr("paperpilot.discovery.httpx.AsyncClient", Client)
    store = PaperStore(Settings(data_dir=tmp_path, qdrant_url="invalid", allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none"))
    paper = DiscoveredPaper(paper_id="openalex-W9", title="Graph Retrieval Study",
                            pdf_url="https://example.org/paper.pdf", landing_page_url="https://example.org/paper",
                            access_status="open_access")
    metadata = asyncio.run(ingest_discovered(paper, store))
    assert metadata.access_status == "full_text"
    assert store.chunks
    assert all(chunk.source_type == "pdf" and chunk.page > 0 for chunk in store.chunks.values())
