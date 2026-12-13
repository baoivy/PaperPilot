import json
import math
import sys
from types import SimpleNamespace

import httpx
import pytest

from paperpilot.config import Settings
from paperpilot.models import Chunk, PaperMetadata, SearchHit
from paperpilot.retrieval import PaperStore, Vectorizer


@pytest.fixture
def ollama_api(monkeypatch):
    """Exercise the HTTP contract without downloading weights or running Ollama."""
    original_client = httpx.Client

    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    return install


def test_hybrid_returns_relevant_chunk_and_persists(tmp_path):
    settings = Settings(data_dir=tmp_path, qdrant_url="http://127.0.0.1:1", allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    paper = PaperMetadata(paper_id="p1", title="Graph Search", filename="graph.pdf")
    relevant = Chunk(chunk_id="c1", paper_id="p1", title=paper.title, page=4, text="Citation graph retrieval improves recall on scientific papers.")
    irrelevant = Chunk(chunk_id="c2", paper_id="p1", title=paper.title, page=5, text="Thermal conductivity and heat transfer in alloys.")
    store.upsert(paper, [relevant, irrelevant])
    hits = store.search("citation graph retrieval recall", top_k=1)
    assert hits and hits[0].chunk.chunk_id == "c1"
    reloaded = PaperStore(settings)
    assert reloaded.get_paper("p1") is not None
    assert reloaded.search("citation graph retrieval", top_k=1)[0].chunk.page == 4


def test_ollama_batches_embeddings_and_only_instructs_queries(ollama_api):
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((str(request.url), payload))
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in payload["input"]]})

    ollama_api(respond)
    vectorizer = Vectorizer(Settings(embedding_batch_size=2, embedding_base_url="http://ollama:11434/"))
    assert not vectorizer.loaded
    vectors = vectorizer.encode(["paper one", "paper two", "paper three"])
    vectorizer.encode(["find evidence"], prompt_name="query")
    assert vectors == [[0.6, 0.8]] * 3
    assert vectorizer.loaded and vectorizer.dimension == 2
    assert [len(payload["input"]) for _, payload in requests] == [2, 1, 1]
    assert requests[0] == ("http://ollama:11434/api/embed", {
        "model": "qwen3-embedding:0.6b", "input": ["paper one", "paper two"], "truncate": False,
    })
    assert requests[-1][1]["input"] == [
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:find evidence"
    ]
    assert vectorizer.encode([]) == []
    assert len(requests) == 3


@pytest.mark.parametrize("payload", [
    {}, {"embeddings": []}, {"embeddings": [[]]}, {"embeddings": [[0, 0]]},
    {"embeddings": [["invalid", 1]]}, {"embeddings": [[1, 0], [0, 1]]},
])
def test_ollama_rejects_invalid_vectors(ollama_api, payload):
    ollama_api(lambda request: httpx.Response(200, json=payload))
    vectorizer = Vectorizer(Settings())
    with pytest.raises(RuntimeError, match="Ollama embedding failed"):
        vectorizer.encode(["paper"])
    assert not vectorizer.loaded


def test_ollama_rejects_nonfinite_vectors(ollama_api):
    ollama_api(lambda request: httpx.Response(200, content=b'{"embeddings": [[NaN, 1]]}'))
    with pytest.raises(RuntimeError, match="non-finite"):
        Vectorizer(Settings()).encode(["paper"])


def test_ollama_rejects_dimension_change_between_calls(ollama_api):
    responses = iter([[[1, 0]], [[1, 0, 0]]])
    ollama_api(lambda request: httpx.Response(200, json={"embeddings": next(responses)}))
    vectorizer = Vectorizer(Settings())
    vectorizer.encode(["paper"])
    with pytest.raises(RuntimeError, match="dimension changed"):
        vectorizer.encode(["query"], prompt_name="query")
    assert not vectorizer.loaded


@pytest.mark.parametrize("failure", ["missing_model", "timeout"])
def test_ollama_error_does_not_publish_partial_records(tmp_path, monkeypatch, ollama_api, failure):
    def fail(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("server timed out", request=request)
        return httpx.Response(404, json={"error": "model not found"})

    ollama_api(fail)
    monkeypatch.setattr(PaperStore, "_connect_qdrant", lambda self: None)
    store = PaperStore(Settings(data_dir=tmp_path))
    paper = PaperMetadata(paper_id="p1", title="Study", filename="study.pdf")
    chunk = Chunk(chunk_id="c1", paper_id="p1", title=paper.title, page=1, text="Evidence.")
    with pytest.raises(RuntimeError, match="ollama pull qwen3-embedding:0.6b"):
        store.upsert(paper, [chunk])
    assert not store.papers and not store.chunks and not store._vectors
    assert not list(tmp_path.glob("*.json"))


def test_ollama_vectors_are_upserted_and_backfilled_to_qdrant(tmp_path, monkeypatch, ollama_api):
    ollama_api(lambda request: httpx.Response(200, json={
        "embeddings": [[1, 0] for _ in json.loads(request.content)["input"]],
    }))
    upserts, creations = [], []
    qdrant = SimpleNamespace(
        collection_exists=lambda name: False,
        create_collection=lambda *args, **kwargs: creations.append((args, kwargs)),
        upsert=lambda *args, **kwargs: upserts.append((args, kwargs)),
        query_points=lambda **kwargs: SimpleNamespace(points=[SimpleNamespace(id="c1")]),
    )

    def connect(store):
        store.qdrant = qdrant
        store.qdrant_models = SimpleNamespace(
            VectorParams=lambda **kwargs: SimpleNamespace(**kwargs),
            PointStruct=lambda **kwargs: SimpleNamespace(**kwargs),
            Distance=SimpleNamespace(COSINE="Cosine"),
        )

    monkeypatch.setattr(PaperStore, "_connect_qdrant", connect)
    settings = Settings(data_dir=tmp_path, reranker_enabled=False)
    store = PaperStore(settings)
    paper = PaperMetadata(paper_id="p1", title="Study", filename="study.pdf")
    chunk = Chunk(chunk_id="c1", paper_id="p1", title=paper.title, page=1, text="Graph evidence.")
    store.upsert(paper, [chunk])
    assert store.vectorizer.model is None  # Remote model still writes real vectors to Qdrant.
    assert upserts[0][1]["points"][0].vector == [1, 0]
    assert creations[0][1]["vectors_config"].size == 2
    reloaded = PaperStore(settings)
    assert len(upserts) == 2
    assert reloaded.search("graph")[0].chunk.chunk_id == "c1"


def test_naive_search_does_not_call_embedding_service(tmp_path, monkeypatch):
    store = PaperStore(Settings(data_dir=tmp_path, embedding_provider="hashing", qdrant_url="invalid"))
    paper = PaperMetadata(paper_id="p1", title="Study", filename="study.pdf")
    store.upsert(paper, [Chunk(chunk_id="c1", paper_id="p1", title=paper.title, page=1, text="Graph evidence.")])

    def fail(*args, **kwargs):
        raise AssertionError("Naive retrieval must only use BM25")

    monkeypatch.setattr(store.vectorizer, "encode", fail)
    assert store.search("graph", mode="naive")[0].sources == ["bm25"]


def test_reranker_uses_bounded_batches_and_preserves_scores(tmp_path, monkeypatch):
    calls = []

    class Reranker:
        def __init__(self, model, **kwargs):
            calls.append((model, kwargs))

        def predict(self, pairs, **kwargs):
            calls.append((pairs, kwargs))
            return [-4.0, 4.0]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=Reranker))
    store = PaperStore(Settings(data_dir=tmp_path, embedding_provider="hashing", qdrant_url="invalid",
                                reranker_top_n=2, reranker_batch_size=1, allow_model_downloads=False))
    hits = [SearchHit(chunk=Chunk(chunk_id=f"c{i}", paper_id="p1", title="Study", page=i + 1, text=f"Passage {i}"),
                      score=0.01, sources=["dense"]) for i in range(3)]
    ranked = store._rerank("query", hits)
    assert [hit.chunk.chunk_id for hit in ranked] == ["c1", "c0", "c2"]
    assert ranked[0].score == pytest.approx(1 / (1 + math.exp(-4)))
    assert ranked[0].sources == ["dense", "reranker"]
    assert calls[0][1]["max_length"] == 1024
    assert calls[0][1]["local_files_only"] is True
    assert calls[1][1]["batch_size"] == 1 and len(calls[1][0]) == 2
    store._rerank("second query", hits)
    assert len(calls) == 3  # Cached model, only predict is called again.


def test_reranker_failure_is_observable_and_can_be_disabled(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("weights unavailable")

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=fail))
    settings = Settings(data_dir=tmp_path, embedding_provider="hashing", qdrant_url="invalid")
    store = PaperStore(settings)
    hits = [SearchHit(chunk=Chunk(chunk_id="c1", paper_id="p1", title="Study", page=1, text="Graph evidence"),
                      score=0.01)]
    assert store._rerank("graph", hits)
    assert store.reranker_error == "weights unavailable"
    settings.reranker_enabled = False
    assert store._rerank("graph", hits) is hits
