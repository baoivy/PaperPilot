import asyncio

import pytest

from paperpilot.agent import ask, build_agent
from paperpilot.config import Settings
from paperpilot.models import Chunk, PaperMetadata
from paperpilot.retrieval import PaperStore

pytestmark = pytest.mark.usefixtures("fake_planner")


class EmptyDiscovery:
    async def search(self, query, limit=5):
        return []


def test_agent_retrieval_iteration_limit_and_abstention(tmp_path):
    settings = Settings(data_dir=tmp_path, qdrant_url="http://127.0.0.1:1", max_iterations=3, min_evidence=2, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    agent = build_agent(store, settings, discovery=EmptyDiscovery())
    report = asyncio.run(ask(agent, "What did the studies find about a nonexistent topic?"))
    assert report.iterations == 3
    assert len(report.queries) == 3
    assert report.confidence == "low"
    assert not report.citations
    assert "could not find" in report.answer.lower()


def test_agent_stops_when_evidence_is_sufficient(tmp_path):
    settings = Settings(data_dir=tmp_path, qdrant_url="invalid", max_iterations=3, min_evidence=1, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    paper = PaperMetadata(paper_id="p", title="Graph Retrieval", filename="paper.pdf")
    store.upsert(paper, [Chunk(chunk_id="c", paper_id="p", title=paper.title, page=1,
                               text="Graph retrieval improves recall on research papers.")])
    report = asyncio.run(ask(build_agent(store, settings, discovery=EmptyDiscovery()), "How does graph retrieval affect recall?"))
    assert report.iterations == 1
    assert report.citations


def test_abstract_discovery_produces_labeled_evidence(tmp_path):
    from paperpilot.agent import ask
    from paperpilot.models import DiscoveredPaper

    class Discovery:
        async def search(self, query, limit=5):
            return [DiscoveredPaper(paper_id="openalex-W1", title="Graph Study", year=2024,
                                    landing_page_url="https://example.org/paper", abstract="Graph retrieval improves recall.")]

    settings = Settings(data_dir=tmp_path, qdrant_url="invalid", min_evidence=1, max_discovered_papers=2, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    report = asyncio.run(ask(build_agent(store, settings, discovery=Discovery()), "What does graph retrieval improve?"))
    assert report.papers[0].access_status == "abstract_only"
    assert report.citations and report.citations[0].source_type == "abstract"
    assert report.citations[0].source_url == "https://example.org/paper"


def test_paper_discovery_deduplicates_by_doi(tmp_path):
    from paperpilot.agent import ask
    from paperpilot.models import DiscoveredPaper

    class Discovery:
        async def search(self, query, limit=5):
            return [DiscoveredPaper(paper_id="openalex-W1", title="Same paper", doi="10.1/same")]

    settings = Settings(data_dir=tmp_path, qdrant_url="invalid", max_iterations=1, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    report = asyncio.run(ask(build_agent(store, settings, discovery=Discovery()),
                              "Which methods are used, and what results are reported?"))
    assert len(report.papers) == 1


def test_session_memory_context_isolated_by_thread(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver
    from paperpilot.agent import ask

    settings = Settings(data_dir=tmp_path, qdrant_url="invalid", max_iterations=1, allow_model_downloads=False, embedding_provider="hashing", reranker_enabled=False, llm_provider="none")
    store = PaperStore(settings)
    agent = build_agent(store, settings, discovery=EmptyDiscovery(), checkpointer=InMemorySaver())
    first = asyncio.run(ask(agent, "Research graph retrieval methods", "session-a"))
    followup = asyncio.run(ask(agent, "What about its results?", "session-a"))
    independent = asyncio.run(ask(agent, "What about its results?", "session-b"))
    assert "Research graph retrieval methods" in followup.plan[0]
    assert "Research graph retrieval methods" not in independent.plan[0]
