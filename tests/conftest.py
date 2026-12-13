import fitz
import pytest


@pytest.fixture
def fake_planner(monkeypatch):
    """Keep agent integration tests independent of a running chat model."""
    async def plan(question, history, settings):
        query = f"{history[-1]['question']} {question}" if history else question
        return [query], "Retrieve evidence for the test question."

    monkeypatch.setattr("paperpilot.agent.plan_with_llm", plan)


@pytest.fixture
def pdf_bytes():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Graph Retrieval Study", fontsize=18)
    page.insert_text((60, 100), "Abstract: We evaluate a graph retrieval method on the citation graph dataset using recall and MRR. Results show recall improves to 0.72. A limitation is sparse citations for new papers.", fontsize=11)
    page.insert_text((60, 145), "1 Introduction", fontsize=13)
    page.insert_text((60, 170), "Our method combines graph neighborhoods and BM25 for research paper search. The evaluation uses recall at ten.", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data
