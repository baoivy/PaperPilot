"""Run a deterministic small benchmark: python -m evaluation.benchmark"""
import json
import re
import time
import asyncio
from pathlib import Path

from paperpilot.agent import ask, build_agent
from paperpilot.answering import citations_from_hits, extractive_answer, check_citation_format
from paperpilot.config import get_settings
from paperpilot.models import Chunk, PaperMetadata
from paperpilot.retrieval import PaperStore

ROOT = Path(__file__).resolve().parent


class OfflineDiscovery:
    async def search(self, query: str, limit: int = 5):
        return []


async def offline_controller(context, settings):
    """Scripted test policy for fixtures; production uses the LLM controller."""
    if not context["observations"]:
        return {"action": "search_library", "query": context["task"]}
    return {"action": "finish", "sufficient": bool(context["evidence"])}


async def offline_answerer(question, hits, citations, sufficient, settings):
    return extractive_answer(question, hits, citations, sufficient)


def reciprocal_rank(ids: list[str], relevant: set[str]) -> float:
    for rank, paper_id in enumerate(ids, 1):
        if paper_id in relevant:
            return 1 / rank
    return 0.0


def recall(ids: list[str], relevant: set[str]) -> float:
    return len(set(ids) & relevant) / max(1, len(relevant))


def ndcg(ids: list[str], relevant: set[str]) -> float:
    dcg = sum(1 / __import__("math").log2(i + 2) for i, pid in enumerate(ids) if pid in relevant)
    ideal = sum(1 / __import__("math").log2(i + 2) for i in range(min(len(relevant), len(ids))))
    return dcg / ideal if ideal else 0.0


def main():
    settings = get_settings()
    settings.allow_model_downloads = False
    settings.embedding_provider = "hashing"
    settings.reranker_enabled = False
    settings.qdrant_url = "http://127.0.0.1:1"
    settings.data_dir = settings.data_dir / "benchmark"
    store = PaperStore(settings)
    fixtures = json.loads((ROOT / "fixtures.json").read_text(encoding="utf-8"))
    for item in fixtures:
        paper = PaperMetadata(paper_id=item["paper_id"], title=item["title"], year=item["year"], filename="synthetic")
        chunk = Chunk(chunk_id=item["paper_id"], paper_id=item["paper_id"], title=item["title"], page=1, text=item["text"])
        store.upsert(paper, [chunk])
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    results = {}
    for mode in ("naive", "hybrid", "agentic_hybrid"):
        rows, latencies, answer_scores, citation_scores, paper_recall_scores, evidence_recall_scores = [], [], [], [], [], []
        agent = build_agent(store, settings, discovery=OfflineDiscovery(), controller=offline_controller,
                            answerer=offline_answerer) if mode == "agentic_hybrid" else None
        for case in cases:
            started = time.perf_counter()
            if agent:
                report = asyncio.run(ask(agent, case["question"]))
                ranked = list(dict.fromkeys(c.paper_id for c in report.citations))
                answer_text = report.answer.lower()
                citation_ids = [report.citations[int(n) - 1].paper_id for n in re.findall(r"\[(\d+)\]", report.answer)
                                if 1 <= int(n) <= len(report.citations)]
                verification_ok, _ = check_citation_format(report.answer, report.citations)
                iterations = report.iterations
                discovered_ids = [paper.paper_id for paper in report.papers]
                evidence_ids = [citation.paper_id for citation in report.citations]
            else:
                hits = store.search(case["question"], top_k=5, mode="naive" if mode == "naive" else "hybrid")
                citations = citations_from_hits(hits)
                answer_text = extractive_answer(case["question"], hits, citations, bool(hits)).lower()
                ranked = list(dict.fromkeys(h.chunk.paper_id for h in hits))
                citation_ids = [citations[int(n) - 1].paper_id for n in re.findall(r"\[(\d+)\]", answer_text)
                                if 1 <= int(n) <= len(citations)]
                verification_ok, _ = check_citation_format(answer_text, citations)
                iterations = 1
                discovered_ids = ranked
                evidence_ids = ranked
            latencies.append((time.perf_counter() - started) * 1000)
            relevant = set(case["relevant_paper_ids"])
            answer_scores.append(sum(t.lower() in answer_text for t in case["expected_terms"]) / max(1, len(case["expected_terms"])))
            citation_scores.append(sum(pid in relevant for pid in citation_ids) / max(1, len(citation_ids)))
            paper_recall_scores.append(recall(discovered_ids[:5], relevant))
            evidence_recall_scores.append(recall(evidence_ids[:5], relevant))
            rows.append({"question": case["question"], "ranked_paper_ids": ranked,
                         "paper_retrieval_recall_at_5": recall(discovered_ids[:5], relevant),
                         "evidence_retrieval_recall_at_5": recall(evidence_ids[:5], relevant),
                         "retrieval_iterations": iterations, "citation_check_passed": verification_ok,
                         "recall_at_5": recall(ranked[:5], relevant), "mrr": reciprocal_rank(ranked, relevant), "ndcg_at_5": ndcg(ranked[:5], relevant)})
        results[mode] = {"cases": rows, "mean_recall_at_5": sum(x["recall_at_5"] for x in rows)/len(rows),
            "mean_mrr": sum(x["mrr"] for x in rows)/len(rows), "mean_ndcg_at_5": sum(x["ndcg_at_5"] for x in rows)/len(rows),
            "answer_term_coverage": sum(answer_scores)/len(answer_scores), "citation_accuracy": sum(citation_scores)/len(citation_scores),
            "paper_retrieval_recall_at_5": sum(paper_recall_scores)/len(paper_recall_scores),
            "evidence_retrieval_recall_at_5": sum(evidence_recall_scores)/len(evidence_recall_scores),
            "mean_latency_ms": sum(latencies)/len(latencies), "llm_calls": 0, "estimated_tokens": 0}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
