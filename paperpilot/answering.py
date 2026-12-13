import logging

import httpx

from paperpilot.config import Settings
from paperpilot.models import AnswerReport, Citation, SearchHit

log = logging.getLogger(__name__)


def citations_from_hits(hits: list[SearchHit], limit: int = 6) -> list[Citation]:
    seen = set()
    out = []
    for hit in hits:
        key = (hit.chunk.paper_id, hit.chunk.page)
        if key in seen:
            continue
        seen.add(key)
        out.append(Citation(paper_id=hit.chunk.paper_id, title=hit.chunk.title, page=hit.chunk.page,
                            passage=hit.chunk.text, source_type=hit.chunk.source_type,
                            source_url=hit.chunk.source_url))
        if len(out) >= limit:
            break
    return out


def verify_answer(answer: str, citations: list[Citation]) -> tuple[bool, str]:
    if not citations:
        return False, "No supporting passages were retrieved."
    stop = {"this", "that", "with", "from", "were", "was", "have", "has", "and", "the", "for", "are", "but", "not", "into", "using", "which", "their", "they", "than", "then", "also", "paper", "study", "results", "reported"}
    re = __import__("re")
    markers = list(re.finditer(r"\[(\d+)\]", answer))
    if not markers:
        return False, "The answer has no explicit citation markers; supporting passages are listed below."
    start = 0
    for match in markers:
        marker = int(match.group(1))
        if marker < 1 or marker > len(citations):
            return False, "At least one citation marker does not resolve to a retrieved passage."
        claim_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", answer[start:match.start()]) if len(w) > 3 and w.lower() not in stop}
        passage_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", citations[marker - 1].passage) if len(w) > 3 and w.lower() not in stop}
        if not claim_terms & passage_terms:
            return False, "At least one cited claim could not be matched to its cited passage; treat it as unverified."
        start = match.end()
    return True, "Cited claims share key terms with their retrieved source passages; review the passages for context."


def extractive_answer(question: str, hits: list[SearchHit], citations: list[Citation], sufficient: bool) -> str:
    if not hits:
        return "I could not find supporting passages in the indexed papers. Please ingest relevant papers or try a more specific query."
    selected = []
    seen = set()
    for index, hit in enumerate(hits):
        sentence = hit.chunk.text[:600].strip()
        if sentence and sentence not in seen:
            seen.add(sentence)
            citation_index = next((i for i, c in enumerate(citations, 1)
                                   if c.paper_id == hit.chunk.paper_id and c.page == hit.chunk.page), 1)
            selected.append(f"{sentence} [{citation_index}]")
        if len(selected) >= 3:
            break
    prefix = "The indexed evidence is limited, so this is a partial answer. " if not sufficient else "Based on the retrieved papers: "
    return prefix + " ".join(selected)


async def generate_answer(question: str, hits: list[SearchHit], citations: list[Citation], sufficient: bool, settings: Settings) -> str:
    if settings.llm_provider.lower() in {"openai", "openai_compatible", "ollama"}:
        context = "\n".join(
            f"[{i}] {c.title}, {('abstract' if c.source_type == 'abstract' else f'page {c.page}')}: {c.passage}"
            for i, c in enumerate(citations, 1))
        prompt = ("Answer only using the provided research passages. Mark each supported claim with [n]. "
                  "If the passages do not answer the question, state what is unknown. Do not invent studies, pages, or findings.\n\n"
                  f"Question: {question}\n\nPassages:\n{context}")
        try:
            headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
            async with httpx.AsyncClient(timeout=90) as client:
                response = await client.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", headers=headers,
                    json={"model": settings.llm_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                          **({"reasoning_effort": "none", "max_tokens": 1024} if settings.llm_provider.lower() == "ollama" else {})})
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            log.warning("LLM generation failed; using extractive fallback: %s", exc)
    return extractive_answer(question, hits, citations, sufficient)


def comparison_matrix(hits: list[SearchHit]) -> tuple[dict[str, dict[str, str]], list[Citation]]:
    fields = ["Methodology", "Datasets", "Evaluation metrics", "Reported results", "Strengths", "Limitations"]
    papers: dict[str, list[SearchHit]] = {}
    for hit in hits:
        papers.setdefault(hit.chunk.paper_id, []).append(hit)
    matrix: dict[str, dict[str, str]] = {}
    citations = citations_from_hits(hits, limit=30)
    for paper_id, items in papers.items():
        title = items[0].chunk.title
        all_text = " ".join(h.chunk.text for h in items)
        # Keep extracted content tied to passages; unknown is explicit when no field cue exists.
        cues = {
            "Methodology": ("method", "approach", "we propose", "model", "algorithm"),
            "Datasets": ("dataset", "corpus", "benchmark data", "samples"),
            "Evaluation metrics": ("metric", "accuracy", "precision", "recall", "f1", "auc", "bleu", "rouge"),
            "Reported results": ("result", "achieved", "improved", "outperformed", "score", "%"),
            "Strengths": ("advantage", "strength", "effective", "robust", "outperform"),
            "Limitations": ("limitation", "however", "future work", "challenge", "weakness"),
        }
        row = {}
        lower = all_text.lower()
        for field in fields:
            cue = next((word for word in cues[field] if word in lower), None)
            passage = next((h for h in items if cue and cue in h.chunk.text.lower()), None)
            if passage:
                snippet = passage.chunk.text[:420].strip()
                citation_num = next((i for i, c in enumerate(citations, 1)
                                     if c.paper_id == passage.chunk.paper_id and c.page == passage.chunk.page), None)
                row[field] = f"{snippet} [{citation_num}]" if citation_num else snippet
            else:
                row[field] = "Not reported in the retrieved passages."
        matrix[title] = row
    return matrix, citations


def check_answer(answer: str, citations: list[Citation]) -> tuple[bool, str]:
    return verify_answer(answer, citations)
