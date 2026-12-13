import json
import logging
import re
from typing import TypedDict
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from paperpilot.answering import citations_from_hits, generate_answer, verify_answer
from paperpilot.config import Settings
from paperpilot.discovery import OpenAlexDiscovery, add_abstract_chunk, ingest_discovered
from paperpilot.models import AnswerReport, DiscoveredPaper, SearchHit
from paperpilot.retrieval import PaperStore, tokens

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    plan: list[str]
    queries: list[str]
    hits: list[SearchHit]
    iterations: int
    sufficient: bool
    missing_evidence: list[str]
    papers: list[DiscoveredPaper]
    answer: str
    verification: str
    session_memory: list[dict]
    plan_rationale: str


async def plan_with_llm(question: str, history: list[dict], settings: Settings) -> tuple[list[str], str]:
    """Ask the configured chat model for focused retrieval subquestions.

    The model returns a short rationale for observability, not private chain-of-thought.
    """
    if settings.llm_provider.lower() not in {"openai", "openai_compatible", "ollama"}:
        raise RuntimeError("LLM planning requires an OpenAI-compatible or Ollama provider.")

    recent = history[-3:]
    prompt = (
        "You are planning literature retrieval for a research assistant. Break the user's request into "
        "1 to 4 concrete, self-contained search questions that can find papers and evidence. Resolve "
        "pronouns using the conversation context when possible. Keep queries focused, preserve the "
        "user's scope, and do not answer the question. Return only a JSON object with keys "
        '"subquestions" (array of strings) and "rationale" (one brief sentence explaining the retrieval strategy; '
        "do not provide hidden chain-of-thought).\n\n"
        f"Recent session context: {json.dumps(recent, ensure_ascii=False)}\n"
        f"User question: {question}"
    )
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=settings.planner_timeout_seconds) as client:
            response = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json={"model": settings.llm_model,
                      "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                      **({"reasoning_effort": "none", "response_format": {"type": "json_object"}, "max_tokens": 512}
                         if settings.llm_provider.lower() == "ollama" else {})},
            )
            response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
        parsed = json.loads(content)
        subquestions = parsed.get("subquestions")
        if not isinstance(subquestions, list):
            raise ValueError("Planner response has no subquestions array")
        cleaned = list(dict.fromkeys(q.strip() for q in subquestions if isinstance(q, str) and q.strip()))[:4]
        if not cleaned:
            raise ValueError("Planner returned no usable subquestions")
        rationale = parsed.get("rationale", "")
        return cleaned, rationale.strip() if isinstance(rationale, str) else ""
    except Exception as exc:
        log.exception("LLM planning failed")
        raise RuntimeError(f"LLM planning failed: {exc}") from exc


def build_agent(store: PaperStore, settings: Settings, checkpointer=None, discovery=None, planner=None):
    max_iterations = min(3, max(1, settings.max_iterations))
    discovery = discovery or OpenAlexDiscovery(timeout=settings.discovery_timeout_seconds)
    planner = planner or plan_with_llm

    def load_memory(state: AgentState) -> AgentState:
        previous = state.get("session_memory", [])
        return {"plan": [], "queries": [], "hits": [], "papers": [], "iterations": 0,
                "missing_evidence": [], "session_memory": previous[-9:]}

    async def plan(state: AgentState) -> AgentState:
        plan_items, rationale = await planner(
            state["question"], state.get("session_memory", []), settings)
        return {"plan": plan_items, "plan_rationale": rationale}

    async def retrieve_papers(state: AgentState) -> AgentState:
        candidates: list[DiscoveredPaper] = []
        seen: set[str] = set()
        per_query = max(1, settings.discovery_results_per_query)
        for query in state.get("plan", [state["question"]]):
            for paper in await discovery.search(query, per_query):
                key = (paper.doi or paper.title).lower().strip()
                if key and key not in seen:
                    seen.add(key)
                    candidates.append(paper)
        # Existing uploaded/indexed papers remain available as a supplemental source.
        for query in state.get("plan", [state["question"]]):
            for hit in store.search(query, top_k=settings.top_k, mode="hybrid", dense_weight=settings.dense_weight):
                meta = store.get_paper(hit.chunk.paper_id)
                key = ((meta.doi or meta.title).lower().strip() if meta else "")
                if meta and key and key not in seen:
                    seen.add(key)
                    candidates.append(DiscoveredPaper(
                        paper_id=meta.paper_id, title=meta.title, authors=meta.authors, year=meta.year,
                        doi=meta.doi, landing_page_url=meta.landing_page_url, pdf_url=meta.pdf_url,
                        access_status=meta.access_status, abstract=meta.abstract,
                    ))
        return {"papers": candidates[:max(1, settings.max_discovered_papers)]}

    async def fetch_and_index(state: AgentState) -> AgentState:
        indexed = []
        for paper in state.get("papers", []):
            meta = await ingest_discovered(paper, store)
            if paper.abstract and meta and meta.access_status != "full_text":
                add_abstract_chunk(paper, paper.abstract, store)
                paper.access_status = "abstract_only"
            elif meta and meta.access_status == "full_text":
                paper.access_status = "full_text"
            indexed.append(paper)
        return {"papers": indexed}

    def retrieve_evidence(state: AgentState) -> AgentState:
        allowed = {paper.paper_id for paper in state.get("papers", [])}
        merged: dict[str, SearchHit] = {hit.chunk.chunk_id: hit for hit in state.get("hits", [])}
        queries = state.get("plan", [state["question"]])
        if state.get("iterations", 0) > 0 and state.get("missing_evidence"):
            queries = state["missing_evidence"]
        for query in queries:
            for hit in store.search(query, top_k=settings.top_k, mode="hybrid", dense_weight=settings.dense_weight):
                if hit.chunk.paper_id in allowed and (hit.chunk.chunk_id not in merged or hit.score > merged[hit.chunk.chunk_id].score):
                    merged[hit.chunk.chunk_id] = hit
        return {"hits": sorted(merged.values(), key=lambda h: h.score, reverse=True),
                "iterations": state.get("iterations", 0) + 1,
                "queries": state.get("queries", []) + list(queries)}

    def assess(state: AgentState) -> AgentState:
        hits = state.get("hits", [])
        missing = []
        for subquery in state.get("plan", []):
            terms = {t for t in tokens(subquery) if len(t) > 3}
            matches = sum(bool(terms & set(tokens(hit.chunk.text))) for hit in hits)
            if matches < 1:
                missing.append(subquery)
        sufficient = bool(hits) and not missing and len({h.chunk.chunk_id for h in hits}) >= min(settings.min_evidence, len(state.get("plan", [])))
        return {"sufficient": sufficient, "missing_evidence": missing}

    def refine(state: AgentState) -> AgentState:
        # Preserve the missing facet and broaden it with evidence-oriented terms.
        return {"plan": [f"{query} findings evidence" for query in state.get("missing_evidence", [])] or state.get("plan", [])}

    async def answer(state: AgentState) -> AgentState:
        hits = state.get("hits", [])[:settings.top_k]
        citations = citations_from_hits(hits)
        text = await generate_answer(state["question"], hits, citations, state.get("sufficient", False), settings)
        missing = state.get("missing_evidence", [])
        if missing:
            text += "\n\nEvidence not found for: " + "; ".join(missing)
        return {"answer": text}

    def verify(state: AgentState) -> AgentState:
        citations = citations_from_hits(state.get("hits", [])[:settings.top_k])
        _, message = verify_answer(state.get("answer", ""), citations)
        return {"verification": message}

    def save_memory(state: AgentState) -> AgentState:
        entry = {"question": state.get("question", ""), "plan": state.get("plan", []),
                 "paper_ids": [p.paper_id for p in state.get("papers", [])],
                 "paper_titles": [p.title for p in state.get("papers", [])],
                 "evidence_chunk_ids": [hit.chunk.chunk_id for hit in state.get("hits", [])],
                 "missing_evidence": state.get("missing_evidence", [])}
        history = state.get("session_memory", [])
        return {"session_memory": (history + [entry])[-10:]}

    def route(state: AgentState) -> str:
        return "answer" if state.get("sufficient") or state.get("iterations", 0) >= max_iterations else "refine"

    graph = StateGraph(AgentState)
    graph.add_node("load_memory", load_memory)
    graph.add_node("plan", plan)
    graph.add_node("retrieve_papers", retrieve_papers)
    graph.add_node("fetch_index", fetch_and_index)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("assess", assess)
    graph.add_node("refine", refine)
    graph.add_node("answer", answer)
    graph.add_node("verify", verify)
    graph.add_node("save_memory", save_memory)
    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "plan")
    graph.add_edge("plan", "retrieve_papers")
    graph.add_edge("retrieve_papers", "fetch_index")
    graph.add_edge("fetch_index", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "assess")
    graph.add_conditional_edges("assess", route, {"answer": "answer", "refine": "refine"})
    graph.add_edge("refine", "retrieve_papers")
    graph.add_edge("answer", "verify")
    graph.add_edge("verify", "save_memory")
    graph.add_edge("save_memory", END)
    return graph.compile(checkpointer=checkpointer)


async def ask(agent, question: str, session_id: str | None = None) -> AnswerReport:
    session_id = session_id or str(uuid4())
    result = await agent.ainvoke({"question": question}, config={"configurable": {"thread_id": session_id}})
    hits = result.get("hits", [])[:]
    citations = citations_from_hits(hits)
    sufficient = result.get("sufficient", False)
    return AnswerReport(answer=result.get("answer", ""), citations=citations,
                        confidence="medium" if sufficient else "low", iterations=result.get("iterations", 1),
                        queries=result.get("queries", []), verification=result.get("verification", ""),
                        session_id=session_id, plan=result.get("plan", []), papers=result.get("papers", []),
                        plan_rationale=result.get("plan_rationale", ""),
                        missing_evidence=result.get("missing_evidence", []))
