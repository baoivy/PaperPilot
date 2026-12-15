"""A tool-selecting research agent, with checkpointed clarification and bounded actions."""
import asyncio
import json
import logging
import re
import time
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from paperpilot import constants
from paperpilot.answering import citations_from_hits, extractive_answer, generate_answer, check_citation_format
from paperpilot.config import Settings
from paperpilot.discovery import OpenAlexDiscovery, add_abstract_chunk, ingest_discovered
from paperpilot.models import AgentDecision, AgentTrace, AnswerReport, DiscoveredPaper, PaperMetadata, SearchHit
from paperpilot.ollama import chat
from paperpilot.prompts import controller_prompt
from paperpilot.retrieval import PaperStore

log = logging.getLogger(__name__)
TOOLS = {"search_library", "search_online", "read_paper"}


class AgentState(TypedDict, total=False):
    question: str
    task_question: str
    plan: list[str]
    queries: list[str]
    hits: list[SearchHit]
    papers: list[DiscoveredPaper]
    iterations: int
    controller_calls: int
    decision: dict
    action_trace: list[dict]
    observations: list[str]
    executed: dict[str, str]
    sufficient: bool
    missing_evidence: list[str]
    answer: str
    verification: str
    session_memory: list[dict]
    plan_rationale: str
    awaiting_clarification: bool
    pending_task: str
    clarification_question: str
    deadline: float
    status: str
    stop_reason: str


def _paper(meta: PaperMetadata) -> DiscoveredPaper:
    return DiscoveredPaper(**meta.model_dump(exclude={"filename", "sections", "references"}))


def _evidence(hits: list[SearchHit], limit: int) -> list[SearchHit]:
    """Keep at least one passage per paper before filling the remaining slots."""
    first, rest, seen = [], [], set()
    for hit in hits:
        if hit.chunk.paper_id in seen:
            rest.append(hit)
        else:
            seen.add(hit.chunk.paper_id)
            first.append(hit)
    return (first + rest)[:limit]


def _context(state: AgentState, store: PaperStore, settings: Settings) -> dict:
    """Keep controller observations small enough for the hosted chat context."""
    context = {
        "task": state["task_question"][-constants.CONTEXT_TASK_MAX_CHARS:],
        "user_message": state["question"],
        "recent_history": [{k: entry.get(k) for k in ("question", "answer", "paper_ids", "paper_titles", "status")}
                           for entry in state.get("session_memory", [])[-constants.CONTEXT_HISTORY_TURNS:]],
        "library": [{"paper_id": p.paper_id, "title": p.title[:constants.CONTEXT_PAPER_TITLE_MAX_CHARS], "access_status": p.access_status}
                    for p in store.all_papers()[-constants.CONTEXT_LIBRARY_PAPERS:]],
        "library_paper_count": len(store.papers),
        "discovered_papers": [{"paper_id": p.paper_id, "title": p.title[:constants.CONTEXT_PAPER_TITLE_MAX_CHARS], "year": p.year,
                               "access_status": p.access_status, "abstract": (p.abstract or "")[:constants.CONTEXT_ABSTRACT_MAX_CHARS],
                               "pdf_available": bool(p.pdf_url)} for p in state.get("papers", [])[-constants.CONTEXT_DISCOVERED_PAPERS:]],
        "evidence": [{"chunk_id": h.chunk.chunk_id, "paper_id": h.chunk.paper_id,
                      "page": h.chunk.page, "source_type": h.chunk.source_type,
                      "text": h.chunk.text[:constants.CONTEXT_PASSAGE_MAX_CHARS], "score": h.score}
                     for h in _evidence(state.get("hits", []), settings.top_k)],
        "observations": state.get("observations", [])[-constants.CONTEXT_OBSERVATION_COUNT:],
        "remaining_decisions": max(0, settings.max_agent_steps - state.get("controller_calls", 0)),
        "remaining_seconds": max(0, int(state["deadline"] - time.monotonic())),
    }
    # Retain the latest observations and paper IDs while bounding prompt size.
    while len(json.dumps(context, ensure_ascii=False)) > constants.CONTROLLER_CONTEXT_MAX_CHARS:
        for key in ("library", "discovered_papers", "recent_history", "observations"):
            if len(context[key]) > 1:
                context[key].pop(0)
                break
        else:
            for item in context["evidence"]:
                item["text"] = item["text"][:constants.COMPACT_PASSAGE_MAX_CHARS]
            if len(context["task"]) > constants.COMPACT_TASK_MAX_CHARS:
                context["task"] = context["task"][:constants.COMPACT_TASK_EDGE_CHARS] + "\n...\n" + context["task"][-constants.COMPACT_TASK_EDGE_CHARS:]
            context["user_message"] = context["user_message"][-constants.COMPACT_USER_MESSAGE_MAX_CHARS:]
            break
    return context


async def decide_with_llm(context: dict, settings: Settings) -> AgentDecision:
    instruction = controller_prompt(AgentDecision.model_json_schema())
    content = await chat([
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ], settings, schema=AgentDecision.model_json_schema(), num_predict=constants.CONTROLLER_MAX_OUTPUT_TOKENS,
       timeout=settings.planner_timeout_seconds)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
    return AgentDecision.model_validate_json(content)


def build_agent(store: PaperStore, settings: Settings, checkpointer=None, discovery=None, controller=None, answerer=None):
    discovery = discovery or OpenAlexDiscovery(timeout=settings.discovery_timeout_seconds)
    controller = controller or decide_with_llm
    answerer = answerer or generate_answer

    def prepare(state: AgentState) -> dict:
        resuming = state.get("awaiting_clarification", False)
        task = state["question"]
        if resuming:
            task = (f"{state.get('pending_task', '')[:constants.PENDING_TASK_MAX_CHARS]}\n"
                    f"Clarification requested: {state.get('clarification_question', '')}\n"
                    f"User clarification: {state['question']}")
        return {"task_question": task, "plan": [], "queries": [], "iterations": 0, "controller_calls": 0,
                "decision": {}, "action_trace": [], "executed": {}, "sufficient": False,
                "missing_evidence": [], "answer": "", "verification": "", "plan_rationale": "",
                "papers": state.get("papers", []) if resuming else [],
                "hits": state.get("hits", []) if resuming else [],
                "observations": state.get("observations", [])[-constants.RESUME_OBSERVATION_COUNT:] if resuming else [],
                "session_memory": state.get("session_memory", [])[-constants.SESSION_MEMORY_MAX_TURNS:],
                "awaiting_clarification": False, "pending_task": "", "clarification_question": "",
                "deadline": time.monotonic() + settings.agent_timeout_seconds,
                "status": "answered", "stop_reason": ""}

    async def control(state: AgentState) -> dict:
        remaining = state["deadline"] - time.monotonic()
        if state["controller_calls"] >= settings.max_agent_steps or remaining <= 0:
            error = remaining > 0 and bool(state["action_trace"]) and all(t["action"] == "controller_error" for t in state["action_trace"])
            return {"decision": AgentDecision(action="finish", reason="Agent decision/time budget exhausted.").model_dump(),
                    "status": "controller_error" if error else "budget_exhausted",
                    "stop_reason": "Agent decision/time budget exhausted.", "sufficient": False}
        try:
            raw = await asyncio.wait_for(controller(_context(state, store, settings), settings),
                                         timeout=min(settings.planner_timeout_seconds, remaining))
            decision = raw if isinstance(raw, AgentDecision) else AgentDecision.model_validate(raw)
        except Exception as exc:
            log.warning("Agent controller failed: %s", exc)
            error = str(exc) or type(exc).__name__
            observation = f"Controller error: {error[:constants.CONTROLLER_ERROR_MAX_CHARS]}. Return a valid action with its required arguments."
            return {"decision": {"action": "controller_error"}, "controller_calls": state["controller_calls"] + 1,
                    "observations": [*state["observations"], observation],
                    "action_trace": [*state["action_trace"], AgentTrace(action="controller_error", observation=observation,
                                                                     success=False).model_dump()]}
        queries = list(state["queries"])
        if decision.action in TOOLS and decision.query and decision.query not in queries:
            queries.append(decision.query)
        return {"decision": decision.model_dump(), "controller_calls": state["controller_calls"] + 1,
                "plan_rationale": decision.reason, "plan": queries, "queries": queries,
                "missing_evidence": decision.missing_evidence,
                "sufficient": decision.action == "finish" and decision.sufficient and bool(state["hits"])}

    def merge_papers(existing, incoming):
        merged = {p.paper_id: p for p in existing}
        seen = {(p.doi or p.title).casefold().strip() for p in existing}
        for paper in incoming:
            key = (paper.doi or paper.title).casefold().strip()
            if paper.paper_id in merged:
                merged[paper.paper_id] = paper
            elif key not in seen:
                merged[paper.paper_id] = paper
                seen.add(key)
        return list(merged.values())[-max(constants.PAPER_CANDIDATE_POOL_MIN_CAPACITY, settings.max_discovered_papers):]

    async def search_library(decision, state):
        unknown = [key for key in decision.paper_ids if store.get_paper(key) is None]
        if unknown:
            raise ValueError(f"Unknown library paper IDs: {unknown}")
        hits = await asyncio.to_thread(store.search, decision.query, top_k=settings.top_k, mode="hybrid",
                                       dense_weight=settings.dense_weight, paper_ids=decision.paper_ids or None)
        papers = [_paper(store.get_paper(h.chunk.paper_id)) for h in hits if store.get_paper(h.chunk.paper_id)]
        return hits, papers, f"Library search returned {len(hits)} passages from {list(dict.fromkeys(h.chunk.paper_id for h in hits))}."

    async def search_online(decision, state):
        papers = await discovery.search(decision.query, settings.discovery_results_per_query)
        return [], papers, f"Online search returned {len(papers)} paper candidates. Select read_paper for their contents."

    async def read_paper(decision, state):
        opened = {key for step in state["action_trace"] if step["action"] == "read_paper" and step["success"]
                  for key in step["paper_ids"]}
        if decision.paper_id not in opened and len(opened) >= settings.max_discovered_papers:
            raise ValueError("Paper-reading budget reached; use indexed evidence or finish")
        paper = next((p for p in state["papers"] if p.paper_id == decision.paper_id), None)
        if paper is None:
            meta = store.get_paper(decision.paper_id)
            paper = _paper(meta) if meta else None
        if paper is None:
            raise ValueError("Unknown paper_id. Choose an ID from the library or online search results.")
        meta = await ingest_discovered(paper, store)
        if meta is None:
            raise ValueError("Paper could not be read")
        if meta.access_status != "full_text" and meta.abstract:
            add_abstract_chunk(paper, meta.abstract, store)
        paper = _paper(store.get_paper(paper.paper_id) or meta)
        query = decision.query or state["task_question"][:constants.REQUEST_TEXT_MAX_CHARS]
        hits = await asyncio.to_thread(store.search, query, top_k=settings.top_k, mode="hybrid",
                                       dense_weight=settings.dense_weight, paper_ids=[paper.paper_id])
        observation = f"Read {paper.paper_id}: access={paper.access_status}, {len(hits)} passages available."
        if not hits:
            observation += " No full text or abstract evidence could be obtained."
        return hits, [paper], observation

    implementations = {"search_library": search_library, "search_online": search_online, "read_paper": read_paper}

    async def run_tool(state: AgentState) -> dict:
        decision = AgentDecision.model_validate(state["decision"])
        key = json.dumps([decision.action, decision.query.casefold().strip(), sorted(decision.paper_ids), decision.paper_id])
        hits, papers = [], []
        success = True
        try:
            if key in state["executed"]:
                observation = "Duplicate call skipped. " + state["executed"][key]
            else:
                remaining = state["deadline"] - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Agent time budget exhausted before tool execution")
                hits, papers, observation = await asyncio.wait_for(implementations[decision.action](decision, state), remaining)
        except Exception as exc:
            success = False
            error = str(exc) or type(exc).__name__
            observation = f"{decision.action} failed: {error[:constants.TOOL_ERROR_MAX_CHARS]}"
            log.warning("%s", observation)
        merged_hits = {h.chunk.chunk_id: h for h in hits}
        for hit in state["hits"]:
            merged_hits.setdefault(hit.chunk.chunk_id, hit)
        executed = dict(state["executed"])
        if success:
            executed[key] = observation
        trace = AgentTrace(action=decision.action, reason=decision.reason, query=decision.query,
                           paper_ids=decision.paper_ids or ([decision.paper_id] if decision.paper_id else []),
                           observation=observation, success=success)
        return {"iterations": state["iterations"] + (key not in state["executed"]), "executed": executed,
                "hits": list(merged_hits.values())[:settings.top_k * settings.max_discovered_papers],
                "papers": merge_papers(state["papers"], papers),
                "observations": [*state["observations"], observation],
                "action_trace": [*state["action_trace"], trace.model_dump()]}

    def clarify(state: AgentState) -> dict:
        decision = AgentDecision.model_validate(state["decision"])
        return {"answer": decision.clarification, "status": "needs_clarification", "sufficient": False,
                "awaiting_clarification": True, "pending_task": state["task_question"],
                "clarification_question": decision.clarification, "verification": "Awaiting user clarification.",
                "stop_reason": "Waiting for the user to clarify the request.",
                "action_trace": [*state["action_trace"], AgentTrace(action="ask_user", reason=decision.reason,
                    observation=decision.clarification).model_dump()]}

    async def finish(state: AgentState) -> dict:
        decision = AgentDecision.model_validate(state["decision"])
        hits = _evidence([h for h in state["hits"] if not decision.paper_ids or h.chunk.paper_id in decision.paper_ids], settings.top_k)
        citations = citations_from_hits(hits)
        status, sufficient = state["status"], state["sufficient"] and bool(hits)
        reason = state["stop_reason"] or decision.reason
        if hits:
            remaining = state["deadline"] - time.monotonic()
            if status in {"budget_exhausted", "controller_error"} or remaining <= 0:
                answer = extractive_answer(state["task_question"], hits, citations, False)
                sufficient = False
            else:
                try:
                    answer = await asyncio.wait_for(answerer(state["task_question"], hits, citations, sufficient, settings), remaining)
                except asyncio.TimeoutError:
                    answer = extractive_answer(state["task_question"], hits, citations, False)
                    status, sufficient = "budget_exhausted", False
                    reason = "Answer generation exceeded the remaining time budget."
            verification = check_citation_format(answer, citations)[1]
        elif state["papers"]:
            rows = []
            for paper in state["papers"]:
                url = paper.landing_page_url or (f"https://doi.org/{paper.doi}" if paper.doi else None)
                title = f"[{paper.title}]({url})" if url else paper.title
                rows.append(f"- {title} ({paper.year or 'year unknown'})")
            answer = "Paper metadata is available, but no supporting passages were read:\n\n" + "\n".join(rows)
            verification = "Metadata listing only; no passage-level claims were verified."
        else:
            answer = extractive_answer(state["task_question"], [], [], False)
            verification = "No supporting passages were retrieved."
            if status == "controller_error":
                answer = "The agent could not select a valid action. Please retry the request."
            elif status == "budget_exhausted":
                answer = "The agent reached its decision/time budget before finding supporting passages."
        if state["missing_evidence"]:
            answer += "\n\nEvidence not found for: " + "; ".join(state["missing_evidence"])
        return {"answer": answer, "verification": verification, "stop_reason": reason,
                "hits": hits, "status": status, "sufficient": sufficient,
                "awaiting_clarification": False, "pending_task": "", "clarification_question": "",
                "action_trace": [*state["action_trace"], AgentTrace(action="finish", reason=reason,
                    observation=verification, success=status == "answered").model_dump()]}

    def save_memory(state: AgentState) -> dict:
        entry = {"question": state["question"][:constants.MEMORY_QUESTION_MAX_CHARS], "task": state["task_question"][:constants.MEMORY_TASK_MAX_CHARS],
                 "answer": state["answer"][:constants.MEMORY_ANSWER_MAX_CHARS], "status": state["status"],
                 "paper_ids": [p.paper_id for p in state["papers"]],
                 "paper_titles": [p.title[:constants.MEMORY_PAPER_TITLE_MAX_CHARS] for p in state["papers"]],
                 "evidence_chunk_ids": [h.chunk.chunk_id for h in state["hits"]],
                 "missing_evidence": state["missing_evidence"]}
        return {"session_memory": [*state["session_memory"], entry][-constants.SESSION_MEMORY_MAX_TURNS:]}

    def route(state: AgentState) -> str:
        action = state["decision"]["action"]
        return "controller" if action == "controller_error" else action

    graph = StateGraph(AgentState)
    graph.add_node("prepare", prepare)
    graph.add_node("controller", control)
    for name in TOOLS:
        graph.add_node(name, run_tool)
        graph.add_edge(name, "controller")
    graph.add_node("ask_user", clarify)
    graph.add_node("finish", finish)
    graph.add_node("save_memory", save_memory)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "controller")
    graph.add_conditional_edges("controller", route,
        {name: name for name in (*TOOLS, "ask_user", "finish", "controller")})
    graph.add_edge("ask_user", "save_memory")
    graph.add_edge("finish", "save_memory")
    graph.add_edge("save_memory", END)
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return graph.compile(checkpointer=saver).with_config({"recursion_limit": settings.max_agent_steps * constants.GRAPH_STEPS_PER_DECISION + constants.GRAPH_FIXED_STEP_ALLOWANCE})


async def ask(agent, question: str, session_id: str | None = None) -> AnswerReport:
    session_id = session_id or str(uuid4())
    state = await agent.ainvoke({"question": question}, config={"configurable": {"thread_id": session_id}})
    clarifying = state["status"] == "needs_clarification"
    return AnswerReport(answer=state["answer"], citations=[] if clarifying else citations_from_hits(state["hits"]),
                        confidence="medium" if state["sufficient"] else "low", iterations=state["iterations"],
                        queries=state["queries"], verification=state["verification"], session_id=session_id,
                        plan=state["plan"], plan_rationale=state["plan_rationale"], papers=state["papers"],
                        missing_evidence=state["missing_evidence"], status=state["status"],
                        action_trace=state["action_trace"], controller_calls=state["controller_calls"], stop_reason=state["stop_reason"])
