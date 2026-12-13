import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from paperpilot.agent import ask, build_agent
from paperpilot.answering import comparison_matrix
from paperpilot.config import get_settings
from paperpilot.ingestion import parse_pdf
from paperpilot.models import PaperMetadata
from paperpilot.retrieval import PaperStore

logging.basicConfig(level=logging.INFO)
settings = get_settings()
store = PaperStore(settings)
agent = build_agent(store, settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    global agent
    path = settings.memory_db_path or (settings.data_dir / "agent_memory.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as checkpointer:
        await checkpointer.setup()
        agent = build_agent(store, settings, checkpointer=checkpointer)
        yield


app = FastAPI(title="PaperPilot", version="0.1.0", description="Evidence-grounded scientific paper search and Q&A", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=30)
    mode: str = "hybrid"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=2, max_length=10)


@app.get("/health")
def health():
    return {
        "status": "ok", "papers": len(store.all_papers()), "chunks": len(store.chunks),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_model_loaded": store.vectorizer.loaded,
        "embedding_device": str(store.vectorizer.model.device) if store.vectorizer.model is not None else None,
        "reranker_model": settings.reranker_model,
        "reranker_enabled": settings.reranker_enabled,
        "reranker_loaded": store._reranker is not None,
        "reranker_device": str(store._reranker.model.device) if store._reranker is not None else None,
        "reranker_error": store.reranker_error,
    }


@app.post("/papers/upload")
async def upload_papers(files: list[UploadFile] = File(...)):
    results = []
    for upload in files:
        if not upload.filename or not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Only PDF files are supported")
        data = await upload.read()
        if not data:
            raise HTTPException(400, f"{upload.filename} is empty")
        if len(data) > 50 * 1024 * 1024:
            raise HTTPException(413, f"{upload.filename} exceeds the 50 MB limit")
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", dir=settings.data_dir, delete=False) as temp:
                temp.write(data)
                temp_path = Path(temp.name)
            paper, chunks = parse_pdf(temp_path)
            paper = paper.model_copy(update={"filename": Path(upload.filename).name})
            count = store.upsert(paper, chunks)
            results.append({"paper": paper.model_dump(), "chunks_indexed": count})
        except Exception as exc:
            raise HTTPException(422, f"Could not ingest {upload.filename}: {exc}") from exc
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
    return {"ingested": results}


@app.get("/papers")
def list_papers():
    return [p.model_dump() for p in store.all_papers()]


@app.post("/search")
def search(request: QueryRequest):
    if request.mode not in {"naive", "hybrid"}:
        raise HTTPException(400, "mode must be 'naive' or 'hybrid'")
    hits = store.search(request.query, top_k=request.top_k, mode=request.mode, dense_weight=settings.dense_weight)
    return {"query": request.query, "results": [{"chunk": h.chunk.model_dump(), "score": h.score, "sources": h.sources} for h in hits]}


@app.post("/ask")
async def question_answer(request: AskRequest):
    return (await ask(agent, request.question, request.session_id)).model_dump()


@app.post("/compare")
def compare(request: CompareRequest):
    if len(set(request.paper_ids)) < 2:
        raise HTTPException(400, "Choose at least two distinct papers")
    missing = [pid for pid in request.paper_ids if store.get_paper(pid) is None]
    if missing:
        raise HTTPException(404, f"Unknown paper ids: {', '.join(missing)}")
    hits = []
    for chunk in store.chunks.values():
        if chunk.paper_id in request.paper_ids:
            from paperpilot.models import SearchHit
            hits.append(SearchHit(chunk=chunk, score=1.0, sources=["paper selection"]))
    matrix, citations = comparison_matrix(hits)
    papers = [store.get_paper(pid) for pid in request.paper_ids]
    return {"papers": [p.model_dump() for p in papers if p], "comparison": matrix, "citations": [c.model_dump() for c in citations]}


@app.get("/evidence/{paper_id}/{page}")
def evidence(paper_id: str, page: int):
    if store.get_paper(paper_id) is None:
        raise HTTPException(404, "Paper not found")
    chunks = [c.model_dump() for c in store.chunks.values() if c.paper_id == paper_id and c.page == page]
    if not chunks:
        raise HTTPException(404, "No indexed passage found for this page")
    return {"paper": store.get_paper(paper_id).model_dump(), "page": page, "passages": chunks}
