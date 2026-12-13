from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    paper_id: str
    title: str = "Unknown title"
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    year: int | None = None
    sections: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    filename: str
    doi: str | None = None
    landing_page_url: str | None = None
    pdf_url: str | None = None
    access_status: str = "uploaded"


class Chunk(BaseModel):
    chunk_id: str
    paper_id: str
    title: str
    page: int
    text: str
    section: str | None = None
    source_type: str = "pdf"
    source_url: str | None = None


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    sources: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    paper_id: str
    title: str
    page: int
    passage: str
    source_type: str = "pdf"
    source_url: str | None = None


class DiscoveredPaper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    landing_page_url: str | None = None
    pdf_url: str | None = None
    access_status: str = "abstract_only"
    abstract: str | None = None


class AnswerReport(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: str
    iterations: int = 1
    queries: list[str] = Field(default_factory=list)
    verification: str = ""
    session_id: str | None = None
    plan: list[str] = Field(default_factory=list)
    plan_rationale: str = ""
    papers: list[DiscoveredPaper] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    papers: list[PaperMetadata]
    comparison: dict[str, dict[str, str]]
    citations: list[Citation]
