from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from paperpilot import constants


AgentAction = Literal["search_library", "search_online", "read_paper", "ask_user", "finish"]


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: AgentAction
    reason: str = Field(default="", max_length=constants.DECISION_REASON_MAX_CHARS)
    query: str = Field(default="", max_length=constants.REQUEST_TEXT_MAX_CHARS)
    paper_ids: list[str] = Field(default_factory=list, max_length=constants.REQUEST_PAPER_IDS_MAX_ITEMS)
    paper_id: str = Field(default="", max_length=constants.DECISION_PAPER_ID_MAX_CHARS)
    clarification: str = Field(default="", max_length=constants.REQUEST_TEXT_MAX_CHARS)
    sufficient: bool = False
    missing_evidence: list[str] = Field(default_factory=list, max_length=constants.DECISION_MISSING_EVIDENCE_MAX_ITEMS)

    @model_validator(mode="after")
    def validate_action_arguments(self):
        self.query = self.query.strip()
        self.paper_id = self.paper_id.strip()
        self.clarification = self.clarification.strip()
        if self.action in {"search_library", "search_online"} and not self.query:
            raise ValueError("Search actions require a nonempty query")
        if self.action == "read_paper" and not self.paper_id:
            raise ValueError("read_paper requires a known paper_id")
        if self.action == "ask_user" and not self.clarification:
            raise ValueError("ask_user requires a clarification question")
        return self


class AgentTrace(BaseModel):
    action: str
    reason: str = ""
    query: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    observation: str = ""
    success: bool = True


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
    status: Literal["answered", "needs_clarification", "budget_exhausted", "controller_error"] = "answered"
    action_trace: list[AgentTrace] = Field(default_factory=list)
    controller_calls: int = 0
    stop_reason: str = ""
