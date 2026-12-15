"""OpenAlex paper discovery and conservative open-access full-text ingestion."""
import hashlib
import logging
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from paperpilot import constants
from paperpilot.ingestion import parse_pdf
from paperpilot.models import Chunk, DiscoveredPaper, PaperMetadata
from paperpilot.retrieval import PaperStore

log = logging.getLogger(__name__)


def _abstract(inverted: dict | None) -> str | None:
    if not isinstance(inverted, dict):
        return None
    words: list[str] = []
    for token, positions in inverted.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int) and 0 <= position < constants.OPENALEX_ABSTRACT_MAX_POSITION:
                while len(words) <= position:
                    words.append("")
                words[position] = token
    text = " ".join(word for word in words if word).strip()
    return text or None


def _doi(work: dict) -> str | None:
    value = work.get("doi")
    return value.replace("https://doi.org/", "") if isinstance(value, str) else None


class OpenAlexDiscovery:
    def __init__(self, timeout: float = constants.DEFAULT_DISCOVERY_TIMEOUT_SECONDS):
        self.timeout = timeout

    async def search(self, query: str, limit: int = constants.DEFAULT_DISCOVERY_RESULTS) -> list[DiscoveredPaper]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                response = await client.get("https://api.openalex.org/works", params={
                    "search": query, "per-page": min(max(limit, 1), constants.OPENALEX_MAX_RESULTS_PER_REQUEST),
                    "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,best_oa_location,primary_location",
                })
                response.raise_for_status()
                works = response.json().get("results", [])
        except Exception as exc:
            log.info("OpenAlex discovery unavailable: %s", exc)
            return []
        papers = []
        for work in works:
            title = (work.get("title") or "").strip()
            if not title:
                continue
            work_id = str(work.get("id") or title)
            paper_id = "openalex-" + work_id.rstrip("/").split("/")[-1]
            location = work.get("best_oa_location") or work.get("primary_location") or {}
            landing = location.get("landing_page_url")
            pdf_url = location.get("pdf_url")
            if not pdf_url:
                oa = work.get("open_access") or {}
                pdf_url = oa.get("oa_url")
            authors = [a.get("author", {}).get("display_name", "") for a in work.get("authorships", [])]
            papers.append(DiscoveredPaper(
                paper_id=paper_id, title=title, authors=[a for a in authors if a],
                year=work.get("publication_year"), doi=_doi(work), landing_page_url=landing,
                pdf_url=pdf_url, access_status="open_access" if pdf_url else "abstract_only",
                abstract=_abstract(work.get("abstract_inverted_index")),
            ))
        return papers


async def ingest_discovered(paper: DiscoveredPaper, store: PaperStore) -> PaperMetadata | None:
    """Index full text when available; otherwise index the OpenAlex abstract as page 0."""
    existing = store.get_paper(paper.paper_id)
    if existing:
        return existing
    if paper.pdf_url:
        parsed = urlparse(paper.pdf_url)
        if parsed.scheme == "https" and parsed.hostname:
            try:
                async with httpx.AsyncClient(timeout=constants.PDF_DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True) as client:
                    response = await client.get(paper.pdf_url)
                    response.raise_for_status()
                    data = response.content
                if len(data) <= constants.PDF_DOWNLOAD_MAX_BYTES and data.startswith(constants.PDF_SIGNATURE):
                    with tempfile.NamedTemporaryFile(suffix=".pdf", dir=store.root, delete=False) as handle:
                        path = Path(handle.name)
                        handle.write(data)
                    try:
                        extracted, chunks = parse_pdf(path)
                        extracted = extracted.model_copy(update={
                            "paper_id": paper.paper_id, "title": paper.title,
                            "authors": paper.authors or extracted.authors, "year": paper.year,
                            "doi": paper.doi, "landing_page_url": paper.landing_page_url,
                            "pdf_url": paper.pdf_url, "access_status": "full_text",
                            "filename": paper.title[:constants.DISCOVERED_PDF_FILENAME_TITLE_MAX_CHARS] + ".pdf",
                        })
                        chunks = [c.model_copy(update={"paper_id": paper.paper_id, "title": paper.title,
                            "source_type": "pdf", "source_url": paper.landing_page_url or paper.pdf_url}) for c in chunks]
                        store.upsert(extracted, chunks)
                        return extracted
                    finally:
                        path.unlink(missing_ok=True)
            except Exception as exc:
                log.info("Could not fetch open-access PDF for %s: %s", paper.paper_id, exc)
    metadata = PaperMetadata(
        paper_id=paper.paper_id, title=paper.title, authors=paper.authors, year=paper.year,
        doi=paper.doi, landing_page_url=paper.landing_page_url, pdf_url=paper.pdf_url,
        abstract=paper.abstract, access_status="abstract_only", filename="OpenAlex abstract",
    )
    store.upsert(metadata, [])
    return metadata


def add_abstract_chunk(paper: DiscoveredPaper, abstract: str | None, store: PaperStore) -> None:
    if not abstract or any(c.paper_id == paper.paper_id for c in store.chunks.values()):
        return
    chunk_id = hashlib.sha256((paper.paper_id + ":abstract").encode()).hexdigest()[:constants.ABSTRACT_CHUNK_ID_HEX_CHARS]
    chunk = Chunk(chunk_id=chunk_id, paper_id=paper.paper_id, title=paper.title, page=constants.ABSTRACT_SOURCE_PAGE,
                  text=abstract, source_type="abstract", source_url=paper.landing_page_url)
    metadata = store.get_paper(paper.paper_id)
    if metadata:
        metadata = metadata.model_copy(update={"abstract": abstract})
        store.upsert(metadata, [chunk])
