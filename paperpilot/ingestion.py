import hashlib
import re
import uuid
from pathlib import Path

import fitz

from paperpilot import constants
from paperpilot.models import Chunk, PaperMetadata


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split(text: str, size: int = constants.CHUNK_SIZE_WORDS,
           overlap: int = constants.CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    out = []
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + size])
        if piece:
            out.append(piece)
        if start + size >= len(words):
            break
    return out


def parse_pdf(path: Path) -> tuple[PaperMetadata, list[Chunk]]:
    """Extract page-aware text and conservative metadata; never invent missing fields."""
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:constants.PAPER_ID_HEX_CHARS]
    doc = fitz.open(path)
    try:
        source_pages = [page.get_text("text") for page in doc]
        raw_pages = [_clean(page) for page in source_pages]
        metadata = doc.metadata or {}
        title = _clean(metadata.get("title") or "")
        if not title or title.lower() in {"untitled", "unknown"}:
            candidates = [line.strip() for line in (source_pages[0].splitlines() if source_pages else []) if len(line.strip()) >= constants.PDF_TITLE_MIN_LINE_CHARS]
            title = candidates[0][:constants.PDF_TITLE_MAX_CHARS] if candidates else "Unknown title"
        author_field = _clean(metadata.get("author") or "")
        authors = [a.strip() for a in re.split(r";|,|\band\b", author_field) if a.strip()]
        full_text = "\n".join(source_pages)
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", metadata.get("creationDate", ""))
        year = int(year_match.group(1)) if year_match else None
        abstract_match = re.search(r"(?is)\babstract\b\s*[:\n]?\s*(.{80,1800}?)(?=\b(?:1\s+)?introduction\b|\n\s*keywords\b)", full_text)
        abstract = _clean(abstract_match.group(1)) if abstract_match else None
        section_names = []
        for line in re.findall(r"(?m)^\s*(?:\d+(?:\.\d+)*\s+)?([A-Z][A-Za-z][A-Za-z &:-]{2,55})\s*$", full_text):
            name = _clean(line)
            if name.lower() not in {"references", "acknowledgments"} and name not in section_names:
                section_names.append(name)
        refs = []
        ref_text = re.split(r"(?im)^\s*references\s*$", full_text, maxsplit=1)
        if len(ref_text) == 2:
            refs = [_clean(x) for x in re.split(r"\n\s*\n", ref_text[1]) if len(_clean(x)) >= constants.PDF_REFERENCE_MIN_CHARS][:constants.PDF_MAX_REFERENCES]
        paper = PaperMetadata(paper_id=digest, title=title, authors=authors, abstract=abstract,
                              year=year, sections=section_names, references=refs, filename=path.name)
        chunks: list[Chunk] = []
        for page_num, page_text in enumerate(raw_pages, 1):
            for index, part in enumerate(_split(page_text)):
                chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"paperpilot:{digest}:{page_num}:{index}"))
                section = next((s for s in reversed(section_names) if s.lower() in part.lower()), None)
                chunks.append(Chunk(chunk_id=chunk_id, paper_id=digest, title=title, page=page_num, text=part, section=section))
        if not chunks:
            raise ValueError("No extractable text was found; this PDF may be scanned or image-only")
        return paper, chunks
    finally:
        doc.close()
