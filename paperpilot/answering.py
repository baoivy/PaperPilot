import logging
import re

from paperpilot import constants
from paperpilot.config import Settings
from paperpilot.models import Citation, SearchHit
from paperpilot.ollama import chat
from paperpilot.prompts import answer_prompt

log = logging.getLogger(__name__)


def citations_from_hits(hits: list[SearchHit], limit: int = constants.ANSWER_CITATION_LIMIT) -> list[Citation]:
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


def check_citation_format(answer: str, citations: list[Citation]) -> tuple[bool, str]:
    """Check numeric [n] markers and source indices, without judging claim accuracy."""
    if not citations:
        return False, "No citation sources are available."
    # Inspect numeric-looking brackets; ordinary Markdown link labels are not citations.
    markers = re.findall(r"\[([ \t]*[+-]?[0-9][^\]\n]*|\s*)\]", answer)
    if not markers:
        return False, "No citation markers found; use [1], [2], etc."
    for marker in markers:
        if not re.fullmatch(r"[1-9][0-9]*", marker):
            return False, "Invalid citation format; use separate positive indices such as [1][2]."
        # Compare decimal strings first to handle arbitrarily long invalid indices safely.
        maximum = str(len(citations))
        if len(marker) > len(maximum) or (len(marker) == len(maximum) and marker > maximum):
            return False, "A citation index is outside the available source list."
    return True, "Citation format and source indices are valid. Claim accuracy was not checked."


def extractive_answer(question: str, hits: list[SearchHit], citations: list[Citation], sufficient: bool) -> str:
    if not hits:
        return "I could not find supporting passages in the indexed papers. Please ingest relevant papers or try a more specific query."
    selected = []
    seen = set()
    for index, hit in enumerate(hits):
        sentence = hit.chunk.text[:constants.EXTRACTIVE_PASSAGE_MAX_CHARS].strip()
        if sentence and sentence not in seen:
            seen.add(sentence)
            citation_index = next((i for i, c in enumerate(citations, 1)
                                   if c.paper_id == hit.chunk.paper_id and c.page == hit.chunk.page), 1)
            selected.append(f"{sentence} [{citation_index}]")
        if len(selected) >= constants.EXTRACTIVE_MAX_PASSAGES:
            break
    prefix = "The indexed evidence is limited, so this is a partial answer. " if not sufficient else "Based on the retrieved papers: "
    return prefix + " ".join(selected)


async def generate_answer(question: str, hits: list[SearchHit], citations: list[Citation], sufficient: bool, settings: Settings) -> str:
    context = "\n".join(
        f"[{i}] {c.title}, {('abstract' if c.source_type == 'abstract' else f'page {c.page}')}: {c.passage}"
        for i, c in enumerate(citations, 1))
    prompt = answer_prompt(question, context, sufficient)
    try:
        return await chat([{"role": "user", "content": prompt}], settings)
    except Exception as exc:
        log.warning("Ollama generation failed; using extractive fallback: %s", exc)
    return extractive_answer(question, hits, citations, sufficient)
