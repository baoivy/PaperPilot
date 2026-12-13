from paperpilot.answering import citations_from_hits, extractive_answer, verify_answer
from paperpilot.models import Chunk, Citation, SearchHit


def test_citations_keep_title_page_and_passage():
    chunk = Chunk(chunk_id="c", paper_id="p", title="Paper A", page=7, text="Evidence passage")
    citations = citations_from_hits([SearchHit(chunk=chunk, score=1)])
    assert citations[0].title == "Paper A" and citations[0].page == 7
    assert citations[0].passage == "Evidence passage"


def test_insufficient_evidence_is_explicit():
    answer = extractive_answer("unknown?", [], [], False)
    assert "could not find" in answer.lower()
    ok, message = verify_answer(answer, [])
    assert not ok and "No supporting" in message


def test_verifier_flags_unsupported_claim():
    citation = Citation(paper_id="p", title="A", page=1, passage="The method was evaluated using recall at ten.")
    assert verify_answer("The method used recall at ten [1].", [citation])[0]
    assert not verify_answer("The treatment cured every patient [1].", [citation])[0]
