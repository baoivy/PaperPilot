from pathlib import Path

import fitz

from paperpilot.ingestion import parse_pdf


def test_extracts_page_provenance_and_text(tmp_path: Path, pdf_bytes):
    path = tmp_path / "paper.pdf"
    path.write_bytes(pdf_bytes)
    paper, chunks = parse_pdf(path)
    assert paper.title != ""
    assert chunks
    assert all(chunk.page == 1 for chunk in chunks)
    assert all(chunk.paper_id == paper.paper_id for chunk in chunks)
    assert "recall" in " ".join(c.text for c in chunks).lower()


def test_rejects_scanned_or_empty_pdf(tmp_path: Path):
    doc = fitz.open()
    doc.new_page()
    path = tmp_path / "empty.pdf"
    doc.save(path)
    doc.close()
    try:
        parse_pdf(path)
        assert False, "expected no-text PDF to be rejected"
    except ValueError as exc:
        assert "No extractable text" in str(exc)
