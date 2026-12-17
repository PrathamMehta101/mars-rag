"""Unit tests for Phase 9 & 10: citation formatting, validation, and evidence sufficiency."""

from src.citations.citation_formatter import format_citations
from src.citations.citation_validator import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    check_evidence_sufficiency,
    extract_cited_references,
    validate_citations,
)
from src.retrieval import RetrievedChunk


def test_format_citations_deduplicates_by_doc_and_page():
    chunks = [
        RetrievedChunk("c1", "text1", "NASA_001", "Rad Study", "rad.pdf", 5, 0.9),
        RetrievedChunk("c2", "text2", "NASA_001", "Rad Study", "rad.pdf", 5, 0.8),
        RetrievedChunk("c3", "text3", "NASA_002", "ECLSS", "eclss.pdf", 10, 0.7),
    ]
    citations = format_citations(chunks)
    assert len(citations) == 2
    assert citations[0]["formatted"] == "[Source: NASA_001, Page 5]"
    assert citations[1]["formatted"] == "[Source: NASA_002, Page 10]"


def test_validate_citations_detects_valid_and_fabricated_refs():
    chunks = [
        RetrievedChunk("c1", "text1", "NASA_001", "Rad Study", "rad.pdf", 5, 0.9),
    ]
    answer = (
        "Radiation is 1.8 mSv/day [Source: NASA_001, Page 5]. "
        "Also see [Source: NASA_999, Page 99]."
    )
    refs = extract_cited_references(answer)
    assert refs == [("NASA_001", 5), ("NASA_999", 99)]

    result = validate_citations(answer, chunks)
    assert result["valid_citations"] == [("NASA_001", 5)]
    assert result["invalid_citations"] == [("NASA_999", 99)]
    assert result["all_valid"] is False


def test_check_evidence_sufficiency_handles_empty_and_low_scores():
    ok_empty, msg_empty = check_evidence_sufficiency([], min_score=0.0)
    assert ok_empty is False
    assert msg_empty == INSUFFICIENT_EVIDENCE_MESSAGE

    low_chunks = [RetrievedChunk("c1", "unrelated", "NASA_001", "Doc", "f.pdf", 1, -5.0)]
    ok_low, msg_low = check_evidence_sufficiency(low_chunks, min_score=-2.0)
    assert ok_low is False
    assert msg_low == INSUFFICIENT_EVIDENCE_MESSAGE

    good_chunks = [RetrievedChunk("c1", "Mars radiation", "NASA_001", "Doc", "f.pdf", 1, 1.5)]
    ok_good, msg_good = check_evidence_sufficiency(good_chunks, min_score=-2.0)
    assert ok_good is True
    assert msg_good == ""
