"""Citation validation and evidence sufficiency checking."""

import re
from typing import Dict, List, Tuple

from src.retrieval import RetrievedChunk

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The available NASA research documents do not contain sufficient "
    "information to reliably answer this question."
)

_CITATION_PATTERN = re.compile(
    r"\[Source:\s*([A-Za-z0-9_\-]+)\s*,\s*Page\s*(\d+)\s*\]",
    re.IGNORECASE,
)


def extract_cited_references(answer_text: str) -> List[Tuple[str, int]]:
    """Extract (document_id, page_number) pairs from [Source: ID, Page N] citations."""
    matches = _CITATION_PATTERN.findall(answer_text or "")
    return [(doc_id.strip(), int(page_str)) for doc_id, page_str in matches]


def validate_citations(
    answer_text: str,
    retrieved_chunks: List[RetrievedChunk],
) -> Dict:
    """Validate that every citation in answer_text matches a retrieved chunk's metadata."""
    valid_sources = {
        (c.document_id, int(c.page_number)) for c in retrieved_chunks
    }
    cited = extract_cited_references(answer_text)

    valid_citations: List[Tuple[str, int]] = []
    invalid_citations: List[Tuple[str, int]] = []

    for ref in cited:
        if ref in valid_sources:
            valid_citations.append(ref)
        else:
            invalid_citations.append(ref)

    return {
        "total_cited": len(cited),
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "all_valid": len(invalid_citations) == 0,
    }


def check_evidence_sufficiency(
    reranked_chunks: List[RetrievedChunk],
    min_score: float = -2.0,
) -> Tuple[bool, str]:
    """Check whether reranked chunks provide sufficient evidence to answer."""
    if not reranked_chunks:
        return False, INSUFFICIENT_EVIDENCE_MESSAGE

    top_score = max(c.score for c in reranked_chunks)
    if top_score < min_score:
        return False, INSUFFICIENT_EVIDENCE_MESSAGE

    return True, ""
