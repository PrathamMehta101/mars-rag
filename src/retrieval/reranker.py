"""Cross-encoder reranker for hybrid retrieval candidates."""

from typing import Any, List
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL
from src.retrieval import RetrievedChunk


class CrossEncoderReranker:
    """Reranks retrieved chunks using a Sentence Transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.model = model or CrossEncoder(model_name, device="cpu")

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Score candidates against the query and return the top_k most relevant."""
        if not candidates:
            return []

        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)

        scored = []
        for candidate, score in zip(candidates, scores):
            scored.append(
                RetrievedChunk(
                    chunk_id=candidate.chunk_id,
                    text=candidate.text,
                    document_id=candidate.document_id,
                    document_title=candidate.document_title,
                    source_file=candidate.source_file,
                    page_number=candidate.page_number,
                    score=float(score),
                    metadata=candidate.metadata,
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
