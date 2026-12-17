"""BM25 keyword retriever over processed document chunks."""

import re
from typing import Dict, List
from rank_bm25 import BM25Okapi

from src.retrieval import RetrievedChunk


def _tokenize(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Retrieves relevant chunks using BM25 keyword matching."""

    def __init__(self, chunks: List[Dict]) -> None:
        self.chunks = chunks
        tokenized_corpus = [_tokenize(c.get("text", "")) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if chunks else None

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedChunk]:
        """Return top_k chunks ranked by BM25 score."""
        if not self.bm25 or not self.chunks:
            return []

        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        retrieved: List[RetrievedChunk] = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk.get("chunk_id", ""),
                    text=chunk.get("text", ""),
                    document_id=chunk.get("document_id", ""),
                    document_title=chunk.get("document_title", ""),
                    source_file=chunk.get("source_file", ""),
                    page_number=int(chunk.get("page_number", 0)),
                    score=float(scores[idx]),
                    metadata={
                        "chunk_id": chunk.get("chunk_id", ""),
                        "document_id": chunk.get("document_id", ""),
                        "document_title": chunk.get("document_title", ""),
                        "source_file": chunk.get("source_file", ""),
                        "page_number": int(chunk.get("page_number", 0)),
                        "section": chunk.get("section", ""),
                        "extraction_method": chunk.get("extraction_method", ""),
                    },
                )
            )
        return retrieved
