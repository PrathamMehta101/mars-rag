"""Semantic vector retriever backed by ChromaDB."""

from typing import List
from langchain_chroma import Chroma

from src.retrieval import RetrievedChunk


class VectorRetriever:
    """Retrieves relevant chunks from ChromaDB using semantic similarity."""

    def __init__(self, vectorstore: Chroma) -> None:
        self.vectorstore = vectorstore

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedChunk]:
        """Return top_k semantically similar chunks."""
        results = self.vectorstore.similarity_search_with_score(query, k=top_k)
        retrieved: List[RetrievedChunk] = []

        for doc, distance in results:
            meta = dict(doc.metadata or {})
            # Chroma returns distance (lower is closer); convert to a similarity-like score
            similarity_score = 1.0 / (1.0 + float(distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=meta.get("chunk_id", ""),
                    text=doc.page_content,
                    document_id=meta.get("document_id", ""),
                    document_title=meta.get("document_title", ""),
                    source_file=meta.get("source_file", ""),
                    page_number=int(meta.get("page_number", 0)),
                    score=similarity_score,
                    metadata=meta,
                )
            )
        return retrieved
