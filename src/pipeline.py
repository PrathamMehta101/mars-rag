"""End-to-end RAG pipeline wiring retrieval, reranking, evidence check, generation, and citations."""

import time
from typing import Dict, List

from src.chunking.document_chunker import load_chunks
from src.citations.citation_formatter import format_citations
from src.citations.citation_validator import (
    check_evidence_sufficiency,
    validate_citations,
)
from src.embeddings.embedder import load_vectorstore
from src.generation.answer_generator import AnswerGenerator
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever


class MarsRAGPipeline:
    """Complete RAG pipeline for the Mars Mission Research Assistant."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        generator: AnswerGenerator,
        min_evidence_score: float = -2.0,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.generator = generator
        self.min_evidence_score = min_evidence_score

    @classmethod
    def from_disk(cls, min_evidence_score: float = -2.0) -> "MarsRAGPipeline":
        """Load persisted chunks and ChromaDB index from disk."""
        chunks = load_chunks()
        vectorstore = load_vectorstore()
        vector_ret = VectorRetriever(vectorstore)
        bm25_ret = BM25Retriever(chunks)
        hybrid_ret = HybridRetriever(vector_ret, bm25_ret)
        reranker = CrossEncoderReranker()
        generator = AnswerGenerator()
        return cls(
            hybrid_retriever=hybrid_ret,
            reranker=reranker,
            generator=generator,
            min_evidence_score=min_evidence_score,
        )

    def ask(
        self,
        query: str,
        candidate_k: int = 15,
        hybrid_k: int = 10,
        rerank_k: int = 5,
    ) -> Dict:
        """Run the full RAG pipeline for a user question."""
        t0 = time.perf_counter()

        hybrid_candidates = self.hybrid_retriever.retrieve(
            query, top_k=hybrid_k, candidate_k=candidate_k
        )
        reranked = self.reranker.rerank(query, hybrid_candidates, top_k=rerank_k)

        sufficient, insufficient_msg = check_evidence_sufficiency(
            reranked, min_score=self.min_evidence_score
        )
        if not sufficient:
            latency = time.perf_counter() - t0
            return {
                "answer": insufficient_msg,
                "citations": [],
                "citation_validation": {"total_cited": 0, "valid_citations": [], "invalid_citations": [], "all_valid": True},
                "retrieved_chunks": reranked,
                "sufficient_evidence": False,
                "latency_seconds": round(latency, 3),
            }

        gen_result = self.generator.generate(query, reranked)
        answer_text = gen_result["answer"]
        used_chunks = gen_result["used_chunks"]

        citations = format_citations(used_chunks)
        validation = validate_citations(answer_text, used_chunks)
        latency = time.perf_counter() - t0

        return {
            "answer": answer_text,
            "citations": citations,
            "citation_validation": validation,
            "retrieved_chunks": used_chunks,
            "sufficient_evidence": True,
            "latency_seconds": round(latency, 3),
        }
