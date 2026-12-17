"""End-to-end test for MarsRAGPipeline (Hybrid -> RRF -> Rerank -> Evidence -> LLM -> Citations)."""

from pathlib import Path
from types import SimpleNamespace
from typing import List
from langchain_core.embeddings import Embeddings

from src.citations.citation_validator import INSUFFICIENT_EVIDENCE_MESSAGE
from src.embeddings.embedder import build_vectorstore
from src.generation.answer_generator import AnswerGenerator
from src.pipeline import MarsRAGPipeline
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return [1.0 if "radiation" in text.lower() else 0.0, 0.5]


class _FakeCrossEncoder:
    def predict(self, pairs):
        return [2.5 if "radiation" in query.lower() and "radiation" in text.lower() else -5.0 for query, text in pairs]


class _FakeLLM:
    def invoke(self, messages):
        return SimpleNamespace(
            content="Astronauts face galactic cosmic radiation [Source: NASA_001, Page 5]."
        )


def test_e2e_pipeline_supported_and_unsupported(tmp_path: Path):
    chunks = [
        {
            "chunk_id": "NASA_001_p5_c1",
            "text": "Galactic cosmic radiation is a primary risk for crewed Mars transit.",
            "document_id": "NASA_001",
            "source_file": "rad.pdf",
            "document_title": "Radiation Report",
            "page_number": 5,
            "section": "",
            "extraction_method": "native_pdf",
        }
    ]
    vs = build_vectorstore(chunks, embedding_function=_FakeEmbeddings(), persist_dir=tmp_path / "chroma")
    hybrid = HybridRetriever(VectorRetriever(vs), BM25Retriever(chunks), rrf_k=60)
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    generator = AnswerGenerator(llm=_FakeLLM(), model_name="llama-3.1-8b-instant")

    pipeline = MarsRAGPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        generator=generator,
        min_evidence_score=0.0,
    )

    # Supported question
    res_ok = pipeline.ask("What are the radiation risks?", candidate_k=1, hybrid_k=1, rerank_k=1)
    assert res_ok["sufficient_evidence"] is True
    assert "[Source: NASA_001, Page 5]" in res_ok["answer"]
    assert res_ok["citation_validation"]["all_valid"] is True
    assert len(res_ok["citations"]) == 1

    # Unsupported question (below min_evidence_score)
    res_un = pipeline.ask("Who won the World Cup?", candidate_k=1, hybrid_k=1, rerank_k=1)
    assert res_un["sufficient_evidence"] is False
    assert res_un["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert res_un["citations"] == []
