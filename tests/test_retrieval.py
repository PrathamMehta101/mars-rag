"""Unit tests for Phase 5 & 6: semantic retrieval, BM25 retrieval, and RRF hybrid fusion."""

from pathlib import Path
from typing import List
from langchain_core.embeddings import Embeddings

from src.embeddings.embedder import build_vectorstore
from src.retrieval import RetrievedChunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_retriever import VectorRetriever


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        t = text.lower()
        return [
            1.0 if "radiation" in t else 0.0,
            1.0 if "eclss" in t or "life" in t else 0.0,
            1.0 if "landing" in t or "edl" in t else 0.0,
        ]


SAMPLE_CHUNKS = [
    {
        "chunk_id": "NASA_001_p1_c1",
        "text": "Galactic cosmic radiation and solar particle events are major Mars transit risks.",
        "document_id": "NASA_001",
        "source_file": "rad.pdf",
        "document_title": "Radiation Study",
        "page_number": 1,
        "section": "",
        "extraction_method": "native_pdf",
    },
    {
        "chunk_id": "NASA_002_p4_c1",
        "text": "ECLSS life support systems recycle water and oxygen for crewed Mars missions.",
        "document_id": "NASA_002",
        "source_file": "eclss.pdf",
        "document_title": "ECLSS Report",
        "page_number": 4,
        "section": "",
        "extraction_method": "native_pdf",
    },
    {
        "chunk_id": "NASA_003_p7_c1",
        "text": "Entry, descent, and landing (EDL) of heavy payloads on Mars is challenging.",
        "document_id": "NASA_003",
        "source_file": "edl.pdf",
        "document_title": "EDL Panel",
        "page_number": 7,
        "section": "",
        "extraction_method": "native_pdf",
    },
]


def test_bm25_retriever_ranks_keyword_match_first():
    retriever = BM25Retriever(SAMPLE_CHUNKS)
    results = retriever.retrieve("ECLSS water oxygen", top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "NASA_002_p4_c1"
    assert results[0].page_number == 4


def test_vector_and_hybrid_retriever_with_rrf(tmp_path: Path):
    vs = build_vectorstore(
        SAMPLE_CHUNKS,
        embedding_function=_FakeEmbeddings(),
        persist_dir=tmp_path / "chroma",
    )
    vec_ret = VectorRetriever(vs)
    bm25_ret = BM25Retriever(SAMPLE_CHUNKS)
    hybrid = HybridRetriever(vec_ret, bm25_ret, rrf_k=60)

    results = hybrid.retrieve("radiation risks", top_k=3, candidate_k=3)
    assert len(results) == 3
    assert results[0].chunk_id == "NASA_001_p1_c1"
    assert results[0].document_title == "Radiation Study"


def test_reciprocal_rank_fusion_deduplicates_and_combines_scores():
    c1 = RetrievedChunk("c1", "text1", "d1", "t1", "f1.pdf", 1, 0.9)
    c2 = RetrievedChunk("c2", "text2", "d2", "t2", "f2.pdf", 2, 0.8)
    c3 = RetrievedChunk("c3", "text3", "d3", "t3", "f3.pdf", 3, 0.7)

    # c2 appears in both lists, so it should get the highest combined RRF score
    fused = reciprocal_rank_fusion([[c1, c2], [c2, c3]], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]


def test_cross_encoder_reranker_sorts_and_preserves_metadata():
    from src.retrieval.reranker import CrossEncoderReranker

    class _FakeCrossEncoder:
        def predict(self, pairs):
            # Score higher if "radiation" is in the passage
            return [0.95 if "radiation" in text.lower() else 0.1 for _, text in pairs]

    candidates = [
        RetrievedChunk("c1", "ECLSS water recycling", "d1", "ECLSS", "eclss.pdf", 4, 0.5),
        RetrievedChunk("c2", "Mars radiation shielding", "d2", "Rad Study", "rad.pdf", 12, 0.4),
    ]
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    reranked = reranker.rerank("radiation risks", candidates, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].page_number == 12
    assert reranked[0].document_title == "Rad Study"
    assert reranked[0].score == 0.95
