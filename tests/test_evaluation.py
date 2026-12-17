"""Unit tests for Phase 11 & 12: evaluation dataset, citation accuracy, and retrieval benchmarks."""

from pathlib import Path

from src.evaluation.custom_metrics import (
    benchmark_retrieval_configs,
    compute_citation_accuracy,
)
from src.evaluation.evaluation_dataset import load_eval_dataset, save_eval_dataset
from src.retrieval import RetrievedChunk


def test_eval_dataset_save_and_load(tmp_path: Path):
    target = tmp_path / "eval_dataset.json"
    save_eval_dataset(output_path=target)
    loaded = load_eval_dataset(input_path=target)
    assert len(loaded) >= 5
    assert any(not item["expected_supported"] for item in loaded)


def test_compute_citation_accuracy():
    assert compute_citation_accuracy({"total_cited": 4, "valid_citations": [1, 2, 3], "all_valid": False}) == 0.75
    assert compute_citation_accuracy({"total_cited": 0, "valid_citations": [], "all_valid": True}) == 1.0


def test_benchmark_retrieval_configs_with_mocks():
    dummy_chunk = RetrievedChunk("c1", "Mars", "d1", "Title", "f.pdf", 1, 0.9)

    class _DummyRet:
        def retrieve(self, query, **kwargs):
            return [dummy_chunk]

    class _DummyReranker:
        def rerank(self, query, candidates, top_k=5):
            return candidates[:top_k]

    summary = benchmark_retrieval_configs(
        queries=["Why Mars?"],
        vector_retriever=_DummyRet(),
        bm25_retriever=_DummyRet(),
        hybrid_retriever=_DummyRet(),
        reranker=_DummyReranker(),
    )
    assert set(summary.keys()) == {"semantic_only", "bm25_only", "hybrid_rrf", "hybrid_reranked"}
    assert summary["hybrid_reranked"]["queries_evaluated"] == 1
