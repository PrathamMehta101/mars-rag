"""Custom citation accuracy and retrieval configuration benchmarking."""

import time
from typing import Any, Dict, List


def compute_citation_accuracy(validation_result: Dict) -> float:
    """Compute fraction of cited references that match retrieved chunk metadata."""
    total = validation_result.get("total_cited", 0)
    if total == 0:
        return 1.0 if validation_result.get("all_valid", True) else 0.0
    valid = len(validation_result.get("valid_citations", []))
    return round(valid / total, 4)


def benchmark_retrieval_configs(
    queries: List[str],
    vector_retriever: Any,
    bm25_retriever: Any,
    hybrid_retriever: Any,
    reranker: Any,
    top_k: int = 5,
) -> Dict:
    """Compare Semantic-only, BM25-only, Hybrid RRF, and Hybrid + Reranking on latency."""
    configs = {
        "semantic_only": lambda q: vector_retriever.retrieve(q, top_k=top_k),
        "bm25_only": lambda q: bm25_retriever.retrieve(q, top_k=top_k),
        "hybrid_rrf": lambda q: hybrid_retriever.retrieve(q, top_k=top_k, candidate_k=15),
        "hybrid_reranked": lambda q: reranker.rerank(
            q, hybrid_retriever.retrieve(q, top_k=10, candidate_k=15), top_k=top_k
        ),
    }

    summary: Dict[str, Dict] = {}
    for name, fn in configs.items():
        latencies: List[float] = []
        result_counts: List[int] = []
        for q in queries:
            t0 = time.perf_counter()
            res = fn(q)
            latencies.append(time.perf_counter() - t0)
            result_counts.append(len(res))

        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        avg_count = sum(result_counts) / len(result_counts) if result_counts else 0.0
        summary[name] = {
            "queries_evaluated": len(queries),
            "avg_latency_seconds": round(avg_latency, 4),
            "avg_results_returned": round(avg_count, 2),
        }

    return summary
