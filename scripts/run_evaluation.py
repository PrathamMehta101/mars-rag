"""CLI script to run retrieval benchmarking and optional Ragas evaluation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EVALUATION_DATA_DIR
from src.evaluation.custom_metrics import (
    benchmark_retrieval_configs,
    compute_citation_accuracy,
)
from src.evaluation.evaluation_dataset import load_eval_dataset, save_eval_dataset
from src.pipeline import MarsRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mars RAG evaluation.")
    parser.add_argument(
        "--with-ragas",
        action="store_true",
        help="Also run Ragas LLM-based evaluation (uses Groq API).",
    )
    args = parser.parse_args()

    save_eval_dataset()
    dataset = load_eval_dataset()
    pipeline = MarsRAGPipeline.from_disk()

    supported_queries = [d["question"] for d in dataset if d.get("expected_supported", True)]
    retrieval_benchmark = benchmark_retrieval_configs(
        queries=supported_queries,
        vector_retriever=pipeline.hybrid_retriever.vector_retriever,
        bm25_retriever=pipeline.hybrid_retriever.bm25_retriever,
        hybrid_retriever=pipeline.hybrid_retriever,
        reranker=pipeline.reranker,
    )

    output = {
        "retrieval_benchmark": retrieval_benchmark,
        "dataset_size": len(dataset),
    }

    if args.with_ragas:
        from src.embeddings.embedder import get_embedding_model
        from src.evaluation.ragas_evaluation import run_ragas_eval
        from src.generation.groq_client import get_groq_llm

        ragas_samples = []
        citation_scores = []
        for item in dataset:
            if not item.get("expected_supported", True):
                continue
            res = pipeline.ask(item["question"])
            citation_scores.append(compute_citation_accuracy(res["citation_validation"]))
            ragas_samples.append(
                {
                    "question": item["question"],
                    "answer": res["answer"],
                    "contexts": [c.text for c in res["retrieved_chunks"]],
                    "ground_truth": item["reference_answer"],
                }
            )

        output["avg_citation_accuracy"] = round(
            sum(citation_scores) / len(citation_scores), 4
        ) if citation_scores else 0.0
        output["ragas"] = run_ragas_eval(
            ragas_samples,
            llm=get_groq_llm(),
            embeddings=get_embedding_model(),
        )

    out_path = EVALUATION_DATA_DIR / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
