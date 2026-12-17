"""Ragas evaluation runner for groundedness, relevancy, and context quality."""

from datetime import datetime, timezone
from typing import Any, Dict, List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.config import EMBEDDING_MODEL, GROQ_MODEL


def run_ragas_eval(
    samples: List[Dict],
    llm: Any = None,
    embeddings: Any = None,
) -> Dict:
    """Run Ragas evaluation on a list of {question, answer, contexts, ground_truth} dicts."""
    dataset = Dataset.from_list(samples)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    kwargs: Dict[str, Any] = {"metrics": metrics}
    if llm is not None:
        kwargs["llm"] = llm
    if embeddings is not None:
        kwargs["embeddings"] = embeddings

    result = evaluate(dataset, **kwargs)
    scores = result.to_pandas().mean(numeric_only=True).to_dict()

    return {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(samples),
        "model_used": GROQ_MODEL,
        "embedding_model_used": EMBEDDING_MODEL,
        "scores": {k: round(float(v), 4) for k, v in scores.items()},
    }
