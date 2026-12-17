# Evaluation Report

## Methodology
- **Custom Metrics (`src/evaluation/custom_metrics.py`)**: Citation accuracy (fraction of cited `[Source: ID, Page N]` references matching retrieved chunk metadata) and end-to-end latency.
- **Ragas Metrics (`src/evaluation/ragas_evaluation.py`)**: Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

## How to Run
```powershell
# Retrieval latency benchmark only (no Groq API calls)
.venv\Scripts\python.exe scripts/run_evaluation.py

# Full evaluation including Ragas (requires GROQ_API_KEY in .env)
.venv\Scripts\python.exe scripts/run_evaluation.py --with-ragas
```

Results are saved to `data/evaluation/eval_results.json`.
