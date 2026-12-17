# Retrieval Experiments

`scripts/run_evaluation.py` benchmarks four retrieval configurations on the same evaluation dataset:
1. **Semantic Only** (`VectorRetriever` with ChromaDB + `all-MiniLM-L6-v2`)
2. **BM25 Only** (`BM25Retriever` with `BM25Okapi`)
3. **Hybrid RRF** (`HybridRetriever` combining Semantic + BM25 with `k=60`)
4. **Hybrid + Reranking** (`HybridRetriever` followed by `CrossEncoderReranker` `ms-marco-MiniLM-L-6-v2`)

Run `.venv\Scripts\python.exe scripts/run_evaluation.py` after building the index to generate reproducible latency and result-count comparisons in `data/evaluation/eval_results.json`.
