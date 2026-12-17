# Mars Mission Research Assistant

A Retrieval-Augmented Generation (RAG) assistant for answering technical and scientific questions about human Mars exploration, grounded in 12 publicly available NASA Mars research PDFs.

## Problem Statement
Technical NASA reports on Mars exploration span hundreds of pages, including scanned documents, dense tables, and specialized terminology (e.g., EDL, ECLSS, GCR, Mars-GRAM). Standard keyword search misses semantic context, while pure semantic search can miss exact technical acronyms. This project combines hybrid retrieval, cross-encoder reranking, and grounded LLM generation with strict citation verification at **₹0 cost**.

## Features
- **PDF Ingestion & OCR Fallback**: Native text extraction via PyMuPDF with automatic Tesseract OCR fallback for scanned pages, preserving document IDs and original page numbers.
- **Hybrid Search + RRF**: Combines ChromaDB semantic search (`all-MiniLM-L6-v2`) and `BM25Okapi` keyword search using Reciprocal Rank Fusion (`k=60`).
- **Cross-Encoder Reranking**: Reranks hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Grounded Generation & Citation Validation**: Uses Groq (`ChatGroq`) with a strict grounded prompt, evidence-sufficiency threshold, and programmatic citation validation (`[Source: NASA_REPORT_XXX, Page N]`).
- **Evaluation**: Ragas metrics + custom citation accuracy and retrieval latency benchmarks.
- **Streamlit UI**: Clean chat interface with example questions and expandable source passages.

## System Architecture
```text
NASA PDFs (12) -> PyMuPDF + Tesseract OCR -> Text Cleaning -> Chunking (~500 tokens)
    |
    +--> ChromaDB (all-MiniLM-L6-v2) --+
    |                                   +--> RRF (k=60) -> CrossEncoder Reranker -> Evidence Check -> Groq LLM -> Citation Validator -> Answer + Citations
    +--> BM25Okapi --------------------+
```
See [docs/architecture.md](docs/architecture.md) for details.

## Technology Stack
- **Language**: Python 3.12
- **RAG Framework**: LangChain
- **PDF & OCR**: PyMuPDF, Tesseract OCR (`pytesseract`), Pillow
- **Embeddings & Reranking**: Hugging Face `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Vector DB & Keyword Search**: ChromaDB, `rank-bm25`
- **LLM**: Groq API (`langchain-groq`)
- **Evaluation**: Ragas, custom metrics
- **UI & Testing**: Streamlit, Pytest

## Setup & Usage

1. **Create virtual environment & install dependencies**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure environment variables**:
   ```powershell
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` in `.env` (and `TESSERACT_CMD` if Tesseract is not on `PATH`).
3. **Process PDFs & build the index**:
   ```powershell
   .venv\Scripts\python.exe scripts/build_index.py
   ```
4. **Run the Streamlit app**:
   ```powershell
   .venv\Scripts\streamlit.exe run app/streamlit_app.py
   ```
5. **Run tests**:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   ```
6. **Run evaluation**:
   ```powershell
   .venv\Scripts\python.exe scripts/run_evaluation.py
   ```

## Limitations
- Cross-encoder reranking and local embeddings run on CPU, which adds ~1–2s latency per query on free-tier hardware.
- Groq free-tier rate limits apply when running full Ragas evaluations.
