# Mars Mission Research Assistant

A Retrieval-Augmented Generation (RAG) assistant for answering technical and scientific questions about human Mars exploration, grounded in 12 publicly available NASA Mars research PDFs.

## Features (Planned)
- **PDF Ingestion & OCR**: Native text extraction via PyMuPDF with Tesseract OCR fallback for scanned pages, preserving document metadata and page numbers.
- **Hybrid Retrieval**: Semantic search (ChromaDB + `all-MiniLM-L6-v2`) combined with BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking**: Reranking of hybrid candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Grounded Generation & Citations**: Groq-powered answer generation via LangChain with strict citation validation and unsupported-question handling.
- **Evaluation**: Ragas evaluation and custom citation/latency benchmarking.
- **Interface**: Lightweight Streamlit web application.

## Setup

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `GROQ_API_KEY` and any local path overrides (such as `RAW_PDF_DIR`).
