# System Architecture

The **Mars Mission Research Assistant** implements a modular Retrieval-Augmented Generation (RAG) pipeline:

1. **Ingestion & OCR (`src/ingestion/`)**: PyMuPDF extracts native text page-by-page; pages with `< 50` non-whitespace characters fall back to Tesseract OCR. Metadata (`document_id`, `source_file`, `document_title`, `page_number`, `extraction_method`) is preserved.
2. **Chunking & Indexing (`src/chunking/`, `src/embeddings/`)**: LangChain's `RecursiveCharacterTextSplitter` splits pages into ~500-token chunks with ~100-token overlap. Chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in persistent ChromaDB with stable `chunk_id`s.
3. **Hybrid Retrieval + RRF (`src/retrieval/`)**: Semantic search (ChromaDB) and keyword search (`BM25Okapi`) are fused via Reciprocal Rank Fusion (`k=60`).
4. **Cross-Encoder Reranking (`src/retrieval/reranker.py`)**: `cross-encoder/ms-marco-MiniLM-L-6-v2` scores `(query, chunk)` pairs and selects the top passages.
5. **Evidence Sufficiency & Grounded Generation (`src/citations/`, `src/generation/`)**: If the top reranker score is below threshold, the system returns an insufficient-evidence message. Otherwise, Groq (`ChatGroq`) generates a grounded answer, and citations are validated against retrieved chunk metadata.
6. **Interface (`app/streamlit_app.py`)**: Lightweight Streamlit chat UI displaying answers, citations, and expandable source passages.
