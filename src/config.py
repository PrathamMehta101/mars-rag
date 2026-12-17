"""Centralized configuration for the Mars Mission Research Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory (c:\naukri\marsrag or wherever the repo lives)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_rel: str) -> Path:
    """Resolve a path from an environment variable relative to PROJECT_ROOT."""
    raw_val = os.getenv(env_var, default_rel).strip()
    path = Path(raw_val)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


# Data & storage directories
RAW_PDF_DIR: Path = _resolve_path("RAW_PDF_DIR", "data")
PROCESSED_DATA_DIR: Path = _resolve_path("PROCESSED_DATA_DIR", "data/processed")
EVALUATION_DATA_DIR: Path = _resolve_path("EVALUATION_DATA_DIR", "data/evaluation")
VECTORSTORE_DIR: Path = _resolve_path("VECTORSTORE_DIR", "vectorstore")

# OCR
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "").strip()

# Groq LLM
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()

# Models & retrieval parameters
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
).strip()
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
