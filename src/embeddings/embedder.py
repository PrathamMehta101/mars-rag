"""Hugging Face embeddings and persistent ChromaDB vectorstore management."""

import shutil
from pathlib import Path
from typing import Any, Dict, List
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL, VECTORSTORE_DIR

COLLECTION_NAME = "mars_mission_docs"


def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Initialize the local Hugging Face Sentence Transformers embedding model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def chunks_to_documents(chunks: List[Dict]) -> List[Document]:
    """Convert chunk dictionaries to LangChain Document objects with metadata."""
    docs: List[Document] = []
    for chunk in chunks:
        metadata = {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "source_file": chunk["source_file"],
            "document_title": chunk["document_title"],
            "page_number": int(chunk["page_number"]),
            "section": chunk.get("section", ""),
            "extraction_method": chunk.get("extraction_method", ""),
        }
        docs.append(Document(page_content=chunk["text"], metadata=metadata))
    return docs


def build_vectorstore(
    chunks: List[Dict],
    embedding_function: Any = None,
    persist_dir: Path = VECTORSTORE_DIR,
    rebuild: bool = False,
) -> Chroma:
    """Build or update a persistent ChromaDB vectorstore using stable chunk IDs."""
    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)

    persist_dir.mkdir(parents=True, exist_ok=True)
    embedder = embedding_function or get_embedding_model()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=str(persist_dir),
    )

    docs = chunks_to_documents(chunks)
    ids = [chunk["chunk_id"] for chunk in chunks]

    # Add in batches to avoid SQLite/Chroma batch size limits
    batch_size = 500
    for i in range(0, len(docs), batch_size):
        vectorstore.add_documents(
            documents=docs[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    return vectorstore


def load_vectorstore(
    embedding_function: Any = None,
    persist_dir: Path = VECTORSTORE_DIR,
) -> Chroma:
    """Load an existing persistent ChromaDB vectorstore without reprocessing PDFs."""
    embedder = embedding_function or get_embedding_model()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=str(persist_dir),
    )
