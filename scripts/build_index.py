"""CLI script to chunk extracted pages and build/rebuild the ChromaDB index."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.document_chunker import chunk_pages, save_chunks
from src.config import PROCESSED_DATA_DIR
from src.embeddings.embedder import build_vectorstore
from src.ingestion.ingestion_pipeline import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk documents and build ChromaDB index.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing vectorstore and rebuild from scratch.",
    )
    args = parser.parse_args()

    pages_path = PROCESSED_DATA_DIR / "extracted_pages.json"
    if not pages_path.exists():
        print("extracted_pages.json not found. Running PDF ingestion first...")
        run_ingestion()

    pages = json.loads(pages_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(pages)} extracted pages.")

    chunks = chunk_pages(pages)
    chunks_path = save_chunks(chunks)
    print(f"Created {len(chunks)} chunks -> saved to {chunks_path}")

    vectorstore = build_vectorstore(chunks, rebuild=args.rebuild)
    count = vectorstore._collection.count()
    print(f"ChromaDB index ready with {count} documents.")


if __name__ == "__main__":
    main()
