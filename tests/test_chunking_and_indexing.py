"""Unit tests for Phase 3 & 4: chunking, metadata preservation, and ChromaDB indexing."""

from pathlib import Path
from typing import List
from langchain_core.embeddings import Embeddings

from src.chunking.document_chunker import chunk_pages, save_chunks, load_chunks
from src.embeddings.embedder import build_vectorstore, load_vectorstore


class _FakeEmbeddings(Embeddings):
    """Deterministic lightweight embeddings for fast unit testing."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        length = float(len(text) % 100) / 100.0
        has_mars = 1.0 if "mars" in text.lower() else 0.0
        has_rad = 1.0 if "radiation" in text.lower() else 0.0
        return [length, has_mars, has_rad, 0.5]


def test_chunk_pages_preserves_metadata_and_stable_ids(tmp_path: Path):
    pages = [
        {
            "document_id": "NASA_REPORT_001",
            "source_file": "report.pdf",
            "document_title": "Mars Radiation Study",
            "page_number": 12,
            "section": "Radiation",
            "extraction_method": "native_pdf",
            "text": "Solar particle events pose radiation risks to Mars crews. " * 25,
        }
    ]
    chunks = chunk_pages(pages, chunk_size_tokens=100, chunk_overlap_tokens=20)
    assert len(chunks) >= 2
    assert chunks[0]["chunk_id"] == "NASA_REPORT_001_p12_c1"
    assert chunks[0]["page_number"] == 12
    assert chunks[0]["document_title"] == "Mars Radiation Study"

    saved = save_chunks(chunks, tmp_path / "chunks.json")
    loaded = load_chunks(saved)
    assert loaded == chunks


def test_build_and_load_vectorstore_prevents_duplicates(tmp_path: Path):
    chunks = [
        {
            "chunk_id": "NASA_001_p1_c1",
            "text": "Mars atmosphere is thin and mostly carbon dioxide.",
            "document_id": "NASA_001",
            "source_file": "mars.pdf",
            "document_title": "Mars Overview",
            "page_number": 1,
            "section": "",
            "extraction_method": "native_pdf",
        },
        {
            "chunk_id": "NASA_001_p2_c1",
            "text": "Radiation shielding is critical for deep space transit.",
            "document_id": "NASA_001",
            "source_file": "mars.pdf",
            "document_title": "Mars Overview",
            "page_number": 2,
            "section": "",
            "extraction_method": "native_pdf",
        },
    ]
    fake_emb = _FakeEmbeddings()
    vs_dir = tmp_path / "chroma"

    vs1 = build_vectorstore(chunks, embedding_function=fake_emb, persist_dir=vs_dir)
    assert vs1._collection.count() == 2

    # Re-indexing with same stable IDs should not create duplicates
    vs2 = build_vectorstore(chunks, embedding_function=fake_emb, persist_dir=vs_dir)
    assert vs2._collection.count() == 2

    vs_loaded = load_vectorstore(embedding_function=fake_emb, persist_dir=vs_dir)
    results = vs_loaded.similarity_search("radiation", k=1)
    assert len(results) == 1
    assert results[0].metadata["page_number"] in (1, 2)
