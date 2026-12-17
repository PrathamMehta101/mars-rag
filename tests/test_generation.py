"""Unit tests for Phase 8: context construction and grounded answer generation."""

from types import SimpleNamespace

from src.generation.answer_generator import AnswerGenerator
from src.generation.prompts import build_context
from src.retrieval import RetrievedChunk


def test_build_context_deduplicates_and_includes_metadata():
    c1 = RetrievedChunk("c1", "Radiation dose is 1.8 mSv/day.", "NASA_001", "Rad Study", "rad.pdf", 5, 0.9)
    c1_dup = RetrievedChunk("c1", "Radiation dose is 1.8 mSv/day.", "NASA_001", "Rad Study", "rad.pdf", 5, 0.8)
    c2 = RetrievedChunk("c2", "ECLSS recycles 98% of water.", "NASA_002", "ECLSS", "eclss.pdf", 10, 0.7)

    context, used = build_context([c1, c1_dup, c2])
    assert len(used) == 2
    assert "[Source: NASA_001, Page 5" in context
    assert "[Source: NASA_002, Page 10" in context
    assert context.count("Radiation dose is 1.8 mSv/day.") == 1


def test_answer_generator_with_mock_llm():
    class _FakeLLM:
        def invoke(self, messages):
            assert len(messages) == 2
            return SimpleNamespace(content="Mars transit radiation is ~1.8 mSv/day [Source: NASA_001, Page 5].")

    chunks = [
        RetrievedChunk("c1", "Radiation dose is 1.8 mSv/day.", "NASA_001", "Rad Study", "rad.pdf", 5, 0.9)
    ]
    generator = AnswerGenerator(llm=_FakeLLM(), model_name="llama-3.1-8b-instant")
    result = generator.generate("What is the radiation dose?", chunks)

    assert "1.8 mSv/day" in result["answer"]
    assert "[Source: NASA_001, Page 5]" in result["answer"]
    assert len(result["used_chunks"]) == 1
    assert result["model"] == "llama-3.1-8b-instant"
