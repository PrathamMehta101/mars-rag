"""Grounded answer generator using Groq LLM."""

from typing import Any, Dict, List

from src.config import GROQ_MODEL
from src.generation.groq_client import get_groq_llm
from src.generation.prompts import build_context, build_messages
from src.retrieval import RetrievedChunk


class AnswerGenerator:
    """Generates grounded answers from reranked NASA research chunks."""

    def __init__(self, llm: Any = None, model_name: str = GROQ_MODEL) -> None:
        self.model_name = model_name
        self.llm = llm

    def _get_llm(self) -> Any:
        if self.llm is None:
            self.llm = get_groq_llm(model_name=self.model_name)
        return self.llm

    def generate(self, query: str, chunks: List[RetrievedChunk]) -> Dict:
        """Construct context from chunks and generate a grounded answer."""
        context, used_chunks = build_context(chunks)
        messages = build_messages(query, context)
        response = self._get_llm().invoke(messages)
        answer_text = getattr(response, "content", str(response))

        return {
            "answer": answer_text,
            "context": context,
            "used_chunks": used_chunks,
            "model": self.model_name,
        }
