"""Groq LLM client wrapper using LangChain ChatGroq."""

from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, GROQ_MODEL


def get_groq_llm(
    model_name: str = GROQ_MODEL,
    api_key: str = GROQ_API_KEY,
    temperature: float = 0.1,
) -> ChatGroq:
    """Initialize a ChatGroq LLM instance with a low temperature for factual answers."""
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or hosting secrets."
        )
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
    )
