"""Streamlit web interface for the Mars Mission Research Assistant."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import MarsRAGPipeline

EXAMPLE_QUESTIONS = [
    "Why is sending humans to Mars so difficult?",
    "What are the major radiation risks for astronauts travelling to Mars?",
    "What life-support systems are required for a crewed Mars mission?",
    "What are the major challenges associated with landing heavy spacecraft on Mars?",
    "What are the main differences between robotic and human Mars missions?",
]

st.set_page_config(
    page_title="Mars Mission Research Assistant",
    page_icon="🚀",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading NASA Mars knowledge base and models...")
def load_pipeline() -> MarsRAGPipeline:
    return MarsRAGPipeline.from_disk()


def render_citations_and_sources(result: dict) -> None:
    """Display formatted citations and expandable source passages."""
    citations = result.get("citations", [])
    chunks = result.get("retrieved_chunks", [])

    if citations:
        st.markdown("**Sources Cited:**")
        for cit in citations:
            st.markdown(
                f"- `{cit['formatted']}` — *{cit['document_title']}* (`{cit['source_file']}`)"
            )

    if chunks:
        with st.expander("View Retrieved NASA Passages"):
            for i, chunk in enumerate(chunks, start=1):
                st.markdown(
                    f"**{i}. {chunk.document_title}** (`{chunk.document_id}`, Page {chunk.page_number})"
                )
                st.caption(chunk.text[:600] + ("..." if len(chunk.text) > 600 else ""))
                st.divider()


def main() -> None:
    st.title("Mars Mission Research Assistant")
    st.markdown(
        "Ask technical and scientific questions about human Mars exploration, "
        "grounded in **12 NASA Mars research documents**."
    )
    st.info("Knowledge Base: 12 NASA Mars Research PDFs | Hybrid Search (ChromaDB + BM25 + RRF) + Cross-Encoder Reranking + Groq")

    with st.sidebar:
        st.header("Example Questions")
        for q in EXAMPLE_QUESTIONS:
            if st.button(q, use_container_width=True):
                st.session_state["pending_question"] = q

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    try:
        pipeline = load_pipeline()
    except Exception as exc:
        st.error(
            f"Unable to load the Mars research index: {exc}. "
            "Please ensure `scripts/build_index.py` has been run."
        )
        return

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "result" in msg:
                render_citations_and_sources(msg["result"])

    prompt = st.chat_input("Ask a question about Mars exploration...")
    if "pending_question" in st.session_state:
        prompt = st.session_state.pop("pending_question")

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching NASA documents and generating grounded answer..."):
                try:
                    result = pipeline.ask(prompt)
                    answer = result["answer"]
                    st.markdown(answer)
                    render_citations_and_sources(result)
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": answer, "result": result}
                    )
                except ValueError as exc:
                    st.error(f"Configuration error: {exc}")
                except Exception as exc:
                    err_str = str(exc).lower()
                    if "rate" in err_str or "quota" in err_str or "429" in err_str:
                        st.warning(
                            "Groq API rate limit or quota reached. Please wait a moment and try again."
                        )
                    else:
                        st.error(
                            "Groq is temporarily unavailable or encountered an error. Please try again."
                        )


if __name__ == "__main__":
    main()
