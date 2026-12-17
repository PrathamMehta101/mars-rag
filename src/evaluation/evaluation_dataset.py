"""Evaluation dataset management for Mars Mission Research Assistant."""

import json
from pathlib import Path
from typing import Dict, List

from src.config import EVALUATION_DATA_DIR

DEFAULT_EVAL_QUESTIONS: List[Dict] = [
    {
        "question": "Why is sending humans to Mars so difficult?",
        "category": "multi_evidence",
        "expected_supported": True,
        "reference_answer": "Sending humans to Mars is difficult due to long transit times, deep-space radiation exposure, heavy payload Entry, Descent, and Landing (EDL) in a thin atmosphere, and closed-loop life support requirements.",
    },
    {
        "question": "What are the major radiation risks for astronauts travelling to Mars?",
        "category": "technical",
        "expected_supported": True,
        "reference_answer": "Astronauts face Galactic Cosmic Rays (GCR) and Solar Particle Events (SPE), which increase cancer risk, central nervous system effects, and require shielding and operational countermeasures.",
    },
    {
        "question": "What life-support systems are required for a crewed Mars mission?",
        "category": "technical",
        "expected_supported": True,
        "reference_answer": "Crewed Mars missions require Environmental Control and Life Support Systems (ECLSS) capable of high-efficiency water recovery, oxygen generation, carbon dioxide removal, and waste management.",
    },
    {
        "question": "What are the major challenges associated with landing heavy spacecraft on Mars?",
        "category": "technical",
        "expected_supported": True,
        "reference_answer": "Mars has a thin atmosphere that provides limited aerodynamic deceleration while still generating significant aerothermal heating, making supersonic retropropulsion and precision landing critical for heavy payloads.",
    },
    {
        "question": "What are the main differences between robotic and human Mars missions?",
        "category": "direct_factual",
        "expected_supported": True,
        "reference_answer": "Human missions require much larger landed masses, life-support consumables, radiation protection, crew habitation, and ascent/return capability compared to one-way robotic missions.",
    },
    {
        "question": "Who won the latest football World Cup?",
        "category": "unsupported",
        "expected_supported": False,
        "reference_answer": "The available NASA research documents do not contain sufficient information to answer this question.",
    },
    {
        "question": "What is the current weather in Mumbai?",
        "category": "unsupported",
        "expected_supported": False,
        "reference_answer": "The available NASA research documents do not contain sufficient information to answer this question.",
    },
]


def save_eval_dataset(
    questions: List[Dict] = DEFAULT_EVAL_QUESTIONS,
    output_path: Path | None = None,
) -> Path:
    """Save evaluation dataset to JSON."""
    target = output_path or (EVALUATION_DATA_DIR / "eval_dataset.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_eval_dataset(input_path: Path | None = None) -> List[Dict]:
    """Load evaluation dataset from JSON, falling back to DEFAULT_EVAL_QUESTIONS."""
    target = input_path or (EVALUATION_DATA_DIR / "eval_dataset.json")
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    return list(DEFAULT_EVAL_QUESTIONS)
