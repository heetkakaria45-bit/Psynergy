"""Unit tests for Agent 1: Emotional Support Agent."""

from __future__ import annotations

import copy

from app.ai import emotional
from app.contracts.schemas import EmotionalResult


def test_academic_stress_message(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    state = {
        "message": "I have exams next week and I feel overwhelmed.",
        "conversation_history": [],
        "mood_history": [],
        "preferences": {},
    }
    snapshot = copy.deepcopy(state)
    output = emotional.run(state)
    assert state == snapshot

    res = EmotionalResult.model_validate(output["emotional_result"])
    assert res.emotion == "overwhelmed"
    assert res.sentiment == "negative"
    assert res.intent == "academic_stress"
    assert res.confidence is None


def test_work_stress_message(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    output = emotional.run({"message": "My boss piled up project deadlines and I am so stressed at the office."})
    res = output["emotional_result"]
    assert res["emotion"] == "stressed"
    assert res["sentiment"] == "negative"
    assert res["intent"] == "work_stress"


def test_positive_and_neutral_messages(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    pos = emotional.run({"message": "I feel calm, grateful, and hopeful after my morning walk!"})
    assert pos["emotional_result"]["sentiment"] == "positive"
    assert pos["emotional_result"]["emotion"] in {"calm", "hopeful", "happy"}

    neu = emotional.run({"message": "What is the difference between stress and anxiety?"})
    assert neu["emotional_result"]["intent"] == "informational"
    assert neu["emotional_result"]["sentiment"] in {"neutral", "negative"}


def test_mixed_emotions_and_negated_statements(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    mixed = emotional.run({"message": "I am relieved that my presentation is over, but I still feel anxious about grades."})
    assert mixed["emotional_result"]["emotion"] == "mixed"

    negated = emotional.run({"message": "I am not happy right now, I feel lonely."})
    assert negated["emotional_result"]["sentiment"] == "negative"
    assert negated["emotional_result"]["emotion"] == "lonely"


def test_ambiguous_and_empty_inputs_and_missing_history(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    ambiguous = emotional.run({"message": "I don't know how I feel, things just feel weird."})
    assert ambiguous["emotional_result"]["emotion"] == "uncertain"

    empty = emotional.run({})
    assert empty["emotional_result"]["sentiment"] == "unknown"
    assert empty["emotional_result"]["emotion"] == "uncertain"
    assert empty["emotional_result"]["support_direction"] == "clarification_required"


def test_gemini_structured_refinement_when_available(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(
        emotional.llm,
        "generate_structured",
        lambda prompt, context=None, schema=None: {
            "success": True,
            "content": {
                "emotion": "anxious",
                "sentiment": "negative",
                "intent": "sleep_concern",
                "support_direction": "grounding_suggestion",
            },
            "degraded_mode": False,
            "error": None,
        },
    )
    output = emotional.run({"message": "Everything feels off tonight."})
    assert output["emotional_result"]["emotion"] == "anxious"
    assert output["emotional_result"]["intent"] == "sleep_concern"
