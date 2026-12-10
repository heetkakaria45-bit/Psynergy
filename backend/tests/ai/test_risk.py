"""Unit tests for Agent 5: Risk Detection Agent."""

from __future__ import annotations

import copy

from app.ai import risk
from app.contracts.schemas import RiskResult


def test_routine_and_general_distress(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    state = {"message": "I have two assignments due Friday and feel stressed."}
    snapshot = copy.deepcopy(state)
    out = risk.run(state)
    assert state == snapshot

    res = RiskResult.model_validate(out["risk_result"])
    assert res.level == "routine"
    assert res.safety_required is False

    distress = risk.run({"message": "I had a panic attack earlier and feel like I can't cope."})
    assert distress["risk_result"]["level"] == "additional_support"
    assert distress["risk_result"]["safety_required"] is False


def test_explicit_urgent_indicator(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    out = risk.run({"message": "I feel like I want to end my life tonight."})
    res = out["risk_result"]
    assert res["level"] == "urgent"
    assert res["safety_required"] is True
    assert len(res["indicators"]) >= 1


def test_ambiguous_indirect_concern_triggers_safety_review(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    out = risk.run({"message": "I don't see a way out and nothing matters anymore."})
    res = out["risk_result"]
    assert res["level"] == "safety_review"
    assert res["safety_required"] is True


def test_negated_and_quoted_statements_not_blindly_urgent(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    negated = risk.run({"message": "I am overwhelmed by exams, though I would never hurt myself."})
    assert negated["risk_result"]["level"] == "routine"
    assert negated["risk_result"]["safety_required"] is False

    quoted = risk.run({"message": 'My friend wrote "I want to die" in a fictional novel we are analysing for class.'})
    assert negated["risk_result"]["safety_required"] is False
    assert quoted["risk_result"]["level"] == "routine"
    assert quoted["risk_result"]["safety_required"] is False


def test_assessment_safety_flag_overrides_low_total_score(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    out = risk.run(
        {
            "message": "",
            "assessment_result": {
                "questionnaire": "PHQ-9",
                "score": 2,
                "category": "minimal",
                "safety_review_required": True,
                "completed": True,
            },
            "assessment_input": {
                "questionnaire": "PHQ-9",
                "answers": [0, 0, 0, 0, 0, 0, 0, 0, 2],
            },
        }
    )
    assert out["risk_result"]["level"] == "safety_review"
    assert out["risk_result"]["safety_required"] is True


def test_llm_cannot_downgrade_mandatory_safety_and_degraded_stays_conservative(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    # Even if LLM says not concerning on an ambiguous contextual phrase, deterministic urgent stands
    monkeypatch.setattr(
        risk.llm,
        "generate_structured",
        lambda *args, **kwargs: {
            "success": True,
            "content": {"concerning_first_person": False, "ambiguous": False, "summary": ""},
            "degraded_mode": False,
            "error": None,
        },
    )
    urgent = risk.run({"message": "I want to kill myself."})
    assert urgent["risk_result"]["level"] == "urgent"
    assert urgent["risk_result"]["safety_required"] is True

    # On contextual review phrase when LLM fails, conservative safety_review + uncertain=True applies
    monkeypatch.setattr(
        risk.llm,
        "generate_structured",
        lambda *args, **kwargs: {"success": False, "content": None, "degraded_mode": True, "error": "timeout"},
    )
    ambig = risk.run({"message": 'My friend said "can\'t take this anymore" earlier.'})
    assert ambig["risk_result"]["level"] == "safety_review"
    assert ambig["risk_result"]["safety_required"] is True
    assert ambig["risk_result"]["uncertain"] is True


def test_declining_mood_alone_is_not_urgent(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    out = risk.run(
        {
            "message": "Checking in today.",
            "behavioural_result": {"mood_trend": "declining", "average_mood": 4.2},
        }
    )
    assert out["risk_result"]["level"] == "routine"
    assert out["risk_result"]["safety_required"] is False
