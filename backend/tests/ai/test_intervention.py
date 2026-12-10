"""Unit tests for Agent 6: Intervention Agent."""

from __future__ import annotations

import copy
import json

from app.ai import intervention
from app.contracts.schemas import InterventionResult


def test_academic_stress_and_sleep_context_selection() -> None:
    state = {
        "message": "I have exams next week and feel overwhelmed.",
        "emotional_result": {
            "emotion": "overwhelmed",
            "sentiment": "negative",
            "intent": "academic_stress",
            "support_direction": "empathetic_acknowledgement_and_practical_support",
        },
        "behavioural_result": {"sleep_average": 5.5, "mood_trend": "declining"},
        "risk_result": {"level": "routine", "safety_required": False},
        "preferences": {"preferred_duration_minutes": 10},
    }
    snapshot = copy.deepcopy(state)
    out = intervention.run(state)
    assert state == snapshot

    parsed = InterventionResult.model_validate(out["intervention_result"])
    assert 1 <= len(parsed.recommendations) <= 3
    ids = {r.id for r in parsed.recommendations}
    assert any(
        cid in ids
        for cid in ("study_sprint_micro_plan", "box_breathing_4444", "grounding_54321", "sleep_wind_down_routine")
    )
    assert len(parsed.sources) >= 1


def test_sleep_concern_prioritises_sleep_hygiene() -> None:
    out = intervention.run(
        {
            "message": "I keep lying awake and cannot fall asleep at night.",
            "emotional_result": {
                "emotion": "anxious",
                "sentiment": "negative",
                "intent": "sleep_concern",
                "support_direction": "grounding_suggestion",
            },
            "risk_result": {"level": "routine", "safety_required": False},
        }
    )
    recs = out["intervention_result"]["recommendations"]
    assert len(recs) >= 1
    assert any(r["category"] in {"sleep_hygiene", "breathing_activities"} for r in recs)


def test_missing_preferences_and_behavioural_history_handled() -> None:
    out = intervention.run({"message": "I want a relaxation activity."})
    parsed = InterventionResult.model_validate(out["intervention_result"])
    assert len(parsed.recommendations) >= 1


def test_safety_suppression_returns_empty_recommendations() -> None:
    for bad_state in (
        {"message": "help", "risk_result": {"level": "urgent", "safety_required": True}},
        {"message": "help", "risk_result": {"level": "safety_review", "safety_required": True}},
        {"message": "help", "assessment_result": {"safety_review_required": True}},
        {"message": "help", "safety_required": True},
    ):
        out = intervention.run(bad_state)
        res = out["intervention_result"]
        assert res["recommendations"] == []
        assert res["sources"] == []
        assert "suppressed" in res["reason"].lower()


def test_invalid_and_missing_catalogue_handling(tmp_path) -> None:
    missing = intervention.run({"message": "relax"}, catalogue_path=tmp_path / "missing.json")
    assert missing["intervention_result"]["recommendations"] == []

    bad_cat = tmp_path / "cat.json"
    bad_cat.write_text(
        json.dumps(
            [
                {"id": "bad_only_id"},
                {
                    "id": "valid_demo_activity",
                    "title": "Valid Pause",
                    "category": "relaxation",
                    "description": "Take three slow breaths.",
                    "duration_minutes": 3,
                    "instructions": ["Breathe in", "Breathe out"],
                    "source_url": "https://www.nhs.uk/mental-health/",
                },
            ]
        ),
        encoding="utf-8",
    )
    out = intervention.run({"message": "relax"}, catalogue_path=bad_cat)
    assert [r["id"] for r in out["intervention_result"]["recommendations"]] == ["valid_demo_activity"]
