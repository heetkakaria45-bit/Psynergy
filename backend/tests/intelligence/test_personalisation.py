"""Unit tests for Personalisation Agent and weighted recommendation ranking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.contracts.schemas import PersonalisationResult
from app.intelligence.personalisation import run
from app.intelligence.recommendation_utils import (
    compute_weighted_score,
    normalise_rating,
    rank_candidates,
)

SAMPLE_CANDIDATES = [
    {
        "id": "box_breathing",
        "title": "Box Breathing",
        "category": "breathing",
        "description": "4-4-4-4 breathing exercise for acute anxiety and racing thoughts.",
        "duration_minutes": 4,
        "instructions": ["Inhale 4s", "Hold 4s", "Exhale 4s", "Hold 4s"],
        "source_url": None,
    },
    {
        "id": "exam_stress_plan",
        "title": "Micro-Task Stress Breakdown",
        "category": "stress_management",
        "description": "Break overwhelming academic deadlines into 10-minute blocks.",
        "duration_minutes": 10,
        "instructions": ["List 3 tasks", "Pick smallest", "Set 10-minute timer"],
        "source_url": None,
    },
    {
        "id": "reflective_journal",
        "title": "Evening Thought Dump",
        "category": "journaling",
        "description": "Write down worries before sleep to clear your mind.",
        "duration_minutes": 15,
        "instructions": ["Write freely for 10 minutes"],
        "source_url": None,
    },
    {
        "id": "long_walk",
        "title": "45-Minute Brisk Walk",
        "category": "physical_activity",
        "description": "Outdoor walk to boost energy.",
        "duration_minutes": 45,
        "instructions": ["Walk outdoors for 45 minutes"],
        "source_url": None,
    },
]


def test_weighted_score_formula():
    assert compute_weighted_score(0.90, 0.80, 0.70, 0.90) == 0.83
    assert normalise_rating(1) == 0.0
    assert normalise_rating(3) == 0.5
    assert normalise_rating(5) == 1.0
    assert normalise_rating(6) is None


def test_missing_feedback_and_context_ranking():
    state = {
        "message": "I am overwhelmed with academic exam deadlines and stress.",
        "emotional_result": {"emotion": "stressed", "intent": "academic_stress"},
        "intervention_result": {"recommendations": SAMPLE_CANDIDATES},
    }
    original = json.dumps(state, sort_keys=True)
    res = run(state)["personalisation_result"]
    PersonalisationResult(**res)
    assert json.dumps(state, sort_keys=True) == original
    assert 1 <= len(res["ranked_recommendations"]) <= 3
    assert res["ranked_recommendations"][0]["id"] == "exam_stress_plan"
    assert res["response_style"] == "supportive"


def test_feedback_changes_ranking():
    state_pos = {
        "message": "Feeling tense today.",
        "intervention_result": {"recommendations": SAMPLE_CANDIDATES},
        "feedback_history": [
            {"intervention_id": "reflective_journal", "rating": 5, "completed": True, "timestamp": "2026-12-09T10:00:00Z"},
            {"intervention_id": "box_breathing", "rating": 1, "completed": False, "timestamp": "2026-12-09T11:00:00Z"},
        ],
    }
    ranked_ids = [r["id"] for r in run(state_pos)["personalisation_result"]["ranked_recommendations"]]
    assert "reflective_journal" in ranked_ids
    all_ranked, _ = rank_candidates(
        SAMPLE_CANDIDATES,
        message=state_pos["message"],
        feedback_history=state_pos["feedback_history"],
        top_k=4,
    )
    all_ids = [r["id"] for r in all_ranked]
    assert all_ids.index("reflective_journal") < all_ids.index("box_breathing")


def test_explicit_rejection_and_practical_constraints():
    state = {
        "message": "Need help relaxing.",
        "preferences": {
            "disliked_interventions": ["box_breathing"],
            "available_minutes": 12,
            "response_style": "structured",
        },
        "intervention_result": {"recommendations": SAMPLE_CANDIDATES},
    }
    res = run(state)["personalisation_result"]
    PersonalisationResult(**res)
    ids = [r["id"] for r in res["ranked_recommendations"]]
    assert "box_breathing" not in ids
    assert res["response_style"] == "structured"


def test_duplicate_candidates_and_deterministic_tie_breaking():
    dup_candidates = [
        {"id": "b_act", "title": "B", "category": "mindfulness", "description": "", "duration_minutes": 5},
        {"id": "a_act", "title": "A", "category": "mindfulness", "description": "", "duration_minutes": 5},
        {"id": "a_act", "title": "A", "category": "mindfulness", "description": "", "duration_minutes": 5},
    ]
    ranked_1, _ = rank_candidates(dup_candidates, top_k=3)
    ranked_2, _ = rank_candidates(dup_candidates, top_k=3)
    assert [r["id"] for r in ranked_1] == ["a_act", "b_act"]
    assert ranked_1 == ranked_2


def test_safety_suppression_overrides_personalisation():
    state = {
        "message": "I feel hopeless.",
        "risk_result": {"level": "safety_review", "safety_required": True},
        "preferences": {"response_style": "concise", "notification_consent": True},
        "intervention_result": {"recommendations": SAMPLE_CANDIDATES},
    }
    res = run(state)["personalisation_result"]
    PersonalisationResult(**res)
    assert res["ranked_recommendations"] == []
    assert res["checkin_suggestion"] is None
    assert res["response_style"] == "supportive"
