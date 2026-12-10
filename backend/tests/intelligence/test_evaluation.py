"""Reproducible technical evaluation experiments (Experiments A–E).

Uses clearly labelled synthetic datasets to verify algorithmic correctness,
ranking sensitivity, feedback adaptation, scheduling, and report accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.intelligence.analytics import generate_report
from app.intelligence.personalisation import run as run_personalisation
from app.intelligence.recommendation_utils import rank_candidates
from app.intelligence.scheduler import calculate_next_checkin
from app.intelligence.statistics_utils import linear_regression_trend


def _precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / len(top_k)


def test_experiment_a_trend_detection():
    datasets = {
        "improving": [
            {"id": f"imp_{i}", "mood_score": v, "timestamp": f"2026-12-{1 + i:02d}T10:00:00Z"}
            for i, v in enumerate([3, 4, 5, 6, 7, 8])
        ],
        "declining": [
            {"id": f"dec_{i}", "mood_score": v, "timestamp": f"2026-12-{1 + i:02d}T10:00:00Z"}
            for i, v in enumerate([8, 7, 6, 5, 4, 3])
        ],
        "stable": [
            {"id": f"stb_{i}", "mood_score": v, "timestamp": f"2026-12-{1 + i:02d}T10:00:00Z"}
            for i, v in enumerate([6, 6, 6, 6, 6, 6])
        ],
        "irregular_improving": [
            {"id": "irr_1", "mood_score": 4, "timestamp": "2026-12-01T08:00:00Z"},
            {"id": "irr_2", "mood_score": 5, "timestamp": "2026-12-02T09:00:00Z"},
            {"id": "irr_3", "mood_score": 6, "timestamp": "2026-12-05T14:00:00Z"},
            {"id": "irr_4", "mood_score": 7, "timestamp": "2026-12-08T10:00:00Z"},
            {"id": "irr_5", "mood_score": 8, "timestamp": "2026-12-10T18:00:00Z"},
        ],
        "insufficient": [
            {"id": "ins_1", "mood_score": 5, "timestamp": "2026-12-01T10:00:00Z"},
            {"id": "ins_2", "mood_score": 7, "timestamp": "2026-12-02T10:00:00Z"},
        ],
    }

    expected = {
        "improving": "improving",
        "declining": "declining",
        "stable": "stable",
        "irregular_improving": "improving",
        "insufficient": "insufficient_data",
    }

    for name, records in datasets.items():
        res = linear_regression_trend(records)
        assert res["trend"] == expected[name], f"Dataset {name} failed: {res}"


def test_experiment_b_recommendation_personalisation():
    candidates = [
        {"id": "c_walk", "title": "45-Min Walk", "category": "physical_activity", "description": "Outdoor walk", "duration_minutes": 45},
        {"id": "c_breath", "title": "Box Breathing", "category": "breathing", "description": "Calm anxious breathing", "duration_minutes": 4},
        {"id": "c_sleep", "title": "Wind-Down Routine", "category": "sleep_hygiene", "description": "Improve sleep before bed", "duration_minutes": 10},
        {"id": "c_stress", "title": "Task Breakdown", "category": "stress_management", "description": "Manage academic deadline stress", "duration_minutes": 5},
    ]

    fixed_ids = [c["id"] for c in candidates[:2]]
    relevant = {"c_breath", "c_stress"}
    p_at_2_fixed = _precision_at_k(fixed_ids, relevant, 2)

    ranked, diag = rank_candidates(
        candidates=candidates,
        message="I feel anxious about academic deadlines and only have 10 minutes.",
        emotional_result={"emotion": "anxious", "intent": "academic_stress"},
        preferences={"preferred_intervention_categories": ["breathing", "stress_management"], "available_minutes": 10},
        feedback_history=[
            {"intervention_id": "c_breath", "rating": 5, "completed": True, "timestamp": "2026-12-09T10:00:00Z"},
            {"intervention_id": "c_stress", "rating": 4, "completed": True, "timestamp": "2026-12-09T11:00:00Z"},
        ],
        top_k=2,
        return_diagnostics=True,
    )
    ranked_ids = [c["id"] for c in ranked]
    p_at_2_weighted = _precision_at_k(ranked_ids, relevant, 2)

    assert p_at_2_weighted >= p_at_2_fixed
    assert p_at_2_weighted == 1.0
    assert len(diag) == 2


def test_experiment_c_feedback_adaptation_and_safety():
    candidates = [
        {"id": "a1", "title": "Journaling", "category": "journaling", "description": "Reflective writing", "duration_minutes": 10},
        {"id": "a2", "title": "Mindful Pause", "category": "mindfulness", "description": "Brief mindfulness", "duration_minutes": 5},
    ]
    res = run_personalisation(
        {
            "message": "Looking for a calm activity.",
            "intervention_result": {"recommendations": candidates},
            "feedback_history": [
                {"intervention_id": "a1", "rating": 5, "completed": True, "timestamp": "2026-12-09T10:00:00Z"},
                {"intervention_id": "a2", "rating": 1, "completed": False, "timestamp": "2026-12-09T10:00:00Z"},
            ],
        }
    )["personalisation_result"]
    assert res["ranked_recommendations"][0]["id"] == "a1"

    res_safe = run_personalisation(
        {
            "message": "I am in crisis.",
            "risk_result": {"level": "urgent", "safety_required": True},
            "intervention_result": {"recommendations": candidates},
            "feedback_history": [
                {"intervention_id": "a1", "rating": 5, "completed": True, "timestamp": "2026-12-09T10:00:00Z"},
            ],
        }
    )["personalisation_result"]
    assert res_safe["ranked_recommendations"] == []


def test_experiment_d_adaptive_scheduling():
    prefs = {
        "notification_consent": True,
        "timezone": "UTC",
        "preferred_checkin_time": "23:30",
        "quiet_hours_enabled": True,
        "quiet_hours_start": "22:00",
        "quiet_hours_end": "07:00",
        "notification_frequency": "daily",
    }
    res = calculate_next_checkin(prefs, [], now="2026-12-10T12:00:00Z")
    assert res["scheduled_at"] == "2026-12-11T07:00:00Z"


def test_experiment_e_report_accuracy():
    state = {
        "now": "2026-12-10T12:00:00Z",
        "mood_history": [
            {"id": "1", "mood_score": 4, "timestamp": "2026-12-06T10:00:00Z"},
            {"id": "2", "mood_score": 6, "timestamp": "2026-12-07T10:00:00Z"},
            {"id": "3", "mood_score": 8, "timestamp": "2026-12-08T10:00:00Z"},
            {"id": "4", "mood_score": 6, "timestamp": "2026-12-09T10:00:00Z"},
            {"id": "5", "mood_score": 6, "timestamp": "2026-12-10T10:00:00Z"},
        ],
        "feedback_history": [
            {"id": "f1", "intervention_id": "x", "rating": 4, "completed": True, "timestamp": "2026-12-09T10:00:00Z"},
            {"id": "f2", "intervention_id": "y", "rating": 2, "completed": False, "timestamp": "2026-12-10T10:00:00Z"},
        ],
    }
    rep = generate_report(state, period_days=7)
    assert rep["mood_analytics"]["average"] == 6.0
    assert rep["mood_analytics"]["std"] == 1.41
    assert rep["intervention_analytics"]["completion_rate"] == 0.5
    assert rep["intervention_analytics"]["average_rating"] == 3.0
