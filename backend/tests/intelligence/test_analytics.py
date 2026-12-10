"""Unit tests for dashboard analytics and weekly/monthly progress reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.contracts.schemas import DashboardSummaryResponse, ReportResponse
from app.intelligence.analytics import generate_dashboard_summary, generate_report


def test_empty_dashboard_and_report():
    dash = generate_dashboard_summary({})
    DashboardSummaryResponse(**dash)
    assert dash["latest_mood"] is None
    assert dash["average_mood"] is None
    assert dash["mood_trend"] == "insufficient_data"
    assert dash["daily_series"] == []
    assert dash["empty_state"] is True

    report = generate_report({}, period_days=7)
    ReportResponse(**report)
    assert report["period_days"] == 7
    assert report["mood_analytics"]["count"] == 0
    assert report["mood_analytics"]["average"] is None
    assert report["empty_state"] is True
    assert json.dumps(report)


def test_weekly_and_monthly_reports_filtering_and_compatibility():
    state = {
        "now": "2026-12-10T12:00:00Z",
        "user_profile": {"display_name": "Alex"},
        "mood_history": [
            {"id": "m0", "mood_score": 3, "emotion": "low", "timestamp": "2026-11-20T10:00:00Z"},
            {"id": "m1", "mood_score": 6, "emotion": "calm", "timestamp": "2026-12-05T10:00:00Z"},
            {"id": "m2", "mood_score": 8, "emotion": "good", "timestamp": "2026-12-08T10:00:00Z"},
            {"id": "m3", "mood_score": 7, "emotion": "calm", "timestamp": "2026-12-10T10:00:00Z"},
        ],
        "behavioural_history": [
            {"id": "b1", "record_type": "sleep_hours", "value": 7.0, "timestamp": "2026-12-05T08:00:00Z"},
            {"id": "b2", "record_type": "sleep_hours", "value": 8.0, "timestamp": "2026-12-10T08:00:00Z"},
            {"id": "b3", "record_type": "activity_minutes", "value": 30, "timestamp": "2026-12-08T17:00:00Z"},
        ],
        "assessment_history": [
            {"id": "a1", "questionnaire": "GAD-7", "score": 11, "category": "moderate", "timestamp": "2026-12-04T10:00:00Z"},
            {"id": "a2", "questionnaire": "GAD-7", "score": 7, "category": "mild", "timestamp": "2026-12-09T10:00:00Z"},
            {"id": "a3", "questionnaire": "PHQ-9", "score": 5, "category": "mild", "timestamp": "2026-12-09T11:00:00Z"},
        ],
        "feedback_history": [
            {"id": "f1", "intervention_id": "box_breathing", "category": "breathing", "rating": 5, "completed": True, "timestamp": "2026-12-06T12:00:00Z"},
            {"id": "f2", "intervention_id": "walk", "category": "physical_activity", "rating": 3, "completed": False, "timestamp": "2026-12-07T12:00:00Z"},
        ],
    }

    dash = generate_dashboard_summary(state)
    assert dash["welcome_name"] == "Alex"
    assert dash["empty_state"] is False

    weekly = generate_report(state, period_days=7)
    ReportResponse(**weekly)
    assert weekly["mood_analytics"]["count"] == 3
    assert weekly["mood_analytics"]["average"] == 7.0
    assert weekly["sleep_analytics"]["average_hours"] == 7.5
    assert weekly["activity_analytics"]["total_minutes"] == 30.0
    assert weekly["intervention_analytics"]["completion_rate"] == 0.5
    assert weekly["intervention_analytics"]["average_rating"] == 4.0
    assert weekly["assessment_analytics"]["by_questionnaire"]["GAD-7"]["score_change"] == -4.0
    assert weekly["assessment_analytics"]["by_questionnaire"]["PHQ-9"]["score_change"] is None

    monthly = generate_report(state, period_days=30)
    ReportResponse(**monthly)
    assert monthly["mood_analytics"]["count"] == 4
    assert monthly["mood_analytics"]["average"] == 6.0

    dec_05 = [d for d in weekly["daily_series"] if d["date"] == "2026-12-05"][0]
    assert dec_05["mood"] == 6.0
    assert dec_05["sleep_hours"] == 7.0
    assert dec_05["activity_minutes"] is None
