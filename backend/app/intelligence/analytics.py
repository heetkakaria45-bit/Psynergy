"""Dashboard analytics and weekly/monthly progress reports for PSYNERGY AI.

Owned by Vedant (feat/vedant-intelligence).
Produces JSON-serialisable, Recharts-compatible time series aligned with
DashboardSummaryResponse and ReportResponse in backend/app/contracts/schemas.py.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from .behavioural import (
    _analyse_assessment_history,
    _analyse_journal_history,
    _preprocess_behavioural_history,
    _preprocess_mood_history,
    compute_detailed_behavioural_metrics,
)
from .recommendation_utils import aggregate_feedback, validate_candidate
from .scheduler import suggest_next_checkin
from .statistics_utils import (
    compute_frequency_distribution,
    compute_mean,
    compute_median,
    compute_min_max,
    compute_std,
    deduplicate_and_sort_records,
    filter_by_period,
    format_utc_timestamp,
    group_by_date,
    linear_regression_trend,
    parse_utc_timestamp,
    seven_day_moving_average,
    three_record_moving_average,
    to_json_number,
)


def _build_daily_chart_series(
    mood_records: list[dict[str, Any]],
    behav_groups: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build chronological daily chart series with null for missing metrics."""
    mood_by_day = group_by_date(mood_records)
    sleep_by_day = group_by_date(behav_groups.get("sleep_hours", []))
    act_by_day = group_by_date(behav_groups.get("activity_minutes", []))

    all_dates = sorted(set(mood_by_day.keys()) | set(sleep_by_day.keys()) | set(act_by_day.keys()))
    series: list[dict[str, Any]] = []
    for day in all_dates:
        mood_vals = [r["mood_score"] for r in mood_by_day.get(day, [])]
        sleep_vals = [r["value"] for r in sleep_by_day.get(day, [])]
        act_vals = [r["value"] for r in act_by_day.get(day, [])]
        series.append(
            {
                "date": day,
                "mood": compute_mean(mood_vals, precision=2),
                "sleep_hours": compute_mean(sleep_vals, precision=2),
                "activity_minutes": to_json_number(sum(act_vals), precision=1) if act_vals else None,
            }
        )
    return series


def generate_dashboard_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Generate dashboard analytics summary matching DashboardSummaryResponse."""
    safe_state = state if isinstance(state, dict) else {}
    metrics = compute_detailed_behavioural_metrics(safe_state)

    mood_records = _preprocess_mood_history(safe_state.get("mood_history"))
    behav_groups = _preprocess_behavioural_history(safe_state.get("behavioural_history"))

    user_profile = safe_state.get("user_profile") or {}
    welcome_name = str(user_profile.get("display_name") or user_profile.get("name") or "")

    latest_mood: dict[str, Any] | None = None
    if mood_records:
        last = mood_records[-1]
        latest_mood = {
            "id": str(last.get("id") or ""),
            "mood_score": last["mood_score"],
            "emotion": str(last.get("emotion") or "neutral"),
            "notes": str(last.get("notes") or ""),
            "timestamp": format_utc_timestamp(last["_parsed_dt"]),
        }

    recent_avg_mood = metrics["mood_baseline"].get("recent_mean")
    if recent_avg_mood is None:
        recent_avg_mood = metrics["average_mood"]

    daily_series = _build_daily_chart_series(mood_records, behav_groups)
    upcoming_checkin = suggest_next_checkin(safe_state)

    # Latest compatible assessment entry
    raw_assessments = safe_state.get("assessment_history") or []
    latest_assessment = raw_assessments[-1] if isinstance(raw_assessments, list) and raw_assessments else None

    # Recommendations from personalisation or intervention result if present
    pers_recs = (safe_state.get("personalisation_result") or {}).get("ranked_recommendations") or []
    int_recs = (safe_state.get("intervention_result") or {}).get("recommendations") or []
    raw_recs = pers_recs or int_recs
    recommendations = [c for c in (validate_candidate(r) for r in raw_recs) if c is not None][:3]

    pending_checkins = [
        c for c in (safe_state.get("checkin_history") or [])
        if isinstance(c, dict) and str(c.get("status", "")).lower() in {"pending", "available"}
    ]

    empty_state = (
        metrics["data_points"] == 0
        and metrics["journal_summary"]["count"] == 0
        and metrics["assessment_summary"]["total_completed"] == 0
    )

    return {
        "welcome_name": welcome_name,
        "latest_mood": latest_mood,
        "mood_trend": metrics["mood_trend"],
        "average_mood": metrics["average_mood"],
        "average_recent_mood": recent_avg_mood,
        "sleep_average": metrics["sleep_average"],
        "mood_series": daily_series,
        "daily_series": daily_series,
        "moving_average_7_day": metrics["moving_average_7_day"],
        "latest_assessment": latest_assessment,
        "assessment_summary": metrics["assessment_summary"],
        "recent_activity": [],
        "recommendations": recommendations,
        "upcoming_checkins": pending_checkins,
        "upcoming_checkin": upcoming_checkin,
        "intervention_completion_count": metrics["feedback_summary"]["completed_count"],
        "average_feedback_rating": metrics["feedback_summary"]["average_rating"],
        "journal_count": metrics["journal_summary"]["count"],
        "recent_behavioural_summary": {
            "sleep_average": metrics["sleep_average"],
            "activity_average": metrics["activity_average"],
            "stress_average": metrics["stress_average"],
        },
        "insights": metrics["insights"],
        "empty_state": empty_state,
    }


def generate_report(state: dict[str, Any], period_days: int = 7) -> dict[str, Any]:
    """Generate a weekly (7-day) or monthly (30-day) progress report matching ReportResponse."""
    safe_state = state if isinstance(state, dict) else {}
    days = max(1, int(period_days))

    ref_time = parse_utc_timestamp(safe_state.get("now")) if safe_state.get("now") else datetime.now(timezone.utc)
    if ref_time is None:
        ref_time = datetime.now(timezone.utc)
    start_dt = ref_time - timedelta(days=days)

    mood_all = _preprocess_mood_history(safe_state.get("mood_history"))
    mood_period = filter_by_period(mood_all, days=days, reference_time=ref_time)

    behav_raw = deduplicate_and_sort_records(safe_state.get("behavioural_history"))
    behav_period_raw = filter_by_period(behav_raw, days=days, reference_time=ref_time)
    behav_groups = _preprocess_behavioural_history(behav_period_raw)

    journal_all = deduplicate_and_sort_records(safe_state.get("journal_history"))
    journal_period = filter_by_period(journal_all, days=days, reference_time=ref_time)
    journal_summary = _analyse_journal_history(journal_period)

    raw_assessments = safe_state.get("assessment_history") or []
    timed_assessments = deduplicate_and_sort_records(raw_assessments)
    assessment_period = filter_by_period(timed_assessments, days=days, reference_time=ref_time) if timed_assessments else []
    assessment_summary = _analyse_assessment_history(assessment_period)

    raw_feedback = safe_state.get("feedback_history") or []
    timed_feedback = deduplicate_and_sort_records(raw_feedback)
    feedback_period = filter_by_period(timed_feedback, days=days, reference_time=ref_time) if timed_feedback else []
    feedback_summary = aggregate_feedback(feedback_period, reference_time=ref_time)

    raw_interventions = safe_state.get("intervention_history") or []
    timed_interventions = deduplicate_and_sort_records(raw_interventions)
    interventions_period = filter_by_period(timed_interventions, days=days, reference_time=ref_time) if timed_interventions else []

    raw_checkins = safe_state.get("checkin_history") or []
    timed_checkins = deduplicate_and_sort_records(raw_checkins, ts_key="scheduled_at")
    checkins_period = filter_by_period(timed_checkins, days=days, reference_time=ref_time, ts_key="scheduled_at") if timed_checkins else []

    mood_scores = [r["mood_score"] for r in mood_period]
    min_mood, max_mood = compute_min_max(mood_scores, precision=None)
    trend_info = linear_regression_trend(mood_period, value_key="mood_score")
    mood_analytics = {
        "count": len(mood_period),
        "average": compute_mean(mood_scores, precision=2),
        "median": compute_median(mood_scores, precision=2),
        "min": min_mood,
        "max": max_mood,
        "std": compute_std(mood_scores, sample=True, precision=2),
        "distribution": compute_frequency_distribution(mood_scores),
        "trend": trend_info["trend"],
        "slope": trend_info["slope"],
        "moving_average_3_record": three_record_moving_average(mood_period, value_key="mood_score"),
        "moving_average_7_day": seven_day_moving_average(mood_period, value_key="mood_score"),
    }

    sleep_vals = [r["value"] for r in behav_groups["sleep_hours"]]
    min_sleep, max_sleep = compute_min_max(sleep_vals, precision=2)
    sleep_analytics = {
        "count": len(sleep_vals),
        "average_hours": compute_mean(sleep_vals, precision=2),
        "min_hours": min_sleep,
        "max_hours": max_sleep,
    }

    act_vals = [r["value"] for r in behav_groups["activity_minutes"]]
    act_days = len(group_by_date(behav_groups["activity_minutes"]))
    activity_analytics = {
        "count": len(act_vals),
        "total_minutes": to_json_number(sum(act_vals), precision=1) if act_vals else 0.0,
        "average_minutes": compute_mean(act_vals, precision=2),
        "active_days": act_days,
    }

    stress_vals = [r["value"] for r in behav_groups["stress_level"]]
    stress_analytics = {
        "count": len(stress_vals),
        "average_level": compute_mean(stress_vals, precision=2),
    }

    cat_counts: Counter[str] = Counter()
    for fb in feedback_period:
        if fb.get("completed") and fb.get("category"):
            cat_counts[str(fb["category"]).strip().lower()] += 1
    top_categories = [cat for cat, _ in cat_counts.most_common(3)]

    intervention_analytics = {
        "recommended_count": len(interventions_period),
        "completed_count": feedback_summary["completed_count"],
        "completion_rate": feedback_summary["completion_rate"],
        "average_rating": feedback_summary["average_rating"],
        "top_categories": top_categories,
    }

    journal_analytics = {
        "count": journal_summary["count"],
        "entries_per_week": to_json_number(journal_summary["count"] / (days / 7.0), precision=2),
        "categories": journal_summary["categories"],
    }

    checkin_summary = {
        "total": len(checkins_period),
        "completed": sum(1 for c in checkins_period if str(c.get("status", "")).lower() == "completed"),
        "missed": sum(1 for c in checkins_period if str(c.get("status", "")).lower() == "missed"),
        "pending": sum(1 for c in checkins_period if str(c.get("status", "")).lower() == "pending"),
    }

    insights: list[str] = []
    if mood_analytics["count"] > 0:
        insights.append(
            f"Recorded {mood_analytics['count']} mood entries over the past {days} days with an average of {mood_analytics['average']}/10 ({mood_analytics['trend']})."
        )
    else:
        insights.append(f"No mood entries were recorded in the past {days} days.")

    if sleep_analytics["count"] > 0:
        insights.append(
            f"Average recorded sleep duration was {sleep_analytics['average_hours']} hours across {sleep_analytics['count']} records."
        )

    if feedback_summary["total_records"] > 0:
        insights.append(
            f"Completed {feedback_summary['completed_count']} of {feedback_summary['total_records']} tracked activities."
        )

    empty_state = (
        mood_analytics["count"] == 0
        and sleep_analytics["count"] == 0
        and activity_analytics["count"] == 0
        and stress_analytics["count"] == 0
        and journal_summary["count"] == 0
        and assessment_summary["total_completed"] == 0
    )

    return {
        "period_days": days,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": ref_time.strftime("%Y-%m-%d"),
        "generated_at": format_utc_timestamp(ref_time),
        "mood_stats": mood_analytics,
        "behavioural_stats": {
            "sleep": sleep_analytics,
            "activity": activity_analytics,
            "stress": stress_analytics,
        },
        "assessment_summary": {
            "completed_count": assessment_summary["total_completed"],
            "by_questionnaire": assessment_summary["by_questionnaire"],
        },
        "intervention_summary": intervention_analytics,
        "journal_count": journal_summary["count"],
        "checkin_summary": checkin_summary,
        "mood_analytics": mood_analytics,
        "sleep_analytics": sleep_analytics,
        "activity_analytics": activity_analytics,
        "stress_analytics": stress_analytics,
        "assessment_analytics": {
            "completed_count": assessment_summary["total_completed"],
            "by_questionnaire": assessment_summary["by_questionnaire"],
        },
        "intervention_analytics": intervention_analytics,
        "journal_analytics": journal_analytics,
        "daily_series": _build_daily_chart_series(mood_period, behav_groups),
        "insights": insights,
        "empty_state": empty_state,
    }
