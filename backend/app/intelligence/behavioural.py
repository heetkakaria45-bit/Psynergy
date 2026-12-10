"""Behavioural Analysis Agent for PSYNERGY AI.

Performs longitudinal statistical analysis of mood, behavioural records
(sleep_hours, activity_minutes, stress_level), journal frequency, and
compatible assessment history without fabricating data or clinical claims.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import Any

from .recommendation_utils import aggregate_feedback
from .statistics_utils import (
    compare_baseline,
    compute_frequency_distribution,
    compute_mean,
    compute_median,
    compute_min_max,
    compute_std,
    deduplicate_and_sort_records,
    group_by_date,
    linear_regression_trend,
    pearson_correlation,
    seven_day_moving_average,
    three_record_moving_average,
    to_json_number,
    validate_behavioural_value,
    validate_mood_score,
)


def _preprocess_mood_history(mood_history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    sorted_records = deduplicate_and_sort_records(mood_history)
    valid: list[dict[str, Any]] = []
    for rec in sorted_records:
        score = validate_mood_score(rec.get("mood_score"))
        if score is None:
            continue
        item = dict(rec)
        item["mood_score"] = score
        valid.append(item)
    return valid


def _preprocess_behavioural_history(
    behavioural_history: list[dict[str, Any]] | None,
) -> dict[str, list[dict[str, Any]]]:
    sorted_records = deduplicate_and_sort_records(behavioural_history)
    grouped: dict[str, list[dict[str, Any]]] = {
        "sleep_hours": [],
        "activity_minutes": [],
        "stress_level": [],
    }
    for rec in sorted_records:
        rtype = rec.get("record_type")
        val = validate_behavioural_value(rtype, rec.get("value"))
        if val is None or rtype not in grouped:
            continue
        item = dict(rec)
        item["value"] = val
        grouped[rtype].append(item)
    return grouped


def _split_recent_and_baseline(
    records: list[dict[str, Any]],
    value_key: str,
    recent_days: int = 7,
) -> tuple[list[float], list[float]]:
    if not records:
        return [], []
    latest_dt = records[-1]["_parsed_dt"]
    cutoff = latest_dt - timedelta(days=recent_days)
    recent: list[float] = []
    baseline: list[float] = []
    for rec in records:
        dt = rec["_parsed_dt"]
        val = rec.get(value_key)
        if val is None:
            continue
        if dt > cutoff:
            recent.append(float(val))
        else:
            baseline.append(float(val))
    return recent, baseline


def _daily_means_by_date(records: list[dict[str, Any]], value_key: str) -> dict[str, float]:
    grouped = group_by_date(records)
    result: dict[str, float] = {}
    for date_str, recs in grouped.items():
        vals = [float(r[value_key]) for r in recs if r.get(value_key) is not None]
        mean_val = compute_mean(vals, precision=4)
        if mean_val is not None:
            result[date_str] = mean_val
    return result


def _analyse_journal_history(journal_history: list[dict[str, Any]] | None) -> dict[str, Any]:
    sorted_journals = deduplicate_and_sort_records(journal_history)
    if not sorted_journals:
        return {
            "count": 0,
            "recent_7d_count": 0,
            "prior_7d_count": 0,
            "categories": {},
        }

    latest_dt = sorted_journals[-1]["_parsed_dt"]
    cutoff_7 = latest_dt - timedelta(days=7)
    cutoff_14 = latest_dt - timedelta(days=14)
    recent_7 = sum(1 for r in sorted_journals if r["_parsed_dt"] > cutoff_7)
    prior_7 = sum(1 for r in sorted_journals if cutoff_14 < r["_parsed_dt"] <= cutoff_7)
    categories = compute_frequency_distribution([r.get("category") for r in sorted_journals])
    return {
        "count": len(sorted_journals),
        "recent_7d_count": recent_7,
        "prior_7d_count": prior_7,
        "categories": categories,
    }


def _analyse_assessment_history(assessment_history: list[dict[str, Any]] | None) -> dict[str, Any]:
    if not assessment_history:
        return {"total_completed": 0, "by_questionnaire": {}}

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in assessment_history:
        if not isinstance(rec, dict):
            continue
        q_name = rec.get("questionnaire")
        score = to_json_number(rec.get("score"), precision=None)
        if not isinstance(q_name, str) or not q_name.strip() or score is None:
            continue
        by_type[q_name.strip().upper()].append(dict(rec))

    summaries: dict[str, Any] = {}
    total = 0
    for q_name, items in by_type.items():
        items_sorted = deduplicate_and_sort_records(items)
        ordered = items_sorted if len(items_sorted) == len(items) else items
        total += len(ordered)
        latest = ordered[-1]
        previous = ordered[-2] if len(ordered) >= 2 else None
        latest_score = to_json_number(latest.get("score"), precision=2)
        prev_score = to_json_number(previous.get("score"), precision=2) if previous else None
        delta = (
            to_json_number(latest_score - prev_score, precision=2)
            if latest_score is not None and prev_score is not None
            else None
        )
        summaries[q_name] = {
            "count": len(ordered),
            "latest_score": latest_score,
            "latest_category": latest.get("category"),
            "previous_score": prev_score,
            "score_change": delta,
        }

    return {
        "total_completed": total,
        "by_questionnaire": summaries,
    }


def compute_detailed_behavioural_metrics(state: dict[str, Any]) -> dict[str, Any]:
    """Compute full descriptive, moving-average, trend, baseline, and pattern metrics."""
    mood_records = _preprocess_mood_history(state.get("mood_history"))
    behav_groups = _preprocess_behavioural_history(state.get("behavioural_history"))
    journal_summary = _analyse_journal_history(state.get("journal_history"))
    assessment_summary = _analyse_assessment_history(state.get("assessment_history"))
    feedback_summary = aggregate_feedback(state.get("feedback_history"))

    mood_scores = [r["mood_score"] for r in mood_records]
    avg_mood = compute_mean(mood_scores, precision=2)
    median_mood = compute_median(mood_scores, precision=2)
    min_mood, max_mood = compute_min_max(mood_scores, precision=None)
    std_mood = compute_std(mood_scores, sample=True, precision=2)
    score_dist = compute_frequency_distribution(mood_scores)
    emotion_dist = compute_frequency_distribution([r.get("emotion") for r in mood_records])

    trend_info = linear_regression_trend(mood_records, value_key="mood_score")
    ma_3_record = three_record_moving_average(mood_records, value_key="mood_score")
    ma_7_day = seven_day_moving_average(mood_records, value_key="mood_score")

    recent_mood, baseline_mood = _split_recent_and_baseline(mood_records, "mood_score", recent_days=7)
    mood_baseline = compare_baseline(recent_mood, baseline_mood)

    sleep_records = behav_groups["sleep_hours"]
    activity_records = behav_groups["activity_minutes"]
    stress_records = behav_groups["stress_level"]

    sleep_avg = compute_mean([r["value"] for r in sleep_records], precision=2)
    activity_avg = compute_mean([r["value"] for r in activity_records], precision=2)
    stress_avg = compute_mean([r["value"] for r in stress_records], precision=2)

    recent_sleep, base_sleep = _split_recent_and_baseline(sleep_records, "value", recent_days=7)
    sleep_baseline = compare_baseline(recent_sleep, base_sleep)

    recent_act, base_act = _split_recent_and_baseline(activity_records, "value", recent_days=7)
    activity_baseline = compare_baseline(recent_act, base_act)

    recent_stress, base_stress = _split_recent_and_baseline(stress_records, "value", recent_days=7)
    stress_baseline = compare_baseline(recent_stress, base_stress)

    patterns: list[str] = []
    insights: list[str] = []

    if avg_mood is not None:
        if trend_info["trend"] == "improving":
            patterns.append("mood_trend_improving")
            insights.append(
                f"Recorded mood scores show an upward trend (slope {trend_info['slope']} points/day across {trend_info['distinct_days']} days)."
            )
        elif trend_info["trend"] == "declining":
            patterns.append("mood_trend_declining")
            insights.append(
                f"Recorded mood scores show a downward trend (slope {trend_info['slope']} points/day across {trend_info['distinct_days']} days)."
            )
        elif trend_info["trend"] == "stable":
            patterns.append("mood_trend_stable")
            insights.append(
                f"Recorded mood scores remained relatively stable (average {avg_mood}/10 across {len(mood_records)} records)."
            )

    if std_mood is not None and std_mood >= 2.0:
        patterns.append("elevated_mood_variability")
        insights.append(
            f"Recorded mood variability is notable (sample standard deviation {std_mood} across {len(mood_records)} entries)."
        )

    if mood_baseline["difference"] is not None and mood_baseline["baseline_count"] >= 3:
        diff = mood_baseline["difference"]
        if diff <= -0.5:
            patterns.append("recent_mood_below_baseline")
            insights.append(
                f"Your recent 7-day average recorded mood ({mood_baseline['recent_mean']}) was lower than your earlier baseline ({mood_baseline['baseline_mean']})."
            )
        elif diff >= 0.5:
            patterns.append("recent_mood_above_baseline")
            insights.append(
                f"Your recent 7-day average recorded mood ({mood_baseline['recent_mean']}) was higher than your earlier baseline ({mood_baseline['baseline_mean']})."
            )

    if sleep_avg is not None:
        if sleep_avg < 6.5:
            patterns.append("short_average_sleep_duration")
        insights.append(
            f"Your average recorded sleep duration is {sleep_avg} hours across {len(sleep_records)} records."
        )

    mood_daily = _daily_means_by_date(mood_records, "mood_score")
    correlations: dict[str, float | None] = {}

    for label, recs, pos_pattern, neg_pattern, noun in [
        ("sleep_mood", sleep_records, "higher_sleep_associated_with_higher_mood", "higher_sleep_associated_with_lower_mood", "sleep duration"),
        ("activity_mood", activity_records, "higher_activity_associated_with_higher_mood", "higher_activity_associated_with_lower_mood", "activity duration"),
        ("stress_mood", stress_records, "higher_stress_associated_with_higher_mood", "higher_stress_associated_with_lower_mood", "recorded stress"),
    ]:
        other_daily = _daily_means_by_date(recs, "value")
        common_dates = sorted(set(mood_daily.keys()) & set(other_daily.keys()))
        r_val = pearson_correlation(
            [other_daily[d] for d in common_dates],
            [mood_daily[d] for d in common_dates],
            min_pairs=10,
        )
        correlations[label] = r_val
        if r_val is not None:
            if r_val >= 0.35:
                patterns.append(pos_pattern)
                insights.append(
                    f"On recorded days with higher {noun}, mood scores tended to be higher (r={r_val}). This is an observed association, not evidence of causation."
                )
            elif r_val <= -0.35:
                patterns.append(neg_pattern)
                insights.append(
                    f"On recorded days with higher {noun}, mood scores tended to be lower (r={r_val}). This is an observed association, not evidence of causation."
                )

    total_data_points = len(mood_records) + len(sleep_records) + len(activity_records) + len(stress_records)

    return {
        "average_mood": avg_mood,
        "median_mood": median_mood,
        "min_mood": min_mood,
        "max_mood": max_mood,
        "mood_std": std_mood,
        "mood_distribution": score_dist,
        "emotion_distribution": emotion_dist,
        "mood_trend": trend_info["trend"],
        "trend_details": trend_info,
        "moving_average_3_record": ma_3_record,
        "moving_average_7_day": ma_7_day,
        "mood_baseline": mood_baseline,
        "sleep_average": sleep_avg,
        "sleep_baseline": sleep_baseline,
        "activity_average": activity_avg,
        "activity_baseline": activity_baseline,
        "stress_average": stress_avg,
        "stress_baseline": stress_baseline,
        "correlations": correlations,
        "journal_summary": journal_summary,
        "assessment_summary": assessment_summary,
        "feedback_summary": {
            "total_records": feedback_summary["total_records"],
            "completed_count": feedback_summary["completed_count"],
            "completion_rate": feedback_summary["completion_rate"],
            "average_rating": feedback_summary["average_rating"],
        },
        "patterns": patterns,
        "insights": insights,
        "data_points": total_data_points,
        "mood_count": len(mood_records),
        "sleep_count": len(sleep_records),
        "activity_count": len(activity_records),
        "stress_count": len(stress_records),
    }


def run(state: dict[str, Any]) -> dict[str, Any]:
    """Execute the Behavioural Analysis Agent without mutating incoming state."""
    safe_state = state if isinstance(state, dict) else {}
    metrics = compute_detailed_behavioural_metrics(safe_state)

    if metrics["data_points"] == 0:
        return {
            "behavioural_result": {
                "average_mood": None,
                "mood_trend": "insufficient_data",
                "sleep_average": None,
                "patterns": [],
                "data_points": 0,
                "insights": [],
                "moving_average_series": [],
            }
        }

    return {
        "behavioural_result": {
            "average_mood": metrics["average_mood"],
            "mood_trend": metrics["mood_trend"],
            "sleep_average": metrics["sleep_average"],
            "patterns": metrics["patterns"],
            "data_points": metrics["data_points"],
            "insights": metrics["insights"],
            "moving_average_series": metrics["moving_average_7_day"],
        }
    }
