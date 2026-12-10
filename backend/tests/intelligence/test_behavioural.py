"""Unit tests for Behavioural Analysis Agent and statistical utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.contracts.schemas import BehaviouralResult
from app.intelligence.behavioural import compute_detailed_behavioural_metrics, run
from app.intelligence.statistics_utils import (
    compute_mean,
    compute_median,
    compute_std,
    linear_regression_trend,
    pearson_correlation,
    seven_day_moving_average,
    three_record_moving_average,
)


def test_empty_history():
    result = run({})
    validated = BehaviouralResult(**result["behavioural_result"])
    assert validated.average_mood is None
    assert validated.mood_trend == "insufficient_data"
    assert validated.sleep_average is None
    assert validated.data_points == 0


def test_invalid_values_and_duplicate_records():
    state = {
        "mood_history": [
            {"id": "m1", "mood_score": 6, "emotion": "calm", "timestamp": "2026-12-01T10:00:00Z"},
            {"id": "m1", "mood_score": 9, "emotion": "happy", "timestamp": "2026-12-01T10:00:00Z"},
            {"id": "m2", "mood_score": 15, "emotion": "invalid", "timestamp": "2026-12-02T10:00:00Z"},
            {"id": "m3", "mood_score": 0, "emotion": "invalid", "timestamp": "2026-12-03T10:00:00Z"},
            {"id": "m4", "mood_score": 8, "emotion": "good", "timestamp": "bad-timestamp"},
            {"id": "m5", "mood_score": 8, "emotion": "good", "timestamp": "2026-12-04T10:00:00Z"},
        ],
        "behavioural_history": [
            {"id": "b1", "record_type": "sleep_hours", "value": 7.5, "timestamp": "2026-12-01T08:00:00Z"},
            {"id": "b2", "record_type": "sleep_hours", "value": -2.0, "timestamp": "2026-12-02T08:00:00Z"},
            {"id": "b3", "record_type": "stress_level", "value": 0.0, "timestamp": "2026-12-03T08:00:00Z"},
        ],
    }
    res = run(state)["behavioural_result"]
    BehaviouralResult(**res)
    assert res["average_mood"] == 7.0
    assert res["sleep_average"] == 7.5
    assert res["data_points"] == 3


def test_descriptive_statistics_exact():
    vals = [4, 6, 8, 8, 9]
    assert compute_mean(vals) == 7.0
    assert compute_median(vals) == 8.0
    assert compute_std(vals, sample=True) == 2.0
    assert compute_std([5], sample=True) is None


def test_moving_averages():
    records = [
        {"id": "1", "mood_score": 4, "timestamp": "2026-12-01T09:00:00Z"},
        {"id": "2", "mood_score": 6, "timestamp": "2026-12-01T21:00:00Z"},
        {"id": "3", "mood_score": 8, "timestamp": "2026-12-03T10:00:00Z"},
        {"id": "4", "mood_score": 6, "timestamp": "2026-12-05T10:00:00Z"},
    ]
    ma3 = three_record_moving_average(records)
    assert len(ma3) == 2
    assert ma3[0]["moving_average"] == 6.0
    assert ma3[0]["window_type"] == "three_record"
    assert ma3[1]["moving_average"] == 6.67

    ma7 = seven_day_moving_average(records)
    assert len(ma7) == 3
    assert ma7[0]["mood"] == 5.0
    assert ma7[1]["moving_average"] == 6.5
    assert ma7[2]["moving_average"] == 6.33


def test_trend_detection_improving_declining_stable_insufficient():
    improving = [
        {"id": f"i{d}", "mood_score": 3 + d, "timestamp": f"2026-12-0{d}T10:00:00Z"}
        for d in range(1, 7)
    ]
    assert linear_regression_trend(improving)["trend"] == "improving"

    declining = [
        {"id": f"d{d}", "mood_score": 9 - d, "timestamp": f"2026-12-0{d}T10:00:00Z"}
        for d in range(1, 7)
    ]
    assert linear_regression_trend(declining)["trend"] == "declining"

    stable = [
        {"id": f"s{d}", "mood_score": 6, "timestamp": f"2026-12-0{d}T10:00:00Z"}
        for d in range(1, 7)
    ]
    assert linear_regression_trend(stable)["trend"] == "stable"

    insufficient = improving[:3]
    assert linear_regression_trend(insufficient)["trend"] == "insufficient_data"


def test_irregular_timestamps_and_baseline_comparison():
    state = {
        "mood_history": [
            {"id": "1", "mood_score": 8, "timestamp": "2026-11-20T10:00:00Z"},
            {"id": "2", "mood_score": 8, "timestamp": "2026-11-22T10:00:00Z"},
            {"id": "3", "mood_score": 7, "timestamp": "2026-11-25T10:00:00Z"},
            {"id": "4", "mood_score": 5, "timestamp": "2026-12-05T10:00:00Z"},
            {"id": "5", "mood_score": 4, "timestamp": "2026-12-08T10:00:00Z"},
            {"id": "6", "mood_score": 5, "timestamp": "2026-12-10T10:00:00Z"},
        ]
    }
    original = json.dumps(state, sort_keys=True)
    metrics = compute_detailed_behavioural_metrics(state)
    assert json.dumps(state, sort_keys=True) == original
    assert metrics["mood_baseline"]["baseline_mean"] == 7.67
    assert metrics["mood_baseline"]["recent_mean"] == 4.67
    assert metrics["mood_baseline"]["difference"] == -3.0
    assert "recent_mood_below_baseline" in metrics["patterns"]


def test_insufficient_correlation_data():
    assert pearson_correlation([1, 2, 3], [2, 4, 6], min_pairs=10) is None
    assert pearson_correlation([5] * 12, list(range(12)), min_pairs=10) is None
