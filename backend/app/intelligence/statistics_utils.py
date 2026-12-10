"""Reusable statistical and preprocessing utilities for PSYNERGY AI.

All functions handle missing, malformed, and insufficient data gracefully,
returning plain Python JSON-serialisable types without NaN or Infinity.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

SUPPORTED_BEHAVIOURAL_TYPES = {
    "sleep_hours": (0.0, 24.0),
    "activity_minutes": (0.0, 1440.0),
    "stress_level": (1.0, 10.0),
}


def to_json_number(value: Any, precision: int | None = 2) -> int | float | None:
    """Convert numeric or NumPy scalar values into JSON-safe Python numbers."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if precision is not None:
        num = round(num, precision)
    if isinstance(value, (int, np.integer)) and precision is None:
        return int(num)
    return float(num)


def safe_divide(
    numerator: float | int | None,
    denominator: float | int | None,
    precision: int | None = 4,
) -> float | None:
    """Divide safely, returning None when denominator is zero or inputs are invalid."""
    num = to_json_number(numerator, precision=None)
    den = to_json_number(denominator, precision=None)
    if num is None or den is None or den == 0.0:
        return None
    return to_json_number(num / den, precision=precision)


def validate_mood_score(value: Any) -> int | None:
    """Validate mood score as an integer in [1, 10]."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        value = int(value)
    elif isinstance(value, (int, np.integer)):
        value = int(value)
    else:
        return None
    if 1 <= value <= 10:
        return value
    return None


def validate_behavioural_value(record_type: Any, value: Any) -> float | None:
    """Validate behavioural record value against frozen contract bounds."""
    if record_type not in SUPPORTED_BEHAVIOURAL_TYPES:
        return None
    num = to_json_number(value, precision=None)
    if num is None:
        return None
    low, high = SUPPORTED_BEHAVIOURAL_TYPES[record_type]
    if low <= num <= high:
        return float(num)
    return None


def parse_utc_timestamp(ts: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp or datetime into a UTC-aware datetime."""
    if ts is None:
        return None
    if isinstance(ts, datetime):
        dt = ts
    elif isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
    else:
        return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as UTC ISO-8601 string with trailing Z."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def deduplicate_and_sort_records(
    records: list[dict[str, Any]] | None,
    id_key: str = "id",
    ts_key: str = "timestamp",
) -> list[dict[str, Any]]:
    """Filter records with valid timestamps, deduplicate by id, and sort chronologically."""
    if not records:
        return []

    seen_ids: set[str] = set()
    valid_items: list[tuple[datetime, int, dict[str, Any]]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        dt = parse_utc_timestamp(rec.get(ts_key))
        if dt is None:
            continue
        rec_id = rec.get(id_key)
        if isinstance(rec_id, str) and rec_id.strip():
            norm_id = rec_id.strip()
            if norm_id in seen_ids:
                continue
            seen_ids.add(norm_id)
        item = dict(rec)
        item["_parsed_dt"] = dt
        valid_items.append((dt, idx, item))

    valid_items.sort(key=lambda pair: (pair[0], pair[1]))
    return [pair[2] for pair in valid_items]


def group_by_date(
    records: list[dict[str, Any]],
    ts_key: str = "timestamp",
) -> dict[str, list[dict[str, Any]]]:
    """Group chronologically valid records by UTC calendar date (YYYY-MM-DD)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        dt = rec.get("_parsed_dt") or parse_utc_timestamp(rec.get(ts_key))
        if dt is None:
            continue
        grouped[dt.strftime("%Y-%m-%d")].append(rec)
    return dict(sorted(grouped.items()))


def filter_by_period(
    records: list[dict[str, Any]],
    days: int,
    reference_time: datetime | None = None,
    ts_key: str = "timestamp",
) -> list[dict[str, Any]]:
    """Filter records to the trailing [reference_time - days, reference_time] window."""
    if not records or days <= 0:
        return []
    ref = reference_time or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    cutoff = ref - timedelta(days=days)
    filtered: list[dict[str, Any]] = []
    for rec in records:
        dt = rec.get("_parsed_dt") or parse_utc_timestamp(rec.get(ts_key))
        if dt is not None and cutoff <= dt <= ref:
            filtered.append(rec)
    return filtered


def compute_mean(values: list[float | int], precision: int = 2) -> float | None:
    """Compute arithmetic mean, returning None for empty lists."""
    clean = [to_json_number(v, precision=None) for v in values]
    valid = [v for v in clean if v is not None]
    if not valid:
        return None
    return to_json_number(float(np.mean(valid)), precision=precision)


def compute_median(values: list[float | int], precision: int = 2) -> float | None:
    """Compute median, returning None for empty lists."""
    clean = [to_json_number(v, precision=None) for v in values]
    valid = [v for v in clean if v is not None]
    if not valid:
        return None
    return to_json_number(float(np.median(valid)), precision=precision)


def compute_std(
    values: list[float | int],
    sample: bool = True,
    precision: int = 2,
) -> float | None:
    """Compute standard deviation (sample ddof=1 by default)."""
    clean = [to_json_number(v, precision=None) for v in values]
    valid = [v for v in clean if v is not None]
    ddof = 1 if sample else 0
    if len(valid) <= ddof:
        return None
    return to_json_number(float(np.std(valid, ddof=ddof)), precision=precision)


def compute_min_max(
    values: list[float | int],
    precision: int | None = 2,
) -> tuple[float | int | None, float | int | None]:
    """Return (min, max) of valid numeric values, or (None, None) if empty."""
    clean = [to_json_number(v, precision=None) for v in values]
    valid = [v for v in clean if v is not None]
    if not valid:
        return None, None
    return (
        to_json_number(min(valid), precision=precision),
        to_json_number(max(valid), precision=precision),
    )


def compute_frequency_distribution(values: list[Any]) -> dict[str, int]:
    """Count frequency of non-empty discrete values."""
    counts: dict[str, int] = {}
    for val in values:
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        key = str(val).strip()
        counts[key] = counts.get(key, 0) + 1
    return counts


def three_record_moving_average(
    records: list[dict[str, Any]],
    value_key: str = "mood_score",
    ts_key: str = "timestamp",
) -> list[dict[str, Any]]:
    """Compute a 3-record moving average over consecutive valid records."""
    valid_points: list[tuple[datetime, float]] = []
    for rec in records:
        dt = rec.get("_parsed_dt") or parse_utc_timestamp(rec.get(ts_key))
        val = to_json_number(rec.get(value_key), precision=None)
        if dt is not None and val is not None:
            valid_points.append((dt, val))

    if len(valid_points) < 3:
        return []

    series: list[dict[str, Any]] = []
    for i in range(2, len(valid_points)):
        window = [valid_points[i - 2][1], valid_points[i - 1][1], valid_points[i][1]]
        dt, current_val = valid_points[i]
        series.append(
            {
                "timestamp": format_utc_timestamp(dt),
                "date": dt.strftime("%Y-%m-%d"),
                "value": to_json_number(current_val, precision=2),
                "moving_average": to_json_number(sum(window) / 3.0, precision=2),
                "window_type": "three_record",
            }
        )
    return series


def seven_day_moving_average(
    records: list[dict[str, Any]],
    value_key: str = "mood_score",
    ts_key: str = "timestamp",
) -> list[dict[str, Any]]:
    """Compute a 7-calendar-day rolling average from daily mean values."""
    daily_buckets: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        dt = rec.get("_parsed_dt") or parse_utc_timestamp(rec.get(ts_key))
        val = to_json_number(rec.get(value_key), precision=None)
        if dt is not None and val is not None:
            daily_buckets[dt.strftime("%Y-%m-%d")].append(val)

    if not daily_buckets:
        return []

    sorted_days = sorted(daily_buckets.keys())
    day_means = {day: float(np.mean(daily_buckets[day])) for day in sorted_days}
    day_dates = {day: datetime.strptime(day, "%Y-%m-%d").date() for day in sorted_days}

    series: list[dict[str, Any]] = []
    for day in sorted_days:
        current_date = day_dates[day]
        cutoff_date = current_date - timedelta(days=6)
        window_vals = [
            day_means[d]
            for d in sorted_days
            if cutoff_date <= day_dates[d] <= current_date
        ]
        daily_mean = to_json_number(day_means[day], precision=2)
        series.append(
            {
                "date": day,
                "mood": daily_mean,
                "mood_score": daily_mean,
                "moving_average": to_json_number(float(np.mean(window_vals)), precision=2),
            }
        )
    return series


def linear_regression_trend(
    records: list[dict[str, Any]],
    value_key: str = "mood_score",
    ts_key: str = "timestamp",
    min_points: int = 5,
    min_distinct_days: int = 4,
    improving_threshold: float = 0.10,
    declining_threshold: float = -0.10,
) -> dict[str, Any]:
    """Detect mood trend via ordinary least-squares regression over elapsed days."""
    points: list[tuple[datetime, float]] = []
    for rec in records:
        dt = rec.get("_parsed_dt") or parse_utc_timestamp(rec.get(ts_key))
        val = to_json_number(rec.get(value_key), precision=None)
        if dt is not None and val is not None:
            points.append((dt, val))

    points.sort(key=lambda item: item[0])
    distinct_days = len({dt.strftime("%Y-%m-%d") for dt, _ in points})

    if len(points) < min_points or distinct_days < min_distinct_days:
        return {
            "trend": "insufficient_data",
            "slope": None,
            "intercept": None,
            "data_points": len(points),
            "distinct_days": distinct_days,
        }

    t0 = points[0][0]
    x = np.array([(dt - t0).total_seconds() / 86400.0 for dt, _ in points], dtype=float)
    y = np.array([val for _, val in points], dtype=float)

    if float(np.var(x)) == 0.0:
        return {
            "trend": "insufficient_data",
            "slope": None,
            "intercept": None,
            "data_points": len(points),
            "distinct_days": distinct_days,
        }

    slope, intercept = np.polyfit(x, y, 1)
    slope_val = float(slope)
    if slope_val > improving_threshold:
        trend = "improving"
    elif slope_val < declining_threshold:
        trend = "declining"
    else:
        trend = "stable"

    return {
        "trend": trend,
        "slope": to_json_number(slope_val, precision=4),
        "intercept": to_json_number(float(intercept), precision=4),
        "data_points": len(points),
        "distinct_days": distinct_days,
    }


def compare_baseline(
    recent_values: list[float | int],
    baseline_values: list[float | int],
) -> dict[str, float | int | None]:
    """Compare a recent observation window against a separate historical baseline."""
    recent_mean = compute_mean(recent_values, precision=2)
    baseline_mean = compute_mean(baseline_values, precision=2)
    baseline_std = compute_std(baseline_values, sample=True, precision=4)

    difference: float | None = None
    z_score: float | None = None
    if recent_mean is not None and baseline_mean is not None:
        difference = to_json_number(recent_mean - baseline_mean, precision=2)
        if baseline_std is not None and baseline_std > 0:
            z_score = to_json_number((recent_mean - baseline_mean) / baseline_std, precision=2)

    return {
        "recent_mean": recent_mean,
        "baseline_mean": baseline_mean,
        "baseline_std": to_json_number(baseline_std, precision=2) if baseline_std is not None else None,
        "difference": difference,
        "z_score": z_score,
        "recent_count": len([v for v in recent_values if to_json_number(v, None) is not None]),
        "baseline_count": len([v for v in baseline_values if to_json_number(v, None) is not None]),
    }


def pearson_correlation(
    x_values: list[float | int],
    y_values: list[float | int],
    min_pairs: int = 10,
) -> float | None:
    """Calculate Pearson correlation coefficient r when sufficient non-constant pairs exist."""
    pairs: list[tuple[float, float]] = []
    for x_raw, y_raw in zip(x_values, y_values):
        x_val = to_json_number(x_raw, precision=None)
        y_val = to_json_number(y_raw, precision=None)
        if x_val is not None and y_val is not None:
            pairs.append((x_val, y_val))

    if len(pairs) < min_pairs:
        return None

    x_arr = np.array([p[0] for p in pairs], dtype=float)
    y_arr = np.array([p[1] for p in pairs], dtype=float)

    if float(np.std(x_arr)) == 0.0 or float(np.std(y_arr)) == 0.0:
        return None

    corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
    return to_json_number(corr, precision=3)
