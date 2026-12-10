"""Adaptive check-in scheduling and quiet-hours intelligence for PSYNERGY AI.

Owned by Vedant (feat/vedant-intelligence).
Calculates deterministic, timezone-aware, consent-respecting check-in
schedules without running background workers or accessing the database.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .statistics_utils import format_utc_timestamp, parse_utc_timestamp

SUPPORTED_FREQUENCIES = {"daily", "every_two_days", "weekly", "disabled"}

WEEKDAY_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_FALLBACK_OFFSETS: dict[str, timedelta] = {
    "UTC": timedelta(0),
    "GMT": timedelta(0),
    "ASIA/KOLKATA": timedelta(hours=5, minutes=30),
    "ASIA/CALCUTTA": timedelta(hours=5, minutes=30),
    "IST": timedelta(hours=5, minutes=30),
}


def resolve_timezone(tz_name: Any) -> tzinfo:
    """Resolve an IANA timezone name to tzinfo, falling back safely on invalid input."""
    if not isinstance(tz_name, str) or not tz_name.strip():
        return timezone.utc
    key = tz_name.strip()
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError):
        upper = key.upper()
        if upper in _FALLBACK_OFFSETS:
            return timezone(_FALLBACK_OFFSETS[upper], name=key)
        return timezone.utc


def _parse_hhmm(value: Any) -> time | None:
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError:
        return None
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return time(hour=hour, minute=minute)
    return None


def _time_in_interval(current: time, start: time, end: time) -> bool:
    """Check whether current time lies within [start, end), supporting overnight spans."""
    if start == end:
        return False
    if start < end:
        return start <= current < end
    return current >= start or current < end


def is_within_quiet_hours(timestamp: str | datetime, preferences: dict[str, Any]) -> bool:
    """Return True if timestamp falls within the user's configured quiet hours."""
    if not isinstance(preferences, dict):
        return False
    if preferences.get("quiet_hours_enabled") is False:
        return False

    start = _parse_hhmm(preferences.get("quiet_hours_start"))
    end = _parse_hhmm(preferences.get("quiet_hours_end"))
    if start is None or end is None:
        return False

    dt_utc = parse_utc_timestamp(timestamp)
    if dt_utc is None:
        return False

    tz = resolve_timezone(preferences.get("timezone"))
    local_dt = dt_utc.astimezone(tz)
    return _time_in_interval(local_dt.time().replace(second=0, microsecond=0), start, end)


def _defer_past_quiet_hours(local_dt: datetime, preferences: dict[str, Any]) -> datetime:
    """If local_dt is inside quiet hours, move it to quiet_hours_end."""
    if preferences.get("quiet_hours_enabled") is False:
        return local_dt
    start = _parse_hhmm(preferences.get("quiet_hours_start"))
    end = _parse_hhmm(preferences.get("quiet_hours_end"))
    if start is None or end is None:
        return local_dt

    current_t = local_dt.time().replace(second=0, microsecond=0)
    if not _time_in_interval(current_t, start, end):
        return local_dt

    candidate_date = local_dt.date()
    if start > end and current_t >= start:
        candidate_date = candidate_date + timedelta(days=1)

    tz = local_dt.tzinfo or timezone.utc
    return datetime.combine(candidate_date, end, tzinfo=tz)


def _has_pending_checkin(history: list[dict[str, Any]]) -> bool:
    for item in history or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "")).strip().lower()
        if status in {"pending", "scheduled", "available"}:
            return True
    return False


def _latest_checkin_dt(history: list[dict[str, Any]]) -> datetime | None:
    latest: datetime | None = None
    for item in history or []:
        if not isinstance(item, dict):
            continue
        dt = parse_utc_timestamp(
            item.get("completed_at") or item.get("scheduled_at") or item.get("timestamp")
        )
        if dt is not None and (latest is None or dt > latest):
            latest = dt
    return latest


def _count_consecutive_missed(history: list[dict[str, Any]]) -> int:
    timed: list[tuple[datetime, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        dt = parse_utc_timestamp(item.get("scheduled_at") or item.get("timestamp"))
        status = str(item.get("status", "")).strip().lower()
        if dt is not None and status:
            timed.append((dt, status))
    timed.sort(key=lambda x: x[0], reverse=True)
    missed = 0
    for _, status in timed:
        if status == "missed":
            missed += 1
        else:
            break
    return missed


def _is_consent_granted(preferences: dict[str, Any]) -> bool:
    if preferences.get("opted_out") is True:
        return False
    if preferences.get("notifications_enabled") is False:
        return False
    if "notification_consent" in preferences:
        return preferences.get("notification_consent") is True
    if "consent_granted" in preferences:
        return preferences.get("consent_granted") is True
    return preferences.get("notifications_enabled") is True


def calculate_next_checkin(
    preferences: dict[str, Any],
    history: list[dict[str, Any]],
    now: datetime | str | None = None,
) -> dict[str, Any] | None:
    """Calculate the next eligible UTC check-in suggestion or None if ineligible."""
    if not isinstance(preferences, dict) or not preferences:
        return None

    if not _is_consent_granted(preferences):
        return None

    raw_freq = preferences.get("notification_frequency") or preferences.get("checkin_frequency") or "disabled"
    frequency = str(raw_freq).strip().lower()
    if frequency not in SUPPORTED_FREQUENCIES or frequency == "disabled":
        return None

    if _has_pending_checkin(history):
        return None

    now_utc = parse_utc_timestamp(now) if now is not None else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    tz = resolve_timezone(preferences.get("timezone"))
    now_local = now_utc.astimezone(tz)

    preferred_time = _parse_hhmm(preferences.get("preferred_checkin_time")) or time(9, 0)
    cadence_days = {"daily": 1, "every_two_days": 2, "weekly": 7}[frequency]

    latest_dt = _latest_checkin_dt(history)
    if latest_dt is not None:
        latest_local = latest_dt.astimezone(tz)
        target_date = latest_local.date() + timedelta(days=cadence_days)
    else:
        target_date = now_local.date()

    candidate_local = datetime.combine(target_date, preferred_time, tzinfo=tz)

    if frequency == "weekly":
        pref_day_raw = str(preferences.get("preferred_weekday", "")).strip().lower()
        if pref_day_raw in WEEKDAY_MAP:
            target_wd = WEEKDAY_MAP[pref_day_raw]
            days_ahead = (target_wd - candidate_local.weekday()) % 7
            candidate_local = candidate_local + timedelta(days=days_ahead)

    while candidate_local <= now_local:
        candidate_local = candidate_local + timedelta(days=cadence_days)

    candidate_local = _defer_past_quiet_hours(candidate_local, preferences)
    while candidate_local <= now_local:
        candidate_local = candidate_local + timedelta(days=cadence_days)
        candidate_local = _defer_past_quiet_hours(candidate_local, preferences)

    scheduled_utc = candidate_local.astimezone(timezone.utc)
    checkin_type = {
        "daily": "daily_mood",
        "every_two_days": "periodic_checkin",
        "weekly": "weekly_reflection",
    }[frequency]

    return {
        "should_schedule": True,
        "scheduled_at": format_utc_timestamp(scheduled_utc),
        "checkin_type": checkin_type,
        "message": "Would you like to take a moment to check in with yourself?",
        "reason": f"User has enabled {frequency.replace('_', ' ')} check-ins.",
    }


def suggest_next_checkin(state: dict[str, Any]) -> dict[str, Any] | None:
    """Suggest the next authorised check-in from shared orchestrator state."""
    if not isinstance(state, dict):
        return None
    prefs = dict(state.get("preferences") or {})
    profile = state.get("user_profile") or {}
    if not prefs.get("timezone") and isinstance(profile, dict) and profile.get("timezone"):
        prefs["timezone"] = profile["timezone"]

    history = state.get("checkin_history") or []
    now = state.get("now")

    suggestion = calculate_next_checkin(prefs, history, now=now)
    if suggestion is None:
        return None

    missed_streak = _count_consecutive_missed(history)
    if missed_streak >= 3:
        suggestion["reason"] = (
            f"{suggestion['reason']} Note: {missed_streak} recent check-ins were missed; "
            "you may consider reducing reminder frequency in settings."
        )
    return suggestion
