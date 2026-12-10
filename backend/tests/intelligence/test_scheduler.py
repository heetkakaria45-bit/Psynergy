"""Unit tests for adaptive scheduling and quiet-hours enforcement."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.intelligence.scheduler import (
    calculate_next_checkin,
    is_within_quiet_hours,
    suggest_next_checkin,
)


def test_disabled_and_missing_consent():
    assert calculate_next_checkin({}, [], now="2026-12-10T10:00:00Z") is None
    assert (
        calculate_next_checkin(
            {"notification_consent": False, "notification_frequency": "daily"},
            [],
            now="2026-12-10T10:00:00Z",
        )
        is None
    )
    assert (
        calculate_next_checkin(
            {"notification_consent": True, "notifications_enabled": False, "notification_frequency": "daily"},
            [],
            now="2026-12-10T10:00:00Z",
        )
        is None
    )
    assert (
        calculate_next_checkin(
            {"notification_consent": True, "notification_frequency": "disabled"},
            [],
            now="2026-12-10T10:00:00Z",
        )
        is None
    )


def test_daily_every_two_days_weekly():
    base_prefs = {
        "notification_consent": True,
        "notifications_enabled": True,
        "timezone": "UTC",
        "preferred_checkin_time": "09:00",
    }
    history = [{"id": "c1", "status": "completed", "completed_at": "2026-12-10T09:00:00Z"}]
    now_dt = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)

    daily = calculate_next_checkin({**base_prefs, "notification_frequency": "daily"}, history, now=now_dt)
    assert daily["should_schedule"] is True
    assert daily["scheduled_at"] == "2026-12-11T09:00:00Z"

    two_days = calculate_next_checkin({**base_prefs, "notification_frequency": "every_two_days"}, history, now=now_dt)
    assert two_days["scheduled_at"] == "2026-12-12T09:00:00Z"

    weekly = calculate_next_checkin({**base_prefs, "notification_frequency": "weekly"}, history, now=now_dt)
    assert weekly["scheduled_at"] == "2026-12-17T09:00:00Z"


def test_overnight_quiet_hours_and_timezone_conversion():
    prefs = {
        "notification_consent": True,
        "timezone": "Asia/Kolkata",
        "preferred_checkin_time": "23:00",
        "quiet_hours_enabled": True,
        "quiet_hours_start": "22:00",
        "quiet_hours_end": "08:00",
        "notification_frequency": "daily",
    }
    assert is_within_quiet_hours("2026-12-10T17:30:00Z", prefs) is True
    assert is_within_quiet_hours("2026-12-10T04:30:00Z", prefs) is False

    res = calculate_next_checkin(prefs, [], now="2026-12-10T10:00:00Z")
    assert res["scheduled_at"] == "2026-12-11T02:30:00Z"


def test_duplicate_prevention_for_pending_checkins():
    prefs = {"notification_consent": True, "notification_frequency": "daily", "timezone": "UTC"}
    history = [{"id": "c1", "status": "pending", "scheduled_at": "2026-12-11T09:00:00Z"}]
    assert calculate_next_checkin(prefs, history, now="2026-12-10T10:00:00Z") is None


def test_invalid_timezone_and_missed_streak_note():
    prefs = {
        "notification_consent": True,
        "notification_frequency": "daily",
        "timezone": "Invalid/Zone",
        "preferred_checkin_time": "10:00",
    }
    history = [
        {"id": "1", "status": "missed", "scheduled_at": "2026-12-07T10:00:00Z"},
        {"id": "2", "status": "missed", "scheduled_at": "2026-12-08T10:00:00Z"},
        {"id": "3", "status": "missed", "scheduled_at": "2026-12-09T10:00:00Z"},
    ]
    suggestion = suggest_next_checkin(
        {"preferences": prefs, "checkin_history": history, "now": "2026-12-10T08:00:00Z"}
    )
    assert suggestion is not None
    assert suggestion["scheduled_at"] == "2026-12-10T10:00:00Z"
    assert "missed" in suggestion["reason"].lower()
