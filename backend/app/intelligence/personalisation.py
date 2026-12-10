"""Personalisation Agent for PSYNERGY AI.

Owned by Vedant (feat/vedant-intelligence).
Ranks candidate interventions using S = 0.35R + 0.30F + 0.20P + 0.15C,
selects response style, surfaces actual feedback-derived insights, and
enforces safety-first suppression when risk_result requires safety workflow.
"""

from __future__ import annotations

from typing import Any

from .recommendation_utils import (
    aggregate_feedback,
    is_safety_suppressed,
    rank_candidates,
)
from .scheduler import suggest_next_checkin

SUPPORTED_RESPONSE_STYLES = {"concise", "supportive", "reflective", "structured"}


def _select_response_style(preferences: dict[str, Any] | None, safety_active: bool) -> str:
    if safety_active:
        return "supportive"
    if not isinstance(preferences, dict):
        return "supportive"
    style = str(preferences.get("response_style", "supportive")).strip().lower()
    if style in SUPPORTED_RESPONSE_STYLES:
        return style
    return "supportive"


def _build_personalised_insights(
    behavioural_result: dict[str, Any] | None,
    feedback_summary: dict[str, Any],
    preferences: dict[str, Any] | None,
) -> list[str]:
    insights: list[str] = []

    if feedback_summary["total_records"] > 0:
        comp_rate = feedback_summary.get("completion_rate")
        avg_rating = feedback_summary.get("average_rating")
        if comp_rate is not None:
            pct = round(comp_rate * 100)
            insights.append(
                f"You have completed {feedback_summary['completed_count']} of {feedback_summary['total_records']} recorded activities ({pct}%)."
            )
        if avg_rating is not None:
            insights.append(
                f"Your average recorded activity feedback rating is {avg_rating}/5."
            )

    if isinstance(behavioural_result, dict):
        trend = behavioural_result.get("mood_trend")
        if trend and trend != "insufficient_data":
            insights.append(
                f"Personalisation reflects your recent recorded mood trend ({trend})."
            )

    if isinstance(preferences, dict):
        pref_cats = (
            preferences.get("preferred_intervention_categories")
            or preferences.get("preferred_categories")
            or preferences.get("preferred_activities")
        )
        if isinstance(pref_cats, list) and pref_cats:
            cats_text = ", ".join(str(c) for c in pref_cats[:3])
            insights.append(f"Recommendations prioritise your preferred categories: {cats_text}.")

    return insights


def run(state: dict[str, Any]) -> dict[str, Any]:
    """Execute the Personalisation Agent without mutating incoming state."""
    safe_state = state if isinstance(state, dict) else {}

    risk_result = safe_state.get("risk_result")
    safety_active = is_safety_suppressed(risk_result)
    preferences = safe_state.get("preferences") or {}
    response_style = _select_response_style(preferences, safety_active)

    if safety_active:
        return {
            "personalisation_result": {
                "response_style": response_style,
                "ranked_recommendations": [],
                "checkin_suggestion": None,
                "personalised_insights": [],
                "reason": "Ordinary recommendations and proactive check-in suggestions are suppressed because the safety workflow is active.",
            }
        }

    message = str(safe_state.get("message") or "")
    emotional_result = safe_state.get("emotional_result")
    behavioural_result = safe_state.get("behavioural_result")
    intervention_result = safe_state.get("intervention_result") or {}
    candidates = intervention_result.get("recommendations") or []
    feedback_history = safe_state.get("feedback_history") or []
    intervention_history = safe_state.get("intervention_history") or []

    recent_ids = {
        str(item.get("id") or item.get("intervention_id"))
        for item in intervention_history[-5:]
        if isinstance(item, dict) and (item.get("id") or item.get("intervention_id"))
    }

    ranked, _ = rank_candidates(
        candidates=candidates,
        message=message,
        emotional_result=emotional_result,
        behavioural_result=behavioural_result,
        preferences=preferences,
        feedback_history=feedback_history,
        recent_intervention_ids=recent_ids,
        top_k=3,
    )

    feedback_summary = aggregate_feedback(feedback_history)
    insights = _build_personalised_insights(behavioural_result, feedback_summary, preferences)
    checkin_suggestion = suggest_next_checkin(safe_state)

    if not candidates:
        reason = "No candidate interventions were provided; returning empty ranked list."
    elif feedback_summary["total_records"] == 0 and not preferences:
        reason = (
            "Ranked candidates using weighted scoring (0.35R + 0.30F + 0.20P + 0.15C) "
            "with neutral defaults due to limited user history."
        )
    else:
        reason = (
            "Ranked candidates using weighted scoring (0.35R + 0.30F + 0.20P + 0.15C) "
            "based on current context, historical feedback, preferences, and practical fit."
        )

    return {
        "personalisation_result": {
            "response_style": response_style,
            "ranked_recommendations": ranked,
            "checkin_suggestion": checkin_suggestion,
            "personalised_insights": insights,
            "reason": reason,
        }
    }
