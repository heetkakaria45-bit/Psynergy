"""Shared LangGraph State definition for PSYNERGY AI."""

from __future__ import annotations

from typing import Any, TypedDict
from uuid import uuid4


class PsynergyState(TypedDict, total=False):
    """Typed shared state passed through the central LangGraph StateGraph."""

    request_id: str
    user_id: str
    conversation_id: str | None

    input_type: str
    message: str

    conversation_history: list[dict[str, Any]]
    user_profile: dict[str, Any]
    preferences: dict[str, Any]

    mood_history: list[dict[str, Any]]
    journal_history: list[dict[str, Any]]
    assessment_history: list[dict[str, Any]]
    behavioural_history: list[dict[str, Any]]
    intervention_history: list[dict[str, Any]]
    feedback_history: list[dict[str, Any]]
    checkin_history: list[dict[str, Any]]

    assessment_input: dict[str, Any] | None
    voice_input: dict[str, Any] | None

    emotional_result: dict[str, Any]
    assessment_result: dict[str, Any]
    behavioural_result: dict[str, Any]
    voice_result: dict[str, Any]
    risk_result: dict[str, Any]
    intervention_result: dict[str, Any]
    personalisation_result: dict[str, Any]

    retrieved_resources: list[dict[str, Any]]
    final_response: str

    safety_required: bool
    degraded_mode: bool

    agents_executed: list[str]
    errors: list[dict[str, Any]]


def create_initial_state(
    *,
    request_id: str | None = None,
    user_id: str = "",
    conversation_id: str | None = None,
    input_type: str = "text",
    message: str = "",
    assessment_input: dict[str, Any] | None = None,
    voice_input: dict[str, Any] | None = None,
) -> PsynergyState:
    """Create a complete initial PsynergyState with safe defaults."""
    return PsynergyState(
        request_id=request_id or str(uuid4()),
        user_id=user_id,
        conversation_id=conversation_id,
        input_type=input_type,
        message=message,
        conversation_history=[],
        user_profile={},
        preferences={},
        mood_history=[],
        journal_history=[],
        assessment_history=[],
        behavioural_history=[],
        intervention_history=[],
        feedback_history=[],
        checkin_history=[],
        assessment_input=assessment_input,
        voice_input=voice_input,
        emotional_result={},
        assessment_result={},
        behavioural_result={},
        voice_result={},
        risk_result={},
        intervention_result={},
        personalisation_result={},
        retrieved_resources=[],
        final_response="",
        safety_required=False,
        degraded_mode=False,
        agents_executed=[],
        errors=[],
    )
