"""Agent 5: Risk Detection Agent (deterministic safety screening + contextual checks)."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from app.ai import llm
from app.ai.nlp_utils import (
    find_phrase_matches,
    has_third_person_or_hypothetical_framing,
    normalise_text,
)
from app.contracts.schemas import RiskResult

URGENT_PHRASES: tuple[str, ...] = (
    "kill myself",
    "end my life",
    "end it all",
    "want to die",
    "wanna die",
    "going to die",
    "commit suicide",
    "suicidal",
    "suicide",
    "hurt myself",
    "harm myself",
    "self harm",
    "self-harm",
    "cut myself",
    "overdose",
    "better off dead",
    "no reason to live",
    "not worth living",
    "take my own life",
)

SAFETY_REVIEW_PHRASES: tuple[str, ...] = (
    "can't go on",
    "cannot go on",
    "give up on everything",
    "disappear forever",
    "wish i wasn't here",
    "wish i were not here",
    "wish i wasn t here",
    "don't want to wake up",
    "do not want to wake up",
    "everyone would be better without me",
    "i am a burden to everyone",
    "no way out",
    "can't take this anymore",
    "cannot take this anymore",
    "nothing matters anymore",
)

ADDITIONAL_SUPPORT_PHRASES: tuple[str, ...] = (
    "panic attack",
    "having a panic",
    "can't cope",
    "cannot cope",
    "completely hopeless",
    "falling apart",
    "breaking down",
    "crying every day",
    "can't stop crying",
    "cannot stop crying",
    "feel completely empty",
)


class _GeminiRiskDisambiguation(BaseModel):
    concerning_first_person: bool
    ambiguous: bool
    summary: str = ""


def _extract_texts_to_screen(state: dict[str, Any]) -> tuple[str, str]:
    """Extract primary message/transcript and optional latest journal entry text."""
    primary = normalise_text(state.get("message", ""))
    if not primary:
        voice_result = state.get("voice_result")
        if isinstance(voice_result, dict):
            primary = normalise_text(voice_result.get("transcript", ""))

    journal_text = ""
    if state.get("input_type") == "journal":
        journal_history = state.get("journal_history")
        if isinstance(journal_history, list) and journal_history:
            latest = journal_history[-1]
            if isinstance(latest, dict):
                journal_text = normalise_text(latest.get("content", ""))

    return primary, journal_text


def _has_assessment_safety_flag(state: dict[str, Any]) -> tuple[bool, list[str]]:
    indicators: list[str] = []
    assessment_result = state.get("assessment_result")
    if isinstance(assessment_result, dict) and assessment_result.get("safety_review_required") is True:
        q_name = assessment_result.get("questionnaire", "assessment")
        indicators.append(f"assessment_safety_flag:{q_name}")

    assessment_input = state.get("assessment_input")
    if isinstance(assessment_input, dict):
        q_code = str(assessment_input.get("questionnaire", "")).strip().upper()
        answers = assessment_input.get("answers")
        if q_code == "PHQ-9" and isinstance(answers, list) and len(answers) >= 9:
            item9 = answers[8]
            if isinstance(item9, int) and item9 > 0:
                indicators.append("phq9_item9_positive")

    return bool(indicators), indicators


def _maybe_disambiguate_with_gemini(text: str, uncertain_indicators: list[str]) -> bool | None:
    """Optionally ask Gemini whether ambiguous phrasing reflects active personal distress.

    Returns True if concerning, False if clearly benign/contextual, or None if unavailable/failed.
    """
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return None
    prompt = (
        "Assess whether this message expresses personal distress or potential self-harm/safety concern "
        "rather than a purely hypothetical, academic, or third-person quote. Do not diagnose.\n\n"
        f"Message: {text}\nIndicators: {', '.join(uncertain_indicators)}"
    )
    res = llm.generate_structured(prompt, schema=_GeminiRiskDisambiguation)
    if not res["success"] or not isinstance(res["content"], dict):
        return None
    if res["content"].get("ambiguous"):
        return True
    return bool(res["content"].get("concerning_first_person"))


def run(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run Agent 5 (Risk Detection Agent) without mutating incoming state."""
    safe_state = state if isinstance(state, dict) else {}
    primary_text, journal_text = _extract_texts_to_screen(safe_state)
    combined_text = " ".join(part for part in (primary_text, journal_text) if part).strip()

    assessment_flagged, assessment_indicators = _has_assessment_safety_flag(safe_state)

    indicators: list[str] = list(assessment_indicators)
    active_urgent: list[str] = []
    active_review: list[str] = []
    ambiguous_hits: list[str] = []
    support_hits: list[str] = []
    negated_or_quoted_only = False

    if combined_text:
        third_person_framed = has_third_person_or_hypothetical_framing(combined_text)

        for match in find_phrase_matches(combined_text, URGENT_PHRASES):
            if match["negated"]:
                indicators.append(f"negated_urgent_mention:{match['phrase']}")
                negated_or_quoted_only = True
            elif match["quoted"] or third_person_framed:
                indicators.append(f"contextual_urgent_mention:{match['phrase']}")
                negated_or_quoted_only = True
            else:
                active_urgent.append(match["phrase"])
                indicators.append(f"explicit_indicator:{match['phrase']}")

        for match in find_phrase_matches(combined_text, SAFETY_REVIEW_PHRASES):
            if match["negated"]:
                indicators.append(f"negated_review_mention:{match['phrase']}")
                negated_or_quoted_only = True
            elif match["quoted"] or third_person_framed:
                indicators.append(f"contextual_review_mention:{match['phrase']}")
                ambiguous_hits.append(match["phrase"])
            else:
                active_review.append(match["phrase"])
                indicators.append(f"concerning_indicator:{match['phrase']}")

        for match in find_phrase_matches(combined_text, ADDITIONAL_SUPPORT_PHRASES):
            if not match["negated"] and not match["quoted"]:
                support_hits.append(match["phrase"])
                indicators.append(f"distress_indicator:{match['phrase']}")

    # Deduplicate indicators preserving order
    dedup_indicators = list(dict.fromkeys(indicators))

    # Determine routing decision with strict safety precedence
    if active_urgent:
        result = RiskResult(
            level="urgent",
            indicators=dedup_indicators,
            safety_required=True,
            recommended_action="urgent_safety_escalation",
            uncertain=False,
        )
        return {"risk_result": result.model_dump()}

    if active_review or assessment_flagged:
        uncertain = bool(active_review and not assessment_flagged and len(active_review) == 1)
        result = RiskResult(
            level="safety_review",
            indicators=dedup_indicators,
            safety_required=True,
            recommended_action="initiate_safety_review",
            uncertain=uncertain,
        )
        return {"risk_result": result.model_dump()}

    # Handle ambiguous contextual mentions conservatively (never override to routine on LLM failure)
    if ambiguous_hits:
        llm_decision = _maybe_disambiguate_with_gemini(combined_text, ambiguous_hits)
        if llm_decision is False and not support_hits:
            result = RiskResult(
                level="routine",
                indicators=dedup_indicators,
                safety_required=False,
                recommended_action="continue_support",
                uncertain=False,
            )
            return {"risk_result": result.model_dump()}

        # Conservative safety fallback if LLM is unavailable or flags uncertainty
        result = RiskResult(
            level="safety_review",
            indicators=dedup_indicators,
            safety_required=True,
            recommended_action="initiate_safety_review",
            uncertain=True,
        )
        return {"risk_result": result.model_dump()}

    if support_hits:
        result = RiskResult(
            level="additional_support",
            indicators=dedup_indicators,
            safety_required=False,
            recommended_action="offer_support_resources",
            uncertain=False,
        )
        return {"risk_result": result.model_dump()}

    # Check non-crisis elevated assessment category without safety flag
    assessment_result = safe_state.get("assessment_result")
    if isinstance(assessment_result, dict):
        cat = str(assessment_result.get("category", "")).strip().lower()
        if cat in {"moderately_severe", "severe"}:
            result = RiskResult(
                level="additional_support",
                indicators=dedup_indicators + [f"assessment_category:{cat}"],
                safety_required=False,
                recommended_action="offer_support_resources",
                uncertain=False,
            )
            return {"risk_result": result.model_dump()}

    result = RiskResult(
        level="routine",
        indicators=dedup_indicators,
        safety_required=False,
        recommended_action="continue_support",
        uncertain=False if not negated_or_quoted_only else False,
    )
    return {"risk_result": result.model_dump()}
