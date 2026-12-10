"""Agent 6: Intervention Agent (curated activity selection + TF-IDF RAG grounding)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.ai import rag
from app.ai.nlp_utils import normalise_text
from app.contracts.schemas import InterventionResult, RecommendationObject, SourceObject

DEFAULT_CATALOGUE_PATH = (
    Path(__file__).resolve().parents[2] / "resources" / "intervention_catalogue.json"
)


def load_intervention_catalogue(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate practical non-clinical activities from the intervention catalogue."""
    target = Path(path) if path is not None else DEFAULT_CATALOGUE_PATH
    if not target.exists() or not target.is_file():
        return []

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(raw, list):
        return []

    valid: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            rec = RecommendationObject.model_validate(item)
        except ValidationError:
            continue
        if rec.id in seen_ids or not rec.title.strip() or not rec.description.strip():
            continue
        seen_ids.add(rec.id)
        valid.append(rec.model_dump())
    return valid


def _is_safety_suppressed(state: dict[str, Any]) -> bool:
    risk_result = state.get("risk_result") if isinstance(state.get("risk_result"), dict) else {}
    assessment_result = (
        state.get("assessment_result")
        if isinstance(state.get("assessment_result"), dict)
        else {}
    )
    return bool(
        state.get("safety_required")
        or risk_result.get("safety_required")
        or risk_result.get("level") in {"safety_review", "urgent"}
        or assessment_result.get("safety_review_required")
    )


def _build_rag_query(
    message: str,
    emotion: str,
    intent: str,
    behavioural_result: dict[str, Any],
) -> str:
    parts: list[str] = []
    if message:
        parts.append(message)
    if intent and intent not in {"other", "emotional_support"}:
        parts.append(intent.replace("_", " "))
    if emotion and emotion not in {"neutral", "uncertain"}:
        parts.append(emotion)
    sleep_avg = behavioural_result.get("sleep_average")
    if isinstance(sleep_avg, (int, float)) and sleep_avg < 6.5:
        parts.append("sleep hygiene fall asleep faster")
    return " ".join(parts).strip()


def _score_candidate(
    item: dict[str, Any],
    *,
    message: str,
    emotion: str,
    intent: str,
    support_direction: str,
    behavioural_result: dict[str, Any],
    preferences: dict[str, Any],
    retrieved_urls: set[str],
) -> float:
    score = 0.1
    item_cat = str(item.get("category", "")).lower()
    tags = {str(t).lower() for t in (item.get("tags") or []) if isinstance(t, str)}
    target_emotions = {
        str(e).lower() for e in (item.get("target_emotions") or []) if isinstance(e, str)
    }

    if emotion and emotion in target_emotions:
        score += 2.5

    if intent and (intent in tags or intent == item_cat):
        score += 2.2
    elif intent == "academic_stress" and "academic_stress" in tags:
        score += 2.2
    elif intent == "sleep_concern" and item_cat == "sleep_hygiene":
        score += 2.6
    elif intent == "coping_strategy_request" and item_cat in {
        "stress_management",
        "breathing_activities",
        "grounding",
        "relaxation",
    }:
        score += 1.6

    if "grounding" in support_direction and item_cat == "grounding":
        score += 1.2
    if "practical" in support_direction and item_cat in {
        "stress_management",
        "restorative_breaks",
        "journaling",
    }:
        score += 1.0

    # Behavioural alignment
    sleep_avg = behavioural_result.get("sleep_average")
    if isinstance(sleep_avg, (int, float)) and sleep_avg < 6.5:
        if item_cat == "sleep_hygiene" or "sleep_concern" in tags:
            score += 1.5
    mood_trend = behavioural_result.get("mood_trend")
    if mood_trend == "declining" and item_cat in {"grounding", "social_support", "journaling"}:
        score += 0.8

    # Preference alignment
    pref_cats = {
        str(c).lower()
        for c in (preferences.get("preferred_intervention_categories") or [])
        if isinstance(c, str)
    }
    if pref_cats and item_cat in pref_cats:
        score += 1.5

    pref_dur = preferences.get("preferred_duration_minutes")
    dur = item.get("duration_minutes", 5)
    if isinstance(pref_dur, (int, float)) and isinstance(dur, (int, float)):
        if dur <= pref_dur:
            score += 0.5
        elif dur > pref_dur * 2:
            score -= 0.8

    # Keyword overlap with message
    lowered_msg = message.lower()
    if lowered_msg:
        for tag in tags:
            readable = tag.replace("_", " ")
            if readable in lowered_msg:
                score += 0.7

    # Grounding alignment with RAG sources
    src_url = str(item.get("source_url") or "").strip().rstrip("/").lower()
    if src_url and src_url in retrieved_urls:
        score += 1.0

    return round(score, 4)


def _to_clean_recommendation(item: dict[str, Any]) -> dict[str, Any]:
    """Return strict RecommendationObject fields for clean downstream serialisation."""
    rec = RecommendationObject(
        id=item["id"],
        title=item["title"],
        category=item["category"],
        description=item["description"],
        duration_minutes=item.get("duration_minutes", 5),
        instructions=item.get("instructions") or [],
        source_url=item.get("source_url"),
    )
    return rec.model_dump()


def run(
    state: dict[str, Any],
    *,
    catalogue_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Agent 6 (Intervention Agent) without mutating incoming state."""
    safe_state = state if isinstance(state, dict) else {}

    if _is_safety_suppressed(safe_state):
        suppressed = InterventionResult(
            recommendations=[],
            sources=[],
            reason=(
                "Ordinary intervention recommendations suppressed because the dedicated "
                "safety workflow is active."
            ),
        )
        return {"intervention_result": suppressed.model_dump()}

    catalogue = load_intervention_catalogue(catalogue_path)
    if not catalogue:
        empty = InterventionResult(
            recommendations=[],
            sources=[],
            reason="No valid intervention catalogue entries were available.",
        )
        return {"intervention_result": empty.model_dump()}

    message = normalise_text(safe_state.get("message", ""))
    emotional = (
        safe_state.get("emotional_result")
        if isinstance(safe_state.get("emotional_result"), dict)
        else {}
    )
    behavioural = (
        safe_state.get("behavioural_result")
        if isinstance(safe_state.get("behavioural_result"), dict)
        else {}
    )
    preferences = (
        safe_state.get("preferences")
        if isinstance(safe_state.get("preferences"), dict)
        else {}
    )

    emotion = str(emotional.get("emotion") or "neutral").lower()
    intent = str(emotional.get("intent") or "general_wellbeing").lower()
    support_direction = str(emotional.get("support_direction") or "").lower()

    rag_query = _build_rag_query(message, emotion, intent, behavioural)
    retrieved = rag.retrieve(rag_query, top_k=3) if rag_query else []
    retrieved_urls = {
        str(src.get("url", "")).strip().rstrip("/").lower()
        for src in retrieved
        if isinstance(src, dict) and src.get("url")
    }

    scored = [
        (
            _score_candidate(
                item,
                message=message,
                emotion=emotion,
                intent=intent,
                support_direction=support_direction,
                behavioural_result=behavioural,
                preferences=preferences,
                retrieved_urls=retrieved_urls,
            ),
            item,
        )
        for item in catalogue
    ]
    # Deterministic tie-breaking by score desc, duration asc, id asc
    scored.sort(key=lambda pair: (-pair[0], pair[1].get("duration_minutes", 5), pair[1]["id"]))

    selected = [_to_clean_recommendation(item) for _, item in scored[:3]]
    sources = [
        SourceObject(
            title=s["title"],
            url=s["url"],
            excerpt=s["excerpt"],
        ).model_dump()
        for s in retrieved
        if isinstance(s, dict) and s.get("title") and s.get("url") and s.get("excerpt")
    ]

    reason_parts = [f"Selected {len(selected)} supportive activities aligned with"]
    if intent and intent != "other":
        reason_parts.append(f"intent '{intent}'")
    if emotion and emotion not in {"neutral", "uncertain"}:
        reason_parts.append(f"emotional signal '{emotion}'")
    if isinstance(behavioural.get("sleep_average"), (int, float)) and behavioural["sleep_average"] < 6.5:
        reason_parts.append("low recent sleep average")
    if len(reason_parts) == 1:
        reason_parts.append("general wellness context")

    result = InterventionResult(
        recommendations=selected,
        sources=sources,
        reason=" ".join(reason_parts) + ".",
    )
    return {"intervention_result": result.model_dump()}
