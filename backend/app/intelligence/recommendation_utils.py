"""Reusable recommendation scoring, filtering, and ranking utilities.

Implements the transparent weighted scoring formula:
    S = 0.35*R + 0.30*F + 0.20*P + 0.15*C
where all components are normalised to [0.0, 1.0].
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from .statistics_utils import parse_utc_timestamp, to_json_number

WEIGHT_RELEVANCE = 0.35
WEIGHT_FEEDBACK = 0.30
WEIGHT_PREFERENCE = 0.20
WEIGHT_COMPATIBILITY = 0.15

DEFAULT_FEEDBACK_SCORE = 0.5
DEFAULT_PREFERENCE_SCORE = 0.5
DEFAULT_COMPATIBILITY_SCORE = 0.8

CATEGORY_KEYWORDS: dict[str, set[str]] = {
    "stress_management": {
        "stress", "stressed", "overwhelmed", "pressure", "burnout", "tense",
        "academic", "exam", "deadline", "workload", "relax", "calm",
    },
    "breathing": {
        "anxious", "anxiety", "panic", "breath", "breathing", "heart", "racing",
        "nervous", "worried", "tense", "calm",
    },
    "grounding": {
        "grounding", "overwhelmed", "panic", "dissociated", "spiraling",
        "anxious", "present", "mindful", "sensory",
    },
    "journaling": {
        "journal", "write", "reflect", "reflection", "thoughts", "process",
        "clarity", "confused", "sad", "lonely",
    },
    "sleep_hygiene": {
        "sleep", "insomnia", "tired", "exhausted", "fatigue", "rest", "night",
        "bedtime", "wake",
    },
    "mindfulness": {
        "mindful", "meditation", "focus", "present", "calm", "peace", "breathe",
    },
    "physical_activity": {
        "walk", "exercise", "move", "movement", "energy", "sluggish", "stretch",
        "active", "stiff",
    },
    "social_connection": {
        "lonely", "alone", "isolated", "friend", "family", "talk", "connect",
    },
}


def clamp01(value: float) -> float:
    """Clamp a float to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def normalise_rating(rating: Any) -> float | None:
    """Normalise a 1-5 feedback rating into [0.0, 1.0]."""
    num = to_json_number(rating, precision=None)
    if num is None or num < 1.0 or num > 5.0:
        return None
    return clamp01((num - 1.0) / 4.0)


def validate_candidate(candidate: Any) -> dict[str, Any] | None:
    """Validate and normalise a candidate recommendation to RecommendationObject."""
    if not isinstance(candidate, dict):
        return None
    rec_id = candidate.get("id")
    title = candidate.get("title")
    category = candidate.get("category")
    if not isinstance(rec_id, str) or not rec_id.strip():
        return None
    if not isinstance(title, str) or not title.strip():
        return None
    if not isinstance(category, str) or not category.strip():
        return None

    description = candidate.get("description")
    if not isinstance(description, str):
        description = ""

    duration_raw = candidate.get("duration_minutes")
    duration = to_json_number(duration_raw, precision=None)
    if duration is None or duration < 1:
        duration_int = 5
    else:
        duration_int = min(240, max(1, int(round(duration))))

    instructions = candidate.get("instructions")
    if not isinstance(instructions, list):
        instructions = []
    else:
        instructions = [str(step) for step in instructions if step is not None]

    source_url = candidate.get("source_url")
    if source_url is not None and not isinstance(source_url, str):
        source_url = None

    return {
        "id": rec_id.strip(),
        "title": title.strip(),
        "category": category.strip().lower(),
        "description": description.strip(),
        "duration_minutes": duration_int,
        "instructions": instructions,
        "source_url": source_url,
    }


def is_safety_suppressed(risk_result: dict[str, Any] | None) -> bool:
    """Return True if risk_result requires dedicated safety workflow."""
    if not isinstance(risk_result, dict):
        return False
    if risk_result.get("safety_required") is True:
        return True
    level = str(risk_result.get("level", "")).strip().lower()
    return level in {"safety_review", "urgent"}


def aggregate_feedback(
    feedback_history: list[dict[str, Any]] | None,
    candidate_category_map: dict[str, str] | None = None,
    reference_time: datetime | None = None,
    decay_lambda: float = 0.03,
) -> dict[str, Any]:
    """Aggregate historical intervention feedback by intervention_id and category."""
    if not feedback_history:
        return {
            "by_id": {},
            "by_category": {},
            "total_records": 0,
            "completed_count": 0,
            "completion_rate": None,
            "average_rating": None,
        }

    ref = reference_time or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    id_ratings: dict[str, list[tuple[float, float]]] = defaultdict(list)
    id_completions: dict[str, list[bool]] = defaultdict(list)
    cat_ratings: dict[str, list[tuple[float, float]]] = defaultdict(list)
    all_raw_ratings: list[float] = []
    completed_count = 0
    total_valid = 0

    cat_map = candidate_category_map or {}

    for entry in feedback_history:
        if not isinstance(entry, dict):
            continue
        int_id = entry.get("intervention_id")
        if not isinstance(int_id, str) or not int_id.strip():
            continue
        int_id = int_id.strip()
        total_valid += 1

        completed = bool(entry.get("completed", False))
        id_completions[int_id].append(completed)
        if completed:
            completed_count += 1

        norm = normalise_rating(entry.get("rating"))
        if norm is not None:
            raw_rating = float(entry["rating"])
            all_raw_ratings.append(raw_rating)
            ts = parse_utc_timestamp(entry.get("timestamp"))
            if ts is not None and ts <= ref:
                days_since = max(0.0, (ref - ts).total_seconds() / 86400.0)
                weight = math.exp(-decay_lambda * days_since)
            else:
                weight = 1.0
            id_ratings[int_id].append((norm, weight))
            category = str(entry.get("category") or cat_map.get(int_id, "")).strip().lower()
            if category:
                cat_ratings[category].append((norm, weight))

    by_id: dict[str, dict[str, Any]] = {}
    for int_id in set(id_ratings.keys()) | set(id_completions.keys()):
        weighted_pairs = id_ratings.get(int_id, [])
        if weighted_pairs:
            w_sum = sum(w for _, w in weighted_pairs)
            w_avg = sum(val * w for val, w in weighted_pairs) / w_sum if w_sum > 0 else DEFAULT_FEEDBACK_SCORE
        else:
            w_avg = None
        comps = id_completions.get(int_id, [])
        comp_rate = sum(1 for c in comps if c) / len(comps) if comps else None
        by_id[int_id] = {
            "normalised_score": clamp01(w_avg) if w_avg is not None else None,
            "completion_rate": comp_rate,
            "count": len(comps),
        }

    by_category: dict[str, float] = {}
    for cat, pairs in cat_ratings.items():
        w_sum = sum(w for _, w in pairs)
        if w_sum > 0:
            by_category[cat] = clamp01(sum(val * w for val, w in pairs) / w_sum)

    return {
        "by_id": by_id,
        "by_category": by_category,
        "total_records": total_valid,
        "completed_count": completed_count,
        "completion_rate": round(completed_count / total_valid, 4) if total_valid > 0 else None,
        "average_rating": round(sum(all_raw_ratings) / len(all_raw_ratings), 2) if all_raw_ratings else None,
    }


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def compute_context_relevance(
    candidate: dict[str, Any],
    message: str,
    emotional_result: dict[str, Any] | None,
    behavioural_result: dict[str, Any] | None,
) -> float:
    """Compute R in [0.0, 1.0] using deterministic keyword, emotion, intent, and behavioural matching."""
    context_tokens = _tokenize(message or "")
    if isinstance(emotional_result, dict):
        for key in ("emotion", "sentiment", "intent", "support_direction"):
            val = emotional_result.get(key)
            if isinstance(val, str):
                context_tokens |= _tokenize(val.replace("_", " "))

    category = candidate["category"]
    candidate_tokens = (
        _tokenize(candidate["title"])
        | _tokenize(candidate["description"])
        | _tokenize(category.replace("_", " "))
        | CATEGORY_KEYWORDS.get(category, set())
    )

    overlap = context_tokens & candidate_tokens
    keyword_score = min(1.0, len(overlap) / 3.0) if candidate_tokens else 0.0

    behav_boost = 0.0
    if isinstance(behavioural_result, dict):
        sleep_avg = to_json_number(behavioural_result.get("sleep_average"), precision=None)
        if sleep_avg is not None and sleep_avg < 6.5 and category == "sleep_hygiene":
            behav_boost += 0.35
        mood_trend = str(behavioural_result.get("mood_trend", "")).lower()
        if mood_trend == "declining" and category in {"grounding", "stress_management", "mindfulness", "journaling"}:
            behav_boost += 0.2

    base = 0.25 + 0.55 * keyword_score + behav_boost
    return clamp01(base)


def compute_feedback_score(
    candidate: dict[str, Any],
    feedback_summary: dict[str, Any],
) -> float:
    """Compute F in [0.0, 1.0] from historical feedback, using neutral 0.5 default."""
    by_id = feedback_summary.get("by_id", {})
    by_cat = feedback_summary.get("by_category", {})
    cid = candidate["id"]
    cat = candidate["category"]

    if cid in by_id:
        info = by_id[cid]
        norm = info.get("normalised_score")
        comp_rate = info.get("completion_rate")
        if norm is not None and comp_rate is not None:
            return clamp01(0.75 * norm + 0.25 * comp_rate)
        if norm is not None:
            return clamp01(norm)
        if comp_rate is not None:
            return clamp01(0.3 + 0.4 * comp_rate)

    if cat in by_cat:
        return clamp01(by_cat[cat])

    return DEFAULT_FEEDBACK_SCORE


def is_candidate_rejected(candidate: dict[str, Any], preferences: dict[str, Any] | None) -> bool:
    """Return True if candidate or its category is explicitly disliked/excluded."""
    if not isinstance(preferences, dict):
        return False
    disliked_ids = {
        str(x).strip().lower()
        for x in (preferences.get("disliked_interventions") or preferences.get("disliked_activities") or [])
        if x is not None
    }
    disliked_cats = {
        str(x).strip().lower()
        for x in (preferences.get("disliked_categories") or [])
        if x is not None
    }
    if candidate["id"].lower() in disliked_ids:
        return True
    if candidate["category"].lower() in disliked_cats:
        return True
    return False


def compute_preference_score(
    candidate: dict[str, Any],
    preferences: dict[str, Any] | None,
) -> float:
    """Compute P in [0.0, 1.0] from preferred categories and preferred duration."""
    if not isinstance(preferences, dict) or not preferences:
        return DEFAULT_PREFERENCE_SCORE

    score = 0.5
    raw_cats = (
        preferences.get("preferred_intervention_categories")
        or preferences.get("preferred_categories")
        or preferences.get("preferred_activities")
        or []
    )
    preferred_cats = {str(x).strip().lower() for x in raw_cats if x is not None}
    if preferred_cats:
        if candidate["category"] in preferred_cats:
            score += 0.35
        else:
            score -= 0.15

    max_dur = to_json_number(
        preferences.get("preferred_duration_minutes") or preferences.get("max_duration_minutes"),
        None,
    )
    if max_dur is not None and max_dur > 0:
        if candidate["duration_minutes"] <= max_dur:
            score += 0.15
        else:
            score -= 0.25

    return clamp01(score)


def compute_compatibility_score(
    candidate: dict[str, Any],
    preferences: dict[str, Any] | None,
    recent_intervention_ids: set[str] | None = None,
) -> float:
    """Compute C in [0.0, 1.0] from practical duration limits and recent repetition."""
    score = DEFAULT_COMPATIBILITY_SCORE
    duration = candidate["duration_minutes"]

    if isinstance(preferences, dict):
        available_minutes = to_json_number(preferences.get("available_minutes"), None)
        if available_minutes is not None and available_minutes > 0:
            if duration > available_minutes:
                return 0.1
            if duration <= available_minutes * 0.5:
                score += 0.15

    if duration <= 5:
        score += 0.1
    elif duration > 30:
        score -= 0.2

    if recent_intervention_ids and candidate["id"] in recent_intervention_ids:
        score -= 0.2

    return clamp01(score)


def compute_weighted_score(r: float, f: float, p: float, c: float) -> float:
    """Compute S = 0.35*R + 0.30*F + 0.20*P + 0.15*C."""
    return round(
        WEIGHT_RELEVANCE * clamp01(r)
        + WEIGHT_FEEDBACK * clamp01(f)
        + WEIGHT_PREFERENCE * clamp01(p)
        + WEIGHT_COMPATIBILITY * clamp01(c),
        6,
    )


def rank_candidates(
    candidates: list[dict[str, Any]],
    message: str = "",
    emotional_result: dict[str, Any] | None = None,
    behavioural_result: dict[str, Any] | None = None,
    preferences: dict[str, Any] | None = None,
    feedback_history: list[dict[str, Any]] | None = None,
    recent_intervention_ids: set[str] | None = None,
    top_k: int = 3,
    return_diagnostics: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate, deduplicate, filter, score, and deterministically rank candidates."""
    seen_ids: set[str] = set()
    valid_candidates: list[dict[str, Any]] = []
    for raw in candidates or []:
        cand = validate_candidate(raw)
        if cand is None or cand["id"] in seen_ids or is_candidate_rejected(cand, preferences):
            continue
        seen_ids.add(cand["id"])
        valid_candidates.append(cand)

    if not valid_candidates:
        return [], []

    cat_map = {c["id"]: c["category"] for c in valid_candidates}
    feedback_summary = aggregate_feedback(feedback_history, candidate_category_map=cat_map)

    scored: list[tuple[float, int, str, dict[str, Any], dict[str, Any]]] = []
    for cand in valid_candidates:
        r = compute_context_relevance(cand, message, emotional_result, behavioural_result)
        f = compute_feedback_score(cand, feedback_summary)
        p = compute_preference_score(cand, preferences)
        c = compute_compatibility_score(cand, preferences, recent_intervention_ids)
        total = compute_weighted_score(r, f, p, c)
        diag = {
            "id": cand["id"],
            "R": round(r, 4),
            "F": round(f, 4),
            "P": round(p, 4),
            "C": round(c, 4),
            "score": total,
        }
        scored.append((-total, cand["duration_minutes"], cand["id"], cand, diag))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    selected = scored[: max(1, top_k)]
    ranked = [item[3] for item in selected]
    diagnostics = [item[4] for item in selected] if return_diagnostics else []
    return ranked, diagnostics
