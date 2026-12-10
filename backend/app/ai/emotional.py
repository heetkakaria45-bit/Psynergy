"""Agent 1: Emotional Support Agent (NLP + rule-based + optional Gemini interpretation)."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field

from app.ai import llm
from app.ai.nlp_utils import (
    analyse_sentiment,
    find_phrase_matches,
    normalise_text,
)
from app.contracts.schemas import EmotionalResult

ALLOWED_EMOTIONS: frozenset[str] = frozenset(
    {
        "stressed",
        "anxious",
        "sad",
        "frustrated",
        "lonely",
        "overwhelmed",
        "calm",
        "hopeful",
        "happy",
        "angry",
        "mixed",
        "uncertain",
        "neutral",
    }
)

ALLOWED_INTENTS: frozenset[str] = frozenset(
    {
        "emotional_support",
        "academic_stress",
        "work_stress",
        "relationship_concern",
        "sleep_concern",
        "general_wellbeing",
        "coping_strategy_request",
        "informational",
        "other",
    }
)

_EMOTION_LEXICON: dict[str, tuple[str, ...]] = {
    "overwhelmed": (
        "overwhelmed",
        "overwhelming",
        "too much",
        "drowning",
        "swamped",
        "piling up",
        "can't keep up",
        "cannot keep up",
        "burnt out",
        "burned out",
        "burnout",
    ),
    "stressed": (
        "stressed",
        "stressful",
        "under pressure",
        "pressure",
        "tense",
        "deadline",
        "deadlines",
        "exams",
        "exam",
    ),
    "anxious": (
        "anxious",
        "anxiety",
        "worried",
        "worrying",
        "nervous",
        "panicking",
        "panic",
        "uneasy",
        "dread",
        "restless",
        "on edge",
        "racing thoughts",
    ),
    "sad": (
        "sad",
        "down",
        "unhappy",
        "upset",
        "heartbroken",
        "grief",
        "crying",
        "tears",
        "depressed",
        "miserable",
        "low",
        "heavy",
    ),
    "frustrated": (
        "frustrated",
        "frustrating",
        "annoyed",
        "irritated",
        "stuck",
        "fed up",
        "exasperated",
    ),
    "lonely": (
        "lonely",
        "alone",
        "isolated",
        "disconnected",
        "nobody cares",
        "left out",
    ),
    "angry": (
        "angry",
        "furious",
        "mad",
        "rage",
        "resentful",
    ),
    "calm": (
        "calm",
        "peaceful",
        "relaxed",
        "steady",
        "grounded",
        "at ease",
        "serene",
    ),
    "hopeful": (
        "hopeful",
        "encouraged",
        "optimistic",
        "relieved",
        "looking forward",
        "improving",
        "better today",
    ),
    "happy": (
        "happy",
        "glad",
        "joyful",
        "grateful",
        "excited",
        "cheerful",
        "content",
    ),
}

_NEGATIVE_EMOTIONS: frozenset[str] = frozenset(
    {"overwhelmed", "stressed", "anxious", "sad", "frustrated", "lonely", "angry"}
)
_POSITIVE_EMOTIONS: frozenset[str] = frozenset({"calm", "hopeful", "happy"})

_INTENT_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "academic_stress",
        (
            "exam",
            "exams",
            "midterm",
            "finals",
            "assignment",
            "assignments",
            "homework",
            "semester",
            "thesis",
            "grade",
            "grades",
            "professor",
            "college",
            "university",
            "studying",
            "study",
            "class",
            "classes",
        ),
    ),
    (
        "work_stress",
        (
            "work",
            "job",
            "boss",
            "manager",
            "coworker",
            "colleague",
            "office",
            "shift",
            "workload",
            "career",
            "client",
            "meeting",
            "meetings",
            "project deadline",
        ),
    ),
    (
        "sleep_concern",
        (
            "sleep",
            "sleeping",
            "insomnia",
            "awake",
            "sleepless",
            "bedtime",
            "nightmare",
            "can't fall asleep",
            "cannot fall asleep",
            "wake up tired",
            "restless night",
        ),
    ),
    (
        "relationship_concern",
        (
            "partner",
            "boyfriend",
            "girlfriend",
            "spouse",
            "friend",
            "friends",
            "family",
            "parents",
            "roommate",
            "argument",
            "breakup",
            "conflict",
        ),
    ),
    (
        "coping_strategy_request",
        (
            "what should i do",
            "what can i do",
            "how can i cope",
            "how do i calm",
            "help me relax",
            "breathing exercise",
            "grounding exercise",
            "coping strategy",
            "suggest an activity",
            "tips for",
            "exercises for",
        ),
    ),
    (
        "informational",
        (
            "what is",
            "difference between",
            "explain",
            "how does",
            "why do people",
            "tell me about",
        ),
    ),
)

_AMBIGUOUS_CUES: tuple[str, ...] = (
    "don't know how i feel",
    "do not know how i feel",
    "not sure how i feel",
    "feel weird",
    "feel off",
    "hard to explain",
    "numb",
    "confused",
    "unsure",
)


class _GeminiEmotionSchema(BaseModel):
    emotion: str = Field(...)
    sentiment: str = Field(...)
    intent: str = Field(...)
    support_direction: str = Field(...)


def _extract_input_message(state: dict[str, Any]) -> str:
    msg = normalise_text(state.get("message", ""))
    if msg:
        return msg
    voice_result = state.get("voice_result")
    if isinstance(voice_result, dict):
        return normalise_text(voice_result.get("transcript", ""))
    return ""


def _classify_emotion_rules(text: str, sentiment_info: dict[str, Any]) -> str:
    scores: dict[str, int] = {}
    for emotion, phrases in _EMOTION_LEXICON.items():
        matches = find_phrase_matches(text, phrases)
        active = [m for m in matches if not m["negated"] and not m["quoted"]]
        if active:
            scores[emotion] = len(active)

    has_pos = any(e in _POSITIVE_EMOTIONS for e in scores)
    has_neg = any(e in _NEGATIVE_EMOTIONS for e in scores)

    if (has_pos and has_neg) or (sentiment_info.get("mixed") and len(scores) >= 2):
        return "mixed"

    if scores:
        # Prefer more specific high-signal emotions on ties (e.g., overwhelmed > stressed)
        priority = (
            "overwhelmed",
            "anxious",
            "lonely",
            "sad",
            "frustrated",
            "angry",
            "stressed",
            "hopeful",
            "calm",
            "happy",
        )
        best = max(
            scores.keys(),
            key=lambda e: (scores[e], -priority.index(e) if e in priority else -99),
        )
        return best

    if any(cue in text.lower() for cue in _AMBIGUOUS_CUES):
        return "uncertain"

    sent = sentiment_info.get("sentiment")
    if sent == "negative":
        return "sad"
    if sent == "positive":
        return "calm"
    if sent == "neutral":
        return "neutral"
    return "uncertain"


def _classify_intent_rules(text: str, emotion: str, sentiment: str) -> str:
    lowered = text.lower()
    for intent, cues in _INTENT_CUES:
        for cue in cues:
            if cue in lowered:
                return intent

    if emotion in {"calm", "hopeful", "happy"} and sentiment == "positive":
        return "general_wellbeing"
    if emotion in _NEGATIVE_EMOTIONS or sentiment == "negative":
        return "emotional_support"
    if sentiment == "neutral":
        return "general_wellbeing"
    return "other"


def _derive_support_direction(emotion: str, intent: str, sentiment: str) -> str:
    if emotion == "uncertain" and sentiment in {"unknown", "neutral"}:
        return "clarification_required"
    if intent in {"academic_stress", "work_stress"}:
        return "empathetic_acknowledgement_and_practical_support"
    if intent == "coping_strategy_request":
        return "practical_stress_support"
    if intent == "informational":
        return "general_information"
    if emotion in {"overwhelmed", "anxious"}:
        return "grounding_suggestion"
    if emotion in {"sad", "lonely"}:
        return "empathetic_acknowledgement"
    if emotion in {"frustrated", "angry"}:
        return "supportive_listening"
    if emotion in _POSITIVE_EMOTIONS:
        return "reflective_conversation"
    if emotion == "mixed":
        return "empathetic_acknowledgement"
    return "supportive_listening"


def _maybe_refine_with_gemini(
    text: str,
    state: dict[str, Any],
    deterministic: dict[str, Any],
) -> dict[str, Any]:
    """Optionally use Gemini structured output when deterministic emotion is uncertain/mixed."""
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return deterministic
    if deterministic["emotion"] not in {"uncertain", "neutral"}:
        return deterministic

    prompt = (
        "Classify the primary emotional signal, overall sentiment (positive, negative, neutral, unknown), "
        "conversational intent (emotional_support, academic_stress, work_stress, relationship_concern, "
        "sleep_concern, general_wellbeing, coping_strategy_request, informational, other), and "
        "support_direction for this wellness message. Labels are non-diagnostic signals only.\n\n"
        f"Message: {text}"
    )
    res = llm.generate_structured(
        prompt,
        context={
            "conversation_history": state.get("conversation_history", []),
            "deterministic_baseline": deterministic,
        },
        schema=_GeminiEmotionSchema,
    )
    if not res["success"] or not isinstance(res["content"], dict):
        return deterministic

    cand = res["content"]
    emotion = cand.get("emotion", "").strip().lower()
    sentiment = cand.get("sentiment", "").strip().lower()
    intent = cand.get("intent", "").strip().lower()
    support_direction = normalise_text(cand.get("support_direction", ""))

    return {
        "emotion": emotion if emotion in ALLOWED_EMOTIONS else deterministic["emotion"],
        "sentiment": sentiment if sentiment in {"positive", "negative", "neutral", "unknown"} else deterministic["sentiment"],
        "intent": intent if intent in ALLOWED_INTENTS else deterministic["intent"],
        "support_direction": support_direction or deterministic["support_direction"],
        "confidence": None,
    }


def run(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run Agent 1 (Emotional Support Agent) without mutating incoming state."""
    safe_state = state if isinstance(state, dict) else {}
    text = _extract_input_message(safe_state)

    if not text:
        result = EmotionalResult(
            emotion="uncertain",
            sentiment="unknown",
            intent="other",
            support_direction="clarification_required",
            confidence=None,
        )
        return {"emotional_result": result.model_dump()}

    sentiment_info = analyse_sentiment(text)
    sentiment = sentiment_info["sentiment"]
    emotion = _classify_emotion_rules(text, sentiment_info)
    intent = _classify_intent_rules(text, emotion, sentiment)

    # Informational questions without first-person distress phrasing are emotionally neutral
    lowered = text.lower()
    has_first_person = any(
        pron in lowered.split()
        for pron in ("i", "i'm", "im", "i've", "ive", "me", "my", "myself")
    )
    if intent == "informational" and not has_first_person:
        emotion = "neutral"
        if sentiment != "positive":
            sentiment = "neutral"

    # Reconcile neutral VADER score when domain emotion lexicon clearly identifies polarity
    if sentiment == "neutral":
        if emotion in _NEGATIVE_EMOTIONS:
            sentiment = "negative"
        elif emotion in _POSITIVE_EMOTIONS:
            sentiment = "positive"

    # Use recent mood history only as gentle context when current text is ambiguous
    if emotion == "uncertain":
        mood_history = safe_state.get("mood_history")
        if isinstance(mood_history, list) and mood_history:
            latest = mood_history[-1]
            if isinstance(latest, dict) and isinstance(latest.get("emotion"), str):
                hint = latest["emotion"].strip().lower()
                if hint in ALLOWED_EMOTIONS and sentiment == "negative":
                    emotion = hint

    support_direction = _derive_support_direction(emotion, intent, sentiment)
    baseline = {
        "emotion": emotion,
        "sentiment": sentiment,
        "intent": intent,
        "support_direction": support_direction,
        "confidence": None,
    }

    refined = _maybe_refine_with_gemini(text, safe_state, baseline)
    validated = EmotionalResult.model_validate(refined)
    return {"emotional_result": validated.model_dump()}
