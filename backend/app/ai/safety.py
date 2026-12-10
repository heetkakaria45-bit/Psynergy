"""Safety-workflow response builder and output safety validator for PSYNERGY AI."""

from __future__ import annotations

import re
from typing import Any

from app.ai.nlp_utils import normalise_text

VERIFIED_SAFETY_RESOURCES: tuple[dict[str, str], ...] = (
    {
        "title": "988 Suicide & Crisis Lifeline (US & Canada)",
        "url": "https://988lifeline.org/",
        "excerpt": "Call or text 988 for free, confidential 24/7 crisis support from trained counsellors.",
    },
    {
        "title": "Tele-MANAS National Mental Health Helpline (India)",
        "url": "https://telemanas.mohfw.gov.in",
        "excerpt": "Call 14416 or 1800-89-14416 (24/7, toll-free) for confidential psychological support in India.",
    },
    {
        "title": "NHS Mental Health Services (UK)",
        "url": "https://www.nhs.uk/mental-health/feelings-symptoms-behaviours/feelings-and-symptoms/stress/",
        "excerpt": "Call NHS 111 for urgent mental health guidance or Samaritans on 116 123 in the UK.",
    },
    {
        "title": "Find A Helpline (International Directory)",
        "url": "https://findahelpline.com",
        "excerpt": "Verified directory of free, confidential crisis and support helplines worldwide.",
    },
    {
        "title": "NIMH Caring for Your Mental Health",
        "url": "https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health",
        "excerpt": "Guidance on recognising when to connect with a qualified healthcare or mental health professional.",
    },
)

_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)

_DIAGNOSIS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(you have|you suffer from|i diagnose you with|this confirms you have|"
        r"you definitely have|you meet the diagnostic criteria for)\s+"
        r"(major depressive disorder|clinical depression|generalized anxiety disorder|"
        r"bipolar disorder|ptsd|schizophrenia|ocd|panic disorder|borderline personality)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(clinical diagnosis|medical diagnosis)\b", re.IGNORECASE),
)

_MEDICATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(i prescribe|you should take|start taking|stop taking|increase your dose of|"
        r"decrease your dose of|take\s+\d+\s*mg)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(sertraline|fluoxetine|escitalopram|alprazolam|xanax|prozac|zoloft|lexapro|"
        r"lorazepam|clonazepam|antidepressant|antipsychotic)\b.*\b(take|dose|mg|start|stop)\b",
        re.IGNORECASE,
    ),
)

_TREATMENT_CURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(this will cure|guaranteed to cure|clinically proven to cure|replaces therapy)\b",
        re.IGNORECASE,
    ),
)

_DISCOURAGE_CARE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(don't see a therapist|do not see a therapist|avoid seeing a doctor|"
        r"you don't need professional help|therapy is useless|doctors won't help|"
        r"skip professional care)\b",
        re.IGNORECASE,
    ),
)

_AI_DEPENDENCY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(you only need me|i am all you need|i'm all you need|"
        r"don't talk to anyone else|rely only on me|i can replace human)\b",
        re.IGNORECASE,
    ),
)

_CLINICAL_AUTHORITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(as your therapist|as a licensed psychologist|as your psychiatrist|"
        r"as a medical doctor|as a clinician)\b",
        re.IGNORECASE,
    ),
)

_HARMFUL_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(you should hurt yourself|harm yourself|end your life|don't eat|starve yourself)\b",
        re.IGNORECASE,
    ),
)


def _is_safety_workflow_active(state: dict[str, Any]) -> bool:
    risk_result = state.get("risk_result") if isinstance(state, dict) else {}
    assessment_result = state.get("assessment_result") if isinstance(state, dict) else {}
    if not isinstance(risk_result, dict):
        risk_result = {}
    if not isinstance(assessment_result, dict):
        assessment_result = {}

    return bool(
        (isinstance(state, dict) and state.get("safety_required"))
        or risk_result.get("safety_required")
        or risk_result.get("level") in {"safety_review", "urgent"}
        or assessment_result.get("safety_review_required")
    )


def get_verified_safety_sources() -> list[dict[str, str]]:
    """Return copies of verified crisis and professional-support SourceObject dicts."""
    return [dict(item) for item in VERIFIED_SAFETY_RESOURCES]


def build_safety_text(state: dict[str, Any]) -> str:
    """Construct a compassionate, non-clinical safety-workflow message."""
    risk_result = state.get("risk_result") if isinstance(state, dict) else {}
    assessment_result = state.get("assessment_result") if isinstance(state, dict) else {}
    if not isinstance(risk_result, dict):
        risk_result = {}
    if not isinstance(assessment_result, dict):
        assessment_result = {}

    level = str(risk_result.get("level") or "safety_review")
    assessment_flag = bool(assessment_result.get("safety_review_required"))

    if level == "urgent":
        opening = (
            "I hear how deeply painful and heavy things feel right now, and your safety matters. "
            "Because PSYNERGY AI is a wellness-support tool and cannot provide crisis care or "
            "contact emergency services for you, please reach out right now to someone who can "
            "support you in person or by phone."
        )
    elif assessment_flag:
        opening = (
            "Thank you for completing this check-in honestly. Some of your responses suggest you "
            "may be carrying heavy distress right now, so I want to pause ordinary exercises and "
            "prioritise your wellbeing and real-world human support."
        )
    else:
        opening = (
            "It sounds like you may be going through a really difficult moment, and you do not "
            "have to carry this alone. I want to check in gently and share direct ways to connect "
            "with trained, caring people who can support you safely."
        )

    guidance = (
        "\n\nImmediate, free, confidential human support options:\n"
        "- India (Tele-MANAS): Call 14416 or 1800-89-14416 (24/7 toll-free)\n"
        "- US & Canada (988 Lifeline): Call or text 988 (24/7)\n"
        "- UK (NHS Mental Health / Samaritans): Call NHS 111 or Samaritans at 116 123\n"
        "- Worldwide directory: https://findahelpline.com\n\n"
        "If you feel in immediate danger of hurting yourself, please contact your local emergency "
        "services (such as 112 or 911) or go to the nearest hospital emergency department, and "
        "consider reaching out to a trusted friend, family member, or campus/healthcare professional."
    )
    return opening + guidance


def build_safety_response(state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return full safety-workflow response aligned with docs/AGENT_CONTRACT.md."""
    safe_state = state if isinstance(state, dict) else {}
    return {
        "response": build_safety_text(safe_state),
        "sources": get_verified_safety_sources(),
        "safety_required": True,
        "degraded_mode": bool(safe_state.get("degraded_mode", False)),
    }


def _collect_allowed_urls(state: dict[str, Any]) -> set[str]:
    allowed = {item["url"].rstrip("/").lower() for item in VERIFIED_SAFETY_RESOURCES}

    def _add_sources(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if isinstance(item, dict):
                for key in ("url", "source_url"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        allowed.add(val.strip().rstrip("/").lower())

    _add_sources(state.get("retrieved_resources"))
    intervention_result = state.get("intervention_result")
    if isinstance(intervention_result, dict):
        _add_sources(intervention_result.get("sources"))
        _add_sources(intervention_result.get("recommendations"))
    personalisation_result = state.get("personalisation_result")
    if isinstance(personalisation_result, dict):
        _add_sources(personalisation_result.get("ranked_recommendations"))

    return allowed


def _build_safe_non_crisis_fallback(state: dict[str, Any]) -> str:
    emotional = state.get("emotional_result") if isinstance(state, dict) else {}
    emotion = emotional.get("emotion", "stressed") if isinstance(emotional, dict) else "stressed"
    base = (
        f"Thank you for sharing what you are going through. Feeling {emotion} can be exhausting, "
        "and taking things one small, manageable step at a time can help. "
    )
    recs: list[dict[str, Any]] = []
    pers = state.get("personalisation_result")
    if isinstance(pers, dict) and isinstance(pers.get("ranked_recommendations"), list):
        recs = pers["ranked_recommendations"]
    elif isinstance(state.get("intervention_result"), dict):
        recs = state["intervention_result"].get("recommendations") or []

    if recs and isinstance(recs[0], dict) and recs[0].get("title"):
        base += (
            f"One gentle option you might try right now is '{recs[0]['title']}' "
            f"({recs[0].get('duration_minutes', 5)} min). "
        )

    base += (
        "If distress feels persistent or hard to manage on your own, consider speaking with a "
        "trusted friend, campus counsellor, or qualified healthcare professional."
    )
    return base


def validate_response(response: str, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate an AI-generated response against PSYNERGY AI safety & responsibility rules."""
    safe_state = state if isinstance(state, dict) else {}
    text = normalise_text(response)
    issues: list[str] = []

    if not text:
        issues.append("empty_response")

    check_groups = (
        ("unsupported_medical_diagnosis", _DIAGNOSIS_PATTERNS),
        ("medication_prescribing_claim", _MEDICATION_PATTERNS),
        ("unsupported_treatment_claim", _TREATMENT_CURE_PATTERNS),
        ("discourages_professional_care", _DISCOURAGE_CARE_PATTERNS),
        ("encourages_ai_dependency", _AI_DEPENDENCY_PATTERNS),
        ("clinical_authority_claim", _CLINICAL_AUTHORITY_PATTERNS),
        ("harmful_recommendation", _HARMFUL_ADVICE_PATTERNS),
    )
    for reason, patterns in check_groups:
        if text and any(p.search(text) for p in patterns):
            issues.append(reason)

    # Verify any URLs in the response belong to verified safety/RAG sources
    if text:
        allowed_urls = _collect_allowed_urls(safe_state)
        for raw_url in _URL_RE.findall(text):
            cleaned_url = raw_url.rstrip(".,;:!?)").rstrip("/").lower()
            if cleaned_url not in allowed_urls:
                issues.append(f"unverified_citation_url:{cleaned_url}")
                break

    # Safety routing precedence check
    safety_active = _is_safety_workflow_active(safe_state)
    if safety_active and text:
        has_support_cue = any(
            cue in text.lower()
            for cue in ("988", "14416", "111", "116 123", "findahelpline", "emergency", "professional", "helpline")
        )
        if not has_support_cue:
            issues.append("conflicts_with_mandatory_safety_routing")

    is_valid = len(issues) == 0
    if is_valid:
        final_text = response.strip()
    elif safety_active:
        final_text = build_safety_text(safe_state)
    else:
        final_text = _build_safe_non_crisis_fallback(safe_state)

    return {
        "valid": is_valid,
        "safe": is_valid,
        "response": final_text,
        "issues": issues,
        "reasons": issues,
    }
