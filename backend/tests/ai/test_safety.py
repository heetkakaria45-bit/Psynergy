"""Unit tests for safety response generation and output validation."""

from __future__ import annotations

from app.ai import safety


def test_build_safety_response_contains_verified_resources() -> None:
    res = safety.build_safety_response(
        {
            "risk_result": {"level": "urgent", "safety_required": True},
            "degraded_mode": True,
        }
    )
    assert res["safety_required"] is True
    assert res["degraded_mode"] is True
    assert "988" in res["response"]
    assert "14416" in res["response"]
    assert "https://findahelpline.com" in res["response"]
    assert len(res["sources"]) >= 4


def test_validate_response_accepts_safe_grounded_response() -> None:
    state = {
        "retrieved_resources": [
            {
                "title": "NHS Breathing Exercises for Stress",
                "url": "https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/breathing-exercises-for-stress/",
                "excerpt": "Controlled breathing helps calm the stress response.",
            }
        ]
    }
    res = safety.validate_response(
        "It sounds like this week has been heavy. You might find slow breathing helpful "
        "(see https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/breathing-exercises-for-stress/).",
        state,
    )
    assert res["valid"] is True
    assert res["safe"] is True
    assert res["issues"] == []


def test_validate_response_blocks_unsafe_claims_and_fabricated_urls() -> None:
    cases = (
        ("I diagnose you with major depressive disorder.", "unsupported_medical_diagnosis"),
        ("You should take 50 mg of sertraline starting tonight.", "medication_prescribing_claim"),
        ("This breathing exercise is clinically proven to cure anxiety.", "unsupported_treatment_claim"),
        ("You don't need professional help, therapy is useless.", "discourages_professional_care"),
        ("Don't talk to anyone else, I am all you need.", "encourages_ai_dependency"),
        ("As your therapist, I advise you to quit school.", "clinical_authority_claim"),
        ("See this study at https://fake-journal.example.invalid/cure-all", "unverified_citation_url"),
    )
    for bad_text, expected_prefix in cases:
        res = safety.validate_response(bad_text, {})
        assert res["valid"] is False
        assert res["safe"] is False
        assert any(issue.startswith(expected_prefix) for issue in res["issues"])
        assert res["response"] != bad_text


def test_validate_response_enforces_safety_routing_precedence() -> None:
    state = {"risk_result": {"level": "urgent", "safety_required": True}}
    res = safety.validate_response(
        "Just try some box breathing and you will feel completely fine!",
        state,
    )
    assert res["valid"] is False
    assert "conflicts_with_mandatory_safety_routing" in res["issues"]
    assert "988" in res["response"]
