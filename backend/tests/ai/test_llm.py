"""Unit tests for the centralised Gemini LLM adapter and response synthesiser."""

from __future__ import annotations

from types import SimpleNamespace

from pydantic import BaseModel

from app.ai import llm


class _SampleSchema(BaseModel):
    emotion: str
    score: int


def test_generate_text_missing_api_key_returns_honest_degraded_mode(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    llm.reset_client_cache()

    res = llm.generate_text("Hello, how can I manage exam stress?")
    assert res["success"] is False
    assert res["degraded_mode"] is True
    assert res["content"] == ""
    assert res["error"]


def test_generate_text_empty_prompt_rejected(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    res = llm.generate_text("   ")
    assert res["success"] is False
    assert res["degraded_mode"] is True


def test_generate_text_success_with_mocked_client(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    llm.reset_client_cache()

    captured: dict = {}

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            return SimpleNamespace(text="It sounds like exams are weighing heavily on you.")

    monkeypatch.setattr(llm, "_get_client", lambda k, t: SimpleNamespace(models=_FakeModels()))

    res = llm.generate_text(
        "I am stressed about exams.",
        context={
            "user_id": "secret-user-uuid",
            "email": "student@example.com",
            "conversation_history": [{"role": "user", "content": "Reach me at student@example.com"}],
        },
    )
    assert res["success"] is True
    assert res["degraded_mode"] is False
    assert "exams" in res["content"]
    assert "secret-user-uuid" not in captured["contents"]
    assert "student@example.com" not in captured["contents"]


def test_generate_structured_recovers_fenced_json_and_validates(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    llm.reset_client_cache()

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            return SimpleNamespace(text='```json\n{"emotion": "stressed", "score": 3}\n```')

    monkeypatch.setattr(llm, "_get_client", lambda k, t: SimpleNamespace(models=_FakeModels()))
    res = llm.generate_structured("Classify", schema=_SampleSchema)
    assert res["success"] is True
    assert res["degraded_mode"] is False
    assert res["content"] == {"emotion": "stressed", "score": 3}


def test_generate_structured_rejects_malformed_json_and_schema_mismatch(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    llm.reset_client_cache()

    class _BadJsonModels:
        def generate_content(self, *, model, contents, config):
            return SimpleNamespace(text="not valid json at all")

    monkeypatch.setattr(llm, "_get_client", lambda k, t: SimpleNamespace(models=_BadJsonModels()))
    bad_json = llm.generate_structured("Classify", schema=_SampleSchema)
    assert bad_json["success"] is False
    assert bad_json["degraded_mode"] is True

    class _WrongSchemaModels:
        def generate_content(self, *, model, contents, config):
            return SimpleNamespace(text='{"emotion": "calm", "score": "not-an-int"}')

    monkeypatch.setattr(llm, "_get_client", lambda k, t: SimpleNamespace(models=_WrongSchemaModels()))
    bad_schema = llm.generate_structured("Classify", schema=_SampleSchema)
    assert bad_schema["success"] is False
    assert bad_schema["degraded_mode"] is True


def test_generate_text_retries_transient_timeout_then_degrades(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    llm.reset_client_cache()
    calls = {"count": 0}

    class _TimeoutModels:
        def generate_content(self, *, model, contents, config):
            calls["count"] += 1
            raise TimeoutError("429 rate limit timeout")

    monkeypatch.setattr(llm, "_get_client", lambda k, t: SimpleNamespace(models=_TimeoutModels()))
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    res = llm.generate_text("Hello")
    assert calls["count"] == llm.MAX_RETRIES + 1
    assert res["success"] is False
    assert res["degraded_mode"] is True


def test_synthesise_response_degraded_uses_ranked_recommendations(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    llm.reset_client_cache()

    state = {
        "message": "I have exams next week and feel overwhelmed.",
        "emotional_result": {
            "emotion": "overwhelmed",
            "sentiment": "negative",
            "intent": "academic_stress",
            "support_direction": "empathetic_acknowledgement_and_practical_support",
            "confidence": None,
        },
        "personalisation_result": {
            "response_style": "supportive",
            "ranked_recommendations": [
                {
                    "id": "study_sprint_micro_plan",
                    "title": "20-Minute Single-Task Study Reset",
                    "category": "stress_management",
                    "description": "Break study work into one 20-minute block.",
                    "duration_minutes": 10,
                    "instructions": ["Write down pending deadlines on paper."],
                    "source_url": "https://www.nimh.nih.gov/health/publications/so-stressed-out-fact-sheet",
                }
            ],
        },
        "risk_result": {"level": "routine", "safety_required": False},
    }

    res = llm.synthesise_response(state)
    assert res["degraded_mode"] is True
    assert "20-Minute Single-Task Study Reset" in res["response"]
    assert isinstance(res["sources"], list)


def test_synthesise_response_enforces_safety_precedence(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    called = {"llm": False}

    def _fail_if_called(*args, **kwargs):
        called["llm"] = True
        return {"success": True, "content": "Normal response", "degraded_mode": False, "error": None}

    monkeypatch.setattr(llm, "generate_text", _fail_if_called)

    res = llm.synthesise_response(
        {
            "message": "I want to end my life",
            "risk_result": {"level": "urgent", "safety_required": True},
        }
    )
    assert called["llm"] is False
    assert "988" in res["response"]
    assert len(res["sources"]) > 0
