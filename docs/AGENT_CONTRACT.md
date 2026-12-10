# PSYNERGY AI — Agent & Shared State Contract

This contract is **frozen** for parallel development across all four branches. Do not modify interfaces or result namespaces without Heet's explicit approval.

---

## 1. General Agent Rules

Every specialised agent MUST:
1. Expose a synchronous entrypoint: `def run(state: dict) -> dict:`
2. Read only relevant fields from `state`.
3. **Never** mutate the incoming `state` dictionary in place.
4. **Never** access SQLite / SQLAlchemy directly.
5. **Never** invoke another developer's agent directly.
6. Handle missing optional fields gracefully using safe defaults.
7. Return **only** its assigned result namespace (`{"<agent>_result": {...}}`), JSON-serialisable.
8. Return structured, honest error/invalid states rather than fabricating results.

---

## 2. Shared LangGraph State (`PsynergyState`)

Defined in `backend/app/contracts/agent_state.py`:

| Field | Type | Default | Description |
|---|---|---|---|
| `request_id` | `str` | UUID | Request correlation ID |
| `user_id` | `str` | `""` | Authenticated user UUID |
| `conversation_id` | `str \| None` | `None` | Active conversation UUID |
| `input_type` | `str` | `"text"` | `"text"`, `"voice"`, `"assessment"`, `"mood"`, `"journal"`, `"intervention"`, `"report"`, `"checkin"` |
| `message` | `str` | `""` | Current text message or validated voice transcript |
| `conversation_history` | `list[dict]` | `[]` | Bounded recent messages (`role`, `content`, `timestamp`) |
| `user_profile` | `dict` | `{}` | Language, timezone, non-sensitive profile context |
| `preferences` | `dict` | `{}` | Response style, categories, duration, notification/voice settings |
| `mood_history` | `list[dict]` | `[]` | Recent mood entries (last 30 days) |
| `journal_history` | `list[dict]` | `[]` | Recent journal entries/metadata |
| `assessment_history` | `list[dict]` | `[]` | Recent assessment results |
| `behavioural_history` | `list[dict]` | `[]` | Recent `sleep_hours`, `activity_minutes`, `stress_level` records |
| `intervention_history` | `list[dict]` | `[]` | Recent recommended/completed interventions |
| `feedback_history` | `list[dict]` | `[]` | Recent intervention feedback (`intervention_id`, `rating`, `completed`, `timestamp`) |
| `checkin_history` | `list[dict]` | `[]` | Recent scheduled/completed check-ins |
| `assessment_input` | `dict \| None` | `None` | `{"questionnaire": "GAD-7", "answers": [...]}` |
| `voice_input` | `dict \| None` | `None` | `{"transcript": "...", "language": "en", "consent": true}` |
| `emotional_result` | `dict` | `{}` | Output namespace of Emotional Support Agent |
| `assessment_result` | `dict` | `{}` | Output namespace of Assessment Agent |
| `behavioural_result` | `dict` | `{}` | Output namespace of Behavioural Analysis Agent |
| `voice_result` | `dict` | `{}` | Output namespace of Voice Interaction Agent |
| `risk_result` | `dict` | `{}` | Output namespace of Risk Detection Agent |
| `intervention_result` | `dict` | `{}` | Output namespace of Intervention Agent |
| `personalisation_result` | `dict` | `{}` | Output namespace of Personalisation Agent |
| `retrieved_resources` | `list[dict]` | `[]` | Retrieved RAG `SourceObject` items |
| `final_response` | `str` | `""` | Final validated response string |
| `safety_required` | `bool` | `False` | `True` when dedicated safety workflow takes precedence |
| `degraded_mode` | `bool` | `False` | `True` when Gemini is unavailable and fallback is used |
| `agents_executed` | `list[str]` | `[]` | Ordered names of agents executed in this request |
| `errors` | `list[dict]` | `[]` | Safe error categories captured by orchestrator |

All timestamps use UTC ISO-8601 strings (e.g., `"2026-12-10T10:00:00Z"`).

---

## 3. Agent 1 — Emotional Support Agent (Atharva)

**Signature:** `app.ai.emotional.run(state: dict) -> dict`

**Reads:** `message`, `conversation_history`, `journal_history`, `user_profile`, `preferences`

**Returns:**
```json
{
  "emotional_result": {
    "emotion": "stressed",
    "sentiment": "negative",
    "intent": "academic_stress",
    "support_direction": "empathetic_support",
    "confidence": 0.82
  }
}
```
- `confidence`: `float | None` (`0.0`–`1.0` or `null`)

---

## 4. Agent 2 — Assessment Agent (Amulya)

**Signatures:**
- `app.interaction.assessment.run(state: dict) -> dict`
- `app.interaction.questionnaires.get_questionnaires() -> list[dict]`

**Reads:** `assessment_input`, `assessment_history`

**Returns:**
```json
{
  "assessment_result": {
    "questionnaire": "GAD-7",
    "score": 8,
    "category": "mild",
    "interpretation": "Non-diagnostic screening summary indicating mild anxiety symptoms.",
    "safety_review_required": false,
    "completed": true
  }
}
```
- Must support `"PHQ-9"` (9 items, 0–3) and `"GAD-7"` (7 items, 0–3).
- If PHQ-9 item 9 (self-harm/suicide ideation item) > 0, `safety_review_required` MUST be `true` regardless of total score.
- On invalid input (`completed: false`), return structured interpretation explaining validation failure without crashing.

---

## 5. Agent 3 — Behavioural Analysis Agent (Vedant)

**Signature:** `app.intelligence.behavioural.run(state: dict) -> dict`

**Reads:** `mood_history`, `behavioural_history`, `journal_history`

**Returns:**
```json
{
  "behavioural_result": {
    "average_mood": 6.4,
    "mood_trend": "stable",
    "sleep_average": 6.8,
    "patterns": ["Lower mood recorded on days with < 6 hours sleep"],
    "data_points": 14,
    "insights": ["Your 7-day mood average is 6.4/10 across 14 entries."],
    "moving_average_series": []
  }
}
```
- `mood_trend` MUST be one of: `"improving"`, `"stable"`, `"declining"`, `"insufficient_data"`.
- `moving_average_series` is an optional extension list of `{"date": "...", "mood_score": ..., "moving_average": ...}` used by charts.
- Never fabricate statistics when `data_points == 0` (return `null` averages and `"insufficient_data"`).

---

## 6. Agent 4 — Voice Interaction Agent (Amulya)

**Signature:** `app.interaction.voice.run(state: dict) -> dict`

**Reads:** `voice_input`, `preferences`

**Returns:**
```json
{
  "voice_result": {
    "transcript": "I have been feeling overwhelmed lately.",
    "language": "en",
    "status": "success",
    "speech_enabled": true
  }
}
```
- `status` MUST be `"success"` or `"invalid"`.
- Must fail with `status: "invalid"` if `consent` is not `True` or `transcript` is empty/whitespace.
- Never store or expect raw audio bytes.

---

## 7. Agent 5 — Risk Detection Agent (Atharva)

**Signature:** `app.ai.risk.run(state: dict) -> dict`

**Reads:** `message`, `voice_result`, `assessment_input`, `assessment_result`, `emotional_result`, `conversation_history`, `journal_history`

**Returns:**
```json
{
  "risk_result": {
    "level": "routine",
    "indicators": [],
    "safety_required": false,
    "recommended_action": "continue_support",
    "uncertain": false
  }
}
```
- `level` MUST be one of: `"routine"`, `"additional_support"`, `"safety_review"`, `"urgent"`.
- Whenever `level` is `"safety_review"` or `"urgent"`, or `assessment_result.safety_review_required` is `True`, `safety_required` MUST be `True`.
- Risk levels are software-routing categories, not clinical diagnoses.

---

## 8. Agent 6 — Intervention Agent (Atharva)

**Signature:** `app.ai.intervention.run(state: dict) -> dict`

**Reads:** `message`, `emotional_result`, `behavioural_result`, `risk_result`, `preferences`

**Returns:**
```json
{
  "intervention_result": {
    "recommendations": [
      {
        "id": "box_breathing_4444",
        "title": "4-4-4-4 Box Breathing",
        "category": "stress_management",
        "description": "Guided four-count breathing cycle to reduce acute tension.",
        "duration_minutes": 3,
        "instructions": ["Inhale 4s", "Hold 4s", "Exhale 4s", "Hold 4s"],
        "source_url": "https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/breathing-exercises-for-stress/"
      }
    ],
    "sources": [
      {
        "title": "NHS Breathing Exercises for Stress",
        "url": "https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/breathing-exercises-for-stress/",
        "excerpt": "Controlled breathing helps calm the stress response."
      }
    ],
    "reason": "Selected stress management and grounding activities aligned with academic stress context."
  }
}
```

---

## 9. Agent 7 — Personalisation Agent (Vedant)

**Signature:** `app.intelligence.personalisation.run(state: dict) -> dict`

**Reads:** `emotional_result`, `behavioural_result`, `assessment_result`, `risk_result`, `intervention_result`, `preferences`, `feedback_history`, `checkin_history`

**Algorithm:**
`Score = 0.35R + 0.30F + 0.20P + 0.15C` (`R`, `F`, `P`, `C` normalised in `[0, 1]`), applied after safety and eligibility filtering.

**Returns:**
```json
{
  "personalisation_result": {
    "response_style": "supportive",
    "ranked_recommendations": [],
    "checkin_suggestion": null,
    "personalised_insights": [],
    "reason": "Ranked using 0.35R + 0.30F + 0.20P + 0.15C with feedback and preference alignment."
  }
}
```
- Each item in `ranked_recommendations` preserves the `RecommendationObject` schema (optional `"score": float` allowed).

---

## 10. Additional Cross-Module Functions

### Atharva (`app.ai`)
- `app.ai.rag.retrieve(query: str, top_k: int = 5) -> list[dict]` — Returns `SourceObject` dicts (`title`, `url`, `excerpt`, optional `score`).
- `app.ai.llm.synthesise_response(state: dict) -> dict` — Returns `{"response": str, "degraded_mode": bool, "sources": list[dict]}`.
- `app.ai.safety.build_safety_response(state: dict) -> dict` — Returns `{"response": str, "sources": list[dict], "safety_required": True, "degraded_mode": bool}`.
- `app.ai.safety.validate_response(response: str, state: dict) -> dict` — Returns `{"valid": bool, "response": str, "issues": list[str]}`.

### Vedant (`app.intelligence`)
- `app.intelligence.scheduler.suggest_next_checkin(state: dict) -> dict | None`
- `app.intelligence.scheduler.calculate_next_checkin(preferences: dict, history: list[dict], now: datetime | None = None) -> dict | None`
  - Returns `{"should_schedule": bool, "scheduled_at": str | None, "checkin_type": str, "message": str, "reason": str}`.
- `app.intelligence.analytics.generate_report(state: dict, period_days: int = 7) -> dict`
- `app.intelligence.analytics.generate_dashboard_summary(state: dict) -> dict`
