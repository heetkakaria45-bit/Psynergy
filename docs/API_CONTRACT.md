# PSYNERGY AI — REST API Contract

**Base URL:** `http://127.0.0.1:8000/api/v1`

- **Authentication:** `Authorization: Bearer <access_token>` for all endpoints except `/health`, `/auth/register`, `/auth/login`, and `/safety/resources`.
- **Timestamps:** UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
- **List Wrapper:** All list endpoints return `{"items": [...], "total": <int>}`.
- **Standard Error Format:** `{"detail": "<human-readable message>"}` with standard HTTP status codes (`400`, `401`, `403`, `404`, `409`, `422`, `503`).

---

## 1. System

### `GET /health`
- **Auth:** None
- **Response (`200`):**
```json
{
  "status": "ok",
  "app_name": "PSYNERGY AI",
  "environment": "development",
  "timestamp": "2026-12-10T12:00:00Z"
}
```

---

## 2. Authentication & User Management

### `POST /auth/register`
- **Auth:** None
- **Request:** `{"email": "user@example.com", "password": "StrongPassword123!", "display_name": "Alex", "language": "en", "timezone": "UTC"}`
- **Response (`201`):**
```json
{
  "access_token": "<jwt>",
  "token_type": "bearer",
  "expires_in_minutes": 60,
  "user": {
    "id": "uuid",
    "email": "user@example.com",
    "display_name": "Alex",
    "is_active": true,
    "is_demo": false,
    "created_at": "2026-12-10T12:00:00Z"
  }
}
```
- **Errors:** `409` duplicate email, `422` validation error.

### `POST /auth/login`
- **Auth:** None
- **Request:** `{"email": "user@example.com", "password": "StrongPassword123!"}`
- **Response (`200`):** Same `TokenResponse` as `/auth/register`.
- **Errors:** `401` invalid credentials.

### `GET /users/me`
- **Auth:** Bearer
- **Response (`200`):**
```json
{
  "user": {"id": "uuid", "email": "user@example.com", "display_name": "Alex", "is_active": true, "is_demo": false, "created_at": "2026-12-10T12:00:00Z"},
  "profile": {"id": "uuid", "user_id": "uuid", "language": "en", "timezone": "UTC", "profile_context": {}, "updated_at": "2026-12-10T12:00:00Z"},
  "preferences": {
    "response_style": "supportive",
    "preferred_intervention_categories": [],
    "preferred_duration_minutes": 10,
    "notifications_enabled": false,
    "notification_frequency": "disabled",
    "preferred_checkin_time": "09:00",
    "quiet_hours_enabled": true,
    "quiet_hours_start": "22:00",
    "quiet_hours_end": "08:00",
    "voice_enabled": false,
    "updated_at": "2026-12-10T12:00:00Z"
  },
  "consents": []
}
```

### `PATCH /users/preferences`
- **Auth:** Bearer
- **Request:** Partial update of any preference fields (`response_style`, `preferred_intervention_categories`, `preferred_duration_minutes`, `notifications_enabled`, `notification_frequency`, `preferred_checkin_time`, `quiet_hours_enabled`, `quiet_hours_start`, `quiet_hours_end`, `voice_enabled`, `language`, `timezone`).
- **Response (`200`):** Updated `UserPreferencesSchema`.

### `POST /users/consent`
- **Auth:** Bearer
- **Request:** `{"consent_type": "voice_processing", "granted": true, "policy_version": "1.0"}` (`consent_type` in `"voice_processing"`, `"notifications"`, `"ai_processing"`).
- **Response (`200`):** `ConsentRecordSchema`.

### `DELETE /users/me`
- **Auth:** Bearer
- **Response (`200`):** `{"deleted": true, "message": "Account and associated personal records deleted."}`

---

## 3. Conversations & Chat

### `POST /conversations`
- **Auth:** Bearer
- **Request:** `{"title": "Exam stress check-in"}` (`title` optional)
- **Response (`201`):** `{"id": "uuid", "user_id": "uuid", "title": "Exam stress check-in", "created_at": "...", "updated_at": "..."}`

### `GET /conversations`
- **Auth:** Bearer
- **Response (`200`):** `{"items": [ConversationSchema], "total": 1}`

### `GET /conversations/{id}/messages`
- **Auth:** Bearer (owner only)
- **Response (`200`):** `{"items": [{"id": "uuid", "conversation_id": "uuid", "role": "user", "content": "...", "created_at": "...", "relevant_metadata": {}}], "total": 1}`
- **Errors:** `404` if conversation does not exist or belongs to another user.

### `POST /chat/message`
- **Auth:** Bearer
- **Request:** `{"conversation_id": null, "message": "I have exams next week and I feel overwhelmed."}`
- **Response (`200`):**
```json
{
  "request_id": "uuid",
  "conversation_id": "uuid",
  "response": "Generated supportive response",
  "recommendations": [],
  "sources": [],
  "safety_required": false,
  "degraded_mode": false,
  "agents_executed": ["Risk Detection Agent", "Emotional Support Agent", "Intervention Agent", "Personalisation Agent"]
}
```
- **Errors:** `422` invalid/empty message, `404` unknown conversation, `503` if required AI module is missing during incomplete dev integration.

### `POST /chat/voice`
- **Auth:** Bearer
- **Request:** `{"conversation_id": null, "transcript": "I have been feeling overwhelmed lately.", "language": "en", "consent": true}`
- **Response (`200`):** Same `ChatResponse` schema as `POST /chat/message`.
- **Errors:** `400` / `422` if `consent` is `false` or Voice Interaction Agent returns `status: "invalid"`.

---

## 4. Mood & Journaling

### `POST /mood`
- **Auth:** Bearer
- **Request:** `{"mood_score": 6, "emotion": "calm", "notes": "Feeling steadier today"}` (`mood_score` int `1..10`)
- **Response (`201`):** `{"entry": MoodEntrySchema, "behavioural_result": BehaviouralResult | null, "safety_required": false}`

### `GET /mood/history`
- **Auth:** Bearer
- **Query:** `?days=30` (optional, default 30)
- **Response (`200`):** `{"items": [MoodEntrySchema], "total": 0}`

### `POST /journal`
- **Auth:** Bearer
- **Request:** `{"content": "Today was busy...", "request_reflection": false}`
- **Response (`201`):** `{"entry": JournalEntrySchema, "emotional_result": EmotionalResult | null, "behavioural_result": BehaviouralResult | null, "reflection": null, "safety_required": false}`

### `GET /journal`
- **Auth:** Bearer
- **Response (`200`):** `{"items": [JournalEntrySchema], "total": 0}`

---

## 5. Psychological Assessments

### `GET /assessments/questionnaires`
- **Auth:** Bearer
- **Response (`200`):** `{"items": [QuestionnaireDefinitionSchema], "total": 2}`

### `POST /assessments/submit`
- **Auth:** Bearer
- **Request:** `{"questionnaire": "GAD-7", "answers": [0, 1, 2, 0, 1, 2, 0]}`
- **Response (`201`):**
```json
{
  "assessment": {
    "id": "uuid",
    "questionnaire": "GAD-7",
    "questionnaire_version": "1.0",
    "answers": [0, 1, 2, 0, 1, 2, 0],
    "score": 6,
    "category": "mild",
    "interpretation": "Non-diagnostic screening summary.",
    "safety_review_required": false,
    "timestamp": "2026-12-10T12:00:00Z"
  },
  "assessment_result": {},
  "risk_result": {},
  "safety_required": false,
  "safety_guidance": null
}
```

### `GET /assessments/history`
- **Auth:** Bearer
- **Response (`200`):** `{"items": [AssessmentEntrySchema], "total": 0}`

---

## 6. Behavioural Records & Insights

### `POST /behaviour/records`
- **Auth:** Bearer
- **Request:** `{"record_type": "sleep_hours", "value": 7.0}` (`record_type` in `"sleep_hours"`, `"activity_minutes"`, `"stress_level"`)
- **Response (`201`):** `{"id": "uuid", "record_type": "sleep_hours", "value": 7.0, "unit": "hours", "timestamp": "..."}`

### `GET /behaviour/insights`
- **Auth:** Bearer
- **Query:** `?days=30`
- **Response (`200`):** `{"behavioural_result": BehaviouralResult, "period_days": 30}`

---

## 7. Interventions & Feedback

### `GET /interventions/recommended`
- **Auth:** Bearer
- **Response (`200`):** `{"recommendations": [RecommendationObject], "sources": [SourceObject], "reason": "...", "safety_required": false}`

### `POST /interventions/{id}/feedback`
- **Auth:** Bearer
- **Note:** `{id}` is the stable catalogue `intervention_identifier` (or stored intervention record ID; backend resolves both for the user).
- **Request:** `{"rating": 4, "completed": true}` (`rating` int `1..5`)
- **Response (`201`):** `{"id": "uuid", "intervention_id": "box_breathing_4444", "rating": 4, "completed": true, "timestamp": "..."}`

---

## 8. Proactive Check-ins

### `GET /checkins`
- **Auth:** Bearer
- **Response (`200`):** `{"items": [CheckinSchema], "total": 0}`

### `POST /checkins/preferences`
- **Auth:** Bearer
- **Request:** `CheckinPreferencesRequest` (supports `notifications_enabled`, `notification_frequency`, `preferred_checkin_time`, `quiet_hours_enabled`, `quiet_hours_start`, `quiet_hours_end`, `timezone`, `consent_granted`, `demo_immediate`)
- **Response (`200`):** `{"preferences": UserPreferencesSchema, "scheduled_checkin": CheckinSchema | null}`

### `POST /checkins/{id}/respond`
- **Auth:** Bearer (owner only)
- **Request:** `{"response": "Feeling better after resting.", "mood_score": 7}`
- **Response (`200`):** Updated `CheckinSchema`.

---

## 9. Dashboard & Progress Reports

### `GET /dashboard/summary`
- **Auth:** Bearer
- **Response (`200`):** `DashboardSummaryResponse` (computed via `app.intelligence.analytics.generate_dashboard_summary`).

### `GET /reports/weekly`
- **Auth:** Bearer
- **Response (`200`):** `ReportResponse` (`period_days=7` via `app.intelligence.analytics.generate_report`).

### `GET /reports/monthly`
- **Auth:** Bearer
- **Response (`200`):** `ReportResponse` (`period_days=30` via `app.intelligence.analytics.generate_report`).

---

## 10. Safety & Agent Execution Monitor

### `GET /safety/resources`
- **Auth:** None (always accessible)
- **Response (`200`):** `{"items": [SafetyResourceItem], "total": <int>, "disclaimer": "..."}`

### `GET /debug/agent-runs`
- **Auth:** Bearer (restricted to development/demo mode when `ENABLE_DEBUG_MONITOR=true`)
- **Query:** `?request_id=<uuid>&limit=50`
- **Response (`200`):** `{"items": [AgentRunSchema], "total": 0}`
- **Errors:** `403` when `ENABLE_DEBUG_MONITOR=false`.
