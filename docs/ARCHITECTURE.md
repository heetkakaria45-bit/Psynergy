# PSYNERGY AI — System Architecture

## 1. High-Level Flow

```text
React Frontend (Vite + TypeScript + Tailwind)
        │  HTTPS / Bearer JWT
        ▼
FastAPI REST API (/api/v1)
        │  Auth + Pydantic Validation + Request-Scoped SQLite Session
        ▼
Persistent Context Loader (orchestration/context.py)
        │  Bounded historical records (profile, prefs, moods, assessments, feedback)
        ▼
LangGraph StateGraph Orchestrator (orchestration/graph.py)
        │  Conditional routing across 7 specialised agents + tracing
        ├──▶ Risk Detection Agent (app.ai.risk) ──[safety_required]──▶ Dedicated Safety Workflow
        ├──▶ Voice Interaction Agent (app.interaction.voice)
        ├──▶ Assessment Agent (app.interaction.assessment)
        ├──▶ Emotional Support Agent (app.ai.emotional)
        ├──▶ Behavioural Analysis Agent (app.intelligence.behavioural)
        ├──▶ Intervention Agent (app.ai.intervention) + TF-IDF RAG (app.ai.rag)
        └──▶ Personalisation Agent (app.intelligence.personalisation)
        │
        ▼
Response Builder (orchestration/response_builder.py)
        │  Gemini Synthesis (app.ai.llm) + Safety Validation (app.ai.safety)
        ▼
SQLite Persistence + Agent Run Traces + In-App Scheduled Check-ins
```

## 2. Seven Specialised Agents

1. **Emotional Support Agent (`app.ai.emotional`)** — Analyses message emotion, sentiment, conversational intent, and support direction.
2. **Assessment Agent (`app.interaction.assessment`)** — Validates and deterministically scores supported questionnaires (PHQ-9, GAD-7) with non-diagnostic interpretations and safety-review flagging.
3. **Behavioural Analysis Agent (`app.intelligence.behavioural`)** — Computes descriptive statistics, moving averages, mood trends (`improving`, `stable`, `declining`, `insufficient_data`), and sleep/activity patterns from persisted records.
4. **Voice Interaction Agent (`app.interaction.voice`)** — Validates explicit voice consent and normalises browser Web Speech API transcripts without storing raw audio.
5. **Risk Detection Agent (`app.ai.risk`)** — Screens messages, journal entries, and assessment flags using deterministic rules and contextual checks; assigns routing categories (`routine`, `additional_support`, `safety_review`, `urgent`).
6. **Intervention Agent (`app.ai.intervention`)** — Retrieves curated psychological resources via TF-IDF + cosine similarity (`app.ai.rag`) and produces structured coping/grounding/journaling candidates.
7. **Personalisation Agent (`app.intelligence.personalisation`)** — Filters eligible candidates and ranks them via `Score = 0.35R + 0.30F + 0.20P + 0.15C` using context relevance, feedback history, user preferences, and practical compatibility.

*(The LangGraph orchestrator is central coordination infrastructure, not an eighth agent.)*

## 3. LangGraph Orchestration & Safety Precedence

- Built with `langgraph.graph.StateGraph` over `PsynergyState`.
- Conditional edges ensure not every agent runs on every request (e.g., mood check-ins do not run Voice or Assessment; voice requests run Voice first; text chat runs Risk Detection first).
- **Safety Precedence:** Whenever `risk_result.safety_required` is `True` (or risk detection fails, triggering conservative fallback), ordinary intervention recommendations are suppressed, `app.ai.safety.build_safety_response(state)` produces supportive crisis-resource guidance, and `app.ai.safety.validate_response(response, state)` validates the final output.

## 4. Database Architecture

- **Engine:** SQLite (`sqlite:///./psynergy.db` by default) via SQLAlchemy 2.x with `PRAGMA foreign_keys=ON`.
- **Entities (15 tables):** Users, User Profiles, User Preferences, Consent Records, Conversations, Messages, Mood Entries, Journal Entries, Assessments, Behavioural Records, Interventions, Intervention Feedback, Check-ins, Risk Flags, Agent Runs.
- **Privacy & Isolation:** UUID primary keys, UTC timestamps, password hashing via Argon2id, strict per-user ownership checks on every query, and agent execution logs stripped of raw private conversation text.

## 5. RAG & LLM Integration

- Centralised Gemini client in `app.ai.llm` configured via `GEMINI_API_KEY`, `GEMINI_MODEL`, and `GEMINI_TIMEOUT_SECONDS`.
- Local curated repository in `backend/resources/` indexed with TF-IDF and cosine similarity (`app.ai.rag`). Retrieved snippets are treated strictly as untrusted reference context, never system instructions.
- When Gemini is unavailable or unconfigured, `degraded_mode=True` is returned honestly with deterministic/curated fallback responses.

## 6. Proactive Check-in Scheduler

- `app.orchestration.scheduler_worker` pairs APScheduler with Vedant's `calculate_next_checkin` / `suggest_next_checkin` functions.
- Enforces explicit notification consent, quiet hours, frequency (`daily`, `every_two_days`, `weekly`, `disabled`), and DB-level uniqueness/locking to prevent duplicate active check-ins.

## 7. Frontend-Backend Communication

- React SPA (`http://localhost:5173`) communicates with FastAPI (`http://127.0.0.1:8000/api/v1`) via JSON REST endpoints and `Authorization: Bearer <token>`.
- Browser Web Speech Recognition and Speech Synthesis run client-side; only validated transcripts (with explicit consent) are sent to `POST /api/v1/chat/voice`.
