#PSYNERGY AI — AGENTS.md

## 1. Project Overview

**PSYNERGY AI: A Smart Multi-Agent Artificial Intelligence Framework for Personalized and Proactive Psychological Health Support**

PSYNERGY AI is a multi-agent psychological wellness-support prototype integrating conversational intelligence, validated non-diagnostic psychological assessments (PHQ-9, GAD-7), longitudinal behavioural analytics, browser-based voice interaction, TF-IDF Retrieval-Augmented Generation (RAG), adaptive personalisation, and proactive scheduled check-ins coordinated by a central LangGraph `StateGraph`.

**Non-Clinical Disclaimer:** PSYNERGY AI is a psychological wellness-support prototype for academic demonstration. It is NOT a medical device, clinical diagnostic system, or replacement for qualified psychologists or psychiatrists. It must never diagnose disorders, prescribe medication, claim clinical effectiveness, encourage AI dependency, or discourage professional care.

---

## 2. Team Structure & Exclusive File Ownership

| Developer | Role | Git Branch | Exclusive File Ownership |
|---|---|---|---|
| **Heet** | System Architecture, Backend, Database, Auth, LangGraph Orchestration & Integration Lead | `feat/heet-core` | Root files (`AGENTS.md`, `README.md`, `.gitignore`), `docs/**`, `backend/app/__init__.py`, `backend/app/main.py`, `backend/app/contracts/**`, `backend/app/api/**`, `backend/app/database/**`, `backend/app/orchestration/**`, `backend/tests/integration/**`, `backend/requirements.txt`, `backend/.env.example` |
| **Amulya** | Full-Stack Development & Multimodal AI (Frontend, Assessment Agent, Voice Interaction Agent) | `feat/amulya-fullstack` | `frontend/**`, `backend/app/interaction/**`, `backend/tests/interaction/**`, `backend/requirements-interaction.txt` |
| **Atharva** | Generative AI, NLP & RAG (Emotional Support, Risk Detection, Intervention, Gemini LLM, TF-IDF RAG, Safety) | `feat/atharva-ai` | `backend/app/ai/**`, `backend/resources/**`, `backend/tests/ai/**`, `backend/requirements-ai.txt` |
| **Vedant** | Machine Learning & Adaptive Intelligence (Behavioural Analysis, Personalisation, Scheduling Logic, Analytics) | `feat/vedant-intelligence` | `backend/app/intelligence/**`, `backend/tests/intelligence/**`, `backend/requirements-intelligence.txt` |

### Strict Ownership Rules

1. **Never** modify, delete, or rename another developer's files.
2. **Never** automatically format the entire repository or regenerate the entire application.
3. **Never** independently change shared contracts (`backend/app/contracts/**` or `docs/*_CONTRACT.md`). Report missing interfaces to Heet.
4. **Never** modify another developer's requirements file or create duplicate versions of another developer's agent or API endpoints.
5. If you identify a bug outside your ownership scope, report: (1) File path, (2) Description, (3) Expected behaviour, (4) Actual behaviour, (5) Suggested correction to the owner.

---

## 3. GitHub Workflow & Branching Rules

1. The initial scaffold commit on `main` is the single baseline commit for all four feature branches (`feat/heet-core`, `feat/amulya-fullstack`, `feat/atharva-ai`, `feat/vedant-intelligence`).
2. **Never** push directly to `main` after the initial scaffold.
3. **Never** force-push, merge another developer's branch without Heet's coordination, or use `git add .` / `git add -A`.
4. Stage only explicitly authorised files inside your ownership scope.
5. Never commit `.env`, databases (`*.db`, `*.sqlite*`), `__pycache__`, `.venv`, `node_modules`, or secrets.
6. Before every commit: verify `git status`, `git branch --show-current`, run relevant tests, and inspect `git diff --cached`.
7. Heet is the sole integration owner using `integration/psynergy-final` (merge order: `feat/heet-core` -> `feat/atharva-ai` -> `feat/vedant-intelligence` -> `feat/amulya-fullstack`).

---

## 4. Seven Mandatory Agents & Shared Interfaces

Every specialised agent MUST expose `def run(state: dict) -> dict` (synchronous), read only relevant fields from `state`, avoid mutating `state`, avoid direct DB access, avoid invoking other agents directly, handle missing optional fields gracefully, and return only its assigned JSON-serialisable result namespace.

- **Amulya:** `app.interaction.assessment.run(state)`, `app.interaction.questionnaires.get_questionnaires()`, `app.interaction.voice.run(state)`
- **Atharva:** `app.ai.emotional.run(state)`, `app.ai.risk.run(state)`, `app.ai.intervention.run(state)`, `app.ai.llm.synthesise_response(state)`, `app.ai.rag.retrieve(query, top_k=5)`, `app.ai.safety.build_safety_response(state)`, `app.ai.safety.validate_response(response, state)`
- **Vedant:** `app.intelligence.behavioural.run(state)`, `app.intelligence.personalisation.run(state)`, `app.intelligence.scheduler.suggest_next_checkin(state)`, `app.intelligence.scheduler.calculate_next_checkin(preferences, history, now=None)`, `app.intelligence.analytics.generate_report(state, period_days=7)`, `app.intelligence.analytics.generate_dashboard_summary(state)`

See [docs/AGENT_CONTRACT.md](docs/AGENT_CONTRACT.md) and [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for authoritative schemas.

---

## 5. Development Priorities & Technology Stack

- **Stack:** Python 3.12+, FastAPI, Pydantic, SQLAlchemy, SQLite, LangGraph (`StateGraph`), `google-genai`, TF-IDF (`scikit-learn`), APScheduler, React + Vite + TypeScript + Tailwind CSS + Recharts + Lucide React.
- **No unapproved infrastructure:** Do NOT introduce PostgreSQL, Redis, Celery, Docker, external vector DBs, or heavy local LLM downloads.
- **P0 (Mandatory):** Auth, SQLite persistence, FastAPI REST API, 7 executable agent modules, actual LangGraph `StateGraph` orchestration, context-aware conversations, TF-IDF RAG, mood & journal tracking, PHQ-9/GAD-7 scoring, and safety workflow precedence.
- **P1:** Browser STT/TTS voice interaction, weighted personalisation (`0.35R + 0.30F + 0.20P + 0.15C`), behavioural trend analytics, adaptive scheduler, in-app check-ins, weekly/monthly reports, execution monitor, full responsive UI.

---

## 6. Safety, Privacy & Testing Requirements

- Safety routing (`safety_required=True`) MUST override and suppress ordinary intervention recommendations.
- Risk categories (`routine`, `additional_support`, `safety_review`, `urgent`) are software-routing decisions, never clinical diagnoses.
- If Gemini fails or is unconfigured, enter honest `degraded_mode=True` with deterministic/curated fallback—never fabricate LLM output or citations.
- Require explicit consent for voice processing and notifications; never store raw audio.
- Never fabricate test results, agent execution timings, or statistics.
- Backend must pass `pytest`; frontend must pass `npm run build`.
