# PSYNERGY AI

**Mindful Intelligence, Personalised Support**

PSYNERGY AI is a multi-agent artificial intelligence framework for personalised and proactive psychological wellness support. Built around a central LangGraph `StateGraph` orchestrator, FastAPI + SQLite backend, and React + TypeScript frontend, it coordinates seven specialised agents across conversational support, non-diagnostic screening assessments (PHQ-9, GAD-7), longitudinal behavioural analysis, browser-based voice interaction, TF-IDF RAG, weighted recommendation personalisation, and adaptive scheduled check-ins.

> **Disclaimer:** PSYNERGY AI is an academic psychological wellness-support prototype. It is **not** a medical device, clinical diagnostic tool, or substitute for licensed mental-health professionals.

---

## Architecture & Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [REST API Contract](docs/API_CONTRACT.md)
- [Agent & State Contract](docs/AGENT_CONTRACT.md)
- [File Ownership & Team Boundaries](docs/OWNERSHIP.md)
- [Integration & Release Guide](docs/INTEGRATION.md)
- [Team Rules & Agent Guide](AGENTS.md)

---

## Team & Branches

| Member | Branch | Scope |
|---|---|---|
| **Heet** | `feat/heet-core` | Core architecture, contracts, FastAPI, SQLite/SQLAlchemy, auth, LangGraph orchestration, scheduler worker, integration |
| **Amulya** | `feat/amulya-fullstack` | React + Vite + TypeScript frontend, Assessment Agent, Voice Interaction Agent |
| **Atharva** | `feat/atharva-ai` | Emotional Support Agent, Risk Detection Agent, Intervention Agent, Gemini LLM, TF-IDF RAG, Safety Validation |
| **Vedant** | `feat/vedant-intelligence` | Behavioural Analysis Agent, Personalisation Agent, Adaptive Scheduling Algorithms, Dashboard & Report Analytics |

---

## Windows PowerShell Setup (Local Development)

### Prerequisites

- **Python:** 3.12+ (verified on Windows with Python 3.12 / 3.14)
- **Node.js:** 20+ and `npm` (for `frontend/`)
- **Git**

### 1. Backend Setup

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` to set a strong `SECRET_KEY` and optional `GEMINI_API_KEY` + `GEMINI_MODEL` (for example `gemini-2.5-flash`). Never commit `.env`.

Start the FastAPI server:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Backend Base URL:** `http://127.0.0.1:8000/api/v1`
- **Health Check:** `http://127.0.0.1:8000/api/v1/health`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

Run backend tests:

```powershell
python -m pytest tests -v
```

### 2. Frontend Setup *(once Amulya's frontend scaffold is merged)*

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

- **Frontend URL:** `http://localhost:5173`

---

## Current Project Status

- **Phase Zero (Scaffold & Frozen Contracts):** Active baseline on `main`.
- **Database & Synthetic Demo Seeding:** Will be documented as `feat/heet-core` and downstream feature branches are integrated.
