# PSYNERGY AI — Integration & Merge Guide

## 1. Baseline & Branching

1. **Scaffold Commit:** All four developers must create their feature branches from the exact Phase Zero scaffold commit on `main`.
2. **Feature Branches:**
   - `feat/heet-core`
   - `feat/amulya-fullstack`
   - `feat/atharva-ai`
   - `feat/vedant-intelligence`

## 2. Integration Branch & Merge Order

Heet creates `integration/psynergy-final` from `main` (or `feat/heet-core`) and merges one branch at a time:

1. `feat/heet-core`
2. `feat/atharva-ai`
3. `feat/vedant-intelligence`
4. `feat/amulya-fullstack`

## 3. Per-Merge Verification Checklist

After merging each branch into `integration/psynergy-final`:
- Verify zero unauthorised cross-owner file modifications (`git diff --name-only`).
- Verify `backend/app/contracts/` compatibility and required function signatures in `docs/AGENT_CONTRACT.md`.
- Install/verify updated `requirements*.txt` in the virtual environment.
- Run unit tests for that module (`pytest backend/tests/<module> -v`).
- Run integration tests (`pytest backend/tests/integration -v`).
- Ensure no `.env`, `*.db`, secrets, or fabricated fixtures remain enabled.

## 4. Final End-to-End Smoke & Build Checks

1. Set `VITE_USE_MOCK_DATA=false` in `frontend/.env`.
2. Run `npm install` and `npm run build` in `frontend/` and confirm exit code `0`.
3. Run full backend suite `python -m pytest tests -v` in `backend/`.
4. Verify all 12 demonstration scenarios (academic stress chat, PHQ-9/GAD-7 assessment, synthetic mood trend charts, feedback-driven ranking, voice interaction, proactive check-in, safety workflow, agent execution monitor, Gemini degraded mode, persistence across restart, weekly/monthly reports, two-user data isolation) using clearly labelled synthetic data.
5. Merge `integration/psynergy-final` into `main` only after full sign-off.
