# PSYNERGY AI — Exclusive File Ownership

To prevent Git merge conflicts during parallel one-day development, every directory and file in the repository is assigned to a single owner.

## Ownership Matrix

### Heet (`feat/heet-core`)
- Root files: `AGENTS.md`, `README.md`, `.gitignore`
- Documentation: `docs/**`
- Backend entry & contracts: `backend/app/__init__.py`, `backend/app/main.py`, `backend/app/contracts/**`
- Backend API & DB: `backend/app/api/**`, `backend/app/database/**`
- Backend orchestration: `backend/app/orchestration/**`
- Integration tests: `backend/tests/integration/**`
- Core backend config: `backend/requirements.txt`, `backend/.env.example`

### Amulya (`feat/amulya-fullstack`)
- Entire frontend: `frontend/**`
- Interaction agents: `backend/app/interaction/**`
- Interaction tests: `backend/tests/interaction/**`
- Interaction dependencies: `backend/requirements-interaction.txt`

### Atharva (`feat/atharva-ai`)
- AI & safety modules: `backend/app/ai/**`
- Curated psychological RAG knowledge repository: `backend/resources/**`
- AI tests: `backend/tests/ai/**`
- AI dependencies: `backend/requirements-ai.txt`

### Vedant (`feat/vedant-intelligence`)
- Intelligence & analytics modules: `backend/app/intelligence/**`
- Intelligence tests: `backend/tests/intelligence/**`
- Intelligence dependencies: `backend/requirements-intelligence.txt`

## Cross-Team Issue Reporting Protocol

If you discover a defect or missing interface outside your ownership boundary:
1. Do **not** edit the file directly.
2. Share a report with the owner containing:
   - File path
   - Description of the issue
   - Expected behaviour
   - Actual behaviour
   - Suggested correction
3. Use local mocks/fixtures inside your own `backend/tests/<your-area>/` directory until the fix is merged.
