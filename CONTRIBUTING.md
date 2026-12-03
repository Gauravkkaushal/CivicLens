# Contributing to CivicLens

Thanks for helping. Small, focused pull requests are easiest to review.

## Setup

The quickest path is Docker Compose (see the README). For working on the code:

```bash
docker compose up -d db                     # PostGIS on :5432

cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export DATABASE_URL=postgresql://civiclens:civiclens@localhost:5432/civiclens
alembic upgrade head
uvicorn app.main:app --reload               # http://localhost:8000/docs

cd ../frontend
npm ci
API_URL=http://localhost:8000 npm run dev   # http://localhost:3000
```

## Before you open a PR

```bash
cd backend  && ruff check . && pytest
cd frontend && npm run lint && npm run typecheck && npm test
```

CI also runs migrations up → down → up, the Playwright journey, dependency audits and CodeQL.

## Conventions

- **Numbers need provenance.** Every value shown to users is labelled observed, official aggregate, derived, assumed or simulated. A new parameter needs a source in `docs/research/PARAMETER_EVIDENCE_AUDIT.csv` and a mention in `docs/MODEL.md`.
- **Database changes** go through a new Alembic revision with a working `downgrade()`.
- **API routes** check ownership with `owned_project()` and return 404 for anything the caller does not own.
- **External providers** live in `app/providers/` and must be stubbed in offline tests; live calls belong under `@pytest.mark.live`.
- **Logging** uses the standard `logging` module, never `print`. Do not log tokens, passwords or full request bodies.
- **Commits** use the imperative mood ("Add OSRM fallback") with a body that explains why.

## Reporting bugs and ideas

Use the issue templates. For security problems, see [SECURITY.md](SECURITY.md).
