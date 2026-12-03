## What and why

<!-- One or two sentences. Link the issue: Closes #123 -->

## How it was tested

- [ ] `ruff check .` and `pytest` in `backend/` (with PostGIS if the change touches the API or database)
- [ ] `npm run lint`, `npm run typecheck`, `npm test` in `frontend/`
- [ ] New migration? `alembic upgrade head && alembic downgrade -1 && alembic upgrade head`
- [ ] Model or number changes are reflected in `docs/MODEL.md`

## Screenshots

<!-- For UI changes -->
