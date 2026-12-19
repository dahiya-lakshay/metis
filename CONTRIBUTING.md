# Contributing

## Branches

| Branch | Purpose |
|---|---|
| `main` | Released, stable code. Updated only by merging `develop`. |
| `develop` | Integration branch. Every topic branch merges here first. |
| `feature/<name>` | New functionality |
| `fix/<name>` | Bug fixes |
| `refactor/<name>` | Behaviour-preserving restructuring |
| `test/<name>` | Test-only changes |
| `docs/<name>` | Documentation |
| `ci/<name>` | Build and CI pipeline changes |

Branch from `develop`, keep each branch to one concern, and merge back with a merge commit
(`--no-ff`) so the branch stays visible in history. Delete the branch after it is merged.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org): `type(scope): summary`, where
type is one of `feat`, `fix`, `refactor`, `test`, `docs`, `build`, `ci`, `chore` or `style`.
Write the summary in the imperative and use the body to explain *why* the change was needed.

```
fix(analytics): plot latency_ms so the latency chart renders data

GET /analytics/latency returns {timestamp, latency_ms} points, but the
chart read avg_latency_ms, so it stayed empty.
```

## Before opening a pull request

```bash
cd backend && ruff check app tests && pytest
cd frontend && npm run lint && npm run build
```

CI runs the same checks plus a Docker image build. Two project rules apply to every change:

1. Never show invented data. If the backend cannot provide a value, the UI shows it as
   unavailable.
2. Every UI control must call a real `/api/v1` endpoint.

Changes to `backend/app/models/schemas.py` must update `frontend/src/types/index.ts` in the
same pull request.
