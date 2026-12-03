# Security Policy

## Reporting a vulnerability

Please do **not** open a public issue. Use GitHub's [private vulnerability reporting](https://github.com/Gauravkkaushal/CivicLens/security/advisories/new) or email **Gaurav457th@gmail.com** with steps to reproduce and the impact you expect.

You can expect an acknowledgement within 3 days and a fix or a plan within 14 days for confirmed issues.

## Supported versions

Only the latest commit on `main` (what the live demo runs) receives security fixes.

## What is in place

- bcrypt password hashing; HS256 JWT sessions in an `httpOnly`, `SameSite=Lax`, `Secure` (in production) cookie
- The app refuses to start in production with the development JWT secret
- Revocable sessions: password change and `POST /auth/logout-all` bump a per-user token version
- Rate limits on login (per IP and per email), signup, guest creation, password change and the paid voice endpoints
- Origin check on cookie-authenticated writes, and a CORS allowlist of origins, methods and headers
- Ownership checks that return 404 on every project route
- Pinned backend dependencies, `pip-audit` and `npm audit` in CI, CodeQL, Dependabot
- Non-root containers with health checks

## Known limitations

- Rate limits are held in memory per API process. Behind several replicas, move them to Redis.
- Market refreshes run as in-process background tasks; a restart interrupts them (stale snapshots are recovered on startup).
