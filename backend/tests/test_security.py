"""Auth hardening: rate limits, session revocation, cross-site write blocking, security headers."""
import time

import pytest

from app.ratelimit import RULES, Rule, _Store

pytestmark = pytest.mark.db

PW = "correct-horse-1"


def signup(client, email):
    r = client.post("/api/v1/auth/signup", json={"email": email, "password": PW, "name": "T"})
    assert r.status_code == 201, r.text
    return r


# ---------- limiter unit tests (no database) ----------

def test_sliding_window_blocks_then_recovers():
    store, rule = _Store(), Rule(3, 10)
    assert [store.hit("k", rule, now=t) for t in (0, 1, 2)] == [0, 0, 0]
    retry = store.hit("k", rule, now=3)
    assert retry == 7  # oldest hit (t=0) leaves the window at t=10
    assert store.hit("k", rule, now=10.5) == 0
    assert store.hit("other", rule, now=3) == 0


def test_blocked_does_not_record():
    store, rule = _Store(), Rule(1, 60)
    assert store.blocked("k", rule, now=0) == 0
    assert store.blocked("k", rule, now=0) == 0
    store.hit("k", rule, now=0)
    assert store.blocked("k", rule, now=1) == 59


# ---------- API behaviour ----------

def test_login_is_rate_limited_per_email_across_ips(client):
    signup(client, "victim@example.com")
    client.post("/api/v1/auth/logout")
    for _ in range(RULES["login_failures"].limit):
        r = client.post("/api/v1/auth/login", json={"email": "victim@example.com", "password": "wrong-password-1"})
        assert r.status_code == 401
    # Even the right password is refused while the email is locked
    r = client.post("/api/v1/auth/login", json={"email": "victim@example.com", "password": PW})
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) > 0


def test_successful_login_resets_failures(client):
    signup(client, "user@example.com")
    client.post("/api/v1/auth/logout")
    for _ in range(RULES["login_failures"].limit - 1):
        client.post("/api/v1/auth/login", json={"email": "user@example.com", "password": "wrong-password-1"})
    assert client.post("/api/v1/auth/login", json={"email": "user@example.com", "password": PW}).status_code == 200
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"email": "user@example.com", "password": "wrong-password-1"}).status_code == 401


def test_guest_creation_is_rate_limited(client):
    for _ in range(RULES["guest"].limit):
        assert client.post("/api/v1/auth/guest").status_code == 201
    assert client.post("/api/v1/auth/guest").status_code == 429


def test_password_change_revokes_other_sessions(client):
    signup(client, "rotate@example.com")
    old_cookie = client.cookies.get("siq_session")
    time.sleep(1)  # distinct iat
    r = client.post("/api/v1/auth/password", json={"current_password": PW, "new_password": "even-better-horse-2"})
    assert r.status_code == 204
    # This browser got a fresh cookie and stays signed in
    assert client.get("/api/v1/auth/me").status_code == 200
    # The old token no longer works anywhere
    r = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {old_cookie}"}, cookies={"siq_session": ""})
    assert r.status_code == 401


def test_logout_everywhere(client):
    signup(client, "everywhere@example.com")
    token = client.cookies.get("siq_session")
    assert client.post("/api/v1/auth/logout-all").status_code == 204
    client.cookies.clear()
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_cross_site_writes_with_a_session_are_blocked(client):
    signup(client, "csrf@example.com")
    evil = client.post("/api/v1/auth/logout-all", headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    sandboxed = client.post("/api/v1/auth/logout-all", headers={"Origin": "null"})
    assert sandboxed.status_code == 403
    # Same host (what the Next.js proxy sends) and configured origins are fine
    assert client.get("/api/v1/auth/me").status_code == 200
    same = client.put("/api/v1/auth/preferences", json={"preferences": {"currency": "INR"}},
                      headers={"Origin": "http://testserver"})
    assert same.status_code == 200
    proxied = client.put("/api/v1/auth/preferences", json={"preferences": {"currency": "INR"}},
                         headers={"Origin": "https://civiclens.app", "X-Forwarded-Host": "civiclens.app"})
    assert proxied.status_code == 200


def test_security_headers_and_request_id(client):
    r = client.get("/api/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert client.get("/api/health").headers["X-Request-ID"]
