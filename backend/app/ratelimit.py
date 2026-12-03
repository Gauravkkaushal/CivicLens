"""Sliding-window rate limits for endpoints that can be abused.

Login, signup and guest creation are the obvious targets: password guessing, and
spamming the users table (every guest call writes a row). The limiter keeps an
in-memory log of hit times per key, so it is exact for one API process. With several
replicas each counts separately; swap ``_Store`` for Redis behind the same methods.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException, Request, status


@dataclass(frozen=True)
class Rule:
    limit: int
    window_s: float


# Requests per window for each bucket
RULES: dict[str, Rule] = {
    "login": Rule(10, 60),            # per client IP
    "login_failures": Rule(5, 15 * 60),  # failed attempts per email, regardless of IP
    "signup": Rule(5, 60 * 60),
    "guest": Rule(10, 60 * 60),
    "password": Rule(5, 15 * 60),    # per user
    "assistant": Rule(30, 60),       # LLM-backed endpoints, per user
}


class _Store:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_sweep = 0.0

    def _window(self, key: str, now: float, window_s: float) -> deque[float]:
        q = self._hits.setdefault(key, deque())
        while q and q[0] <= now - window_s:
            q.popleft()
        return q

    def hit(self, key: str, rule: Rule, now: float | None = None) -> int:
        """Record a hit. Returns 0 if allowed, else seconds until the next one is."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._sweep(now)
            q = self._window(key, now, rule.window_s)
            if len(q) >= rule.limit:
                return max(1, math.ceil(q[0] + rule.window_s - now))
            q.append(now)
            return 0

    def blocked(self, key: str, rule: Rule, now: float | None = None) -> int:
        """Like hit() but does not record: used to check failure counters before trying."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._window(key, now, rule.window_s)
            return max(1, math.ceil(q[0] + rule.window_s - now)) if len(q) >= rule.limit else 0

    def clear(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)

    def _sweep(self, now: float) -> None:
        if now - self._last_sweep < 60:
            return
        self._last_sweep = now
        longest = max(r.window_s for r in RULES.values())
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - longest]:
            del self._hits[k]


store = _Store()


def client_ip(request: Request) -> str:
    # uvicorn runs with --proxy-headers, so request.client is the original caller behind a proxy
    return request.client.host if request.client else "unknown"


def too_many(retry_after: int) -> HTTPException:
    return HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"Too many attempts. Try again in {retry_after} seconds.",
                         headers={"Retry-After": str(retry_after)})


def enforce(bucket: str, identity: str) -> None:
    retry = store.hit(f"{bucket}:{identity}", RULES[bucket])
    if retry:
        raise too_many(retry)


def limit(bucket: str):
    """FastAPI dependency that limits a route per client IP."""
    def dependency(request: Request) -> None:
        enforce(bucket, client_ip(request))
    return dependency
