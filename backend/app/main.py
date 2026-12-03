from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from .api import assistant, auth, catalog, decisions, demo, explore, field, genome, insights, projects, quickstart, scenarios, voice
from .config import get_settings
from .db import get_engine
from .engine.model import MODEL_VERSION
from .providers.http import close_client
from .security import COOKIE_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("civiclens")


_migrated = False


def migrate_once() -> None:
    """Apply Alembic migrations once per process when AUTO_MIGRATE is on (serverless hosts have no release step)."""
    global _migrated
    if _migrated or not get_settings().auto_migrate:
        return
    _migrated = True
    try:
        from pathlib import Path

        from alembic import command
        from alembic.config import Config
        root = Path(__file__).resolve().parent.parent
        cfg = Config(str(root / "alembic.ini"))
        cfg.set_main_option("script_location", str(root / "alembic"))
        command.upgrade(cfg, "head")
        log.info("migrations applied")
    except Exception as e:  # pragma: no cover
        log.error("auto-migrate failed: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings()
    migrate_once()
    try:
        from .db import session_factory
        from .services.runs import recover_stale_loading_snapshots
        with session_factory()() as db:
            recover_stale_loading_snapshots(db)
    except Exception as e:
        log.warning("Could not run recover_stale_loading_snapshots on startup: %s", e)
    yield
    await close_client()


app = FastAPI(title="CivicLens API", version="1.0.0", lifespan=lifespan,
              description="Market simulation and decision-support API. All numeric outputs come from the documented model in docs/MODEL.md.")

app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_credentials=True,
                   allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
                   expose_headers=["X-Request-ID", "Retry-After"])

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store",
}


def origin_allowed(origin: str, request: Request) -> bool:
    """Same-site check for cookie-authenticated writes (CSRF defence in depth on top of SameSite=Lax).

    Allowed: the request's own host (direct calls, or the Next.js proxy that sets X-Forwarded-Host)
    and any origin listed in CORS_ORIGINS.
    """
    if origin in get_settings().cors_origins:
        return True
    host = urlsplit(origin).netloc.lower()
    own = {h.lower() for h in (request.headers.get("x-forwarded-host"), request.headers.get("host")) if h}
    return bool(host) and host in own


@app.middleware("http")
async def guard_and_trace(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    if request.method in UNSAFE_METHODS and request.cookies.get(COOKIE_NAME):
        origin = request.headers.get("origin")
        if not origin and request.headers.get("referer"):
            parts = urlsplit(request.headers["referer"])
            origin = f"{parts.scheme}://{parts.netloc}"
        # Browsers always send Origin on cross-site writes ("null" from sandboxed frames is refused too);
        # non-browser clients such as curl and the test client send none and are let through.
        if origin and not origin_allowed(origin, request):
            log.warning("blocked cross-site %s %s from %s (request %s)", request.method, request.url.path, origin, request_id)
            return JSONResponse(status_code=403, content={"detail": "Cross-site request blocked"},
                                headers={"X-Request-ID": request_id})

    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    if response.status_code >= 500 or elapsed_ms > 5000:
        log.warning("%s %s -> %s in %.0f ms (request %s)", request.method, request.url.path, response.status_code,
                    elapsed_ms, request_id)
    return response


@app.middleware("http")
async def ensure_migrated(request: Request, call_next):
    if not _migrated and get_settings().auto_migrate:
        from fastapi.concurrency import run_in_threadpool
        await run_in_threadpool(migrate_once)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(x) for x in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Validation failed", "errors": errors})


API = "/api/v1"
for r in (auth.router, catalog.router, projects.router, field.router, scenarios.router, decisions.router, demo.router, genome.router, assistant.router, insights.router, explore.router, quickstart.router, voice.router):
    app.include_router(r, prefix=API)


@app.get("/api/health")
def health():
    db_ok, err = True, None
    try:
        with get_engine().connect() as c:
            c.execute(text("select 1"))
    except Exception as e:  # pragma: no cover
        log.error("health db error: %s", e)
        db_ok = False
        import re
        err = re.sub(r"://[^@\s]+@", "://***@", f"{type(e).__name__}: {e}")[:300]
    from .engine.economics.income import GRID_FILE, hces
    body = {"status": "ok" if db_ok else "degraded", "db": db_ok, "model_version": MODEL_VERSION,
            "real_data": {"hces_2023_24": bool(hces().get("state_deciles")), "wealth_grid": GRID_FILE.exists()}}
    if err:
        body["db_error"] = err
    return JSONResponse(status_code=200 if db_ok else 503, content=body)
