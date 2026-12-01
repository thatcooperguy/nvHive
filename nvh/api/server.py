"""Council REST API server.

Dependencies (add to pyproject.toml):
    fastapi>=0.115
    uvicorn[standard]>=0.30
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import inspect
import ipaddress
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import wraps
from pathlib import Path as FilePath
from typing import Any
from urllib.parse import urlparse

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, field_validator

from nvh.api.deps import (  # re-exported: every `from nvh.api.server import ...` keeps working
    _bearer_scheme,
    _get_council_api_key,  # noqa: F401 — re-exported for callers that import it from here
    _get_current_user_optional,
    _response_envelope,
    auth_mode,
    get_engine,
    key_required,
    require_auth,
)
from nvh.api.routes import outputs as _outputs_routes
from nvh.api.routes import schedules as _schedules_routes
from nvh.api.routes import vault_notes as _vault_notes_routes
from nvh.api.routes import voice as _voice_routes
from nvh.api.services import QueryService
from nvh.core import local_models
from nvh.core.agents import generate_agents, get_preset_agents, list_presets
from nvh.core.atohi import ResourcePaused
from nvh.core.engine import BudgetExceededError, Engine
from nvh.integrations.services import schedule_runner as _schedule_runner
from nvh.integrations.wizard.vision_bridge import MAX_IMAGE_BYTES as _VISION_MAX_IMAGE_BYTES
from nvh.providers.base import (
    CompletionResponse,
    Message,
    ProviderError,
)
from nvh.providers.openai_compatible import (
    LIVE_MODELS_NEGATIVE_TTL,
    LIVE_MODELS_TTL,
    MODELS_PROBE_TIMEOUT,
    live_model_ids_for,
    live_model_keys,
    model_served,
)
from nvh.providers.quota_info import PROVIDER_QUOTAS
from nvh.providers.registry import configured_default_model
from nvh.providers.specs import PROVIDER_FACTS, PROVIDER_SPECS, ProviderSpec

# Service-layer singletons. Stateless; safe to share across requests.
_query_service = QueryService()
from nvh.utils.gpu import (
    check_oom_risk,
    detect_gpu_status,
    detect_gpus,
    detect_system_memory,
    get_gpu_summary,
    get_ollama_optimizations,
    gpu_architecture_info,
    recommend_models,
)
from nvh.utils.ollama import ollama_base_url

logger = logging.getLogger(__name__)


def _resource_pause_response(endpoint):
    """Map terminal admission cancellation only at the outward HTTP boundary."""
    @wraps(endpoint)
    async def wrapped(*args, **kwargs):
        try:
            return await endpoint(*args, **kwargs)
        except ResourcePaused as exc:
            raise HTTPException(status_code=409, detail=exc.as_dict()) from None
    return wrapped

# ---------------------------------------------------------------------------
# Optional API key authentication
# ---------------------------------------------------------------------------
# ``_bearer_scheme``, ``_get_council_api_key``, ``_get_current_user_optional``
# and ``require_auth`` live in nvh/api/deps.py since 0.46 and are imported
# above under their old names; the routes below keep depending on the bare
# names, so a patch on ``nvh.api.server.require_auth`` still lands here.


async def require_user_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Any:
    """Strict user-based auth dependency — requires a valid user API token.

    Used for /v1/auth/* endpoints that manage users and tokens.
    """
    x_key = request.headers.get("X-Hive-API-Key")
    user = await _get_current_user_optional(credentials, x_key)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Valid user authentication token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_scope(scope: str):
    """Dependency factory that enforces a required OAuth-style scope on the user."""
    async def _check(user: Any = Depends(require_user_auth)) -> Any:
        if hasattr(user, '_scopes') and scope not in user._scopes and "admin" not in user._scopes:
            raise HTTPException(status_code=403, detail=f"Insufficient scope: requires '{scope}'")
        return user
    return _check


# ---------------------------------------------------------------------------
# Rate limiting for auth endpoints
# ---------------------------------------------------------------------------

_auth_attempts: dict[str, list[float]] = defaultdict(list)
AUTH_RATE_LIMIT = 5  # attempts per minute


def _check_auth_rate_limit(client_ip: str) -> None:
    """Raise HTTP 429 if the client has exceeded the auth rate limit."""
    now = time.time()
    attempts = _auth_attempts[client_ip]
    # Remove attempts older than 60 seconds
    _auth_attempts[client_ip] = [t for t in attempts if now - t < 60]
    if len(_auth_attempts[client_ip]) >= AUTH_RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many attempts. Try again in 60 seconds.")
    _auth_attempts[client_ip].append(now)


# ---------------------------------------------------------------------------
# WebSocket authentication helper
# ---------------------------------------------------------------------------

async def _authenticate_websocket(websocket: WebSocket) -> bool:
    """Validate WebSocket auth via query param or Authorization header."""
    # Check query param: ?token=xxx
    token = websocket.query_params.get("token")
    if not token:
        # Also check Authorization header (some WS clients support it)
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

    if not token:
        # Check HIVE_API_KEY
        expected = os.environ.get("HIVE_API_KEY", "")
        if not expected:
            return True  # Open mode
        await websocket.close(code=4001, reason="Authentication required")
        return False

    # Validate against simple API key
    expected = os.environ.get("HIVE_API_KEY", "")
    if expected and hmac.compare_digest(token, expected):
        return True

    # Try user token
    try:
        from nvh.auth.auth import get_user_by_token
        user = await get_user_by_token(token)
        if user:
            return True
    except Exception:
        logger.warning("WebSocket auth: token validation failed", exc_info=True)

    await websocket.close(code=4003, reason="Invalid token")
    return False


# ---------------------------------------------------------------------------
# SSRF protection for webhook URLs
# ---------------------------------------------------------------------------

def _validate_webhook_url(url: str) -> None:
    """Raise ValueError if the URL is unsafe (private/loopback IPs, bad scheme, etc.)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must use http or https")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid URL")
    # Block cloud metadata endpoints (check before IP parse)
    if hostname in ("169.254.169.254", "metadata.google.internal"):
        raise ValueError("Cannot send webhooks to cloud metadata endpoints")
    # Block internal/private IPs
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError("Cannot send webhooks to private/internal addresses")
    except ValueError as exc:
        # Re-raise only our own explicit errors; a non-IP hostname is fine
        if "Cannot send webhooks" in str(exc):
            raise


# ---------------------------------------------------------------------------
# Shared engine instance
# ---------------------------------------------------------------------------
# The lifespan assigns this global (``global _engine``) and tests swap it;
# ``get_engine`` (nvh/api/deps.py, imported above) reads it from this module
# at call time, so both keep working.

_engine: Engine | None = None


async def _run_boot_preflight_on_startup(app: FastAPI) -> None:
    if os.environ.get("NVH_BOOT_PREFLIGHT", "1").lower() in {"0", "false", "off", "no"}:
        logger.info("Hive API: boot preflight disabled by NVH_BOOT_PREFLIGHT.")
        return
    try:
        from nvh.integrations.diagnostics.boot_preflight import run_boot_preflight

        result = await asyncio.to_thread(run_boot_preflight)
        app.state.boot_preflight = result
        logger.info("Hive API: boot preflight complete. %s", result.get("summary"))
    except Exception as exc:
        app.state.boot_preflight = {
            "summary": "Boot preflight failed",
            "error": str(exc),
            "changes": [],
            "agent_helper": {
                "offline_helper_ready": True,
                "local_agent_ready": False,
                "mode": "offline-deterministic",
                "recommended_action_id": "agent-lab",
                "summary": "Offline setup helper is still available.",
                "requirements": [],
            },
        }
        logger.warning("Hive API: boot preflight failed: %s", exc)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

async def _preload_provider_keys() -> None:
    """Expose keys saved by `nvh setup` / the web wizard to config ``${VAR}`` interpolation.

    ``nvh serve`` reaches the lifespan via nvh.cli.main, which already ran
    load_env_keys(); a bare ``uvicorn nvh.api.server:app`` does not. Keyring
    is opt-in here for the same reason as in providers.registry: headless
    boxes have slow or hung SecretService daemons, and the lifespan must not
    block the event loop, so the loader runs in a worker thread. Existing
    environment variables always win.
    """
    use_keyring = os.environ.get("NVH_USE_KEYRING", "0").lower() in {"1", "true", "yes"}
    try:
        from nvh.cli.setup import load_env_keys

        await asyncio.to_thread(load_env_keys, use_keyring=use_keyring)
    except Exception as exc:
        logger.debug("keyring/.env preload skipped: %s", exc)


def _platform_warmup_enabled() -> bool:
    """``NVH_PLATFORM_WARMUP=0`` (or false/no/off) skips the startup platform probe.

    The kill switch only removes the network-bound warm-up; the request path
    still builds platform facts lazily from local signals on first use.
    """
    return os.environ.get("NVH_PLATFORM_WARMUP", "1").strip().lower() not in {"0", "false", "no", "off"}


def _warm_platform_facts() -> None:
    """Body of the startup platform-probe thread. Never raises.

    ``nvh.utils.platform_facts.warm_platform_facts`` fills the process-lifetime
    cache behind the Wizard's per-turn ``wizard_context()``. The probe includes
    the curl-based cloud-metadata check and the one-time ``sudo -n -k`` test,
    both slow, so it must never run on the event loop. Any failure, including
    the helper not being importable, only logs at debug: hardware awareness is
    a nicety, never a startup dependency.
    """
    try:
        from nvh.utils.platform_facts import warm_platform_facts

        warm_platform_facts()
    except Exception as exc:
        logger.debug("platform facts warm-up skipped: %s", exc)


def _start_platform_warmup() -> threading.Thread | None:
    """Start :func:`_warm_platform_facts` on its own daemon thread; ``None`` when disabled.

    Why a bare ``threading.Thread`` and not ``asyncio.to_thread``: a worker
    thread cannot be interrupted, and ``to_thread`` borrows the loop's default
    executor, which ``asyncio.run()`` — uvicorn's shutdown path — joins before
    it returns. Cancelling the awaiting task at shutdown therefore did nothing,
    and stopping the server sat through the 4-6 s cloud-metadata timeouts on
    every non-cloud Linux host (a DGX Spark, exactly). A daemon thread outside
    any executor is never joined: readiness does not wait for it, shutdown
    does not wait for it, and it dies with the process. ``NVH_PLATFORM_WARMUP=0``
    skips it entirely; the request path then builds platform facts lazily from
    local signals.
    """
    if not _platform_warmup_enabled():
        logger.debug("platform facts warm-up disabled by NVH_PLATFORM_WARMUP")
        return None
    thread = threading.Thread(
        target=_warm_platform_facts, name="nvh-platform-warmup", daemon=True,
    )
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Schedule runner (design 0.46 §6): the API process runs due schedules.
# ---------------------------------------------------------------------------

_SCHEDULER_STOP_TIMEOUT_S = 5.0
"""How long shutdown waits for ``run_loop`` to stop on its own before cancelling it.

``run_loop`` returns as soon as its stop event is set unless a run is in
flight (an unattended Wizard turn can take a while); after this many
seconds the task is cancelled and the runner marks that run ``error``.
"""


def _scheduler_enabled() -> bool:
    """``NVH_SCHEDULER`` — unset or ``1`` runs the loop; ``0`` (``false``/``no``/``off``) skips it.

    tests/conftest.py sets ``0`` for every test (and for the subprocesses
    tests spawn) so no ``TestClient`` lifespan writes ``state/scheduler.lock``;
    ``run_server`` defaults it to ``0`` in uvicorn's ``--reload`` parent.
    """
    return os.environ.get("NVH_SCHEDULER", "1").strip().lower() not in {"0", "false", "no", "off"}


def _scheduler_poll_s() -> float:
    """``NVH_SCHEDULER_POLL_S`` in seconds (default ``schedule_runner.DEFAULT_POLL_S``, 60).

    The lock's staleness rule is ``3 × poll_s`` of the holder, so a shorter
    poll also means a faster takeover after an unclean restart. Anything
    that is not a finite number above zero falls back to the default with
    one warning.
    """
    raw = os.environ.get("NVH_SCHEDULER_POLL_S", "").strip()
    if not raw:
        return _schedule_runner.DEFAULT_POLL_S
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0 < value < float("inf"):
        logger.warning(
            "NVH_SCHEDULER_POLL_S=%r is not a positive number of seconds; using %g",
            raw, _schedule_runner.DEFAULT_POLL_S,
        )
        return _schedule_runner.DEFAULT_POLL_S
    return value


def _log_scheduler_exit(task: asyncio.Task[bool]) -> None:
    """Done-callback of the runner task: a loop that died or stood down is logged, never silent.

    Retrieving the exception here also keeps asyncio from reporting "Task
    exception was never retrieved" at garbage-collection time; a cancelled
    task (shutdown) says nothing.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Schedule runner stopped with an error: %s", exc)
    elif task.result() is False:
        logger.info("Schedule runner ended without polling (stopped while waiting for the lock, or stood down)")


def _start_scheduler(app: FastAPI) -> asyncio.Task[bool] | None:
    """Start ``schedule_runner.run_loop`` as a task on the running loop; ``None`` when disabled.

    Called once the engine is ready (a run needs it). The stop event and the
    task are kept on ``app.state`` (``scheduler_stop`` / ``scheduler_task``)
    for :func:`_stop_scheduler` and for tests. When another live runner —
    ``nvh schedule start`` or a second ``nvh serve`` — already holds
    ``state/scheduler.lock``, the loop waits (``wait_for_lock``): it retries
    every poll and takes over polling the moment that runner releases the
    lock, so the API never ends up without a scheduler until a restart.
    """
    stop = asyncio.Event()
    app.state.scheduler_stop = stop
    app.state.scheduler_task = None
    if not _scheduler_enabled():
        logger.info("Schedule runner not started: NVH_SCHEDULER=0 (schedules run from `nvh schedule start`)")
        return None
    poll_s = _scheduler_poll_s()
    task: asyncio.Task[bool] = asyncio.create_task(
        _schedule_runner.run_loop(
            stop, poll_s=poll_s, runner=_schedule_runner.RUNNER_API, wait_for_lock=True,
        ),
        name="nvh-schedule-runner",
    )
    task.add_done_callback(_log_scheduler_exit)
    app.state.scheduler_task = task
    logger.info(
        "Schedule runner task started: polls every %gs under %s (waits while another runner holds it)",
        poll_s, _schedule_runner.lock_path(),
    )
    return task


async def _stop_scheduler(app: FastAPI) -> None:
    """Set the stop event, give the loop :data:`_SCHEDULER_STOP_TIMEOUT_S` to finish, then cancel it.

    ``run_loop`` releases the lock in its ``finally`` on both paths, so the
    next process to start finds the store free instead of waiting out a
    stale heartbeat.
    """
    stop = getattr(app.state, "scheduler_stop", None)
    task = getattr(app.state, "scheduler_task", None)
    if stop is not None:
        stop.set()
    if task is None or task.done():
        return
    done, _pending = await asyncio.wait({task}, timeout=_SCHEDULER_STOP_TIMEOUT_S)
    if not done:
        logger.warning(
            "Schedule runner still busy %gs after stop; cancelling it", _SCHEDULER_STOP_TIMEOUT_S,
        )
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        logger.debug("Schedule runner cancelled at shutdown")
    except Exception as exc:  # the loop's own failure must never fail shutdown
        logger.warning("Schedule runner ended with an error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    boot_task: asyncio.Task[None] | None = None
    # A previous lifespan in this process (tests) may have left a finished
    # runner task here; shutdown must only ever stop this lifespan's own.
    app.state.scheduler_stop = None
    app.state.scheduler_task = None
    from nvh.utils.logging import setup_logging
    json_mode = os.environ.get("HIVE_LOG_FORMAT", "text") == "json"
    setup_logging(level=os.environ.get("HIVE_LOG_LEVEL", "INFO"), json_format=json_mode)
    await _preload_provider_keys()
    # Platform-facts warm-up (2026-09): a daemon thread that is never awaited
    # and never joined — see _start_platform_warmup for why not to_thread. The
    # Thread (None under NVH_PLATFORM_WARMUP=0) is kept on app.state for tests
    # and introspection.
    app.state.platform_warmup_thread = _start_platform_warmup()
    logger.info("Hive API: initializing engine...")
    try:
        _engine = Engine()
        enabled = await _engine.initialize()
        logger.info("Hive API: engine ready. Advisors: %s", ", ".join(enabled) or "none")
        boot_task = asyncio.create_task(_run_boot_preflight_on_startup(app))
        # MCP tools cache warm-up (2026-08-05): refresh in the background so
        # configured MCP servers' tools appear in the Wizard registry without
        # the user running `nvh mcp servers refresh` first. Fire-and-forget — a dead
        # server records its error in the cache and never delays startup.
        try:
            from nvh.integrations.mcp_client import load_mcp_config, refresh_all_tools

            if load_mcp_config():
                asyncio.create_task(refresh_all_tools())
        except Exception as exc:
            logger.debug("mcp cache warm-up skipped: %s", exc)
        # Schedule runner (0.46): due schedules run inside this process
        # unless NVH_SCHEDULER=0; one runner per store via the heartbeat lock.
        _start_scheduler(app)
        yield
    except Exception as exc:
        logger.error("Hive API: engine initialization error: %s", exc)
        logger.info("Schedule runner not started: the engine did not initialize")
        boot_task = asyncio.create_task(_run_boot_preflight_on_startup(app))
        # Don't crash — partial init is fine; requests will fail gracefully.
        yield
    finally:
        # The platform warm-up thread is deliberately not joined: it is a
        # daemon and dies with the process (see _start_platform_warmup).
        if boot_task and not boot_task.done():
            boot_task.cancel()
        logger.info("Hive API: shutting down.")
        # Stop the schedule runner before the DB closes: a run in flight
        # still has to record its outcome (mark_run) on the way out.
        await _stop_scheduler(app)
        if _engine:
            if hasattr(_engine, 'webhooks') and _engine.webhooks:
                await _engine.webhooks.stop()
        from nvh.storage.repository import close_db
        await close_db()
        _engine = None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Hive API",
    description="REST API for the Hive multi-LLM orchestration platform.",
    version="1.0.0",
    lifespan=lifespan,
)

_DEFAULT_CORS_ORIGINS = [
    # Common Next.js dev ports
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:3001", "http://127.0.0.1:3001",
    "http://localhost:3002", "http://127.0.0.1:3002",
    "http://localhost:8080", "http://127.0.0.1:8080",
    # `nvh webui` may bind port 80 and advertise the `nvhive` hostname
    "http://localhost", "http://127.0.0.1",
    "http://nvhive", "http://nvhive:3000", "http://nvhive:3001",
    "http://nvhive:3002", "http://nvhive:8080",
]
_cors_env = os.environ.get("HIVE_CORS_ORIGINS")
ALLOWED_ORIGINS = (
    [o.strip() for o in _cors_env.split(",") if o.strip()]
    if _cors_env
    else _DEFAULT_CORS_ORIGINS
)
LOCAL_WEBUI_ORIGIN_REGEX = os.environ.get(
    "HIVE_CORS_ORIGIN_REGEX",
    r"^http://(localhost|127\.0\.0\.1|nvhive|\[::1\])(:\d+)?$",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=LOCAL_WEBUI_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Attach a request id, log latency, and return safe unexpected errors."""
    from nvh.utils.logging import reset_request_id, set_request_id

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    token = set_request_id(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        level = logging.WARNING if response.status_code >= 500 else logging.INFO
        logger.log(
            level,
            "HTTP request complete",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client": request.client.host if request.client else "",
            },
        )
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        error_id = uuid.uuid4().hex[:12]
        logger.exception(
            "Unhandled API request error",
            extra={
                "request_id": request_id,
                "error_id": error_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": 500,
                "duration_ms": duration_ms,
                "client": request.client.host if request.client else "",
            },
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"X-Request-ID": request_id, "X-Error-ID": error_id},
            content={
                "status": "error",
                "error": {
                    "type": "internal_server_error",
                    "message": "Internal server error",
                    "request_id": request_id,
                    "error_id": error_id,
                },
                "detail": "Internal server error",
                "request_id": request_id,
            },
        )
    finally:
        reset_request_id(token)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decimal_to_str(value: Decimal | None) -> str | None:
    """Serialize Decimal to string to preserve precision."""
    return str(value) if value is not None else None


def _catalog_cost_known(
    model: str | None, provider: str | None, cost_usd: Any, *, metered: bool = True, routed_model: str | None = None,
) -> bool:
    """``cost_known`` for an envelope's ``cost_usd``: the catalog's verdict on
    the model that answered (:func:`nvh.core.agent_loop.model_cost_known` —
    the row's ``cost_known``, a ``zero_cost`` provider's $0, LiteLLM's own
    table for an id the YAML catalog lacks, a non-zero bill always known; an
    unmetered $0 is known only for a free model). False means the $0 beside
    it is a placeholder the client shows as "cost unknown", not "free".
    ``routed_model`` is the id that was asked for, looked up when the
    provider echoed another spelling."""
    from nvh.core.agent_loop import model_cost_known

    try:
        return model_cost_known(
            getattr(_engine, "registry", None), model, provider=provider, cost_usd=cost_usd,
            metered=metered, routed_model=routed_model,
        )
    except Exception:
        logger.debug("cost_known lookup failed for %s", model, exc_info=True)
        return False


def _metered(usage: Any) -> bool:
    """Whether a reply's usage reports any tokens (:func:`nvh.core.agent_loop.usage_metered`)."""
    from nvh.core.agent_loop import usage_metered

    return usage_metered(usage)


def _agent_cost_known(result: Any) -> bool:
    """``cost_known`` for the ``/v1/smart`` agent envelope.

    ``AgentResult.cost_known`` is the loop's own verdict (every step's model
    checked against the catalog as it answered). A result without the flag
    (a test double) falls back to: known only when every step reported a
    cost and the total is non-zero — a $0 total nothing attributes to a
    free model reads as "unknown", never as "free".
    """
    known = getattr(result, "cost_known", None)
    if isinstance(known, bool):
        return known
    steps = getattr(result, "steps", None) or []
    if any(getattr(step, "cost_usd", None) is None for step in steps):
        return False
    try:
        return Decimal(str(result.total_cost_usd)) > 0
    except (ArithmeticError, TypeError, ValueError):
        return False


def _serialize_completion(resp: CompletionResponse) -> dict[str, Any]:
    return {
        "content": resp.content,
        "model": resp.model,
        "provider": resp.provider,
        "usage": resp.usage.model_dump(),
        "cost_usd": _decimal_to_str(resp.cost_usd),
        # False = no price in the catalog for this model: cost_usd is a
        # placeholder $0 the client renders as "cost unknown". A cache hit
        # is a known $0 by construction (nothing was billed for the copy); an
        # unmetered $0 from a paid model is unknown (it was billed upstream).
        "cost_known": bool(resp.cache_hit) or _catalog_cost_known(
            resp.model, resp.provider, resp.cost_usd, metered=_metered(resp.usage),
        ),
        "latency_ms": resp.latency_ms,
        "finish_reason": resp.finish_reason.value,
        "cache_hit": resp.cache_hit,
        "fallback_from": resp.fallback_from,
        "metadata": resp.metadata,
    }


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

_AUTO_SELECTION_VALUES = {
    "auto",
    "auto-pick",
    "auto pick",
    "auto-pick best available",
    "recommended",
    "recommended model",
    "best available",
    "default",
    "none",
}


def _normalize_optional_selection(value: Any) -> str | None:
    """Treat UI placeholder choices as an omitted provider/model."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() in _AUTO_SELECTION_VALUES:
        return None
    return text


class QueryAttachment(BaseModel):
    name: str = Field(default="", max_length=255)
    content: str = Field(..., min_length=1, max_length=25_000_000)
    mime_type: str | None = Field(default=None, max_length=120)
    is_image: bool = False


#: A Wizard chat image as base64. Sized well past the 20 MB byte cap
#: (``WIZARD_ATTACHMENT_MAX_BYTES``; 20 MiB is ~28M base64 characters) so an
#: oversized image meets the friendly size 400 in ``_land_wizard_attachments``
#: instead of pydantic's string-length 422 — ``QueryAttachment``'s 25M chars
#: decode to only 18.75 MB.
WIZARD_ATTACHMENT_MAX_BASE64_CHARS = 40_000_000


class WizardChatAttachment(QueryAttachment):
    """``QueryAttachment`` with the base64 ceiling the Wizard's 20 MB images need."""

    content: str = Field(..., min_length=1, max_length=WIZARD_ATTACHMENT_MAX_BASE64_CHARS)


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500_000)
    provider: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False
    attachments: list[QueryAttachment] = Field(default_factory=list, max_length=6)

    @field_validator("provider", "model", mode="before")
    @classmethod
    def _normalize_provider_model(cls, value: Any) -> str | None:
        return _normalize_optional_selection(value)


def _request_has_image_attachments(request: QueryRequest) -> bool:
    return any(att.is_image for att in request.attachments)


def _query_user_content(request: QueryRequest) -> str | list[dict[str, Any]]:
    """Return text-only or OpenAI-style multimodal message content."""
    image_attachments = [att for att in request.attachments if att.is_image]
    if not image_attachments:
        return request.prompt

    parts: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
    for att in image_attachments[:4]:
        parts.append({
            "type": "image_url",
            "image_url": {"url": att.content},
        })
    return parts


class CouncilRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500_000)
    members: list[str] | None = None
    weights: dict[str, float] | None = None
    strategy: str | None = None
    auto_agents: bool = False
    preset: str | None = None
    num_agents: int | None = Field(default=None, gt=0, le=10)
    synthesize: bool = True
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500_000)
    providers: list[str] | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)


class AgentAnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500_000)
    num_agents: int = Field(default=3, gt=0, le=10)
    preset: str | None = None


# ---------------------------------------------------------------------------
# Utilities — streaming
# ---------------------------------------------------------------------------

async def _sse_query_stream(
    engine: Engine,
    request: QueryRequest,
) -> AsyncGenerator:
    """Async generator that yields SSE-formatted bytes for a streaming query."""
    from nvh.providers.base import StreamChunk

    config = engine.config
    temp = request.temperature if request.temperature is not None else config.defaults.temperature
    max_tok = request.max_tokens or config.defaults.max_tokens
    sys_prompt = request.system_prompt or config.defaults.system_prompt or None

    # Budget and routing (reuse engine internals via a lightweight path)
    try:
        await engine.initialize()
        await engine._check_budget()
    except ResourcePaused as exc:
        yield f"event: error\ndata: {json.dumps(exc.as_dict())}\n\n".encode()
        return
    except BudgetExceededError as exc:
        payload = json.dumps({"error": str(exc)})
        yield f"event: error\ndata: {payload}\n\n".encode()
        return
    except Exception as exc:
        logger.exception("Streaming query preflight failed")
        payload = json.dumps({
            "error": f"Local query preflight failed: {type(exc).__name__}: {exc}",
        })
        yield f"event: error\ndata: {payload}\n\n".encode()
        return

    try:
        decision = engine.router.route(
            query=request.prompt,
            provider_override=request.provider,
            model_override=request.model,
        )
    except Exception as exc:
        logger.exception("Streaming query routing failed")
        payload = json.dumps({
            "error": f"Could not choose an AI advisor: {type(exc).__name__}: {exc}",
        })
        yield f"event: error\ndata: {payload}\n\n".encode()
        return

    if not engine.registry.has(decision.provider):
        payload = json.dumps({"error": f"Provider '{decision.provider}' not available."})
        yield f"event: error\ndata: {payload}\n\n".encode()
        return

    provider = engine.registry.get(decision.provider)

    messages: list[Message] = []
    if sys_prompt:
        messages.append(Message(role="system", content=sys_prompt))
    messages.append(Message(role="user", content=_query_user_content(request)))

    accumulated = ""
    last_chunk: StreamChunk | None = None

    # Per-chunk stall timeout — local Ollama can spend a while loading a fresh
    # model into VRAM on first use, so give it more warmup room than cloud APIs.
    CHUNK_STALL_TIMEOUT = 180.0 if decision.provider == "ollama" else 45.0  # noqa: N806

    try:
        stream_result = provider.stream(
            messages=messages,
            model=decision.model or None,
            temperature=temp,
            max_tokens=max_tok,
            system_prompt=sys_prompt,
            prefer_vision=_request_has_image_attachments(request),
        )
        if inspect.isawaitable(stream_result):
            stream_result = await stream_result
        aiter = stream_result.__aiter__()

        while True:
            try:
                chunk = await asyncio.wait_for(
                    aiter.__anext__(),
                    timeout=CHUNK_STALL_TIMEOUT,
                )
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise TimeoutError(
                    f"Provider '{decision.provider}' stalled — no tokens for "
                    f"{CHUNK_STALL_TIMEOUT:.0f}s"
                ) from exc

            last_chunk = chunk
            if chunk.delta:
                accumulated += chunk.delta
                payload = json.dumps({
                    "delta": chunk.delta,
                    "accumulated": accumulated,
                })
                yield f"event: chunk\ndata: {payload}\n\n".encode()

            if chunk.is_final:
                break

        # Final done event
        done_payload: dict[str, Any] = {
            "content": accumulated,
            "provider": decision.provider,
            "model": decision.model,
        }
        if last_chunk:
            if last_chunk.usage:
                done_payload["usage"] = last_chunk.usage.model_dump()
            if last_chunk.cost_usd is not None:
                done_payload["cost_usd"] = _decimal_to_str(last_chunk.cost_usd)
                done_payload["cost_known"] = _catalog_cost_known(
                    last_chunk.model or decision.model, decision.provider, last_chunk.cost_usd,
                    metered=_metered(last_chunk.usage), routed_model=decision.model,
                )
            if last_chunk.finish_reason:
                done_payload["finish_reason"] = last_chunk.finish_reason.value

        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n".encode()

    except ResourcePaused as exc:
        yield f"event: error\ndata: {json.dumps(exc.as_dict())}\n\n".encode()
    except Exception as exc:
        payload = json.dumps({"error": str(exc)})
        yield f"event: error\ndata: {payload}\n\n".encode()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

# -- /v1/health ---------------------------------------------------------------

@app.get("/v1/health", summary="API health check")
async def health_check() -> dict[str, Any]:
    """Liveness, plus the facts a client needs before it sends a request.

    ``bind_host`` is the interface ``run_server`` bound (``app.state`` or the
    ``NVH_API_BIND_HOST`` it exports, see ``_api_bind_host``), or ``null``
    when the app was not started by ``run_server`` (a bare ``uvicorn
    nvh.api.server:app``, embedding, TestClient): the process then cannot
    vouch for the interface it listens on, and a client must treat unknown as
    not-loopback — the same ``None`` ``_privileged_network_refusal`` treats
    as unknown rather than as safe. ``auth_mode`` is the first tier
    ``require_auth`` applies (``users`` / ``key`` / ``open``,
    ``nvh.api.deps.auth_mode``) and ``key_required`` whether a token-less
    request is refused (``HIVE_API_KEY`` set; ``users`` without the key is
    still open mode). All are deliberately on this open route so ``nvh
    launch`` can refuse an off-loopback open-mode API or ask for a user token
    client-side; SECURITY.md states the disclosure.
    """
    engine = get_engine()
    enabled = engine.registry.list_enabled()
    return _response_envelope({
        "status": "ok",
        "engine_initialized": engine._initialized,
        "providers_enabled": len(enabled),
        "bind_host": _api_bind_host(),
        "auth_mode": await auth_mode(),
        "key_required": key_required(),
    })


@app.get("/v1/ready", summary="Rootless workspace readiness check")
async def readiness_check(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return a compact readiness signal for launchers and setup clients."""
    try:
        from nvh.integrations.diagnostics.production_readiness import production_readiness_report

        report = production_readiness_report(home_dir=home_dir)
        payload = {
            "status": report.get("status", "blocked"),
            "ready": bool(report.get("pilot_ready")),
            "production_ready": bool(report.get("production_ready")),
            "summary": report.get("summary"),
            "counts": report.get("counts", {}),
            "next_actions": list(report.get("next_actions", []))[:3],
            "storage_home": report.get("inputs", {}).get("storage_home"),
        }
    except Exception as exc:
        logger.warning("Readiness check failed: %s", type(exc).__name__, exc_info=True)
        payload = {
            "status": "blocked",
            "ready": False,
            "production_ready": False,
            "summary": "Readiness check failed. Open Advanced Details for the diagnostic report.",
            "counts": {"passed": 0, "warnings": 0, "blocked": 1, "total": 1},
            "next_actions": ["Generate a support bundle and inspect the API logs."],
            "storage_home": None,
            "error": {"type": type(exc).__name__, "message": "Readiness check failed."},
        }
    return _response_envelope(payload)


# -- /metrics (Prometheus) ----------------------------------------------------


def _prom_escape(value: str) -> str:
    """Escape a label value for Prometheus text exposition format."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


async def _build_prometheus_metrics() -> str:
    """Build Prometheus text exposition format from nvHive internal data."""
    from sqlalchemy import func as _fn
    from sqlalchemy import select as _sel

    from nvh.storage import repository as _metrics_repo
    from nvh.storage.models import QueryLog

    lines: list[str] = []
    engine = get_engine()

    # ------------------------------------------------------------------
    # 1) nvhive_queries_total — counter by provider, model, task_type (mode), status
    # ------------------------------------------------------------------
    try:
        from nvh.storage.repository import get_session as _get_sess

        async with _get_sess() as session:
            rows = (await session.execute(
                _sel(
                    QueryLog.provider,
                    QueryLog.model,
                    QueryLog.mode,
                    QueryLog.status,
                    _fn.count(QueryLog.id),
                ).group_by(QueryLog.provider, QueryLog.model, QueryLog.mode, QueryLog.status)
            )).all()

        lines.append("# HELP nvhive_queries_total Total queries processed")
        lines.append("# TYPE nvhive_queries_total counter")
        for prov, model, mode, st, cnt in rows:
            labels = (
                f'provider="{_prom_escape(prov)}",'
                f'model="{_prom_escape(model)}",'
                f'task_type="{_prom_escape(mode)}",'
                f'status="{_prom_escape(st)}"'
            )
            lines.append(f"nvhive_queries_total{{{labels}}} {cnt}")
    except Exception:
        logger.debug("metrics: failed to collect nvhive_queries_total", exc_info=True)

    # ------------------------------------------------------------------
    # 2) nvhive_query_latency_seconds — histogram approximation per provider
    #    We expose the sum and count; real histogram buckets would need
    #    in-process instrumentation.  Sum+count is still useful for rate().
    # ------------------------------------------------------------------
    try:
        async with _get_sess() as session:
            lat_rows = (await session.execute(
                _sel(
                    QueryLog.provider,
                    _fn.count(QueryLog.id),
                    _fn.sum(QueryLog.latency_ms),
                ).group_by(QueryLog.provider)
            )).all()

        lines.append("")
        lines.append("# HELP nvhive_query_latency_seconds Query latency in seconds")
        lines.append("# TYPE nvhive_query_latency_seconds histogram")
        for prov, cnt, total_ms in lat_rows:
            total_s = (total_ms or 0) / 1000.0
            lbl = f'provider="{_prom_escape(prov)}"'
            lines.append(f"nvhive_query_latency_seconds_count{{{lbl}}} {cnt}")
            lines.append(f"nvhive_query_latency_seconds_sum{{{lbl}}} {total_s:.3f}")
    except Exception:
        logger.debug("metrics: failed to collect nvhive_query_latency_seconds", exc_info=True)

    # ------------------------------------------------------------------
    # 3) nvhive_query_cost_usd — counter per provider
    # ------------------------------------------------------------------
    try:
        async with _get_sess() as session:
            cost_rows = (await session.execute(
                _sel(
                    QueryLog.provider,
                    _fn.coalesce(_fn.sum(QueryLog.cost_usd), 0),
                ).group_by(QueryLog.provider)
            )).all()

        lines.append("")
        lines.append("# HELP nvhive_query_cost_usd Total cost in USD")
        lines.append("# TYPE nvhive_query_cost_usd counter")
        for prov, cost in cost_rows:
            lbl = f'provider="{_prom_escape(prov)}"'
            lines.append(f"nvhive_query_cost_usd{{{lbl}}} {float(cost):.6f}")
    except Exception:
        logger.debug("metrics: failed to collect nvhive_query_cost_usd", exc_info=True)

    # ------------------------------------------------------------------
    # 4) nvhive_provider_health — gauge per provider (0.0-1.0)
    # ------------------------------------------------------------------
    try:
        enabled = engine.registry.list_enabled()
        lines.append("")
        lines.append("# HELP nvhive_provider_health Current health score per provider")
        lines.append("# TYPE nvhive_provider_health gauge")
        for prov_name in enabled:
            score = engine.rate_manager.get_health_score(prov_name)
            lbl = f'provider="{_prom_escape(prov_name)}"'
            lines.append(f"nvhive_provider_health{{{lbl}}} {score:.2f}")
    except Exception:
        logger.debug("metrics: failed to collect nvhive_provider_health", exc_info=True)

    # ------------------------------------------------------------------
    # 5) nvhive_council_queries_total — counter by strategy (mode=council)
    # ------------------------------------------------------------------
    try:
        async with _get_sess() as session:
            council_rows = (await session.execute(
                _sel(
                    QueryLog.mode,
                    _fn.count(QueryLog.id),
                ).where(QueryLog.mode == "council")
                .group_by(QueryLog.mode)
            )).all()

        lines.append("")
        lines.append("# HELP nvhive_council_queries_total Council queries processed")
        lines.append("# TYPE nvhive_council_queries_total counter")
        for strategy, cnt in council_rows:
            lbl = f'strategy="{_prom_escape(strategy)}"'
            lines.append(f"nvhive_council_queries_total{{{lbl}}} {cnt}")
        if not council_rows:
            lines.append('nvhive_council_queries_total{strategy="council"} 0')
    except Exception:
        logger.debug("metrics: failed to collect nvhive_council_queries_total", exc_info=True)

    # ------------------------------------------------------------------
    # 6) nvhive_fallback_total — counter by from_provider, to_provider
    # ------------------------------------------------------------------
    try:
        async with _get_sess() as session:
            fb_rows = (await session.execute(
                _sel(
                    QueryLog.fallback_from,
                    QueryLog.provider,
                    _fn.count(QueryLog.id),
                ).where(QueryLog.status == "fallback", QueryLog.fallback_from != "")
                .group_by(QueryLog.fallback_from, QueryLog.provider)
            )).all()

        lines.append("")
        lines.append("# HELP nvhive_fallback_total Fallback events")
        lines.append("# TYPE nvhive_fallback_total counter")
        for from_prov, to_prov, cnt in fb_rows:
            labels = (
                f'from_provider="{_prom_escape(from_prov)}",'
                f'to_provider="{_prom_escape(to_prov)}"'
            )
            lines.append(f"nvhive_fallback_total{{{labels}}} {cnt}")
        if not fb_rows:
            lines.append('nvhive_fallback_total{from_provider="",to_provider=""} 0')
    except Exception:
        logger.debug("metrics: failed to collect nvhive_fallback_total", exc_info=True)

    # ------------------------------------------------------------------
    # 7) nvhive_learning_observations_total — gauge
    # ------------------------------------------------------------------
    try:
        obs_count = await _metrics_repo.get_outcome_count()
        lines.append("")
        lines.append(
            "# HELP nvhive_learning_observations_total Total learning observations"
        )
        lines.append("# TYPE nvhive_learning_observations_total gauge")
        lines.append(f"nvhive_learning_observations_total {obs_count}")
    except Exception:
        logger.debug(
            "metrics: failed to collect nvhive_learning_observations_total",
            exc_info=True,
        )

    lines.append("")
    return "\n".join(lines)


@app.get("/metrics", summary="Prometheus metrics endpoint")
async def prometheus_metrics(_auth: None = Depends(require_auth)) -> Response:
    """Return nvHive metrics in Prometheus text exposition format.

    Behind ``require_auth`` like the rest: the body is usage data (queries,
    tokens and cost per provider and model). A scraper of a keyed API sends
    the key as a bearer token.
    """
    body = await _build_prometheus_metrics()
    return Response(
        content=body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/v1/metrics", summary="Prometheus metrics endpoint (v1 alias)")
async def prometheus_metrics_v1(_auth: None = Depends(require_auth)) -> Response:
    """Alias for /metrics under the /v1/ prefix."""
    body = await _build_prometheus_metrics()
    return Response(
        content=body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# -- /v1/system/gpu -----------------------------------------------------------

def _serialize_gpu_data() -> dict[str, Any]:
    """Detect GPUs and return serialisable dict. Never raises — returns empty on error.

    The detection state is carried where consumers look, not only inside
    ``detection.issues``: top-level ``status`` / ``summary`` come from
    :func:`detect_gpu_status` (``"1 of 2 GPUs ready: …; memory unreadable: …"``,
    ``"blocked"``), and every row says whether it is listed at 0 GB because its
    memory could not be read (``memory_unreadable``) — so the UI never renders
    an unreadable GPU as "0 GB VRAM" while the recommender says no VRAM.
    """
    try:
        gpu_status = detect_gpu_status()
        gpus = gpu_status["gpus"]
        issues = list(gpu_status.get("issues", []))
        sys_mem = detect_system_memory()
        # The detection digest is the headline; a status dict without one falls
        # back to the CLI summary of the *same* rows (never a second detection).
        summary = gpu_status.get("summary") or get_gpu_summary(gpus)
        total_vram_gb = round(sum(g.vram_mb for g in gpus) / 1024, 1) if gpus else 0.0
        # Same predicate check_oom_risk uses: any unified row means the GPU
        # already owns the system RAM, so there is no second pool to offload
        # into and "N GB usable for CPU offload" would be a lie under a GB10.
        unified = any(getattr(g, "unified_memory", False) for g in gpus)
        # Rows detect_gpu_status kept at 0 GB because their pool could not be
        # read: the memory-unavailable issue for that index is the evidence.
        unreadable_indices = {
            issue.get("index") for issue in issues if issue.get("code") == "memory-unavailable"
        }

        gpu_list = []
        for g in gpus:
            arch = gpu_architecture_info(g)
            gpu_list.append(
                {
                    "name": g.name,
                    "vram_mb": g.vram_mb,
                    "vram_gb": g.vram_gb,
                    "memory_unreadable": g.vram_mb <= 0 and g.index in unreadable_indices,
                    "unified_memory": g.unified_memory,
                    "memory_used_mb": g.memory_used_mb,
                    "memory_free_mb": g.memory_free_mb,
                    "memory_reserved_mb": max(g.vram_mb - g.memory_used_mb - g.memory_free_mb, 0),
                    "utilization_pct": g.utilization_pct,
                    "driver_version": g.driver_version,
                    "cuda_version": g.cuda_version,
                    "index": g.index,
                    "compute_capability": list(arch["compute_capability"]),
                    "compute_capability_source": arch["compute_capability_source"],
                    "architecture": arch["architecture"],
                    "architecture_heuristic": arch["heuristic"],
                }
            )

        return {
            "status": gpu_status.get("status"),
            "gpus": gpu_list,
            "summary": summary,
            "total_vram_gb": total_vram_gb,
            "detection": {
                "status": gpu_status.get("status"),
                "source": gpu_status.get("source"),
                "issues": issues,
                "device_files_present": gpu_status.get("device_files_present", False),
                "nvidia_smi": gpu_status.get("nvidia_smi", ""),
            },
            "system_ram": {
                "total_gb": sys_mem.total_ram_gb,
                "available_gb": sys_mem.available_ram_gb,
                "effective_for_llm_gb": 0.0 if unified else sys_mem.effective_for_llm_gb,
                # Lets the WebUI hide the CPU-offload line on a unified pool.
                "unified_memory": unified,
            },
        }
    except Exception as exc:
        logger.warning("GPU detection failed: %s", exc)
        return {
            "status": "error",
            "gpus": [],
            "summary": "GPU detection unavailable",
            "total_vram_gb": 0.0,
            "detection": {
                "status": "error",
                "source": "exception",
                "issues": [{"source": "api", "code": "exception", "message": str(exc), "severity": "warning", "detail": ""}],
                "device_files_present": False,
                "nvidia_smi": "",
            },
            "system_ram": {
                "total_gb": 0.0, "available_gb": 0.0, "effective_for_llm_gb": 0.0, "unified_memory": False,
            },
        }


@app.get("/v1/system/gpu", summary="Detect NVIDIA GPUs and return hardware info")
async def system_gpu(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return detected GPU hardware info. Returns empty GPU list gracefully when
    nvidia-smi is not available (CPU-only host).

    Detection runs off the event loop: the nvidia-smi fallback is up to three
    subprocesses (10 s timeout each), and every other request — the Wizard
    stream, ``/v1/health`` — would otherwise stall behind it."""
    return _response_envelope(await asyncio.to_thread(_serialize_gpu_data))


# -- /v1/system/recommendations -----------------------------------------------

def _serialize_recommendations() -> dict[str, Any]:
    """Detect GPUs and build the recommendations payload. Blocking — call via ``asyncio.to_thread``."""
    gpus = detect_gpus()
    recs = recommend_models(gpus)
    opts = get_ollama_optimizations(gpus)

    # OOM check keyed by the recommended tags -- the WebUI reads
    # ``oom_check[rec.model]``. Each size is the recommendation's
    # ``vram_required_gb`` (the tier table's ``runtime_gb``: weights plus
    # KV-cache / CUDA headroom); a rec that carries none falls back to the
    # table itself. No hand-typed tag or GB figure lives here.
    table_sizes = local_models.size_table()
    oom_models = {r.model: (r.vram_required_gb or table_sizes.get(r.model, 0.0)) for r in recs}
    oom_results = {name: check_oom_risk(vram, gpus) for name, vram in oom_models.items()}

    rec_data = [
        {
            "model": r.model,
            "reason": r.reason,
            "vram_required_gb": r.vram_required_gb,
            "tier": r.tier,
            # Unified-memory bandwidth note (DGX Spark); "" elsewhere.
            "note": r.note,
            # The tier-table column the pick came from (chat/code/reasoning/
            # cpu_fallback/vision/embed); "" for a rec built outside the table.
            "use_case": r.use_case,
        }
        for r in recs
    ]

    opt_data = {
        "flash_attention": opts.flash_attention,
        "num_parallel": opts.num_parallel,
        "recommended_ctx": opts.recommended_ctx,
        "recommended_quant": opts.recommended_quant,
        "architecture": opts.architecture,
        "compute_capability": list(opts.compute_capability),
        "notes": opts.notes,
    }

    return {
        "recommendations": rec_data,
        "optimizations": opt_data,
        "oom_check": oom_results,
    }


@app.get("/v1/system/recommendations", summary="Model recommendations based on detected GPU")
async def system_recommendations(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return Nemotron model recommendations and Ollama optimisation settings for
    the detected GPU. Safe to call on CPU-only hosts. GPU detection (and its
    nvidia-smi subprocesses) runs off the event loop."""
    try:
        return _response_envelope(await asyncio.to_thread(_serialize_recommendations))
    except Exception as exc:
        logger.warning("Recommendations endpoint error: %s", exc)
        return _response_envelope({
            "recommendations": [],
            "optimizations": {
                "flash_attention": False,
                "num_parallel": 1,
                "recommended_ctx": 2048,
                "recommended_quant": "Q4_K_M",
                "architecture": "Unknown",
                "compute_capability": [0, 0],
                "notes": ["GPU detection unavailable"],
            },
            "oom_check": {},
        })


class StorageConfigureRequest(BaseModel):
    home_dir: str | None = Field(
        default=None,
        description="Persistent NVH_HOME on a mounted user-writable volume",
    )
    min_free_gb: float = Field(default=200.0, ge=0)
    activate: bool = True

    @field_validator("home_dir")
    @classmethod
    def clean_home_dir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SetupAssistantRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME candidate to use while answering setup questions",
    )


class SetupHomeRequest(BaseModel):
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )
    min_free_gb: float = Field(default=200.0, ge=0)


class SetupServiceActionRequest(BaseModel):
    service_id: str = Field(..., min_length=1, max_length=80)
    action_id: str = Field(..., min_length=1, max_length=80)
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )


class WizardPlanRequest(BaseModel):
    profile: str = Field(default="student", description="Mission profile to plan")
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )
    min_free_gb: float = Field(default=200.0, ge=0)


class WizardMissionBuildRequest(BaseModel):
    profile: str = Field(default="student", description="Mission profile to build")
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )
    torch_profile: str = Field(
        default="nvidia-cu130",
        description="PyTorch install profile used when the mission includes ComfyUI",
    )
    force_update: bool = False
    min_free_gb: float = Field(default=200.0, ge=0)


class SupportSnapshotRequest(BaseModel):
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )
    include_logs: bool = True
    min_free_gb: float = Field(default=200.0, ge=0)


class VaultInitRequest(BaseModel):
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )


class VaultMemoryRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    body: str = Field(..., min_length=1, max_length=20000)
    category: str = Field(default="Wizard Memory", max_length=80)
    tags: list[str] = Field(default_factory=list)
    source: str = Field(
        default="api",
        max_length=16,
        description="The writer stamped as `Source:` (`api`, `web`, `wizard`, ...; see MEMORY_SOURCES)",
    )
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )


class ObsidianInstallRequest(BaseModel):
    home_dir: str | None = Field(
        default=None,
        description="Optional NVH_HOME on the persistent mounted volume",
    )
    force_update: bool = False


@app.get("/v1/system/storage", summary="Inspect rootless persistent storage")
async def system_storage(
    home_dir: str | None = None,
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the active rootless storage layout and preflight warnings."""
    from nvh.integrations.workspace.storage import storage_status

    return _response_envelope(
        storage_status(home_dir=home_dir, min_free_gb=min_free_gb).as_dict()
    )


@app.post("/v1/system/storage", summary="Configure rootless persistent storage")
async def configure_system_storage(
    request: StorageConfigureRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Create and activate the rootless NVH_HOME directory layout."""
    from nvh.integrations.workspace.storage import ensure_storage

    return _response_envelope(
        ensure_storage(
            request.home_dir,
            min_free_gb=request.min_free_gb,
            activate=request.activate,
        ).as_dict()
    )


@app.get("/v1/vault/status", summary="Inspect rootless nvHive Vault memory")
async def vault_status_endpoint(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the Markdown vault and optional Obsidian status."""
    from nvh.integrations.workspace.vault import vault_status

    return _response_envelope(vault_status(home_dir=home_dir))


@app.post("/v1/vault/init", summary="Create rootless nvHive Vault memory")
async def vault_init_endpoint(
    request: VaultInitRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Seed a durable Markdown vault under NVH_HOME."""
    from nvh.integrations.workspace.vault import init_vault

    return _response_envelope(init_vault(home_dir=request.home_dir))


@app.post("/v1/vault/memory", summary="Save a note into nvHive Vault")
async def vault_memory_endpoint(
    request: VaultMemoryRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Write a Markdown memory note without using a database or root path.

    The writer refuses a body that is nothing but a secret
    (``ValueError("nothing to remember after redacting secrets")``); that is
    a client-input condition and comes back as a 400 with the writer's own
    words, the text the REPL prints — not as a 500 with a server traceback.

    0.46 §2: after the write the note alone is indexed into the RAG
    ``vault`` collection, best effort; ``indexed`` says whether it is
    answerable through ``rag_ask_vault`` yet. The save never waits on more
    than that one call and never fails because of it (no embedder, Ollama
    unreachable, a failed ingest — all ``false``). The record fields the
    writer returns (``id``, ``schema``, ``source``, ``redacted``, ...) pass
    through unchanged.
    """
    from nvh.integrations.workspace.vault import append_vault_memory

    try:
        note = append_vault_memory(
            request.title,
            request.body,
            category=request.category,
            tags=request.tags,
            home_dir=request.home_dir,
            source=request.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    indexed = False
    # The engine's admission (its Atohi broker, when one is bound) — the same
    # object every other RAG route and the Wizard's ``remember`` hand the
    # embedder, so an Atohi-managed box indexes this note like the others
    # instead of building a brokerless policy that can never be admitted.
    admission = getattr(getattr(_engine, "registry", None), "admission", None)
    try:
        from nvh.integrations.rag import index_vault_note

        indexed = bool(await index_vault_note(
            FilePath(note["path"]), home_dir=request.home_dir, admission=admission,
        ))
    except ResourcePaused as exc:  # a BaseException: the GPU is paused, the save stands, no index yet
        logger.info("vault memory: index deferred, resource paused (%s)", exc)
    except Exception as exc:  # the index is derived; the save stands
        logger.debug("vault memory: index_vault_note failed: %s", exc)
    return _response_envelope({**note, "indexed": indexed})


@app.post("/v1/vault/obsidian/install", summary="Install Obsidian rootlessly")
async def vault_obsidian_install_endpoint(
    request: ObsidianInstallRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Install the Obsidian AppImage under NVH_HOME/apps when supported."""
    from nvh.integrations.workspace.vault import install_obsidian

    return _response_envelope(
        install_obsidian(
            home_dir=request.home_dir,
            force_update=request.force_update,
        )
    )


@app.get("/v1/system/mount-autopilot", summary="Detect likely persistent mounts")
async def system_mount_autopilot(
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Recommend a persistent NVH_HOME without requiring root access."""
    from nvh.integrations.workspace.mount_autopilot import mount_autopilot_report

    return _response_envelope(mount_autopilot_report(min_free_gb=min_free_gb))


@app.post("/v1/system/mount-autopilot/activate", summary="Activate the best persistent mount")
async def system_mount_autopilot_activate(
    request: SetupHomeRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Create and activate the highest-scoring discovered NVH_HOME."""
    from nvh.integrations.workspace.mount_autopilot import activate_recommended_mount

    return _response_envelope(
        activate_recommended_mount(
            min_free_gb=request.min_free_gb,
            extra_roots=[request.home_dir] if request.home_dir else None,
        )
    )


@app.get("/v1/system/runtime", summary="Inspect rootless runtime fallback status")
async def system_runtime(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return whether nvHive can use Python venv/pip or needs micromamba fallback."""
    from nvh.integrations.services.runtime import runtime_status

    return _response_envelope(runtime_status().as_dict())


@app.get("/v1/wizard/passport", summary="Return the rootless Workspace Passport")
async def wizard_passport(
    home_dir: str | None = None,
    create: bool = True,
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the canonical rootless workspace identity and durability state."""
    from nvh.integrations.workspace.passport import workspace_passport

    return _response_envelope(
        workspace_passport(
            home_dir=home_dir,
            create=create,
            min_free_gb=min_free_gb,
        )
    )


@app.get("/v1/system/passport", summary="Return the rootless Workspace Passport")
async def system_passport(
    home_dir: str | None = None,
    create: bool = True,
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Alias for clients that group Workspace Passport under system state."""
    from nvh.integrations.workspace.passport import workspace_passport

    return _response_envelope(
        workspace_passport(
            home_dir=home_dir,
            create=create,
            min_free_gb=min_free_gb,
        )
    )


@app.post("/v1/system/passport/refresh", summary="Refresh the Workspace Passport")
async def system_passport_refresh(
    request: SetupHomeRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Refresh and persist the Workspace Passport under NVH_HOME/config."""
    from nvh.integrations.workspace.passport import workspace_passport

    return _response_envelope(
        workspace_passport(
            home_dir=request.home_dir,
            create=True,
            min_free_gb=request.min_free_gb,
        )
    )


@app.get("/v1/wizard/rootless-policy", summary="Return no-root policy gates")
async def wizard_rootless_policy(
    home_dir: str | None = None,
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the shared rootless gate used by setup/install decisions."""
    from nvh.integrations.workspace.passport import rootless_policy_report

    return _response_envelope(
        rootless_policy_report(home_dir=home_dir, min_free_gb=min_free_gb)
    )


@app.get("/v1/wizard/plan", summary="Return a rootless wizard mission plan")
async def wizard_plan(
    profile: str = "student",
    home_dir: str | None = None,
    min_free_gb: float = 200.0,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Plan a no-root mission using action IDs the WebUI can run safely."""
    from nvh.integrations.workspace.passport import workspace_plan

    return _response_envelope(
        workspace_plan(
            profile=profile,
            home_dir=home_dir,
            min_free_gb=min_free_gb,
        )
    )


@app.get("/v1/wizard/mission-plan", summary="Return a concrete backend mission build plan")
async def wizard_mission_plan(
    profile: str = "student",
    min_free_gb: float = 200.0,
    torch_profile: str = "nvidia-cu130",
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the exact pack/model/ComfyUI stages a one-click mission will run."""
    from nvh.integrations.wizard.mission_builder import mission_profile_plan

    return _response_envelope(
        mission_profile_plan(
            profile,
            torch_profile=torch_profile,
            min_free_gb=min_free_gb,
            home_dir=home_dir,
        )
    )


@app.post("/v1/wizard/mission/job", summary="Start a backend-owned AI Wizard mission build")
async def wizard_mission_job(
    request: WizardMissionBuildRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Build an entire mission profile as one persistent cancellable job."""
    from nvh.integrations.services.jobs import start_job
    from nvh.integrations.wizard.mission_builder import MISSION_TITLES, install_mission_profile
    from nvh.integrations.workspace.storage import ensure_storage

    profile = request.profile.strip().lower() or "student"
    title = MISSION_TITLES.get(profile, profile.title())
    request_data = request.model_dump()
    if request.home_dir:
        storage = ensure_storage(
            request.home_dir,
            min_free_gb=request.min_free_gb,
            activate=True,
        )
        request_data["home_dir"] = str(storage.layout.home)
    job = start_job(
        kind="wizard-mission",
        title=f"Build {title}",
        request=request_data,
        source_factory=lambda: install_mission_profile(
            profile,
            torch_profile=request.torch_profile,
            force_update=request.force_update,
            home_dir=request_data.get("home_dir"),
            min_free_gb=request.min_free_gb,
        ),
    )
    return _response_envelope(job)


@app.post("/v1/wizard/support-snapshot", summary="Write a redacted support snapshot")
async def wizard_support_snapshot(
    request: SupportSnapshotRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Write a redacted support bundle under NVH_HOME/support."""
    from nvh.integrations.workspace.passport import support_snapshot

    # Embeds the DEEP checks (Engine init + provider pings, 10-30 s): off the loop.
    return _response_envelope(
        await asyncio.to_thread(
            support_snapshot,
            home_dir=request.home_dir,
            include_logs=request.include_logs,
            min_free_gb=request.min_free_gb,
        )
    )


@app.get("/v1/setup/helper", summary="Local setup helper recommendations")
async def setup_helper(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return offline setup recommendations for the student workstation wizard."""
    from nvh.integrations.wizard.setup_agent import setup_helper_report

    return _response_envelope(setup_helper_report(home_dir=home_dir, admission=get_engine().registry.admission))


@app.get("/v1/setup/services", summary="Return rootless service registry status")
async def setup_services(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return normalized status for nvHive apps, runtimes, URLs, ports, and logs."""
    from nvh.integrations.services.service_registry import list_service_statuses

    return _response_envelope(list_service_statuses(home_dir=home_dir))


@app.get("/v1/setup/service-health", summary="Return rootless service health report")
async def setup_service_health(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return service health, ports, next safe actions, and copyable support text."""
    from nvh.integrations.services.service_registry import service_health_report

    return _response_envelope(service_health_report(home_dir=home_dir))


@app.post("/v1/setup/service-action", summary="Run an allowlisted rootless service action")
async def setup_service_action(
    request: SetupServiceActionRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Run or route a small allowlisted rootless service action."""
    from nvh.integrations.services.service_registry import run_service_action

    try:
        result = run_service_action(
            request.service_id,
            request.action_id,
            home_dir=request.home_dir,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _response_envelope(result)


@app.get("/v1/setup/mission-control", summary="Return AI Wizard setup mission timeline")
async def setup_mission_control(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the combined boot, repair, model-fit, and smoke-test timeline."""
    from nvh.integrations.services.mission_control import mission_control_report

    return _response_envelope(mission_control_report(home_dir=home_dir))


@app.get("/v1/setup/auto-repair", summary="Preview safe rootless auto-repairs")
async def setup_auto_repair(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the safe repair queue without running installers or downloads."""
    from nvh.integrations.wizard.auto_repair import auto_repair_plan

    return _response_envelope(auto_repair_plan(home_dir=home_dir))


@app.post("/v1/setup/repair-workspace", summary="Run safe rootless workspace repairs")
async def setup_repair_workspace(
    request: SetupHomeRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Run idempotent repairs that leave user files, models, and app data intact."""
    from nvh.integrations.wizard.auto_repair import run_safe_repairs

    return _response_envelope(run_safe_repairs(home_dir=request.home_dir))


@app.get("/v1/wizard/diagnostics", summary="Active Wizard diagnostic findings + live context")
async def wizard_diagnostics(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the consolidated diagnostic findings the Wizard sees this turn.

    Powers the setup-page System Check section (one source of truth) and is
    the same data folded into the Wizard's system prompt — so a finding the
    user clicks on the setup page is the *exact* finding the Wizard would
    cite if asked. The setup page links each item to
    ``/wizard?issue=<finding.id>`` for a guided fix.

    Read-only and idempotent; safe to poll.
    """
    from nvh.integrations.wizard.context import wizard_context
    from nvh.integrations.wizard.findings import derive_findings

    # The snapshot spawns nvidia-smi / reads Ollama; keep it off the event loop.
    snapshot = await asyncio.to_thread(wizard_context, home_dir=home_dir)
    findings = derive_findings(snapshot)
    return _response_envelope({
        "findings": [f.to_dict() for f in findings],
        "context": snapshot,
        "counts": {
            "total": len(findings),
            "error": sum(1 for f in findings if f.severity == "error"),
            "warn": sum(1 for f in findings if f.severity == "warn"),
            "info": sum(1 for f in findings if f.severity == "info"),
        },
    })


@app.post("/v1/wizard/reconnect", summary="Wizard reconnect — preflight + auto-repair + UI-friendly summary")
async def wizard_reconnect(
    request: SetupHomeRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Run the boot-preflight reconnect routine and shape it for the WebUI.

    Returns the "Welcome back" payload: a one-line greeting, the facts that
    survived since last session, the facts that changed, the safe repairs
    that ran automatically, and the items that still need user action.
    Powers the chat-mount welcome panel and is read by the AI Wizard chat
    when greeting the user.
    """
    from nvh.integrations.wizard.reconnect import wizard_reconnect as run_reconnect

    # The probes (nvidia-smi, Ollama, file scans) and repairs are blocking and take
    # many seconds: run them on a worker thread so the loop keeps answering
    # /v1/health and the rest while the reconnect is in flight.
    return _response_envelope(await asyncio.to_thread(run_reconnect, home_dir=request.home_dir))


class WizardChatToolOutcome(BaseModel):
    """What the user did with one tool card of a prior assistant turn.

    Confirm / privileged cards run from the WebUI after the turn ended, so the
    model never saw the result; the next turn carries it here and ``chat.py``
    renders it as a ``TOOL_RESULT`` block (redacted, cut to 300 chars).
    """

    name: str = Field(..., min_length=1, max_length=64)
    ok: bool = False
    summary: str = Field(default="", max_length=300)


class WizardChatTurn(BaseModel):
    role: str = Field(..., min_length=1, max_length=16)
    content: str = Field(..., max_length=20_000)
    # The specialist profile that produced an assistant turn (``used_profile``
    # in the chat reply), echoed back by the WebUI so the concierge's
    # continuity tier can keep a thread on the profile it started with. Absent
    # on user turns and on turns from before profiles existed.
    used_profile: str | None = Field(default=None, max_length=64)
    # Assistant turns only: outcomes of that turn's tool cards (ran, refused,
    # handed to a terminal, skipped). At most eight reach the prompt.
    tool_results: list[WizardChatToolOutcome] | None = Field(default=None, max_length=16)


class WizardChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=20_000)
    history: list[WizardChatTurn] = Field(default_factory=list, max_length=40)
    home_dir: str | None = None
    # When set, the Wizard turn is persisted to the conversations store so
    # subsequent reconnects can resume the thread. Best-effort: a missing
    # conversation never breaks the chat reply.
    conversation_id: str | None = None
    # Optional named agent profile (e.g. "coder", "researcher"). Falls back
    # to the default Wizard persona when omitted or unknown.
    profile: str | None = None
    # Clamp the read→think→act→react loop. 1 = "just answer, no tools",
    # 3 (current ceiling) = "let it chain". Clamped server-side.
    max_iterations: int | None = Field(default=None, ge=1, le=10)
    # Images for this turn (the WebUI's drop / paste / attach affordance).
    # The ``/v1/query`` attachment shape, at most 6, 20 MB each (the vision
    # tools' own cap). Only real images are accepted — a document, or bytes
    # that carry no image signature, is a 400; documents belong to
    # ``/v1/rag/upload-ingest``. The bytes land under the process's
    # ``$NVH_HOME/rag/uploads/wizard/<conversation_id or a fresh id>/`` (never
    # under ``home_dir``: the vision allowlist reads the process home) and the
    # user turn gets one line naming the paths, so the allowlisted
    # ``analyze_image`` / ``read_text_from_image`` tools can read them. The
    # response echoes the landed paths as ``attachment_paths``.
    attachments: list[WizardChatAttachment] = Field(default_factory=list, max_length=6)


#: One Wizard chat attachment may decode to at most this many bytes — the
#: vision tools' cap, so an image the chat accepts is one the tools will read.
WIZARD_ATTACHMENT_MAX_BYTES = _VISION_MAX_IMAGE_BYTES

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+)?(?:;[\w.=-]+)*;base64,(?P<data>.*)$", re.S)
_ATTACHMENT_SLUG_RE = re.compile(r"[^a-z0-9._-]+")
_CONVERSATION_DIR_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _attachment_label(att: QueryAttachment, index: int) -> str:
    return repr(att.name) if att.name else f"#{index + 1}"


def _attachment_mime(att: QueryAttachment) -> str | None:
    """The declared mime type, else the one inside a ``data:`` URL, lower-cased."""
    mime = (att.mime_type or "").strip().lower()
    if not mime:
        match = _DATA_URL_RE.match(att.content.strip())
        if match and match.group("mime"):
            mime = match.group("mime").lower()
    return mime or None


def _attachment_bytes(att: QueryAttachment, label: str) -> bytes:
    """Decode ``content`` — raw base64 or a ``data:…;base64,`` URL — or 400."""
    raw = att.content.strip()
    match = _DATA_URL_RE.match(raw)
    if match:
        raw = match.group("data")
    try:
        return base64.b64decode("".join(raw.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Attachment {label} is not valid base64 ({exc}).",
        ) from exc


def _attachment_stem(name: str, index: int) -> str:
    """A filesystem-safe stem from a browser-supplied name: slug of the basename, no path parts."""
    stem = FilePath(name or "").name
    stem = FilePath(stem).stem if FilePath(stem).suffix else stem
    stem = _ATTACHMENT_SLUG_RE.sub("-", stem.strip().lower()).strip(".-_")[:60]
    return stem or f"image-{index + 1}"


def _attachment_dir_name(conversation_id: str | None) -> str:
    """The conversation id when it is a plain token (UUIDs are), else a fresh id."""
    cid = (conversation_id or "").strip()
    if cid and _CONVERSATION_DIR_RE.match(cid):
        return cid
    return uuid.uuid4().hex


def _land_upload(upload_dir: FilePath, filename: str, data: bytes) -> FilePath:
    """Write ``data`` as ``upload_dir/filename`` — ``<stem>-N<ext>`` on a name collision — and return the path.

    The one landing step ``/v1/rag/upload-ingest`` and the Wizard chat's
    attachments share. ``filename`` must already be a bare, safe name (no
    path parts); ``upload_dir`` must exist.
    """
    stem, ext = FilePath(filename).stem, FilePath(filename).suffix
    dest = upload_dir / filename
    counter = 1
    while dest.exists():
        dest = upload_dir / f"{stem}-{counter}{ext}"
        counter += 1
    dest.write_bytes(data)
    return dest


def _land_wizard_attachments(request: WizardChatRequest) -> list[str]:
    """Write the request's image attachments to disk; the landed paths, in order.

    Everything is validated before anything is written, so a batch with one
    document in it lands nothing: each attachment must declare (or carry in
    its data URL) one of the vision bridge's image mimes
    (:data:`nvh.integrations.wizard.vision_bridge.IMAGE_MIME_SUFFIXES`),
    decode as base64, fit :data:`WIZARD_ATTACHMENT_MAX_BYTES` and start with
    a png/jpeg/gif/webp/bmp signature — the suffix it lands with comes from
    the bytes, not the declaration, so the vision tool tells a cloud model
    the truth. Files land under the process's
    ``$NVH_HOME/rag/uploads/wizard/<conversation id or fresh id>/``
    (``vision_bridge.wizard_uploads_root()``, the very root the tools'
    allowlist reads — ``request.home_dir`` never moves them out of reach),
    named ``<slug><ext>`` with a counter on collisions. Refusals are 400s.
    """
    if not request.attachments:
        return []
    from nvh.integrations.wizard.vision_bridge import (
        IMAGE_KINDS_TEXT,
        IMAGE_MIME_SUFFIXES,
        sniff_image_suffix,
        wizard_uploads_root,
    )

    prepared: list[tuple[str, bytes]] = []
    for index, att in enumerate(request.attachments):
        label = _attachment_label(att, index)
        mime = _attachment_mime(att)
        if not mime or not mime.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Attachment {label} is {mime or 'of unknown type'}: the Wizard chat only "
                    "accepts images (image/*). Add documents to the knowledge base with "
                    "/v1/rag/upload-ingest instead."
                ),
            )
        if mime not in IMAGE_MIME_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"Attachment {label} has an unsupported image type {mime}; use {IMAGE_KINDS_TEXT}.",
            )
        data = _attachment_bytes(att, label)
        if len(data) > WIZARD_ATTACHMENT_MAX_BYTES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Attachment {label} is {len(data) / 1024 / 1024:.1f} MB; "
                    f"the limit is {WIZARD_ATTACHMENT_MAX_BYTES // (1024 * 1024)} MB per image."
                ),
            )
        ext = sniff_image_suffix(data[:16])
        if ext is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Attachment {label} is declared {mime} but its bytes carry no {IMAGE_KINDS_TEXT} "
                    "signature; the Wizard chat only lands real images."
                ),
            )
        prepared.append((f"{_attachment_stem(att.name, index)}{ext}", data))

    upload_dir = wizard_uploads_root() / _attachment_dir_name(request.conversation_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return [str(_land_upload(upload_dir, name, data)) for name, data in prepared]


def _wizard_question(request: WizardChatRequest) -> tuple[str, list[str]]:
    """``(user turn, landed paths)``: the question, plus the attached-images line when images landed.

    The paths are echoed to the client as ``attachment_paths`` so a follow-up
    turn's history can carry the same line the model saw.
    """
    paths = _land_wizard_attachments(request)
    if not paths:
        return request.question, []
    from nvh.integrations.wizard.chat import append_attached_images

    return append_attached_images(request.question, paths), paths


def _wizard_history(turns: list[WizardChatTurn]) -> list[dict[str, Any]]:
    """Plain-dict history for ``wizard_chat`` — ``used_profile`` only on turns that carry one.

    ``chat.py`` passes history through untouched, so this is the one place the
    concierge's continuity tier depends on for reading the prior profile.
    """
    return [
        {
            "role": t.role,
            "content": t.content,
            **({"used_profile": t.used_profile} if t.used_profile else {}),
            **({"tool_results": [o.model_dump() for o in t.tool_results]} if t.tool_results else {}),
        }
        for t in turns
    ]


@app.post("/v1/wizard/chat", summary="AI Wizard chat — live-state-grounded conversation")
@_resource_pause_response
async def wizard_chat_endpoint(
    request: WizardChatRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Answer a Wizard question grounded in the live workspace state.

    Returns the LLM-routed answer when any provider is healthy, falling
    back to the deterministic setup helper when no model is reachable.
    Either way the response shape is stable: ``{answer, mode, context, ...}``.
    """
    from nvh.integrations.wizard.chat import wizard_chat as _wizard_chat

    history = _wizard_history(request.history)
    question, attachment_paths = _wizard_question(request)
    result = await _wizard_chat(
        question,
        history=history,
        home_dir=request.home_dir,
        conversation_id=request.conversation_id,
        profile=request.profile,
        max_iterations=request.max_iterations,
    )
    if attachment_paths and isinstance(result, dict):
        # What the user turn actually carried, so the client can keep the
        # attached-images line in its history for the follow-up turns.
        result = {**result, "attachment_paths": attachment_paths}
    return _response_envelope(result)


class _ClosingStreamingResponse(StreamingResponse):
    """A streaming response that closes its body iterator when it stops sending.

    Starlette leaves the iterator to the garbage collector. The Wizard's
    stream stores a turn the client stopped from its close handler, so a
    disconnect that landed while the generator was parked at a ``yield``
    wrote the stopped turn only at some later collection. The close handler
    does not await, so closing here completes inside a cancelled scope.
    """

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001 — closing must never mask the response's own outcome
                    pass


@app.post("/v1/wizard/chat/stream", summary="AI Wizard chat — Server-Sent Events stream")
async def wizard_chat_stream_endpoint(
    request: WizardChatRequest,
    _auth: None = Depends(require_auth),
) -> StreamingResponse:
    """Stream a Wizard turn as Server-Sent Events.

    Each event is a JSON object — see ``wizard_chat_stream`` for the event
    type taxonomy. Token events arrive as the LLM emits them so the UI can
    render text incrementally. Tool calls and results are interleaved as
    discrete events so the UI can show "Wizard is using X..." cards.
    """
    from nvh.integrations.wizard.chat import wizard_chat_stream

    history = _wizard_history(request.history)
    # Land attachments before the response starts: a refused document is a
    # real 400, not an error event inside an already-open stream.
    question, attachment_paths = _wizard_question(request)

    async def _event_source():
        try:
            # ``aclosing``: when this generator is closed, the Wizard's is
            # closed with it at once, not whenever it is collected. Its close
            # handler is what stores a turn the client stopped.
            async with aclosing(wizard_chat_stream(
                question,
                history=history,
                home_dir=request.home_dir,
                conversation_id=request.conversation_id,
                profile=request.profile,
                max_iterations=request.max_iterations,
            )) as events:
                async for event in events:
                    if attachment_paths and isinstance(event, dict) and event.get("type") == "done":
                        # The landed paths ride on `done`, so the client can keep
                        # the attached-images line in its history for follow-ups.
                        event = {**event, "attachment_paths": attachment_paths}
                    yield f"data: {json.dumps(event)}\n\n".encode()
        except ResourcePaused as exc:
            yield f"data: {json.dumps({'type': 'error', **exc.as_dict()})}\n\n".encode()
        except Exception as exc:
            # Streaming errors can't raise to FastAPI cleanly after headers
            # are flushed — emit them as a final event so the client sees
            # something actionable instead of a torn-off connection.
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)[:300]})}\n\n".encode()

    return _ClosingStreamingResponse(
        _event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/mcp/servers", summary="List configured MCP servers + cached tool status")
async def mcp_servers_list(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Status of every configured external MCP tool server.

    Reads config (``$NVH_HOME/config/mcp-servers.json``) + the tools cache;
    never connects to servers (that's ``POST /v1/mcp/refresh``). An empty
    list with ``configured: false`` means the feature is simply unused.
    """
    from nvh.integrations.mcp_client import load_mcp_config, servers_status

    servers = servers_status(home_dir=home_dir)
    return _response_envelope({
        "configured": bool(load_mcp_config(home_dir=home_dir)),
        "servers": servers,
    })


@app.post("/v1/mcp/refresh", summary="Reconnect to MCP servers and refresh the tools cache")
async def mcp_refresh(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Connect to each enabled MCP server, list tools, rewrite the cache.

    Per-server failures land in the cache as ``ok: false`` + error rather
    than failing the request — one dead server must not hide the rest.
    """
    from nvh.integrations.mcp_client import refresh_all_tools, servers_status

    await refresh_all_tools(home_dir=home_dir)
    return _response_envelope({"servers": servers_status(home_dir=home_dir)})


@app.get("/v1/wizard/profiles", summary="List Wizard agent profiles (built-in + user-defined)")
async def wizard_profiles_list(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the agent-profile catalog so the UI can render a switcher.

    Built-in profiles always appear first; user-defined profiles follow.
    A user can override a built-in by saving a profile with the same name.

    Each row is ``AgentProfile.to_dict()`` — since 0.46 that carries
    ``starter``, the on-persona prompt the empty state seeds the composer
    with — plus ``accent`` and ``background``: the core built-in avatar
    spec's two colours (``nvh.integrations.wizard.avatars``), ``""`` for a
    user profile, whose avatar is a file or URL with no colour on record.

    A user profile with a portrait still has ``avatar: ""`` in its YAML:
    Generate Portrait and Upload write a file under
    ``agent-profiles/avatars/`` and nothing else. Such a row leaves here with
    the avatar route's URL, so the portrait shows wherever the agent does.
    """
    from nvh.integrations.wizard.avatars import _BUILT_IN_AVATARS
    from nvh.integrations.wizard.profiles import _avatar_url_for, _profiles_dir, list_profiles
    from nvh.integrations.workspace.storage import nvh_home

    # The names that have a file under avatars/, from one pass over the
    # folder. Which file types count stays ``resolve_avatar``'s decision:
    # asking it per row re-reads every profile and the whole image each time,
    # and a stray file it will not serve costs one 404 that the UI answers
    # with the letter. ``avatars_dir()`` would create the folder, so it is
    # not used. The avatar route reads only the process's own home, so a
    # listing of some other home has no URL to offer.
    with_portrait: set[str] = set()
    if nvh_home(home_dir)[0] == nvh_home()[0]:
        try:
            saved = (_profiles_dir(home_dir) / "avatars").iterdir()
            with_portrait = {entry.stem for entry in saved if entry.is_file()}
        except OSError:
            pass  # no avatars folder: nobody has saved a portrait yet

    profiles: list[dict[str, Any]] = []
    for profile in list_profiles(home_dir=home_dir):
        row = profile.to_dict()
        spec = _BUILT_IN_AVATARS.get(profile.name)
        row["background"] = spec[0] if spec else ""
        row["accent"] = spec[1] if spec else ""
        if not profile.built_in and not row["avatar"] and profile.name in with_portrait:
            row["avatar"] = _avatar_url_for(profile.name)
        profiles.append(row)
    return _response_envelope({"profiles": profiles})


class WizardProfileUpsertRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., max_length=128)
    description: str = Field(default="", max_length=400)
    system_prompt: str = Field(default="", max_length=8000)
    prompt_template: str = ""
    provider: str = ""
    model: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    tools_allowed: list[str] | None = None
    tags: list[str] = Field(default_factory=list)
    # The empty-state starter prompt (``AgentProfile.starter``, 0.46); "" = none.
    starter: str = Field(default="", max_length=400)
    home_dir: str | None = None


@app.post("/v1/wizard/profiles", summary="Create or update a user-defined agent profile")
async def wizard_profiles_upsert(
    request: WizardProfileUpsertRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Persist a profile under ``$NVH_HOME/agent-profiles/<name>.yaml``.

    Saving a profile with the same name as a built-in is allowed and acts
    as an override — the user version wins at runtime.
    """
    from nvh.integrations.wizard.profiles import AgentProfile, save_user_profile

    profile = AgentProfile(
        name=request.name,
        title=request.title,
        description=request.description,
        system_prompt=request.system_prompt,
        prompt_template=request.prompt_template,
        provider=request.provider,
        model=request.model,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        tools_allowed=request.tools_allowed,
        tags=request.tags,
        starter=request.starter,
    )
    path = save_user_profile(profile, home_dir=request.home_dir)
    return _response_envelope({"saved": True, "path": str(path), "name": profile.name})


@app.get(
    "/v1/wizard/profiles/{name}/avatar",
    summary="Return the avatar image (SVG/PNG) for a profile",
)
async def wizard_profile_avatar(
    request: Request,
    name: str = Path(..., description="Profile name"),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Response:
    """Resolve and return the avatar bytes for ``name``.

    Built-ins always resolve to an inline SVG (~400B). User profiles can
    override by dropping a PNG/JPG/WEBP/SVG into
    ``NVH_HOME/agent-profiles/avatars/<name>.<ext>``. 404 when neither
    exists; callers should fall back to an initial-style placeholder.

    The WebUI loads this URL in ``<img>`` tags, which cannot send a header,
    so the route carries no ``require_auth`` dependency and applies the rule
    itself. In open mode nothing changes. On a keyed API a request without a
    credential gets a stock SVG — a constant of the package, rendered without
    reading the profile home — and a 401 for anything else: a saved avatar is
    user content, served with the key like ``/v1/outputs/images``.

    Only the process's own profile home is read. There is no ``home_dir``
    parameter: it let any caller have ``<dir>/agent-profiles`` created and
    every YAML in it parsed.
    """
    from nvh.integrations.wizard.avatars import render_built_in_avatar
    from nvh.integrations.wizard.profiles import resolve_avatar

    try:
        await require_auth(request, credentials)
    except HTTPException:
        svg = render_built_in_avatar(name)
        if svg is None:
            raise
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=300"},
        )

    resolved = resolve_avatar(name)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"No avatar for '{name}'")
    content_type, body = resolved
    return Response(
        content=body,
        media_type=content_type,
        # A shared cache must not hand a keyed API's avatar to the next caller.
        headers={"Cache-Control": f"{'private' if key_required() else 'public'}, max-age=300"},
    )


class WizardProfileAvatarGenerateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    # Prompt is optional — when missing we derive one from the profile's
    # description / persona so the user doesn't have to write art-speak.
    prompt: str | None = Field(default=None, max_length=2000)
    style: str = Field(default="portrait", max_length=64)
    home_dir: str | None = None


@app.post(
    "/v1/wizard/profiles/{name}/avatar/generate",
    summary="Generate a portrait for a user profile (NVIDIA-hosted or local ComfyUI)",
)
async def wizard_profile_avatar_generate(
    name: str = Path(..., description="Profile name"),
    request: WizardProfileAvatarGenerateRequest = None,  # type: ignore[assignment]
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Render a portrait through the image backend and save it as the
    profile's avatar. Returns the saved path + a URL the UI can render.

    This is the "create a new agent and pick a portrait" flow's image side.
    The backend is the one :func:`nvh.integrations.imagegen.plan_image_backend`
    picks (``NVAPI_KEY`` → NVIDIA-hosted, else the ComfyUI nvHive recorded
    when it started it, else none); the plan is computed first so a failure
    names the backend that ran — ``Image generation failed (<backend>): …``
    — instead of blaming ComfyUI for every error. With no backend the
    envelope is ``ok=False`` with the shim's four-bullet hint.
    """
    from nvh.integrations.wizard.profiles import (
        avatars_dir,
        get_profile,
    )

    if request is None:
        request = WizardProfileAvatarGenerateRequest(name=name)
    profile = get_profile(name, home_dir=request.home_dir)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Profile '{name}' not found")

    # Build a prompt from the profile if the caller didn't supply one.
    derived_prompt = request.prompt or (
        f"Portrait avatar of an AI assistant persona named {profile.title}. "
        f"Personality: {profile.description}. "
        f"{request.style} style, plain studio background, "
        "soft lighting, head-and-shoulders framing, no text."
    )

    try:
        from nvh.integrations.installs.comfyui import generate_portrait
    except Exception:
        # ComfyUI helper not bundled in this build — surface a clean error.
        return _response_envelope({
            "ok": False,
            "error": "ComfyUI portrait generation isn't wired up in this build.",
            "hint": "Install the ComfyUI studio pack and retry, or upload a "
                    "PNG to NVH_HOME/agent-profiles/avatars/<name>.png manually.",
        })

    # The plan the shim will follow, computed first so the error path can name
    # the backend that ran. Off the loop: the ComfyUI probe is a blocking GET.
    backend: str | None = None
    plan_summary = ""
    try:
        from nvh.integrations.imagegen import plan_image_backend

        plan = await asyncio.to_thread(plan_image_backend, home_dir=request.home_dir)
        backend = plan.get("backend") or None
        plan_summary = str(plan.get("summary") or "")
    except Exception as exc:
        logger.debug("avatar/generate: plan_image_backend failed: %s", exc)

    try:
        # generate_portrait returns the raw image bytes on success or raises.
        image_bytes, ext = await generate_portrait(
            derived_prompt,
            home_dir=request.home_dir,
        )
    except Exception as exc:
        return _response_envelope({
            "ok": False,
            "error": f"Image generation failed ({backend or 'none'}): {exc}",
            "backend": backend,
            "plan": plan_summary,
        })

    out_dir = avatars_dir(home_dir=request.home_dir)
    out_path = out_dir / f"{name}{ext}"
    out_path.write_bytes(image_bytes)
    return _response_envelope({
        "ok": True,
        "name": name,
        "path": str(out_path),
        "url": f"/v1/wizard/profiles/{name}/avatar",
        "prompt": derived_prompt,
        "backend": backend,
        "plan": plan_summary,
    })


@app.post(
    "/v1/wizard/profiles/{name}/avatar/upload",
    summary="Upload a custom avatar image for a profile",
)
async def wizard_profile_avatar_upload(
    name: str = Path(..., description="Profile name"),
    file: UploadFile = File(...),
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Save an uploaded image as the profile's avatar.

    Accepted types: png / jpeg / webp / svg. Files land under
    ``NVH_HOME/agent-profiles/avatars/<name>.<ext>``. The avatar endpoint
    picks the first matching extension on read, so re-uploading replaces
    cleanly.
    """
    from pathlib import Path as _Path

    from nvh.integrations.wizard.profiles import avatars_dir

    ALLOWED = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/svg+xml": ".svg",
    }
    ctype = (file.content_type or "").lower()
    if ctype not in ALLOWED:
        # Fall back to inferring from filename so curl-without-content-type
        # still works for the obvious cases.
        suffix = _Path(file.filename or "").suffix.lower()
        ext_lookup = {".png": ".png", ".jpg": ".jpg", ".jpeg": ".jpg",
                      ".webp": ".webp", ".svg": ".svg"}
        ext = ext_lookup.get(suffix)
        if ext is None:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported avatar type {ctype or suffix}; use png/jpg/webp/svg",
            )
    else:
        ext = ALLOWED[ctype]

    body = await file.read()
    # Cap upload size — agent avatars don't need to be print-quality.
    if len(body) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Avatar must be under 5 MB")

    out_dir = avatars_dir(home_dir=home_dir)
    # Clean prior avatars so the read-side picks the new extension.
    for prev in out_dir.glob(f"{name}.*"):
        try:
            prev.unlink()
        except OSError:
            pass
    out_path = out_dir / f"{name}{ext}"
    out_path.write_bytes(body)
    return _response_envelope({
        "ok": True,
        "name": name,
        "path": str(out_path),
        "url": f"/v1/wizard/profiles/{name}/avatar",
        "bytes": len(body),
    })


@app.delete("/v1/wizard/profiles/{name}", summary="Delete a user-defined agent profile")
async def wizard_profiles_delete(
    name: str = Path(..., description="Profile name"),
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Remove a user profile YAML. Built-in profiles can't be deleted —
    use the upsert path to override their behavior instead."""
    from nvh.integrations.wizard.profiles import delete_user_profile

    ok = delete_user_profile(name, home_dir=home_dir)
    if not ok:
        raise HTTPException(status_code=404, detail=f"User profile '{name}' not found")
    return _response_envelope({"deleted": True, "name": name})


@app.get("/v1/wizard/context", summary="AI Wizard live workspace context snapshot")
async def wizard_context_endpoint(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the unified workspace snapshot the Wizard reads on every turn.

    Useful for the WebUI to render hardware/storage/job state alongside the
    chat without three separate requests, and for debugging "what does the
    Wizard see right now?" questions.
    """
    from nvh.integrations.wizard.context import wizard_context

    return _response_envelope(await asyncio.to_thread(wizard_context, home_dir=home_dir))


# Singleton Wizard tool registry — built lazily on first request.
_wizard_tool_registry = None
_wizard_tool_admission = None


def _get_wizard_tools():
    """Lazy-init the Wizard tool registry. Importable so tests can replace it."""
    global _wizard_tool_registry, _wizard_tool_admission
    admission = get_engine().registry.admission
    if _wizard_tool_registry is None or _wizard_tool_admission is not admission:
        from nvh.integrations.wizard.tools import default_registry

        _wizard_tool_registry = default_registry(admission=admission)
        _wizard_tool_admission = admission
    return _wizard_tool_registry


@app.get("/v1/wizard/tools", summary="List AI Wizard tools available for natural-language action")
async def wizard_tools_list(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return the publicly-exposed Wizard tool catalog.

    Each entry includes its safety_class so the UI knows whether to surface
    a confirmation card before calling /v1/wizard/tools/execute — a plain
    card for ``confirm``, a red one for ``privileged``. ``privileged_enabled``
    mirrors the ``NVH_ALLOW_PRIVILEGED`` kill switch (each privileged entry
    also carries ``enabled``); the tools stay listed when it is off so the
    catalogue can explain them, and execute refuses them.
    """
    from nvh.integrations.wizard.tools import privileged_enabled

    registry = _get_wizard_tools()
    tools = [tool.as_public_dict() for tool in registry.list_tools()]
    return _response_envelope({
        "tools": tools,
        "auto_count": sum(1 for t in tools if t["safety_class"] == "auto"),
        "confirm_count": sum(1 for t in tools if t["safety_class"] == "confirm"),
        "privileged_count": sum(1 for t in tools if t["safety_class"] == "privileged"),
        "privileged_enabled": privileged_enabled(),
    })


class WizardToolExecuteRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    confirmed: bool = False
    # The token the privileged card carried (``approval_token`` on the
    # unconfirmed answer / the surfaced call). Required with ``confirmed`` for
    # a privileged tool; the registry verifies it against this exact call.
    approval_token: str | None = Field(default=None, max_length=256)


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _bare_host(value: str) -> str:
    """A ``Host`` header or bind host without port or IPv6 brackets, lower-cased."""
    host = value.strip().lower()
    if host.startswith("["):
        host = host[1:host.index("]")] if "]" in host else host[1:]
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    return host


def _allowed_origin_hosts() -> frozenset[str]:
    """Hostnames of ``ALLOWED_ORIGINS`` (the WebUI origins CORS trusts)."""
    hosts = {parsed.hostname.lower() for parsed in map(urlparse, ALLOWED_ORIGINS) if parsed.hostname}
    return frozenset(hosts)


def _api_bind_host() -> str | None:
    """The host ``run_server`` bound to; ``None`` when unknown (tests, embedding)."""
    return getattr(app.state, "bind_host", None) or os.environ.get("NVH_API_BIND_HOST") or None


def _origin_allowed(origin: str) -> bool:
    if origin in ALLOWED_ORIGINS:
        return True
    try:
        return re.match(LOCAL_WEBUI_ORIGIN_REGEX, origin) is not None
    except re.error:
        return False


async def _auth_open_mode() -> bool:
    """True when ``require_auth`` would let an unauthenticated request through.

    That is exactly "no ``HIVE_API_KEY``": ``require_auth`` admits a request
    with no (or an unknown) token whenever the key is unset, however many rows
    the users table has, so counting users here would skip the bind-host
    refusal in the one configuration where the API really is open.
    ``nvh.api.deps.key_required`` is the same predicate, inverted, for the
    ``/v1/health`` payload.
    """
    return not key_required()


async def _privileged_network_refusal(http_request: Request) -> dict[str, Any] | None:
    """Why a *confirmed* privileged call must not run from where it came, or ``None``.

    The approval token proves the click matched the card; this proves the
    click came from the owner's own browser on this machine:

    - open mode (no ``HIVE_API_KEY``; registered users do not close the API)
      on a non-loopback bind means anything on the network could click for
      the owner — refused, naming the fix;
    - a ``Host`` header that is neither loopback nor a host CORS already
      trusts (``ALLOWED_ORIGINS`` / ``HIVE_CORS_ORIGINS``) is a DNS-rebound
      page talking to 127.0.0.1 under its own name — refused;
    - an ``Origin`` header outside the CORS allow-list is a cross-site page —
      refused (CORS would hide the answer, not stop the request);
    - open mode with no bind host on record (a bare ``uvicorn``, an
      embedding) and a peer that is not this machine — refused, because
      nothing else here looks at who connected;
    - open mode and a forwarding header (``X-Forwarded-Host``,
      ``X-Forwarded-For``, ``Forwarded``): the request was relayed, for
      example by an exposed WebUI's ``/api/*`` rewrite, and a relayed request
      looks exactly like a loopback one — refused.
    """
    bind_host = _api_bind_host()
    if bind_host and _bare_host(bind_host) not in _LOOPBACK_HOSTS and await _auth_open_mode():
        return {
            "ok": False,
            "refused": True,
            "error": (
                f"privileged tools are refused: the API is bound to {bind_host} in open mode "
                "(no HIVE_API_KEY), so anything on the network could approve for you. Set "
                "HIVE_API_KEY, or bind to 127.0.0.1."
            ),
        }
    if not bind_host and not _client_is_loopback(http_request) and await _auth_open_mode():
        # A bare ``uvicorn nvh.api.server:app --host 0.0.0.0`` records no bind
        # host, so the check above cannot fire; a client on the network that
        # sends ``Host: 127.0.0.1`` then looked like this machine. Unknown is
        # not treated as safe: with no bind host on record, the peer decides.
        return {
            "ok": False,
            "refused": True,
            "error": (
                "privileged tools are refused: the address this API listens on is not on record "
                "(it was not started by `nvh serve`) and the request did not come from this machine. "
                "In open mode (no HIVE_API_KEY) only this machine may approve. Set HIVE_API_KEY, or "
                "start the API with `nvh serve`."
            ),
        }
    # Presence, not a non-empty value: the Next.js rewrite stamps
    # ``x-forwarded-host`` with the request's Host, which is the empty string
    # for an HTTP/1.0 request or an empty ``Host:`` line.
    relayed = next(
        (name for name in ("x-forwarded-host", "x-forwarded-for", "forwarded") if name in http_request.headers),
        None,
    )
    if relayed and await _auth_open_mode():
        # The WebUI's Next.js server rewrites /api/* to this API and stamps
        # x-forwarded-host on what it relays, so an off-box client of an
        # exposed WebUI arrives as a loopback peer under a loopback Host. The
        # WebUI's own calls go to <host>:8000 directly, never through that
        # rewrite, so the owner's browser does not carry the header. With a
        # key the caller has proved itself and a reverse proxy is fine.
        return {
            "ok": False,
            "refused": True,
            "error": (
                f"privileged tools are refused: the request came through a proxy ({relayed}) in open mode "
                "(no HIVE_API_KEY), so it cannot be told from someone else on the network. Open the "
                "WebUI on this machine, or set HIVE_API_KEY."
            ),
        }
    host = http_request.headers.get("host")
    if host and _bare_host(host) not in _LOOPBACK_HOSTS and _bare_host(host) not in _allowed_origin_hosts():
        return {
            "ok": False,
            "refused": True,
            "error": (
                f"privileged tools are refused for Host {host!r}: approve from localhost, "
                "127.0.0.1 or [::1], or add the host to HIVE_CORS_ORIGINS (DNS-rebinding guard)"
            ),
        }
    origin = http_request.headers.get("origin")
    if origin and not _origin_allowed(origin):
        return {
            "ok": False,
            "refused": True,
            "error": f"privileged tools are refused for Origin {origin!r}: not in the CORS allow-list",
        }
    return None


def _client_is_loopback(http_request: Request) -> bool:
    """Whether the request's peer is this machine: its address is in ``_LOOPBACK_HOSTS``.

    :func:`_privileged_network_refusal` reads what the server was told (the
    bind host, ``Host``, ``Origin``); this reads who connected, for a bind
    host nobody recorded (a bare ``uvicorn``, an embedding). No peer on
    record — a Unix socket — is not loopback: unknown is not treated as safe.
    """
    client = http_request.client
    if client is None:
        return False
    host = _bare_host(client.host or "")
    if host in _LOOPBACK_HOSTS:
        return True
    # The rest of 127.0.0.0/8 and the IPv4-mapped form a dual-stack socket
    # reports (``::ffff:127.0.0.1``), which ``is_loopback`` alone calls False.
    import ipaddress

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


@app.post("/v1/wizard/tools/execute", summary="Execute an AI Wizard tool with safety enforcement")
@_resource_pause_response
async def wizard_tools_execute(
    request: WizardToolExecuteRequest,
    http_request: Request,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Run a Wizard tool. Safety enforcement happens server-side.

    Returns ``{ok, result?, error?, needs_confirmation?, tool?, ...}``. When
    ``needs_confirmation`` is true the UI should render a confirmation card
    with the included ``summary`` and re-call this endpoint with
    ``confirmed=true``. A ``privileged`` tool's card additionally carries
    ``privileged: true``, ``plan`` (the exact commands) and an
    ``approval_token`` the confirmed call must send back (the registry
    refuses with ``approval_required`` otherwise); with
    ``NVH_ALLOW_PRIVILEGED=0`` the registry answers ``{ok: false,
    disabled: true}`` on both paths. Refusals are 200s with ``ok: false``.

    The registry enforces everything about the *call*; this layer adds the
    one thing only HTTP can see — where a confirmed privileged call came from
    (:func:`_privileged_network_refusal`) — and otherwise returns the
    registry's result unchanged.
    """
    registry = _get_wizard_tools()
    tool = registry.get(request.name)
    if tool is not None and tool.safety_class == "privileged" and request.confirmed:
        refusal = await _privileged_network_refusal(http_request)
        if refusal is not None:
            return _response_envelope({**refusal, "tool": request.name, "safety_class": tool.safety_class})
    result = await registry.execute(
        request.name,
        arguments=request.arguments,
        confirmed=request.confirmed,
        approval_token=request.approval_token,
    )
    return _response_envelope(result)


class RagIngestRequest(BaseModel):
    path: str = Field(..., min_length=1)
    collection: str | None = None
    home_dir: str | None = None


@app.post("/v1/rag/ingest", summary="Walk a folder and store embeddings for RAG")
@_resource_pause_response
async def rag_ingest_endpoint(
    request: RagIngestRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Embed every text/source file under ``path`` into the local RAG index.

    Idempotent at the file level — re-ingesting the same folder replaces
    a source's chunks rather than appending duplicates. Returns counts so
    the caller can show "indexed N files, M chunks" without a second call.
    """
    from nvh.integrations.rag import ingest_folder

    result = await ingest_folder(
        request.path,
        collection=request.collection,
        home_dir=request.home_dir,
        admission=get_engine().registry.admission,
    )
    return _response_envelope(result)


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    collection: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    home_dir: str | None = None


@app.post("/v1/rag/ask", summary="Retrieve top-k RAG chunks for a question")
@_resource_pause_response
async def rag_ask_endpoint(
    request: RagAskRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the chunks most relevant to ``question`` from the local index.

    The Wizard chat layer wraps these chunks into a prompt; bare API
    callers receive ``{ok, chunks: [{source, chunk_index, text, score}]}``
    so they can build their own grounding step.
    """
    from nvh.integrations.rag import ask

    result = await ask(
        request.question,
        collection=request.collection,
        top_k=request.top_k,
        home_dir=request.home_dir,
        admission=get_engine().registry.admission,
    )
    return _response_envelope(result)


@app.post("/v1/rag/upload-ingest", summary="Upload files and ingest them into a RAG collection")
@_resource_pause_response
async def rag_upload_ingest_endpoint(
    files: list[UploadFile] = File(...),
    collection: str | None = None,
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Save uploaded files into the rootless workspace upload area, then run
    the standard RAG ingest walker against that directory.

    Designed for the WebUI's drag-drop surface: the browser ships file bytes
    over multipart, we land them under ``$NVH_HOME/rag/uploads/<timestamp>/``
    so they survive reconnect, then point the ingest walker at the folder.
    Same path users would get from a CLI ``rag ingest <dir>`` invocation.
    """
    from datetime import UTC, datetime
    from pathlib import Path as _Path

    from nvh.integrations.rag import ingest_folder
    from nvh.integrations.workspace.storage import nvh_home

    home, _ = nvh_home(home_dir)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    upload_dir = home / "rag" / "uploads" / stamp
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for upload in files:
        # UploadFile.filename can be any browser-supplied string. Strip path
        # components hard so a malicious "../foo" never escapes upload_dir.
        # A name that appears twice in the batch gets a counter (_land_upload).
        original = upload.filename or "file"
        safe_name = _Path(original).name or "file"
        contents = await upload.read()
        saved.append(str(_land_upload(upload_dir, safe_name, contents)))

    result = await ingest_folder(
        upload_dir,
        collection=collection,
        home_dir=home_dir,
        admission=get_engine().registry.admission,
    )
    result.setdefault("uploaded_files", len(saved))
    result.setdefault("upload_dir", str(upload_dir))
    return _response_envelope(result)


@app.get("/v1/rag/collections", summary="List known RAG collections and chunk counts")
async def rag_collections_endpoint(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return ``[{name, chunks, sources}, ...]`` so the UI can render a picker."""
    from nvh.integrations.rag import list_collections

    return _response_envelope({"collections": list_collections(home_dir=home_dir)})


class RagVaultIngestRequest(BaseModel):
    home_dir: str | None = None


@app.post("/v1/rag/vault/ingest", summary="Index the nvHive Vault into the RAG store")
@_resource_pause_response
async def rag_vault_ingest_endpoint(
    request: RagVaultIngestRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Walk the Vault markdown directory and refresh the ``vault`` collection.

    Idempotent at the source-file level — running again just replaces each
    note's chunks. Useful as a periodic refresh after the user has been
    writing in Obsidian.
    """
    from nvh.integrations.rag import ingest_vault

    return _response_envelope(await ingest_vault(home_dir=request.home_dir, admission=get_engine().registry.admission))


class RagVaultAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    home_dir: str | None = None


@app.post("/v1/rag/vault/ask", summary="Ask a question grounded in the nvHive Vault")
@_resource_pause_response
async def rag_vault_ask_endpoint(
    request: RagVaultAskRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Search the Vault collection; auto-index on first use.

    Returns the same shape as ``/v1/rag/ask`` with an extra ``auto_indexed``
    flag so the UI can surface "first call took longer — we just indexed
    your vault" without a second request.
    """
    from nvh.integrations.rag import ask_vault

    return _response_envelope(
        await ask_vault(
            request.question, top_k=request.top_k, home_dir=request.home_dir,
            admission=get_engine().registry.admission,
        ),
    )


class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    top_k: int = Field(default=5, ge=1, le=20)


@app.post("/v1/web-search", summary="Web search via the active backend (DDG/SearXNG/Brave)")
async def web_search_endpoint(
    request: WebSearchRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return top-k web hits for ``query`` via the active backend.

    Backend is selected per-call by environment: ``NVH_SEARXNG_URL`` wins
    if set, otherwise ``BRAVE_API_KEY``, otherwise the DuckDuckGo HTML
    fallback. The Wizard's `web_search` tool is a thin wrapper over this
    same call so chat and direct API consumers share one implementation.
    """
    from nvh.integrations.web_search import web_search

    result = await web_search(request.query, top_k=request.top_k)
    return _response_envelope(result)


@app.get("/v1/web-search/backend", summary="Report the active web-search backend")
async def web_search_backend_endpoint(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return ``{backend}`` so the UI can show which path is live."""
    from nvh.integrations.web_search import active_backend

    return _response_envelope({"backend": active_backend()})


class ConversationPinRequest(BaseModel):
    pinned: bool = True


@app.post("/v1/conversations/{conversation_id}/pin", summary="Pin or unpin a conversation for resume")
async def conversation_pin_endpoint(
    conversation_id: str = Path(..., description="Conversation UUID"),
    request: ConversationPinRequest = None,  # type: ignore[assignment]
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Toggle the pinned flag. Pinned conversations survive list eviction and
    are surfaced in the reconnect-resume card on next session start."""
    from nvh.storage import repository as repo

    if request is None:
        request = ConversationPinRequest()
    ok = await repo.set_conversation_pinned(conversation_id, request.pinned)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return _response_envelope({"conversation_id": conversation_id, "pinned": request.pinned})


@app.get("/v1/conversations/pinned", summary="List pinned conversations (resume targets)")
async def conversations_pinned_endpoint(
    limit: int = 20,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return conversations the user pinned for cross-session resume.

    These are the "pick up where you left off" candidates the reconnect-resume
    card uses on the next session start.
    """
    from nvh.storage import repository as repo

    pinned = await repo.list_pinned_conversations(limit=limit)
    return _response_envelope({
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "provider": c.provider,
                "model": c.model,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
                "message_count": c.message_count,
            }
            for c in pinned
        ],
    })


class SnapshotExportRequest(BaseModel):
    home_dir: str | None = None


@app.post("/v1/workspace/snapshot/export", summary="Bundle the workspace into a portable tarball")
async def workspace_snapshot_export_endpoint(
    request: SnapshotExportRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Export a tarball of vault + RAG index + config + receipts.

    Secrets, API keys, and model weights are deliberately excluded so the
    tarball is small and safe to mail/share. The user pulls model weights and
    pastes keys again on the destination — the bundle is configuration, not
    a disk image.
    """
    from nvh.integrations.workspace.snapshot import export_snapshot

    result = await asyncio.to_thread(export_snapshot, home_dir=request.home_dir)
    return _response_envelope(result)


class SnapshotImportRequest(BaseModel):
    path: str = Field(..., min_length=1)
    home_dir: str | None = None
    overwrite: bool = False


class SnapshotImportFromUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000)
    home_dir: str | None = None
    overwrite: bool = False


@app.post(
    "/v1/workspace/snapshot/import-url",
    summary="Download a snapshot from a URL and restore it",
)
async def workspace_snapshot_import_url_endpoint(
    request: SnapshotImportFromUrlRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Pull a previously-exported snapshot from ``url`` and extract it.

    The file lands under ``NVH_HOME/snapshots/incoming/<stamp>-<basename>``
    so a failed extract still keeps the bytes for retry. Capped at 200 MB
    to protect persistent storage on hourly-metered desktops.
    """
    from nvh.integrations.workspace.snapshot import import_snapshot_from_url

    result = await import_snapshot_from_url(
        request.url,
        home_dir=request.home_dir,
        overwrite=request.overwrite,
    )
    return _response_envelope(result)


@app.post("/v1/workspace/snapshot/import", summary="Restore a workspace snapshot tarball")
async def workspace_snapshot_import_endpoint(
    request: SnapshotImportRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Extract a previously-exported snapshot into the current workspace.

    Refuses to overwrite existing files unless ``overwrite=True``. Returns
    counts so the UI can show "12 paths restored, 3 skipped" without a
    second roundtrip.
    """
    from nvh.integrations.workspace.snapshot import import_snapshot

    result = await asyncio.to_thread(
        import_snapshot,
        request.path,
        home_dir=request.home_dir,
        overwrite=request.overwrite,
    )
    return _response_envelope(result)


@app.get("/v1/web-search/recommendations", summary="Web-search backend upgrade recommendations")
async def web_search_recommendations_endpoint(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return UI guidance on durable backend options.

    When the active backend is the DuckDuckGo HTML fallback, this returns
    a fragility nudge with concrete env vars and links the user can follow
    to move to SearXNG or Brave. When the active backend is already stable,
    durability is "stable" and `upgrades` is empty.
    """
    from nvh.integrations.web_search import backend_recommendation

    return _response_envelope(backend_recommendation())


@app.get("/v1/setup/smoke-tests", summary="Run lightweight app smoke checks")
async def setup_smoke_tests(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Check installed apps without running destructive actions."""
    from nvh.integrations.diagnostics.smoke_tests import smoke_test_report

    return _response_envelope(smoke_test_report(home_dir=home_dir))


@app.get("/v1/setup/model-fit", summary="Recommend models by VRAM and disk fit")
async def setup_model_fit(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the simplified student model queue and fit scores."""
    from nvh.integrations.diagnostics.model_fit import model_fit_report

    return _response_envelope(model_fit_report(home_dir=home_dir))


@app.get("/v1/setup/runtime-doctor", summary="Diagnose the rootless local AI runtime")
async def setup_runtime_doctor(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return a non-mutating Ollama/runtime diagnosis for AI Wizard."""
    from nvh.integrations.installs.studio_packs import ollama_runtime_doctor

    return _response_envelope(ollama_runtime_doctor(home_dir=home_dir))


@app.get("/v1/setup/workspace-state", summary="Return canonical setup readiness state")
async def setup_workspace_state(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return one compact readiness state for the setup wizard."""
    from nvh.integrations.diagnostics.workspace_state import workspace_state

    return _response_envelope(workspace_state(home_dir=home_dir))


@app.get("/v1/setup/production-readiness", summary="Return conservative production readiness gates")
async def setup_production_readiness(
    home_dir: str | None = None,
    target_vm_validated: bool | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Aggregate rootless, storage, model, smoke, and target-VM release gates."""
    from nvh.integrations.diagnostics.production_readiness import production_readiness_report

    return _response_envelope(
        production_readiness_report(
            home_dir=home_dir,
            target_vm_validated=target_vm_validated,
        )
    )


@app.get("/v1/setup/diagnostics", summary="Return a redacted setup diagnostics report")
async def setup_diagnostics(
    request: Request,
    home_dir: str | None = None,
    include_logs: bool = True,
    log_lines: int = 80,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Package rootless setup state, recent jobs, and redacted log warnings."""
    from nvh.integrations.diagnostics.report import diagnostics_report

    # Embeds the DEEP checks (Engine init + provider pings, 10-30 s): off the loop.
    report = await asyncio.to_thread(
        diagnostics_report,
        home_dir=home_dir,
        request_id=request.headers.get("x-request-id"),
        include_logs=include_logs,
        log_lines=log_lines,
    )
    logger.info(
        "Setup diagnostics report generated",
        extra={
            "request_id": report.get("request_id") or "",
            "path": request.url.path,
        },
    )
    return _response_envelope(report)


@app.post("/v1/setup/assistant", summary="Ask the local setup helper")
async def setup_assistant(
    request: SetupAssistantRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Answer setup questions with local state, receipts, and deterministic rules."""
    from nvh.integrations.wizard.setup_agent import setup_assistant_reply

    return _response_envelope(
        setup_assistant_reply(
            request.question, home_dir=request.home_dir,
            admission=get_engine().registry.admission,
        )
    )


@app.get("/v1/setup/catalog", summary="Load the setup catalog")
async def setup_catalog(
    refresh: bool = False,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return remote/cache/bundled setup catalog data for the wizard."""
    from nvh.integrations.setup_catalog import load_setup_catalog

    return _response_envelope(load_setup_catalog(refresh=refresh))


@app.get("/v1/setup/compatibility", summary="Inspect host/app compatibility")
async def setup_compatibility(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return host facts and per-app compatibility checks for AI Wizard."""
    from nvh.integrations.diagnostics.compatibility import compatibility_report

    return _response_envelope(compatibility_report(home_dir=home_dir))


@app.get("/v1/setup/boot-preflight", summary="Return boot-time VM image preflight")
async def setup_boot_preflight(
    home_dir: str | None = None,
    recheck: bool = False,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return the persisted boot preflight, running it if needed."""
    from nvh.integrations.diagnostics.boot_preflight import (
        boot_preflight_status,
        run_boot_preflight,
    )

    if recheck:
        result = await asyncio.to_thread(run_boot_preflight, home_dir=home_dir)
        app.state.boot_preflight = result
        return _response_envelope(result)

    cached = getattr(app.state, "boot_preflight", None)
    if cached and not home_dir:
        return _response_envelope(cached)
    result = await asyncio.to_thread(boot_preflight_status, home_dir=home_dir, run_if_missing=True)
    return _response_envelope(result)


@app.post("/v1/setup/boot-preflight/recheck", summary="Run boot-time VM image preflight now")
async def setup_boot_preflight_recheck(
    home_dir: str | None = None,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Force a boot preflight refresh after the user repairs something."""
    from nvh.integrations.diagnostics.boot_preflight import run_boot_preflight

    result = await asyncio.to_thread(run_boot_preflight, home_dir=home_dir)
    app.state.boot_preflight = result
    return _response_envelope(result)


@app.get("/v1/setup/receipts", summary="List rootless install receipts")
async def setup_receipts(
    kind: str | None = None,
    status_filter: str | None = None,
    limit: int = 100,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return install receipts written under NVH_HOME."""
    from nvh.integrations.services.receipts import list_receipts, receipt_summary

    safe_limit = max(1, min(limit, 500))
    receipts = list_receipts(kind=kind, status=status_filter, limit=safe_limit)
    summary = receipt_summary()
    return _response_envelope({
        "receipts": receipts,
        "count": len(receipts),
        "summary": {key: value for key, value in summary.items() if key != "receipts"},
    })


def _receipt_or_404(receipt_id: str) -> dict[str, Any]:
    from nvh.integrations.services.receipts import load_receipt

    try:
        return load_receipt(receipt_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.get("/v1/setup/receipts/{receipt_id}", summary="Get one install receipt")
async def setup_receipt(
    receipt_id: str,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    return _response_envelope(_receipt_or_404(receipt_id))


@app.get("/v1/setup/receipts/{receipt_id}/repair-plan", summary="Preview receipt repair")
async def setup_receipt_repair_plan(
    receipt_id: str,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    from nvh.integrations.services.receipts import repair_plan

    _receipt_or_404(receipt_id)
    return _response_envelope(repair_plan(receipt_id))


@app.get("/v1/setup/receipts/{receipt_id}/uninstall-plan", summary="Preview receipt uninstall")
async def setup_receipt_uninstall_plan(
    receipt_id: str,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    from nvh.integrations.services.receipts import uninstall_plan

    _receipt_or_404(receipt_id)
    return _response_envelope(uninstall_plan(receipt_id))


# -- /v1/system/info ----------------------------------------------------------

@app.get("/v1/system/info", summary="Combined system status — GPU + providers + budget in one call")
async def system_info(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Dashboard-optimised endpoint: returns GPU info, provider counts, budget and
    cache stats in a single round-trip."""
    engine = get_engine()

    # GPU (never raises; off the loop — the nvidia-smi fallback spawns processes)
    gpu_data = await asyncio.to_thread(_serialize_gpu_data)

    # Providers — best-effort, don't crash the whole endpoint on timeouts
    providers_online = 0
    providers_total = 0
    ollama_status = "disconnected"
    try:
        enabled = engine.registry.list_enabled()
        providers_total = len(enabled)

        async def _quick_check(name: str) -> bool:
            try:
                provider = engine.registry.get(name)
                hs = await asyncio.wait_for(provider.health_check(), timeout=5.0)
                return hs.healthy
            except Exception:
                return False

        results = await asyncio.gather(*[_quick_check(n) for n in enabled])
        providers_online = sum(results)

        if engine.registry.has("ollama"):
            try:
                ollama_provider = engine.registry.get("ollama")
                hs = await asyncio.wait_for(ollama_provider.health_check(), timeout=5.0)
                ollama_status = "connected" if hs.healthy else "disconnected"
            except Exception:
                ollama_status = "disconnected"
    except Exception:
        pass

    # Budget — best-effort
    budget_data: dict[str, Any] = {}
    try:
        raw_budget = await engine.get_budget_status()
        budget_data = {
            "daily_spend": str(raw_budget["daily_spend"]),
            "daily_limit": str(raw_budget["daily_limit"]),
            "monthly_spend": str(raw_budget["monthly_spend"]),
            "monthly_limit": str(raw_budget["monthly_limit"]),
            "daily_queries": raw_budget["daily_queries"],
            "monthly_queries": raw_budget["monthly_queries"],
        }
    except Exception:
        pass

    # Cache — best-effort
    cache_data: dict[str, Any] = {}
    try:
        cache_data = engine.cache.stats
    except Exception:
        pass

    return _response_envelope({
        "version": "0.1.0",
        "gpu": gpu_data,
        "providers_online": providers_online,
        "providers_total": providers_total,
        "budget": budget_data,
        "cache": cache_data,
        "ollama_status": ollama_status,
    })


# -- /v1/query ----------------------------------------------------------------

@app.post("/v1/query", summary="Single provider query")
@_resource_pause_response
async def query(request: QueryRequest, _auth: None = Depends(require_auth)) -> Any:
    engine = get_engine()

    if request.stream:
        return StreamingResponse(
            _sse_query_stream(engine, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        if request.attachments:
            # Multimodal path stays inline for now — it pokes private engine
            # state. Tracked for migration in nvh/api/services/__init__.py.
            await engine.initialize()
            await engine._check_budget()
            config = engine.config
            temp = request.temperature if request.temperature is not None else config.defaults.temperature
            max_tok = request.max_tokens or config.defaults.max_tokens
            sys_prompt = request.system_prompt or config.defaults.system_prompt or None
            decision = engine.router.route(
                query=request.prompt,
                provider_override=request.provider,
                model_override=request.model,
            )
            if not engine.registry.has(decision.provider):
                raise ProviderError(f"Provider '{decision.provider}' not available.", provider=decision.provider)

            provider = engine.registry.get(decision.provider)
            messages: list[Message] = []
            if sys_prompt:
                messages.append(Message(role="system", content=sys_prompt))
            messages.append(Message(role="user", content=_query_user_content(request)))
            response = await provider.complete(
                messages=messages,
                model=decision.model or None,
                system_prompt=sys_prompt,
                temperature=temp,
                max_tokens=max_tok,
                prefer_vision=_request_has_image_attachments(request),
            )
            try:
                await engine._log_query(response, mode="simple")
            except Exception:
                logger.debug("Query logging failed for multimodal query", exc_info=True)
        else:
            response = await _query_service.execute(
                engine,
                prompt=request.prompt,
                provider=request.provider,
                model=request.model,
                system_prompt=request.system_prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error in /v1/query")
        detail = f"{type(exc).__name__}: {str(exc)[:500]}"
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)

    return _response_envelope(_serialize_completion(response))


# -- /v1/council --------------------------------------------------------------

@app.post("/v1/council", summary="Council mode — multi-LLM orchestration")
@_resource_pause_response
async def council_query(request: CouncilRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()

    try:
        result = await engine.run_council(
            prompt=request.prompt,
            members=request.members,
            weights=request.weights,
            strategy=request.strategy,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            synthesize=request.synthesize,
            auto_agents=request.auto_agents,
            agent_preset=request.preset,
            num_agents=request.num_agents,
        )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in /v1/council")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

    member_data = {
        label: _serialize_completion(resp)
        for label, resp in result.member_responses.items()
    }
    synthesis_data = _serialize_completion(result.synthesis) if result.synthesis else None

    data: dict[str, Any] = {
        "member_responses": member_data,
        "failed_members": result.failed_members,
        "strategy": result.strategy,
        "total_cost_usd": _decimal_to_str(result.total_cost_usd),
        # The total is a price only when every member (and the synthesis)
        # was priced; one unpriced model makes the sum a floor, and a council
        # that priced nothing (every member failed) is not a known $0.
        "cost_known": bool(member_data)
        and all(m["cost_known"] for m in member_data.values())
        and (synthesis_data is None or synthesis_data["cost_known"]),
        "total_latency_ms": result.total_latency_ms,
        "quorum_met": result.quorum_met,
        "agents_used": result.agents_used,
        "synthesis": synthesis_data,
        "members": [
            {
                "provider": m.provider,
                "model": m.model,
                "weight": m.weight,
                "persona": m.persona,
            }
            for m in result.members
        ],
    }

    return _response_envelope(data)


# -- /v1/compare --------------------------------------------------------------

@app.post("/v1/compare", summary="Compare multiple providers on the same prompt")
@_resource_pause_response
async def compare(request: CompareRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()

    try:
        results = await engine.compare(
            prompt=request.prompt,
            providers=request.providers,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in /v1/compare")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

    return _response_envelope({
        provider: _serialize_completion(resp)
        for provider, resp in results.items()
    })


# -- /v1/advisors -------------------------------------------------------------

@app.get("/v1/advisors", summary="List configured advisors with health status")
async def list_providers(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()
    enabled = engine.registry.list_enabled()

    async def _check(name: str) -> dict[str, Any]:
        try:
            provider = engine.registry.get(name)
            hs = await asyncio.wait_for(provider.health_check(), timeout=10.0)
            return {
                "name": name,
                "healthy": hs.healthy,
                "latency_ms": hs.latency_ms,
                "models_available": hs.models_available,
                "error": hs.error,
            }
        except Exception as exc:
            return {
                "name": name,
                "healthy": False,
                "latency_ms": None,
                "models_available": 0,
                "error": str(exc),
            }

    checks = await asyncio.gather(*[_check(n) for n in enabled])
    return _response_envelope({"providers": list(checks)})


@app.get("/v1/advisors/{name}/health", summary="Health check for a specific advisor")
async def provider_health(
    name: str = Path(..., description="Advisor name, e.g. 'openai'"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    engine = get_engine()

    if not engine.registry.has(name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Advisor '{name}' is not configured or enabled.",
        )

    try:
        provider = engine.registry.get(name)
        hs = await asyncio.wait_for(provider.health_check(), timeout=10.0)
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Health check for '{name}' timed out.",
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))

    return _response_envelope({
        "name": hs.provider,
        "healthy": hs.healthy,
        "latency_ms": hs.latency_ms,
        "models_available": hs.models_available,
        "error": hs.error,
    })


# -- /v1/models ---------------------------------------------------------------

# TTL cache of live model ids per provider. The shipped catalog
# (capabilities.yaml) drifts from what a provider serves today (Groq
# deprecated gemma2-9b-it while it still sat in the catalog), so the
# catalog is intersected against the provider's live ``GET /models`` list.
# Cached because hitting every provider on every dropdown open is both slow
# and rude: ``LIVE_MODELS_TTL`` (5 min) after a fetch, the shorter
# ``LIVE_MODELS_NEGATIVE_TTL`` (30 s) after a failure so a provider that
# comes back is seen quickly. The cached value is ``live_model_keys`` of the
# live ids (ids plus their tails), or ``None`` for "unknown".
_LIVE_MODELS_CACHE: dict[str, tuple[float, frozenset[str] | None]] = {}
_LIVE_MODELS_TTL = LIVE_MODELS_TTL


def _remember_unknown_live_models(provider_name: str, now: float) -> None:
    """Negative-cache a provider whose live list could not be read."""
    _LIVE_MODELS_CACHE[provider_name] = (now - _LIVE_MODELS_TTL + LIVE_MODELS_NEGATIVE_TTL, None)


async def _get_live_model_ids(engine, provider_name: str) -> frozenset[str] | None:
    """The live model keys for a provider (see ``live_model_keys``), or ``None`` when unknown.

    The probe itself is ``live_model_ids_for`` (shared with the DEEP
    ``default_models_served`` check); ``None`` means the live list could not
    be determined: no adapter, no probe URL or key, a timeout, an error, an
    empty body, or admission pausing the call (``ResourcePaused``, a
    ``BaseException``). Callers treat it as "do not filter this provider's
    catalog rows", so a transient failure never hides models, and a ``None``
    is remembered for ``LIVE_MODELS_NEGATIVE_TTL`` only.
    """
    now = time.monotonic()
    cached = _LIVE_MODELS_CACHE.get(provider_name)
    if cached is not None and (now - cached[0]) < _LIVE_MODELS_TTL:
        return cached[1]

    try:
        provider = engine.registry.get(provider_name)
    except Exception:
        return None

    ids = await live_model_ids_for(provider, timeout=MODELS_PROBE_TIMEOUT)
    if ids is None:
        _remember_unknown_live_models(provider_name, now)
        return None
    keys = live_model_keys(ids)
    _LIVE_MODELS_CACHE[provider_name] = (now, keys)
    return keys


def _configured_default_model(engine, provider_name: str) -> str | None:
    """The default model the config (else the spec) names for a configured provider; ``None`` when neither does."""
    providers = getattr(getattr(engine, "config", None), "providers", None) or {}
    pconfig = providers.get(provider_name)
    if pconfig is None:
        return None
    return configured_default_model(provider_name, pconfig)


@app.get("/v1/models", summary="List available models from the capability catalog")
async def list_models(provider: str | None = None, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    """The catalog's active rows, intersected against each provider's live model list.

    Retired rows (``status: retired``) are hidden. Providers whose live list
    is unknown pass through unfiltered. ``warnings`` names every configured
    default model its provider's live list does not carry.
    """
    engine = get_engine()
    models = [m for m in engine.registry.list_models(provider=provider) if m.status != "retired"]

    # Group catalog entries by provider, then fetch live model ids for each
    # provider in parallel (cached). Only models the provider still serves
    # stay; providers whose live list could not be read pass through
    # unfiltered so a transient error never blanks the dropdown.
    catalog_providers: set[str] = {m.provider for m in models}
    live_sets: dict[str, frozenset[str] | None] = {}
    if catalog_providers:
        results = await asyncio.gather(
            *[_get_live_model_ids(engine, p) for p in catalog_providers],
            return_exceptions=True,
        )
        for p, r in zip(catalog_providers, results):
            live_sets[p] = r if isinstance(r, frozenset) else None

    def _is_available(m) -> bool:
        live = live_sets.get(m.provider)
        if live is None:
            return True  # unknown: keep it
        return model_served(m.model_id, live)

    filtered = [m for m in models if _is_available(m)]

    warnings: list[str] = []
    for p in sorted(catalog_providers):
        live = live_sets.get(p)
        default = _configured_default_model(engine, p)
        if live is not None and default and not model_served(default, live):
            warnings.append(f"default model {default} not served by provider {p}")

    model_data = [
        {
            "model_id": m.model_id,
            "provider": m.provider,
            "display_name": m.display_name,
            "context_window": m.context_window,
            "max_output_tokens": m.max_output_tokens,
            "supports_streaming": m.supports_streaming,
            "supports_tools": m.supports_tools,
            "supports_function_calling": m.supports_function_calling,
            "supports_vision": m.supports_vision,
            "supports_json_mode": m.supports_json_mode,
            "input_cost_per_1m_tokens": _decimal_to_str(m.input_cost_per_1m_tokens),
            "output_cost_per_1m_tokens": _decimal_to_str(m.output_cost_per_1m_tokens),
            "cost_known": m.cost_known,
            "deprecation_date": m.deprecation_date,
            "typical_latency_ms": m.typical_latency_ms,
            "capability_scores": m.capability_scores,
            "status": m.status,
            "successor": m.successor,
        }
        for m in filtered
    ]

    return _response_envelope({"models": model_data, "count": len(model_data), "warnings": warnings})


# -- /v1/budget/status --------------------------------------------------------

def _pairs_cost_known(pairs: list[tuple[str, str]]) -> bool:
    """Whether every ``(model, provider)`` pair has a price the catalog vouches for.

    Per pair it is :func:`_catalog_cost_known` with no ``cost_usd`` — the
    catalog row, a ``zero_cost`` provider's $0 or LiteLLM's own table, never
    "the sum is non-zero" (a pair's share of the sum is not known here). No
    pairs — nothing was called — reads as known: a $0 nobody spent is a price.
    """
    return all(_catalog_cost_known(model, provider, None, metered=True) for model, provider in pairs)


def _pairs_local_only(pairs: list[tuple[str, str]]) -> bool:
    """Whether every pair's provider is local by the catalog's own verdict.

    ``PROVIDER_FACTS[provider].is_local`` (Ollama, Triton), never "the spend is
    zero": an unpriced cloud model logs ``cost_usd`` 0 too (``QueryLog`` has no
    ``cost_known`` column), so a zero-sum rule would say "local only" while
    cloud calls happened. Vacuously true with no pairs — no cloud call happened.
    """
    for _model, provider in pairs:
        spec = PROVIDER_FACTS.get(provider)
        if spec is None or not spec.is_local:
            return False
    return True


def _start_of_utc_day() -> datetime:
    """The cut ``repository.get_spend("daily")`` uses, so ``daily_cost_known`` judges the same rows."""
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


async def _spend_by_provider_since(since: datetime) -> dict[str, Decimal]:
    """Successful-row spend per provider at or after ``since`` (the session block's breakdown).

    The ``since``-cut sibling of ``repository.get_spend_by_provider(period)``;
    same ``status == "success"`` rule as ``get_spend_since``.
    """
    from sqlalchemy import func as _fn
    from sqlalchemy import select as _sel

    from nvh.storage.models import QueryLog
    from nvh.storage.repository import get_session

    start = since if since.tzinfo is not None else since.replace(tzinfo=UTC)
    async with get_session() as session:
        rows = (await session.execute(
            _sel(QueryLog.provider, _fn.coalesce(_fn.sum(QueryLog.cost_usd), 0))
            .where(QueryLog.created_at >= start, QueryLog.status == "success")
            .group_by(QueryLog.provider)
        )).all()
    return {str(row[0] or ""): Decimal(str(row[1])) for row in rows}


async def _pairs_counted_since(since: datetime) -> int:
    """How many request/response pairs the window covers: ``COUNT(QueryLog.id)`` at or after ``since``.

    Every row, whatever its ``status`` (a failed local call is a pair too), so
    an idle tab reads 0 while a tab whose only call failed reads 1.
    """
    from sqlalchemy import func as _fn
    from sqlalchemy import select as _sel

    from nvh.storage.models import QueryLog
    from nvh.storage.repository import get_session

    start = since if since.tzinfo is not None else since.replace(tzinfo=UTC)
    async with get_session() as session:
        count = (await session.execute(
            _sel(_fn.count(QueryLog.id)).where(QueryLog.created_at >= start)
        )).scalar_one()
    return int(count or 0)


#: The smallest ``since`` accepted as epoch milliseconds: 10^12 ms is 2001-09-09T01:46:40Z. Anything
#: below it is almost surely epoch *seconds* (1.7 × 10^9 today) and would read as a 1970 instant.
_SINCE_FLOOR_MS = 10**12


async def _session_spend(since_ms: int) -> dict[str, Any]:
    """The ``session`` block of ``GET /v1/budget/status?since=``: the ledger since one instant.

    Machine-wide — CLI, WebUI, proxy clients and scheduled runs all land in the
    one ledger — so a client must not present it as "what this tab sent".
    ``cost_known`` and ``local_only`` are catalog verdicts over every
    ``(model, provider)`` pair that answered since ``since`` (any status: a
    cloud call that failed still happened); ``spend_usd`` sums successful rows.
    ``pairs`` counts every ``QueryLog`` row in the window (any status) and
    ``cost_known`` is ``None`` when it is 0.
    """
    from nvh.storage import repository as repo

    if since_ms < _SINCE_FLOOR_MS:
        # Epoch seconds (the common slip) land in 1970; a tab cannot have been
        # open since before the ledger could exist, so refuse rather than sum
        # the whole ledger as one "session".
        raise HTTPException(
            status_code=422,
            detail="since must be epoch milliseconds (a value this small reads as seconds)",
        )
    try:
        since = datetime.fromtimestamp(since_ms / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="since must be epoch milliseconds") from exc
    try:
        spend = await repo.get_spend_since(since)
        pairs = await repo.distinct_models_since(since)
        by_provider = await _spend_by_provider_since(since)
        pair_count = await _pairs_counted_since(since)
    except Exception as exc:
        logger.warning("Session spend unavailable; returning local fallback: %s", exc)
        return {
            "since": since_ms,
            "spend_usd": "0",
            "cost_known": False,
            "local_only": False,
            "by_provider": {},
            "pairs": 0,
            "unavailable": True,
        }
    return {
        "since": since_ms,
        "spend_usd": str(spend),
        # ``null`` when nothing was counted: a $0 nobody spent is unknown, not priced.
        "cost_known": _pairs_cost_known(pairs) if pair_count > 0 else None,
        "local_only": _pairs_local_only(pairs),
        "by_provider": {name: str(value) for name, value in by_provider.items()},
        "pairs": pair_count,
        "unavailable": False,
    }


def _platform_block() -> dict[str, Any] | None:
    """The platform facts the session pill reads, from the warmed cache (never a host probe
    on the request path — ``detect_platform_facts`` builds from local signals when cold);
    ``None`` only if detection itself failed."""
    try:
        from nvh.utils.platform_facts import detect_platform_facts

        facts = detect_platform_facts()
    except Exception as exc:
        logger.debug("platform facts unavailable for /v1/budget/status: %s", exc)
        return None
    return {
        "device_class": facts.device_class,
        "device_label": facts.device_label,
        "is_cloud": bool(facts.is_cloud),
        "cloud_provider": facts.cloud_provider,
        "is_owned": bool(facts.is_owned),
    }


@app.get("/v1/budget/status", summary="Current budget usage and limits")
async def budget_status(
    since: int | None = Query(
        None,
        ge=0,
        description="Epoch milliseconds; adds the `session` block (spend, cost verdict and provider mix since that instant)",
    ),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Daily and monthly spend against the limits, plus what the session cost pill reads (0.46 §7).

    - ``hourly_rate_usd``: ``budget.hourly_rate_usd`` as a string, ``null`` when
      unset — the owner's figure, never guessed (``nvh config set
      budget.hourly_rate_usd 2.10``).
    - ``daily_cost_known``: the catalog's verdict on every ``(model, provider)``
      pair that answered today (the same UTC-day cut as ``daily_spend``).
    - ``session`` (only with ``since``): ``{since, spend_usd, cost_known,
      local_only, by_provider, pairs, unavailable}`` — see :func:`_session_spend`;
      ``null`` without ``since``.
    - ``platform``: ``{device_class, device_label, is_cloud, cloud_provider,
      is_owned}`` from the warmed platform facts — cheap, unlike
      ``/v1/wizard/context``, which runs the full snapshot probe and must not be
      polled by a pill on every page.
    """
    from nvh.storage import repository as repo

    engine = get_engine()
    try:
        await engine.initialize()
        data = await engine.get_budget_status()
    except Exception as exc:
        logger.exception("Error fetching budget status; returning local fallback")
        data = {
            "daily_spend": Decimal("0"),
            "daily_limit": getattr(engine.config.budget, "daily_limit_usd", Decimal("0")),
            "monthly_spend": Decimal("0"),
            "monthly_limit": getattr(engine.config.budget, "monthly_limit_usd", Decimal("0")),
            "daily_queries": 0,
            "monthly_queries": 0,
            "by_provider": {},
            "unavailable": True,
            "error": str(exc)[:200],
        }

    rate = getattr(getattr(engine.config, "budget", None), "hourly_rate_usd", None)
    try:
        daily_cost_known = _pairs_cost_known(await repo.distinct_models_since(_start_of_utc_day()))
    except Exception as exc:
        logger.debug("daily cost verdict unavailable: %s", exc)
        daily_cost_known = False

    # Serialize Decimal values
    serialized = {
        "daily_spend": str(data.get("daily_spend", "0")),
        "daily_limit": str(data.get("daily_limit", "0")),
        "monthly_spend": str(data.get("monthly_spend", "0")),
        "monthly_limit": str(data.get("monthly_limit", "0")),
        "daily_queries": data.get("daily_queries", 0),
        "monthly_queries": data.get("monthly_queries", 0),
        "by_provider": {k: str(v) for k, v in (data.get("by_provider") or {}).items()},
        "unavailable": bool(data.get("unavailable", False)),
        "hourly_rate_usd": str(rate) if rate is not None else None,
        "daily_cost_known": daily_cost_known,
        "session": await _session_spend(since) if since is not None else None,
        "platform": _platform_block(),
    }
    return _response_envelope(serialized)


# -- /v1/cache/stats & /v1/cache ----------------------------------------------

@app.get("/v1/cache/stats", summary="In-memory response cache statistics")
async def cache_stats(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()
    try:
        await engine.initialize()
    except Exception:
        logger.debug("Cache stats served before full engine initialization", exc_info=True)
    return _response_envelope(engine.cache.stats)


@app.delete("/v1/cache", summary="Clear the response cache")
async def clear_cache(provider: str | None = None, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()
    cleared = await engine.cache.clear(provider=provider)
    return _response_envelope({"cleared": cleared, "provider": provider})


# -- /v1/analytics ------------------------------------------------------------

@app.get("/v1/analytics", summary="Usage analytics — query counts, cost breakdown, latency, savings")
async def analytics(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    from nvh.storage import repository as repo
    try:
        data = await repo.get_analytics()
    except Exception:
        logger.exception("Error fetching analytics")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")
    return _response_envelope(data)


# -- /v1/smart — auto-detect intent and route appropriately -------------------

# What ``/v1/smart`` runs unasked: tools that only look, and only at what the
# caller could already see. Every other tool a detected action or the route's
# agent loop reaches answers its confirmation card instead of running, because
# nobody can be asked over HTTP. That covers the confirm-class tools and the
# ones that are ``auto`` for a person at a terminal but act for whoever sent
# the request: ``open`` and ``open_terminal`` (start a program, run a
# command), ``notify`` (a desktop pop-up), the clipboard pair, ``get_env``
# (the environment holds keys), ``http_request`` and ``web_fetch`` (reach
# loopback and metadata services for the caller, and send out what they are
# told to), ``search_files`` and ``list_files`` (their pattern is not held to
# the workspace, so they read what ``read_file``'s guard refuses),
# ``analyze_image`` and ``read_text_from_image`` (send any readable file to a
# vision model, a cloud one when a key exists), the screenshots and
# ``browser_navigate``. An allow-list, so a tool added later asks first until
# someone decides it only looks. ``read_file`` stays: its guard keeps it
# inside the working directory and away from key files. ``find_files`` and
# ``disk_usage`` stay with their place held to the home folder
# (:data:`_SMART_HOME_ONLY`).
_SMART_RUNS_UNASKED = frozenset({
    "disk_usage", "docker_ps", "find_files", "list_processes", "pip_list", "process_list",
    "read_file", "system_info", "web_search",
})


# The two look-only tools that take a place to look, and the argument that
# names it. Over ``/v1/smart`` they look under the home folder and nowhere
# else: ``~`` is the only value a detected action sends, and in the route's
# agent loop the caller's prompt chose the argument, so it listed any folder
# on the machine and, on Windows, a UNC path made the server sign in to a
# host the caller named.
_SMART_HOME_ONLY = {"find_files": "directory", "disk_usage": "path"}


def _held_to_home(tool: Any, argument: str) -> Any:
    """``tool`` with ``argument`` held to ``~``; any other place is refused, not looked at.

    The value is compared as text and never resolved: resolving a UNC path
    is itself the network call this refuses.
    """
    import dataclasses
    import functools

    handler = tool.handler

    @functools.wraps(handler)
    async def held(**kwargs: Any) -> Any:
        place = kwargs.get(argument)
        if place is not None and str(place).strip() not in ("", "~"):
            return (
                f"Refused: over /v1/smart {tool.name} looks under the home folder (~) only. "
                "Ask in the Wizard chat to look somewhere else."
            )
        return await handler(**{**kwargs, argument: "~"})

    return dataclasses.replace(tool, handler=held)


def _smart_registry(engine: Any) -> Any:
    """The tool registry behind ``/v1/smart``, for its action branch and its agent loop.

    ``enforce_confirmation`` makes ``execute`` hand back the card for anything
    that is not ``auto``; here every ``auto`` tool outside
    :data:`_SMART_RUNS_UNASKED` is re-registered as ``confirm``, so the card
    (and, in the agent loop, ``Tool requires approval``) is the answer for it.
    """
    import dataclasses

    from nvh.core.tools import ToolRegistry

    tools = ToolRegistry(admission=engine.registry.admission, enforce_confirmation=True)
    for tool in tools.list_tools():
        if tool.safety_class == "auto" and tool.name not in _SMART_RUNS_UNASKED:
            tools._tools[tool.name] = dataclasses.replace(tool, safety_class="confirm")
        elif tool.name in _SMART_HOME_ONLY and tool.handler_style == "kwargs":
            tools._tools[tool.name] = _held_to_home(tool, _SMART_HOME_ONLY[tool.name])
        elif tool.name in _SMART_HOME_ONLY:
            # A handler this wrapper cannot hold asks first instead.
            tools._tools[tool.name] = dataclasses.replace(tool, safety_class="confirm")
    return tools


@app.post("/v1/smart", summary="Smart query — auto-detects actions, tasks, and questions")
@_resource_pause_response
async def smart_query(request: QueryRequest, _auth: None = Depends(require_auth)) -> Any:
    """Smart endpoint: detects if the prompt is an action, a multi-step task,
    or a question, and routes accordingly.

    - Actions (show processes, disk usage, etc.) → execute immediately via
      tools, when the tool only looks (:data:`_SMART_RUNS_UNASKED`). An
      action that changes the machine or acts on it for the caller (open a
      program, a notification, the clipboard)
      (delete, kill, install, move, download — any ``confirm`` or
      ``privileged`` tool) is never run from here: this route cannot ask, so
      it answers the registry's confirmation card (``needs_confirmation``,
      ``tool``, ``arguments``, ``summary``) with ``success: false``, as the
      agent loop below answers ``Tool requires approval``.
    - Tasks (setup X, take screenshot, etc.) → run agent loop
    - Questions → standard LLM query
    """
    engine = get_engine()
    prompt = request.prompt

    # 1. Check for system actions
    from nvh.core.action_detector import detect_action
    action = detect_action(prompt)
    if action:
        try:
            # Nobody can be asked here, so anything that is not a look-only
            # tool comes back as its card instead of running (_smart_registry).
            tools = _smart_registry(engine)
            result = await tools.execute(action.tool_name, action.arguments)
            if result.get("needs_confirmation"):
                return _response_envelope({
                    **result,
                    "type": "action",
                    "action": action.tool_name,
                    "output": (
                        f"Tool requires approval: {action.tool_name}. Nothing was run: /v1/smart "
                        "cannot ask first. Run it from the nvh terminal, which asks before it acts."
                    ),
                    "success": False,
                })
            return _response_envelope({
                "type": "action",
                "action": action.tool_name,
                "output": result.output if result.success else result.error,
                "success": result.success,
            })
        except Exception as exc:
            return _response_envelope({
                "type": "action",
                "action": action.tool_name,
                "output": str(exc),
                "success": False,
            })

    # 2. Check for task-like inputs → agent loop
    from nvh.cli.repl import _is_task_input
    if _is_task_input(prompt):
        try:
            from nvh.core.agent_loop import run_agent_loop
            # The same registry as the action branch: without it the loop's
            # default registry let the model start programs, pop
            # notifications and read the environment unasked.
            result = await run_agent_loop(
                task=prompt,
                engine=engine,
                tools=_smart_registry(engine),
                max_iterations=15,
            )
            return _response_envelope({
                "type": "agent",
                "task": prompt,
                "output": result.final_response,
                "completed": result.completed,
                "steps": result.total_iterations,
                "tool_calls": result.total_tool_calls,
                "total_cost_usd": _decimal_to_str(result.total_cost_usd),
                "cost_known": _agent_cost_known(result),
            })
        except Exception as exc:
            return _response_envelope({
                "type": "agent",
                "task": prompt,
                "output": str(exc),
                "completed": False,
            })

    # 3. Regular question → LLM query
    try:
        response = await engine.query(
            prompt=prompt,
            provider=request.provider,
            model=request.model,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    result = _serialize_completion(response)
    result["type"] = "query"
    return _response_envelope(result)


# -- /v1/agents ---------------------------------------------------------------

@app.get("/v1/agents/presets", summary="List available agent presets and their roles")
async def agent_presets(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    return _response_envelope({"presets": list_presets()})


@app.post("/v1/agents/analyze", summary="Preview which agents would be generated for a query")
async def agents_analyze(request: AgentAnalyzeRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    try:
        if request.preset:
            personas = get_preset_agents(request.preset, request.prompt)
        else:
            personas = generate_agents(request.prompt, num_agents=request.num_agents)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    agent_data = [
        {
            "role": p.role,
            "expertise": p.expertise,
            "perspective": p.perspective,
            "system_prompt": p.system_prompt,
            "weight_boost": p.weight_boost,
        }
        for p in personas
    ]

    return _response_envelope({
        "agents": agent_data,
        "count": len(agent_data),
        "prompt_preview": request.prompt[:200] + ("..." if len(request.prompt) > 200 else ""),
    })


# -- /v1/ws/query -------------------------------------------------------------

@app.websocket("/v1/ws/query")
async def ws_query(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time single-provider streaming.

    Client sends one JSON message:
      {"type": "query_request", "prompt": "...", "provider": "...", ...}

    Server streams:
      {"type": "chunk", "delta": "...", "accumulated": "..."}
      {"type": "complete", "content": "...", "provider": "...", ...}
      {"type": "error", "error": "..."}
    """
    if not await _authenticate_websocket(websocket):
        return
    await websocket.accept()
    engine = get_engine()

    try:
        raw = await websocket.receive_json()
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.send_json({"type": "error", "error": "Invalid message format"})
        await websocket.close()
        return

    if raw.get("type") != "query_request":
        await websocket.send_json({"type": "error", "error": "Expected type 'query_request'"})
        await websocket.close()
        return

    from nvh.providers.base import Message, StreamChunk

    prompt = raw.get("prompt", "")
    provider_name = _normalize_optional_selection(raw.get("provider"))
    model_name = _normalize_optional_selection(raw.get("model"))
    sys_prompt = raw.get("system_prompt") or engine.config.defaults.system_prompt or None
    temperature = raw.get("temperature") or engine.config.defaults.temperature
    max_tokens = raw.get("max_tokens") or engine.config.defaults.max_tokens

    try:
        await engine.initialize()
        await engine._check_budget()
    except BudgetExceededError as exc:
        await websocket.send_json({"type": "error", "error": str(exc)})
        await websocket.close()
        return
    except ResourcePaused as exc:
        await websocket.send_json({"type": "error", **exc.as_dict()})
        await websocket.close()
        return
    except Exception as exc:
        logger.exception("WebSocket query preflight failed")
        await websocket.send_json({
            "type": "error",
            "error": f"Local query preflight failed: {type(exc).__name__}: {exc}",
        })
        await websocket.close()
        return

    try:
        decision = engine.router.route(
            query=prompt,
            provider_override=provider_name,
            model_override=model_name,
        )
    except Exception as exc:
        logger.exception("WebSocket query routing failed")
        await websocket.send_json({
            "type": "error",
            "error": f"Could not choose an AI advisor: {type(exc).__name__}: {exc}",
        })
        await websocket.close()
        return

    if not engine.registry.has(decision.provider):
        await websocket.send_json({"type": "error", "error": f"Provider '{decision.provider}' not available."})
        await websocket.close()
        return

    provider = engine.registry.get(decision.provider)
    messages: list[Message] = []
    if sys_prompt:
        messages.append(Message(role="system", content=sys_prompt))
    messages.append(Message(role="user", content=prompt))

    accumulated = ""
    last_chunk: StreamChunk | None = None
    stream_succeeded = False

    try:
        stream_result = provider.stream(
            messages=messages,
            model=decision.model or None,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=sys_prompt,
        )
        if inspect.isawaitable(stream_result):
            stream_result = await stream_result
        async for chunk in stream_result:
            last_chunk = chunk
            if chunk.delta:
                accumulated += chunk.delta
                await websocket.send_json({
                    "type": "chunk",
                    "delta": chunk.delta,
                    "accumulated": accumulated,
                })
            if chunk.is_final:
                break

        stream_succeeded = True
        complete_payload: dict[str, Any] = {
            "type": "complete",
            "content": accumulated,
            "provider": decision.provider,
            "model": decision.model,
        }
        if last_chunk:
            if last_chunk.usage:
                complete_payload["usage"] = last_chunk.usage.model_dump()
            if last_chunk.cost_usd is not None:
                complete_payload["cost_usd"] = _decimal_to_str(last_chunk.cost_usd)
                complete_payload["cost_known"] = _catalog_cost_known(
                    last_chunk.model or decision.model, decision.provider, last_chunk.cost_usd,
                    metered=_metered(last_chunk.usage), routed_model=decision.model,
                )
            if last_chunk.finish_reason:
                complete_payload["finish_reason"] = last_chunk.finish_reason.value

        await websocket.send_json(complete_payload)

        # Observability: tell the rate manager about the success so
        # circuit breakers track WS traffic, and log the query into
        # the analytics DB so it shows up in /v1/analytics and
        # /v1/budget/status. Without this the WebSocket path was a
        # blind spot in every dashboard.
        try:
            engine.rate_manager.record_success(decision.provider)
        except Exception as exc:
            logger.debug("rate_manager.record_success failed: %s", exc)

        if last_chunk:
            from nvh.providers.base import CompletionResponse, FinishReason, Usage
            resp = CompletionResponse(
                content=accumulated,
                model=last_chunk.model or decision.model,
                provider=decision.provider,
                usage=last_chunk.usage if last_chunk.usage else Usage(),
                cost_usd=last_chunk.cost_usd if last_chunk.cost_usd is not None else Decimal("0"),
                latency_ms=0,
                finish_reason=last_chunk.finish_reason or FinishReason.STOP,
            )
            try:
                await engine._log_query(resp, mode="simple")
            except Exception as exc:
                logger.debug("engine._log_query failed for ws_query: %s", exc)

    except WebSocketDisconnect:
        # Client hung up mid-stream. Still record the failure so the
        # rate manager sees it — a disconnect mid-stream is almost
        # always caused by provider stall, not a clean client exit.
        try:
            engine.rate_manager.record_failure(
                decision.provider,
                Exception("client disconnected mid-stream"),
            )
        except Exception as exc:
            logger.debug("rate_manager.record_failure failed: %s", exc)
        return
    except ResourcePaused as exc:
        await websocket.send_json({"type": "error", **exc.as_dict()})
    except Exception as exc:
        logger.exception("Unexpected error in /v1/ws/query")
        try:
            engine.rate_manager.record_failure(decision.provider, exc)
        except Exception as rec_exc:
            logger.debug("rate_manager.record_failure failed: %s", rec_exc)
        try:
            await websocket.send_json({
                "type": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            })
        except Exception as send_exc:
            logger.debug("error-send failed in ws_query: %s", send_exc)
    finally:
        if not stream_succeeded:
            logger.info(
                "ws_query terminated without success (provider=%s)",
                decision.provider,
            )
        try:
            await websocket.close()
        except Exception as exc:
            logger.debug("websocket.close failed in ws_query: %s", exc)


# -- /v1/ws/council -----------------------------------------------------------

@app.websocket("/v1/ws/council")
async def ws_council(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time council streaming.

    Client sends one JSON message:
      {
        "type": "council_request",
        "prompt": "...",
        "auto_agents": true,
        "preset": null,
        "strategy": "weighted_consensus",
        "members": null,
        "weights": null,
        "temperature": 1.0,
        "max_tokens": 4096,
        "system_prompt": null,
        "synthesize": true,
        "num_agents": null
      }

    Server streams a sequence of typed events (see CouncilOrchestrator.run_council_streaming).
    """
    if not await _authenticate_websocket(websocket):
        return
    await websocket.accept()
    engine = get_engine()

    try:
        raw = await websocket.receive_json()
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.send_json({"type": "error", "error": "Invalid message format"})
        await websocket.close()
        return

    if not isinstance(raw, dict) or raw.get("type") != "council_request":
        await websocket.send_json({"type": "error", "error": "Expected type 'council_request'"})
        await websocket.close()
        return

    prompt = raw.get("prompt", "")
    auto_agents = bool(raw.get("auto_agents", False))
    preset = raw.get("preset") or None
    strategy = raw.get("strategy") or None
    members_override = raw.get("members") or None
    weights_override = raw.get("weights") or None
    system_prompt = raw.get("system_prompt") or engine.config.defaults.system_prompt or None
    synthesize = bool(raw.get("synthesize", True))
    try:
        temperature = float(raw.get("temperature") or engine.config.defaults.temperature)
        max_tokens = int(raw.get("max_tokens") or engine.config.defaults.max_tokens)
        num_agents = min(max(int(raw["num_agents"]), 1), 10) if raw.get("num_agents") else None
    except (TypeError, ValueError) as exc:
        # A malformed number is the client's mistake: tell it, don't 1011.
        await websocket.send_json({"type": "error", "error": f"Invalid council_request: {exc}"})
        await websocket.close()
        return

    try:
        await engine._check_budget()
    except BudgetExceededError as exc:
        await websocket.send_json({"type": "error", "error": str(exc)})
        await websocket.close()
        return

    async def _send(event: dict) -> None:
        """Send a single event over the WebSocket."""
        try:
            await websocket.send_json(event)
        except WebSocketDisconnect:
            pass  # client disconnected, expected
        except Exception:
            logger.debug("WebSocket send failed for event type=%s", event.get("type"))

    try:
        council_result = await engine.council.run_council_streaming(
            query=prompt,
            on_event=_send,
            members_override=members_override,
            weights_override=weights_override,
            strategy=strategy,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            synthesize=synthesize,
            auto_agents=auto_agents,
            agent_preset=preset,
            num_agents=num_agents,
            budget_check=engine._check_budget,
        )

        # Observability: log every member response and the synthesis
        # into the analytics DB so WS councils show up in
        # /v1/analytics, /v1/budget/status, and conversation history.
        # Before this, council sessions run via WebSocket were
        # invisible to every dashboard — the HTTP council path logged,
        # but the WS path was a total blind spot.
        if council_result is not None:
            for resp in [*council_result.member_responses.values(),
                         *getattr(council_result, "auxiliary_responses", [])]:
                try:
                    await engine._log_query(resp, mode="council")
                except Exception as log_exc:
                    logger.debug("engine._log_query (council member) failed: %s", log_exc)
            if council_result.synthesis is not None:
                try:
                    await engine._log_query(council_result.synthesis, mode="council")
                except Exception as log_exc:
                    logger.debug("engine._log_query (council synthesis) failed: %s", log_exc)

    except ValueError as exc:
        await _send({"type": "error", "error": str(exc)})
    except BudgetExceededError as exc:
        await _send({"type": "error", "error": str(exc)})
    except WebSocketDisconnect:
        return
    except ResourcePaused as exc:
        await _send({"type": "error", **exc.as_dict()})
    except Exception:
        logger.exception("Unexpected error in /v1/ws/council")
        await _send({"type": "error", "error": "Internal server error"})
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# -- /v1/webhooks -------------------------------------------------------------

@app.get("/v1/webhooks", summary="List configured webhooks (secrets masked)")
async def list_webhooks(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    engine = get_engine()
    return _response_envelope({"webhooks": engine.webhooks.list_hooks()})


class WebhookTestRequest(BaseModel):
    url: str
    secret: str = ""


@app.post("/v1/webhooks/test", summary="Send a test event to a webhook URL")
async def test_webhook(request: WebhookTestRequest, _auth: None = Depends(require_auth)) -> dict[str, Any]:
    from nvh.core.webhooks import WebhookConfig, WebhookEvent, WebhookManager

    try:
        _validate_webhook_url(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    manager = WebhookManager()
    manager.register(WebhookConfig(
        url=request.url,
        events=[],  # empty = receive all
        secret=request.secret,
    ))

    try:
        payload_data = {"message": "This is a test webhook from Hive.", "url": request.url}
        await manager.emit(WebhookEvent.QUERY_COMPLETE, payload_data)
        # Drain immediately without starting background worker
        hook = manager._hooks[0]
        import time

        from nvh.core.webhooks import WebhookPayload
        wh_payload = WebhookPayload(event=WebhookEvent.QUERY_COMPLETE, timestamp=time.time(), data=payload_data)
        success = await manager._dispatch(hook, wh_payload)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))

    if not success:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Webhook delivery to '{request.url}' failed after retries.",
        )
    return _response_envelope({"delivered": True, "url": request.url})


# -- /v1/auth -----------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8)
    email: str | None = None


class LoginRequest(BaseModel):
    username: str
    password: str


class CreateTokenRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    scopes: str = "query,council,compare"


_OPEN_MODE_REGISTRATION_REFUSAL = (
    "Registration is refused: this API runs in open mode (no HIVE_API_KEY), where an account can "
    "only be created from the machine nvHive runs on, with the API bound to 127.0.0.1. Register "
    "from that machine at http://127.0.0.1 or http://localhost, or set HIVE_API_KEY and send it "
    "with this request."
)


@app.post("/v1/auth/register", summary="Register a new user (first user becomes admin)", status_code=status.HTTP_201_CREATED)
async def auth_register(
    request: RegisterRequest,
    req: Request,
    caller: Any = Depends(require_auth),
) -> dict[str, Any]:
    """Create a new user. The very first user automatically receives the admin role.

    Creating an account is an administrative act: ``require_auth`` admits a
    user's token before it looks at ``HIVE_API_KEY``, so whoever may register
    may use the API.

    - Keyed API: the caller presents the key or an admin's token
      (``require_auth`` answers 401 otherwise); another user's token is a 403.
    - Open mode: nothing authenticates the caller, so the request must come
      from this machine — a loopback peer that also passes the checks a
      confirmed privileged call does (:func:`_privileged_network_refusal`:
      loopback bind, loopback or CORS-trusted ``Host``, allowed ``Origin``) —
      or carry an admin's token. Otherwise 403, naming the fix.

    ``POST /v1/auth/login`` stays open: the password is its credential.
    """
    from nvh.auth.auth import create_user, get_user_count

    _check_auth_rate_limit(req.client.host if req.client else "unknown")

    if caller is not None:
        # ``require_auth`` resolved a per-user token.
        if getattr(caller, "role", None) != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only an admin can register users: use an admin's token, or the API key if the server has one.",
            )
    elif not key_required() and (
        not _client_is_loopback(req) or await _privileged_network_refusal(req) is not None
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_OPEN_MODE_REGISTRATION_REFUSAL)

    try:
        count = await get_user_count()
        role = "admin" if count == 0 else "user"
        user = await create_user(
            username=request.username,
            password=request.password,
            role=role,
            email=request.email,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except Exception:
        logger.exception("Error creating user")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

    return _response_envelope({
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "created_at": user.created_at.isoformat(),
    })


@app.post("/v1/auth/login", summary="Authenticate and receive an API token")
async def auth_login(request: LoginRequest, req: Request) -> dict[str, Any]:
    """Verify credentials and create a new API session token."""
    from nvh.auth.auth import authenticate_user, create_token_for_user

    _check_auth_rate_limit(req.client.host if req.client else "unknown")

    user = await authenticate_user(request.username, request.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_token, token_record = await create_token_for_user(
        user_id=user.id,
        name="login_session",
        scopes="query,council,compare,admin" if user.role == "admin" else "query,council,compare",
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )

    return _response_envelope({
        "token": raw_token,
        "token_id": token_record.id,
        "user": {
            "id": user.id,
            "username": user.username,
            "role": user.role,
        },
        "note": "Save this token — it will not be shown again.",
    })


ALLOWED_SCOPES = {"ask", "convene", "poll", "read", "query", "council", "compare"}  # accept both old and new names

@app.post("/v1/auth/tokens", summary="Create a new API token", status_code=status.HTTP_201_CREATED)
async def auth_create_token(
    request: CreateTokenRequest,
    current_user: Any = Depends(require_scope("query")),
) -> dict[str, Any]:
    from nvh.auth.auth import create_token_for_user

    requested = set(request.scopes.split(","))
    is_admin = getattr(current_user, "role", None) == "admin"
    if not requested.issubset(ALLOWED_SCOPES | {"admin"}):
        raise HTTPException(400, "Invalid scopes. Allowed: query, council, compare, read")
    if "admin" in requested and not is_admin:
        raise HTTPException(403, "Only admins can create tokens with 'admin' scope")

    raw_token, token_record = await create_token_for_user(
        user_id=current_user.id,
        name=request.name,
        scopes=request.scopes,
    )
    return _response_envelope({
        "token": raw_token,
        "id": token_record.id,
        "name": token_record.name,
        "scopes": token_record.scopes,
        "created_at": token_record.created_at.isoformat(),
        "note": "Save this token — it will not be shown again.",
    })


@app.get("/v1/auth/tokens", summary="List user's API tokens")
async def auth_list_tokens(current_user: Any = Depends(require_user_auth)) -> dict[str, Any]:
    from nvh.auth.auth import list_user_tokens

    tokens = await list_user_tokens(current_user.id)
    return _response_envelope({
        "tokens": [
            {
                "id": t.id,
                "name": t.name,
                "scopes": t.scopes,
                "created_at": t.created_at.isoformat(),
                "last_used": t.last_used.isoformat() if t.last_used else None,
                "expires_at": t.expires_at.isoformat() if t.expires_at else None,
                "is_active": t.is_active,
            }
            for t in tokens
        ]
    })


@app.delete("/v1/auth/tokens/{token_id}", summary="Revoke an API token")
async def auth_revoke_token(
    token_id: str = Path(..., description="Token ID to revoke"),
    current_user: Any = Depends(require_user_auth),
) -> dict[str, Any]:
    from nvh.auth.auth import list_user_tokens, revoke_token

    # Verify the token belongs to the current user (unless admin)
    if current_user.role != "admin":
        user_tokens = await list_user_tokens(current_user.id)
        if not any(t.id == token_id for t in user_tokens):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You can only revoke your own tokens.",
            )

    revoked = await revoke_token(token_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Token '{token_id}' not found.",
        )
    return _response_envelope({"revoked": True, "token_id": token_id})


@app.get("/v1/auth/me", summary="Get current authenticated user info")
async def auth_me(current_user: Any = Depends(require_user_auth)) -> dict[str, Any]:
    return _response_envelope({
        "id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "role": current_user.role,
        "is_active": current_user.is_active,
        "created_at": current_user.created_at.isoformat(),
        "last_login": current_user.last_login.isoformat() if current_user.last_login else None,
    })


# ---------------------------------------------------------------------------
# Part 1: Ollama management endpoints
# ---------------------------------------------------------------------------

def _get_ollama_base_url() -> str:
    """Return the Ollama base URL from environment or default."""
    return ollama_base_url()


class OllamaPullRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Model name to pull, e.g. 'llama3.2-vision'")


async def _ollama_pull_stream(model: str) -> AsyncGenerator:
    """Stream SSE events for an Ollama model pull."""
    import httpx

    base_url = _get_ollama_base_url()
    url = f"{base_url}/api/pull"

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                url,
                json={"name": model, "stream": True},
            ) as response:
                if response.status_code != 200:
                    err = await response.aread()
                    payload = json.dumps({"error": err.decode(errors="replace")[:500]})
                    yield f"event: error\ndata: {payload}\n\n".encode()
                    return

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Ollama reports a failed pull in-band, at HTTP 200: a
                    # last line carrying "error" (unknown tag, disk full, the
                    # registry gave up). Sent on as progress it left the page
                    # waiting under a bar that would never move again.
                    if data.get("error"):
                        payload = json.dumps({"error": str(data["error"])[:500]})
                        yield f"event: error\ndata: {payload}\n\n".encode()
                        return

                    ollama_status = data.get("status", "")

                    # Ollama sends a final {"status": "success"} when done
                    if ollama_status == "success":
                        payload = json.dumps({"status": "success", "model": model})
                        yield f"event: complete\ndata: {payload}\n\n".encode()
                        return

                    # Progress events carry completed/total byte counts
                    completed = data.get("completed")
                    total = data.get("total")
                    percent: float | None = None
                    if completed is not None and total and total > 0:
                        percent = round(completed / total * 100, 1)

                    progress_payload: dict[str, Any] = {
                        "status": "pulling",
                        "digest": data.get("digest", ""),
                        "ollama_status": ollama_status,
                    }
                    if completed is not None:
                        progress_payload["completed"] = completed
                    if total is not None:
                        progress_payload["total"] = total
                    if percent is not None:
                        progress_payload["percent"] = percent

                    yield f"event: progress\ndata: {json.dumps(progress_payload)}\n\n".encode()

    except Exception as exc:
        payload = json.dumps({"error": str(exc)})
        yield f"event: error\ndata: {payload}\n\n".encode()


@app.post("/v1/ollama/pull", summary="Pull an Ollama model (SSE progress stream)")
async def ollama_pull(
    request: OllamaPullRequest,
    _auth: None = Depends(require_auth),
) -> StreamingResponse:
    """Trigger an Ollama model pull.  Response is a Server-Sent Events stream.

    Events emitted:
    - ``event: progress`` — download progress with completed/total bytes and percent
    - ``event: complete`` — pull finished successfully
    - ``event: error``    — pull failed
    """
    return StreamingResponse(
        _ollama_pull_stream(request.model),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/v1/ollama/models", summary="List installed Ollama models with sizes")
async def ollama_list_models(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return all models currently installed in Ollama with name, size, and digest."""
    import httpx

    base_url = _get_ollama_base_url()
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not reach Ollama at {base_url}: {exc}",
        )

    models = []
    for m in data.get("models", []):
        models.append({
            "name": m.get("name", ""),
            "size_bytes": m.get("size", 0),
            "size_gb": round(m.get("size", 0) / (1024 ** 3), 2),
            "digest": m.get("digest", ""),
            "modified_at": m.get("modified_at", ""),
            "details": m.get("details", {}),
        })

    return _response_envelope({"models": models, "count": len(models)})


@app.delete("/v1/ollama/models/{name:path}", summary="Delete an installed Ollama model")
async def ollama_delete_model(
    name: str = Path(..., description="Model name, e.g. 'llama3.2-vision'"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Remove a model from Ollama's local store."""
    import httpx

    base_url = _get_ollama_base_url()
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(
                "DELETE",
                f"{base_url}/api/delete",
                json={"name": name},
            )
            if resp.status_code == 404:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model '{name}' not found in Ollama.",
                )
            resp.raise_for_status()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not reach Ollama at {base_url}: {exc}",
        )

    return _response_envelope({"deleted": True, "model": name})


@app.post("/v1/system/auto-setup", summary="Generate a setup plan: what models to pull, sizes, and estimated time")
async def system_auto_setup(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """One-shot setup planning endpoint for the web UI setup wizard.

    1. Detects GPU hardware via ``detect_gpus()``
    2. Gets model recommendations via ``recommend_models()``
    3. Checks which recommended models are already installed in Ollama
    4. Returns the plan: models to pull, estimated sizes, and estimated download time

    The UI can call this once, show the plan, then call ``POST /v1/ollama/pull``
    for each missing model to perform the actual downloads.
    """
    import httpx

    # --- GPU detection (off the loop: nvidia-smi fallback subprocesses) ---
    def _plan_hardware() -> tuple[list[Any], list[Any], Any]:
        detected = detect_gpus()
        return detected, recommend_models(detected), get_ollama_optimizations(detected)

    gpus, recs, opts = await asyncio.to_thread(_plan_hardware)

    # --- Installed models ---
    base_url = _get_ollama_base_url()
    installed_names: set[str] = set()
    ollama_reachable = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            for m in data.get("models", []):
                raw = m.get("name", "")
                # Strip tag for loose matching: "llama3.2-vision:latest" -> "llama3.2-vision"
                installed_names.add(raw)
                installed_names.add(raw.split(":")[0])
            ollama_reachable = True
    except Exception:
        pass

    # --- Build plan ---
    # Download size per tag comes from the tier table: what ``ollama pull``
    # fetches is the pick's on-disk ``weights_gb`` (the figure ``ollama list``
    # prints). A rec the table does not know -- a mocked or future tag --
    # falls back to its own ``vram_required_gb``, then to a 4 GB guess. No
    # hand-typed tag -> GB entries live here.
    def _download_size_gb(rec: Any) -> float:
        pick = local_models.pick_for_tag(rec.model)
        if pick is not None:
            return pick.weights_gb
        return rec.vram_required_gb or 4.0

    # Assume ~200 Mbps download (typical cloud / consumer broadband)
    download_mbps = 200.0

    to_pull = []
    already_installed = []

    for rec in recs:
        model_name = rec.model
        is_installed = model_name in installed_names or model_name.split(":")[0] in installed_names

        size_gb = _download_size_gb(rec)
        size_bytes = int(size_gb * 1024 ** 3)
        eta_seconds = int((size_gb * 8 * 1024) / download_mbps)  # GB -> Gb -> Mb -> s

        entry: dict[str, Any] = {
            "model": model_name,
            "reason": rec.reason,
            "tier": rec.tier,
            "note": rec.note,
            "use_case": rec.use_case,
            "estimated_size_gb": size_gb,
            "estimated_size_bytes": size_bytes,
            "estimated_download_seconds": eta_seconds,
            "already_installed": is_installed,
        }

        if is_installed:
            already_installed.append(entry)
        else:
            to_pull.append(entry)

    gpu_data = [
        {
            "name": g.name,
            "vram_gb": g.vram_gb,
            "unified_memory": g.unified_memory,
            "driver_version": g.driver_version,
            "cuda_version": g.cuda_version,
            "index": g.index,
        }
        for g in gpus
    ]

    return _response_envelope({
        "gpus": gpu_data,
        "gpu_count": len(gpus),
        "ollama_reachable": ollama_reachable,
        "ollama_url": base_url,
        "optimizations": {
            "flash_attention": opts.flash_attention,
            "num_parallel": opts.num_parallel,
            "recommended_ctx": opts.recommended_ctx,
            "recommended_quant": opts.recommended_quant,
            "architecture": opts.architecture,
            "notes": opts.notes,
        },
        "plan": {
            "to_pull": to_pull,
            "already_installed": already_installed,
            "total_to_pull": len(to_pull),
            "total_estimated_gb": round(sum(m["estimated_size_gb"] for m in to_pull), 1),
            "total_estimated_download_seconds": sum(m["estimated_download_seconds"] for m in to_pull),
        },
    })


# ---------------------------------------------------------------------------
# Part 1b: ComfyUI management endpoints
# ---------------------------------------------------------------------------

class ComfyUIInstallRequest(BaseModel):
    torch_profile: str = Field(
        default="nvidia-cu130",
        description="PyTorch install profile: nvidia-cu130, nvidia-cu121, cpu, or skip",
    )
    force_update: bool = False

    @field_validator("torch_profile")
    @classmethod
    def validate_torch_profile(cls, value: str) -> str:
        allowed = {"nvidia-cu130", "nvidia-cu121", "cpu", "skip"}
        if value not in allowed:
            raise ValueError(f"torch_profile must be one of: {', '.join(sorted(allowed))}")
        return value


class ComfyUIStartRequest(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8188, ge=1024, le=65535)

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        if value not in {"127.0.0.1", "localhost"}:
            raise ValueError("ComfyUI auto-start is restricted to localhost.")
        return value


class ComfyUIModelPlanRequest(BaseModel):
    example_ids: list[str] = Field(default_factory=list)


@app.get("/v1/comfyui/examples", summary="List curated ComfyUI workflow examples")
async def comfyui_examples(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return nvHive's curated ComfyUI starter workflow manifest."""
    from nvh.integrations.installs.comfyui import examples_as_dicts

    examples = examples_as_dicts()
    sources = sorted({item["source_url"] for item in examples})
    return _response_envelope({
        "examples": examples,
        "count": len(examples),
        "sources": sources,
    })


@app.post("/v1/comfyui/model-plan", summary="Write a ComfyUI model download plan")
async def comfyui_model_plan(
    request: ComfyUIModelPlanRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Persist selected ComfyUI workflow model requirements and source links."""
    from nvh.integrations.installs.comfyui import comfyui_model_plan, write_model_plan

    plan_path = write_model_plan(request.example_ids or None)
    plan = comfyui_model_plan(request.example_ids or None)
    plan["plan_path"] = str(plan_path)
    return _response_envelope(plan)


@app.get("/v1/comfyui/status", summary="Detect local ComfyUI install and runtime status")
async def comfyui_status(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return local ComfyUI install, process, and example-pack status."""
    from nvh.integrations.installs.comfyui import detect_comfyui

    return _response_envelope(detect_comfyui())


def _job_or_404(job_id: str) -> dict[str, Any]:
    from nvh.integrations.services.jobs import load_job

    try:
        return load_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.get("/v1/jobs", summary="List persistent setup jobs")
async def setup_jobs(
    kind: str | None = None,
    status_filter: str | None = None,
    limit: int = 20,
    exclude_kind: str | None = Query(None, description="Drop jobs of this kind (the Setup page passes `schedule-run`)"),
    schedule_id: str | None = Query(None, description="Only the runs of this schedule (`request.schedule_id`)"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return recent rootless install jobs persisted under NVH_HOME.

    ``exclude_kind`` / ``schedule_id`` (0.46 §6) reach ``list_jobs`` only when
    given — the filters apply before ``limit`` there — so the Setup page keeps
    its kind-less list free of schedule runs and the Schedules page reads one
    schedule's history.
    """
    from nvh.integrations.services.jobs import list_jobs

    safe_limit = max(1, min(limit, 100))
    extra: dict[str, Any] = {}
    if exclude_kind:
        extra["exclude_kind"] = exclude_kind
    if schedule_id:
        extra["schedule_id"] = schedule_id
    jobs = list_jobs(kind=kind, status=status_filter, limit=safe_limit, **extra)
    return _response_envelope({"jobs": jobs, "count": len(jobs)})


@app.get("/v1/jobs/{job_id}", summary="Get a persistent setup job")
async def setup_job(
    job_id: str,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return one persisted setup job by id."""
    return _response_envelope(_job_or_404(job_id))


@app.get("/v1/jobs/{job_id}/events", summary="Read persistent setup job events")
async def setup_job_events(
    job_id: str,
    after: int = 0,
    limit: int = 200,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return JSONL-backed setup job events after a sequence number."""
    from nvh.integrations.services.jobs import read_events

    _job_or_404(job_id)
    try:
        events = read_events(job_id, after=max(0, after), limit=max(1, min(limit, 500)))
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return _response_envelope({"events": events, "count": len(events)})


@app.post("/v1/jobs/{job_id}/cancel", summary="Cancel a running setup job")
async def setup_job_cancel(
    job_id: str,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Request cancellation for an active setup job."""
    from nvh.integrations.services.jobs import cancel_job

    try:
        job = cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return _response_envelope(job)


async def _comfyui_install_stream(
    request: ComfyUIInstallRequest,
) -> AsyncGenerator:
    """Stream SSE events for ComfyUI installation."""
    from nvh.integrations.installs.comfyui import install_comfyui

    async for event in install_comfyui(
        torch_profile=request.torch_profile,
        force_update=request.force_update,
    ):
        event_name = event.get("event", "progress")
        yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n".encode()


@app.post("/v1/comfyui/install", summary="Install ComfyUI with nvHive examples")
async def comfyui_install(
    request: ComfyUIInstallRequest,
    _auth: None = Depends(require_auth),
) -> StreamingResponse:
    """Install or update ComfyUI and stream progress logs to the WebUI."""
    return StreamingResponse(
        _comfyui_install_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/comfyui/start", summary="Start local ComfyUI")
async def comfyui_start(
    request: ComfyUIStartRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Start ComfyUI bound to localhost and return launch metadata."""
    from nvh.integrations.installs.comfyui import start_comfyui

    try:
        result = start_comfyui(host=request.host, port=request.port)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.warning("ComfyUI start failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    return _response_envelope(result)


# ---------------------------------------------------------------------------
# Part 1c: Rootless AI Studio pack endpoints
# ---------------------------------------------------------------------------

class StudioPackInstallRequest(BaseModel):
    pack_ids: list[str] = Field(
        default_factory=lambda: ["starter"],
        description="Studio pack ids or bundle names: starter, all, llms, agents, comfy, game, creative, music",
    )
    force_update: bool = False

    @field_validator("pack_ids")
    @classmethod
    def validate_pack_ids(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Select at least one studio pack.")
        return value


class StudioModelInstallRequest(BaseModel):
    model_ids: list[str] = Field(
        default_factory=list,
        description="Studio model ids or Ollama names selected in the setup wizard",
    )
    force_update: bool = False

    @field_validator("model_ids")
    @classmethod
    def validate_model_ids(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Select at least one model.")
        return value


@app.get("/v1/studio/packs", summary="List rootless AI Studio packs")
async def studio_packs(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return the no-root AI Studio pack catalog with local status."""
    from nvh.integrations.installs.studio_packs import catalog_with_status

    return _response_envelope(catalog_with_status())


@app.get("/v1/studio/models", summary="List recommended local models")
async def studio_models(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return model-by-model recommendations and Ollama install status."""
    from nvh.integrations.installs.studio_packs import model_catalog_with_status

    return _response_envelope(model_catalog_with_status())


async def _studio_pack_install_stream(
    request: StudioPackInstallRequest,
) -> AsyncGenerator:
    """Stream SSE events for rootless AI Studio pack installation."""
    from nvh.integrations.installs.studio_packs import install_studio_packs

    async for event in install_studio_packs(
        request.pack_ids,
        force_update=request.force_update,
    ):
        event_name = event.get("event", "progress")
        yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n".encode()


async def _studio_model_install_stream(
    request: StudioModelInstallRequest,
) -> AsyncGenerator:
    """Stream SSE events for selected model installation."""
    from nvh.integrations.installs.studio_packs import install_studio_models

    async for event in install_studio_models(
        request.model_ids,
        force_update=request.force_update,
    ):
        event_name = event.get("event", "progress")
        yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n".encode()


@app.post("/v1/studio/install", summary="Install rootless AI Studio packs")
async def studio_pack_install(
    request: StudioPackInstallRequest,
    _auth: None = Depends(require_auth),
) -> StreamingResponse:
    """Install LLM, agent, ComfyUI, game-dev, creative, and music packs without root access."""
    return StreamingResponse(
        _studio_pack_install_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/comfyui/install/job", summary="Start a background ComfyUI install job")
async def comfyui_install_job(
    request: ComfyUIInstallRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Install or update ComfyUI in the background with persistent progress."""
    from nvh.integrations.installs.comfyui import install_comfyui
    from nvh.integrations.services.jobs import start_job

    job = start_job(
        kind="comfyui-install",
        title="Install ComfyUI",
        request=request.model_dump(),
        source_factory=lambda: install_comfyui(
            torch_profile=request.torch_profile,
            force_update=request.force_update,
        ),
    )
    return _response_envelope(job)


@app.post("/v1/studio/models/install", summary="Install selected local models")
async def studio_model_install(
    request: StudioModelInstallRequest,
    _auth: None = Depends(require_auth),
) -> StreamingResponse:
    """Pull selected Ollama models using the rootless local runtime when needed."""
    return StreamingResponse(
        _studio_model_install_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/studio/install/job", summary="Start a background AI Studio pack install job")
async def studio_pack_install_job(
    request: StudioPackInstallRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Install AI Studio packs in the background with persistent progress."""
    from nvh.integrations.installs.studio_packs import install_studio_packs
    from nvh.integrations.services.jobs import start_job

    job = start_job(
        kind="studio-pack-install",
        title="Install AI Studio packs",
        request=request.model_dump(),
        source_factory=lambda: install_studio_packs(
            request.pack_ids,
            force_update=request.force_update,
        ),
    )
    return _response_envelope(job)


@app.post("/v1/studio/models/install/job", summary="Start a background local model install job")
async def studio_model_install_job(
    request: StudioModelInstallRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Pull selected local models in the background with persistent progress."""
    from nvh.integrations.installs.studio_packs import install_studio_models
    from nvh.integrations.services.jobs import start_job

    job = start_job(
        kind="studio-model-install",
        title="Download local models",
        request=request.model_dump(),
        source_factory=lambda: install_studio_models(
            request.model_ids,
            force_update=request.force_update,
        ),
    )
    return _response_envelope(job)


# ---------------------------------------------------------------------------
# Part 2: Sandbox execution endpoints
# ---------------------------------------------------------------------------

# Module-level singleton so the Docker availability check is cached across
# requests for the lifetime of the process.
_sandbox_executor: Any = None


def _get_sandbox() -> Any:
    global _sandbox_executor
    if _sandbox_executor is None:
        from nvh.sandbox.executor import SandboxConfig, SandboxExecutor
        _sandbox_executor = SandboxExecutor(SandboxConfig())
    return _sandbox_executor


class SandboxExecuteRequest(BaseModel):
    code: str = Field(..., description="Source code to execute")
    language: str = Field(default="python", description="python, javascript, or bash")
    files: dict[str, str] | None = Field(
        default=None,
        description="Optional extra files: filename -> content (available alongside main code)",
    )


@app.post("/v1/sandbox/execute", summary="Execute code in an isolated sandbox container")
async def sandbox_execute(
    request: SandboxExecuteRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Execute arbitrary code inside a sandboxed Docker container.

    - Network is disabled (``--network none``)
    - Memory is capped at 512 MB
    - Execution is time-limited to 30 s
    - Container runs as uid 1000, read-only filesystem with a small /tmp tmpfs
    - Falls back to a plain subprocess if Docker is unavailable (the
      ``isolation`` field in the response says which mode actually ran;
      with NVH_SANDBOX_REQUIRE_DOCKER set the fallback is refused instead)
    """
    sandbox = _get_sandbox()

    try:
        result = await sandbox.execute(
            code=request.code,
            language=request.language,
            files=request.files,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Sandbox execution error: {exc}",
        )

    return _response_envelope({
        "stdout": result.stdout,
        "stderr": result.stderr,
        "exit_code": result.exit_code,
        "execution_time_ms": result.execution_time_ms,
        "timed_out": result.timed_out,
        "error": result.error,
        "files_created": result.files_created,
        "isolation": result.isolation,
    })


@app.get("/v1/sandbox/status", summary="Sandbox availability and configuration")
async def sandbox_status(_auth: None = Depends(require_auth)) -> dict[str, Any]:
    """Return whether Docker is available for sandboxed execution and the active config."""
    sandbox = _get_sandbox()
    docker_available = await sandbox._check_docker()
    if docker_available:
        isolation_mode = "docker"
    elif sandbox.config.require_docker:
        # execute() refuses the subprocess fallback in this state — report
        # that instead of implying execution would fall back and run
        isolation_mode = "refused"
    else:
        isolation_mode = "subprocess"

    return _response_envelope({
        "docker_available": docker_available,
        "isolation_mode": isolation_mode,
        "config": {
            "timeout_seconds": sandbox.config.timeout_seconds,
            "memory_limit_mb": sandbox.config.memory_limit_mb,
            "network_enabled": sandbox.config.network_enabled,
            "max_output_bytes": sandbox.config.max_output_bytes,
            "allowed_languages": sandbox.config.allowed_languages,
            "require_docker": sandbox.config.require_docker,
        },
    })


# ---------------------------------------------------------------------------
# Part 3: Conversations management endpoints
# ---------------------------------------------------------------------------

def _epoch_ms(dt: Any) -> int:
    """Datetime → epoch milliseconds (0 when unset).

    The WebUI sidebar does date-group arithmetic (Today / Yesterday / 7 days)
    directly on these numbers, so the wire format is epoch ms, not ISO.
    SQLite returns naive datetimes for timezone-aware columns; treat naive
    values as UTC rather than local time.
    """
    if not dt:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def _serialize_conversation(conv: Any) -> dict[str, Any]:
    return {
        "id": conv.id,
        "title": conv.title,
        "provider": conv.provider,
        "model": conv.model,
        # Legacy rows predate the mode column; the main chat surface is the
        # sensible default so they group and route like normal chats.
        "mode": getattr(conv, "mode", "") or "single",
        "pinned": bool(getattr(conv, "pinned", False)),
        "message_count": conv.message_count,
        "total_tokens": conv.total_tokens,
        "total_cost_usd": str(conv.total_cost_usd),
        "created_at": _epoch_ms(conv.created_at),
        "updated_at": _epoch_ms(conv.updated_at),
    }


def _serialize_message(msg: Any) -> dict[str, Any]:
    tokens = (msg.input_tokens or 0) + (msg.output_tokens or 0)
    data = {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "sequence": msg.sequence,
        "role": msg.role,
        "content": msg.content,
        "provider": msg.provider,
        "model": msg.model,
        "input_tokens": msg.input_tokens,
        "output_tokens": msg.output_tokens,
        "tokens": tokens,
        "cost_usd": str(msg.cost_usd),
        "latency_ms": msg.latency_ms,
        "timestamp": _epoch_ms(msg.created_at),
    }
    if msg.role == "assistant" and msg.model:
        # The row keeps model, provider, cost and tokens, so the catalog's
        # verdict is recomputed on read and a reload renders the pill the live
        # reply did. A row without a model (a council total) carries none: the
        # client keeps that row's historical meaning.
        data["cost_known"] = _catalog_cost_known(msg.model, msg.provider, msg.cost_usd, metered=tokens > 0)
    return data


class ConversationQueryRequest(BaseModel):
    prompt: str
    provider: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)


class ConversationMessageAppendRequest(BaseModel):
    role: str = Field(..., pattern=r"^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=500_000)
    provider: str = Field(default="", max_length=64)
    model: str = Field(default="", max_length=128)
    tokens: int = Field(default=0, ge=0)
    cost_usd: str = Field(default="0", max_length=32)
    latency_ms: int = Field(default=0, ge=0)

    @field_validator("cost_usd")
    @classmethod
    def _finite_non_negative(cls, value: str) -> str:
        # Decimal() rather than a digits-only pattern: the server itself
        # serialises small costs as "1.2E-7", and the client echoes them back.
        try:
            cost = Decimal(value)
        except InvalidOperation:
            raise ValueError("cost_usd must be a decimal number")
        if not cost.is_finite() or cost < 0:
            raise ValueError("cost_usd must be finite and non-negative")
        return value

    def repo_fields(self) -> dict[str, Any]:
        """``repo.add_message`` keyword arguments; ``tokens`` lands on
        input_tokens for user turns and output_tokens for assistant turns."""
        return {
            "role": self.role,
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.tokens if self.role == "user" else 0,
            "output_tokens": self.tokens if self.role == "assistant" else 0,
            "cost_usd": Decimal(self.cost_usd),
            "latency_ms": self.latency_ms,
        }


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="", max_length=255)
    mode: str = Field(default="", max_length=16)
    provider: str = Field(default="", max_length=64)
    model: str = Field(default="", max_length=128)
    pinned: bool = False
    # Seed turns, stored in the same transaction as the conversation.
    messages: list[ConversationMessageAppendRequest] = Field(
        default_factory=list, max_length=5_000,
    )


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)

    @field_validator("title")
    @classmethod
    def _strip_and_require_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must contain non-whitespace characters")
        return stripped


from nvh.storage import (
    repository as repo,  # noqa: E402 — after middleware setup to avoid circular import
)


@app.get("/v1/conversations", summary="List conversations with pagination")
async def list_conversations(
    limit: int = 20,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return recent conversations ordered by last update, newest first.

    Pinned conversations are always included, even when they've aged past
    the recency window — pinning is a promise the sidebar keeps.
    """
    try:
        convs = await repo.list_conversations(limit=min(max(limit, 1), 200))
        pinned = await repo.list_pinned_conversations(limit=50)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    seen = {c.id for c in convs}
    convs.extend(p for p in pinned if p.id not in seen)
    serialized = [_serialize_conversation(c) for c in convs]
    return _response_envelope({"conversations": serialized, "count": len(serialized)})


@app.post("/v1/conversations", summary="Create a conversation")
async def create_conversation(
    request: ConversationCreateRequest,
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Create a conversation and return its summary.

    The WebUI calls this lazily on the first message of a chat so slash
    commands (/pin) and turn persistence have an id to attach to. An empty
    ``title`` is auto-filled from the first user message. ``messages`` seeds
    the thread atomically — the one-time localStorage import sends one
    request per old chat, so a failure leaves no half-imported thread.
    """
    try:
        conv = await repo.create_conversation(
            provider=request.provider,
            model=request.model,
            title=request.title.strip(),
            mode=request.mode.strip(),
            pinned=request.pinned,
            messages=[m.repo_fields() for m in request.messages],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    return _response_envelope(_serialize_conversation(conv))


@app.post(
    "/v1/conversations/{conversation_id}/messages",
    summary="Append a message the client already holds",
)
async def append_conversation_message(
    request: ConversationMessageAppendRequest,
    conversation_id: str = Path(..., description="Conversation UUID"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Persist a turn the client already holds; does not run the engine.

    Bridge: the streaming SSE/WS modes hand the assistant reply to the
    browser without touching the conversation store, so the WebUI echoes
    each finished turn back here — until the streaming handlers persist
    server-side in 0.43. ``tokens`` lands on input_tokens for user turns
    and output_tokens for assistant turns.
    """
    try:
        msg = await repo.add_message(conversation_id, **request.repo_fields())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    return _response_envelope(_serialize_message(msg))


@app.get("/v1/conversations/search", summary="Search conversations by message content")
async def search_conversations(
    q: str = Query(..., min_length=1, max_length=500),
    limit: int = Query(20, ge=1, le=100),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Full-text search across message content; newest conversations first.

    Each result is a conversation summary plus a ``snippet`` excerpt around
    the first match. (Declared before the /{conversation_id} route so the
    literal path segment wins.)
    """
    try:
        pairs = await repo.search_conversations(q, limit=min(limit, 100))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    results = []
    for conv, snippet in pairs:
        entry = _serialize_conversation(conv)
        entry["snippet"] = snippet
        results.append(entry)
    return _response_envelope({"results": results, "count": len(results)})


@app.patch("/v1/conversations/{conversation_id}", summary="Rename a conversation")
async def rename_conversation(
    request: ConversationRenameRequest,
    conversation_id: str = Path(..., description="Conversation UUID"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Update a conversation's title."""
    try:
        renamed = await repo.set_conversation_title(conversation_id, request.title.strip())
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    if not renamed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return _response_envelope({"renamed": True, "conversation_id": conversation_id})


@app.get("/v1/conversations/{conversation_id}", summary="Get a single conversation with all messages")
async def get_conversation(
    conversation_id: str = Path(..., description="Conversation UUID"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Return a conversation and the full ordered message history."""
    try:
        conv = await repo.get_conversation(conversation_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    try:
        messages = await repo.get_messages(conversation_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    data = _serialize_conversation(conv)
    data["messages"] = [_serialize_message(m) for m in messages]
    return _response_envelope(data)


@app.delete("/v1/conversations/{conversation_id}", summary="Delete a conversation and all its messages")
async def delete_conversation(
    conversation_id: str = Path(..., description="Conversation UUID"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Permanently remove a conversation and every message in it."""
    try:
        deleted = await repo.delete_conversation(conversation_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    return _response_envelope({"deleted": True, "conversation_id": conversation_id})


@app.post(
    "/v1/conversations/{conversation_id}/query",
    summary="Continue a conversation — send a message and receive a reply",
)
@_resource_pause_response
async def conversation_query(
    request: ConversationQueryRequest,
    conversation_id: str = Path(..., description="Conversation UUID"),
    _auth: None = Depends(require_auth),
) -> dict[str, Any]:
    """Send a new user message to an existing conversation and return the
    assistant response.  The full conversation history is included as context.

    The conversation must already exist — create one first with
    ``POST /v1/conversations``.  An unknown id returns 404.
    """
    engine = get_engine()

    try:
        response = await engine.query(
            prompt=request.prompt,
            provider=request.provider,
            model=request.model,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
            conversation_id=conversation_id,
        )
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
    except ValueError as exc:
        # ConversationManager raises for a supplied-but-unknown conversation
        # id; that's a client error, not a server fault.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error in /v1/conversations/{id}/query")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    return _response_envelope({
        "conversation_id": conversation_id,
        "response": _serialize_completion(response),
    })


# ---------------------------------------------------------------------------
# Entry point - `nvh serve`
# ---------------------------------------------------------------------------

def run_server(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the Council API server with uvicorn.

    Called by the CLI via `nvh serve --host HOST --port PORT`. Binds loopback
    by default: exposing the API on the LAN requires an explicit
    ``--host 0.0.0.0`` (every CLI caller passes its ``--host`` value through).
    """
    import uvicorn

    os.environ["NVH_API_PORT"] = str(port)
    os.environ["NVH_API_SERVER_PROCESS"] = "1"
    # Where we listen decides whether a confirmed privileged Wizard call may
    # run in open mode (``_privileged_network_refusal``). The env copy survives
    # uvicorn's reload subprocess, where ``app.state`` does not.
    app.state.bind_host = host
    os.environ["NVH_API_BIND_HOST"] = host
    # httpx logs every request URL at INFO, query string included; the Google
    # models probe carries its key there (``?key=``), so the logger stays at
    # WARNING whatever uvicorn's log level is.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if reload:
        # With ``reload=True`` this process is uvicorn's reloader parent: it
        # never runs the lifespan itself, and the worker it spawns — and
        # re-spawns on every saved file — inherits this environment. A
        # runner inside a worker that is killed on each reload would leave
        # in-flight runs marked interrupted and its lock to age out, so dev
        # mode runs no scheduler unless the operator sets NVH_SCHEDULER=1
        # explicitly (setdefault: an explicit value wins). `nvh schedule
        # start` in another terminal is the runner for a --reload session.
        os.environ.setdefault("NVH_SCHEDULER", "0")
        logger.info(
            "--reload: schedule runner off in the dev server (NVH_SCHEDULER=%s)", os.environ["NVH_SCHEDULER"],
        )

    uvicorn.run(
        "nvh.api.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


# ---------------------------------------------------------------------------
# Context Files API
# ---------------------------------------------------------------------------

@app.get("/v1/context")
async def get_context_files(_auth: None = Depends(require_auth)):
    """List loaded context files (HIVE.md, .hive/context/*.md)."""
    from nvh.core.context_files import get_context_summary
    engine = get_engine()
    return {
        "status": "success",
        "data": {
            "files": get_context_summary(engine._context_files),
            "total": len(engine._context_files),
        },
    }


@app.post("/v1/context/reload")
async def reload_context(_auth: None = Depends(require_auth)):
    """Reload context files from disk."""
    from nvh.core.context_files import find_context_files
    engine = get_engine()
    engine._context_files = find_context_files()
    return {
        "status": "success",
        "data": {
            "files_loaded": len(engine._context_files),
            "names": [f.name for f in engine._context_files],
        },
    }


# ---------------------------------------------------------------------------
# Free Tier Setup API (for web UI setup wizard)
# ---------------------------------------------------------------------------

# Every per-provider value below derives from nvh.providers.specs, one row per
# provider: the setup rows read the spec fields directly
# (``_setup_provider_row``), tests/test_provider_defaults.py pins the
# derivations and tests/test_single_provider_table.py fails when a provider
# fact is typed here.

_PROVIDER_ENV_VAR_MAP: dict[str, str] = {name: spec.key_env for name, spec in PROVIDER_SPECS.items()}


def _default_config_for(spec: ProviderSpec) -> dict[str, str]:
    """The stanza fields ``save-key`` writes when it enables a provider."""
    entry = {"default_model": spec.default_model}
    if spec.fallback_model:
        entry["fallback_model"] = spec.fallback_model
    if spec.base_url:
        entry["base_url"] = spec.base_url
    return entry


# The same routing facts nvh.config.settings.generate_default_config renders.
_PROVIDER_DEFAULT_CONFIG: dict[str, dict[str, str]] = {
    name: _default_config_for(spec) for name, spec in PROVIDER_SPECS.items()
}

# Providers a key can be saved for: every spec row except the test double and
# Triton, which is configured by endpoint URL, not a key.
_ALLOWED_PROVIDERS: frozenset[str] = frozenset(
    name for name in PROVIDER_FACTS if name not in ("mock", "triton")
)

# Paid providers sort after the free-tier ladder (ranks 1-13), in spec order.
_PAID_PRIORITY_BASE = 100


def _provider_env_var(provider_name: str) -> str:
    return _PROVIDER_ENV_VAR_MAP.get(provider_name, f"{provider_name.upper()}_API_KEY")


def _provider_key_is_configured(provider_name: str, env_var: str | None = None) -> bool:
    env_key = env_var or _provider_env_var(provider_name)
    return bool(env_key and os.environ.get(env_key))


def _setup_provider_row(spec: ProviderSpec, available_names: set[str]) -> dict[str, Any]:
    """One ``/v1/setup/free-providers`` row: every field is a spec fact or derives from one."""
    requires_key = spec.takes_api_key and not spec.anonymous_key
    env_var = spec.key_env if spec.takes_api_key else ""
    if spec.free_tier:
        priority = spec.free_tier_rank
    else:
        priority = _PAID_PRIORITY_BASE + list(PROVIDER_FACTS).index(spec.name)
    return {
        "id": spec.name,
        "name": spec.display_name,
        "display_name": spec.display_name,
        "daily_limit": PROVIDER_QUOTAS[spec.name].limit_description,
        "priority": priority,
        "configured": spec.name in available_names or _provider_key_is_configured(spec.name, env_var),
        "requires_signup": requires_key,
        "requires_key": requires_key,
        "signup_tier": spec.signup_tier,
        "signup_url": spec.signup_url,
        # The key page: also for the anonymous tier, whose token is optional.
        "key_url": spec.signup_url if spec.takes_api_key else "",
        "docs_url": spec.docs_url,
        "env_var": env_var,
        "env_key": env_var,
        "placeholder": spec.key_placeholder,
        "strengths": list(spec.strengths[:3]),
        "free_tier_limits": spec.free_info,
        "free_info": spec.free_info,
        "default_model": spec.default_model,
        "fallback_model": spec.fallback_model,
        "logo_slug": spec.logo_slug or None,
    }


@app.get("/v1/setup/free-providers")
async def get_free_providers(_auth: None = Depends(require_auth)):
    """Every provider a key can be saved for, with its setup facts; free tiers first."""
    from nvh.core.free_tier import detect_available_free_advisors

    available_names = {advisor.name for advisor in detect_available_free_advisors()}
    providers = sorted(
        (
            _setup_provider_row(spec, available_names)
            for name, spec in PROVIDER_FACTS.items()
            if name in _ALLOWED_PROVIDERS
        ),
        key=lambda row: row["priority"],
    )
    return {
        "status": "success",
        "data": {
            "providers": providers,
            "configured_count": sum(1 for row in providers if row["configured"]),
            "total_count": len(providers),
        },
    }


class SaveKeyRequest(BaseModel):
    provider: str = Field(..., min_length=1, max_length=32)
    api_key: str = Field(..., min_length=10, max_length=500)

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        if v not in _ALLOWED_PROVIDERS:
            raise ValueError(
                f"Unknown provider '{v}'. Allowed: "
                f"{', '.join(sorted(_ALLOWED_PROVIDERS))}"
            )
        return v


def _provider_env_file() -> FilePath:
    try:
        from nvh.integrations.workspace.storage import storage_layout
        layout = storage_layout()
        return FilePath(layout.config_dir) / ".env"
    except Exception:
        from nvh.config.settings import DEFAULT_CONFIG_DIR
        return FilePath(DEFAULT_CONFIG_DIR) / ".env"


def _provider_config_file() -> FilePath:
    try:
        from nvh.integrations.workspace.storage import storage_layout
        layout = storage_layout()
        return FilePath(layout.config_dir) / "config.yaml"
    except Exception:
        from nvh.config.settings import DEFAULT_CONFIG_PATH
        return FilePath(DEFAULT_CONFIG_PATH)


def _write_provider_env_key(env_key: str, api_key: str) -> FilePath:
    env_file = _provider_env_file()
    env_file.parent.mkdir(parents=True, exist_ok=True)
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    updated = False
    next_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{env_key}="):
            next_lines.append(f"{env_key}={api_key}")
            updated = True
        else:
            next_lines.append(line)
    if not updated:
        if next_lines and next_lines[-1].strip():
            next_lines.append("")
        next_lines.append(f"{env_key}={api_key}")
    env_file.write_text("\n".join(next_lines) + "\n", encoding="utf-8")
    try:
        env_file.chmod(0o600)
    except Exception:
        pass
    return env_file


def _enable_provider_in_config(provider: str, env_key: str) -> FilePath:
    import yaml

    config_file = _provider_config_file()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    if config_file.exists():
        data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            data = {}
    else:
        data = {}

    data.setdefault("version", "1")
    data.setdefault("defaults", {})
    section_name = "providers" if "providers" in data and "advisors" not in data else "advisors"
    providers_section = data.setdefault(section_name, {})
    if not isinstance(providers_section, dict):
        providers_section = {}
        data[section_name] = providers_section

    entry = providers_section.get(provider)
    if not isinstance(entry, dict):
        entry = {}
    defaults = _PROVIDER_DEFAULT_CONFIG.get(provider, {})
    entry["api_key"] = f"${{{env_key}}}"
    for key, value in defaults.items():
        entry.setdefault(key, value)
    entry["enabled"] = True
    providers_section[provider] = entry

    config_file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return config_file


@app.post("/v1/setup/validate-key")
async def validate_provider_key(
    request: SaveKeyRequest,
    _auth: None = Depends(require_auth),
):
    """Validate an API key by health-checking the provider — does not save.

    Use this before save-key to give the user a real ✓/✗ instead of finding
    out a bad key at the first query. Temporarily sets the env var so the
    engine picks up the new key, runs the provider's health_check, then
    restores the original environment.

    Returns {"valid": bool, "error"?: str, "latency_ms"?: int, "model_count"?: int}.
    """
    env_key = _provider_env_var(request.provider)
    previous_value = os.environ.get(env_key)
    os.environ[env_key] = request.api_key

    global _engine
    try:
        if _engine is None:
            _engine = Engine()
        _engine._initialized = False
        await _engine.initialize()

        provider_obj = _engine.registry.get(request.provider)
        if provider_obj is None:
            return {
                "status": "success",
                "data": {
                    "valid": False,
                    "error": f"Provider '{request.provider}' is registered but didn't load with the new key.",
                },
            }

        health = await provider_obj.health_check()
        if health.healthy:
            return {
                "status": "success",
                "data": {
                    "valid": True,
                    "latency_ms": health.latency_ms,
                    "model_count": health.models_available,
                },
            }
        return {
            "status": "success",
            "data": {
                "valid": False,
                "error": health.error or "Provider rejected the key.",
            },
        }
    except Exception as exc:
        logger.warning("validate-key failed for %s: %s", request.provider, exc)
        return {
            "status": "success",
            "data": {"valid": False, "error": str(exc)[:300]},
        }
    finally:
        # Restore the previous env-var state so a failed validation doesn't
        # leak the new key into other request handlers.
        if previous_value is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = previous_value
        if _engine is not None:
            try:
                _engine._initialized = False
                await _engine.initialize()
            except Exception as exc:
                logger.debug("validate-key engine re-init failed: %s", exc)


@app.post("/v1/setup/save-key")
async def save_provider_key(
    request: SaveKeyRequest,
    _auth: None = Depends(require_auth),
):
    """Save an API key for a provider using rootless storage first.

    Also reinitializes the engine so the new provider is available
    immediately without restarting the server.
    """
    env_key = _provider_env_var(request.provider)
    stored_in: list[str] = []
    warnings: list[str] = []
    try:
        os.environ[env_key] = request.api_key
        env_file = _write_provider_env_key(env_key, request.api_key)
        stored_in.append(str(env_file))

        config_file = _enable_provider_in_config(request.provider, env_key)
        stored_in.append(str(config_file))

        try:
            import keyring
            keyring.set_password("nvhive", f"{request.provider}_api_key", request.api_key)
            stored_in.append("system keyring")
        except Exception as exc:
            warnings.append(f"Keyring skipped: {exc}")

        global _engine
        if _engine is not None:
            try:
                _engine._initialized = False
                await _engine.initialize()
            except Exception as exc:
                warnings.append(f"Provider saved, but engine refresh needs a retry: {exc}")

        return {
            "status": "success",
            "data": {
                "ok": True,
                "provider": request.provider,
                "env_key": env_key,
                "stored_in": stored_in,
                "warnings": warnings,
                "message": f"API key saved for {request.provider} under the rootless nvHive config.",
            },
        }
    except Exception as exc:
        logger.warning(f"Failed to save key for {request.provider}: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"Could not save {request.provider} key under NVH_HOME config: {exc}",
        )


@app.get("/v1/setup/status")
async def get_setup_status(_auth: None = Depends(require_auth)):
    """Check overall setup status — how many providers are ready."""
    from nvh.core.free_tier import detect_available_free_advisors

    available = detect_available_free_advisors()
    engine = get_engine()
    enabled = engine.registry.list_enabled() if engine else []

    return {
        "status": "success",
        "data": {
            "free_advisors_available": len(available),
            "total_advisors_enabled": len(enabled),
            "enabled_names": enabled,
            "free_names": [a.name for a in available],
            "ready": len(available) > 0 or len(enabled) > 0,
            "has_local": "ollama" in enabled or any(a.name == "ollama" for a in available),
        },
    }


# ---------------------------------------------------------------------------
# OpenAI-Compatible Proxy  (/v1/proxy/*)
# ---------------------------------------------------------------------------
# Any tool or SDK that supports a custom OpenAI base URL can point at:
#   http://localhost:8000/v1/proxy
# and NVHive will handle routing, fallback, and cost optimisation transparently.
# ---------------------------------------------------------------------------

_HISTORY_HEADER = "x-nvhive-history"


def _proxy_prompt_and_history(
    messages: list[dict[str, Any]], *, flatten: bool,
) -> tuple[str, str | None, list[Message] | None]:
    """``(prompt, system_prompt, history)`` for the shared chat-completions handler.

    Default (0.46 §5, O12): the last user message is the prompt and every
    earlier turn — assistant ``tool_calls`` and ``tool`` results included — is
    forwarded as ``Engine.query(history=...)``, the shape the model expects
    (:func:`nvh.api.proxy.openai_messages_to_nvhive_history`). ``flatten``
    (the ``x-nvhive-history: flatten`` header) restores the pre-0.46 single
    ``User:``/``Assistant:`` string with no history. Since 0.47 a transcript
    with no trailing user turn (an agent loop posting tool results back) is
    forwarded as history with an empty prompt: ``Engine._build_messages``
    appends no empty user turn, so the model answers the tool results.
    """
    from nvh.api.proxy import openai_messages_to_nvhive, openai_messages_to_nvhive_history

    if not flatten:
        prompt, system_prompt, history = openai_messages_to_nvhive_history(messages)
        return prompt, system_prompt, (history or None)
    prompt, system_prompt = openai_messages_to_nvhive(messages)
    return prompt, system_prompt, None


class _ProxyChatMessage(BaseModel):
    role: str
    content: Any = None  # str, list[dict] for vision, or null beside tool_calls
    # Tool-protocol fields (0.46 §5), kept so a transcript carrying an
    # assistant's ``tool_calls`` and the ``tool`` results that answer them is
    # forwarded as history instead of silently dropped by the model.
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class _ProxyChatRequest(BaseModel):
    model: str = "auto"
    messages: list[_ProxyChatMessage]
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    # Function calling (0.46 §5): forwarded to the provider that answers; the
    # reply carries ``message.tool_calls`` / one ``delta.tool_calls`` chunk.
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    # ``stream_options.include_usage`` adds the usage-only chunk before [DONE].
    stream_options: dict[str, Any] | None = None
    # Accepted and not forwarded: nvHive does not enforce an output schema.
    response_format: dict[str, Any] | None = None
    # Legacy / passthrough fields — accepted but not forwarded
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: Any = None
    n: int | None = None
    user: str | None = None


class _ProxyCompletionsRequest(BaseModel):
    """Legacy /completions endpoint (text-in, text-out)."""
    model: str = "auto"
    prompt: str | list[str]
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    stop: Any = None
    user: str | None = None


@app.post(
    "/v1/proxy/chat/completions",
    summary="OpenAI-compatible chat completions",
    tags=["proxy"],
)
@_resource_pause_response
async def proxy_chat_completions(
    request: _ProxyChatRequest,
    raw_request: Request,
    _auth: Any = Depends(require_auth),
):
    """Drop-in replacement for POST https://api.openai.com/v1/chat/completions.

    Set ``base_url="http://localhost:8000/v1/proxy"`` in any OpenAI client and
    all requests will be routed through NVHive's multi-provider engine.

    Supported ``model`` values:
    - ``"auto"`` / ``"nvhive"`` — smart routing (default)
    - ``"safe"`` / ``"local"`` — Ollama only, stays on-device
    - ``"council"`` / ``"council:N"`` — multi-LLM consensus (N members)
    - ``"throwdown"`` — two-pass deep analysis with critique
    - Any real model ID (``"gpt-5.6-terra"``, ``"claude-sonnet-5"``, …)

    NemoClaw integration:
    - Set ``x-nvhive-privacy: local-only`` header to force local routing.

    History and tools (0.46 §5, O12): a multi-turn transcript is forwarded
    as history (the last user message is the prompt; ``system`` messages join
    the system prompt; assistant ``tool_calls`` and ``tool`` results keep
    their fields), not flattened into one string — ``x-nvhive-history:
    flatten`` restores the pre-0.46 rendering. ``tools`` / ``tool_choice``
    reach the provider; a reply with native calls carries ``message.tool_calls``
    and ``finish_reason: "tool_calls"`` (a stream: one ``delta.tool_calls``
    chunk before the finish chunk), and ``stream_options.include_usage`` adds
    the usage-only chunk before ``[DONE]``. ``response_format`` is accepted
    and not enforced. Council and throwdown take one prompt, so they see a
    multi-turn transcript flattened as before.
    """
    from nvh.api.proxy import (
        format_openai_response,
        is_throwdown_model,
        openai_messages_to_nvhive,
        openai_stream_generator,
        parse_council_model,
        resolve_provider_from_model,
    )

    engine = get_engine()

    # Plain dicts for the helpers; ``exclude_none`` keeps ``name`` /
    # ``tool_calls`` / ``tool_call_id`` only where the client sent them.
    messages_dicts = [m.model_dump(exclude_none=True) for m in request.messages]
    flatten = raw_request.headers.get(_HISTORY_HEADER, "").strip().lower() == "flatten"
    prompt, system_prompt, history = _proxy_prompt_and_history(messages_dicts, flatten=flatten)

    if not prompt and not history:
        raise HTTPException(status_code=400, detail="No user message content found.")

    # Council and throwdown take one prompt string (no history parameter), so
    # a multi-turn transcript reaches them flattened, exactly as before 0.46.
    if history:
        council_prompt, council_system = openai_messages_to_nvhive(messages_dicts)
    else:
        council_prompt, council_system = prompt, system_prompt

    # --- Privacy header (NemoClaw integration) ---
    # x-nvhive-privacy: local-only forces all routing through Ollama
    privacy_header = raw_request.headers.get("x-nvhive-privacy", "").lower().strip()
    force_local = privacy_header in ("local-only", "local", "private")

    if force_local:
        provider_override, model_override = "ollama", None
    else:
        provider_override, model_override = resolve_provider_from_model(request.model)

    # --- Council path ---
    council_size = parse_council_model(request.model)
    if council_size is not None and not force_local:
        from nvh.api.proxy import council_stream_generator

        # Streaming council
        if request.stream:
            return StreamingResponse(
                council_stream_generator(
                    engine=engine,
                    prompt=council_prompt,
                    system_prompt=council_system,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    council_size=council_size,
                    requested_model=request.model,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Non-streaming council
        try:
            await engine._check_budget()
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc))

        try:
            result = await engine.run_council(
                prompt=council_prompt,
                system_prompt=council_system,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                num_agents=council_size,
                auto_agents=True,
                privacy=force_local,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc))
        except Exception as exc:
            logger.error("proxy council error: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))

        content = ""
        if result.synthesis:
            content = result.synthesis.content if hasattr(result.synthesis, "content") else str(result.synthesis)
        elif result.member_responses:
            first = next(iter(result.member_responses.values()))
            content = first.content if hasattr(first, "content") else str(first)

        responses = result.all_responses
        total_input = sum(r.usage.input_tokens for r in responses if r.usage)
        total_output = sum(r.usage.output_tokens for r in responses if r.usage)

        return format_openai_response(
            content=content,
            model=f"council:{council_size}",
            provider="nvhive-council",
            prompt_tokens=total_input,
            completion_tokens=total_output,
            finish_reason="stop",
        )

    # --- Throwdown path ---
    if is_throwdown_model(request.model) and not force_local:
        from nvh.api.proxy import throwdown_stream_generator

        # Streaming throwdown
        if request.stream:
            return StreamingResponse(
                throwdown_stream_generator(
                    engine=engine,
                    prompt=council_prompt,
                    system_prompt=council_system,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Non-streaming throwdown
        try:
            await engine._check_budget()
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc))

        try:
            result = await engine.run_council(
                prompt=council_prompt,
                system_prompt=council_system,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                auto_agents=True,
                strategy="throwdown",
                privacy=force_local,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc))
        except Exception as exc:
            logger.error("proxy throwdown error: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))

        content = ""
        if result.synthesis:
            content = result.synthesis.content if hasattr(result.synthesis, "content") else str(result.synthesis)
        elif result.member_responses:
            first = next(iter(result.member_responses.values()))
            content = first.content if hasattr(first, "content") else str(first)

        responses = result.all_responses
        total_input = sum(r.usage.input_tokens for r in responses if r.usage)
        total_output = sum(r.usage.output_tokens for r in responses if r.usage)

        return format_openai_response(
            content=content,
            model="throwdown",
            provider="nvhive-throwdown",
            prompt_tokens=total_input,
            completion_tokens=total_output,
            finish_reason="stop",
        )

    # --- Streaming path ---
    if request.stream:
        return StreamingResponse(
            openai_stream_generator(
                engine=engine,
                prompt=prompt,
                provider_override=provider_override,
                model_override=model_override,
                system_prompt=system_prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                requested_model=request.model,
                history=history,
                tools=request.tools,
                tool_choice=request.tool_choice,
                include_usage=bool((request.stream_options or {}).get("include_usage")),
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Non-streaming path ---
    try:
        await engine._check_budget()
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc))

    try:
        resp = await engine.query(
            prompt=prompt,
            provider=provider_override,
            model=model_override,
            system_prompt=system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
            history=history,
            tools=request.tools,
            tool_choice=request.tool_choice,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        logger.error("proxy_chat_completions error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    return format_openai_response(
        content=resp.content,
        model=resp.model or request.model,
        provider=resp.provider or "nvhive",
        prompt_tokens=resp.usage.input_tokens if resp.usage else 0,
        completion_tokens=resp.usage.output_tokens if resp.usage else 0,
        finish_reason=resp.finish_reason.value if resp.finish_reason else "stop",
        tool_calls=getattr(resp, "tool_calls", None) or None,
    )


@app.post(
    "/v1/proxy/completions",
    summary="OpenAI-compatible legacy text completions",
    tags=["proxy"],
)
@_resource_pause_response
async def proxy_completions(
    request: _ProxyCompletionsRequest,
    _auth: Any = Depends(require_auth),
):
    """Legacy text completions endpoint (OpenAI v1 style).

    Some older tools (LangChain text-based chains, scripts using the legacy
    ``openai.Completion.create`` API) hit ``/completions`` rather than
    ``/chat/completions``.  This endpoint bridges the gap.
    """
    from nvh.api.proxy import resolve_provider_from_model

    engine = get_engine()

    # Normalise prompt — can be str or list[str]
    prompt_text: str
    if isinstance(request.prompt, list):
        prompt_text = "\n".join(request.prompt)
    else:
        prompt_text = request.prompt

    provider_override, model_override = resolve_provider_from_model(request.model)

    try:
        await engine._check_budget()
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc))

    try:
        resp = await engine.query(
            prompt=prompt_text,
            provider=provider_override,
            model=model_override,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        logger.error("proxy_completions error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    import time as _time
    import uuid as _uuid
    return {
        "id": f"cmpl-{_uuid.uuid4().hex[:24]}",
        "object": "text_completion",
        "created": int(_time.time()),
        "model": resp.model or request.model,
        "choices": [
            {
                "text": resp.content,
                "index": 0,
                "logprobs": None,
                "finish_reason": resp.finish_reason.value if resp.finish_reason else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": resp.usage.input_tokens if resp.usage else 0,
            "completion_tokens": resp.usage.output_tokens if resp.usage else 0,
            "total_tokens": (resp.usage.total_tokens if resp.usage else 0),
        },
    }


@app.get(
    "/v1/proxy/models",
    summary="OpenAI-compatible models list",
    tags=["proxy"],
)
async def proxy_models(
    _auth: Any = Depends(require_auth),
):
    """Return available models in OpenAI's ``GET /v1/models`` format.

    Includes NVHive virtual routing models (``auto``, ``safe``, ``council``,
    ``throwdown``) and the real models exposed by each enabled provider.
    """
    from nvh.api.proxy import build_models_list
    engine = get_engine()
    return build_models_list(engine.registry)


@app.get(
    "/v1/proxy/health",
    summary="Proxy health check for NemoClaw/OpenShell integration",
    tags=["proxy"],
)
async def proxy_health():
    """Health endpoint for external orchestrators (NemoClaw, OpenShell, etc.).

    Returns provider availability, routing status, and supported virtual models
    so NemoClaw can verify this inference provider is alive and capable.

    Open on purpose, like ``/v1/health``: the NemoClaw blueprint and
    ``nvh nemoclaw --test`` poll it with no credential
    (tests/test_api_proxy.py pins it).
    """
    engine = get_engine()
    enabled = engine.registry.list_enabled() if hasattr(engine.registry, "list_enabled") else []

    # Check if local inference is available
    has_local = "ollama" in enabled

    return {
        "status": "ok",
        "provider": "nvhive",
        "version": engine.config.version if hasattr(engine.config, "version") else "1.0.0",
        "engine_initialized": engine._initialized,
        "providers_enabled": len(enabled),
        "providers": list(enabled),
        "has_local_inference": has_local,
        "supported_models": [
            "auto", "safe", "local",
            "council", "council:3", "council:5",
            "throwdown",
        ],
        "features": {
            "smart_routing": True,
            "council_consensus": True,
            "throwdown_analysis": True,
            "privacy_header": True,
            "streaming": True,
            # 0.46 §5: /v1/chat/completions + /v1/completions aliases, native
            # tool calls round-trip, multi-turn history forwarded by default.
            "standard_paths": True,
            "tools": True,
            "history": True,
        },
    }


# ---------------------------------------------------------------------------
# Anthropic/Claude API Proxy  (/v1/anthropic/*)
# ---------------------------------------------------------------------------
# Drop-in replacement for the Anthropic Messages API.
# Set ANTHROPIC_BASE_URL=http://localhost:8000/v1/anthropic in any
# Anthropic SDK client and nvHive handles routing, fallback, and
# cost optimization.
#
# This is the zero-friction migration path for OpenClaw users.
# ---------------------------------------------------------------------------


class AnthropicMessageRequest(BaseModel):
    model: str = "auto"
    messages: list[dict[str, Any]]
    system: str | None = None
    max_tokens: int = Field(default=4096, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False
    metadata: dict[str, Any] | None = None


@app.post(
    "/v1/anthropic/messages",
    summary="Anthropic Messages API proxy",
    tags=["anthropic-proxy"],
)
@_resource_pause_response
async def anthropic_messages(
    request: AnthropicMessageRequest,
    raw_request: Request,
    _auth: Any = Depends(require_auth),
):
    """Anthropic Messages API compatible endpoint.

    Drop-in replacement for https://api.anthropic.com/v1/messages.
    Routes through nvHive's smart router with automatic fallback.

    Model routing:
      "auto" / "nvhive"  -> smart routing
      "claude-*"          -> Anthropic provider
      "council" / "council:N" -> multi-model consensus
      "throwdown"         -> two-pass deep analysis
      Any other model     -> nvHive routes to best provider
    """
    from nvh.api.proxy import (
        anthropic_messages_to_nvhive,
        anthropic_stream_generator,
        format_anthropic_response,
        is_throwdown_model,
        parse_council_model,
        resolve_provider_from_model,
    )

    engine = get_engine()
    prompt, system_prompt = anthropic_messages_to_nvhive(
        request.messages, request.system,
    )

    if not prompt:
        raise HTTPException(
            status_code=400,
            detail="No user message content found.",
        )

    # Check for council/throwdown virtual models
    council_size = parse_council_model(request.model)
    is_throwdown = is_throwdown_model(request.model)

    if request.stream and not council_size and not is_throwdown:
        provider_override, model_override = (
            resolve_provider_from_model(request.model)
        )
        return StreamingResponse(
            anthropic_stream_generator(
                engine=engine,
                prompt=prompt,
                provider_override=provider_override,
                model_override=model_override,
                system_prompt=system_prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                requested_model=request.model,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming (or council/throwdown)
    try:
        if council_size:
            result = await engine.run_council(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                auto_agents=True,
                num_agents=council_size,
            )
            content = (
                result.synthesis.content
                if result.synthesis
                else "Council produced no synthesis."
            )
            return format_anthropic_response(
                content=content,
                model=f"council({council_size})",
                provider="council",
                input_tokens=result.total_usage.input_tokens,
                output_tokens=result.total_usage.output_tokens,
            )

        if is_throwdown:
            result = await engine.run_council(
                prompt=prompt,
                auto_agents=True,
                strategy="throwdown",
                system_prompt=system_prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            return format_anthropic_response(
                content=result.synthesis.content if result.synthesis else "Throwdown did not reach quorum.",
                model="throwdown",
                provider="nvhive-throwdown",
                input_tokens=result.total_usage.input_tokens,
                output_tokens=result.total_usage.output_tokens,
            )

        # Standard single query with smart routing
        provider_override, model_override = (
            resolve_provider_from_model(request.model)
        )
        resp = await engine.query(
            prompt=prompt,
            provider=provider_override,
            model=model_override,
            system_prompt=system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        return format_anthropic_response(
            content=resp.content,
            model=resp.model,
            provider=resp.provider,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "type": "api_error",
                "message": f"nvHive routing error: {type(exc).__name__}",
            },
        )


# ---------------------------------------------------------------------------
# Standard paths  (/v1/chat/completions, /v1/completions, /v1/anthropic/v1/messages)
# ---------------------------------------------------------------------------
# ``OPENAI_BASE_URL=http://127.0.0.1:8000/v1`` and
# ``ANTHROPIC_BASE_URL=http://127.0.0.1:8000/v1/anthropic`` now resolve: the
# OpenAI SDKs append ``/chat/completions`` / ``/completions`` to their base
# URL and the Anthropic SDKs append ``/v1/messages``. Each alias registers the
# decorated handler object itself, so ``Depends(require_auth)`` and the
# ``_resource_pause_response`` mapping carry over unchanged; ``/v1/proxy/*``
# and ``/v1/anthropic/messages`` stay. ``GET /v1/models`` keeps the nvHive
# envelope — the OpenAI-shaped list is ``/v1/proxy/models``.
# ---------------------------------------------------------------------------

app.add_api_route(
    "/v1/chat/completions",
    proxy_chat_completions,
    methods=["POST"],
    summary="OpenAI-compatible chat completions (standard path)",
    tags=["proxy"],
)
app.add_api_route(
    "/v1/completions",
    proxy_completions,
    methods=["POST"],
    summary="OpenAI-compatible legacy text completions (standard path)",
    tags=["proxy"],
)
app.add_api_route(
    "/v1/anthropic/v1/messages",
    anthropic_messages,
    methods=["POST"],
    summary="Anthropic Messages API proxy (SDK base-URL path)",
    tags=["anthropic-proxy"],
)

# ---------------------------------------------------------------------------
# Routers  (nvh/api/routes/*, one module per surface; 0.46)
# ---------------------------------------------------------------------------
# Every route in these routers takes ``require_auth`` from ``nvh.api.deps``
# itself, so mounting one here changes nothing about who may call it.
# ``outputs``: GET /v1/outputs/images/{scope}/{filename} (generated images).
# ``vault_notes``: GET /v1/vault/notes, GET/DELETE /v1/vault/notes/{id}.
# ``schedules``: the seven /v1/schedules routes (list with the runner's lock
# status and unattended tool roster, create, read, patch, delete, run now,
# run log); the loop that runs them is the lifespan's ``_start_scheduler``.
# ``voice``: POST /v1/voice/transcribe, GET /v1/voice/status, POST
# /v1/voice/download (the ``voice-model-download`` job), POST /v1/voice/speak.
# ---------------------------------------------------------------------------

app.include_router(_outputs_routes.router)
app.include_router(_vault_notes_routes.router)
app.include_router(_schedules_routes.router)
app.include_router(_voice_routes.router)


# ---------------------------------------------------------------------------
# Integrations API  (/v1/integrations/*)
# ---------------------------------------------------------------------------

@app.get(
    "/v1/integrations/scan",
    summary="Scan for installed AI platforms",
    tags=["integrations"],
)
async def integrations_scan(_auth: Any = Depends(require_auth)):
    """Detect installed AI platforms and their connection status."""
    from nvh.integrations.diagnostics.detector import detect_platforms

    platforms = detect_platforms()
    results = []
    for p in platforms:
        results.append({
            "name": p.name,
            "display_name": p.display_name,
            "detected": p.detected,
            "already_configured": p.already_configured,
            "detection_method": p.detection_method,
            "config_path": p.config_path,
            "integration_type": p.integration_type,
            "notes": p.notes,
        })

    return _response_envelope({
        "platforms": results,
        "detected_count": sum(1 for p in platforms if p.detected),
        "configured_count": sum(
            1 for p in platforms if p.already_configured
        ),
        "total_count": len(platforms),
    })


class _ConnectRequest(BaseModel):
    platform: str
    host: str = "127.0.0.1"
    port: int = 8000


@app.post(
    "/v1/integrations/connect",
    summary="Connect nvHive to a platform",
    tags=["integrations"],
)
async def integrations_connect(
    request: _ConnectRequest,
    _auth: Any = Depends(require_auth),
):
    """Register nvHive with a detected platform."""
    from nvh.integrations.diagnostics.detector import (
        register_claude_code,
        register_claude_desktop,
        register_cursor,
        register_nemoclaw,
        register_openclaw,
    )

    handlers = {
        "nemoclaw": lambda: register_nemoclaw(
            request.host, request.port
        ),
        "openclaw": lambda: register_openclaw(),
        "claude_code": lambda: register_claude_code(),
        "cursor": lambda: register_cursor(),
        "claude_desktop": lambda: register_claude_desktop(),
    }

    handler = handlers.get(request.platform)
    if not handler:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown platform: {request.platform}",
        )

    success, message = handler()
    return _response_envelope({
        "platform": request.platform,
        "success": success,
        "message": message,
    })


class _ConnectAllRequest(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


@app.post(
    "/v1/integrations/connect-all",
    summary="Auto-connect all detected platforms",
    tags=["integrations"],
)
async def integrations_connect_all(
    request: _ConnectAllRequest,
    _auth: Any = Depends(require_auth),
):
    """Scan and connect all detected platforms in one call."""
    from nvh.integrations.diagnostics.detector import (
        detect_platforms,
        register_claude_code,
        register_claude_desktop,
        register_cursor,
        register_nemoclaw,
        register_openclaw,
    )

    handlers = {
        "nemoclaw": lambda: register_nemoclaw(
            request.host, request.port
        ),
        "openclaw": lambda: register_openclaw(),
        "claude_code": lambda: register_claude_code(),
        "cursor": lambda: register_cursor(),
        "claude_desktop": lambda: register_claude_desktop(),
    }

    platforms = detect_platforms()
    results = []

    for p in platforms:
        if not p.detected or p.already_configured:
            results.append({
                "platform": p.name,
                "display_name": p.display_name,
                "action": "skipped",
                "reason": (
                    "already configured" if p.already_configured
                    else "not detected"
                ),
                "success": p.already_configured,
            })
            continue

        handler = handlers.get(p.name)
        if handler:
            success, message = handler()
            results.append({
                "platform": p.name,
                "display_name": p.display_name,
                "action": "connected" if success else "failed",
                "message": message,
                "success": success,
            })

    connected = sum(1 for r in results if r["success"])
    return _response_envelope({
        "results": results,
        "connected": connected,
        "total": len(results),
    })


# ---------------------------------------------------------------------------
# Quota Info API  (/v1/quota/*)
# ---------------------------------------------------------------------------

@app.get(
    "/v1/quota/{provider_name}",
    summary="Get quota and rate limit info for a provider",
    tags=["quota"],
)
async def get_provider_quota(provider_name: str, _auth: None = Depends(require_auth)):
    """Return quota details, rate limits, reset times, and upgrade links."""
    from nvh.providers.quota_info import get_quota_info

    info = get_quota_info(provider_name)
    return _response_envelope({
        "provider": info.provider,
        "tier": info.tier,
        "limit": info.limit_description,
        "reset": info.reset_hint,
        "upgrade_url": info.upgrade_url,
        "upgrade_hint": info.upgrade_hint,
    })


@app.get(
    "/v1/quota",
    summary="Get quota info for all configured providers",
    tags=["quota"],
)
async def get_all_quotas(_auth: None = Depends(require_auth)):
    """Return quota details for every enabled provider."""
    from nvh.providers.quota_info import get_quota_info

    engine = get_engine()
    enabled = (
        engine.registry.list_enabled()
        if hasattr(engine.registry, "list_enabled")
        else []
    )

    quotas = []
    for name in enabled:
        info = get_quota_info(name)
        quotas.append({
            "provider": info.provider,
            "tier": info.tier,
            "limit": info.limit_description,
            "reset": info.reset_hint,
            "upgrade_url": info.upgrade_url,
            "upgrade_hint": info.upgrade_hint,
        })

    return _response_envelope({"quotas": quotas})
