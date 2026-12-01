"""Users mode end to end: register, log in, use the token, with the real hasher.

Two defects made per-user tokens unusable in 0.47.0 and nothing covered the
path, because every auth test either stopped at the register call or stubbed
the hasher:

- passlib 1.7.4 cannot hash once bcrypt 5 is installed (what a fresh install
  resolves): ``hash_password`` raised ``ValueError``, so ``POST
  /v1/auth/register`` answered 409 and ``POST /v1/auth/login`` 500;
- ``get_user_by_token`` compared the token's expiry, which SQLite returns
  without a zone, with an aware "now" (``TypeError``), so every request that
  carried a login token was a 500.

The engine double and the lifespan-less app are the ones tests/test_auth.py
and tests/test_api_auth_hardening.py use.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import bcrypt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

import nvh.api.server as server_module
import nvh.auth.auth as auth_module
from nvh.api.server import app
from nvh.auth.models import APIToken
from nvh.config.settings import (
    BudgetConfig,
    CacheConfig,
    CouncilConfig,
    CouncilModeConfig,
    DefaultsConfig,
    ProviderConfig,
    RoutingConfig,
)
from nvh.core.engine import Engine
from nvh.providers.base import CompletionResponse, HealthStatus, ModelInfo, Usage
from nvh.providers.registry import ProviderRegistry
from nvh.storage.repository import get_session

# The owner's own browser on the machine nvHive runs on (open-mode registration
# is allowed from there only).
LOOPBACK = {"base_url": "http://127.0.0.1:8000", "client": ("127.0.0.1", 50000)}
PASSWORD = "correct-horse-battery"


class _Provider:
    name = "alpha"

    async def complete(self, messages, model=None, **kwargs):
        return CompletionResponse(
            content="ok", model=model or "m", provider="alpha",
            usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
            cost_usd=Decimal("0"), latency_ms=1,
        )

    async def list_models(self):
        return [ModelInfo(model_id="m", provider="alpha")]

    async def health_check(self):
        return HealthStatus(provider="alpha", healthy=True, latency_ms=1)

    def estimate_tokens(self, text):
        return max(1, len(text) // 4)


def _engine() -> Engine:
    config = CouncilConfig(
        defaults=DefaultsConfig(provider="alpha", model="m"),
        providers={"alpha": ProviderConfig(enabled=True, default_model="m")},
        council=CouncilModeConfig(quorum=1, timeout=5, default_weights={"alpha": 1.0}, synthesis_provider="alpha"),
        routing=RoutingConfig(), budget=BudgetConfig(),
        cache=CacheConfig(enabled=False, ttl_seconds=1, max_size=1),
    )
    registry = ProviderRegistry()
    registry.register("alpha", _Provider())
    engine = Engine(config=config, registry=registry)
    engine._initialized = True
    engine._context_files = []
    return engine


@pytest.fixture()
def client(sync_db, monkeypatch):
    """A loopback client on an open-mode API with an empty users table and the REAL hasher."""
    monkeypatch.delenv("HIVE_API_KEY", raising=False)
    monkeypatch.delenv("NVH_API_BIND_HOST", raising=False)
    monkeypatch.setitem(app.state._state, "bind_host", None)
    original = server_module._engine
    server_module._engine = _engine()
    server_module._auth_attempts.clear()
    yield TestClient(app, **LOOPBACK)
    server_module._engine = original
    server_module._auth_attempts.clear()


# ---------------------------------------------------------------------------
# The hasher
# ---------------------------------------------------------------------------


def test_a_password_hashes_and_verifies_with_the_installed_bcrypt() -> None:
    hashed = auth_module.hash_password(PASSWORD)
    assert hashed.startswith("$2")
    assert auth_module.verify_password(PASSWORD, hashed) is True
    assert auth_module.verify_password(PASSWORD + "x", hashed) is False


def test_a_hash_written_by_passlib_still_verifies() -> None:
    """Same ``$2b$12$`` format: an account created before the change keeps its password."""
    legacy = bcrypt.hashpw(b"from-before", bcrypt.gensalt(rounds=12)).decode("ascii")
    assert auth_module.verify_password("from-before", legacy) is True


def test_a_password_longer_than_72_bytes_keeps_working() -> None:
    """bcrypt reads 72 bytes; passlib cut the rest off silently and bcrypt 5 refuses it. The cut is kept."""
    long_password = "p" * 100
    hashed = auth_module.hash_password(long_password)
    assert auth_module.verify_password(long_password, hashed) is True
    assert auth_module.verify_password("p" * 72, hashed) is True  # the documented bcrypt limit, not a new hole
    assert auth_module.verify_password("p" * 71, hashed) is False


@pytest.mark.parametrize("stored", ["", "plain$secret", "$2b$12$tooshort", "not a hash at all"])
def test_a_row_that_is_not_a_bcrypt_hash_is_no_match_never_an_error(stored: str) -> None:
    assert auth_module.verify_password("secret", stored) is False


# ---------------------------------------------------------------------------
# Register -> login -> the token is admitted
# ---------------------------------------------------------------------------


def _register_and_login(client: TestClient, username: str = "owner") -> str:
    created = client.post("/v1/auth/register", json={"username": username, "password": PASSWORD})
    assert created.status_code == 201, created.text
    server_module._auth_attempts.clear()
    logged_in = client.post("/v1/auth/login", json={"username": username, "password": PASSWORD})
    assert logged_in.status_code == 200, logged_in.text
    token = logged_in.json()["data"]["token"]
    assert token.startswith("hive_")
    return token


def test_a_login_token_is_admitted_and_names_its_user(client: TestClient, monkeypatch) -> None:
    token = _register_and_login(client)
    bearer = {"Authorization": f"Bearer {token}"}
    # The request that was a 500: any route, carrying the login token.
    answered = client.get("/v1/budget/status", headers=bearer)
    assert answered.status_code == 200, answered.text
    me = client.get("/v1/auth/me", headers=bearer)
    assert me.status_code == 200 and me.json()["data"]["username"] == "owner"
    # On a keyed API the token is a credential in its own right (SECURITY.md:
    # per-user tokens are checked before the key): no key, still admitted.
    monkeypatch.setenv("HIVE_API_KEY", "k-for-login-token")
    assert client.get("/v1/budget/status").status_code == 401
    assert client.get("/v1/budget/status", headers=bearer).status_code == 200


def test_a_wrong_password_is_401_not_500(client: TestClient) -> None:
    _register_and_login(client)
    server_module._auth_attempts.clear()
    refused = client.post("/v1/auth/login", json={"username": "owner", "password": "nope"})
    assert refused.status_code == 401, refused.text


def test_an_expired_login_token_is_refused(client: TestClient, monkeypatch) -> None:
    token = _register_and_login(client)
    # Keyed, so that "no valid credential" is a 401 rather than open mode's welcome.
    monkeypatch.setenv("HIVE_API_KEY", "k-for-login-token")
    assert client.get("/v1/budget/status", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    async def expire() -> None:
        async with get_session() as session:
            await session.execute(
                update(APIToken)
                .where(APIToken.token_hash == auth_module.hash_token(token))
                .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
            )
            await session.commit()

    asyncio.run(expire())
    assert asyncio.run(auth_module.get_user_by_token(token)) is None
    refused = client.get("/v1/budget/status", headers={"Authorization": f"Bearer {token}"})
    assert refused.status_code == 401, refused.text


def test_get_user_by_token_reads_a_naive_expiry_as_utc(client: TestClient) -> None:
    """The comparison itself: a stored expiry comes back without a zone and must not raise."""
    token = _register_and_login(client)
    user = asyncio.run(auth_module.get_user_by_token(token))
    assert user is not None and user.username == "owner"
