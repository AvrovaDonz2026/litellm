import base64
import hashlib
import secrets
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException, Request

from litellm.constants import LITELLM_CLI_SESSION_TOKEN_PREFIX
from litellm.proxy.sso import require_oidc_settings
from litellm.proxy.sso.oidc import login, verified_claims

ISSUER = "https://provider.test"
CLIENT = "proxy-client"
CALLBACK = "https://proxy.test/sso/callback"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def request(query=None, cookie=None):
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "https",
            "server": ("proxy.test", 443),
            "path": "/sso/callback" if query else "/sso/key/generate",
            "query_string": urlencode(query or {}).encode(),
            "headers": [(b"cookie", f"oidc_state={cookie}".encode())] if cookie else [],
        }
    )


@pytest.fixture
def provider(monkeypatch):
    secret = secrets.token_urlsafe(32)
    for name, value in {
        "ISSUER": ISSUER,
        "CLIENT_ID": CLIENT,
        "CLIENT_SECRET": secret,
        "REDIRECT_URI": CALLBACK,
        "INITIAL_BUDGET": "0",
    }.items():
        monkeypatch.setenv(f"OIDC_{name}", value)
    flow = {}

    async def serve(transport, req):
        if req.url.path == "/.well-known/openid-configuration":
            flow["discoveries"] = flow.get("discoveries", 0) + 1
            document = {
                "issuer": flow.get("discovery_issuer", ISSUER),
                "authorization_endpoint": ISSUER + "/authorize",
                "token_endpoint": flow.get("token_endpoint", ISSUER + "/token"),
                "jwks_uri": ISSUER + "/keys",
                "id_token_signing_alg_values_supported": ["RS256"],
            }
        elif req.url.path == "/keys":
            document = {"keys": [{**jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key(), as_dict=True), "kid": "one"}]}
        elif req.method == "POST" and req.url.path == "/token":
            flow["token_calls"] = flow.get("token_calls", 0) + 1
            form = parse_qs(req.content.decode())
            verifier = form["code_verifier"][0]
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            assert challenge == flow["challenge"]
            assert form["redirect_uri"] == [CALLBACK]
            assert form["code"] == [flow["code"]]
            assert req.headers["Authorization"] == "Basic " + base64.b64encode(f"{CLIENT}:{secret}".encode()).decode()
            claims = {
                "iss": ISSUER,
                "sub": "alice",
                "aud": CLIENT,
                "iat": 1700000000,
                "exp": 4102444800,
                "nonce": flow["nonce"],
                "email": "alice@example.test",
                **flow.get("overrides", {}),
            }
            document = {
                "id_token": jwt.encode(claims, flow.get("key", KEY), algorithm="RS256", headers={"kid": "one"}),
                "access_token": secrets.token_urlsafe(),
                "token_type": "Bearer",
                "expires_in": 3600,
            }
        else:
            raise AssertionError(f"Unexpected provider request {req.method} {req.url.path}")
        return httpx2.Response(200, json=document, headers={"content-type": "application/json"})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", serve)
    return flow


def _params(response):
    location = urlsplit(response.headers["location"])
    assert f"{location.scheme}://{location.netloc}{location.path}" == ISSUER + "/authorize"
    return {key: values[-1] for key, values in parse_qs(location.query).items()}


def _cookie(response):
    jar = SimpleCookie()
    jar.load(response.headers["set-cookie"])
    return jar["oidc_state"]


def _authorize(flow, params):
    flow["nonce"] = params["nonce"]
    flow["challenge"] = params["code_challenge"]
    return params["state"]


async def _callback(code, state, cookie_value, **extra):
    return await verified_claims(
        request(query={"code": code, "state": state, **extra}, cookie=cookie_value), require_oidc_settings()
    )


async def test_login_callback_round_trip_returns_only_validated_id_token_claims(provider):
    response = await login()
    assert response.status_code == 302
    params = _params(response)
    assert params["response_type"] == "code"
    assert params["client_id"] == CLIENT
    assert params["redirect_uri"] == CALLBACK
    assert "openid" in params["scope"].split()
    assert params["code_challenge_method"] == "S256"
    assert len(params["code_challenge"]) >= 43
    assert params["state"] and params["nonce"]

    morsel = _cookie(response)
    assert morsel["path"] == "/sso/callback"
    assert morsel["secure"] is True
    assert morsel["httponly"] is True
    assert morsel["samesite"].lower() == "lax"
    assert 0 < int(morsel["max-age"]) <= 600

    state = _authorize(provider, params)
    code = secrets.token_urlsafe(16)
    provider["code"] = code
    claims = (await _callback(code, state, morsel.value)).claims
    assert claims["sub"] == "alice"
    assert claims["email"] == "alice@example.test"
    assert claims["iss"] == ISSUER
    assert claims["aud"] == CLIENT
    assert claims["nonce"] == params["nonce"]
    assert provider["discoveries"] == 1
    assert "access_token" not in claims
    assert "token_type" not in claims
    assert provider["token_calls"] == 1


async def test_callback_rejects_missing_or_tampered_state_before_token_exchange(provider):
    response = await login()
    params = _params(response)
    state = _authorize(provider, params)
    morsel = _cookie(response)
    value = morsel.value
    tampered = "x" + value

    with pytest.raises(HTTPException):
        await _callback("code", state, tampered)
    assert provider.get("token_calls", 0) == 0

    with pytest.raises(HTTPException):
        await verified_claims(request(query={"code": "code", "state": state}), require_oidc_settings())

    with pytest.raises(HTTPException):
        await _callback("code", "different-state", value)
    assert provider.get("token_calls", 0) == 0


async def test_callback_rejects_provider_error_parameters(provider):
    with pytest.raises(HTTPException):
        await verified_claims(request(query={"error": "access_denied", "state": "state"}), require_oidc_settings())


async def test_login_rejects_discovery_issuer_mismatch(provider):
    provider["discovery_issuer"] = "https://attacker.example"
    with pytest.raises(HTTPException):
        await login()


async def test_login_rejects_insecure_redirect_uri_configuration(provider, monkeypatch):
    monkeypatch.setenv("OIDC_REDIRECT_URI", "http://proxy.test/sso/callback")
    with pytest.raises(HTTPException):
        await login()


async def test_login_rejects_missing_configuration(provider, monkeypatch):
    monkeypatch.delenv("OIDC_CLIENT_SECRET")
    with pytest.raises(HTTPException):
        await login()


async def test_callback_rejects_id_token_with_wrong_nonce(provider):
    response = await login()
    params = _params(response)
    provider["nonce"] = "different-nonce"
    provider["challenge"] = params["code_challenge"]
    code = secrets.token_urlsafe(16)
    provider["code"] = code

    with pytest.raises(HTTPException):
        await _callback(code, params["state"], _cookie(response).value)
    assert provider["token_calls"] == 1


async def test_callback_rejects_id_token_signed_by_untrusted_key(provider):
    response = await login()
    params = _params(response)
    state = _authorize(provider, params)
    provider["key"] = OTHER_KEY
    code = secrets.token_urlsafe(16)
    provider["code"] = code

    with pytest.raises(HTTPException):
        await _callback(code, state, _cookie(response).value)
    assert provider["token_calls"] == 1


async def test_discovery_recovers_on_the_next_login(provider):
    provider["token_endpoint"] = "http://provider.test/token"
    with pytest.raises(HTTPException) as error:
        await login()
    assert error.value.status_code == 502
    del provider["token_endpoint"]
    assert (await login()).status_code == 302
    assert provider["discoveries"] == 2


async def test_cli_login_uses_signed_oidc_flow_with_legacy_provider_configured(
    provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from tests.unit.proxy.auth._user_table import UserTable, prisma_over

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "unused")
    monkeypatch.setenv("DISABLE_ADMIN_UI", "true")
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "")
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setattr(proxy_server, "master_key", secrets.token_urlsafe())
    monkeypatch.setattr(proxy_server, "cli_sso_session_cache", DualCache())
    table = UserTable()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_over(table))
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=proxy_server.app), base_url="https://proxy.test"
    ) as client:
        start = (await client.post("/sso/cli/start")).json()
        login_id = start["login_id"]
        redirect = await client.get("/sso/key/generate", params={"source": "litellm-cli", "key": login_id})
        assert redirect.status_code == 302
        state = _authorize(provider, _params(redirect))
        provider["code"] = secrets.token_urlsafe()
        rejected = await client.get(
            "/sso/callback", params={"code": "invalid", "state": f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:{login_id}"}
        )
        assert rejected.status_code == 400
        assert not table.rows
        response = await client.get("/sso/callback", params={"code": provider["code"], "state": state})
    assert response.status_code == 200
    assert f"/sso/cli/complete/{login_id}" in response.text
    assert len(table.rows) == 1
    assert "token" not in response.cookies


@pytest.mark.parametrize("budget", [None, "-1", "nan", "inf", "bad"])
async def test_oidc_readiness_requires_a_new_user_budget(provider, monkeypatch: pytest.MonkeyPatch, budget: str | None):
    from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured
    from litellm.proxy.management_endpoints.ui_sso import sso_readiness

    if budget is None:
        monkeypatch.delenv("OIDC_INITIAL_BUDGET")
    else:
        monkeypatch.setenv("OIDC_INITIAL_BUDGET", budget)
    assert not is_sso_provider_fully_configured()
    with pytest.raises(HTTPException) as error:
        await sso_readiness()
    assert error.value.status_code == 503
    assert "OIDC_INITIAL_BUDGET" in error.value.detail["invalid_settings"]


async def test_invalid_oidc_configuration_keeps_password_fallback_available(provider, monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured
    from litellm.proxy.management_endpoints.ui_sso import sso_readiness

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "unused")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "unused")
    assert is_sso_provider_fully_configured()
    monkeypatch.setenv("OIDC_REDIRECT_URI", "http://proxy.test/sso/callback")
    assert not is_sso_provider_fully_configured()
    with pytest.raises(HTTPException) as error:
        await sso_readiness()
    assert error.value.status_code == 503
    assert "OIDC_REDIRECT_URI" in error.value.detail["invalid_settings"]


async def test_custom_oidc_scope_is_normalized_and_requires_openid(provider, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.ui_sso import sso_readiness

    monkeypatch.setenv("OIDC_SCOPE", "  openid  email  groups ")
    response = await login()
    assert response.status_code == 302
    assert _params(response)["scope"] == "openid email groups"

    monkeypatch.setenv("OIDC_SCOPE", "email profile")
    with pytest.raises(HTTPException) as login_error:
        await login()
    assert login_error.value.status_code == 503
    assert "OIDC_SCOPE" in str(login_error.value.detail)

    with pytest.raises(HTTPException) as readiness_error:
        await sso_readiness()
    assert readiness_error.value.status_code == 503
    assert "OIDC_SCOPE" in readiness_error.value.detail["invalid_settings"]


def test_oidc_settings_deduplicates_invalid_setting_names(provider, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.sso import oidc_settings

    monkeypatch.setenv("OIDC_REDIRECT_URI", "http://proxy.test")
    errors = oidc_settings()
    assert isinstance(errors, tuple)
    assert errors.count("OIDC_REDIRECT_URI") == 1


@pytest.mark.parametrize(
    ("ui_access_mode", "claims_groups", "expected_status", "expected_role"),
    [
        ("admin_only", {"realm_access": {"roles": ["admins"]}}, 303, "proxy_admin"),
        (
            {"type": "all_proxy_users", "sso_group_jwt_field": "   "},
            {"realm_access": {"roles": ["admins"]}},
            303,
            "proxy_admin",
        ),
        (
            {
                "type": "restricted_sso_group",
                "sso_group_jwt_field": "custom.groups",
                "restricted_sso_group": "allowed",
            },
            {"realm_access": {"roles": ["admins"]}, "custom": {"groups": ["allowed"]}},
            303,
            "internal_user",
        ),
        (
            {
                "type": "restricted_sso_group",
                "sso_group_jwt_field": "custom.groups",
                "restricted_sso_group": "allowed",
            },
            {"realm_access": {"roles": ["admins"]}},
            403,
            None,
        ),
    ],
)
async def test_oidc_groups_claim_resolves_with_string_blank_and_explicit_ui_access_mode(
    provider,
    monkeypatch: pytest.MonkeyPatch,
    ui_access_mode: object,
    claims_groups: dict[str, object],
    expected_status: int,
    expected_role: str | None,
) -> None:
    from unittest.mock import AsyncMock

    from litellm.proxy import proxy_server
    from tests.unit.proxy.auth._user_table import UserTable, prisma_over

    master_key = secrets.token_urlsafe(32)
    monkeypatch.setenv("OIDC_GROUPS_CLAIM", "realm_access.roles")
    monkeypatch.setenv("OIDC_ADMIN_GROUP", "admins")
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "")
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.delenv("PROXY_ADMIN_ID", raising=False)
    monkeypatch.setattr(proxy_server, "master_key", master_key)
    monkeypatch.setattr(proxy_server, "general_settings", {"ui_access_mode": ui_access_mode})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_over(UserTable()))
    monkeypatch.setattr(proxy_server, "generate_key_helper_fn", AsyncMock(return_value={"token": "ui-key"}))
    monkeypatch.setattr("litellm.proxy.common_utils.auth_cache_invalidation_pubsub.evict_and_broadcast", AsyncMock())

    login_response = await login()
    params = _params(login_response)
    state = _authorize(provider, params)
    provider["code"] = secrets.token_urlsafe(16)
    provider["overrides"] = {"email_verified": True, **claims_groups}

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=proxy_server.app),
        base_url="https://proxy.test",
        cookies={"oidc_state": _cookie(login_response).value},
    ) as client:
        response = await client.get("/sso/callback", params={"code": provider["code"], "state": state})

    assert response.status_code == expected_status
    if expected_role is not None:
        session = jwt.decode(response.cookies["token"], master_key, algorithms=["HS256"])
        assert session["user_role"] == expected_role


@pytest.mark.parametrize("raw_flag", ["True", "1", " true ", "yes"])
async def test_health_readiness_honors_truthy_litellm_require_oidc(
    provider, monkeypatch: pytest.MonkeyPatch, raw_flag: str
) -> None:
    from unittest.mock import AsyncMock

    from litellm.proxy import proxy_server
    from litellm.proxy.health_endpoints import _health_endpoints

    monkeypatch.setenv("LITELLM_REQUIRE_OIDC", raw_flag)
    monkeypatch.setattr(proxy_server, "master_key", secrets.token_urlsafe(32))
    monkeypatch.setattr(_health_endpoints, "_resolve_public_readiness_db", AsyncMock(return_value="connected"))

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=proxy_server.app), base_url="https://proxy.test"
    ) as client:
        healthy = await client.get("/health/readiness")
        assert healthy.status_code == 200
        assert healthy.json() == {"status": "healthy", "db": "connected"}

        monkeypatch.delenv("OIDC_INITIAL_BUDGET")
        unhealthy = await client.get("/health/readiness")
        assert unhealthy.status_code == 503
        assert unhealthy.json() == {"status": "unhealthy"}


async def test_cli_sso_start_rejects_invalid_oidc_without_caching_flow(
    provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server

    cache = DualCache()
    monkeypatch.setenv("OIDC_REDIRECT_URI", "http://proxy.test/sso/callback")
    monkeypatch.setattr(proxy_server, "cli_sso_session_cache", cache)

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=proxy_server.app), base_url="https://proxy.test"
    ) as client:
        response = await client.post("/sso/cli/start")

    assert response.status_code == 503
    assert [key for key in cache.in_memory_cache.cache_dict if ":flow:cli-" in key] == []
