import hmac
import os
from collections.abc import Mapping
from typing import Final, Protocol
from urllib.parse import urlsplit

import httpx2
from authlib.integrations.starlette_client import OAuthError, StarletteIntegration, StarletteOAuth2App
from authlib.oidc.discovery import get_well_known_url
from fastapi import HTTPException, Request, Response
from itsdangerous import BadData, URLSafeTimedSerializer
from pydantic import BaseModel, ConfigDict, TypeAdapter
from starlette.responses import RedirectResponse

STATE_COOKIE_NAME: Final = "oidc_state"
_TTL: Final = 300
_ALGORITHMS: Final = frozenset("RS256 RS384 RS512 ES256 ES384 ES512 PS256 PS384 PS512".split())
_CLAIMS: Final = TypeAdapter(Mapping[str, object])


class _Provider(Protocol):
    async def create_authorization_url(self, *, redirect_uri: str) -> object: ...
    async def fetch_access_token(self, *, redirect_uri: str, code: str, code_verifier: str) -> Mapping[str, object]: ...
    async def parse_id_token(self, token: Mapping[str, object], nonce: str, *, leeway: int) -> object: ...


class _Flow(BaseModel):
    model_config = ConfigDict(frozen=True)
    state: str
    nonce: str
    code_verifier: str


class _Authorization(_Flow):
    url: str


def _https(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url: Final = urlsplit(value)
        return url.scheme == "https" and bool(url.hostname) and url.username is None and not url.fragment
    except ValueError:
        return False


def _settings() -> tuple[str, str, str, str]:
    issuer: Final = os.getenv("OIDC_ISSUER", "")
    redirect: Final = os.getenv("OIDC_REDIRECT_URI", "")
    client: Final = os.getenv("OIDC_CLIENT_ID", "")
    secret: Final = os.getenv("OIDC_CLIENT_SECRET", "")
    if not client or not secret or not all(_https(url) and not urlsplit(url).query for url in (issuer, redirect)):
        raise HTTPException(500, "OIDC is not configured")
    if not urlsplit(redirect).path:
        raise HTTPException(500, "OIDC callback path is required")
    return issuer, redirect, client, secret


async def _provider(issuer: str, client: str, secret: str) -> _Provider:
    app: Final = StarletteOAuth2App(
        StarletteIntegration("oidc"),
        name="oidc",
        client_id=client,
        client_secret=secret,
        server_metadata_url=get_well_known_url(issuer, external=True),
        client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256", "timeout": 10},
    )
    try:
        metadata: Final = await app.load_server_metadata()
    except (httpx2.HTTPError, ValueError, OAuthError) as error:
        raise HTTPException(502, "OIDC provider unavailable") from error
    endpoints: Final = ("authorization_endpoint", "token_endpoint", "jwks_uri")
    if metadata.get("issuer") != issuer or not all(_https(metadata.get(key)) for key in endpoints):
        raise HTTPException(502, "Invalid OIDC discovery document")
    declared: Final[object] = metadata.get("id_token_signing_alg_values_supported", ["RS256"])
    allowed: Final = [alg for alg in _ALGORITHMS if isinstance(declared, list) and alg in declared]
    if not allowed:
        raise HTTPException(502, "No supported ID token signing algorithm")
    metadata["id_token_signing_alg_values_supported"] = allowed
    return app


async def login(request: Request) -> Response:
    issuer, redirect, client, secret = _settings()
    app: Final = await _provider(issuer, client, secret)
    authorization: Final = _Authorization.model_validate(await app.create_authorization_url(redirect_uri=redirect))
    response: Final = RedirectResponse(authorization.url, status_code=302)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    signer: Final = URLSafeTimedSerializer(secret, salt="litellm-oidc")
    response.set_cookie(
        STATE_COOKIE_NAME,
        signer.dumps(authorization.model_dump(exclude={"url"})),
        max_age=_TTL,
        path=urlsplit(redirect).path,
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


async def verified_claims(request: Request) -> Mapping[str, object]:
    issuer, redirect, client, secret = _settings()
    query: Final = request.query_params
    if "error" in query:
        raise HTTPException(401, "OIDC authentication failed")
    code, state = query.get("code"), query.get("state")
    if not code or not state:
        raise HTTPException(400, "Invalid OIDC callback")
    signer: Final = URLSafeTimedSerializer(secret, salt="litellm-oidc")
    try:
        flow: Final = _Flow.model_validate(signer.loads(request.cookies.get(STATE_COOKIE_NAME, ""), max_age=_TTL))
    except (BadData, ValueError) as error:
        raise HTTPException(401, "Invalid or expired OIDC state") from error
    if not state.isascii() or not hmac.compare_digest(state, flow.state):
        raise HTTPException(400, "Invalid OIDC state")
    app: Final = await _provider(issuer, client, secret)
    try:
        token: Final = await app.fetch_access_token(redirect_uri=redirect, code=code, code_verifier=flow.code_verifier)
        claims: Final = await app.parse_id_token(token, flow.nonce, leeway=60)
        return _CLAIMS.validate_python(claims)
    except (OAuthError, ValueError, httpx2.HTTPError, KeyError) as error:
        raise HTTPException(401, "OIDC authentication failed") from error
