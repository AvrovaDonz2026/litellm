import asyncio
import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic
from typing import Final, Protocol

import httpx2
from authlib.integrations.starlette_client import OAuthError, StarletteIntegration, StarletteOAuth2App
from authlib.oidc.discovery import get_well_known_url
from fastapi import HTTPException, Request, Response
from itsdangerous import BadData, URLSafeTimedSerializer
from pydantic import BaseModel, ConfigDict, TypeAdapter
from starlette.responses import RedirectResponse

from litellm.proxy.sso import OIDCSettings, is_https_url, require_oidc_settings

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
    cli_login_id: str | None = None
    user_code: str | None = None


@dataclass(frozen=True, slots=True)
class VerifiedLogin:
    claims: Mapping[str, object]
    cli_login_id: str | None = None
    user_code: str | None = None


class _Authorization(_Flow):
    url: str


async def _discover(settings: OIDCSettings) -> _Provider:
    app: Final = StarletteOAuth2App(
        StarletteIntegration("oidc"),
        name="oidc",
        client_id=settings.client_id,
        client_secret=settings.client_secret,
        server_metadata_url=get_well_known_url(settings.issuer, external=True),
        client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256", "timeout": 10},
    )
    try:
        metadata: Final = await app.load_server_metadata()
    except (httpx2.HTTPError, ValueError, OAuthError) as error:
        raise HTTPException(502, "OIDC provider unavailable") from error
    endpoints: Final = ("authorization_endpoint", "token_endpoint", "jwks_uri")
    if metadata.get("issuer") != settings.issuer or not all(is_https_url(metadata.get(key)) for key in endpoints):
        raise HTTPException(502, "Invalid OIDC discovery document")
    declared: Final[object] = metadata.get("id_token_signing_alg_values_supported", ["RS256"])
    allowed: Final = [alg for alg in _ALGORITHMS if isinstance(declared, list) and alg in declared]
    if not allowed:
        raise HTTPException(502, "No supported ID token signing algorithm")
    app.server_metadata = {**metadata, "id_token_signing_alg_values_supported": allowed}
    return app


class _Discovery:
    def __init__(self, settings: OIDCSettings) -> None:
        self._settings = settings
        self._lock = asyncio.Lock()
        self._app: _Provider | None = None
        self._expires = 0.0

    async def provider(self) -> _Provider:
        async with self._lock:
            if self._app is None or monotonic() >= self._expires:
                self._app = await _discover(self._settings)
                self._expires = monotonic() + _TTL
            return self._app


@lru_cache(maxsize=1)
def _discovery(settings: OIDCSettings) -> _Discovery:
    return _Discovery(settings)


async def login(*, cli_login_id: str | None = None, user_code: str | None = None) -> Response:
    settings: Final = require_oidc_settings()
    app: Final = await _discovery(settings).provider()
    authorization: Final = _Authorization.model_validate(
        await app.create_authorization_url(redirect_uri=settings.redirect_uri)
    )
    response: Final = RedirectResponse(authorization.url, status_code=302)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    signer: Final = URLSafeTimedSerializer(settings.client_secret, salt="litellm-oidc")
    response.set_cookie(
        STATE_COOKIE_NAME,
        signer.dumps(
            {**authorization.model_dump(exclude={"url"}), "cli_login_id": cli_login_id, "user_code": user_code}
        ),
        max_age=_TTL,
        path=settings.cookie_path,
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


async def verified_claims(request: Request, settings: OIDCSettings) -> VerifiedLogin:
    query: Final = request.query_params
    if "error" in query:
        raise HTTPException(401, "OIDC authentication failed")
    code, state = query.get("code"), query.get("state")
    if not code or not state:
        raise HTTPException(400, "Invalid OIDC callback")
    signer: Final = URLSafeTimedSerializer(settings.client_secret, salt="litellm-oidc")
    try:
        flow: Final = _Flow.model_validate(signer.loads(request.cookies.get(STATE_COOKIE_NAME, ""), max_age=_TTL))
    except (BadData, ValueError) as error:
        raise HTTPException(401, "Invalid or expired OIDC state") from error
    if not state.isascii() or not hmac.compare_digest(state, flow.state):
        raise HTTPException(400, "Invalid OIDC state")
    app: Final = await _discovery(settings).provider()
    try:
        token: Final = await app.fetch_access_token(
            redirect_uri=settings.redirect_uri, code=code, code_verifier=flow.code_verifier
        )
        claims: Final = await app.parse_id_token(token, flow.nonce, leeway=60)
        return VerifiedLogin(_CLAIMS.validate_python(claims), flow.cli_login_id, flow.user_code)
    except (OAuthError, ValueError, httpx2.HTTPError, KeyError) as error:
        raise HTTPException(401, "OIDC authentication failed") from error
