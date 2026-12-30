import os
from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


def is_oidc_enabled() -> bool:
    return bool(os.getenv("OIDC_ISSUER", "").strip())


def is_oidc_required() -> bool:
    return os.getenv("LITELLM_REQUIRE_OIDC", "").strip().lower() in {"1", "true", "yes"}


def is_https_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url: Final = urlsplit(value)
        return (
            url.scheme == "https"
            and bool(url.hostname)
            and url.username is None
            and not url.fragment
            and url.port != 0
            and not any(c.isspace() for c in value)
        )
    except ValueError:
        return False


class OIDCSettings(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    issuer: str
    redirect_uri: str
    client_id: str = Field(min_length=1)
    client_secret: str = Field(min_length=1, repr=False)

    initial_budget: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    scope: str = "openid email profile"
    groups_claim: str = "groups"
    admin_group: str = ""
    default_team_id: str = ""
    proxy_admin_id: str = ""

    @field_validator("scope")
    @classmethod
    def validate_scope(cls, value: str) -> str:
        normalized: Final = " ".join(value.split())
        if "openid" not in normalized.split():
            raise ValueError("Expected an OIDC scope containing openid")
        return normalized

    @field_validator("issuer", "redirect_uri")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if not is_https_url(value) or urlsplit(value).query:
            raise ValueError("Expected an HTTPS URL without a query or fragment")
        return value

    @field_validator("redirect_uri")
    @classmethod
    def validate_callback(cls, value: str) -> str:
        if not urlsplit(value).path.endswith("/sso/callback"):
            raise ValueError("Expected a callback path")
        return value

    @property
    def cookie_path(self) -> str:
        return urlsplit(self.redirect_uri).path

    @property
    def public_base_url(self) -> str:
        return self.redirect_uri.removesuffix("/sso/callback").rstrip("/")


def oidc_settings() -> OIDCSettings | tuple[str, ...]:
    try:
        return OIDCSettings.model_validate(
            dict(
                issuer=os.getenv("OIDC_ISSUER", "").strip(),
                redirect_uri=os.getenv("OIDC_REDIRECT_URI", "").strip(),
                client_id=os.getenv("OIDC_CLIENT_ID", "").strip(),
                client_secret=os.getenv("OIDC_CLIENT_SECRET", "").strip(),
                initial_budget=os.getenv("OIDC_INITIAL_BUDGET", "").strip() or None,
                scope=os.getenv("OIDC_SCOPE", "").strip() or "openid email profile",
                groups_claim=os.getenv("OIDC_GROUPS_CLAIM", "").strip() or "groups",
                admin_group=os.getenv("OIDC_ADMIN_GROUP", "").strip(),
                default_team_id=os.getenv("OIDC_DEFAULT_TEAM_ID", "").strip(),
                proxy_admin_id=os.getenv("PROXY_ADMIN_ID", "").strip(),
            )
        )
    except ValidationError as error:
        return tuple(dict.fromkeys(f"OIDC_{str(item['loc'][0]).upper()}" for item in error.errors(include_input=False)))


def require_oidc_settings() -> OIDCSettings:
    settings: Final = oidc_settings()
    if isinstance(settings, tuple):
        raise HTTPException(503, "Missing or invalid OIDC settings: " + ", ".join(settings))
    return settings


def oidc_readiness_errors() -> tuple[str, ...]:
    settings: Final = oidc_settings()
    if isinstance(settings, tuple):
        return settings
    return ("OIDC_INITIAL_BUDGET",) if settings.initial_budget is None else ()


def nested_claim_value(data: Mapping[str, object], claim_path: str) -> object:
    """Resolve a dot-notation claim path against an SSO result dict.

    Unlike ``get_nested_value``, this does not strip a leading ``metadata.``
    prefix, since OIDC claims may legitimately use ``metadata`` as a top-level
    key.
    """
    if not claim_path:
        return None
    if claim_path in data:
        return data[claim_path]
    placeholder: Final = "\x00"
    parts = claim_path.replace("\\.", placeholder).split(".")
    parts = [p.replace(placeholder, ".") for p in parts]
    current: object = data
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current
