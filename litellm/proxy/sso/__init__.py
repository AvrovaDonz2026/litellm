import os
from typing import Final

_REQUIRED: Final = (
    "OIDC_ISSUER",
    "OIDC_CLIENT_ID",
    "OIDC_CLIENT_SECRET",
    "OIDC_REDIRECT_URI",
    "OIDC_DEFAULT_TEAM_ID",
    "OIDC_INITIAL_BUDGET",
)


def missing_settings() -> tuple[str, ...]:
    return tuple(name for name in _REQUIRED if not os.getenv(name))
