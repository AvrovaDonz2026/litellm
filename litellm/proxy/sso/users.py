import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import read_email_verified
from litellm.repositories.user_repository import NewUserDefaults, UserRepository
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

_TEAM_MARKER: Final = "oidc_default_team_id"


def verified_email(claims: Mapping[str, object]) -> str | None:
    value: Final = claims.get("email")
    if read_email_verified(claims.get("email_verified")) is not True or not isinstance(value, str):
        return None
    email: Final = value.strip().lower()
    local, _, domain = email.partition("@")
    if not local or not domain or "@" in domain:
        return None
    if len(email) > 320 or not email.isprintable() or " " in email:
        return None
    return email


def _initial_budget() -> float:
    try:
        budget: Final = float(os.getenv("OIDC_INITIAL_BUDGET", ""))
    except ValueError as error:
        raise HTTPException(500, "OIDC_INITIAL_BUDGET must be a number") from error
    if not math.isfinite(budget) or budget < 0:
        raise HTTPException(500, "OIDC_INITIAL_BUDGET must be finite and non-negative")
    return budget


def _role(claims: Mapping[str, object]) -> str:
    admin: Final = os.getenv("OIDC_ADMIN_GROUP", "").strip()
    groups: Final = claims.get("groups")
    entries: Final = groups.split(",") if isinstance(groups, str) else as_object_list(groups) or ()
    if admin and any(isinstance(g, str) and g.strip() == admin for g in entries):
        return LitellmUserRoles.PROXY_ADMIN.value
    return LitellmUserRoles.INTERNAL_USER.value


async def provision_user(claims: Mapping[str, object]) -> LiteLLM_UserTable:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
    from litellm.proxy.management_helpers.team_membership_add import add_team_member
    from litellm.redis.stores.auth_cache import AuthObject

    issuer, subject = claims.get("iss"), claims.get("sub")
    if not all(isinstance(value, str) and value.strip() for value in (issuer, subject)):
        raise HTTPException(400, "OIDC issuer and subject are required")
    client: Final = proxy_server.prisma_client
    if client is None:
        raise HTTPException(503, "OIDC requires a connected database")
    identity: Final = json.dumps([issuer, subject], separators=(",", ":")).encode()
    user_id: Final = "oidc-" + hashlib.sha256(identity).hexdigest()
    role: Final = _role(claims)
    email: Final = verified_email(claims)
    repo: Final = UserRepository(client, use_writer=True)
    existing: Final = await repo.find_by_id(user_id)
    user: Final = (
        existing
        or (
            await repo.insert_for_auth(
                user_id,
                sso_user_id=user_id,
                user_email=email,
                links_any_user=False,
                defaults=NewUserDefaults(user_role=role, max_budget=_initial_budget()),
                budget_reset_at=None,
                budget_limits_json=None,
            )
        ).user
    )
    if user is None:
        raise HTTPException(503, "OIDC user could not be provisioned")
    if user.sso_user_id != user_id:
        raise HTTPException(403, "OIDC identity conflicts with an existing account")

    metadata: Final = as_str_mapping(attribute_or_none(user, "metadata")) or {}
    team: Final = os.getenv("OIDC_DEFAULT_TEAM_ID", "").strip() if _TEAM_MARKER not in metadata else ""
    if team and team not in user.teams:
        await add_team_member(
            prisma_client=client,
            user_api_key_cache=proxy_server.user_api_key_cache,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            litellm_proxy_admin_name=proxy_server.litellm_proxy_admin_name,
            user_id=user_id,
            team_id=team,
        )
    change_email: Final = (
        email and email != user.user_email and not await repo.email_belongs_to_another_user(email, user_id)
    )
    if not team and not change_email and role == user.user_role:
        return user
    updated: Final = await repo.update_user(
        user_id,
        user_role=role if role != user.user_role else None,
        user_email=email if change_email else None,
        metadata={**metadata, _TEAM_MARKER: team} if team else None,
    )
    if updated is None:
        raise HTTPException(503, "OIDC user could not be updated")
    await evict_and_broadcast(
        cache_keys=(AuthObject.user(user_id).key,), user_api_key_cache=proxy_server.user_api_key_cache
    )
    return updated
