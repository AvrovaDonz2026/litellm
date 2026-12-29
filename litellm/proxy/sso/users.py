import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import email_belongs_to_another_user, read_email_verified
from litellm.repositories.user_repository import UserRepository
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


async def _insert_user(
    repo: UserRepository,
    *,
    user_id: str,
    email: str | None,
    role: str,
    max_budget: float,
) -> LiteLLM_UserTable:
    create: Final = {
        "user_id": user_id,
        "sso_user_id": user_id,
        "user_role": role,
        "max_budget": max_budget,
        **({"user_email": email} if email else {}),
    }
    # Restating user_id in the update branch keeps Prisma on INSERT ... ON CONFLICT, so
    # concurrent first logins for one identity return the row that won without overwriting it.
    record: Final = await repo.table.upsert(
        where={"user_id": user_id},
        data={"create": create, "update": {"user_id": user_id}},
    )
    return LiteLLM_UserTable.model_validate(record.model_dump())


async def _default_team(user_id: str, team_id: str) -> None:
    from litellm.proxy._types import Member, TeamMemberAddRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    await team_member_add(
        data=TeamMemberAddRequest(team_id=team_id, member=Member(user_id=user_id, role="user")),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )


async def provision_user(claims: Mapping[str, object]) -> LiteLLM_UserTable:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.auth_cache_invalidation_pubsub import evict_and_broadcast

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
    if existing is None:
        stored_email: Final = (
            email if email is not None and not await email_belongs_to_another_user(client, email, user_id) else None
        )
        user: Final = await _insert_user(
            repo,
            user_id=user_id,
            email=stored_email,
            role=role,
            max_budget=_initial_budget(),
        )
    else:
        user = existing
    if user.sso_user_id != user_id:
        raise HTTPException(403, "OIDC identity conflicts with an existing account")

    metadata: Final = as_str_mapping(attribute_or_none(user, "metadata")) or {}
    team: Final = os.getenv("OIDC_DEFAULT_TEAM_ID", "").strip() if _TEAM_MARKER not in metadata else ""
    if team and team not in user.teams:
        await _default_team(user_id=user_id, team_id=team)
    change_email: Final = (
        email is not None
        and email != user.user_email
        and not await email_belongs_to_another_user(client, email, user_id)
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
    await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=proxy_server.user_api_key_cache)
    return updated
