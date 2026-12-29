import hashlib
import json
from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import email_belongs_to_another_user, read_email_verified
from litellm.proxy.sso import OIDCSettings, nested_claim_value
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


def groups_from_claims(claims: Mapping[str, object], field: str = "groups") -> frozenset[str]:
    groups: Final = nested_claim_value(claims, field)
    entries: Final = groups.split(",") if isinstance(groups, str) else as_object_list(groups) or ()
    return frozenset(group.strip() for group in entries if isinstance(group, str) and group.strip())


def _role(settings: OIDCSettings, user_id: str, groups: frozenset[str], stored: str | None) -> str:
    if user_id == settings.proxy_admin_id:
        return LitellmUserRoles.PROXY_ADMIN.value
    if not settings.admin_group or stored not in (None, "internal_user", "proxy_admin"):
        return stored or LitellmUserRoles.INTERNAL_USER.value
    if settings.admin_group in groups:
        return LitellmUserRoles.PROXY_ADMIN.value
    return LitellmUserRoles.INTERNAL_USER.value


async def _default_team(user_id: str, team_id: str) -> None:
    from litellm.proxy._types import Member, ProxyErrorTypes, ProxyException, TeamMemberAddRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    try:
        await team_member_add(
            data=TeamMemberAddRequest(team_id=team_id, member=Member(user_id=user_id, role="user")),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    except ProxyException as error:
        if error.type != ProxyErrorTypes.team_member_already_in_team:
            raise


async def provision_user(
    claims: Mapping[str, object], settings: OIDCSettings, *, group_field: str = "groups"
) -> LiteLLM_UserTable:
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
    repo: Final = UserRepository(client, use_writer=True)
    existing: Final = await repo.find_by_id(user_id)
    email: Final = verified_email(claims)
    available_email: Final = (
        email
        if email
        and (existing is None or email != existing.user_email)
        and not await email_belongs_to_another_user(client, email, user_id, use_writer=True)
        else None
    )
    groups: Final = groups_from_claims(claims, group_field)
    if existing is None:
        budget: Final = settings.initial_budget
        if budget is None:
            raise HTTPException(503, "OIDC_INITIAL_BUDGET is required for a new user")
        user: Final = await repo.create_sso_user_if_absent(
            user_id, available_email, _role(settings, user_id, groups, None), budget
        )
    else:
        user = existing
    if user is None:
        raise HTTPException(503, "OIDC user could not be created")
    if user.sso_user_id != user_id:
        raise HTTPException(403, "OIDC identity conflicts with an existing account")

    role: Final = _role(settings, user_id, groups, user.user_role)
    metadata: Final = as_str_mapping(attribute_or_none(user, "metadata")) or {}
    team: Final = settings.default_team_id if _TEAM_MARKER not in metadata else ""
    if team and team not in user.teams:
        await _default_team(user_id=user_id, team_id=team)
    change_email: Final = available_email is not None and available_email != user.user_email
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
