import asyncio
import json
from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy import proxy_server
from litellm.proxy._types import TeamMemberAddRequest
from litellm.proxy.common_utils import auth_cache_invalidation_pubsub
from litellm.proxy.management_endpoints import team_endpoints
from litellm.proxy.sso import require_oidc_settings
from litellm.proxy.sso.users import provision_user, verified_email
from tests.unit.proxy.auth._user_table import UserTable, prisma_over

_JSON_COLUMNS: Final = frozenset({"metadata", "model_spend", "model_max_budget"})


def _decoded(data: Mapping[str, object]) -> dict[str, object]:
    return {
        key: json.loads(value) if key in _JSON_COLUMNS and isinstance(value, str) else value
        for key, value in data.items()
    }


class _StoredUserTable(UserTable):
    """In-memory user table that keeps every column the provisioning path writes."""

    async def create(self, data: Mapping[str, object], include: object = None) -> LiteLLM_UserTable:
        row: Final = LiteLLM_UserTable.model_validate({**_decoded(data), "organization_memberships": []})
        self.rows.append(row)
        return row

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> LiteLLM_UserTable | None:
        row: Final = await self.find_unique(where)
        if row is None:
            return None
        updated: Final = row.model_copy(update=_decoded(data))
        self.rows[self.rows.index(row)] = updated
        return updated


def _wire(monkeypatch: pytest.MonkeyPatch, table: _StoredUserTable) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_over(table))
    monkeypatch.setattr(proxy_server, "litellm_proxy_admin_name", "master", raising=False)

    async def no_eviction(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(auth_cache_invalidation_pubsub, "evict_and_broadcast", no_eviction)


def _claims(**overrides: object) -> dict[str, object]:
    return {
        "iss": "https://idp.example",
        "sub": "subject-1",
        "email": "Alice@Example.com",
        "email_verified": True,
        **overrides,
    }


def _row(user_id: str, email: str | None, sso_user_id: str | None = None) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id=user_id,
        user_email=email,
        sso_user_id=sso_user_id,
        user_role="internal_user",
        organization_memberships=[],
    )


@pytest.fixture(autouse=True)
def provider_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example")
    monkeypatch.setenv("OIDC_REDIRECT_URI", "https://proxy.example/sso/callback")
    monkeypatch.setenv("OIDC_CLIENT_ID", "test")
    monkeypatch.setenv("OIDC_CLIENT_SECRET", "test")
    monkeypatch.delenv("PROXY_ADMIN_ID", raising=False)


async def _provision(claims: Mapping[str, object]) -> LiteLLM_UserTable:
    return await provision_user(claims, require_oidc_settings())


async def test_verified_email_normalizes_and_rejects_invalid_values() -> None:
    assert verified_email(_claims()) == "alice@example.com"
    assert verified_email(_claims(email_verified="true")) == "alice@example.com"
    assert verified_email(_claims(email_verified=False)) is None
    assert verified_email(_claims(email="alice@example.com", email_verified="false")) is None
    assert verified_email(_claims(email="no-at-sign")) is None
    assert verified_email(_claims(email="a@b@c")) is None
    assert verified_email(_claims(email="alice @example.com")) is None
    assert verified_email(_claims(email="a" * 321 + "@x")) is None


async def test_first_login_provisions_stable_identity_with_initial_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.delenv("OIDC_ADMIN_GROUP", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "12.5")
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    first = await _provision(_claims())
    assert first.user_id == first.sso_user_id
    assert first.user_email == "alice@example.com"
    assert first.user_role == "internal_user"
    assert first.max_budget == 12.5

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "99")
    second = await _provision(_claims())
    assert second.user_id == first.user_id
    assert second.max_budget == 12.5
    assert len(table.rows) == 1

    other_issuer = await _provision(_claims(iss="https://other.example"))
    assert other_issuer.user_id != first.user_id
    delimiter_left = await _provision(_claims(iss="https://idp/a|b", sub="c"))
    delimiter_right = await _provision(_claims(iss="https://idp/a", sub="b|c"))
    assert delimiter_left.user_id != delimiter_right.user_id


async def test_concurrent_first_logins_share_one_identity_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "3")
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    first, second = await asyncio.gather(_provision(_claims()), _provision(_claims()))
    assert first.user_id == second.user_id
    assert first.sso_user_id == second.sso_user_id == first.user_id
    assert len(table.rows) == 1


async def test_verified_email_only_is_stored_and_unverified_email_never_overwrites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "5")
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    unverified = await _provision(_claims(email_verified=False))
    assert unverified.user_email is None

    verified = await _provision(_claims())
    assert verified.user_email == "alice@example.com"

    changed_unverified = await _provision(_claims(email="mallory@example.com", email_verified=False))
    assert changed_unverified.user_email == "alice@example.com"


async def test_verified_email_owned_by_another_user_does_not_link_or_overwrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "5")
    table = _StoredUserTable(_row("local-owner", "victim@example.com"))
    _wire(monkeypatch, table)

    provisioned = await _provision(_claims(email="Victim@Example.com", email_verified=True))
    assert provisioned.user_id != "local-owner"
    assert provisioned.user_email is None
    assert len(table.first_lookups) == 1
    owner = table.row("local-owner")
    assert owner.user_email == "victim@example.com"
    assert owner.sso_user_id is None


async def test_groups_map_admin_role_without_substring_or_object_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "1")
    monkeypatch.setenv("OIDC_ADMIN_GROUP", "litellm-admins")
    table = _StoredUserTable()
    _wire(monkeypatch, table)
    claims = _claims()

    promoted = await _provision({**claims, "groups": "team-a, litellm-admins"})
    assert promoted.user_role == "proxy_admin"

    not_substring = await _provision({**claims, "groups": ["not-litellm-admins"]})
    assert not_substring.user_role == "internal_user"

    object_claim = await _provision({**claims, "groups": [{"name": "litellm-admins"}]})
    assert object_claim.user_role == "internal_user"

    promoted_again = await _provision({**claims, "groups": ["litellm-admins"]})
    assert promoted_again.user_role == "proxy_admin"
    assert promoted_again.max_budget == 1


async def test_initial_budget_is_required_on_first_login_and_not_on_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    monkeypatch.delenv("OIDC_INITIAL_BUDGET", raising=False)
    with pytest.raises(HTTPException) as missing:
        await _provision(_claims())
    assert missing.value.status_code == 503
    assert table.rows == []

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "-1")
    with pytest.raises(HTTPException):
        await _provision(_claims())
    assert table.rows == []

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "7")
    created = await _provision(_claims())
    assert created.max_budget == 7

    monkeypatch.delenv("OIDC_INITIAL_BUDGET", raising=False)
    repeated = await _provision(_claims())
    assert repeated.max_budget == 7


async def test_failed_default_team_admission_is_retried_without_resetting_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "10")
    monkeypatch.setenv("OIDC_DEFAULT_TEAM_ID", "team-1")
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    calls: list[tuple[str, str]] = []
    failures: list[Exception] = [RuntimeError("team database unavailable")]

    async def fake_add_member(*, data: TeamMemberAddRequest, user_api_key_dict: object) -> None:
        assert not isinstance(data.member, list) and data.member.user_id is not None
        user_id, team_id = data.member.user_id, data.team_id
        calls.append((user_id, team_id))
        if failures:
            raise failures.pop(0)
        row = await table.find_unique(where={"user_id": user_id})
        assert row is not None
        teams = [*row.teams, team_id] if team_id not in row.teams else list(row.teams)
        updated = await table.update(where={"user_id": user_id}, data={"teams": teams})
        assert updated is not None

    monkeypatch.setattr(team_endpoints, "team_member_add", fake_add_member)
    claims = _claims()

    with pytest.raises(RuntimeError):
        await _provision(claims)
    failed_row = table.rows[0]
    assert failed_row.max_budget == 10
    assert failed_row.teams == []
    assert "oidc_default_team_id" not in (failed_row.metadata or {})

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "50")
    retried = await _provision(claims)
    assert calls == [(failed_row.user_id, "team-1"), (failed_row.user_id, "team-1")]
    assert retried.teams == ["team-1"]
    assert retried.max_budget == 10
    assert retried.metadata is not None
    assert retried.metadata["oidc_default_team_id"] == "team-1"

    monkeypatch.setenv("OIDC_DEFAULT_TEAM_ID", "team-2")
    repeated = await _provision(claims)
    assert calls == [(failed_row.user_id, "team-1"), (failed_row.user_id, "team-1")]
    assert repeated.teams == ["team-1"]
    assert repeated.max_budget == 10


async def test_identity_collision_with_another_sso_id_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "1")
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    created = await _provision(_claims())
    await table.update(where={"user_id": created.user_id}, data={"sso_user_id": "someone-else"})

    with pytest.raises(HTTPException) as collision:
        await _provision(_claims())
    assert collision.value.status_code == 403
    assert table.row(created.user_id).sso_user_id == "someone-else"


async def test_invalid_claims_and_missing_database_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _StoredUserTable()
    _wire(monkeypatch, table)

    for invalid in ({}, {"iss": "https://idp.example"}, {"iss": 1, "sub": "subject-1"}, {"iss": "x", "sub": "   "}):
        with pytest.raises(HTTPException) as bad_claim:
            await _provision(invalid)
        assert bad_claim.value.status_code == 400
    assert table.rows == []

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    with pytest.raises(HTTPException) as no_database:
        await _provision(_claims())
    assert no_database.value.status_code == 503


@pytest.mark.parametrize("role", ["internal_user_view_only", "proxy_admin_view_only", "proxy_admin"])
async def test_manual_role_survives_login_without_admin_group(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    monkeypatch.delenv("OIDC_ADMIN_GROUP", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "3")
    table: Final = _StoredUserTable()
    _wire(monkeypatch, table)
    user: Final = await _provision(_claims())
    await table.update({"user_id": user.user_id}, {"user_role": role})
    assert (await _provision(_claims())).user_role == role
    if role.endswith("_view_only"):
        monkeypatch.setenv("OIDC_ADMIN_GROUP", "admins")
        assert (await _provision(_claims(groups=["admins"]))).user_role == role
    monkeypatch.setenv("PROXY_ADMIN_ID", user.user_id)
    assert (await _provision(_claims())).user_role == "proxy_admin"


async def test_concurrent_team_join_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy._types import ProxyErrorTypes, ProxyException

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "3")
    monkeypatch.setenv("OIDC_DEFAULT_TEAM_ID", "team")
    table: Final = _StoredUserTable()
    _wire(monkeypatch, table)
    joined: Final = asyncio.Event()
    started: Final = asyncio.Event()

    async def join(*, data: TeamMemberAddRequest, user_api_key_dict: object) -> None:
        if started.is_set():
            joined.set()
            raise ProxyException(
                message="duplicate", type=ProxyErrorTypes.team_member_already_in_team, param="member", code="400"
            )
        started.set()
        await joined.wait()

    monkeypatch.setattr(team_endpoints, "team_member_add", join)
    first, second = await asyncio.gather(_provision(_claims()), _provision(_claims()))
    assert first.user_id == second.user_id
    assert first.metadata == second.metadata == {"oidc_default_team_id": "team"}


@pytest.mark.parametrize("groups", ["team, admins ", ["team", " admins ", 7]])
async def test_nested_group_claim_assigns_role(monkeypatch: pytest.MonkeyPatch, groups: object) -> None:
    monkeypatch.setenv("OIDC_ADMIN_GROUP", "admins")
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "1")
    _wire(monkeypatch, _StoredUserTable())
    user: Final = await provision_user(
        _claims(access={"groups": groups}), require_oidc_settings(), group_field="access.groups"
    )
    assert user.user_role == "proxy_admin"
