import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy.management_helpers import team_membership_add
from litellm.proxy.sso.users import provision_user
from tests.unit.proxy.auth._user_table import UserTable, prisma_over, user_row, user_store_over
from tests.unit.proxy.rust_auth_stores import RustAuthStores


def _wire(monkeypatch: pytest.MonkeyPatch, stores: RustAuthStores, table: UserTable) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_over(table))
    stores.user = user_store_over(table)


def _claims(**overrides: object) -> dict[str, object]:
    return {
        "iss": "https://idp.example",
        "sub": "subject-1",
        "email": "Alice@Example.com",
        "email_verified": True,
        **overrides,
    }


async def test_first_login_provisions_stable_identity_with_initial_budget(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.delenv("OIDC_ADMIN_GROUP", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "12.5")
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    first = await provision_user(_claims())
    assert first.user_id == first.sso_user_id
    assert first.user_email == "alice@example.com"
    assert first.user_role == "internal_user"
    assert first.max_budget == 12.5

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "99")
    second = await provision_user(_claims())
    assert second.user_id == first.user_id
    assert second.max_budget == 12.5
    assert len(table.rows) == 1

    other_issuer = await provision_user(_claims(iss="https://other.example"))
    assert other_issuer.user_id != first.user_id
    delimiter_left = await provision_user(_claims(iss="https://idp/a|b", sub="c"))
    delimiter_right = await provision_user(_claims(iss="https://idp/a", sub="b|c"))
    assert delimiter_left.user_id != delimiter_right.user_id


async def test_verified_email_only_is_stored_and_unverified_email_never_overwrites(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "5")
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    unverified = await provision_user(_claims(email_verified=False))
    assert unverified.user_email is None

    verified = await provision_user(_claims())
    assert verified.user_email == "alice@example.com"

    changed_unverified = await provision_user(_claims(email="mallory@example.com", email_verified=False))
    assert changed_unverified.user_email == "alice@example.com"


async def test_verified_email_owned_by_another_user_does_not_link_or_overwrite(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "5")
    table = UserTable(user_row("local-owner", "victim@example.com"))
    _wire(monkeypatch, rust_auth_stores, table)

    provisioned = await provision_user(_claims(email="Victim@Example.com", email_verified=True))
    assert provisioned.user_id != "local-owner"
    assert provisioned.user_email is None
    owner = table.row("local-owner")
    assert owner.user_email == "victim@example.com"
    assert owner.sso_user_id is None


async def test_groups_map_admin_role_without_substring_or_object_leakage(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "1")
    monkeypatch.setenv("OIDC_ADMIN_GROUP", "litellm-admins")
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)
    claims = _claims()

    promoted = await provision_user({**claims, "groups": "team-a, litellm-admins"})
    assert promoted.user_role == "proxy_admin"

    not_substring = await provision_user({**claims, "groups": ["not-litellm-admins"]})
    assert not_substring.user_role == "internal_user"

    object_claim = await provision_user({**claims, "groups": [{"name": "litellm-admins"}]})
    assert object_claim.user_role == "internal_user"

    promoted_again = await provision_user({**claims, "groups": ["litellm-admins"]})
    assert promoted_again.user_role == "proxy_admin"
    assert promoted_again.max_budget == 1


async def test_initial_budget_is_required_on_first_login_and_not_on_repeat(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    monkeypatch.delenv("OIDC_INITIAL_BUDGET", raising=False)
    with pytest.raises(HTTPException) as missing:
        await provision_user(_claims())
    assert missing.value.status_code == 500
    assert table.rows == []

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "-1")
    with pytest.raises(HTTPException):
        await provision_user(_claims())
    assert table.rows == []

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "7")
    created = await provision_user(_claims())
    assert created.max_budget == 7

    monkeypatch.delenv("OIDC_INITIAL_BUDGET", raising=False)
    repeated = await provision_user(_claims())
    assert repeated.max_budget == 7


async def test_failed_default_team_admission_is_retried_without_resetting_budget(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "10")
    monkeypatch.setenv("OIDC_DEFAULT_TEAM_ID", "team-1")
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    calls: list[tuple[str, str]] = []
    failures: list[Exception] = [RuntimeError("team database unavailable")]

    async def fake_add_member(
        *,
        prisma_client: object,
        user_api_key_cache: object,
        proxy_logging_obj: object,
        litellm_proxy_admin_name: str,
        user_id: str,
        team_id: str,
    ) -> None:
        calls.append((user_id, team_id))
        if failures:
            raise failures.pop(0)
        row = await table.find_unique(where={"user_id": user_id})
        assert row is not None
        teams = [*row.teams, team_id] if team_id not in row.teams else list(row.teams)
        await table.update(where={"user_id": user_id}, data={"teams": teams})

    monkeypatch.setattr(team_membership_add, "add_team_member", fake_add_member)
    claims = _claims()

    with pytest.raises(RuntimeError):
        await provision_user(claims)
    failed_row = table.rows[0]
    assert failed_row.max_budget == 10
    assert failed_row.teams == []
    assert "oidc_default_team_id" not in (failed_row.metadata or {})

    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "50")
    retried = await provision_user(claims)
    assert calls == [(failed_row.user_id, "team-1"), (failed_row.user_id, "team-1")]
    assert retried.teams == ["team-1"]
    assert retried.max_budget == 10
    assert retried.metadata is not None
    assert retried.metadata["oidc_default_team_id"] == "team-1"

    monkeypatch.setenv("OIDC_DEFAULT_TEAM_ID", "team-2")
    repeated = await provision_user(claims)
    assert calls == [(failed_row.user_id, "team-1"), (failed_row.user_id, "team-1")]
    assert repeated.teams == ["team-1"]
    assert repeated.max_budget == 10


async def test_identity_collision_with_another_sso_id_is_rejected(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.delenv("OIDC_DEFAULT_TEAM_ID", raising=False)
    monkeypatch.setenv("OIDC_INITIAL_BUDGET", "1")
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    created = await provision_user(_claims())
    await table.update(where={"user_id": created.user_id}, data={"sso_user_id": "someone-else"})

    with pytest.raises(HTTPException) as collision:
        await provision_user(_claims())
    assert collision.value.status_code == 403
    assert table.row(created.user_id).sso_user_id == "someone-else"


async def test_invalid_claims_and_missing_database_fail_closed(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    table = UserTable()
    _wire(monkeypatch, rust_auth_stores, table)

    for invalid in ({}, {"iss": "https://idp.example"}, {"iss": 1, "sub": "subject-1"}, {"iss": "x", "sub": "   "}):
        with pytest.raises(HTTPException) as bad_claim:
            await provision_user(invalid)
        assert bad_claim.value.status_code == 400
    assert table.rows == []

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    with pytest.raises(HTTPException) as no_database:
        await provision_user(_claims())
    assert no_database.value.status_code == 503
