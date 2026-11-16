"""Tests for the mock API: health, login, reading a claim, errors and the rate limit."""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from data_pack.loaders import DATA_DIR, component_schema, load_json, load_openapi
from mock_api.main import create_app
from mock_api.settings import Settings

CLIENT_ID = "test-client"
CLIENT_SECRET = "test-secret"
RAW_CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
ERROR_KEYS = {"timestamp", "status", "error", "errors", "path"}


class FakeClock:
    """A clock the tests can move forward."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the clock forward."""
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def app(clock: FakeClock) -> FastAPI:
    return create_app(
        Settings(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, clock=clock)
    )


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def _login(client: TestClient) -> dict[str, str]:
    """Log in and return the Authorization header."""
    response = client.post(
        "/auth/token", json={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _assert_error(response: Any, status: int, code: str, path: str) -> dict[str, Any]:
    """Check an error response has the trainer's body and the expected code."""
    body = response.json()
    assert response.status_code == status
    assert set(body) == ERROR_KEYS
    assert body["status"] == status
    assert body["path"] == path
    assert [entry["code"] for entry in body["errors"]] == [code]
    assert set(body["errors"][0]) == {"field", "code", "message"}
    assert body["errors"][0]["message"]
    return body


def test_health_needs_no_token(client: TestClient) -> None:
    """The health check answers without logging in."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_login_with_the_right_credentials_returns_a_bearer_token(
    client: TestClient,
) -> None:
    """The token response matches the trainer's TokenResponse."""
    response = client.post(
        "/auth/token", json={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    )
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {"access_token", "token_type", "expires_in"}
    assert body["token_type"] == "Bearer"
    assert body["expires_in"] == 3600
    assert len(body["access_token"]) >= 32


def test_every_login_gives_a_different_token(client: TestClient) -> None:
    """Tokens are random, not a fixed value."""
    assert _login(client) != _login(client)


def test_tokens_are_not_written_to_the_log(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The token value never appears in log output."""
    caplog.set_level(logging.DEBUG)
    token = _login(client)["Authorization"].split(" ")[1]
    client.get("/claims/CLM-2024-001", headers={"Authorization": f"Bearer {token}"})
    assert token not in caplog.text


@pytest.mark.parametrize(
    "body",
    [
        {"client_id": CLIENT_ID, "client_secret": "wrong"},
        {"client_id": "someone-else", "client_secret": CLIENT_SECRET},
    ],
)
def test_login_with_wrong_credentials_is_a_401(
    client: TestClient, body: dict[str, str]
) -> None:
    """A wrong id or secret is refused in the trainer's error format."""
    response = client.post("/auth/token", json=body)
    _assert_error(response, 401, "INVALID_CREDENTIALS", "/auth/token")


def test_login_without_credentials_reports_each_missing_field(
    client: TestClient,
) -> None:
    """FastAPI's default 422 is replaced by a 400 that names each missing field."""
    response = client.post("/auth/token", json={})
    body = response.json()
    assert response.status_code == 400
    assert set(body) == ERROR_KEYS
    assert {(e["field"], e["code"]) for e in body["errors"]} == {
        ("client_id", "REQUIRED_FIELD"),
        ("client_secret", "REQUIRED_FIELD"),
    }


def test_login_with_a_body_that_is_not_json_is_a_400(client: TestClient) -> None:
    """Garbage in the body is a 400 in the trainer's format."""
    response = client.post(
        "/auth/token", content="nope", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400
    assert set(response.json()) == ERROR_KEYS


@pytest.mark.parametrize("claim", RAW_CLAIMS, ids=lambda claim: claim["claimId"])
def test_a_claim_comes_back_exactly_as_supplied(
    client: TestClient, claim: dict[str, Any]
) -> None:
    """The response equals the trainer's claim, with nothing added or dropped."""
    response = client.get(f"/claims/{claim['claimId']}", headers=_login(client))
    assert response.status_code == 200
    assert response.json() == claim


def test_claims_match_the_trainers_claim_schema(client: TestClient) -> None:
    """Every claim the API returns passes the trainer's Claim schema."""
    validator = Draft202012Validator(
        component_schema("Claim"), format_checker=FormatChecker()
    )
    headers = _login(client)
    for claim in RAW_CLAIMS:
        validator.validate(
            client.get(f"/claims/{claim['claimId']}", headers=headers).json()
        )


def test_an_unknown_claim_is_a_404(client: TestClient) -> None:
    """A claim that does not exist is reported, never invented."""
    response = client.get("/claims/CLM-2024-999", headers=_login(client))
    body = _assert_error(response, 404, "CLAIM_NOT_FOUND", "/claims/CLM-2024-999")
    assert body["errors"][0]["field"] == "claimId"
    assert "CLM-2024-999" in body["errors"][0]["message"]


def test_a_claim_needs_a_token(client: TestClient) -> None:
    """No Authorization header gives a 401."""
    _assert_error(
        client.get("/claims/CLM-2024-001"), 401, "TOKEN_MISSING", "/claims/CLM-2024-001"
    )


@pytest.mark.parametrize("header", ["Basic abc", "Bearer", "Bearer ", "abc"])
def test_a_badly_formed_authorization_header_is_a_401(
    client: TestClient, header: str
) -> None:
    """Only 'Bearer <token>' is accepted."""
    response = client.get("/claims/CLM-2024-001", headers={"Authorization": header})
    _assert_error(response, 401, "TOKEN_INVALID", "/claims/CLM-2024-001")


def test_an_unknown_token_is_a_401(client: TestClient) -> None:
    """A made-up token is refused."""
    response = client.get(
        "/claims/CLM-2024-001", headers={"Authorization": "Bearer nonsense"}
    )
    _assert_error(response, 401, "TOKEN_INVALID", "/claims/CLM-2024-001")


def test_a_token_works_until_it_expires(client: TestClient, clock: FakeClock) -> None:
    """The token is valid for 3600 seconds, and then a new login is needed."""
    headers = _login(client)
    clock.advance(3599)
    assert client.get("/claims/CLM-2024-001", headers=headers).status_code == 200
    clock.advance(1)
    response = client.get("/claims/CLM-2024-001", headers=headers)
    _assert_error(response, 401, "TOKEN_EXPIRED", "/claims/CLM-2024-001")
    assert client.get("/claims/CLM-2024-001", headers=_login(client)).status_code == 200


def test_no_release_header_uses_the_latest_release(client: TestClient) -> None:
    """The header is optional, as in the trainer's schema."""
    assert client.get("/claims/CLM-2024-001", headers=_login(client)).status_code == 200


@pytest.mark.parametrize("release", ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"])
def test_each_supported_release_can_read_a_claim(
    client: TestClient, release: str
) -> None:
    """Claim lookup works on all three releases."""
    response = client.get(
        "/claims/CLM-2024-001", headers=_login(client) | {"X-GW-Release": release}
    )
    assert response.status_code == 200


def test_an_unknown_release_is_a_400_that_lists_the_supported_ones(
    client: TestClient,
) -> None:
    """The release is checked before the claim is looked up."""
    response = client.get(
        "/claims/CLM-2024-999",
        headers=_login(client) | {"X-GW-Release": "Kufri 2099.9"},
    )
    body = _assert_error(response, 400, "UNKNOWN_RELEASE", "/claims/CLM-2024-999")
    assert body["errors"][0]["field"] == "X-GW-Release"
    assert "Kufri 2024.1, Kufri 2023.2, Kufri 2023.1" in body["errors"][0]["message"]


def test_error_timestamps_come_from_the_clock(client: TestClient) -> None:
    """The timestamp uses doc3's format."""
    body = client.get("/claims/CLM-2024-001").json()
    assert body["timestamp"] == "2026-11-16T09:00:00Z"


def test_an_unknown_endpoint_uses_the_trainers_error_body(client: TestClient) -> None:
    """Even a wrong URL gets the standard body, not FastAPI's default."""
    _assert_error(client.get("/nope"), 404, "NOT_FOUND", "/nope")


def test_a_wrong_method_uses_the_trainers_error_body(client: TestClient) -> None:
    """A method the endpoint does not allow is a 405 in the standard body."""
    _assert_error(
        client.delete("/claims/CLM-2024-001"),
        405,
        "METHOD_NOT_ALLOWED",
        "/claims/CLM-2024-001",
    )


def test_an_unexpected_failure_is_a_500_that_hides_the_details(app: FastAPI) -> None:
    """A crash returns the standard body and leaks nothing."""

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    response = TestClient(app, raise_server_exceptions=False).get("/boom")
    _assert_error(response, 500, "INTERNAL_ERROR", "/boom")
    assert "secret detail" not in response.text


def test_the_rate_limit_allows_100_requests_a_minute_then_returns_429(
    client: TestClient, clock: FakeClock
) -> None:
    """The login counts as one request, so 99 claim reads fit and the next one is refused."""
    headers = _login(client)
    for _ in range(99):
        assert client.get("/claims/CLM-2024-001", headers=headers).status_code == 200
    response = client.get("/claims/CLM-2024-001", headers=headers)
    _assert_error(response, 429, "RATE_LIMIT_EXCEEDED", "/claims/CLM-2024-001")
    assert response.headers["Retry-After"] == "60"
    clock.advance(61)
    assert client.get("/claims/CLM-2024-001", headers=headers).status_code == 200


def test_the_retry_after_value_counts_down(
    client: TestClient, clock: FakeClock
) -> None:
    """Retry-After is the seconds left until the oldest request leaves the window."""
    headers = _login(client)
    for _ in range(99):
        client.get("/claims/CLM-2024-001", headers=headers)
    clock.advance(45)
    response = client.get("/claims/CLM-2024-001", headers=headers)
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "15"


def test_health_checks_do_not_use_up_the_rate_limit(client: TestClient) -> None:
    """Only requests that carry a client are counted."""
    for _ in range(150):
        assert client.get("/health").status_code == 200
    assert client.get("/claims/CLM-2024-001", headers=_login(client)).status_code == 200


def test_every_operation_exists_in_the_trainers_openapi(app: FastAPI) -> None:
    """Our paths, methods and operation IDs are all in the trainer's file (health is ours)."""
    trainer = load_openapi()["paths"]
    for path, operations in app.openapi()["paths"].items():
        if path == "/health":
            continue
        assert path in trainer, path
        for method, operation in operations.items():
            assert method in trainer[path], (path, method)
            assert operation["operationId"] == trainer[path][method]["operationId"]


def test_settings_are_read_from_the_environment() -> None:
    """The demo credential comes from the environment."""
    settings = Settings.from_env({"MOCK_CLIENT_ID": "a", "MOCK_CLIENT_SECRET": "b"})
    assert (settings.client_id, settings.client_secret) == ("a", "b")
    assert settings.token_ttl_seconds == 3600
    assert settings.rate_limit_per_minute == 100


@pytest.mark.parametrize(
    ("environ", "named"),
    [
        ({}, ["MOCK_CLIENT_ID", "MOCK_CLIENT_SECRET"]),
        ({"MOCK_CLIENT_ID": "an-id"}, ["MOCK_CLIENT_SECRET"]),
        ({"MOCK_CLIENT_SECRET": "a-secret", "MOCK_CLIENT_ID": ""}, ["MOCK_CLIENT_ID"]),
    ],
)
def test_missing_settings_are_named(environ: dict[str, str], named: list[str]) -> None:
    """The error says which variable to set."""
    with pytest.raises(RuntimeError) as error:
        Settings.from_env(environ)
    assert all(name in str(error.value) for name in named)


def test_a_missing_setting_error_never_repeats_a_value() -> None:
    """A secret that is set must not appear in the error about the other one."""
    with pytest.raises(RuntimeError) as error:
        Settings.from_env({"MOCK_CLIENT_ID": "visible-id-123"})
    assert "visible-id-123" not in str(error.value)
