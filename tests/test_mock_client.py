"""Tests for the client the MCP tools use to reach the mock API."""

from typing import Any

import httpx
import pytest

from mcp_server.mock_client import (
    ClientSettings,
    MockApiClient,
    MockApiError,
)

SECRET = "super-secret-value"
TOKEN = "token-abc-123"


class FakeResponse:
    """Just enough of an HTTP response."""

    def __init__(
        self, status: int, body: Any = None, headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


def ok_token(token: str = TOKEN) -> FakeResponse:
    """A successful login response."""
    return FakeResponse(
        200, {"access_token": token, "token_type": "Bearer", "expires_in": 3600}
    )


def error(status: int, code: str, message: str, **headers: str) -> FakeResponse:
    """An error response in the trainer's format."""
    body = {
        "timestamp": "2026-11-16T09:00:00Z",
        "status": status,
        "error": "x",
        "errors": [{"field": "", "code": code, "message": message}],
        "path": "/x",
    }
    return FakeResponse(status, body, headers)


class FakeHttp:
    """Answers requests from scripted lists and records what was sent."""

    def __init__(self, logins: list[Any], gets: list[Any]) -> None:
        self.logins = list(logins)
        self.gets = list(gets)
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        self.calls.append(("POST", url, headers))
        item = self.logins.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        self.calls.append(("GET", url, headers))
        item = self.gets.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    """A clock and a sleep the tests control."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def make(http: FakeHttp, clock: Clock) -> MockApiClient:
    """A client wired to the fakes."""
    return MockApiClient(http, "demo", SECRET, clock=clock, sleep=clock.sleep)


def logins(http: FakeHttp) -> int:
    """How many logins were made."""
    return sum(1 for method, url, _ in http.calls if method == "POST")


def test_the_token_is_fetched_once_and_reused() -> None:
    """Two calls need only one login."""
    http = FakeHttp(
        [ok_token()], [FakeResponse(200, {"a": 1}), FakeResponse(200, {"a": 2})]
    )
    client = make(http, Clock())
    assert client.get("/claims/X", "Kufri 2024.1") == {"a": 1}
    assert client.get("/claims/X", "Kufri 2024.1") == {"a": 2}
    assert logins(http) == 1


def test_requests_carry_the_bearer_token_and_the_release() -> None:
    """Every request sends Authorization and X-GW-Release."""
    http = FakeHttp([ok_token()], [FakeResponse(200, {})])
    make(http, Clock()).get("/claims/X", "Kufri 2023.2")
    headers = http.calls[1][2]
    assert headers == {
        "Authorization": f"Bearer {TOKEN}",
        "X-GW-Release": "Kufri 2023.2",
    }


def test_the_token_is_refreshed_after_3300_seconds_not_before() -> None:
    """doc3 advises refreshing after about 3300 of the 3600 seconds."""
    clock = Clock()
    http = FakeHttp([ok_token("one"), ok_token("two")], [FakeResponse(200, {})] * 3)
    client = make(http, clock)
    client.get("/x", "Kufri 2024.1")
    clock.now += 3299
    client.get("/x", "Kufri 2024.1")
    assert logins(http) == 1
    clock.now += 1
    client.get("/x", "Kufri 2024.1")
    assert logins(http) == 2
    assert http.calls[-1][2]["Authorization"] == "Bearer two"


def test_a_429_waits_for_retry_after_and_retries_once() -> None:
    """After 'too many requests' the client waits as told, then tries again."""
    clock = Clock()
    http = FakeHttp(
        [ok_token()],
        [
            error(429, "RATE_LIMIT_EXCEEDED", "slow down", **{"Retry-After": "7"}),
            FakeResponse(200, {"ok": True}),
        ],
    )
    assert make(http, clock).get("/x", "Kufri 2024.1") == {"ok": True}
    assert clock.slept == [7.0]


def test_a_second_429_is_reported_after_only_one_retry() -> None:
    """It never loops: one wait, then the error is raised."""
    clock = Clock()
    busy = error(429, "RATE_LIMIT_EXCEEDED", "slow down", **{"Retry-After": "3"})
    http = FakeHttp([ok_token()], [busy, busy])
    with pytest.raises(MockApiError) as raised:
        make(http, clock).get("/x", "Kufri 2024.1")
    assert raised.value.status == 429
    assert raised.value.code == "RATE_LIMIT_EXCEEDED"
    assert clock.slept == [3.0]


@pytest.mark.parametrize(
    ("header", "expected"),
    [(None, 1.0), ("0", 0.0), ("not-a-number", 1.0), ("9999", 60.0), ("-5", 0.0)],
)
def test_the_wait_is_sensible_for_any_retry_after_value(
    header: str | None, expected: float
) -> None:
    """Missing, odd or huge values are turned into a safe wait of 0 to 60 seconds."""
    clock = Clock()
    headers = {} if header is None else {"Retry-After": header}
    busy = FakeResponse(
        429, {"errors": [{"code": "RATE_LIMIT_EXCEEDED", "message": "m"}]}, headers
    )
    http = FakeHttp([ok_token()], [busy, FakeResponse(200, {})])
    make(http, clock).get("/x", "Kufri 2024.1")
    assert clock.slept == [expected]


def test_a_refused_token_triggers_one_new_login() -> None:
    """A 401 means the token went stale, so log in again and retry once."""
    http = FakeHttp(
        [ok_token("old"), ok_token("new")],
        [error(401, "TOKEN_EXPIRED", "expired"), FakeResponse(200, {"ok": True})],
    )
    assert make(http, Clock()).get("/x", "Kufri 2024.1") == {"ok": True}
    assert logins(http) == 2
    assert http.calls[-1][2]["Authorization"] == "Bearer new"


def test_a_second_401_is_reported() -> None:
    """If a fresh token is refused too, the error is raised, not retried forever."""
    refused = error(401, "TOKEN_INVALID", "no")
    http = FakeHttp([ok_token("a"), ok_token("b")], [refused, refused])
    with pytest.raises(MockApiError) as raised:
        make(http, Clock()).get("/x", "Kufri 2024.1")
    assert (raised.value.status, raised.value.code) == (401, "TOKEN_INVALID")


def test_a_login_429_is_retried_once() -> None:
    """The login itself also waits and retries once when rate limited."""
    clock = Clock()
    busy = error(429, "RATE_LIMIT_EXCEEDED", "slow", **{"Retry-After": "2"})
    http = FakeHttp([busy, ok_token()], [FakeResponse(200, {"ok": 1})])
    assert make(http, clock).get("/x", "Kufri 2024.1") == {"ok": 1}
    assert clock.slept == [2.0]


def test_wrong_credentials_are_reported_without_the_secret() -> None:
    """A failed login names the problem and never repeats the secret."""
    http = FakeHttp(
        [
            error(
                401,
                "INVALID_CREDENTIALS",
                "The client_id or client_secret is not correct.",
            )
        ],
        [],
    )
    with pytest.raises(MockApiError) as raised:
        make(http, Clock()).get("/x", "Kufri 2024.1")
    assert raised.value.code == "INVALID_CREDENTIALS"
    assert SECRET not in str(raised.value) and SECRET not in repr(raised.value)


def test_an_error_response_is_turned_into_its_code_and_message() -> None:
    """The trainer's error body is read into a MockApiError."""
    http = FakeHttp(
        [ok_token()], [error(404, "CLAIM_NOT_FOUND", "No claim with ID 'X' exists.")]
    )
    with pytest.raises(MockApiError) as raised:
        make(http, Clock()).get("/claims/X", "Kufri 2024.1")
    assert (raised.value.status, raised.value.code) == (404, "CLAIM_NOT_FOUND")
    assert raised.value.message == "No claim with ID 'X' exists."


def test_an_unreadable_error_body_gives_a_generic_error() -> None:
    """A body that is not JSON still produces a clean error."""
    http = FakeHttp([ok_token()], [FakeResponse(500, None)])
    with pytest.raises(MockApiError) as raised:
        make(http, Clock()).get("/x", "Kufri 2024.1")
    assert (raised.value.status, raised.value.code) == (500, "ERROR")


def test_a_server_that_cannot_be_reached_is_a_clear_error() -> None:
    """A connection failure becomes SERVER_UNREACHABLE, during login or later."""
    down = httpx.ConnectError("refused")
    at_login = FakeHttp([down], [])
    with pytest.raises(MockApiError) as first:
        make(at_login, Clock()).get("/x", "Kufri 2024.1")
    assert first.value.code == "SERVER_UNREACHABLE"
    later = FakeHttp([ok_token()], [down])
    with pytest.raises(MockApiError) as second:
        make(later, Clock()).get("/x", "Kufri 2024.1")
    assert second.value.code == "SERVER_UNREACHABLE"
    assert "running" in second.value.message


def test_the_token_never_appears_in_an_error() -> None:
    """Errors raised after a successful login do not contain the token."""
    http = FakeHttp([ok_token()], [error(404, "CLAIM_NOT_FOUND", "missing")])
    with pytest.raises(MockApiError) as raised:
        make(http, Clock()).get("/x", "Kufri 2024.1")
    assert TOKEN not in str(raised.value) and TOKEN not in repr(raised.value)


def test_settings_default_to_the_local_mock_api() -> None:
    """With no MOCK_API_URL the standard local address is used."""
    settings = ClientSettings.from_env(
        {"MOCK_CLIENT_ID": "a", "MOCK_CLIENT_SECRET": "b"}
    )
    assert settings.base_url == "http://127.0.0.1:8080"
    assert (settings.client_id, settings.client_secret) == ("a", "b")


def test_settings_can_point_at_another_address() -> None:
    """MOCK_API_URL overrides the default."""
    settings = ClientSettings.from_env(
        {
            "MOCK_CLIENT_ID": "a",
            "MOCK_CLIENT_SECRET": "b",
            "MOCK_API_URL": "http://example.test:9000",
        }
    )
    assert settings.base_url == "http://example.test:9000"


@pytest.mark.parametrize(
    ("environ", "named"),
    [
        ({}, ["MOCK_CLIENT_ID", "MOCK_CLIENT_SECRET"]),
        ({"MOCK_CLIENT_ID": "an-id"}, ["MOCK_CLIENT_SECRET"]),
        ({"MOCK_CLIENT_SECRET": "a-secret"}, ["MOCK_CLIENT_ID"]),
    ],
)
def test_missing_settings_are_named_and_no_value_is_repeated(
    environ: dict[str, str], named: list[str]
) -> None:
    """The error names the variable to set and never shows a value that is set."""
    with pytest.raises(RuntimeError) as raised:
        ClientSettings.from_env(environ)
    message = str(raised.value)
    assert all(name in message for name in named)
    assert "an-id" not in message and "a-secret" not in message
