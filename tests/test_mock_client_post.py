"""Tests for POST requests through the mock API client."""

from typing import Any

import httpx
import pytest

from mcp_server.mock_client import MockApiClient, MockApiError

TOKEN = "token-abc-123"
BODY = {"claimId": "CLM-2024-001", "subject": "s"}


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


def login(token: str = TOKEN) -> FakeResponse:
    """A successful login response."""
    return FakeResponse(
        200, {"access_token": token, "token_type": "Bearer", "expires_in": 3600}
    )


def error(status: int, code: str, message: str, **headers: str) -> FakeResponse:
    """An error response in the trainer's format."""
    body = {"errors": [{"field": "", "code": code, "message": message}]}
    return FakeResponse(status, body, headers)


class FakeHttp:
    """Answers each request from one scripted list, and records what was sent."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, Any, dict[str, str]]] = []

    def _next(self) -> Any:
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        self.calls.append(("POST", url, json, headers))
        return self._next()

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        self.calls.append(("GET", url, None, headers))
        return self._next()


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


def make(http: FakeHttp, clock: Clock | None = None) -> MockApiClient:
    """A client wired to the fakes."""
    clock = clock or Clock()
    return MockApiClient(http, "demo", "secret-value", clock=clock, sleep=clock.sleep)


def test_a_post_sends_the_body_the_token_the_release_and_the_extra_header() -> None:
    """Everything a create needs goes out on one request, and the response is returned."""
    http = FakeHttp([login(), FakeResponse(201, {"activityId": "ACT-2026-0001"})])
    result = make(http).post(
        "/claims/CLM-2024-001/activities",
        "Kufri 2023.2",
        BODY,
        headers={"Idempotency-Key": "k-1"},
    )
    assert result == {"activityId": "ACT-2026-0001"}
    method, url, body, headers = http.calls[1]
    assert (method, url, body) == ("POST", "/claims/CLM-2024-001/activities", BODY)
    assert headers == {
        "Idempotency-Key": "k-1",
        "Authorization": f"Bearer {TOKEN}",
        "X-GW-Release": "Kufri 2023.2",
    }


def test_extra_headers_can_never_replace_the_authorization_or_release() -> None:
    """The client's own headers win over any extra ones."""
    http = FakeHttp([login(), FakeResponse(201, {})])
    make(http).post(
        "/x",
        "Kufri 2024.1",
        BODY,
        headers={"Authorization": "Bearer stolen", "X-GW-Release": "Kufri 2099.9"},
    )
    headers = http.calls[1][3]
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["X-GW-Release"] == "Kufri 2024.1"


def test_the_login_is_shared_between_a_post_and_a_get() -> None:
    """One login serves both kinds of request."""
    http = FakeHttp([login(), FakeResponse(201, {}), FakeResponse(200, {})])
    client = make(http)
    client.post("/x", "Kufri 2024.1", BODY)
    client.get("/y", "Kufri 2024.1")
    assert sum(1 for call in http.calls if call[1] == "/auth/token") == 1


def test_a_post_that_is_rate_limited_waits_and_is_sent_once_more_with_the_same_body() -> (
    None
):
    """After a 429 the same request is retried once, as is safe with an idempotency key."""
    clock = Clock()
    busy = error(429, "RATE_LIMIT_EXCEEDED", "slow", **{"Retry-After": "5"})
    http = FakeHttp([login(), busy, FakeResponse(201, {"ok": True})])
    result = make(http, clock).post(
        "/x", "Kufri 2024.1", BODY, headers={"Idempotency-Key": "k"}
    )
    assert result == {"ok": True}
    assert clock.slept == [5.0]
    posts = [call for call in http.calls if call[1] == "/x"]
    assert len(posts) == 2
    assert posts[0][2] == posts[1][2] == BODY
    assert posts[0][3]["Idempotency-Key"] == posts[1][3]["Idempotency-Key"] == "k"


def test_a_post_refused_for_a_stale_token_logs_in_again_once() -> None:
    """A 401 means the token went stale, so log in again and send it once more."""
    http = FakeHttp(
        [
            login("old"),
            error(401, "TOKEN_EXPIRED", "expired"),
            login("new"),
            FakeResponse(201, {"ok": 1}),
        ]
    )
    assert make(http).post("/x", "Kufri 2024.1", BODY) == {"ok": 1}
    assert http.calls[-1][3]["Authorization"] == "Bearer new"


def test_a_duplicate_is_reported_with_its_code_and_message() -> None:
    """The mock API's 409 reaches the caller unchanged, so the person sees the reason."""
    message = "This activity has already been created."
    http = FakeHttp([login(), error(409, "DUPLICATE_ACTIVITY", message)])
    with pytest.raises(MockApiError) as raised:
        make(http).post("/x", "Kufri 2024.1", BODY)
    assert (raised.value.status, raised.value.code) == (409, "DUPLICATE_ACTIVITY")
    assert raised.value.message == message


def test_a_post_to_a_server_that_cannot_be_reached_is_a_clear_error() -> None:
    """A connection failure during the POST becomes SERVER_UNREACHABLE."""
    http = FakeHttp([login(), httpx.ConnectError("refused")])
    with pytest.raises(MockApiError) as raised:
        make(http).post("/x", "Kufri 2024.1", BODY)
    assert raised.value.code == "SERVER_UNREACHABLE"
