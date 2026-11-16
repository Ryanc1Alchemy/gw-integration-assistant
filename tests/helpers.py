"""Helpers shared by the mock API tests."""

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient

CLIENT_ID = "test-client"
CLIENT_SECRET = "test-secret"
ERROR_KEYS = {"timestamp", "status", "error", "errors", "path"}


class FakeClock:
    """A clock the tests can move forward. It starts on 16 November 2026, 09:00 UTC."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the clock forward."""
        self.now += timedelta(seconds=seconds)


def login(client: TestClient) -> dict[str, str]:
    """Log in and return the Authorization header."""
    response = client.post(
        "/auth/token", json={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def assert_error(response: Any, status: int, code: str, path: str) -> dict[str, Any]:
    """Check an error response has the trainer's body and exactly one error with this code."""
    body = response.json()
    assert response.status_code == status
    assert set(body) == ERROR_KEYS
    assert body["status"] == status
    assert body["path"] == path
    assert [entry["code"] for entry in body["errors"]] == [code]
    assert set(body["errors"][0]) == {"field", "code", "message"}
    assert body["errors"][0]["message"]
    return body
