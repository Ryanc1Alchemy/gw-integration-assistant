"""A small client for the mock ClaimCenter API, used by the MCP tools.

It logs in when needed, reuses the token, fetches a fresh one before it expires (doc3 says
after about 3300 of the 3600 seconds), waits and retries once after a 429, and logs in again
once if a token is refused. It never logs or prints a token or a secret.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
TOKEN_REFRESH_SECONDS = 3300
MAX_RETRY_WAIT_SECONDS = 60


class Response(Protocol):
    """The parts of an HTTP response the client uses (httpx and FastAPI's test client both fit)."""

    status_code: int
    headers: Mapping[str, str]

    def json(self) -> Any:
        """The response body as JSON."""


class Http(Protocol):
    """The parts of an HTTP client the client uses."""

    def get(self, url: str, *, headers: dict[str, str]) -> Response:
        """Send a GET request."""

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Response:
        """Send a POST request."""


class MockApiError(Exception):
    """The mock API refused a request, or could not be reached."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ClientSettings:
    """Where the mock API is and the demo credential used to log in."""

    base_url: str
    client_id: str
    client_secret: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "ClientSettings":
        """Read the settings from the environment, naming what is missing and never a value."""
        names = ("MOCK_CLIENT_ID", "MOCK_CLIENT_SECRET")
        missing = [name for name in names if not environ.get(name)]
        if missing:
            raise RuntimeError(
                f"Set {' and '.join(missing)} in .env (see .env.example)."
            )
        return cls(
            base_url=environ.get("MOCK_API_URL") or DEFAULT_BASE_URL,
            client_id=environ["MOCK_CLIENT_ID"],
            client_secret=environ["MOCK_CLIENT_SECRET"],
        )


def _error_from(response: Response) -> MockApiError:
    """Turn an error response in the trainer's format into a MockApiError."""
    try:
        body = response.json()
        entry = (body.get("errors") or [{}])[0]
        code = entry.get("code") or "ERROR"
        message = entry.get("message") or body.get("error") or "The request failed."
    except (ValueError, AttributeError, IndexError, TypeError):
        code, message = (
            "ERROR",
            "The mock API returned an error that could not be read.",
        )
    return MockApiError(response.status_code, str(code), str(message))


def _retry_wait(response: Response) -> float:
    """Seconds to wait before retrying, from Retry-After (default 1, at most 60)."""
    try:
        seconds = float(response.headers.get("Retry-After", 1))
    except (TypeError, ValueError):
        seconds = 1
    return min(max(seconds, 0), MAX_RETRY_WAIT_SECONDS)


class MockApiClient:
    """Calls the mock API as the demo client, handling login, expiry and rate limits."""

    def __init__(
        self,
        http: Http,
        client_id: str,
        client_secret: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._client_id = client_id
        self._client_secret = client_secret
        self._clock = clock
        self._sleep = sleep
        self._token: str | None = None
        self._fetched_at = 0.0

    def get(self, path: str, release: str) -> Any:
        """GET a path as the selected release and return the parsed JSON body."""
        return self._request(
            lambda headers: self._http.get(path, headers=headers), release
        )

    def post(
        self,
        path: str,
        release: str,
        body: Any,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """POST a JSON body as the selected release and return the parsed JSON response.

        Extra headers (such as an Idempotency-Key) are sent as given, but can never replace the
        Authorization or X-GW-Release headers. Waiting and retrying
        once after a 429, or logging in again once after a 401, is safe here because the
        server did not act on the refused request.
        """
        extra = dict(headers or {})
        return self._request(
            lambda sent: self._http.post(path, json=body, headers={**extra, **sent}),
            release,
        )

    def _request(self, call: Callable[[dict[str, str]], Response], release: str) -> Any:
        """Send a request, handling a rate limit and an expired token, and parse the JSON."""
        refreshed = False
        waited = False
        while True:
            response = self._send(call, release)
            if response.status_code == 429 and not waited:
                waited = True
                self._sleep(_retry_wait(response))
            elif response.status_code == 401 and not refreshed:
                refreshed = True
                self._token = None
            elif response.status_code >= 400:
                raise _error_from(response)
            else:
                return response.json()

    def _send(
        self, call: Callable[[dict[str, str]], Response], release: str
    ) -> Response:
        """Send one request with the current token and release header."""
        headers = {
            "Authorization": f"Bearer {self._current_token()}",
            "X-GW-Release": release,
        }
        try:
            return call(headers)
        except httpx.TransportError as exc:
            raise self._unreachable() from exc

    def _current_token(self) -> str:
        """Return a token that is still fresh, logging in if there is none or it is old."""
        age = self._clock() - self._fetched_at
        if self._token is None or age >= TOKEN_REFRESH_SECONDS:
            self._token = self._login()
            self._fetched_at = self._clock()
        return self._token

    def _login(self) -> str:
        """Exchange the demo credential for a token, waiting once if rate limited."""
        body = {"client_id": self._client_id, "client_secret": self._client_secret}
        waited = False
        while True:
            try:
                response = self._http.post("/auth/token", json=body, headers={})
            except httpx.TransportError as exc:
                raise self._unreachable() from exc
            if response.status_code == 429 and not waited:
                waited = True
                self._sleep(_retry_wait(response))
            elif response.status_code != 200:
                raise _error_from(response)
            else:
                return str(response.json()["access_token"])

    @staticmethod
    def _unreachable() -> MockApiError:
        """The error for a mock API that cannot be reached."""
        return MockApiError(
            0,
            "SERVER_UNREACHABLE",
            "Could not reach the mock ClaimCenter API. Check that it is running.",
        )
