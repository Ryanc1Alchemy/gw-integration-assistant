"""Bearer tokens for the mock API. Tokens are random strings kept in memory and never logged."""

import hmac
import secrets
from collections.abc import Callable
from datetime import datetime, timedelta

from mock_api.errors import ApiError


def credentials_match(
    expected_id: str, expected_secret: str, client_id: str, client_secret: str
) -> bool:
    """Compare the supplied credential with the expected one in constant time."""
    id_ok = hmac.compare_digest(client_id.encode(), expected_id.encode())
    secret_ok = hmac.compare_digest(client_secret.encode(), expected_secret.encode())
    return id_ok and secret_ok


def parse_bearer(authorization: str | None) -> str:
    """Pull the token out of an ``Authorization: Bearer <token>`` header."""
    if not authorization:
        raise ApiError(
            401,
            "TOKEN_MISSING",
            "No token was sent. Get one from POST /auth/token and send it as 'Authorization: Bearer <token>'.",
            field="Authorization",
        )
    scheme, _, token = authorization.partition(" ")
    if scheme != "Bearer" or not token.strip():
        raise ApiError(
            401,
            "TOKEN_INVALID",
            "The Authorization header must be 'Bearer <token>'.",
            field="Authorization",
        )
    return token.strip()


class TokenStore:
    """Issues short-lived tokens and checks them later."""

    def __init__(self, ttl_seconds: int, clock: Callable[[], datetime]) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._clock = clock
        self._tokens: dict[str, tuple[str, datetime]] = {}

    def issue(self, client_id: str) -> str:
        """Create a new token for the client."""
        token = secrets.token_urlsafe(32)
        self._tokens[token] = (client_id, self._clock() + self._ttl)
        return token

    def client_for(self, token: str) -> str:
        """Return the client the token belongs to, or raise a 401 if it is unknown or expired."""
        entry = self._tokens.get(token)
        if entry is None:
            raise ApiError(
                401,
                "TOKEN_INVALID",
                "The token is not recognised.",
                field="Authorization",
            )
        client_id, expires_at = entry
        if self._clock() >= expires_at:
            del self._tokens[token]
            raise ApiError(
                401,
                "TOKEN_EXPIRED",
                "The token has expired. Get a new one from POST /auth/token.",
                field="Authorization",
            )
        return client_id
