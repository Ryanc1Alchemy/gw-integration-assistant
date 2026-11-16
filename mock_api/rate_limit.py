"""A simple in-memory rate limit: doc3 says the mock allows 100 requests a minute per client."""

import math
from collections import deque
from collections.abc import Callable
from datetime import datetime

from mock_api.errors import ApiError


class RateLimiter:
    """Counts requests per client over a sliding window."""

    def __init__(
        self, limit: int, clock: Callable[[], datetime], window_seconds: int = 60
    ) -> None:
        self._limit = limit
        self._clock = clock
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def check(self, client_id: str) -> None:
        """Count one request, or raise a 429 with a Retry-After header if the limit is used up."""
        now = self._clock().timestamp()
        hits = self._hits.setdefault(client_id, deque())
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            retry_after = max(1, math.ceil(self._window - (now - hits[0])))
            raise ApiError(
                429,
                "RATE_LIMIT_EXCEEDED",
                f"More than {self._limit} requests a minute for client {client_id!r}. "
                f"Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )
        hits.append(now)
