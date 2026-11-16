"""Settings for the mock API. The demo credential comes from the environment, never from code."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class Settings:
    """Everything the mock API needs to run."""

    client_id: str
    client_secret: str
    token_ttl_seconds: int = 3600
    rate_limit_per_minute: int = 100
    clock: Callable[[], datetime] = field(default=utc_now)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "Settings":
        """Read the demo credential from the environment, naming what is missing."""
        names = ("MOCK_CLIENT_ID", "MOCK_CLIENT_SECRET")
        missing = [name for name in names if not environ.get(name)]
        if missing:
            raise RuntimeError(
                f"Set {' and '.join(missing)} in .env (see .env.example)."
            )
        return cls(
            client_id=environ["MOCK_CLIENT_ID"],
            client_secret=environ["MOCK_CLIENT_SECRET"],
        )
