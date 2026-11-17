"""The interface the agent uses to check a drafted activity, and the plain shapes it returns.

Nothing here imports FastMCP, httpx or the mock API. The graph only knows this interface, so the
checks can come from the MCP ``validate_activity`` tool in the application and from a fake in tests.
"""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

CheckStatus = Literal["checked", "unavailable"]


@dataclass(frozen=True)
class Issue:
    """One problem or warning found in a draft: the field, a stable code, and a plain message."""

    field: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of checking a draft.

    ``status`` is "checked" when the rules ran (``valid``, ``errors`` and ``warnings`` then say what
    they found) and "unavailable" when they could not run. An unavailable check is never valid.
    """

    status: CheckStatus
    valid: bool = False
    errors: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()
    message: str = ""


@runtime_checkable
class ActivityChecker(Protocol):
    """Anything that can check a drafted activity against the fixed rules. Nothing is written."""

    async def validate(
        self, claim_id: str, release: str, activity: dict[str, Any]
    ) -> ValidationReport:
        """Check the draft for this claim and release, and report every problem found."""
