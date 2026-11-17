"""The interface the agent uses to read a claim, and the plain shape it returns.

Nothing here imports FastMCP, httpx or the mock API. The graph only knows this interface, so the
claim can come from the MCP ``get_claim`` tool in the application and from a fake in tests.
"""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

LookupStatus = Literal["ok", "not_found", "error"]


@dataclass(frozen=True)
class ClaimLookup:
    """The outcome of reading one claim: a status, the claim exactly as held, and a plain message."""

    status: LookupStatus
    claim: dict[str, Any] | None = None
    message: str = ""


@runtime_checkable
class ClaimSource(Protocol):
    """Anything that can read one fictional claim for the selected release."""

    async def get_claim(self, claim_id: str, release: str) -> ClaimLookup:
        """Return the claim exactly as held, or say plainly why it could not be read."""
