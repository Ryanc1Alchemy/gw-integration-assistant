"""Read a claim through the MCP ``get_claim`` tool (the real ClaimSource).

The tool returns exactly the fields the mock API holds, or a ``ToolError`` whose message ends with
the API's error code, for example ``No claim with ID 'X' exists. [CLAIM_NOT_FOUND]``. This adapter
turns that into a ``ClaimLookup``: the code decides the status, and the user sees the plain message.
"""

import re

from fastmcp import Client
from fastmcp.exceptions import ToolError

from assistant.claim_source import ClaimLookup

_TRAILING_CODE = re.compile(r"\s*\[([A-Z][A-Z0-9_]*)\]\s*$")


def _from_tool_error(text: str) -> ClaimLookup:
    """A failed lookup: not found if the code says so, otherwise a general error."""
    match = _TRAILING_CODE.search(text)
    code = match.group(1) if match else None
    message = _TRAILING_CODE.sub("", text).strip()
    status = "not_found" if code == "CLAIM_NOT_FOUND" else "error"
    return ClaimLookup(status, None, message)


class McpClaimSource:
    """A ClaimSource that calls the get_claim tool on an MCP server through a FastMCP client."""

    def __init__(self, client: Client) -> None:
        self._client = client

    async def get_claim(self, claim_id: str, release: str) -> ClaimLookup:
        """Call get_claim and return the claim untouched, or a lookup that says what went wrong."""
        try:
            async with self._client:
                result = await self._client.call_tool(
                    "get_claim", {"claim_id": claim_id, "release": release}
                )
        except ToolError as error:
            return _from_tool_error(str(error))
        claim = result.structured_content
        if not isinstance(claim, dict):
            return ClaimLookup("error", None, "The claim tool returned no claim data.")
        return ClaimLookup("ok", dict(claim), "")
