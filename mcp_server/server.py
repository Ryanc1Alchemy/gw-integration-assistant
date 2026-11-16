"""The MCP server. Run it over stdio with ``python -m mcp_server.server``.

The assistant can only reach the mock ClaimCenter API through the tools defined here. This
branch adds the first one, ``get_claim``.
"""

import os
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from contracts.releases import UnknownReleaseError, resolve_release
from mcp_server.mock_client import ClientSettings, MockApiClient, MockApiError


def _tool_message(error: MockApiError) -> str:
    """The message the assistant sees when the mock API refuses a request."""
    if error.code == "CLAIM_NOT_FOUND":
        return error.message
    return f"{error.message} [{error.code}]"


def build_server(api: MockApiClient) -> FastMCP:
    """Build the MCP server around a client for the mock API."""
    mcp = FastMCP(
        "claimcenter-tools",
        instructions=(
            "Tools for reading fictional ClaimCenter data from the mock API. "
            "Only state what a tool returns; never invent claim details."
        ),
    )

    @mcp.tool
    def get_claim(claim_id: str, release: str) -> dict[str, Any]:
        """Look up one fictional ClaimCenter claim by its ID, for the selected release.

        Use this whenever a question is about a specific claim, for example "Summarise claim
        CLM-2024-001". It returns exactly the fields the mock ClaimCenter API holds for that
        claim (status, assigned user, loss date, insured name and so on). Never state a claim
        detail that is not in this result. If the claim does not exist you get an error:
        report that the claim was not found and do not invent one.

        Args:
            claim_id: The claim's ID, for example CLM-2024-001.
            release: The Guidewire release the user selected, for example Kufri 2024.1.
        """
        try:
            chosen = resolve_release(release)
        except UnknownReleaseError as exc:
            raise ToolError(str(exc)) from exc
        try:
            return api.get(f"/claims/{quote(claim_id, safe='')}", chosen)
        except MockApiError as exc:
            raise ToolError(_tool_message(exc)) from exc

    return mcp


def build_server_from_env() -> FastMCP:
    """Build the server using the settings in ``.env`` and the environment."""
    load_dotenv()
    settings = ClientSettings.from_env(os.environ)
    http = httpx.Client(base_url=settings.base_url, timeout=10)
    return build_server(MockApiClient(http, settings.client_id, settings.client_secret))


if __name__ == "__main__":
    build_server_from_env().run(show_banner=False)
