"""The MCP server. Run it over stdio with ``python -m mcp_server.server``.

The assistant can only reach the mock ClaimCenter API through the tools defined here:
``get_claim`` reads a claim and ``validate_activity`` checks a drafted activity.
"""

import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from contracts.activity import ValidationIssue, claim_status_issue
from contracts.activity import validate_activity as check_draft
from contracts.release_rules import release_issues
from contracts.releases import UnknownReleaseError, resolve_release
from mcp_server.mock_client import ClientSettings, MockApiClient, MockApiError


def _utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


def _tool_message(error: MockApiError) -> str:
    """The message the assistant sees when the mock API refuses a request."""
    if error.code == "CLAIM_NOT_FOUND":
        return error.message
    return f"{error.message} [{error.code}]"


def _chosen_release(release: str) -> str:
    """The release to use, or a tool error that lists the supported ones."""
    try:
        return resolve_release(release)
    except UnknownReleaseError as exc:
        raise ToolError(str(exc)) from exc


def _claim_path(claim_id: str) -> str:
    """The mock API path for a claim, with the ID encoded so it cannot change the path."""
    return f"/claims/{quote(claim_id, safe='')}"


def build_server(
    api: MockApiClient, clock: Callable[[], datetime] = _utc_now
) -> FastMCP:
    """Build the MCP server around a client for the mock API.

    The clock decides what "today" is for due dates; tests pass a fixed one.
    """
    mcp = FastMCP(
        "claimcenter-tools",
        instructions=(
            "Tools for reading fictional ClaimCenter data from the mock API and checking "
            "drafted activities. Only state what a tool returns; never invent claim details."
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
        chosen = _chosen_release(release)
        try:
            return api.get(_claim_path(claim_id), chosen)
        except MockApiError as exc:
            raise ToolError(_tool_message(exc)) from exc

    @mcp.tool
    def validate_activity(
        claim_id: str, release: str, activity: dict[str, Any]
    ) -> dict[str, Any]:
        """Check a drafted activity and list every reason it cannot be created. Nothing is written.

        Call this on every draft before asking the user to approve it. It applies fixed rules,
        not judgement: the training schema, no unsupported fields, the due date, text lengths,
        the claim ID, whether the claim exists and is Open or Reopened, and what the selected
        release supports. The result has `valid`, a list of `errors` that must be fixed, and a
        list of `warnings` the user should know about (the draft is still valid with warnings).
        Show the user every error and warning in plain English. Never say a draft is valid
        unless `valid` is true, and never change a draft just to hide an error.

        Args:
            claim_id: The claim the activity is for, for example CLM-2024-001.
            release: The Guidewire release the user selected, for example Kufri 2024.1.
            activity: The drafted activity as an object: claimId, subject, activityType
                (inspection, followup or document_request), dueDate (YYYY-MM-DD), and
                optionally assignedUser, priority (low, normal or high) and notes.
        """
        chosen = _chosen_release(release)
        errors: list[ValidationIssue] = check_draft(
            activity, claim_id, today=clock().date()
        )
        try:
            claim = api.get(_claim_path(claim_id), chosen)
        except MockApiError as exc:
            if exc.code != "CLAIM_NOT_FOUND":
                raise ToolError(_tool_message(exc)) from exc
            errors.append(
                ValidationIssue(
                    field="claimId", code="CLAIM_NOT_FOUND", message=exc.message
                )
            )
        else:
            status_issue = claim_status_issue(claim_id, claim["status"])
            if status_issue is not None:
                errors.append(status_issue)
        release_errors, warnings = release_issues(activity, chosen)
        errors.extend(release_errors)
        return {
            "valid": not errors,
            "claimId": claim_id,
            "release": chosen,
            "errors": [issue.model_dump() for issue in errors],
            "warnings": [issue.model_dump() for issue in warnings],
        }

    return mcp


def build_server_from_env() -> FastMCP:
    """Build the server using the settings in ``.env`` and the environment."""
    load_dotenv()
    settings = ClientSettings.from_env(os.environ)
    http = httpx.Client(base_url=settings.base_url, timeout=10)
    return build_server(MockApiClient(http, settings.client_id, settings.client_secret))


if __name__ == "__main__":
    build_server_from_env().run(show_banner=False)
