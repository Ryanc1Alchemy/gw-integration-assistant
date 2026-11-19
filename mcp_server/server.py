"""The MCP server. Run it over stdio with ``python -m mcp_server.server``.

The assistant can only reach the mock ClaimCenter API through the tools defined here:
``get_claim`` reads a claim, ``validate_activity`` checks a drafted activity, and
``create_activity`` creates one, but only with a valid approval from a person. It also offers two
read-only resources: the glossary and the activity schema.
"""

import logging
import os
from collections.abc import Callable, Mapping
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
from mcp_server.approval import ApprovalError, secret_from_env, verify_approval
from mcp_server.mock_client import ClientSettings, MockApiClient, MockApiError
from mcp_server.resources import register_resources

# FastMCP logs "Error calling tool ..." whenever a tool refuses something. Refusals are expected here (an
# unknown claim, a repeated approval, an invalid draft) and the app shows them as plain messages, so in
# the terminal those lines only look like failures. The server hides them unless SHOW_TOOL_ERRORS=1.
TOOL_LOGGER = "fastmcp.server.server"
SHOW_TOOL_ERRORS = "SHOW_TOOL_ERRORS"


class _ExpectedToolErrors(logging.Filter):
    """Drops only the library's "Error calling tool" lines and nothing else."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Error calling tool")


def hide_expected_tool_errors(environ: Mapping[str, str]) -> bool:
    """Hide the library's tool-refusal log lines unless SHOW_TOOL_ERRORS is 1/true/yes. Returns whether hidden."""
    if (environ.get(SHOW_TOOL_ERRORS) or "").strip().lower() in ("1", "true", "yes"):
        return False
    logging.getLogger(TOOL_LOGGER).addFilter(_ExpectedToolErrors())
    return True


def _utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


def _tool_message(error: MockApiError) -> str:
    """The message the assistant sees when the mock API refuses a request, ending with its code."""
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


def _check_activity(
    api: MockApiClient,
    today: datetime,
    claim_id: str,
    release: str,
    activity: dict[str, Any],
) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    """Every rule for a draft: the draft, the claim, and the release. Returns (errors, warnings).

    Both validate_activity and create_activity use this, so they always agree.
    """
    errors: list[ValidationIssue] = check_draft(activity, claim_id, today=today.date())
    try:
        claim = api.get(_claim_path(claim_id), release)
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
    release_errors, warnings = release_issues(activity, release)
    errors.extend(release_errors)
    return errors, warnings


def _dump(issues: list[ValidationIssue]) -> list[dict[str, str]]:
    """Issues as plain dictionaries with field, code and message."""
    return [issue.model_dump() for issue in issues]


def build_server(
    api: MockApiClient,
    clock: Callable[[], datetime] = _utc_now,
    approval_secret: str | None = None,
) -> FastMCP:
    """Build the MCP server around a client for the mock API.

    The clock decides what "today" is and when an approval was issued; tests pass a fixed one.
    The writing tool, create_activity, exists only when an approval secret is given, so a server
    without one is read-only.
    """
    mcp = FastMCP(
        "claimcenter-tools",
        instructions=(
            "Tools for reading fictional ClaimCenter data from the mock API, checking drafted "
            "activities, and creating them after a person has approved. Only state what a tool "
            "returns; never invent claim details."
        ),
    )

    register_resources(mcp)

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
        errors, warnings = _check_activity(api, clock(), claim_id, chosen, activity)
        return {
            "valid": not errors,
            "claimId": claim_id,
            "release": chosen,
            "errors": _dump(errors),
            "warnings": _dump(warnings),
        }

    if approval_secret is not None:

        @mcp.tool
        def create_activity(
            claim_id: str,
            release: str,
            activity: dict[str, Any],
            approval: dict[str, Any],
        ) -> dict[str, Any]:
            """Create an activity that a person has approved. This is the only tool that writes.

            It refuses unless `approval` is a valid, unexpired approval for exactly this claim,
            release and draft. It checks the draft again itself, with the same rules as
            validate_activity, and refuses if there is any error. An approval can only be used
            once: a repeat is refused with an explanation. The approval record is made by the
            application when the person clicks Approve. Never create, copy or edit an approval
            yourself. If this tool returns an error, show it to the user in plain English and
            stop; do not retry with changes.

            Args:
                claim_id: The claim the activity is for, for example CLM-2024-001.
                release: The Guidewire release the user selected, for example Kufri 2024.1.
                activity: The approved draft, exactly as the person approved it.
                approval: The approval record the application issued for this draft.
            """
            chosen = _chosen_release(release)
            try:
                key = verify_approval(
                    approval_secret, approval, claim_id, chosen, activity, clock()
                )
            except ApprovalError as exc:
                raise ToolError(f"{exc.message} [{exc.code}]") from exc
            errors, warnings = _check_activity(api, clock(), claim_id, chosen, activity)
            if errors:
                problems = "; ".join(f"{e.message} [{e.code}]" for e in errors)
                raise ToolError(
                    f"The draft is not valid, so nothing was created. Problems: {problems}"
                )
            try:
                created = api.post(
                    f"{_claim_path(claim_id)}/activities",
                    chosen,
                    activity,
                    headers={"Idempotency-Key": key},
                )
            except MockApiError as exc:
                raise ToolError(_tool_message(exc)) from exc
            return {"created": True, "activity": created, "warnings": _dump(warnings)}

    return mcp


def build_server_from_env() -> FastMCP:
    """Build the server using the settings in ``.env`` and the environment."""
    load_dotenv()
    settings = ClientSettings.from_env(os.environ)
    secret = secret_from_env(os.environ)
    http = httpx.Client(base_url=settings.base_url, timeout=10)
    return build_server(
        MockApiClient(http, settings.client_id, settings.client_secret),
        approval_secret=secret,
    )


if __name__ == "__main__":
    hide_expected_tool_errors(os.environ)
    build_server_from_env().run(show_banner=False)
