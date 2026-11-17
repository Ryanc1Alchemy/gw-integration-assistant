"""Check a drafted activity through the MCP ``validate_activity`` tool (the real ActivityChecker).

The tool applies fixed rules and writes nothing. This adapter turns its answer into a
``ValidationReport``. If the tool fails or answers in an unexpected shape, the report says the check
was unavailable, and an unavailable check is never treated as valid.
"""

from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError

from assistant.activity_checker import Issue, ValidationReport
from assistant.mcp_claims import _TRAILING_CODE

_UNEXPECTED = "The checking tool returned an answer I could not read."


def _issues(raw: Any) -> tuple[Issue, ...] | None:
    """Issues from the tool's list of {field, code, message}, or None if it is not that shape."""
    if not isinstance(raw, list):
        return None
    issues: list[Issue] = []
    for item in raw:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) for key in ("field", "code", "message")
        ):
            return None
        issues.append(Issue(item["field"], item["code"], item["message"]))
    return tuple(issues)


class McpActivityChecker:
    """An ActivityChecker that calls the validate_activity tool through a FastMCP client."""

    def __init__(self, client: Client) -> None:
        self._client = client

    async def validate(
        self, claim_id: str, release: str, activity: dict[str, Any]
    ) -> ValidationReport:
        """Call validate_activity and return what it found, or an unavailable report."""
        try:
            async with self._client:
                result = await self._client.call_tool(
                    "validate_activity",
                    {"claim_id": claim_id, "release": release, "activity": activity},
                )
        except ToolError as error:
            message = _TRAILING_CODE.sub("", str(error)).strip()
            return ValidationReport("unavailable", message=message or _UNEXPECTED)
        data = result.structured_content
        if not isinstance(data, dict) or not isinstance(data.get("valid"), bool):
            return ValidationReport("unavailable", message=_UNEXPECTED)
        errors, warnings = _issues(data.get("errors")), _issues(data.get("warnings"))
        if errors is None or warnings is None:
            return ValidationReport("unavailable", message=_UNEXPECTED)
        # Never trust "valid" over the errors beside it.
        return ValidationReport(
            "checked", data["valid"] and not errors, errors, warnings
        )
