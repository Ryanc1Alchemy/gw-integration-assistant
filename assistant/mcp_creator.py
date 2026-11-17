"""Create an approved activity through the MCP ``create_activity`` tool (the real ActivityCreator).

This adapter holds the approval secret. When a person approves, it signs an approval for exactly this
claim, release, draft and Idempotency-Key, and sends it with the call. The secret and the signed
record stay in this module and in the tool: they are never returned, so they cannot reach the
language model, the chat or the screen.

The tool checks the approval, checks the draft again with the same rules, and the mock API refuses a
repeated Idempotency-Key. This adapter only turns what comes back into a ``CreationResult``.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError

from assistant.activity_checker import Issue
from assistant.activity_creator import UNCERTAIN_MESSAGE, CreationResult
from assistant.mcp_claims import _TRAILING_CODE
from mcp_server.approval import issue_approval

DUPLICATE_CODE = "DUPLICATE_ACTIVITY"
_NOT_VALID = "The draft is not valid"


def _issues(raw: Any) -> tuple[Issue, ...]:
    """Warnings from the tool's list of {field, code, message}; anything unreadable is left out."""
    if not isinstance(raw, list):
        return ()
    return tuple(
        Issue(item["field"], item["code"], item["message"])
        for item in raw
        if isinstance(item, dict)
        and all(isinstance(item.get(k), str) for k in ("field", "code", "message"))
    )


def _from_tool_error(text: str) -> CreationResult:
    """A refused call: a repeat is a duplicate; failed rules or approval mean nothing was written."""
    match = _TRAILING_CODE.search(text)
    code = match.group(1) if match else None
    message = _TRAILING_CODE.sub("", text).strip()
    if code == DUPLICATE_CODE:
        return CreationResult("duplicate", message=message)
    if text.startswith(_NOT_VALID):
        return CreationResult("refused", message=text)
    if code is not None and code.startswith("APPROVAL_"):
        return CreationResult("refused", message=message)
    return CreationResult("failed", message=message or UNCERTAIN_MESSAGE)


class McpActivityCreator:
    """An ActivityCreator that signs an approval and calls create_activity through a FastMCP client."""

    def __init__(
        self,
        client: Client,
        approval_secret: str,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._secret = approval_secret
        self._clock = clock or (lambda: datetime.now(UTC))

    async def create(
        self,
        claim_id: str,
        release: str,
        activity: dict[str, Any],
        idempotency_key: str,
    ) -> CreationResult:
        """Sign an approval for this exact draft and create it. Call only after a person approved."""
        approval = issue_approval(
            self._secret,
            claim_id,
            release,
            activity,
            idempotency_key,
            now=self._clock(),
        )
        try:
            async with self._client:
                result = await self._client.call_tool(
                    "create_activity",
                    {
                        "claim_id": claim_id,
                        "release": release,
                        "activity": activity,
                        "approval": approval,
                    },
                )
        except ToolError as error:
            return _from_tool_error(str(error))
        except (
            Exception
        ):  # a dropped connection: the write may or may not have happened
            return CreationResult("failed", message=UNCERTAIN_MESSAGE)
        data = result.structured_content
        created = data.get("activity") if isinstance(data, dict) else None
        if not (
            isinstance(data, dict)
            and data.get("created") is True
            and isinstance(created, dict)
        ):
            return CreationResult("failed", message=UNCERTAIN_MESSAGE)
        return CreationResult("created", created, _issues(data.get("warnings")))
