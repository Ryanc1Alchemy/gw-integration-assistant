"""Tests for the validate_activity MCP tool, run through FastMCP's in-memory client."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from fastmcp.exceptions import ToolError

from data_pack.loaders import load_activity_example
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, login

GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}
TODAY = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CLAIM = "CLM-2024-001"
GOOD: dict[str, Any] = {
    "claimId": CLAIM,
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}


class SpyHttp:
    """Wraps the mock API's test client and records every request."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.requests: list[tuple[str, str, dict[str, str]]] = []

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        self.requests.append(("GET", url, headers))
        return self.inner.get(url, headers=headers)

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        self.requests.append(("POST", url, headers))
        return self.inner.post(url, json=json, headers=headers)


@pytest.fixture
def spy(app: FastAPI) -> SpyHttp:
    """A recording client for the mock API."""
    return SpyHttp(TestClient(app))


@pytest.fixture
def server(spy: SpyHttp):
    """The MCP server wired to the mock API, with 'today' fixed at 1 November 2026."""
    api = MockApiClient(spy, CLIENT_ID, CLIENT_SECRET)
    return build_server(api, clock=lambda: TODAY)


async def validate(
    server,
    activity: Any,
    claim_id: str = CLAIM,
    release: str = "Kufri 2024.1",
) -> dict[str, Any]:
    """Call the tool and return its structured result."""
    async with Client(server) as client:
        result = await client.call_tool(
            "validate_activity",
            {"claim_id": claim_id, "release": release, "activity": activity},
        )
    return result.structured_content


def codes(items: list[dict[str, str]]) -> list[str]:
    """The codes in a list of errors or warnings."""
    return [item["code"] for item in items]


async def test_the_tool_description_tells_the_assistant_how_to_use_the_result(
    server,
) -> None:
    """The docstring drives tool choice, so it must explain errors, warnings and honesty."""
    async with Client(server) as client:
        tool = next(
            t for t in await client.list_tools() if t.name == "validate_activity"
        )
    description = tool.description.lower()
    assert "error" in description and "warning" in description
    assert "never say a draft is valid" in description
    assert "nothing is written" in description
    assert set(tool.inputSchema["required"]) == {"claim_id", "release", "activity"}


async def test_the_trainers_example_is_valid_golden_case_g09(server) -> None:
    """Golden case G09 through the tool, with 'today' fixed before the example's due date."""
    case = GOLDEN["G09"]
    result = await validate(
        server, load_activity_example(), case["input"]["claim_id"], case["release"]
    )
    assert result == {
        "valid": True,
        "claimId": CLAIM,
        "release": "Kufri 2024.1",
        "errors": [],
        "warnings": [],
    }


async def test_a_draft_with_several_mistakes_lists_every_reason_golden_case_g10(
    server,
) -> None:
    """Golden case G10 through the tool: all three problems come back at once."""
    case = GOLDEN["G10"]
    result = await validate(
        server, case["input"]["payload"], case["input"]["claim_id"], case["release"]
    )
    assert result["valid"] is False
    assert sorted(codes(result["errors"])) == sorted(case["expect"]["error_codes"])


async def test_draft_errors_and_claim_errors_are_reported_together(server) -> None:
    """A bad draft for a closed claim lists both kinds of problem."""
    bad = GOOD | {
        "claimId": "CLM-2024-002",
        "activityType": "FollowUp",
        "dueDate": "2026-10-01",
    }
    result = await validate(server, bad, "CLM-2024-002")
    assert result["valid"] is False
    assert set(codes(result["errors"])) == {
        "INVALID_ACTIVITY_TYPE",
        "PAST_DATE",
        "CLAIM_CLOSED",
    }


async def test_a_closed_claim_is_an_error_even_for_a_perfect_draft(server) -> None:
    """The claim must be open: this is the same message the mock API gives on create."""
    result = await validate(server, GOOD | {"claimId": "CLM-2024-002"}, "CLM-2024-002")
    assert result["valid"] is False
    assert codes(result["errors"]) == ["CLAIM_CLOSED"]
    assert "Reopen the claim first" in result["errors"][0]["message"]


async def test_a_reopened_claim_is_valid(server) -> None:
    """Reopened claims accept activities."""
    result = await validate(server, GOOD | {"claimId": "CLM-2024-003"}, "CLM-2024-003")
    assert result["valid"] is True
    assert result["errors"] == []


async def test_an_unknown_claim_is_an_error_and_the_draft_is_still_checked(
    server,
) -> None:
    """The claim cannot be found, and the draft's own mistakes are listed as well."""
    bad = GOOD | {"claimId": "CLM-2024-999", "activityType": "FollowUp"}
    result = await validate(server, bad, "CLM-2024-999")
    assert result["valid"] is False
    assert set(codes(result["errors"])) == {"CLAIM_NOT_FOUND", "INVALID_ACTIVITY_TYPE"}
    not_found = next(e for e in result["errors"] if e["code"] == "CLAIM_NOT_FOUND")
    assert not_found["message"] == "No claim with ID 'CLM-2024-999' exists."


async def test_a_claim_id_that_does_not_match_the_draft_is_an_error(server) -> None:
    """The claim in the draft must be the claim being validated."""
    result = await validate(server, GOOD | {"claimId": "CLM-2024-003"}, CLAIM)
    assert codes(result["errors"]) == ["CLAIM_ID_MISMATCH"]


async def test_priority_on_the_old_release_is_a_warning_and_the_draft_stays_valid(
    server,
) -> None:
    """On 2023.1 the server ignores priority, so the draft is valid with a warning."""
    result = await validate(server, GOOD | {"priority": "high"}, release="Kufri 2023.1")
    assert result["valid"] is True
    assert result["errors"] == []
    assert codes(result["warnings"]) == ["PRIORITY_IGNORED"]
    assert result["warnings"][0]["field"] == "priority"


@pytest.mark.parametrize("release", ["Kufri 2024.1", "Kufri 2023.2"])
async def test_priority_on_a_release_that_has_it_gives_no_warning(
    server, release: str
) -> None:
    """From 2023.2 priority is supported."""
    result = await validate(server, GOOD | {"priority": "high"}, release=release)
    assert result["valid"] is True
    assert result["warnings"] == []


async def test_an_invalid_priority_is_an_error_and_not_also_a_warning(server) -> None:
    """A bad priority is reported once, as an error."""
    result = await validate(
        server, GOOD | {"priority": "urgent"}, release="Kufri 2023.1"
    )
    assert codes(result["errors"]) == ["INVALID_PRIORITY"]
    assert result["warnings"] == []


async def test_errors_and_warnings_have_the_trainers_shape(server) -> None:
    """Each entry has exactly field, code and message, as in doc3's errors list."""
    result = await validate(
        server,
        GOOD | {"priority": "high", "dueDate": "2026-10-01"},
        release="Kufri 2023.1",
    )
    entries = result["errors"] + result["warnings"]
    assert entries
    assert all(set(entry) == {"field", "code", "message"} for entry in entries)
    assert all(entry["message"] for entry in entries)


async def test_an_unknown_release_is_refused_before_any_request_is_made(
    server, spy: SpyHttp
) -> None:
    """A release the trainer does not list is a tool error and calls nothing."""
    with pytest.raises(ToolError) as raised:
        await validate(server, GOOD, release="Kufri 2099.9")
    assert "Unknown release" in str(raised.value)
    assert spy.requests == []


async def test_validating_writes_nothing(server, spy: SpyHttp) -> None:
    """The tool only checks: the claim's activity list is still empty afterwards."""
    await validate(server, GOOD)
    activities = spy.inner.get(f"/claims/{CLAIM}/activities", headers=login(spy.inner))
    assert activities.json() == []
    assert not any(
        request[0] == "POST" and "activities" in request[1] for request in spy.requests
    )


@pytest.mark.parametrize("activity", ["a string", 5, ["a", "list"], None])
async def test_a_draft_that_is_not_an_object_is_refused(server, activity: Any) -> None:
    """The tool takes an object, so anything else is rejected before validation."""
    with pytest.raises(ToolError):
        await validate(server, activity)


async def test_a_mock_api_that_is_down_gives_a_readable_error() -> None:
    """If the mock API cannot be reached the assistant is told so plainly."""

    class Down:
        def get(self, url: str, *, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

        def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

    down = build_server(
        MockApiClient(Down(), CLIENT_ID, CLIENT_SECRET), clock=lambda: TODAY
    )
    with pytest.raises(ToolError) as raised:
        await validate(down, GOOD)
    assert "Could not reach the mock ClaimCenter API" in str(raised.value)


async def test_a_bad_demo_credential_is_a_tool_error_not_a_validation_result(
    app: FastAPI,
) -> None:
    """If the tool itself cannot log in, that is an error, not 'the draft is invalid'."""
    wrong = build_server(
        MockApiClient(TestClient(app), CLIENT_ID, "not-the-secret"), clock=lambda: TODAY
    )
    with pytest.raises(ToolError) as raised:
        await validate(wrong, GOOD)
    assert "INVALID_CREDENTIALS" in str(raised.value)
    assert "not-the-secret" not in str(raised.value)


async def test_the_result_never_contains_a_token(server) -> None:
    """The login token stays inside the client."""
    text = json.dumps(await validate(server, GOOD))
    assert "access_token" not in text and "Bearer" not in text
