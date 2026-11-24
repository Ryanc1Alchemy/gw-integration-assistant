"""Tests for the real activity checker: the agent validates drafts through the MCP validate_activity tool.

An in-memory FastMCP server is wired to the mock API in the same process, so nothing touches a network
and nothing calls OpenAI. 'Today' is fixed at 1 November 2026, as in the golden cases.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.messages import HumanMessage

from assistant.activity_checker import ActivityChecker
from assistant.graph import build_graph
from assistant.mcp_activities import McpActivityChecker
from assistant.mcp_claims import McpClaimSource
from data_pack.loaders import load_activity_example
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, login
from tests.test_activity_draft import make_draft
from tests.test_agent_routing import FakeChatModel, FakeCreator, FakeRetriever, label

GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}
TODAY = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
RELEASE = "Kufri 2024.1"
CLAIM = "CLM-2024-001"
GOOD: dict[str, Any] = {
    "claimId": CLAIM,
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}


def make_client(app: FastAPI, secret: str = CLIENT_SECRET) -> Client:
    api = MockApiClient(TestClient(app), CLIENT_ID, secret)
    return Client(build_server(api, clock=lambda: TODAY))


@pytest.fixture
def checker(app: FastAPI) -> McpActivityChecker:
    return McpActivityChecker(make_client(app))


def codes(issues) -> list[str]:
    return sorted(issue.code for issue in issues)


def test_it_satisfies_the_activity_checker_interface(checker) -> None:
    assert isinstance(checker, ActivityChecker)


async def test_a_good_draft_is_valid_with_no_errors_or_warnings(checker) -> None:
    report = await checker.validate(CLAIM, RELEASE, GOOD)
    assert report.status == "checked" and report.valid is True
    assert report.errors == () and report.warnings == ()


async def test_golden_g09_the_trainers_example_activity_is_valid(checker) -> None:
    case = GOLDEN["G09"]
    example = load_activity_example()
    report = await checker.validate(case["input"]["claim_id"], case["release"], example)
    assert report.valid is case["expect"]["valid"]
    assert codes(report.errors) == case["expect"]["error_codes"]


async def test_golden_g10_all_three_faults_are_reported_together_by_code(
    checker,
) -> None:
    case = GOLDEN["G10"]
    report = await checker.validate(
        case["input"]["claim_id"], case["release"], case["input"]["payload"]
    )
    assert report.valid is case["expect"]["valid"]
    assert codes(report.errors) == sorted(case["expect"]["error_codes"])
    assert all(issue.message and issue.field for issue in report.errors)


async def test_a_closed_claim_is_refused_before_anything_is_created(checker) -> None:
    """Golden G11's setting: the check stops it, so the mock API is never asked to create."""
    case = GOLDEN["G11"]
    report = await checker.validate(
        case["input"]["claim_id"], case["release"], case["input"]["payload"]
    )
    assert report.valid is False and "CLAIM_CLOSED" in codes(report.errors)


async def test_an_unknown_claim_is_an_error_not_a_crash(checker) -> None:
    report = await checker.validate(
        "CLM-2024-999", RELEASE, GOOD | {"claimId": "CLM-2024-999"}
    )
    assert report.status == "checked" and "CLAIM_NOT_FOUND" in codes(report.errors)


async def test_golden_g14_priority_on_the_deprecated_release_is_a_warning_not_an_error(
    checker,
) -> None:
    case = GOLDEN["G14"]
    report = await checker.validate(
        case["input"]["claim_id"], case["release"], case["input"]["payload"]
    )
    assert report.valid is True and codes(report.warnings) == ["PRIORITY_IGNORED"]


async def test_an_unknown_release_is_unavailable_with_a_plain_message(checker) -> None:
    report = await checker.validate(CLAIM, "Kufri 1999.9", GOOD)
    assert report.status == "unavailable" and report.valid is False
    assert "Unknown release" in report.message and not report.message.endswith("]")


async def test_a_login_failure_is_unavailable_never_valid(app: FastAPI) -> None:
    report = await McpActivityChecker(make_client(app, secret="wrong")).validate(
        CLAIM, RELEASE, GOOD
    )
    assert report.status == "unavailable" and report.valid is False and report.message


async def test_a_tool_answer_in_an_unexpected_shape_is_unavailable() -> None:
    class Result:
        structured_content = {"valid": "yes", "errors": [], "warnings": []}

    class OddClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def call_tool(self, name: str, arguments: dict) -> Result:
            return Result()

    report = await McpActivityChecker(OddClient()).validate(CLAIM, RELEASE, GOOD)  # type: ignore[arg-type]
    assert report.status == "unavailable" and report.valid is False


async def test_valid_is_never_trusted_over_the_errors_beside_it() -> None:
    class Result:
        structured_content = {
            "valid": True,
            "errors": [{"field": "dueDate", "code": "PAST_DATE", "message": "Past."}],
            "warnings": [],
        }

    class OddClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def call_tool(self, name: str, arguments: dict) -> Result:
            return Result()

    report = await McpActivityChecker(OddClient()).validate(CLAIM, RELEASE, GOOD)  # type: ignore[arg-type]
    assert report.status == "checked" and report.valid is False


# ---- the whole route, with the real tools and only the model scripted --------------------------


def activity_count(app: FastAPI, claim_id: str) -> int:
    client = TestClient(app)
    response = client.get(
        f"/claims/{claim_id}/activities",
        headers=login(client) | {"X-GW-Release": RELEASE},
    )
    assert response.status_code == 200
    return len(response.json())


async def run_route(app: FastAPI, request: str, claim_id: str, *drafts: Any):
    client = make_client(app)
    model = FakeChatModel(label("create_activity", claim_id), *drafts)
    graph = build_graph(
        model,
        FakeRetriever(),
        McpClaimSource(client),
        McpActivityChecker(client),
        FakeCreator(),
        today=lambda: date(2026, 11, 1),
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(request)],
            "product": "Guidewire ClaimCenter",
            "release": RELEASE,
        },
        {"configurable": {"thread_id": "e2e"}},
    )
    return state, model


async def test_end_to_end_a_valid_draft_is_ready_and_the_mock_api_is_unchanged(
    app: FastAPI,
) -> None:
    before = activity_count(app, CLAIM)
    state, _ = await run_route(
        app,
        "Create a follow-up on CLM-2024-001 to request the repair estimate by 20 November 2026",
        CLAIM,
        make_draft(),
    )
    result = state["result"]
    assert result["status"] == "ready_for_approval" and result["draft"]
    assert activity_count(app, CLAIM) == before  # drafting and checking write nothing


async def test_end_to_end_a_past_date_is_caught_by_the_real_rules_and_redrafted(
    app: FastAPI,
) -> None:
    state, model = await run_route(
        app,
        # "next week" is not a date that code can work out, so the model's own (past) date reaches the rules
        "Create a follow-up on CLM-2024-001 to request the repair estimate by next week",
        CLAIM,
        make_draft(dueDate="2026-10-01"),
        make_draft(),
    )
    assert state["result"]["status"] == "ready_for_approval"
    feedback = model.calls[2][2].content
    assert "has already passed" in feedback and "01/10/2026" in feedback


async def test_end_to_end_a_closed_claim_is_explained_with_the_real_message(
    app: FastAPI,
) -> None:
    state, model = await run_route(
        app,
        "Create a follow-up on CLM-2024-002 to request the settlement letter",
        "CLM-2024-002",
        make_draft(claimId="CLM-2024-002", subject="Request the settlement letter"),
    )
    result = state["result"]
    assert result["status"] == "claim_not_open"
    assert "[CLAIM_CLOSED]" in result["message"] and "Closed" in result["message"]
    assert len(model.calls) == 2  # classify and one draft: no pointless redraft
