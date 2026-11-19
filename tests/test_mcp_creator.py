"""Tests for the real creator: approved drafts are created through the MCP create_activity tool.

An in-memory FastMCP server is wired to the mock API in the same process, so nothing touches a network
and nothing calls OpenAI. 'Today' is fixed at 1 November 2026, as in the golden cases.
"""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from assistant.activity_creator import ActivityCreator, new_idempotency_key
from assistant.graph import approve_again, build_graph
from assistant.mcp_activities import McpActivityChecker
from assistant.mcp_claims import McpClaimSource
from assistant.mcp_creator import McpActivityCreator
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, login
from tests.test_activity_draft import make_draft
from tests.test_agent_routing import FakeChatModel, FakeRetriever, label

GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}
SECRET = "test-approval-secret-123456"
TODAY = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
RELEASE = "Kufri 2024.1"
CLAIM = "CLM-2024-001"
DRAFT: dict[str, Any] = {
    "claimId": CLAIM,
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}


def make_client(app: FastAPI, secret: str | None = SECRET) -> Client:
    api = MockApiClient(TestClient(app), CLIENT_ID, CLIENT_SECRET)
    return Client(build_server(api, clock=lambda: TODAY, approval_secret=secret))


def make_creator(app: FastAPI, **kwargs: Any) -> McpActivityCreator:
    return McpActivityCreator(
        make_client(app), kwargs.pop("secret", SECRET), clock=lambda: TODAY, **kwargs
    )


def activity_count(app: FastAPI, claim_id: str = CLAIM) -> int:
    client = TestClient(app)
    response = client.get(
        f"/claims/{claim_id}/activities",
        headers=login(client) | {"X-GW-Release": RELEASE},
    )
    assert response.status_code == 200
    return len(response.json())


@pytest.fixture
def creator(app: FastAPI) -> McpActivityCreator:
    return make_creator(app)


def test_it_satisfies_the_activity_creator_interface(creator) -> None:
    assert isinstance(creator, ActivityCreator)


# ---- creating ---------------------------------------------------------------------------------


async def test_an_approved_draft_is_created_once_and_returned_as_the_api_made_it(
    app: FastAPI, creator
) -> None:
    before = activity_count(app)
    result = await creator.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    assert result.status == "created" and result.message == ""
    assert result.activity and result.activity["activityId"].startswith("ACT-")
    assert result.activity["claimId"] == CLAIM
    assert result.activity["subject"] == "Request the police report"
    assert result.activity["status"] == "Open"
    assert activity_count(app) == before + 1


async def test_golden_g12_the_same_reference_a_second_time_makes_no_second_activity(
    app: FastAPI, creator
) -> None:
    case = GOLDEN["G12"]
    key = new_idempotency_key()
    before = activity_count(app)
    first = await creator.create(CLAIM, case["release"], DRAFT, key)
    second = await creator.create(CLAIM, case["release"], DRAFT, key)
    assert first.status == "created"
    assert second.status == "duplicate" and second.activity is None
    assert "already been created" in second.message and "[" not in second.message
    assert (
        activity_count(app)
        == before + case["expect"]["activities_created"]
        == before + 1
    )


async def test_a_different_reference_is_a_different_approval(
    app: FastAPI, creator
) -> None:
    before = activity_count(app)
    first = await creator.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    second = await creator.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    assert first.status == second.status == "created"
    assert activity_count(app) == before + 2


async def test_golden_g14_priority_is_ignored_on_the_deprecated_release_with_a_warning(
    app: FastAPI, creator
) -> None:
    case = GOLDEN["G14"]
    result = await creator.create(
        case["input"]["claim_id"],
        case["release"],
        case["input"]["payload"],
        new_idempotency_key(),
    )
    assert result.status == "created"
    assert [w.code for w in result.warnings] == ["PRIORITY_IGNORED"]
    assert result.activity and result.activity.get("priority") != "high"


# ---- nothing is written when it should not be -------------------------------------------------


async def test_golden_g13_the_tool_refuses_without_an_approval(app: FastAPI) -> None:
    before = activity_count(app)
    async with make_client(app) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(
                "create_activity",
                {
                    "claim_id": CLAIM,
                    "release": RELEASE,
                    "activity": DRAFT,
                    "approval": {},
                },
            )
    assert "APPROVAL_REQUIRED" in str(raised.value)
    assert activity_count(app) == before


async def test_a_closed_claim_is_refused_and_nothing_is_written(
    app: FastAPI, creator
) -> None:
    case = GOLDEN["G11"]
    claim = case["input"]["claim_id"]
    before = activity_count(app, claim)
    result = await creator.create(
        claim, RELEASE, case["input"]["payload"], new_idempotency_key()
    )
    assert result.status == "refused" and "Closed" in result.message
    assert result.message.startswith("The draft is not valid")
    assert activity_count(app, claim) == before


async def test_a_draft_that_breaks_a_rule_is_refused_even_though_it_was_approved(
    app: FastAPI, creator
) -> None:
    """The tool checks the draft itself, so an approved but invalid draft is still not written."""
    before = activity_count(app)
    result = await creator.create(
        CLAIM, RELEASE, DRAFT | {"dueDate": "2026-10-01"}, new_idempotency_key()
    )
    assert result.status == "refused" and "PAST_DATE" in result.message
    assert activity_count(app) == before


async def test_an_expired_approval_is_refused(app: FastAPI) -> None:
    old = McpActivityCreator(
        make_client(app), SECRET, clock=lambda: TODAY - timedelta(minutes=11)
    )
    before = activity_count(app)
    result = await old.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    assert result.status == "refused" and "expired" in result.message
    assert "[" not in result.message and activity_count(app) == before


async def test_an_approval_signed_with_the_wrong_secret_is_refused(
    app: FastAPI,
) -> None:
    forged = make_creator(app, secret="a-different-secret-987654")
    before = activity_count(app)
    result = await forged.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    assert result.status == "refused" and "does not match" in result.message
    assert activity_count(app) == before


async def test_a_server_without_the_secret_has_no_create_tool_so_nothing_is_written(
    app: FastAPI,
) -> None:
    readonly = McpActivityCreator(make_client(app, secret=None), SECRET, lambda: TODAY)
    before = activity_count(app)
    result = await readonly.create(CLAIM, RELEASE, DRAFT, new_idempotency_key())
    assert result.status == "failed" and result.message
    assert activity_count(app) == before


async def test_an_unknown_release_is_a_failure_with_nothing_written(
    app: FastAPI, creator
) -> None:
    before = activity_count(app)
    result = await creator.create(CLAIM, "Kufri 1999.9", DRAFT, new_idempotency_key())
    assert result.status == "failed" and "Unknown release" in result.message
    assert activity_count(app) == before


# ---- results that cannot be trusted -----------------------------------------------------------


class FakeClient:
    """A client whose tool answers, or breaks, as scripted."""

    def __init__(self, answer: Any = None, error: Exception | None = None) -> None:
        self.answer, self.error = answer, error

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def call_tool(self, name: str, arguments: dict) -> Any:
        if self.error:
            raise self.error
        return type("Result", (), {"structured_content": self.answer})()


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"created": False, "activity": {"activityId": "ACT-1"}},
        {"created": True},
        {"created": True, "activity": "ACT-1"},
        "created",
    ],
)
async def test_an_answer_that_does_not_clearly_say_created_is_never_reported_as_created(
    answer: Any,
) -> None:
    result = await McpActivityCreator(FakeClient(answer), SECRET).create(  # type: ignore[arg-type]
        CLAIM, RELEASE, DRAFT, new_idempotency_key()
    )
    assert result.status == "failed" and "couldn't confirm" in result.message
    assert "activity list" not in result.message  # the app has no such screen


async def test_a_dropped_connection_is_reported_as_unconfirmed_not_raised() -> None:
    result = await McpActivityCreator(
        FakeClient(error=ConnectionError("x")), SECRET
    ).create(  # type: ignore[arg-type]
        CLAIM, RELEASE, DRAFT, new_idempotency_key()
    )
    assert result.status == "failed" and "Approving again is safe" in result.message


async def test_neither_the_secret_nor_the_signature_appears_in_any_result(
    app: FastAPI, creator
) -> None:
    key = new_idempotency_key()
    first = await creator.create(CLAIM, RELEASE, DRAFT, key)
    second = await creator.create(CLAIM, RELEASE, DRAFT, key)
    refused = await creator.create(
        CLAIM, RELEASE, DRAFT | {"dueDate": "2020-01-01"}, key
    )
    text = repr((first, second, refused))
    assert SECRET not in text and "signature" not in text


# ---- the whole route, with the real tools and only the model scripted --------------------------


async def build(app: FastAPI, *drafts: Any):
    client = make_client(app)
    model = FakeChatModel(label("create_activity", CLAIM), *drafts)
    creator = McpActivityCreator(client, SECRET, clock=lambda: TODAY)
    graph = build_graph(
        model,
        FakeRetriever(),
        McpClaimSource(client),
        McpActivityChecker(client),
        creator,
        today=lambda: date(2026, 11, 1),
    )
    config = {"configurable": {"thread_id": "e2e"}}
    state = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    "Create a follow-up on CLM-2024-001 to request the repair estimate by 20 November 2026"
                )
            ],
            "product": "Guidewire ClaimCenter",
            "release": RELEASE,
        },
        config,
    )
    return graph, config, state, model, creator


async def test_end_to_end_approve_creates_once_and_approving_again_makes_no_second(
    app: FastAPI,
) -> None:
    before = activity_count(app)
    graph, config, state, model, creator = await build(app, make_draft())
    assert (
        state["__interrupt__"] and activity_count(app) == before
    )  # waiting, nothing written
    done = await graph.ainvoke(Command(resume="approve"), config)
    assert done["result"]["status"] == "created"
    assert done["result"]["activity"]["activityId"].startswith("ACT-")
    assert "Created activity ACT-" in done["result"]["message"]
    assert activity_count(app) == before + 1
    again = await approve_again(graph, config, creator)
    assert again["status"] == "duplicate" and "already been created" in again["message"]
    assert activity_count(app) == before + 1  # golden G12: still only one


async def test_end_to_end_reject_writes_nothing(app: FastAPI) -> None:
    before = activity_count(app)
    graph, config, *_ = await build(app, make_draft())
    done = await graph.ainvoke(Command(resume="reject"), config)
    assert done["result"]["status"] == "rejected"
    assert activity_count(app) == before


async def test_end_to_end_the_secret_and_signature_never_reach_the_model_or_the_state(
    app: FastAPI,
) -> None:
    graph, config, state, model, creator = await build(app, make_draft())
    done = await graph.ainvoke(Command(resume="approve"), config)
    await approve_again(graph, config, creator)
    everything = repr(done) + repr(await graph.aget_state(config)) + repr(model.calls)
    assert SECRET not in everything and "signature" not in everything
