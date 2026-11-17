"""Tests for the real claim source: the agent reads claims through the MCP get_claim tool.

An in-memory FastMCP server is wired to the mock API in the same process, so nothing touches a network
and nothing calls OpenAI.
"""

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.messages import HumanMessage

from assistant.claim_source import ClaimSource
from assistant.graph import build_graph
from assistant.mcp_claims import McpClaimSource
from data_pack.loaders import DATA_DIR, load_json
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, FakeClock
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeCreator,
    FakeRetriever,
    label,
)
from tests.test_claim_summary import GOOD, narrative

RAW_CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
RELEASE = "Kufri 2024.1"


def make_source(app: FastAPI, clock: FakeClock, secret: str = CLIENT_SECRET):
    """A McpClaimSource whose server talks to the mock API."""
    api = MockApiClient(
        TestClient(app),
        CLIENT_ID,
        secret,
        sleep=lambda seconds: clock.advance(seconds),
    )
    return McpClaimSource(Client(build_server(api)))


@pytest.fixture
def source(app: FastAPI, clock: FakeClock) -> McpClaimSource:
    """The real source, reading through the MCP server."""
    return make_source(app, clock)


def test_it_satisfies_the_claim_source_interface(source) -> None:
    assert isinstance(source, ClaimSource)


@pytest.mark.parametrize("claim", RAW_CLAIMS, ids=lambda claim: claim["claimId"])
async def test_each_claim_comes_back_exactly_as_the_mock_api_holds_it(
    source, claim: dict[str, Any]
) -> None:
    """Nothing is added, dropped or changed on the way through the tool and the adapter."""
    lookup = await source.get_claim(claim["claimId"], RELEASE)
    assert lookup.status == "ok" and lookup.claim == claim and lookup.message == ""


async def test_an_unknown_claim_is_not_found_with_a_plain_message(source) -> None:
    """Golden G08: the status comes from the error code, and the user sees the message without it."""
    lookup = await source.get_claim("CLM-2024-999", RELEASE)
    assert lookup.status == "not_found" and lookup.claim is None
    assert lookup.message == "No claim with ID 'CLM-2024-999' exists."


async def test_an_unknown_release_is_a_general_error_with_a_plain_message(
    source,
) -> None:
    lookup = await source.get_claim("CLM-2024-001", "Kufri 1999.9")
    assert lookup.status == "error" and lookup.claim is None
    assert "Unknown release" in lookup.message and "[" not in lookup.message


async def test_a_login_failure_is_a_general_error_not_a_not_found(
    app: FastAPI, clock: FakeClock
) -> None:
    """Any other API error is reported as an error, with the code removed from the message."""
    lookup = await make_source(app, clock, secret="wrong").get_claim(
        "CLM-2024-001", RELEASE
    )
    assert lookup.status == "error" and lookup.claim is None
    assert lookup.message and not lookup.message.rstrip().endswith("]")


async def test_the_claim_summary_route_works_end_to_end_through_the_mcp_tool(
    source,
) -> None:
    """Real graph, real MCP tool, real mock API; only the model is scripted."""
    claim = RAW_CLAIMS[0]
    model = FakeChatModel(
        label("claim_summary", "CLM-2024-001"),
        narrative(),
    )
    graph = build_graph(model, FakeRetriever(), source, FakeChecker(), FakeCreator())
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage("Summarise claim CLM-2024-001")],
            "product": "Guidewire ClaimCenter",
            "release": RELEASE,
        },
        {"configurable": {"thread_id": "e2e"}},
    )
    result = state["result"]
    assert result["status"] == "ok" and result["claim"] == claim
    assert (
        result["narrative"] == GOOD and "- Assigned to: adj_jones" in result["message"]
    )


async def test_an_unknown_claim_end_to_end_is_not_found_and_not_summarised(
    source,
) -> None:
    model = FakeChatModel(label("claim_summary", "CLM-2024-999"))
    graph = build_graph(model, FakeRetriever(), source, FakeChecker(), FakeCreator())
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage("Summarise claim CLM-2024-999")],
            "product": "Guidewire ClaimCenter",
            "release": RELEASE,
        },
        {"configurable": {"thread_id": "e2e2"}},
    )
    assert state["result"]["status"] == "not_found"
    assert "claim" not in state["result"] and len(model.calls) == 1
