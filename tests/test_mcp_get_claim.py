"""Tests for the get_claim MCP tool, run through FastMCP's in-memory client."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from fastmcp.exceptions import ToolError

from contracts.releases import release_names
from data_pack.loaders import DATA_DIR, load_json
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from mock_api.main import create_app
from mock_api.settings import Settings
from tests.helpers import CLIENT_ID, CLIENT_SECRET, FakeClock

RAW_CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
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
def server(spy: SpyHttp, clock: FakeClock):
    """The MCP server wired to the mock API in the same process."""
    api = MockApiClient(
        spy, CLIENT_ID, CLIENT_SECRET, sleep=lambda seconds: clock.advance(seconds)
    )
    return build_server(api)


async def get_claim(server, claim_id: str, release: str = "Kufri 2024.1"):
    """Call the tool and return the result."""
    async with Client(server) as client:
        return await client.call_tool(
            "get_claim", {"claim_id": claim_id, "release": release}
        )


async def test_only_the_planned_tools_are_exposed(server) -> None:
    """The whitelist: the assistant can reach exactly these tools so far, and nothing else."""
    async with Client(server) as client:
        names = sorted(tool.name for tool in await client.list_tools())
    assert names == ["get_claim", "validate_activity"]


async def test_the_tool_description_tells_the_assistant_not_to_invent_details(
    server,
) -> None:
    """The docstring drives tool choice, so it must say what the tool is for and its limits."""
    async with Client(server) as client:
        tool = (await client.list_tools())[0]
    assert tool.description
    assert "claim" in tool.description.lower()
    assert "invent" in tool.description.lower()
    assert set(tool.inputSchema["properties"]) == {"claim_id", "release"}
    assert set(tool.inputSchema["required"]) == {"claim_id", "release"}


@pytest.mark.parametrize("claim", RAW_CLAIMS, ids=lambda claim: claim["claimId"])
async def test_a_claim_comes_back_exactly_as_the_mock_api_holds_it(
    server, claim: dict[str, Any]
) -> None:
    """Nothing is added, dropped or changed on the way through the tool."""
    result = await get_claim(server, claim["claimId"])
    assert result.is_error is False
    assert result.structured_content == claim
    assert result.data == claim


async def test_the_result_never_contains_a_token(server) -> None:
    """The login token stays inside the client."""
    result = await get_claim(server, "CLM-2024-001")
    assert "access_token" not in json.dumps(result.structured_content)
    assert "Bearer" not in json.dumps(result.structured_content)


async def test_an_unknown_claim_is_a_plain_tool_error_not_fake_data(server) -> None:
    """The assistant gets a clear 'not found' error and no claim."""
    with pytest.raises(ToolError) as raised:
        await get_claim(server, "CLM-2024-999")
    assert (
        str(raised.value) == "No claim with ID 'CLM-2024-999' exists. [CLAIM_NOT_FOUND]"
    )


async def test_an_unknown_release_is_refused_before_any_request_is_made(
    server, spy: SpyHttp
) -> None:
    """A release the trainer does not list is rejected without calling the mock API."""
    with pytest.raises(ToolError) as raised:
        await get_claim(server, "CLM-2024-001", release="Kufri 2099.9")
    assert "Unknown release" in str(raised.value)
    assert all(name in str(raised.value) for name in release_names())
    assert spy.requests == []


@pytest.mark.parametrize("release", release_names())
async def test_each_supported_release_can_read_a_claim(server, release: str) -> None:
    """Claim lookup works on all three releases."""
    result = await get_claim(server, "CLM-2024-001", release=release)
    assert result.structured_content["claimId"] == "CLM-2024-001"


async def test_the_selected_release_is_sent_to_the_mock_api(
    server, spy: SpyHttp
) -> None:
    """The release travels as the X-GW-Release header."""
    await get_claim(server, "CLM-2024-001", release="Kufri 2023.2")
    claim_request = next(request for request in spy.requests if request[0] == "GET")
    assert claim_request[2]["X-GW-Release"] == "Kufri 2023.2"
    assert claim_request[2]["Authorization"].startswith("Bearer ")


async def test_the_login_is_done_once_for_several_calls(server, spy: SpyHttp) -> None:
    """The token is reused between tool calls."""
    for claim_id in ("CLM-2024-001", "CLM-2024-002", "CLM-2024-003"):
        await get_claim(server, claim_id)
    assert sum(1 for request in spy.requests if request[0] == "POST") == 1


async def test_a_claim_id_cannot_climb_out_of_the_claims_path(
    server, spy: SpyHttp
) -> None:
    """Odd characters in an ID are encoded, so they cannot reach another endpoint."""
    with pytest.raises(ToolError):
        await get_claim(server, "../claims/CLM-2024-001")
    sent = next(request[1] for request in spy.requests if request[0] == "GET")
    assert "/" not in sent.removeprefix("/claims/")


async def test_a_mock_api_that_is_down_gives_a_readable_error() -> None:
    """If the mock API cannot be reached the assistant is told so plainly."""

    class Down:
        def get(self, url: str, *, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

        def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

    down_server = build_server(MockApiClient(Down(), CLIENT_ID, CLIENT_SECRET))
    with pytest.raises(ToolError) as raised:
        await get_claim(down_server, "CLM-2024-001")
    assert "Could not reach the mock ClaimCenter API" in str(raised.value)
    assert "SERVER_UNREACHABLE" in str(raised.value)


async def test_wrong_credentials_are_reported_without_showing_them(
    clock: FakeClock,
) -> None:
    """A bad demo credential gives a clear error that does not repeat the secret."""
    app = create_app(
        Settings(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, clock=clock)
    )
    wrong = build_server(MockApiClient(TestClient(app), CLIENT_ID, "not-the-secret"))
    with pytest.raises(ToolError) as raised:
        await get_claim(wrong, "CLM-2024-001")
    assert "INVALID_CREDENTIALS" in str(raised.value)
    assert "not-the-secret" not in str(raised.value)


async def test_the_tool_waits_and_retries_when_the_mock_api_is_rate_limited(
    clock: FakeClock,
) -> None:
    """With a limit of 3 requests a minute, the third call hits a 429, waits, and still succeeds."""
    limited = create_app(
        Settings(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            rate_limit_per_minute=3,
            clock=clock,
        )
    )
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        clock.advance(seconds)

    api = MockApiClient(TestClient(limited), CLIENT_ID, CLIENT_SECRET, sleep=wait)
    limited_server = build_server(api)
    # The login plus three reads is four requests, so the last read is limited once.
    for _ in range(3):
        result = await get_claim(limited_server, "CLM-2024-001")
        assert result.structured_content["claimId"] == "CLM-2024-001"
    assert waits == [60.0]  # one wait, for the full Retry-After the mock API sent


async def test_golden_case_g07_the_expected_fields_are_what_the_tool_returns(
    server,
) -> None:
    """The data behind golden case G07 (the summary) is exactly what the tool returns."""
    case = GOLDEN["G07"]
    result = await get_claim(server, case["input"]["claim_id"])
    for name, value in case["expect"]["fields"].items():
        assert result.structured_content[name] == value


async def test_golden_case_g08_an_unknown_claim_is_not_found(server) -> None:
    """The data behind golden case G08: an unknown claim is reported, not invented."""
    case = GOLDEN["G08"]
    with pytest.raises(ToolError) as raised:
        await get_claim(server, case["input"]["claim_id"])
    assert "No claim with ID" in str(raised.value)
