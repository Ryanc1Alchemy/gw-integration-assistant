"""Tests for the read-only MCP resources: the glossary and the activity schema."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from mcp.shared.exceptions import McpError

from data_pack.loaders import DATA_DIR, load_glossary, load_openapi
from mcp_server.mock_client import MockApiClient
from mcp_server.resources import ACTIVITY_SCHEMA_URI, GLOSSARY_URI
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS: dict[str, str] = json.loads(
    (Path(__file__).parent / "trainer_checksums.json").read_text(encoding="utf-8")
)
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


class SpyHttp:
    """Wraps the mock API's test client and records every request."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.requests: list[tuple[str, str]] = []

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        self.requests.append(("GET", url))
        return self.inner.get(url, headers=headers)

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        self.requests.append(("POST", url))
        return self.inner.post(url, json=json, headers=headers)


@pytest.fixture
def spy(app: FastAPI) -> SpyHttp:
    """A recording client for the mock API."""
    return SpyHttp(TestClient(app))


@pytest.fixture
def server(spy: SpyHttp):
    """The full server, with approvals configured, so all tools and resources are present."""
    api = MockApiClient(spy, CLIENT_ID, CLIENT_SECRET)
    return build_server(
        api, clock=lambda: NOW, approval_secret="a-test-secret-that-is-long-enough"
    )


async def read(server, uri: str) -> str:
    """Read a resource and return its text."""
    async with Client(server) as client:
        contents = await client.read_resource(uri)
    assert len(contents) == 1
    return contents[0].text


async def test_exactly_two_resources_are_offered_with_plain_descriptions(
    server,
) -> None:
    """The assistant can see just the glossary and the schema, each with a description to choose by."""
    async with Client(server) as client:
        resources = await client.list_resources()
    assert {str(r.uri): r for r in resources}.keys() == {
        GLOSSARY_URI,
        ACTIVITY_SCHEMA_URI,
    }
    by_uri = {str(r.uri): r for r in resources}
    assert by_uri[GLOSSARY_URI].mimeType == "text/markdown"
    assert by_uri[ACTIVITY_SCHEMA_URI].mimeType == "application/json"
    assert "glossary" in by_uri[GLOSSARY_URI].description.lower()
    assert "validate_activity" in by_uri[ACTIVITY_SCHEMA_URI].description
    assert "guidance only" in by_uri[ACTIVITY_SCHEMA_URI].description


async def test_the_tool_whitelist_is_unchanged_by_the_resources(server) -> None:
    """Resources are not tools: the assistant still reaches exactly three tools."""
    async with Client(server) as client:
        names = sorted(tool.name for tool in await client.list_tools())
    assert names == ["create_activity", "get_claim", "validate_activity"]


async def test_the_glossary_is_the_trainers_file_byte_for_byte(server) -> None:
    """The served text hashes to the checksum recorded for the trainer's glossary."""
    text = await read(server, GLOSSARY_URI)
    assert (
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        == CHECKSUMS["data/glossary.md"]
    )
    assert text == (DATA_DIR / "glossary.md").read_bytes().decode("utf-8")


async def test_the_glossary_has_all_sixteen_terms(server) -> None:
    """Every term the trainer defined is in the resource, including the ones the assistant needs most."""
    text = await read(server, GLOSSARY_URI)
    terms = [item.term for item in load_glossary()]
    assert len(terms) == 16
    assert all(term in text for term in terms)
    assert "X-GW-Release" in text and "activityType" in text


async def test_the_schema_is_the_trainers_activity_create_exactly(server) -> None:
    """The served schema equals the trainer's ActivityCreate, with nothing added or removed."""
    served = json.loads(await read(server, ACTIVITY_SCHEMA_URI))
    assert served == load_openapi()["components"]["schemas"]["ActivityCreate"]


async def test_the_schema_shows_the_required_fields_and_the_three_activity_types(
    server,
) -> None:
    """The facts the assistant needs when drafting are visible in the resource."""
    served = json.loads(await read(server, ACTIVITY_SCHEMA_URI))
    assert set(served["required"]) == {"claimId", "subject", "activityType", "dueDate"}
    assert served["properties"]["activityType"]["enum"] == [
        "inspection",
        "followup",
        "document_request",
    ]
    assert served["properties"]["subject"]["maxLength"] == 120
    assert served["properties"]["notes"]["maxLength"] == 500


async def test_the_resource_does_not_add_our_own_rules(server) -> None:
    """The schema is the trainer's; extra rules live in the checker, so none appear here."""
    served = json.loads(await read(server, ACTIVITY_SCHEMA_URI))
    assert "additionalProperties" not in served
    assert set(served) == set(load_openapi()["components"]["schemas"]["ActivityCreate"])


async def test_reading_resources_never_calls_the_mock_api(server, spy: SpyHttp) -> None:
    """Resources are local, read-only reference material: no request and no login."""
    await read(server, GLOSSARY_URI)
    await read(server, ACTIVITY_SCHEMA_URI)
    assert spy.requests == []


async def test_reading_twice_gives_the_same_content(server) -> None:
    """Nothing about a resource changes between reads."""
    for uri in (GLOSSARY_URI, ACTIVITY_SCHEMA_URI):
        assert await read(server, uri) == await read(server, uri)


async def test_a_resource_that_does_not_exist_is_refused(server) -> None:
    """An unknown address is an error, not an empty answer."""
    with pytest.raises(McpError) as raised:
        await read(server, "claimcenter://claims/CLM-2024-001")
    assert "not found" in str(raised.value).lower()


async def test_reading_the_resources_leaves_the_trainers_files_unchanged(
    server,
) -> None:
    """Resources are read-only: after reading both, the trainer's files still match their checksums."""
    await read(server, GLOSSARY_URI)
    await read(server, ACTIVITY_SCHEMA_URI)
    for relative in ("data/glossary.md", "contracts/claimcenter_openapi.json"):
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert digest == CHECKSUMS[relative], relative
