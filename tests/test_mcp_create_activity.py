"""Tests for the create_activity MCP tool: the only tool that writes (R4)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from fastmcp.exceptions import ToolError
from jsonschema import Draft202012Validator, FormatChecker

from data_pack.loaders import component_schema
from mcp_server.approval import issue_approval
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, login

SECRET = "a-test-secret-that-is-long-enough"
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CLAIM = "CLM-2024-001"
RELEASE = "Kufri 2024.1"
DRAFT: dict[str, Any] = {
    "claimId": CLAIM,
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}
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
def server(spy: SpyHttp):
    """The MCP server with approvals configured and 'now' fixed at 1 November 2026."""
    api = MockApiClient(spy, CLIENT_ID, CLIENT_SECRET)
    return build_server(api, clock=lambda: NOW, approval_secret=SECRET)


def approve(
    activity: dict[str, Any] = DRAFT,
    claim_id: str = CLAIM,
    release: str = RELEASE,
    key: str = "key-1",
    at: datetime = NOW,
    secret: str = SECRET,
) -> dict[str, str]:
    """What the application does when the person clicks Approve."""
    return issue_approval(secret, claim_id, release, activity, key, at)


async def create(
    server,
    activity: Any,
    approval: Any,
    claim_id: str = CLAIM,
    release: str = RELEASE,
) -> dict[str, Any]:
    """Call the tool and return its structured result."""
    async with Client(server) as client:
        result = await client.call_tool(
            "create_activity",
            {
                "claim_id": claim_id,
                "release": release,
                "activity": activity,
                "approval": approval,
            },
        )
    return result.structured_content


def stored(spy: SpyHttp, claim_id: str = CLAIM) -> list[dict[str, Any]]:
    """The activities the mock API holds for a claim."""
    response = spy.inner.get(f"/claims/{claim_id}/activities", headers=login(spy.inner))
    return response.json()


async def test_the_write_tool_exists_only_when_approvals_are_configured(
    server, spy: SpyHttp
) -> None:
    """Without a secret the server is read-only; with one it exposes exactly three tools."""
    async with Client(server) as client:
        assert sorted(t.name for t in await client.list_tools()) == [
            "create_activity",
            "get_claim",
            "validate_activity",
        ]
    read_only = build_server(
        MockApiClient(spy, CLIENT_ID, CLIENT_SECRET), clock=lambda: NOW
    )
    async with Client(read_only) as client:
        assert sorted(t.name for t in await client.list_tools()) == [
            "get_claim",
            "validate_activity",
        ]


async def test_the_description_tells_the_assistant_never_to_forge_an_approval(
    server,
) -> None:
    """The docstring drives tool choice, so it must state the rules plainly."""
    async with Client(server) as client:
        tool = next(t for t in await client.list_tools() if t.name == "create_activity")
    description = tool.description.lower()
    assert "only tool that writes" in description
    assert "never create, copy or edit an approval" in description
    assert "do not retry with changes" in description
    assert set(tool.inputSchema["required"]) == {
        "claim_id",
        "release",
        "activity",
        "approval",
    }


async def test_an_approved_valid_draft_is_created(server, spy: SpyHttp) -> None:
    """The happy path: the activity is created and matches the trainer's Activity schema."""
    result = await create(server, DRAFT, approve())
    assert result["created"] is True
    assert result["warnings"] == []
    activity = result["activity"]
    Draft202012Validator(
        component_schema("Activity"), format_checker=FormatChecker()
    ).validate(activity)
    assert activity["subject"] == DRAFT["subject"]
    assert activity["status"] == "Open"
    assert stored(spy) == [activity]


async def test_the_approvals_idempotency_key_is_what_the_mock_api_receives(
    server, spy: SpyHttp
) -> None:
    """The key in the approval is sent on the write, so a repeat can be recognised."""
    await create(server, DRAFT, approve(key="the-approved-key"))
    post = next(
        r for r in spy.requests if r[0] == "POST" and r[1].endswith("/activities")
    )
    assert post[2]["Idempotency-Key"] == "the-approved-key"


async def test_no_approval_argument_is_refused_and_nothing_is_written(
    server, spy: SpyHttp
) -> None:
    """Leaving the approval out entirely cannot create anything."""
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool(
                "create_activity",
                {"claim_id": CLAIM, "release": RELEASE, "activity": DRAFT},
            )
    assert stored(spy) == []


async def test_an_empty_approval_is_refused_as_required(server, spy: SpyHttp) -> None:
    """An approval object with nothing in it is the same as no approval."""
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, {})
    assert "APPROVAL_REQUIRED" in str(raised.value)
    assert "nothing was created" in str(raised.value)
    assert stored(spy) == []


@pytest.mark.parametrize("record", ["approved", 5, ["yes"], None])
async def test_an_approval_that_is_not_an_object_is_refused_before_the_tool_runs(
    server, spy: SpyHttp, record: Any
) -> None:
    """The tool's input schema requires an object, so anything else never reaches the logic."""
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, record)
    assert "approval" in str(raised.value).lower()
    assert "nothing was created" not in str(
        raised.value
    )  # refused by the schema, not the approval check
    assert spy.requests == []
    assert stored(spy) == []


async def test_a_forged_signature_is_refused(server, spy: SpyHttp) -> None:
    """An approval the model made up has no valid signature."""
    forged = {
        "idempotency_key": "k",
        "approved_at": "2026-11-01T12:00:00Z",
        "signature": "0" * 64,
    }
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, forged)
    assert "APPROVAL_INVALID" in str(raised.value)
    assert stored(spy) == []


async def test_an_approval_signed_with_another_secret_is_refused(
    server, spy: SpyHttp
) -> None:
    """Only the application's secret produces approvals the tool accepts."""
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, approve(secret="some-other-long-secret-value"))
    assert "APPROVAL_INVALID" in str(raised.value)
    assert stored(spy) == []


async def test_changing_the_draft_after_approval_invalidates_it(
    server, spy: SpyHttp
) -> None:
    """The approval is for the exact draft the person saw."""
    approval = approve()
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT | {"subject": "A different subject"}, approval)
    assert "APPROVAL_INVALID" in str(raised.value)
    assert stored(spy) == []


@pytest.mark.parametrize(
    ("claim_id", "release"),
    [("CLM-2024-003", RELEASE), (CLAIM, "Kufri 2023.2")],
)
async def test_an_approval_cannot_be_used_for_another_claim_or_release(
    server, spy: SpyHttp, claim_id: str, release: str
) -> None:
    """The approval covers one claim and one release."""
    draft = DRAFT | {"claimId": claim_id}
    with pytest.raises(ToolError) as raised:
        await create(server, draft, approve(), claim_id=claim_id, release=release)
    assert "APPROVAL_INVALID" in str(raised.value)
    assert stored(spy, claim_id) == []


async def test_a_tampered_key_or_time_is_refused(server, spy: SpyHttp) -> None:
    """Changing the idempotency key or the time breaks the signature."""
    for tampered in (
        approve() | {"idempotency_key": "another-key"},
        approve() | {"approved_at": "2026-11-01T12:05:00Z"},
    ):
        with pytest.raises(ToolError) as raised:
            await create(server, DRAFT, tampered)
        assert "APPROVAL_INVALID" in str(raised.value)
    assert stored(spy) == []


async def test_an_expired_approval_is_refused_with_advice_to_approve_again(
    server, spy: SpyHttp
) -> None:
    """An approval older than ten minutes cannot be used."""
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, approve(at=NOW - timedelta(minutes=10, seconds=1)))
    assert "APPROVAL_EXPIRED" in str(raised.value)
    assert "approve again" in str(raised.value).lower()
    assert stored(spy) == []


async def test_an_approval_just_inside_ten_minutes_still_works(server) -> None:
    """The boundary: nine minutes fifty-nine seconds old is accepted."""
    result = await create(
        server, DRAFT, approve(at=NOW - timedelta(minutes=9, seconds=59))
    )
    assert result["created"] is True


async def test_approving_again_after_expiry_creates_the_activity_once(
    server, spy: SpyHttp
) -> None:
    """The 'approve again' flow: a fresh approval for the same draft and key succeeds."""
    with pytest.raises(ToolError):
        await create(server, DRAFT, approve(at=NOW - timedelta(minutes=30)))
    assert stored(spy) == []
    await create(server, DRAFT, approve(key="key-1", at=NOW))
    assert len(stored(spy)) == 1


async def test_an_approved_but_invalid_draft_is_refused_with_every_reason(
    server, spy: SpyHttp
) -> None:
    """The tool re-checks everything itself: approval does not excuse a bad draft."""
    bad = DRAFT | {"dueDate": "2026-10-01", "colour": "red", "activityType": "FollowUp"}
    with pytest.raises(ToolError) as raised:
        await create(server, bad, approve(bad))
    message = str(raised.value)
    assert "nothing was created" in message
    for code in ("PAST_DATE", "UNSUPPORTED_FIELD", "INVALID_ACTIVITY_TYPE"):
        assert code in message
    assert stored(spy) == []


async def test_an_approved_draft_for_a_closed_claim_is_refused(
    server, spy: SpyHttp
) -> None:
    """A closed claim cannot receive activities, whatever was approved."""
    draft = DRAFT | {"claimId": "CLM-2024-002"}
    with pytest.raises(ToolError) as raised:
        await create(
            server,
            draft,
            approve(draft, claim_id="CLM-2024-002"),
            claim_id="CLM-2024-002",
        )
    assert "CLAIM_CLOSED" in str(raised.value)
    assert stored(spy, "CLM-2024-002") == []


async def test_an_approved_draft_for_an_unknown_claim_is_refused(server) -> None:
    """The claim must exist."""
    draft = DRAFT | {"claimId": "CLM-2024-999"}
    with pytest.raises(ToolError) as raised:
        await create(
            server,
            draft,
            approve(draft, claim_id="CLM-2024-999"),
            claim_id="CLM-2024-999",
        )
    assert "CLAIM_NOT_FOUND" in str(raised.value)


async def test_using_the_same_approval_twice_creates_only_one_activity_golden_g12(
    server, spy: SpyHttp
) -> None:
    """Golden case G12 at the tool level: the second use is refused with the plain explanation."""
    case = GOLDEN["G12"]
    approval = approve()
    await create(server, DRAFT, approval)
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, approval)
    assert case["expect"]["second"]["error_code"] in str(raised.value)
    assert "This activity has already been created" in str(raised.value)
    assert len(stored(spy)) == case["expect"]["activities_created"]


async def test_clicking_approve_twice_gives_two_approvals_with_one_key_and_one_activity(
    server, spy: SpyHttp
) -> None:
    """Two separately issued approvals for the same draft share the key, so only one creates."""
    first = approve(key="one-draft-one-key", at=NOW)
    second = approve(key="one-draft-one-key", at=NOW + timedelta(seconds=2))
    assert first["signature"] != second["signature"]
    await create(server, DRAFT, first)
    with pytest.raises(ToolError) as raised:
        await create(server, DRAFT, second)
    assert "DUPLICATE_ACTIVITY" in str(raised.value)
    assert len(stored(spy)) == 1


async def test_a_new_draft_with_a_new_key_creates_a_second_activity(
    server, spy: SpyHttp
) -> None:
    """Different drafts are different approvals."""
    other = DRAFT | {"subject": "Chase the medical report"}
    await create(server, DRAFT, approve(key="k1"))
    await create(server, other, approve(other, key="k2"))
    assert len(stored(spy)) == 2


async def test_a_refused_draft_does_not_use_up_its_key(server, spy: SpyHttp) -> None:
    """After a refusal for an invalid draft, the corrected draft can still use the same key."""
    bad = DRAFT | {"subject": ""}
    with pytest.raises(ToolError):
        await create(server, bad, approve(bad, key="shared-key"))
    await create(server, DRAFT, approve(key="shared-key"))
    assert len(stored(spy)) == 1


async def test_creating_without_approval_writes_nothing_golden_g13(
    server, spy: SpyHttp
) -> None:
    """Golden case G13 at the tool level: no approval, no activity."""
    case = GOLDEN["G13"]
    with pytest.raises(ToolError):
        await create(server, DRAFT, {})
    assert case["expect"]["create_without_approval"] == "refused"
    assert len(stored(spy)) == case["expect"]["activities_created"]


async def test_priority_on_the_old_release_is_ignored_and_a_warning_comes_back(
    server,
) -> None:
    """On 2023.1 the activity is created with the default priority and the user is told."""
    draft = DRAFT | {"priority": "high"}
    result = await create(
        server, draft, approve(draft, release="Kufri 2023.1"), release="Kufri 2023.1"
    )
    assert result["activity"]["priority"] == "normal"
    assert [w["code"] for w in result["warnings"]] == ["PRIORITY_IGNORED"]


async def test_an_unknown_release_is_refused_before_any_request_is_made(
    server, spy: SpyHttp
) -> None:
    """A release the trainer does not list never reaches the mock API."""
    with pytest.raises(ToolError) as raised:
        await create(
            server, DRAFT, approve(release="Kufri 2099.9"), release="Kufri 2099.9"
        )
    assert "Unknown release" in str(raised.value)
    assert spy.requests == []


async def test_a_mock_api_that_is_down_gives_a_readable_error() -> None:
    """If the mock API cannot be reached, nothing is claimed to be created."""

    class Down:
        def get(self, url: str, *, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

        def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
            raise httpx.ConnectError("refused")

    down = build_server(
        MockApiClient(Down(), CLIENT_ID, CLIENT_SECRET),
        clock=lambda: NOW,
        approval_secret=SECRET,
    )
    with pytest.raises(ToolError) as raised:
        await create(down, DRAFT, approve())
    assert "Could not reach the mock ClaimCenter API" in str(raised.value)


async def test_the_secret_and_the_login_token_never_appear_in_results_or_errors(
    server, spy: SpyHttp
) -> None:
    """Neither the approval secret nor a bearer token can leak through the tool."""
    outputs: list[str] = [json.dumps(await create(server, DRAFT, approve()))]
    for record in (
        {},
        approve(secret="some-other-long-secret-value"),
        approve(at=NOW - timedelta(hours=1)),
    ):
        with pytest.raises(ToolError) as raised:
            await create(server, DRAFT, record)
        outputs.append(str(raised.value))
    text = " ".join(outputs)
    assert SECRET not in text
    assert "access_token" not in text and "Bearer" not in text
    assert all(approve()["signature"] not in output for output in outputs)
