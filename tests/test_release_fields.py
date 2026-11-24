"""Release-aware fields: no part of the app may show a field the selected release does not have.

The trainer's notes say totalIncurredLoss arrived in Kufri 2023.2, reopenReason in Kufri 2024.1 and
priority in Kufri 2023.2. The single classification lives in ``contracts/releases.py``; the mock API
applies it to every claim and activity it returns, and the assistant shows whatever the API returns.

The MISSING table below is written out by hand from the trainer's notes, not computed from the
code under test, so a wrong classification is caught.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from assistant.activities import created_rows, render_created
from assistant.claims import (
    ALL_DETAILS_LABEL,
    NO_FIELD_MESSAGE,
    claim_facts,
    narrative_fields,
)
from assistant.graph import build_graph
from assistant.mcp_activities import McpActivityChecker
from assistant.mcp_claims import McpClaimSource
from assistant.mcp_creator import McpActivityCreator
from contracts.releases import (
    FEATURE_INTRODUCED_IN,
    FIELD_FEATURES,
    UnclassifiedFieldError,
    field_available,
    fields_for_release,
    release_names,
    unavailable_fields,
)
from data_pack.loaders import DATA_DIR, component_schema, load_json
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.helpers import CLIENT_ID, CLIENT_SECRET, FakeClock, login
from tests.test_activity_draft import REQUEST, create_label, make_draft
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeCreator,
    FakeRetriever,
    label,
)
from ui.presenter import claim_id_of, sent_caption, shown_json

ROOT = Path(__file__).resolve().parents[1]
RAW_CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
CLAIM_IDS = [claim["claimId"] for claim in RAW_CLAIMS]
RELEASES = ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"]
LATEST = "Kufri 2024.1"

# From the trainer's notes (doc1 sections 3, 4 and 7, the glossary, and doc2 section 6).
MISSING: dict[str, dict[str, set[str]]] = {
    "Claim": {
        "Kufri 2024.1": set(),
        "Kufri 2023.2": {"reopenReason"},
        "Kufri 2023.1": {"reopenReason", "totalIncurredLoss"},
    },
    "Activity": {
        "Kufri 2024.1": set(),
        "Kufri 2023.2": set(),
        "Kufri 2023.1": {"priority"},
    },
    "ActivityCreate": {
        "Kufri 2024.1": set(),
        "Kufri 2023.2": set(),
        "Kufri 2023.1": {"priority"},
    },
}
FACT_LABEL = {
    "totalIncurredLoss": "Total incurred loss",
    "reopenReason": "Reopen reason",
}
GOOD: dict[str, Any] = {
    "claimId": "CLM-2024-001",
    "subject": "Request certified repair estimate",
    "activityType": "document_request",
    "dueDate": "2026-11-20",
    "priority": "high",
}


@pytest.fixture
def headers(client: TestClient) -> dict[str, str]:
    return login(client)


def get_claim(
    client: TestClient, headers: dict[str, str], claim_id: str, release: str | None
) -> dict[str, Any]:
    sent = dict(headers) | ({"X-GW-Release": release} if release else {})
    response = client.get(f"/claims/{claim_id}", headers=sent)
    assert response.status_code == 200
    return response.json()


def create(
    client: TestClient,
    headers: dict[str, str],
    release: str | None,
    key: str = "key-1",
) -> Any:
    sent = dict(headers) | {"Idempotency-Key": key}
    if release:
        sent["X-GW-Release"] = release
    return client.post("/claims/CLM-2024-001/activities", json=GOOD, headers=sent)


def listing(
    client: TestClient, headers: dict[str, str], release: str | None
) -> list[dict[str, Any]]:
    sent = dict(headers) | ({"X-GW-Release": release} if release else {})
    response = client.get("/claims/CLM-2024-001/activities", headers=sent)
    assert response.status_code == 200
    return response.json()


@pytest.fixture
def mcp_server(app: FastAPI, clock: FakeClock):
    api = MockApiClient(
        TestClient(app),
        CLIENT_ID,
        CLIENT_SECRET,
        sleep=lambda seconds: clock.advance(seconds),
    )
    return build_server(api)


# ---- the classification -----------------------------------------------------------------------


@pytest.mark.parametrize("record_type", ["Claim", "Activity", "ActivityCreate"])
def test_every_field_of_the_trainers_schemas_is_classified(record_type: str) -> None:
    """An unclassified field fails here, so a new field cannot reach the screen unfiltered."""
    in_schema = set(component_schema(record_type)["properties"])
    classified = set(FIELD_FEATURES[record_type])
    assert in_schema <= classified, sorted(in_schema - classified)
    extra = classified - in_schema
    # lossDescription is in the trainer's claims data but not in its schema.
    assert extra == ({"lossDescription"} if record_type == "Claim" else set())


def test_every_field_in_the_trainers_claims_data_is_classified() -> None:
    for claim in RAW_CLAIMS:
        assert set(claim) <= set(FIELD_FEATURES["Claim"]), claim["claimId"]


def test_every_feature_a_field_depends_on_has_a_release_in_the_trainers_notes() -> None:
    used = {
        feature
        for fields in FIELD_FEATURES.values()
        for feature in fields.values()
        if feature is not None
    }
    assert used <= set(FEATURE_INTRODUCED_IN)


@pytest.mark.parametrize("record_type", sorted(MISSING))
@pytest.mark.parametrize("release", RELEASES)
def test_the_fields_each_release_lacks_are_the_ones_in_the_trainers_notes(
    record_type: str, release: str
) -> None:
    assert (
        set(unavailable_fields(record_type, release)) == MISSING[record_type][release]
    )


def test_every_release_in_the_picker_is_covered_by_this_table() -> None:
    assert release_names() == RELEASES


def test_the_filter_returns_a_copy_and_leaves_the_record_alone() -> None:
    record = dict(RAW_CLAIMS[0])
    shown = fields_for_release("Claim", record, "Kufri 2023.1")
    assert "totalIncurredLoss" not in shown and "totalIncurredLoss" in record
    shown["status"] = "changed"
    assert record["status"] == RAW_CLAIMS[0]["status"]


def test_a_field_that_is_not_classified_raises_instead_of_being_shown() -> None:
    with pytest.raises(UnclassifiedFieldError):
        fields_for_release("Claim", {"claimId": "X", "newField": 1}, LATEST)
    with pytest.raises(UnclassifiedFieldError):
        field_available("Nonsense", "claimId", LATEST)


def test_currency_is_in_every_release() -> None:
    assert all(field_available("Claim", "currency", r) for r in RELEASES)


# ---- the mock API ----------------------------------------------------------------------------


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
def test_a_claim_has_only_the_fields_of_the_release_and_all_of_them(
    client: TestClient, headers: dict[str, str], claim_id: str, release: str
) -> None:
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    shown = get_claim(client, headers, claim_id, release)
    missing = MISSING["Claim"][release]
    assert set(shown) == set(raw) - missing
    assert all(shown[field] == raw[field] for field in shown)  # nothing changed


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
def test_no_release_header_behaves_as_the_latest_release(
    client: TestClient, headers: dict[str, str], claim_id: str
) -> None:
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    assert get_claim(client, headers, claim_id, None) == raw
    assert get_claim(client, headers, claim_id, None) == get_claim(
        client, headers, claim_id, LATEST
    )


def test_an_activity_created_on_the_old_release_has_no_priority_in_the_201(
    client: TestClient, headers: dict[str, str]
) -> None:
    response = create(client, headers, "Kufri 2023.1")
    assert response.status_code == 201
    assert "priority" not in response.json()


def test_an_activity_created_on_the_latest_release_keeps_its_priority(
    client: TestClient, headers: dict[str, str]
) -> None:
    body = create(client, headers, LATEST).json()
    assert body["priority"] == "high"
    assert create(client, headers, None, key="key-2").json()["priority"] == "high"


def test_the_same_activity_shows_its_priority_only_on_releases_that_have_one(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Stored once on 2024.1 with priority high; each release then shows its own view of it."""
    assert create(client, headers, LATEST).status_code == 201
    assert listing(client, headers, LATEST)[0]["priority"] == "high"
    assert listing(client, headers, "Kufri 2023.2")[0]["priority"] == "high"
    assert "priority" not in listing(client, headers, "Kufri 2023.1")[0]
    assert listing(client, headers, None)[0]["priority"] == "high"
    # Looking at it on the old release did not change what was stored.
    assert listing(client, headers, LATEST)[0]["priority"] == "high"


# ---- the MCP tool and the assistant show only what the API returns ---------------------------


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_the_get_claim_tool_returns_what_the_api_returns_for_the_release(
    mcp_server, claim_id: str, release: str
) -> None:
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "get_claim", {"claim_id": claim_id, "release": release}
        )
    assert set(result.structured_content) == set(raw) - MISSING["Claim"][release]


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_the_facts_and_the_model_input_contain_no_field_the_release_lacks(
    mcp_server, claim_id: str, release: str
) -> None:
    lookup = await McpClaimSource(Client(mcp_server)).get_claim(claim_id, release)
    assert lookup.status == "ok" and lookup.claim is not None
    labels = {fact.label for fact in claim_facts(lookup.claim)}
    sent_to_model = narrative_fields(lookup.claim)
    for field in MISSING["Claim"][release]:
        assert FACT_LABEL.get(field, field) not in labels
        assert field not in sent_to_model
        assert field not in lookup.claim
    # What the release does have is still shown.
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    for field in set(FACT_LABEL) - MISSING["Claim"][release]:
        if raw.get(field) is not None:
            assert FACT_LABEL[field] in labels
    assert "Status" in labels and "Assigned to" in labels


async def test_the_reopen_reason_never_reaches_the_model_before_2024_1(
    mcp_server,
) -> None:
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == "CLM-2024-003")
    assert raw["reopenReason"]  # the claim has one, so this test can fail
    source = McpClaimSource(Client(mcp_server))
    for release in ("Kufri 2023.2", "Kufri 2023.1"):
        claim = (await source.get_claim("CLM-2024-003", release)).claim
        assert "reopenReason" not in narrative_fields(claim or {})
    claim = (await source.get_claim("CLM-2024-003", LATEST)).claim
    assert narrative_fields(claim or {})["reopenReason"] == raw["reopenReason"]


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_the_short_summary_input_and_the_fact_sentence_hold_nothing_the_release_lacks(
    mcp_server, claim_id: str, release: str
) -> None:
    """The release matrix for the short summary: what the model is shown and the sentence code writes."""
    from assistant.claims import claim_summary_sentence, narrative_input

    lookup = await McpClaimSource(Client(mcp_server)).get_claim(claim_id, release)
    assert lookup.status == "ok" and lookup.claim is not None
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    shown, source = narrative_input(lookup.claim, release)
    sentence = claim_summary_sentence(lookup.claim) or ""
    seen = " ".join([*shown.values(), *(str(v) for v in source.values())])
    for field in MISSING["Claim"][release]:
        assert field not in shown and field not in source, field
        assert FACT_LABEL[field] not in sentence
        if raw.get(field) is not None:  # the value itself never reaches either
            text = (
                f"{raw[field]:,.2f}"
                if isinstance(raw[field], float)
                else str(raw[field])
            )
            assert text not in sentence and text not in seen, (field, release)
    if release != LATEST:  # the notes are held back where a claim field is missing
        assert "notes" not in shown and raw["notes"] not in seen
    else:
        assert "notes" in shown  # and shown where the release has every field
    # what the release does have is in the sentence
    assert (
        "Total incurred loss" in sentence
        or "totalIncurredLoss" in MISSING["Claim"][release]
    )


def test_the_assistant_does_not_filter_by_release_itself() -> None:
    """It shows only what the API returns, so one rule in one place decides what a release has."""
    for folder in ("assistant", "mcp_server"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "fields_for_release" not in text, path
            assert "FIELD_FEATURES" not in text, path


def test_facts_show_whatever_the_api_returned_with_no_release_check_of_their_own() -> (
    None
):
    """Handed a record that has the field, the facts show it: the filtering happens before this."""
    labels = {fact.label for fact in claim_facts(RAW_CLAIMS[0])}
    assert {"Total incurred loss", "Reopen reason"} & labels


def test_the_created_card_has_no_priority_on_the_old_release_and_one_on_the_latest(
    client: TestClient, headers: dict[str, str]
) -> None:
    old = create(client, headers, "Kufri 2023.1", key="old").json()
    new = create(client, headers, LATEST, key="new").json()
    assert "Priority" not in {label for label, _ in created_rows(old)}
    assert "Priority" not in render_created(old, [])
    assert ("Priority", "high") in created_rows(new)
    assert "Priority: high" in render_created(new, [])


# ---- the golden cases G15 to G18, run for real -----------------------------------------------

GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}


@pytest.mark.parametrize("case_id", ["G15", "G16"])
async def test_golden_release_claim_cases_through_the_real_chain(
    mcp_server, case_id: str
) -> None:
    case = GOLDEN[case_id]
    lookup = await McpClaimSource(Client(mcp_server)).get_claim(
        case["input"]["claim_id"], case["release"]
    )
    claim = lookup.claim or {}
    for name, value in case["expect"]["fields"].items():
        assert claim[name] == value, name
    for name in case["expect"]["fields_absent"]:
        assert name not in claim, name
    assert set(claim) <= set(RAW_CLAIMS[0])  # nothing invented


def test_golden_g17_the_priority_is_kept_on_2023_2(
    client: TestClient, headers: dict[str, str]
) -> None:
    case = GOLDEN["G17"]
    sent = dict(headers) | {
        "Idempotency-Key": "g17",
        "X-GW-Release": case["release"],
    }
    response = client.post(
        f"/claims/{case['input']['claim_id']}/activities",
        json=case["input"]["payload"],
        headers=sent,
    )
    assert response.status_code == case["expect"]["http_status"]
    assert response.json()["priority"] == case["expect"]["priority"]


def test_golden_g18_there_is_no_priority_field_on_2023_1(
    client: TestClient, headers: dict[str, str]
) -> None:
    case = GOLDEN["G18"]
    sent = dict(headers) | {
        "Idempotency-Key": "g18",
        "X-GW-Release": case["release"],
    }
    response = client.post(
        f"/claims/{case['input']['claim_id']}/activities",
        json=case["input"]["payload"],
        headers=sent,
    )
    assert response.status_code == case["expect"]["http_status"]
    for name in case["expect"]["fields_absent"]:
        assert name not in response.json()


# ---- the activity JSON the page shows (the draft that is sent, and what the API returned) -------------

APPROVAL_SECRET = "json-view-approval-secret-123456"


@pytest.mark.parametrize("release", RELEASES)
async def test_the_json_the_page_shows_has_no_field_the_release_lacks(
    app: FastAPI, release: str
) -> None:
    """Through the real chain (graph, MCP tools, mock API): only the model is scripted.

    The page shows the draft and the returned activity as JSON without filtering them itself, so this proves
    that what reaches it already holds nothing the release lacks, and still holds what the release has.
    """
    from datetime import UTC, date, datetime

    now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    api = MockApiClient(TestClient(app), CLIENT_ID, CLIENT_SECRET)
    mcp = Client(build_server(api, clock=lambda: now, approval_secret=APPROVAL_SECRET))
    graph = build_graph(
        FakeChatModel(create_label(), make_draft(priority="high")),
        FakeRetriever(),
        McpClaimSource(mcp),
        McpActivityChecker(mcp),
        McpActivityCreator(mcp, APPROVAL_SECRET, clock=lambda: now),
        today=lambda: date(2026, 11, 1),
    )
    config = {"configurable": {"thread_id": f"json-{release}"}}
    asked = REQUEST + ", high priority"
    drafted = await graph.ainvoke(
        {
            "messages": [HumanMessage(asked)],
            "product": "Guidewire ClaimCenter",
            "release": release,
        },
        config,
    )
    created = (await graph.ainvoke(Command(resume="approve"), config))["result"]
    assert created["status"] == "created", created["message"]

    draft_json, _ = shown_json(drafted["result"])  # on the draft card
    sent, returned = shown_json(created)  # on the created card
    assert draft_json == sent  # what was shown before approval is what was sent
    assert returned is not None and sent is not None
    for field in MISSING["ActivityCreate"][release]:
        assert field not in json.dumps(sent), (field, release)
    for field in MISSING["Activity"][release]:
        assert field not in json.dumps(returned), (field, release)
    if "priority" in MISSING["Activity"][release]:
        assert "priority" not in sent and "priority" not in returned
    else:  # the release has the field, so it is still there
        assert sent["priority"] == "high" and returned["priority"] == "high"
    assert claim_id_of(created) == "CLM-2024-001"
    assert sent_caption(claim_id_of(created)).endswith(
        "/claims/CLM-2024-001/activities"
    )


# ---- a specific question about a claim: only the answer, and nothing the release hides ---------------------

QUESTIONS = {
    "total": "What is the total incurred loss on {id}?",
    "reopen": "What is the reopen reason for {id}?",
    "no_field": "What happened with {id}?",
    "mixed": "Who is the insured on {id}, what is the total incurred loss and what is the reopen reason?",
}


async def ask_a_claim_question(app: FastAPI, release: str, claim_id: str, kind: str):
    """One claim question through the real chain (graph, MCP tools, mock API). Only the model is scripted."""
    api = MockApiClient(TestClient(app), CLIENT_ID, CLIENT_SECRET)
    mcp = Client(build_server(api, approval_secret=APPROVAL_SECRET))
    model = FakeChatModel(label("claim_summary", claim_id, "question"))
    graph = build_graph(
        model, FakeRetriever(), McpClaimSource(mcp), FakeChecker(), FakeCreator()
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(QUESTIONS[kind].format(id=claim_id))],
            "product": "Guidewire ClaimCenter",
            "release": release,
        },
        {"configurable": {"thread_id": f"q-{release}-{claim_id}-{kind}"}},
    )
    assert len(model.calls) == 1  # classify only: the answer is written by code
    return state["result"]


def everything_shown(result: dict[str, Any]) -> str:
    """All the text a specific-question card shows (the full table sits in a box and is checked elsewhere)."""
    parts = [result["message"]]
    parts += [line["text"] for line in result.get("answer", [])]
    parts += [part["text"] for part in result.get("own_text", [])]
    parts += result.get("not_available", [])
    return "\n".join(parts)


def hidden_strings(claim: dict[str, Any], release: str) -> list[str]:
    """Every way a value the release hides could be written: the number in a few formats, the reason text."""
    found: list[str] = []
    for field in MISSING["Claim"][release]:
        value = claim.get(field)
        if value in (None, ""):
            continue
        if isinstance(value, (int, float)):
            found += [f"{value:,.2f}", f"{value:,.0f}", f"{value:.0f}", f"{value:.2f}"]
        else:
            found.append(str(value))
    return found


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.parametrize("kind", list(QUESTIONS))
async def test_a_claim_question_never_shows_what_the_release_hides(
    app: FastAPI, release: str, claim_id: str, kind: str
) -> None:
    """For all three claims on all three releases: no value the release hides, and none of the reopen
    reason's text, appears anywhere in what a specific question shows (CLM-2024-002's notes carry the
    EUR 18,500 total, which Kufri 2023.1 hides)."""
    result = await ask_a_claim_question(app, release, claim_id, kind)
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    shown = everything_shown(result)
    for hidden in hidden_strings(raw, release):
        assert hidden not in shown, (release, claim_id, kind, hidden)
    assert (
        "Reopen reason" not in shown or "reopenReason" not in MISSING["Claim"][release]
    )
    assert result["view"] == ("no_field" if kind == "no_field" else "question")


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_a_total_question_on_each_release(
    app: FastAPI, release: str, claim_id: str
) -> None:
    result = await ask_a_claim_question(app, release, claim_id, "total")
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    if "totalIncurredLoss" in MISSING["Claim"][release]:  # only the plain sentence
        assert [line["kind"] for line in result["answer"]] == ["unavailable"]
        assert result["not_available"] == [result["message"]]
        assert (
            "isn't available in" in result["message"] and release in result["message"]
        )
    else:
        assert result["answer"] == [
            {
                "kind": "fact",
                "text": f"Total incurred loss: {raw['totalIncurredLoss']:,.2f} {raw['currency']}",
            }
        ]
        assert "not_available" not in result


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_a_reopen_reason_question_on_each_release(
    app: FastAPI, release: str, claim_id: str
) -> None:
    result = await ask_a_claim_question(app, release, claim_id, "reopen")
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    [line] = result["answer"]
    if "reopenReason" in MISSING["Claim"][release]:
        assert line["kind"] == "unavailable" and release in line["text"]
    elif raw["reopenReason"]:  # the release has it and the claim has a value
        assert line == {"kind": "fact", "text": f"Reopen reason: {raw['reopenReason']}"}
    else:  # the release has it, but this claim has none
        assert line == {"kind": "empty", "text": "This claim has no reopen reason."}


@pytest.mark.parametrize("claim_id", CLAIM_IDS)
@pytest.mark.parametrize("release", RELEASES)
async def test_a_question_naming_no_field_shows_the_loss_description_and_the_notes_only_if_nothing_is_hidden(
    app: FastAPI, release: str, claim_id: str
) -> None:
    result = await ask_a_claim_question(app, release, claim_id, "no_field")
    raw = next(c for c in RAW_CLAIMS if c["claimId"] == claim_id)
    labels = [part["label"] for part in result["own_text"]]
    assert result["message"].startswith(NO_FIELD_MESSAGE)
    if MISSING["Claim"][
        release
    ]:  # the release hides a claim field: description only, no notes
        assert labels == ["Loss description"]
        assert raw["notes"] not in result["message"]
    else:
        assert labels == ["Loss description", "Notes"]
        assert raw["notes"] in result["message"]
    assert raw["lossDescription"] in result["message"]  # word for word


@pytest.mark.parametrize("release", RELEASES)
async def test_a_mixed_question_answers_what_the_release_has_and_names_what_it_lacks_in_order(
    app: FastAPI, release: str
) -> None:
    result = await ask_a_claim_question(app, release, "CLM-2024-003", "mixed")
    kinds = [line["kind"] for line in result["answer"]]
    expected = ["fact"]  # the insured
    expected.append(
        "unavailable" if "totalIncurredLoss" in MISSING["Claim"][release] else "fact"
    )
    expected.append(
        "unavailable" if "reopenReason" in MISSING["Claim"][release] else "fact"
    )
    assert kinds == expected
    assert result["answer"][0]["text"] == "Insured: Alexandru Popescu"
    assert ALL_DETAILS_LABEL  # the full table is offered behind this label
