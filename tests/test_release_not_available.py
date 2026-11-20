"""The release rule (D22): only answer from what the selected release has, and say so plainly.

When a release does not have a field the person asked for, the page says so in one plain sentence. The
sentence is built by code from ``contracts/releases.py``: never by the model, and it never names another
release or says which release introduced the field. A draft for a release without priority has no
priority at all, so what is approved is exactly what is sent.
"""

import json
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from assistant.answers import AnswerDraft
from assistant.claims import Narrative
from assistant.graph import build_graph
from assistant.mcp_activities import McpActivityChecker
from assistant.mcp_claims import McpClaimSource
from assistant.mcp_creator import McpActivityCreator
from contracts.release_messages import (
    FIELD_PHRASES,
    activity_field_message,
    claim_field_message,
    drop_unavailable_request_fields,
    fields_that_need_phrases,
    no_documentation_message,
    requested_unavailable,
)
from contracts.releases import release_names, unavailable_fields
from data_pack.loaders import DATA_DIR, load_json
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from tests.fake_search import offline_retriever
from tests.helpers import CLIENT_ID, CLIENT_SECRET
from tests.test_activity_draft import REQUEST, VALID, create_label, make_draft
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeCreator,
    FakeRetriever,
    label,
)
from tests.test_claim_summary import GOOD, FakeClaimSource

PRODUCT = "Guidewire ClaimCenter"
RELEASES = ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"]
SECRET = "test-approval-secret-123456"
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
TODAY = date(2026, 11, 1)
REOPEN = (
    "The reopen reason isn't available in {r}, so it can't be shown for this release."
)
TOTAL = "The total incurred loss isn't available in {r}, so it can't be shown for this release."
PRIORITY = "Priority isn't available in {r}, so it won't be applied to this activity."
GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}


class SpyHttp:
    """The mock API's test client, recording the body of every POST."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.posted: list[dict[str, Any]] = []

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        return self.inner.get(url, headers=headers)

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        if "claimId" in json:  # an activity, not the login
            self.posted.append(json)
        return self.inner.post(url, json=json, headers=headers)


@pytest.fixture
def spy(app: FastAPI) -> SpyHttp:
    return SpyHttp(TestClient(app))


@pytest.fixture
def mcp(spy: SpyHttp) -> Client:
    api = MockApiClient(spy, CLIENT_ID, CLIENT_SECRET)
    return Client(build_server(api, clock=lambda: NOW, approval_secret=SECRET))


def real_graph(mcp: Client, model: FakeChatModel):
    """The graph wired to the real MCP server and mock API: nothing is faked except the language model."""
    return build_graph(
        model,
        FakeRetriever(),
        McpClaimSource(mcp),
        McpActivityChecker(mcp),
        McpActivityCreator(mcp, SECRET, clock=lambda: NOW),
        today=lambda: TODAY,
    )


async def ask_claim(mcp: Client, question: str, release: str, narrative: str = GOOD):
    model = FakeChatModel(
        label("claim_summary", "CLM-2024-003"), Narrative(narrative=narrative)
    )
    state = await real_graph(mcp, model).ainvoke(
        {"messages": [HumanMessage(question)], "product": PRODUCT, "release": release},
        {"configurable": {"thread_id": "claim"}},
    )
    return state["result"]


# ---- the sentences ----------------------------------------------------------------------------


def test_the_claim_sentence_is_exactly_the_agreed_wording() -> None:
    assert (
        claim_field_message("reopenReason", "Kufri 2023.1")
        == "The reopen reason isn't available in Kufri 2023.1, so it can't be shown for this release."
    )
    assert (
        claim_field_message("totalIncurredLoss", "Kufri 2023.1")
        == "The total incurred loss isn't available in Kufri 2023.1, so it can't be shown for this release."
    )


def test_the_activity_sentence_is_exactly_the_agreed_wording() -> None:
    assert (
        activity_field_message("priority", "Kufri 2023.1")
        == "Priority isn't available in Kufri 2023.1, so it won't be applied to this activity."
    )


def test_the_documentation_sentence_is_exactly_the_agreed_wording() -> None:
    assert (
        no_documentation_message("Kufri 2023.2")
        == "There's no documentation for Kufri 2023.2, so I can't answer this. I won't use another release's documentation, because it may not apply to Kufri 2023.2."
    )


def all_sentences() -> list[tuple[str, str]]:
    """Every sentence the code can build, with the release it was built for."""
    found = []
    for release in RELEASES:
        found.append((release, no_documentation_message(release)))
        for field in unavailable_fields("Claim", release):
            found.append((release, claim_field_message(field, release)))
        for field in unavailable_fields("ActivityCreate", release):
            found.append((release, activity_field_message(field, release)))
    return found


def test_there_are_sentences_to_check() -> None:
    # 3 documentation sentences, 3 claim sentences (1 on 2023.2, 2 on 2023.1) and 1 for priority
    assert len(all_sentences()) == 7


@pytest.mark.parametrize(("release", "sentence"), all_sentences())
def test_no_sentence_names_another_release_or_says_what_introduced_a_field(
    release: str, sentence: str
) -> None:
    others = [name for name in release_names() if name != release]
    assert not any(other in sentence for other in others)
    # a release number may appear, but only the selected release's (the new documentation sentence says it twice)
    assert set(re.findall(r"\d{4}\.\d", sentence)) <= {release[-6:]}
    lowered = sentence.lower()
    for banned in ("introduc", "added in", "arrived", "from kufri", "earlier release"):
        assert banned not in lowered


def test_a_sentence_cannot_be_built_for_a_field_the_release_has() -> None:
    with pytest.raises(ValueError):
        claim_field_message("totalIncurredLoss", "Kufri 2023.2")
    with pytest.raises(ValueError):
        claim_field_message("reopenReason", "Kufri 2024.1")
    with pytest.raises(ValueError):
        activity_field_message("priority", "Kufri 2023.2")


def test_every_field_that_depends_on_a_release_has_phrases_to_listen_for() -> None:
    """A new release-limited field must say how a person asks for it, or this test fails."""
    assert set(fields_that_need_phrases()) <= set(FIELD_PHRASES)
    assert all(FIELD_PHRASES[field] for field in fields_that_need_phrases())


# ---- noticing what the person asked for -------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "What is the reopen reason for CLM-2024-003?",
        "show me the reopenReason",
        "REOPEN REASON please",
        "reopen-reason of the claim",
        "Why was it reopened?",
        "what is the reason for reopening this claim",
    ],
)
def test_asking_for_the_reopen_reason_is_noticed_on_2023_1(text: str) -> None:
    assert requested_unavailable("Claim", text, "Kufri 2023.1") == ["reopenReason"]


@pytest.mark.parametrize(
    "text",
    [
        "What is the total incurred loss on CLM-2024-001?",
        "totalIncurredLoss",
        "how much is the incurred loss",
    ],
)
def test_asking_for_the_total_incurred_loss_is_noticed_on_2023_1_only(
    text: str,
) -> None:
    assert requested_unavailable("Claim", text, "Kufri 2023.1") == ["totalIncurredLoss"]
    assert requested_unavailable("Claim", text, "Kufri 2023.2") == []
    assert requested_unavailable("Claim", text, "Kufri 2024.1") == []


@pytest.mark.parametrize(
    "text",
    [
        "Summarise claim CLM-2024-003",
        "The claim status is Reopened",
        "Is it open or reopened?",
        "what is the total?",
    ],
)
def test_ordinary_words_do_not_count_as_asking_for_a_field(text: str) -> None:
    assert requested_unavailable("Claim", text, "Kufri 2023.1") == []


@pytest.mark.parametrize(
    "text", ["a high priority follow-up", "make it urgent", "do this asap", "urgently"]
)
def test_asking_for_urgency_is_noticed_for_activities_without_priority(
    text: str,
) -> None:
    assert requested_unavailable("ActivityCreate", text, "Kufri 2023.1") == ["priority"]
    assert requested_unavailable("ActivityCreate", text, "Kufri 2023.2") == []


def test_a_claim_request_never_looks_for_activity_fields() -> None:
    assert requested_unavailable("Claim", "high priority please", "Kufri 2023.1") == []


def test_the_request_filter_drops_only_what_the_release_lacks() -> None:
    draft = make_draft(priority="high").to_request()
    old, dropped_old = drop_unavailable_request_fields(draft, "Kufri 2023.1")
    new, dropped_new = drop_unavailable_request_fields(draft, "Kufri 2023.2")
    assert "priority" not in old and dropped_old == ["priority"]
    assert new == draft and dropped_new == []
    assert draft["priority"] == "high"  # the original is untouched


# ---- claims: a field the release lacks --------------------------------------------------------


@pytest.mark.parametrize("release", ["Kufri 2023.2", "Kufri 2023.1"])
async def test_asking_for_the_reopen_reason_gives_the_plain_sentence_and_no_field(
    mcp: Client, release: str
) -> None:
    result = await ask_claim(mcp, "What is the reopen reason of CLM-2024-003?", release)
    assert result["not_available"] == [REOPEN.format(r=release)]
    assert result["message"].startswith(REOPEN.format(r=release))
    assert "reopenReason" not in result["claim"]
    assert "Reopen reason" not in {fact["label"] for fact in result["facts"]}


async def test_asking_for_the_reopen_reason_on_2024_1_shows_it_with_no_sentence(
    mcp: Client,
) -> None:
    result = await ask_claim(
        mcp, "What is the reopen reason of CLM-2024-003?", "Kufri 2024.1"
    )
    assert "not_available" not in result
    assert "Reopen reason" in {fact["label"] for fact in result["facts"]}


async def test_asking_for_the_total_incurred_loss_on_2023_1_gives_the_sentence(
    mcp: Client,
) -> None:
    result = await ask_claim(
        mcp, "What is the total incurred loss of CLM-2024-003?", "Kufri 2023.1"
    )
    assert result["not_available"] == [TOTAL.format(r="Kufri 2023.1")]
    assert "Total incurred loss" not in {fact["label"] for fact in result["facts"]}
    assert "totalIncurredLoss" not in result["claim"]


async def test_asking_for_the_total_incurred_loss_on_2023_2_shows_it_with_no_sentence(
    mcp: Client,
) -> None:
    result = await ask_claim(
        mcp, "What is the total incurred loss of CLM-2024-003?", "Kufri 2023.2"
    )
    assert "not_available" not in result
    facts = {fact["label"]: fact["value"] for fact in result["facts"]}
    assert facts["Total incurred loss"] == "7,800.00 EUR"


async def test_asking_for_both_fields_on_2023_1_gives_both_sentences(
    mcp: Client,
) -> None:
    result = await ask_claim(
        mcp,
        "Give me the total incurred loss and the reopen reason of CLM-2024-003",
        "Kufri 2023.1",
    )
    assert sorted(result["not_available"]) == sorted(
        [REOPEN.format(r="Kufri 2023.1"), TOTAL.format(r="Kufri 2023.1")]
    )


async def test_an_ordinary_summary_of_a_reopened_claim_adds_no_sentence(
    mcp: Client,
) -> None:
    result = await ask_claim(mcp, "Summarise claim CLM-2024-003", "Kufri 2023.1")
    assert "not_available" not in result
    assert not result["message"].startswith("The ")


@pytest.mark.parametrize(
    "narrative",
    [
        GOOD,
        "The reopen reason is not available because it was introduced in Kufri 2024.1.",
        "Nothing to add.",
    ],
)
async def test_the_sentence_is_the_same_whatever_the_model_writes(
    mcp: Client, narrative: str
) -> None:
    result = await ask_claim(
        mcp, "What is the reopen reason of CLM-2024-003?", "Kufri 2023.1", narrative
    )
    assert result["not_available"] == [REOPEN.format(r="Kufri 2023.1")]
    assert result["message"].startswith(REOPEN.format(r="Kufri 2023.1"))


async def test_the_sentence_is_built_when_the_model_is_never_asked_to_write_it() -> (
    None
):
    """The model's only jobs are routing and the retelling; neither is shown as the sentence."""
    model = FakeChatModel(
        label("claim_summary", "CLM-2024-003"), Narrative(narrative="ok")
    )
    graph = build_graph(
        model, FakeRetriever(), FakeClaimSource(), FakeChecker(), FakeCreator()
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage("reopen reason of CLM-2024-003")],
            "product": PRODUCT,
            "release": "Kufri 2023.1",
        },
        {"configurable": {"thread_id": "x"}},
    )
    sent_to_model = json.dumps([str(m) for call in model.calls for m in call])
    assert "isn't available" not in sent_to_model
    assert state["result"]["not_available"] == [REOPEN.format(r="Kufri 2023.1")]


# ---- documentation ----------------------------------------------------------------------------


@pytest.mark.parametrize("release", ["Kufri 2023.2", "Kufri 2023.1"])
async def test_a_documentation_question_on_an_old_release_gets_the_plain_sentence(
    release: str,
) -> None:
    retriever = offline_retriever()
    model = FakeChatModel(label("doc_question"))
    graph = build_graph(
        model, retriever, FakeClaimSource(), FakeChecker(), FakeCreator()
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage("What does reopenReason do?")],
            "product": PRODUCT,
            "release": release,
        },
        {"configurable": {"thread_id": "d"}},
    )
    result = state["result"]
    assert result["message"] == no_documentation_message(release)
    assert result.get("citations", []) == []
    assert "2024.1" not in result["message"]
    assert len(model.calls) == 1  # only the routing call: no answer was drafted


async def test_a_question_that_is_not_covered_on_2024_1_says_so() -> None:
    retriever = offline_retriever()
    model = FakeChatModel(
        label("doc_question"),
        AnswerDraft(answerable=False, answer="", cited_sources=[]),
    )
    graph = build_graph(
        model, retriever, FakeClaimSource(), FakeChecker(), FakeCreator()
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage("How do I delete a claim?")],
            "product": PRODUCT,
            "release": "Kufri 2024.1",
        },
        {"configurable": {"thread_id": "e"}},
    )
    assert (
        state["result"]["message"]
        == "This isn't covered in the Kufri 2024.1 documentation."
    )


# ---- activities: priority on a release without it ---------------------------------------------

ASKED_URGENT = REQUEST + ", high priority"


async def draft_turn(
    release: str,
    *,
    drafted: Any,
    request: str = ASKED_URGENT,
    creator: FakeCreator | None = None,
):
    model = FakeChatModel(create_label(), drafted)
    checker = FakeChecker(VALID)
    creator = creator or FakeCreator()
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        checker,
        creator,
        today=lambda: date(2026, 11, 16),
    )
    config = {"configurable": {"thread_id": "a"}}
    state = await graph.ainvoke(
        {"messages": [HumanMessage(request)], "product": PRODUCT, "release": release},
        config,
    )
    return graph, config, state, checker, creator


async def test_a_draft_that_asks_for_priority_on_2023_1_has_none_anywhere() -> None:
    graph, config, state, checker, creator = await draft_turn(
        "Kufri 2023.1", drafted=make_draft(priority="high")
    )
    result = state["result"]
    sentence = PRIORITY.format(r="Kufri 2023.1")
    assert result["status"] == "ready_for_approval"
    assert "priority" not in result["draft"]
    assert "priority" not in checker.calls[0][2]  # what the checker was given
    assert result["not_available"] == [sentence] and sentence in result["message"]
    assert (
        "Priority:" not in result["message"]
        and "PRIORITY_IGNORED" not in result["message"]
    )
    waiting = state["__interrupt__"][0].value
    assert "priority" not in waiting["draft"]  # what the person is asked to approve
    await graph.ainvoke(Command(resume="approve"), config)
    assert "priority" not in creator.calls[0][2]  # what would be created


async def test_on_2023_2_the_priority_is_kept_and_no_sentence_is_shown() -> None:
    graph, config, state, checker, creator = await draft_turn(
        "Kufri 2023.2", drafted=make_draft(priority="high")
    )
    result = state["result"]
    assert result["draft"]["priority"] == "high"
    assert checker.calls[0][2]["priority"] == "high"
    assert "not_available" not in result and "- Priority: high" in result["message"]
    assert state["__interrupt__"][0].value["draft"]["priority"] == "high"
    await graph.ainvoke(Command(resume="approve"), config)
    assert creator.calls[0][2]["priority"] == "high"


async def test_asking_for_urgency_on_2023_1_gives_the_sentence_even_if_the_model_left_it_out() -> (
    None
):
    _, _, state, _, _ = await draft_turn("Kufri 2023.1", drafted=make_draft())
    assert state["result"]["not_available"] == [PRIORITY.format(r="Kufri 2023.1")]
    assert "priority" not in state["result"]["draft"]


async def test_no_sentence_when_nobody_asked_for_priority_and_none_was_drafted() -> (
    None
):
    _, _, state, _, _ = await draft_turn(
        "Kufri 2023.1", drafted=make_draft(), request=REQUEST
    )
    assert "not_available" not in state["result"]
    assert "Priority" not in state["result"]["message"]


async def test_the_sentence_appears_once_even_after_a_redraft() -> None:
    from assistant.activity_checker import Issue, ValidationReport

    past = ValidationReport(
        "checked",
        False,
        (Issue("dueDate", "PAST_DATE", "The due date is in the past."),),
    )
    model = FakeChatModel(
        create_label(),
        make_draft(priority="high", dueDate="2026-10-01"),
        make_draft(priority="high"),
    )
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        FakeChecker(past, VALID),
        FakeCreator(),
        today=lambda: date(2026, 11, 16),
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(ASKED_URGENT)],
            "product": PRODUCT,
            "release": "Kufri 2023.1",
        },
        {"configurable": {"thread_id": "r"}},
    )
    assert state["result"]["not_available"] == [PRIORITY.format(r="Kufri 2023.1")]
    assert "priority" not in state["result"]["draft"]


async def test_an_unasked_priority_from_the_model_is_dropped_without_a_pointless_retry() -> (
    None
):
    """On a release without priority, a priority the model invented is removed and nothing is retried."""
    model = FakeChatModel(create_label(), make_draft(priority="high"))
    checker = FakeChecker(VALID)
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        checker,
        FakeCreator(),
        today=lambda: date(2026, 11, 16),
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(REQUEST)],
            "product": PRODUCT,
            "release": "Kufri 2023.1",
        },
        {"configurable": {"thread_id": "u"}},
    )
    assert state["result"]["status"] == "ready_for_approval"
    assert len(model.calls) == 2 and len(checker.calls) == 1
    assert "priority" not in checker.calls[0][2]


async def test_the_sentence_is_never_written_by_the_model() -> None:
    model = FakeChatModel(create_label(), make_draft(priority="high"))
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        FakeChecker(VALID),
        FakeCreator(),
        today=lambda: date(2026, 11, 16),
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(ASKED_URGENT)],
            "product": PRODUCT,
            "release": "Kufri 2023.1",
        },
        {"configurable": {"thread_id": "m"}},
    )
    sentence = PRIORITY.format(r="Kufri 2023.1")
    sent = json.dumps([[str(m) for m in call] for call in model.calls])
    assert (
        "isn't available" not in sent
    )  # nothing the model saw or wrote carries the sentence
    assert state["result"]["not_available"] == [sentence]


# ---- the real chain: the API request and the signed approval ----------------------------------


async def test_on_2023_1_no_priority_reaches_the_api_and_the_approval_still_works(
    mcp: Client, spy: SpyHttp
) -> None:
    model = FakeChatModel(create_label(), make_draft(priority="high"))
    graph = real_graph(mcp, model)
    config = {"configurable": {"thread_id": "chain"}}
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(ASKED_URGENT)],
            "product": PRODUCT,
            "release": "Kufri 2023.1",
        },
        config,
    )
    assert state["result"]["status"] == "ready_for_approval"
    assert (
        state["result"]["validation"]["warnings"] == []
    )  # nothing to warn about: it was removed
    final = await graph.ainvoke(Command(resume="approve"), config)
    assert final["result"]["status"] == "created", final["result"]["message"]
    assert len(spy.posted) == 1 and "priority" not in spy.posted[0]
    assert "priority" not in final["result"]["activity"]


async def test_on_2023_2_the_priority_reaches_the_api(
    mcp: Client, spy: SpyHttp
) -> None:
    model = FakeChatModel(create_label(), make_draft(priority="high"))
    graph = real_graph(mcp, model)
    config = {"configurable": {"thread_id": "chain2"}}
    await graph.ainvoke(
        {
            "messages": [HumanMessage(ASKED_URGENT)],
            "product": PRODUCT,
            "release": "Kufri 2023.2",
        },
        config,
    )
    final = await graph.ainvoke(Command(resume="approve"), config)
    assert final["result"]["status"] == "created"
    assert spy.posted[0]["priority"] == "high"
    assert final["result"]["activity"]["priority"] == "high"


# ---- the golden cases G19 to G22 --------------------------------------------------------------


async def test_golden_g19_reopen_reason_on_2023_2(mcp: Client) -> None:
    case = GOLDEN["G19"]
    result = await ask_claim(mcp, case["input"]["request"], case["release"])
    assert result["not_available"] == [case["expect"]["sentence"]]
    for name in case["expect"]["fields_absent"]:
        assert name not in result["claim"]


async def test_golden_g20_total_incurred_loss_on_2023_1(mcp: Client) -> None:
    case = GOLDEN["G20"]
    result = await ask_claim(mcp, case["input"]["request"], case["release"])
    assert result["not_available"] == [case["expect"]["sentence"]]
    for name in case["expect"]["fields_absent"]:
        assert name not in result["claim"]


async def test_golden_g21_total_incurred_loss_on_2023_2(mcp: Client) -> None:
    case = GOLDEN["G21"]
    result = await ask_claim(mcp, case["input"]["request"], case["release"])
    assert "not_available" not in result
    facts = {fact["label"]: fact["value"] for fact in result["facts"]}
    assert facts["Total incurred loss"] == case["expect"]["total_incurred_loss_shown"]


async def test_golden_g22_priority_request_on_2023_1(mcp: Client, spy: SpyHttp) -> None:
    case = GOLDEN["G22"]
    model = FakeChatModel(create_label(), make_draft(priority="high"))
    graph = real_graph(mcp, model)
    config = {"configurable": {"thread_id": "g22"}}
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(case["input"]["request"])],
            "product": PRODUCT,
            "release": case["release"],
        },
        config,
    )
    assert state["result"]["not_available"] == [case["expect"]["sentence"]]
    assert "priority" not in state["result"]["draft"]
    await graph.ainvoke(Command(resume="approve"), config)
    assert "priority" not in spy.posted[0]


# ---- the short summary on a release that hides claim fields -----------------------------------

RAW = {c["claimId"]: c for c in load_json(DATA_DIR / "claims.json")}


def test_only_releases_that_hide_claim_fields_hold_back_the_notes() -> None:
    from contracts.release_messages import lacks_claim_fields

    assert lacks_claim_fields("Kufri 2024.1") is False
    assert lacks_claim_fields("Kufri 2023.2") is True
    assert lacks_claim_fields("Kufri 2023.1") is True


def short(claim_id: str) -> str:
    """A short summary that passes every check for this claim (it says the status and nothing else)."""
    return f"{RAW[claim_id]['status']} claim after the loss."


async def summarise(mcp: Client, release: str, claim_id: str, *answers: Narrative):
    model = FakeChatModel(label("claim_summary", claim_id), *answers)
    state = await real_graph(mcp, model).ainvoke(
        {
            "messages": [HumanMessage(f"Summarise claim {claim_id}")],
            "product": PRODUCT,
            "release": release,
        },
        {"configurable": {"thread_id": f"{release}-{claim_id}"}},
    )
    return state["result"], model


def shown_to_model(model: FakeChatModel) -> str:
    """The text of the summary request the model received (its second call)."""
    return " ".join(str(m.content) for m in model.calls[1])


@pytest.mark.parametrize("release", ["Kufri 2023.2", "Kufri 2023.1"])
@pytest.mark.parametrize("claim_id", ["CLM-2024-001", "CLM-2024-002", "CLM-2024-003"])
async def test_a_release_that_hides_claim_fields_still_gets_a_short_ai_summary(
    mcp: Client, release: str, claim_id: str
) -> None:
    text = short(claim_id)
    result, model = await summarise(mcp, release, claim_id, Narrative(narrative=text))
    assert result["status"] == "ok" and result["narrative"] == text
    assert len(model.calls) == 2  # the route, then the summary: the model IS asked now
    assert text in result["message"] and result["facts"]


@pytest.mark.parametrize("release", ["Kufri 2023.2", "Kufri 2023.1"])
@pytest.mark.parametrize("claim_id", ["CLM-2024-001", "CLM-2024-002", "CLM-2024-003"])
async def test_on_those_releases_the_model_is_not_shown_the_notes_or_a_field_the_release_lacks(
    mcp: Client, release: str, claim_id: str
) -> None:
    _, model = await summarise(
        mcp, release, claim_id, Narrative(narrative=short(claim_id))
    )
    seen = shown_to_model(model)
    raw = RAW[claim_id]
    assert raw["lossDescription"] in seen  # what happened is shown
    assert raw["notes"] not in seen  # the notes can carry what the release hides
    if raw.get("reopenReason"):
        assert raw["reopenReason"] not in seen
    for field in unavailable_fields("Claim", release):
        assert field not in seen, field
    if release == "Kufri 2023.1":
        assert "totalIncurredLoss" not in seen
        assert f"{raw['totalIncurredLoss']:,.2f}" not in seen
    else:  # 2023.2 has the total, so the model may mention it
        assert "totalIncurredLoss" in seen


async def test_on_2023_1_a_summary_with_an_amount_never_reaches_the_page(
    mcp: Client,
) -> None:
    """The reported case: CLM-2024-003 on 2023.1 must not state the first settlement next to the 'not shown' line."""
    settled = Narrative(
        narrative="Reopened liability claim, initially settled for EUR 2,200."
    )
    result, model = await summarise(
        mcp, "Kufri 2023.1", "CLM-2024-003", settled, settled
    )
    assert result["status"] == "narrative_unavailable"
    assert len(model.calls) == 3  # the route, the summary, one retry
    assert "2,200" not in result["summary"]
    shown_summary = result["message"].split("checked against the claim:")[0]
    assert (
        "EUR" not in result["summary"]
        and "Total incurred loss" not in result["summary"]
    )
    assert shown_summary  # the facts and the sentence from the facts are shown instead


async def test_on_2023_2_the_same_summary_is_accepted_because_the_release_has_the_total(
    mcp: Client,
) -> None:
    settled = Narrative(
        narrative="Reopened liability claim, initially settled for EUR 2,200."
    )
    result, _ = await summarise(mcp, "Kufri 2023.2", "CLM-2024-003", settled)
    assert result["status"] == "ok" and result["narrative"] == settled.narrative


async def test_the_latest_release_shows_the_model_the_notes_and_the_reopen_reason(
    mcp: Client,
) -> None:
    _, model = await summarise(
        mcp, "Kufri 2024.1", "CLM-2024-003", Narrative(narrative=short("CLM-2024-003"))
    )
    seen = shown_to_model(model)
    assert RAW["CLM-2024-003"]["notes"] in seen
    assert RAW["CLM-2024-003"]["reopenReason"] in seen


@pytest.mark.parametrize("release", ["Kufri 2023.2", "Kufri 2023.1"])
async def test_a_summary_that_fails_the_checks_falls_back_to_a_sentence_from_the_facts(
    mcp: Client, release: str
) -> None:
    bad = Narrative(narrative="The total is 9,999 EUR.")
    result, model = await summarise(mcp, release, "CLM-2024-003", bad, bad)
    assert result["status"] == "narrative_unavailable" and result["narrative"] is None
    assert len(model.calls) == 3  # the route, the summary, one retry
    sentence = result["summary"]
    assert sentence in result["message"] and "9,999" not in result["message"]
    assert sentence.startswith("Reopened Liability claim CLM-2024-003")
    assert (
        "Reopen reason" not in sentence
        and RAW["CLM-2024-003"]["reopenReason"] not in sentence
    )
    if release == "Kufri 2023.1":
        assert "Total incurred loss" not in sentence
    else:
        assert "Total incurred loss 7,800.00 EUR." in sentence


async def test_the_latest_release_still_shows_the_checked_ai_wording(
    mcp: Client,
) -> None:
    model = FakeChatModel(
        label("claim_summary", "CLM-2024-001"), Narrative(narrative=GOOD)
    )
    state = await real_graph(mcp, model).ainvoke(
        {
            "messages": [HumanMessage("Summarise claim CLM-2024-001")],
            "product": PRODUCT,
            "release": "Kufri 2024.1",
        },
        {"configurable": {"thread_id": "w2"}},
    )
    assert state["result"]["status"] == "ok"
    assert state["result"]["narrative"] == GOOD
    assert len(model.calls) == 2
