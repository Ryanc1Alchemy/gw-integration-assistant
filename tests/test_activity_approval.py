"""Tests for the approval pause and the create step of the graph (R4).

The model, the checker and the creator are scripted fakes, so nothing touches OpenAI, the MCP server or
the mock API. What matters here: nothing is created without the exact answer "approve", the exact
validated draft is what gets created, and a repeat uses the same reference.
"""

from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from assistant.activity_creator import CreationResult
from assistant.graph import approve_again, build_graph
from tests.test_activity_draft import REQUEST, VALID, create_label, make_draft
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeCreator,
    FakeRetriever,
)
from tests.test_claim_summary import FakeClaimSource

PRODUCT = "Guidewire ClaimCenter"
RELEASE = "Kufri 2024.1"
TODAY = date(2026, 11, 16)


async def start(
    *scripted: Any,
    creator: FakeCreator | None = None,
    request: str = REQUEST,
    thread: str = "t1",
    reports: tuple[Any, ...] = (VALID,),
    graph: Any = None,
    model: FakeChatModel | None = None,
):
    """Draft and check an activity; the graph pauses at the approval step."""
    model = model or FakeChatModel(*scripted)
    creator = creator or FakeCreator()
    checker = FakeChecker(*reports)
    graph = graph or build_graph(
        model, FakeRetriever(), FakeClaimSource(), checker, creator, today=lambda: TODAY
    )
    config = {"configurable": {"thread_id": thread}}
    state = await graph.ainvoke(
        {"messages": [HumanMessage(request)], "product": PRODUCT, "release": RELEASE},
        config,
    )
    return graph, config, state, model, creator


async def decide(graph: Any, config: Any, answer: Any) -> dict[str, Any]:
    return await graph.ainvoke(Command(resume=answer), config)


def pending(state: dict[str, Any]) -> Any:
    """The approval request the graph is waiting on, or None."""
    interrupts = state.get("__interrupt__")
    return interrupts[0].value if interrupts else None


# ---- the pause --------------------------------------------------------------------------------


async def test_a_ready_draft_pauses_for_approval_and_creates_nothing() -> None:
    _, _, state, _, creator = await start(create_label(), make_draft())
    request = pending(state)
    assert request is not None and state["result"]["status"] == "ready_for_approval"
    assert request["type"] == "approve_activity"
    assert request["claim_id"] == "CLM-2024-001" and request["release"] == RELEASE
    assert request["draft"] == make_draft().to_request()
    assert request["validation"]["valid"] is True
    assert creator.calls == []


async def test_the_card_shows_the_reference_that_will_be_used() -> None:
    _, _, state, _, _ = await start(create_label(), make_draft())
    key = pending(state)["idempotency_key"]
    assert key and state["result"]["idempotency_key"] == key
    assert f"Reference (Idempotency-Key): {key}" in state["result"]["message"]


async def test_drafts_that_fail_never_reach_the_approval_step() -> None:
    from assistant.activity_checker import Issue, ValidationReport

    down = ValidationReport("unavailable", message="Busy.")
    bad = ValidationReport("checked", False, (Issue("dueDate", "PAST_DATE", "Past."),))
    for report in (down, bad, bad):
        _, _, state, _, creator = await start(
            create_label(), make_draft(), make_draft(), reports=(report, bad)
        )
        assert pending(state) is None and creator.calls == []
    state = (await start(create_label(None), request="Create a follow-up"))[2]
    assert pending(state) is None


# ---- approving --------------------------------------------------------------------------------


async def test_approving_creates_the_exact_draft_once_with_the_reference_shown() -> (
    None
):
    graph, config, state, model, creator = await start(create_label(), make_draft())
    key = pending(state)["idempotency_key"]
    done = await decide(graph, config, "approve")
    assert pending(done) is None
    assert creator.calls == [("CLM-2024-001", RELEASE, make_draft().to_request(), key)]
    result = done["result"]
    assert result["status"] == "created"
    assert result["activity"]["activityId"] == "ACT-TEST-0001"
    assert result["idempotency_key"] == key
    assert result["message"].startswith("Created activity ACT-TEST-0001:")
    assert "- Due date: 20/11/2026" in result["message"]
    assert isinstance(done["messages"][-1], AIMessage)
    assert done["messages"][-1].content == result["message"]
    assert (
        len(model.calls) == 2
    )  # classify and draft: approving and creating use no model


async def test_the_created_card_shows_warnings_from_the_api() -> None:
    from assistant.activity_checker import Issue

    warning = Issue("priority", "PRIORITY_IGNORED", "Ignored on this release.")
    creator = FakeCreator(
        CreationResult("created", {"activityId": "ACT-9"}, (warning,))
    )
    graph, config, *_ = await start(create_label(), make_draft(), creator=creator)
    done = await decide(graph, config, "approve")
    assert "Warnings:" in done["result"]["message"]
    assert "[PRIORITY_IGNORED]" in done["result"]["message"]


async def test_each_ready_draft_gets_its_own_reference() -> None:
    _, _, first, *_ = await start(create_label(), make_draft(), thread="a")
    _, _, second, *_ = await start(create_label(), make_draft(), thread="b")
    assert pending(first)["idempotency_key"] != pending(second)["idempotency_key"]


# ---- rejecting, and failing closed ------------------------------------------------------------


async def test_rejecting_writes_nothing_and_says_so() -> None:
    graph, config, _, _, creator = await start(create_label(), make_draft())
    done = await decide(graph, config, "reject")
    assert creator.calls == [] and pending(done) is None
    assert done["result"]["status"] == "rejected"
    assert done["result"]["message"] == "Rejected. Nothing has been created."
    assert done["messages"][-1].content == done["result"]["message"]


@pytest.mark.parametrize(
    "answer",
    [
        "Approve",
        "APPROVE",
        "approve ",
        " approve",
        "approved",
        "yes",
        "ok",
        "",
        True,
        1,
        {"decision": "approve"},
        ["approve"],
        "reject",
    ],
)
async def test_anything_but_the_exact_answer_approve_creates_nothing(
    answer: Any,
) -> None:
    graph, config, _, _, creator = await start(create_label(), make_draft())
    done = await decide(graph, config, answer)
    assert creator.calls == []
    assert done["result"]["status"] == "rejected"


async def test_a_resume_on_a_thread_with_nothing_pending_creates_nothing() -> None:
    graph, config, _, _, creator = await start(create_label(), make_draft())
    await decide(graph, config, "reject")
    await decide(graph, config, "approve")  # nothing is waiting any more
    assert creator.calls == []


async def test_approving_twice_through_the_graph_creates_once() -> None:
    graph, config, _, _, creator = await start(create_label(), make_draft())
    await decide(graph, config, "approve")
    await decide(graph, config, "approve")  # nothing is waiting any more
    assert len(creator.calls) == 1


# ---- a new message while a draft is waiting ---------------------------------------------------


async def test_a_new_message_abandons_the_waiting_draft_without_creating_it() -> None:
    model = FakeChatModel(
        create_label(),
        make_draft(),
        create_label(),
        make_draft(subject="A different subject", dueDate="2026-11-25"),
    )
    graph, config, first, _, creator = await start(model=model, reports=(VALID, VALID))
    old_key = pending(first)["idempotency_key"]
    second = await graph.ainvoke(
        {
            "messages": [HumanMessage("Actually, make it a different subject")],
            "product": PRODUCT,
            "release": RELEASE,
        },
        config,
    )
    assert creator.calls == []
    waiting = pending(second)
    assert waiting["draft"]["subject"] == "A different subject"
    assert waiting["idempotency_key"] != old_key
    done = await decide(graph, config, "approve")
    assert [c[2]["subject"] for c in creator.calls] == ["A different subject"]
    assert done["result"]["status"] == "created"


async def test_an_approval_on_one_thread_does_not_touch_another() -> None:
    model = FakeChatModel(create_label(), make_draft(), create_label(), make_draft())
    creator = FakeCreator()
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        FakeChecker(VALID, VALID),
        creator,
        today=lambda: TODAY,
    )
    _, config_a, a, *_ = await start(
        graph=graph, model=model, creator=creator, thread="a"
    )
    _, config_b, b, *_ = await start(
        graph=graph, model=model, creator=creator, thread="b"
    )
    await decide(graph, config_a, "approve")
    assert len(creator.calls) == 1
    assert creator.calls[0][3] == pending(a)["idempotency_key"]
    still_waiting = await graph.aget_state(config_b)
    assert still_waiting.next == ("approval",)
    await decide(graph, config_b, "reject")
    assert len(creator.calls) == 1


# ---- when creating does not go well -----------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "status", "heading"),
    [
        (
            CreationResult("refused", message="The claim is Closed."),
            "create_refused",
            "Nothing has been created.",
        ),
        (
            CreationResult("duplicate", message="Already created."),
            "duplicate",
            "No second activity was made.",
        ),
        (
            CreationResult("failed", message="Could not confirm."),
            "create_failed",
            "The activity was not confirmed.",
        ),
    ],
)
async def test_a_refusal_a_repeat_or_a_failure_is_shown_plainly_and_not_retried(
    outcome: CreationResult, status: str, heading: str
) -> None:
    creator = FakeCreator(outcome)
    graph, config, *_ = await start(create_label(), make_draft(), creator=creator)
    done = await decide(graph, config, "approve")
    assert len(creator.calls) == 1  # never retried by the graph
    result = done["result"]
    assert result["status"] == status
    assert result["message"] == f"{heading}\n{outcome.message}"
    assert "activity" not in result


async def test_a_creator_that_crashes_is_reported_not_raised() -> None:
    class Crashing(FakeCreator):
        async def create(self, *args: Any) -> CreationResult:
            raise RuntimeError("boom")

    graph, config, *_ = await start(create_label(), make_draft(), creator=Crashing())
    done = await decide(graph, config, "approve")
    assert done["result"]["status"] == "create_failed"
    assert "couldn't confirm" in done["result"]["message"]
    assert "boom" not in done["result"]["message"]


# ---- approving again --------------------------------------------------------------------------


async def test_approving_again_sends_the_same_draft_with_the_same_reference() -> None:
    duplicate = CreationResult(
        "duplicate", message="This activity has already been created."
    )
    creator = FakeCreator(CreationResult("created", {"activityId": "ACT-1"}), duplicate)
    graph, config, state, _, _ = await start(
        create_label(), make_draft(), creator=creator
    )
    key = pending(state)["idempotency_key"]
    await decide(graph, config, "approve")
    again = await approve_again(graph, config, creator)
    assert len(creator.calls) == 2 and creator.calls[0] == creator.calls[1]
    assert creator.calls[1][3] == key
    assert again["status"] == "duplicate"
    assert again["message"].endswith("This activity has already been created.")
    snapshot = await graph.aget_state(config)
    assert snapshot.values["result"] == again
    assert snapshot.values["messages"][-1].content == again["message"]


async def test_approving_again_with_nothing_approved_does_nothing() -> None:
    graph, config, _, _, creator = await start(create_label(), make_draft())
    result = await approve_again(
        graph, config, creator
    )  # still waiting: never approved
    assert creator.calls == [] and result["status"] == "nothing_to_repeat"
    await decide(graph, config, "reject")
    again = await approve_again(graph, config, creator)  # rejected: never approved
    assert creator.calls == [] and again["status"] == "nothing_to_repeat"


async def test_approving_again_does_not_reach_back_to_an_earlier_approved_draft() -> (
    None
):
    """A new message starts a new draft; an old approval must not be repeatable by mistake."""
    model = FakeChatModel(create_label(), make_draft(), create_label(), make_draft())
    creator = FakeCreator()
    graph = build_graph(
        model,
        FakeRetriever(),
        FakeClaimSource(),
        FakeChecker(VALID, VALID),
        creator,
        today=lambda: TODAY,
    )
    _, config, *_ = await start(graph=graph, model=model, creator=creator)
    await decide(graph, config, "approve")
    await graph.ainvoke(
        {
            "messages": [HumanMessage("another follow-up")],
            "product": PRODUCT,
            "release": RELEASE,
        },
        config,
    )
    result = await approve_again(graph, config, creator)
    assert result["status"] == "nothing_to_repeat" and len(creator.calls) == 1


# ---- what the model can reach ------------------------------------------------------------------


async def test_the_model_is_never_asked_anything_after_the_draft() -> None:
    graph, config, _, model, _ = await start(create_label(), make_draft())
    before = len(model.calls)
    await decide(graph, config, "approve")
    assert len(model.calls) == before


async def test_the_graph_imports_no_secret_or_tool_code() -> None:
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, assistant.graph;"
        "bad = [m for m in ('fastmcp', 'mcp_server', 'mcp_server.approval', 'mock_api',"
        " 'assistant.mcp_claims', 'assistant.mcp_activities', 'assistant.mcp_creator',"
        " 'assistant.retrieval', 'openai') if m in sys.modules];"
        "print(bad)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
