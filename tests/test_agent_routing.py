"""Tests for the agent's routing graph. The model is a scripted fake: no OpenAI call, no key read."""

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from assistant.activity_checker import ValidationReport
from assistant.activity_creator import CreationResult
from assistant.claim_source import ClaimLookup
from assistant.graph import (
    UNSUPPORTED_MESSAGE,
    Classification,
    build_graph,
    mentioned_claim_id,
)
from assistant.rag import build_index
from assistant.retrieval import LocalRetriever, retrieve
from assistant.retriever import RetrievalResult, Retriever
from tests.fake_embeddings import FakeEmbeddings

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = "Guidewire ClaimCenter"
CURRENT = "Kufri 2024.1"
OLDER = "Kufri 2023.2"


class FakeChatModel:
    """Stands in for a chat model: returns scripted classifications and records every call."""

    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[list[Any]] = []
        self.schema: Any = None

    def with_structured_output(self, schema: Any) -> "FakeChatModel":
        self.schema = schema
        return self

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append(messages)
        return self.results.pop(0)


class FakeRetriever:
    """A retriever that is not the local store. It records any call it receives."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        self.calls.append((question, product, release))
        return RetrievalResult("no_documentation_for_release", product, release, [])


class FakeClaims:
    """A claim source that finds nothing, so routing tests never need a summary from the model."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def get_claim(self, claim_id: str, release: str) -> ClaimLookup:
        self.calls.append((claim_id, release))
        return ClaimLookup("not_found", None, f"No claim with ID {claim_id!r} exists.")


class FakeChecker:
    """An activity checker that records what it is asked and returns scripted reports in order.

    With no reports scripted it says the check is unavailable, so a test that never expects a check
    would notice one being treated as valid.
    """

    def __init__(self, *reports: ValidationReport) -> None:
        self.reports = list(reports)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def validate(
        self, claim_id: str, release: str, activity: dict[str, Any]
    ) -> ValidationReport:
        self.calls.append((claim_id, release, activity))
        if self.reports:
            return self.reports.pop(0)
        return ValidationReport("unavailable", message="No checker in this test.")


class FakeCreator:
    """An activity creator that records every attempt and returns scripted results in order.

    With none scripted it returns a created activity, so a test notices if anything was created
    that should not have been: it checks ``calls``.
    """

    def __init__(self, *results: CreationResult) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, str, dict[str, Any], str]] = []

    async def create(
        self,
        claim_id: str,
        release: str,
        activity: dict[str, Any],
        idempotency_key: str,
    ) -> CreationResult:
        self.calls.append((claim_id, release, activity, idempotency_key))
        if self.results:
            return self.results.pop(0)
        return CreationResult(
            "created", {"activityId": "ACT-TEST-0001", "status": "Open", **activity}
        )


def invoke(graph: Any, state: dict, config: dict) -> dict:
    """Run the graph. The claim node is async, so every route is run with ainvoke."""
    return asyncio.run(graph.ainvoke(state, config))


def label(intent: str, claim_id: str | None = None) -> Classification:
    """A scripted classification."""
    return Classification(intent=intent, claim_id=claim_id)


def run(
    text: str,
    scripted: Any,
    release: str = CURRENT,
    thread: str = "t1",
    graph: Any = None,
    model: FakeChatModel | None = None,
):
    """Send one message through a fresh graph (or the one given) and return the final state."""
    model = model or FakeChatModel(scripted)
    graph = graph or build_graph(
        model, FakeRetriever(), FakeClaims(), FakeChecker(), FakeCreator()
    )
    state = invoke(
        graph,
        {"messages": [HumanMessage(text)], "product": PRODUCT, "release": release},
        {"configurable": {"thread_id": thread}},
    )
    return state, model


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Which fields are required to create an activity?", "doc_question"),
        ("Summarise claim CLM-2024-001", "claim_summary"),
        ("Create a follow-up for claim CLM-2024-001", "create_activity"),
        ("Hello there", "unsupported"),
    ],
)
def test_each_intent_routes_to_its_own_node(text: str, intent: str) -> None:
    """The route recorded is the intent the model chose, and the intent is kept in the state."""
    state, _ = run(text, label(intent))
    assert state["intent"] == intent
    assert state["result"]["route"] == intent


def test_an_unsupported_message_gets_a_plain_reply() -> None:
    """A greeting is not forced into a documentation answer: the user is told what the assistant can do."""
    state, _ = run("Hi!", label("unsupported"))
    assert state["result"]["message"] == UNSUPPORTED_MESSAGE
    assert "documentation questions" in UNSUPPORTED_MESSAGE


def test_the_claim_id_is_extracted_for_claim_questions() -> None:
    """A claim ID the user typed is kept, for a summary and for a new activity."""
    for intent in ("claim_summary", "create_activity"):
        state, _ = run("About CLM-2024-001 please", label(intent, "CLM-2024-001"))
        assert state["claim_id"] == "CLM-2024-001"


def test_the_claim_id_is_none_for_doc_and_unsupported_questions() -> None:
    """Even if the model returns an ID, a doc question or an unsupported message keeps none."""
    for intent in ("doc_question", "unsupported"):
        state, _ = run("see CLM-2024-001", label(intent, "CLM-2024-001"))
        assert state["claim_id"] is None


def test_a_claim_id_the_user_never_typed_is_dropped() -> None:
    """The model cannot invent a claim: an ID that is not in the user's messages is removed."""
    state, _ = run("Summarise my claim", label("claim_summary", "CLM-9999-999"))
    assert state["intent"] == "claim_summary"
    assert state["claim_id"] is None


def test_a_claim_id_typed_in_lower_case_is_matched_and_normalised() -> None:
    """Typing clm-2024-001 finds the claim, written in the trainer's upper case."""
    assert (
        mentioned_claim_id("clm-2024-001", [HumanMessage("show clm-2024-001")])
        == "CLM-2024-001"
    )
    assert mentioned_claim_id("", [HumanMessage("x")]) is None
    assert mentioned_claim_id(None, [HumanMessage("x")]) is None


def test_an_unknown_release_is_rejected_before_any_model_call() -> None:
    """A release the trainer does not list stops the turn with a clear message and no model call."""
    model = FakeChatModel(label("doc_question"))
    state, _ = run("anything", None, release="Kufri 1999.9", model=model)
    assert model.calls == []
    assert state["result"]["route"] == "rejected"
    assert "Unknown release" in state["result"]["message"]
    assert "Kufri 2024.1" in state["result"]["message"]
    assert not state.get("intent")


def test_a_release_with_no_documents_is_still_a_valid_release() -> None:
    """2023.2 is a listed release (it just has no documents), so classification goes ahead."""
    state, model = run("How long does a token last?", label("doc_question"), OLDER)
    assert len(model.calls) == 1
    assert state["release"] == OLDER
    assert state["result"]["route"] == "doc_question"


def test_the_model_is_asked_for_a_classification_and_sees_the_conversation() -> None:
    """The model returns the Classification shape and receives the system prompt and the message."""
    state, model = run("How long does a token last?", label("doc_question"))
    assert model.schema is Classification
    system, human = model.calls[0]
    assert "intent" in system.content and "Never invent a claim ID" in system.content
    assert human.content == "How long does a token last?"


def test_a_plain_dictionary_from_the_model_is_validated() -> None:
    """Some models return a dictionary: it is validated into a Classification, not trusted."""
    state, _ = run(
        "Summarise CLM-2024-001",
        {"intent": "claim_summary", "claim_id": "CLM-2024-001"},
    )
    assert state["claim_id"] == "CLM-2024-001"


def test_an_intent_outside_the_four_is_refused() -> None:
    """A made-up intent cannot become a route: it fails validation."""
    with pytest.raises(ValueError):
        run("x", {"intent": "delete_claim", "claim_id": None})


def test_state_is_kept_per_thread_across_two_invocations() -> None:
    """The same thread_id remembers earlier messages; a different thread starts fresh."""
    model = FakeChatModel(
        label("unsupported"), label("unsupported"), label("unsupported")
    )
    graph = build_graph(
        model, FakeRetriever(), FakeClaims(), FakeChecker(), FakeCreator()
    )
    first, _ = run("first question", None, graph=graph, model=model)
    second, _ = run("second question", None, graph=graph, model=model)
    other, _ = run("other thread", None, graph=graph, model=model, thread="t2")
    assert [m.content for m in first["messages"]] == ["first question"]
    assert [m.content for m in second["messages"]] == [
        "first question",
        "second question",
    ]
    assert [m.content for m in other["messages"]] == ["other thread"]
    assert [m.content for m in model.calls[1][1:]] == [
        "first question",
        "second question",
    ]


def test_a_new_turn_does_not_keep_the_last_turns_claim_id() -> None:
    """A claim ID from one turn is not carried into a turn that has none."""
    model = FakeChatModel(label("claim_summary", "CLM-2024-001"), label("doc_question"))
    graph = build_graph(
        model, FakeRetriever(), FakeClaims(), FakeChecker(), FakeCreator()
    )
    first, _ = run("Summarise CLM-2024-001", None, graph=graph, model=model)
    second, _ = run("How do tokens work?", None, graph=graph, model=model)
    assert first["claim_id"] == "CLM-2024-001"
    assert second["claim_id"] is None


def test_a_rejected_turn_is_not_followed_by_a_stale_route() -> None:
    """After a good turn, an unknown release gives a rejection, not the earlier intent's route."""
    model = FakeChatModel(label("doc_question"))
    graph = build_graph(
        model, FakeRetriever(), FakeClaims(), FakeChecker(), FakeCreator()
    )
    run("first", None, graph=graph, model=model)
    state, _ = run("again", None, graph=graph, model=model, release="Nope 1.0")
    assert state["result"]["route"] == "rejected"
    assert not state.get("intent")
    assert len(model.calls) == 1


def test_the_graph_works_with_a_retriever_that_is_not_the_local_store() -> None:
    """Only the Retriever interface is needed: a fake backend is searched and routing works."""
    fake = FakeRetriever()
    assert isinstance(fake, Retriever)
    model = FakeChatModel(label("doc_question"))
    state, _ = run(
        "q",
        None,
        graph=build_graph(model, fake, FakeClaims(), FakeChecker(), FakeCreator()),
        model=model,
    )
    assert state["result"]["route"] == "doc_question"
    assert fake.calls == [
        ("q", PRODUCT, CURRENT)
    ]  # the doc node searched through the interface


def test_the_local_search_satisfies_the_interface_and_returns_what_retrieve_returns() -> (
    None
):
    """LocalRetriever is a Retriever, and wraps the existing retrieve() without changing it."""
    store = build_index(FakeEmbeddings())
    local = LocalRetriever(store)
    assert isinstance(local, Retriever)
    question = "how long does an access token last"
    assert local.retrieve(question, PRODUCT, CURRENT) == retrieve(
        store, question, PRODUCT, CURRENT
    )
    assert (
        len(LocalRetriever(store, k=2).retrieve(question, PRODUCT, CURRENT).hits) == 2
    )


def test_hits_carry_only_plain_values() -> None:
    """A hit holds strings and a score, not a LangChain Document, so any backend can return it."""
    store = build_index(FakeEmbeddings())
    hit = LocalRetriever(store).retrieve("tokens", PRODUCT, CURRENT).hits[0]
    assert {type(getattr(hit, name)) for name in ("text", "product", "release")} == {
        str
    }
    assert isinstance(hit.score, float)
    assert set(hit.citation) == {"product", "release", "doc_id", "title", "section"}


def test_the_graph_imports_no_vector_store_and_no_openai_code() -> None:
    """The graph module depends on the interface only: importing it loads no search or OpenAI code."""
    code = (
        "import sys, assistant.graph;"
        "bad = [m for m in ('assistant.retrieval', 'openai', 'torch', 'langchain_openai',"
        " 'langchain_core.vectorstores') if m in sys.modules];"
        "print(bad)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
