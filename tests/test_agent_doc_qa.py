"""Tests for the agent's documentation-question route (R1 through the graph).

The model is a scripted fake (classification first, then answer drafts) and the search is either the
local index with fake embeddings or a fake retriever. No test calls OpenAI or reads the key.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from assistant.answers import AnswerDraft
from assistant.graph import build_graph
from assistant.rag import build_index
from assistant.retrieval import LocalRetriever
from assistant.retriever import CrossReleaseError, Hit, RetrievalResult
from tests.fake_embeddings import FakeEmbeddings
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeClaims,
    FakeCreator,
    invoke,
    label,
)

PRODUCT = "Guidewire ClaimCenter"
CURRENT = "Kufri 2024.1"
NO_DOCS = "Kufri 2023.2"
QUESTION = "how long does an access token last"


@pytest.fixture(scope="module")
def retriever() -> LocalRetriever:
    """The trainer's documents with the fake embedder, behind the Retriever interface."""
    return LocalRetriever(build_index(FakeEmbeddings()))


class RecordingRetriever:
    """Wraps another retriever and records what it was asked."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[tuple[str, str, str]] = []

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        self.calls.append((question, product, release))
        return self.inner.retrieve(question, product, release)


class ForeignRetriever:
    """A backend that breaks the rule: it returns a piece from another release."""

    def __init__(self, release: str = NO_DOCS, product: str = PRODUCT) -> None:
        self.release, self.product = release, product

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        hit = Hit(
            "Other - 1. Tokens\n\nA token lasts 1800 seconds.",
            self.product,
            self.release,
            "doc9",
            "Other",
            "1. Tokens",
            0.9,
        )
        return RetrievalResult("ok", product, release, [hit])


def draft(
    text: str = "A token lasts 3600 seconds [1].", cited: list[int] | None = None
) -> AnswerDraft:
    """A scripted answer that passes the citation checks."""
    return AnswerDraft(
        answerable=True, answer=text, cited_sources=[1] if cited is None else cited
    )


def ask(
    retriever,
    *scripted,
    question: str = QUESTION,
    release: str = CURRENT,
    thread: str = "t1",
    graph=None,
    model: FakeChatModel | None = None,
):
    """One turn through the graph. The first scripted result is the classification."""
    model = model or FakeChatModel(*scripted)
    graph = graph or build_graph(
        model, retriever, FakeClaims(), FakeChecker(), FakeCreator()
    )
    state = invoke(
        graph,
        {"messages": [HumanMessage(question)], "product": PRODUCT, "release": release},
        {"configurable": {"thread_id": thread}},
    )
    return state, model


def test_a_question_gets_a_cited_answer_built_from_the_real_pieces(retriever) -> None:
    """The text is the model's, but the sources shown are the retrieved pieces, in full."""
    state, _ = ask(retriever, label("doc_question"), draft())
    result = state["result"]
    real = retriever.retrieve(QUESTION, PRODUCT, CURRENT).hits[0]
    assert result["route"] == "doc_question" and result["status"] == "ok"
    assert result["message"] == "A token lasts 3600 seconds [1]."
    [citation] = result["citations"]
    assert citation["number"] == 1
    assert (citation["doc_id"], citation["section"], citation["title"]) == (
        real.doc_id,
        real.section,
        real.title,
    )
    assert (citation["product"], citation["release"]) == (PRODUCT, CURRENT)
    assert citation["text"] and citation["text"] in real.text


def test_the_retriever_is_asked_the_users_question_for_the_selected_release(
    retriever,
) -> None:
    """The graph searches through the interface, with exactly the question, product and release."""
    spy = RecordingRetriever(retriever)
    ask(spy, label("doc_question"), draft())
    assert spy.calls == [(QUESTION, PRODUCT, CURRENT)]


def test_every_source_the_model_sees_is_from_the_selected_release(retriever) -> None:
    """The model is shown the retrieved sources only, all labelled with the selected release."""
    state, model = ask(retriever, label("doc_question"), draft())
    human = model.calls[1][1].content
    assert f"Release: {CURRENT}" in human and human.count("[Source ") >= 4
    assert {c["release"] for c in state["result"]["citations"]} == {CURRENT}


def test_a_release_without_documents_says_so_and_calls_the_model_only_to_classify(
    retriever,
) -> None:
    """2023.2 has no documents: a fixed message, no sources, and no answer-drafting call."""
    state, model = ask(retriever, label("doc_question"), release=NO_DOCS)
    result = state["result"]
    assert result["status"] == "no_documentation_for_release"
    assert "no documentation" in result["message"] and NO_DOCS in result["message"]
    assert result["citations"] == []
    assert len(model.calls) == 1


def test_a_question_the_docs_do_not_cover_is_not_answered(retriever) -> None:
    """If the model says the sources do not answer it, the user sees that and no sources."""
    refusal = AnswerDraft(answerable=False, answer="", cited_sources=[])
    state, _ = ask(
        retriever, label("doc_question"), refusal, question="Delete a claim?"
    )
    result = state["result"]
    assert result["status"] == "not_in_documentation"
    assert "isn't covered" in result["message"] and CURRENT in result["message"]
    assert result["citations"] == []


def test_a_citation_the_model_made_up_is_retried_once_with_feedback(retriever) -> None:
    """Citing a source that was not retrieved is rejected; the retry is told why and may succeed."""
    state, model = ask(
        retriever, label("doc_question"), draft("Wrong [9].", cited=[9]), draft()
    )
    assert state["result"]["status"] == "ok"
    assert len(model.calls) == 3  # classify, rejected draft, accepted draft
    assert "rejected" in model.calls[2][-1].content


def test_two_bad_drafts_show_no_answer_at_all(retriever) -> None:
    """After the retry also fails, nothing is shown: no text from the model and no sources."""
    bad = draft("Wrong [9].", cited=[9])
    state, model = ask(retriever, label("doc_question"), bad, bad)
    result = state["result"]
    assert result["status"] == "citation_check_failed"
    assert "Wrong" not in result["message"] and result["citations"] == []
    assert len(model.calls) == 3


@pytest.mark.parametrize(
    "foreign",
    [
        ForeignRetriever(),
        ForeignRetriever(release=CURRENT, product="Guidewire PolicyCenter"),
    ],
)
def test_a_backend_that_returns_another_release_or_product_is_refused(foreign) -> None:
    """The guard is in the answer step, so any search backend is held to the same rule."""
    model = FakeChatModel(label("doc_question"), draft())
    with pytest.raises(CrossReleaseError):
        ask(foreign, model=model)
    assert (
        len(model.calls) == 1
    )  # classified, but the model never saw the foreign piece


def test_the_answer_is_added_to_the_conversation_and_seen_on_the_next_turn(
    retriever,
) -> None:
    """The reply is kept in the thread's messages, and the next classification can see it."""
    model = FakeChatModel(label("doc_question"), draft(), label("claim_summary"))
    graph = build_graph(model, retriever, FakeClaims(), FakeChecker(), FakeCreator())
    first, _ = ask(retriever, graph=graph, model=model)
    ask(retriever, question="and CLM-2024-001?", graph=graph, model=model)
    assert isinstance(first["messages"][-1], AIMessage)
    assert first["messages"][-1].content == "A token lasts 3600 seconds [1]."
    third_call = model.calls[2]
    assert [m.content for m in third_call[1:]] == [
        QUESTION,
        "A token lasts 3600 seconds [1].",
        "and CLM-2024-001?",
    ]


def test_a_blank_message_is_unsupported_with_no_model_call(retriever) -> None:
    """Nothing to classify means a plain reply, without asking the model or searching."""
    spy = RecordingRetriever(retriever)
    model = FakeChatModel()
    state, _ = ask(spy, question="   ", model=model)
    assert (
        state["result"]["route"] == "unsupported" and state["intent"] == "unsupported"
    )
    assert model.calls == [] and spy.calls == []


def test_the_activity_route_does_not_search_the_documents(retriever) -> None:
    """A follow-up request reads the claim and drafts; it never searches the documentation."""
    spy = RecordingRetriever(retriever)
    state, _ = ask(
        spy, label("create_activity", "CLM-2024-001"), question="CLM-2024-001"
    )
    assert state["result"]["route"] == "create_activity"
    assert "citations" not in state["result"]
    assert spy.calls == []
