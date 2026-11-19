"""Tests for the OpenAI vector store retriever, using a fake OpenAI client only.

The fake store is filled by the real sync code from the trainer's documents, so these tests also prove
the files the script uploads are what the retriever expects. Nothing calls OpenAI or reads a key.
"""

import asyncio
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from assistant.answers import AnswerDraft, answer_question
from assistant.graph import build_graph
from assistant.openai_retriever import (
    DEFAULT_K,
    EXPIRED_MESSAGE,
    UNREACHABLE_MESSAGE,
    OpenAIRetriever,
)
from assistant.openai_store import sync
from assistant.retriever import (
    CrossReleaseError,
    Hit,
    RetrievalBackendError,
    RetrievalResult,
    Retriever,
)
from contracts.release_messages import no_documentation_message
from contracts.releases import UnknownReleaseError
from data_pack.loaders import load_docs
from tests.fake_openai import FakeOpenAI
from tests.test_agent_routing import FakeChatModel, FakeChecker, FakeCreator, label
from tests.test_claim_summary import FakeClaimSource

PRODUCT = "Guidewire ClaimCenter"
RELEASE = "Kufri 2024.1"
QUESTION = "Which fields are required to create an activity?"


@pytest.fixture
def client() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def retriever(client: FakeOpenAI) -> OpenAIRetriever:
    store_id = sync(client, None, load_docs(), lambda _: None)
    return OpenAIRetriever(client, store_id)


def test_it_satisfies_the_retriever_interface(retriever: OpenAIRetriever) -> None:
    assert isinstance(retriever, Retriever)


# ---- the filter ------------------------------------------------------------------------------


def test_every_search_filters_on_the_product_and_the_release(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    retriever.retrieve(QUESTION, PRODUCT, RELEASE)
    (call,) = client.called("vector_stores.search")
    _, store_id, query, filters, k, rewrite = call
    assert store_id == retriever._store_id and query == QUESTION
    assert filters == {
        "type": "and",
        "filters": [
            {"type": "eq", "key": "product", "value": PRODUCT},
            {"type": "eq", "key": "release", "value": RELEASE},
        ],
    }
    assert k == DEFAULT_K == 4 and rewrite is False


def test_a_release_with_no_documents_gives_no_hits_and_the_no_documentation_status(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    for release in ("Kufri 2023.2", "Kufri 2023.1"):
        result = retriever.retrieve(QUESTION, PRODUCT, release)
        assert result == RetrievalResult(
            "no_documentation_for_release", PRODUCT, release, []
        )
    assert [
        c[3]["filters"][1]["value"] for c in client.called("vector_stores.search")
    ] == [
        "Kufri 2023.2",
        "Kufri 2023.1",
    ]


def test_another_product_has_no_documents_either(retriever: OpenAIRetriever) -> None:
    result = retriever.retrieve(QUESTION, "Some Other Product", RELEASE)
    assert result.status == "no_documentation_for_release" and result.hits == []


def test_an_unknown_release_is_refused_before_any_search(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    with pytest.raises(UnknownReleaseError):
        retriever.retrieve(QUESTION, PRODUCT, "Kufri 2099.9")
    assert not client.called("vector_stores.search")


def test_an_empty_question_is_refused(retriever: OpenAIRetriever) -> None:
    with pytest.raises(ValueError):
        retriever.retrieve("   ", PRODUCT, RELEASE)


# ---- the shape of the hits --------------------------------------------------------------------


def test_hits_come_back_in_the_same_shape_as_the_local_search(
    retriever: OpenAIRetriever,
) -> None:
    result = retriever.retrieve(QUESTION, PRODUCT, RELEASE)
    assert (
        result.status == "ok"
        and result.product == PRODUCT
        and result.release == RELEASE
    )
    assert 1 <= len(result.hits) <= DEFAULT_K
    for hit in result.hits:
        assert isinstance(hit, Hit)
        assert (hit.product, hit.release) == (PRODUCT, RELEASE)
        assert hit.doc_id.startswith("doc") and hit.title and hit.section and hit.text
        assert isinstance(hit.score, float)
        assert hit.text.startswith(f"{hit.title} - {hit.section}\n\n")
        assert set(hit.citation) == {"product", "release", "doc_id", "title", "section"}


def test_a_hit_on_a_table_section_returns_the_whole_table(
    retriever: OpenAIRetriever,
) -> None:
    result = retriever.retrieve(
        "activity fields claimId subject activityType dueDate", PRODUCT, RELEASE
    )
    fields = next(h for h in result.hits if h.section == "2. Activity Fields")
    for name in (
        "claimId",
        "subject",
        "activityType",
        "dueDate",
        "assignedUser",
        "priority",
        "notes",
    ):
        assert name in fields.text


def test_the_citation_check_accepts_the_hits(retriever: OpenAIRetriever) -> None:
    class Drafter:
        def draft(
            self,
            question: str,
            release: str,
            sources: list[Hit],
            feedback: str | None = None,
        ):
            return AnswerDraft(
                answerable=True, answer="The fields are listed [1].", cited_sources=[1]
            )

    answer = answer_question(Drafter(), retriever, QUESTION, PRODUCT, RELEASE)
    assert answer.status == "ok" and len(answer.citations) == 1
    cited = answer.citations[0]
    assert (cited.product, cited.release) == (PRODUCT, RELEASE)
    assert cited.title and cited.section and cited.doc_id
    assert not cited.text.startswith(
        cited.title
    )  # the citation shows the body, not the title line


def test_the_release_rule_still_gives_the_plain_no_documentation_answer(
    retriever: OpenAIRetriever,
) -> None:
    model = FakeChatModel(label("doc_question"))
    graph = build_graph(
        model, retriever, FakeClaimSource(), FakeChecker(), FakeCreator()
    )
    state = asyncio.run(
        graph.ainvoke(
            {
                "messages": [HumanMessage(QUESTION)],
                "product": PRODUCT,
                "release": "Kufri 2023.1",
            },
            {"configurable": {"thread_id": "t"}},
        )
    )
    assert state["result"]["message"] == no_documentation_message("Kufri 2023.1")
    assert (
        len(model.calls) == 1
    )  # only the routing call: nothing was drafted from another release


# ---- fail closed ------------------------------------------------------------------------------


def test_a_result_from_another_release_is_refused(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    def wrong_release(results: list[Any]) -> list[Any]:
        for r in results:
            r.attributes = {**r.attributes, "release": "Kufri 2023.2"}
        return results

    client.tamper = wrong_release
    with pytest.raises(CrossReleaseError):
        retriever.retrieve(QUESTION, PRODUCT, RELEASE)


def test_a_result_from_another_product_is_refused(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    def wrong_product(results: list[Any]) -> list[Any]:
        for r in results:
            r.attributes = {**r.attributes, "product": "Guidewire PolicyCenter"}
        return results

    client.tamper = wrong_product
    with pytest.raises(CrossReleaseError):
        retriever.retrieve(QUESTION, PRODUCT, RELEASE)


@pytest.mark.parametrize(
    "missing", ["product", "release", "doc_id", "title", "section"]
)
def test_a_result_without_its_labels_is_refused(
    client: FakeOpenAI, retriever: OpenAIRetriever, missing: str
) -> None:
    def unlabelled(results: list[Any]) -> list[Any]:
        for r in results:
            r.attributes = {k: v for k, v in r.attributes.items() if k != missing}
        return results

    client.tamper = unlabelled
    with pytest.raises(CrossReleaseError):
        retriever.retrieve(QUESTION, PRODUCT, RELEASE)


def test_an_openai_failure_becomes_a_plain_error_that_never_repeats_the_raw_text(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    leaky = "sk-" + "abcdefghij1234"
    client.search_error = RuntimeError(f"the provider said no for {leaky}")
    with pytest.raises(RetrievalBackendError) as raised:
        retriever.retrieve(QUESTION, PRODUCT, RELEASE)
    assert leaky not in str(raised.value)
    assert str(raised.value) == UNREACHABLE_MESSAGE


def test_a_store_that_no_longer_exists_gives_the_same_plain_error(
    client: FakeOpenAI,
) -> None:
    gone = OpenAIRetriever(client, "vs_expired")
    with pytest.raises(RetrievalBackendError) as raised:
        gone.retrieve(QUESTION, PRODUCT, RELEASE)
    assert str(raised.value) == EXPIRED_MESSAGE


def test_the_expired_message_names_the_one_command_that_fixes_it() -> None:
    assert "expired or was deleted" in EXPIRED_MESSAGE
    assert "uv run python -m assistant.openai_store sync" in EXPIRED_MESSAGE
    assert "restart the app" in EXPIRED_MESSAGE


def test_the_start_up_check_passes_for_a_store_that_is_there(
    retriever: OpenAIRetriever,
) -> None:
    retriever.check_store()  # no error


def test_the_start_up_check_reads_only_its_own_store(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    colleague = client.add_colleague_store()
    before = len(client.calls)
    retriever.check_store()
    assert [c[0] for c in client.calls[before:]] == ["vector_stores.retrieve"]
    assert colleague not in client.touched_stores()


def test_the_start_up_check_says_when_the_store_was_deleted(
    client: FakeOpenAI,
) -> None:
    with pytest.raises(RetrievalBackendError) as raised:
        OpenAIRetriever(client, "vs_gone").check_store()
    assert str(raised.value) == EXPIRED_MESSAGE


def test_the_start_up_check_says_when_the_store_has_expired(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    store_id = retriever._store_id
    client.stores[store_id].status = "expired"  # type: ignore[attr-defined]
    with pytest.raises(RetrievalBackendError) as raised:
        retriever.check_store()
    assert str(raised.value) == EXPIRED_MESSAGE


def test_the_start_up_check_does_not_blame_expiry_for_a_network_problem(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    client.vector_stores.retrieve = lambda _id: (_ for _ in ()).throw(  # type: ignore[method-assign]
        ConnectionError("network down sk-abcdefghij1234")
    )
    with pytest.raises(RetrievalBackendError) as raised:
        retriever.check_store()
    assert str(raised.value) == UNREACHABLE_MESSAGE
    assert "sk-" not in str(raised.value) and "network down" not in str(raised.value)


def test_a_blank_store_id_is_refused(client: FakeOpenAI) -> None:
    with pytest.raises(ValueError):
        OpenAIRetriever(client, "  ")


def test_the_retriever_never_lists_stores_or_files(
    client: FakeOpenAI, retriever: OpenAIRetriever
) -> None:
    retriever.retrieve(QUESTION, PRODUCT, RELEASE)
    assert not any("list" in c[0] for c in client.calls)
