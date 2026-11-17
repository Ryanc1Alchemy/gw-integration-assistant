"""Tests for release-scoped search: only the selected product and release can ever be returned (R1)."""

import json
from pathlib import Path

import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from assistant.rag import build_index, split_docs
from assistant.retrieval import (
    DEFAULT_K,
    MAX_HITS,
    CrossReleaseError,
    indexed_products,
    indexed_releases,
    retrieve,
)
from contracts.releases import UnknownReleaseError
from data_pack.loaders import DocExcerpt, DocSection, load_docs
from tests.fake_embeddings import FakeEmbeddings

PRODUCT = "Guidewire ClaimCenter"
CURRENT = "Kufri 2024.1"
OLDER = "Kufri 2023.2"
DOCS = load_docs()
QUESTION = "how long does an access token last"
GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}

# Test-only documents. The older-release one repeats the question word for word, so without a
# filter it would be the best match for QUESTION. They are never shipped as project data.
OLDER_RELEASE_DOC = DocExcerpt(
    doc_id="test_older_release",
    title="Older release notes",
    product=PRODUCT,
    release=OLDER,
    sections=[
        DocSection(
            heading="1. Tokens",
            text=(
                f"{QUESTION}? {QUESTION}? In this older release an access token lasts 1800 seconds."
            ),
        )
    ],
)
OTHER_PRODUCT_DOC = DocExcerpt(
    doc_id="test_other_product",
    title="Another product",
    product="Guidewire PolicyCenter",
    release=CURRENT,
    sections=[
        DocSection(
            heading="1. Tokens",
            text=f"{QUESTION}? In PolicyCenter a token lasts 900 seconds.",
        )
    ],
)
QUESTIONS = [
    QUESTION,
    "which activity types are allowed",
    "can I create an activity on a closed claim",
    "what does the X-GW-Release header do",
    "what is required to reopen a closed claim",
    "how many requests per minute are allowed",
    "what is the maximum length of the subject",
    "what happens when a token expires",
    "an older release",
    "tokens in PolicyCenter",
]


@pytest.fixture(scope="module")
def store() -> InMemoryVectorStore:
    """An index holding the trainer's documents plus the two test-only documents."""
    pieces = split_docs([*DOCS, OLDER_RELEASE_DOC, OTHER_PRODUCT_DOC])
    return build_index(FakeEmbeddings(), pieces)


@pytest.fixture(scope="module")
def trainer_only_store() -> InMemoryVectorStore:
    """An index with only the trainer's own documents, as the real application has."""
    return build_index(FakeEmbeddings())


def doc_ids(result) -> list[str]:
    """The document IDs of a result's hits, best first."""
    return [hit.doc_id for hit in result.hits]


def test_without_the_filter_the_wrong_releases_piece_would_rank_first(store) -> None:
    """The set-up is meaningful: an unfiltered search puts the older release's piece on top."""
    assert (
        store.similarity_search(QUESTION, k=1)[0].metadata["doc_id"]
        == "test_older_release"
    )


def test_the_filter_is_applied_before_ranking_so_the_selected_release_still_fills_its_results(
    store,
) -> None:
    """Even though another release ranks first overall, the full set of results is from the selected one."""
    result = retrieve(store, QUESTION, PRODUCT, CURRENT)
    assert result.status == "ok"
    assert DEFAULT_K == 4 and DEFAULT_K <= len(result.hits) <= MAX_HITS
    assert all(i.startswith("doc") for i in doc_ids(result))
    assert "test_older_release" not in doc_ids(result)
    assert "test_other_product" not in doc_ids(result)


def test_the_older_release_returns_only_its_own_piece(store) -> None:
    """Asking for the older release finds just its one piece, fewer than k, and nothing else."""
    result = retrieve(store, QUESTION, PRODUCT, OLDER)
    assert result.status == "ok"
    assert doc_ids(result) == ["test_older_release"]
    assert "1800" in result.hits[0].text


@pytest.mark.parametrize(
    ("product", "release"),
    [(PRODUCT, CURRENT), (PRODUCT, OLDER), ("Guidewire PolicyCenter", CURRENT)],
)
@pytest.mark.parametrize("question", QUESTIONS)
def test_every_hit_always_belongs_to_the_selected_product_and_release(
    store, product: str, release: str, question: str
) -> None:
    """The core property of R1, checked for every combination and many questions."""
    result = retrieve(store, question, product, release, k=50)
    assert result.status == "ok"
    assert result.hits
    for hit in result.hits:
        assert hit.product == product
        assert hit.release == release


def test_a_different_product_with_the_same_release_is_excluded(store) -> None:
    """The product filter works as well as the release filter."""
    claimcenter = retrieve(store, QUESTION, PRODUCT, CURRENT, k=50)
    assert "test_other_product" not in doc_ids(claimcenter)
    policy = retrieve(store, QUESTION, "Guidewire PolicyCenter", CURRENT)
    assert doc_ids(policy) == ["test_other_product"]


def test_the_number_of_results_follows_k(store) -> None:
    """The default is 4, a smaller k gives fewer, and a large k gives every piece of that release."""
    assert len(retrieve(store, QUESTION, PRODUCT, CURRENT, k=2).hits) == 2
    everything = retrieve(store, QUESTION, PRODUCT, CURRENT, k=500)
    in_release = [p for p in split_docs(DOCS) if p.metadata["release"] == CURRENT]
    assert len(everything.hits) == len(in_release)


def test_results_are_ordered_best_first_with_a_similarity_score(store) -> None:
    """Scores are numbers between -1 and 1, in descending order."""
    scores = [
        hit.score for hit in retrieve(store, QUESTION, PRODUCT, CURRENT, k=20).hits
    ]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(score, float) and -1.0 <= score <= 1.0 for score in scores)


def test_each_hit_carries_everything_needed_to_cite_it(store) -> None:
    """Product, release, document, title and section are available for the citation step."""
    for hit in retrieve(store, QUESTION, PRODUCT, CURRENT).hits:
        citation = hit.citation
        assert set(citation) == {"product", "release", "doc_id", "title", "section"}
        stored = {e["text"]: e["metadata"] for e in store.store.values()}
        assert citation == {key: stored[hit.text][key] for key in citation}
        assert citation["release"] == CURRENT


@pytest.mark.parametrize(
    ("product", "release"),
    [
        (PRODUCT, "Kufri 2023.1"),
        ("Guidewire BillingCenter", CURRENT),
        (PRODUCT, "Kufri 2023.1"),
    ],
)
def test_a_release_or_product_with_no_documents_says_so_and_returns_nothing(
    store, product: str, release: str
) -> None:
    """No indexed documents means a fixed status and no hits, and no search is made."""
    result = retrieve(store, QUESTION, product, release)
    assert result.status == "no_documentation_for_release"
    assert result.hits == []
    assert (result.product, result.release) == (product, release)


@pytest.mark.parametrize("case_id", ["G04", "G05"])
def test_the_golden_cases_for_releases_without_documents(
    trainer_only_store, case_id: str
) -> None:
    """Golden cases G04 and G05: releases 2023.2 and 2023.1 have no documents in the real index."""
    case = GOLDEN[case_id]
    result = retrieve(
        trainer_only_store, case["input"]["question"], PRODUCT, case["release"]
    )
    assert result.status == "no_documentation_for_release"
    assert case["expect"] == {"answer": "no_documentation_for_release", "cites": []}
    assert result.hits == []


def test_the_real_index_returns_only_the_current_release_for_a_golden_question(
    trainer_only_store,
) -> None:
    """Golden case G01's question, against the real index: four hits, all from Kufri 2024.1."""
    case = GOLDEN["G01"]
    result = retrieve(
        trainer_only_store, case["input"]["question"], PRODUCT, case["release"]
    )
    assert result.status == "ok"
    assert DEFAULT_K <= len(result.hits) <= MAX_HITS
    assert {hit.citation["release"] for hit in result.hits} == {CURRENT}


@pytest.mark.parametrize("release", ["Kufri 2099.9", "kufri 2024.1", "2024.1", ""])
def test_an_unknown_release_is_refused_with_the_list_of_supported_ones(
    store, release: str
) -> None:
    """A release the trainer does not list is an error, not an empty result."""
    with pytest.raises(UnknownReleaseError) as raised:
        retrieve(store, QUESTION, PRODUCT, release)
    assert "Kufri 2024.1, Kufri 2023.2, Kufri 2023.1" in str(raised.value)


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_an_empty_question_is_refused(store, question: str) -> None:
    """There is nothing to search for."""
    with pytest.raises(ValueError, match="question"):
        retrieve(store, question, PRODUCT, CURRENT)


@pytest.mark.parametrize("k", [0, -1])
def test_a_k_below_one_is_refused(store, k: int) -> None:
    """At least one result must be asked for."""
    with pytest.raises(ValueError, match="k must be"):
        retrieve(store, QUESTION, PRODUCT, CURRENT, k=k)


class IgnoresTheFilter(InMemoryVectorStore):
    """A deliberately broken store that drops the filter, to prove the final guard works."""

    def similarity_search_with_score(self, query: str, k: int = 4, **kwargs):
        return super().similarity_search_with_score(query, k=k)


def test_the_guard_refuses_to_answer_if_the_store_ever_returns_another_releases_piece() -> (
    None
):
    """If the filter failed, the result is an error, never a mixed answer."""
    broken = IgnoresTheFilter(embedding=FakeEmbeddings())
    broken.add_documents(split_docs([*DOCS, OLDER_RELEASE_DOC]))
    with pytest.raises(CrossReleaseError) as raised:
        retrieve(broken, QUESTION, PRODUCT, CURRENT)
    assert "no answer is given" in str(raised.value)


def test_the_index_reports_which_products_and_releases_have_documents(
    store, trainer_only_store
) -> None:
    """The picker can show only what really has documents."""
    assert indexed_products(store) == [PRODUCT, "Guidewire PolicyCenter"]
    assert indexed_releases(store) == [OLDER, CURRENT]
    assert indexed_releases(store, PRODUCT) == [OLDER, CURRENT]
    assert indexed_releases(store, "Guidewire PolicyCenter") == [CURRENT]
    assert indexed_products(trainer_only_store) == [PRODUCT]
    assert indexed_releases(trainer_only_store) == [CURRENT]


def test_searching_does_not_change_the_index(store) -> None:
    """Retrieval is read-only."""
    before = len(store.store)
    retrieve(store, QUESTION, PRODUCT, CURRENT)
    retrieve(store, QUESTION, PRODUCT, OLDER)
    assert len(store.store) == before
