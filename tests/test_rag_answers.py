"""Tests for cited answers (R1). No test calls OpenAI: the model is replaced by a scripted drafter."""

import json
from pathlib import Path

import pytest

from assistant.answers import (
    MAX_ATTEMPTS,
    AnswerDraft,
    answer_question,
    check_draft,
)
from assistant.openai_retriever import DEFAULT_K, OpenAIRetriever
from contracts.releases import UnknownReleaseError
from data_pack.loaders import DocExcerpt, DocSection, load_docs
from tests.fake_search import offline_retriever, offline_search

PRODUCT = "Guidewire ClaimCenter"
CURRENT = "Kufri 2024.1"
OLDER = "Kufri 2023.2"
QUESTION = "how long does an access token last"
GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}
OLDER_DOC = DocExcerpt(
    doc_id="test_older_release",
    title="Older release notes",
    product=PRODUCT,
    release=OLDER,
    sections=[
        DocSection(
            heading="1. Tokens",
            text=f"{QUESTION}? In this older release an access token lasts 1800 seconds.",
        )
    ],
)


class ScriptedDrafter:
    """Returns the scripted drafts in order and records every call it receives."""

    def __init__(self, *drafts: AnswerDraft) -> None:
        self.drafts = list(drafts)
        self.calls: list[dict] = []

    def draft(self, question, release, sources, feedback=None) -> AnswerDraft:
        self.calls.append(
            {
                "question": question,
                "release": release,
                "sources": list(sources),
                "feedback": feedback,
            }
        )
        return self.drafts.pop(0)


def good(
    text: str = "A token lasts 3600 seconds [1].", cited: list[int] | None = None
) -> AnswerDraft:
    """A draft that passes the checks."""
    return AnswerDraft(
        answerable=True, answer=text, cited_sources=[1] if cited is None else cited
    )


@pytest.fixture(scope="module")
def store() -> tuple:
    """A fake OpenAI holding the trainer's documents plus a test-only older release: (client, store id)."""
    client, retriever = offline_search([*load_docs(), OLDER_DOC])
    return client, retriever._store_id


def search(store, k: int = DEFAULT_K) -> OpenAIRetriever:
    """The real retriever over the fake OpenAI."""
    return OpenAIRetriever(store[0], store[1], k=k)


def ask(drafter, store, question: str = QUESTION, release: str = CURRENT, **kwargs):
    """Answer a question for the example product, searching the fake OpenAI store."""
    k = kwargs.pop("k", DEFAULT_K)
    return answer_question(
        drafter, search(store, k), question, PRODUCT, release, **kwargs
    )


def test_a_good_answer_is_shown_with_citations_built_from_the_real_pieces(
    store,
) -> None:
    """The text is the model's, but every citation field comes from a retrieved piece."""
    drafter = ScriptedDrafter(good(cited=[1, 2]))
    answer = ask(drafter, store)
    hits = search(store).retrieve(QUESTION, PRODUCT, CURRENT).hits
    assert answer.status == "ok"
    assert answer.text == "A token lasts 3600 seconds [1]."
    assert answer.attempts == 1
    assert [c.number for c in answer.citations] == [1, 2]
    for citation, hit in zip(answer.citations, hits, strict=False):
        assert (
            citation.doc_id,
            citation.section,
            citation.release,
            citation.product,
        ) == (
            hit.citation["doc_id"],
            hit.citation["section"],
            hit.citation["release"],
            hit.citation["product"],
        )
        assert citation.text and citation.text in hit.text


def test_a_citation_number_picks_the_matching_retrieved_piece(store) -> None:
    """Citing [3] shows source 3, whatever else the model wrote."""
    hits = search(store).retrieve(QUESTION, PRODUCT, CURRENT).hits
    answer = ask(
        ScriptedDrafter(good("It is in the third source [3].", cited=[3])), store
    )
    assert [c.number for c in answer.citations] == [3]
    bodies = [hit.text.split(chr(10) * 2, 1)[1] for hit in hits]
    assert len(set(bodies)) == len(
        bodies
    )  # the pieces really are different from each other
    assert answer.citations[0].text == bodies[2]
    assert answer.citations[0].section == hits[2].citation["section"]


def test_duplicate_and_unordered_cited_numbers_become_one_sorted_list(store) -> None:
    """Citing [2, 1, 2] shows sources 1 and 2 once each, in order."""
    answer = ask(ScriptedDrafter(good("See [1] and [2].", cited=[2, 1, 2])), store)
    assert [c.number for c in answer.citations] == [1, 2]


def test_the_drafter_only_ever_sees_the_selected_releases_pieces(store) -> None:
    """The trap: the older release matches the question word for word but never reaches the model."""
    drafter = ScriptedDrafter(good())
    ask(drafter, store)
    sources = drafter.calls[0]["sources"]
    assert 4 <= len(sources) <= 20
    assert {hit.citation["release"] for hit in sources} == {CURRENT}
    assert not any("1800" in hit.text for hit in sources)
    assert drafter.calls[0]["release"] == CURRENT


def test_the_older_release_answers_from_its_own_piece_only(store) -> None:
    """Under the older release the drafter sees just that release's single piece."""
    drafter = ScriptedDrafter(good("A token lasts 1800 seconds [1]."))
    answer = ask(drafter, store, release=OLDER)
    assert [hit.citation["doc_id"] for hit in drafter.calls[0]["sources"]] == [
        "test_older_release"
    ]
    assert answer.citations[0].release == OLDER


def test_a_citation_that_was_not_retrieved_is_rejected_and_retried_with_feedback(
    store,
) -> None:
    """Citing source 9 when only 4 exist is caught, and the retry is told exactly why."""
    drafter = ScriptedDrafter(good("Wrong [9].", cited=[9]), good())
    answer = ask(drafter, store)
    assert answer.status == "ok"
    assert answer.attempts == 2
    assert drafter.calls[0]["feedback"] is None
    feedback = drafter.calls[1]["feedback"]
    count = len(drafter.calls[0]["sources"])
    assert "[9]" in feedback and f"1 to {count}" in feedback and "rejected" in feedback


def test_an_answer_with_no_citation_is_rejected(store) -> None:
    """An answer must cite at least one source."""
    drafter = ScriptedDrafter(good("Uncited.", cited=[]), good())
    assert ask(drafter, store).attempts == 2
    assert "does not cite" in drafter.calls[1]["feedback"]


def test_an_answerable_draft_with_an_empty_answer_is_rejected(store) -> None:
    """Saying it can answer but writing nothing is caught."""
    drafter = ScriptedDrafter(
        AnswerDraft(answerable=True, answer="  ", cited_sources=[1]), good()
    )
    ask(drafter, store)
    assert "empty" in drafter.calls[1]["feedback"]


@pytest.mark.parametrize("marker", ["[7]", "[2]"])
def test_a_marker_in_the_text_that_is_not_a_listed_source_is_rejected(
    store, marker: str
) -> None:
    """Every [n] in the text must be one of the sources the model listed."""
    drafter = ScriptedDrafter(good(f"Claim {marker}.", cited=[1]), good())
    ask(drafter, store)
    assert marker in drafter.calls[1]["feedback"]
    assert "cited_sources" in drafter.calls[1]["feedback"]


def test_two_failed_drafts_fail_closed_and_show_nothing_from_the_model(store) -> None:
    """After the retry also fails, no answer text, no citations: just a plain message."""
    drafter = ScriptedDrafter(
        good("Bad [9].", cited=[9]), good("Still bad [8].", cited=[8])
    )
    answer = ask(drafter, store)
    assert answer.status == "citation_check_failed"
    assert answer.citations == []
    assert "Bad" not in answer.text and "Still bad" not in answer.text
    assert answer.attempts == MAX_ATTEMPTS == 2
    assert len(drafter.calls) == 2


def test_the_number_of_attempts_can_be_changed(store) -> None:
    """With three attempts, a third good draft is accepted."""
    drafter = ScriptedDrafter(good("x [9].", [9]), good("y [9].", [9]), good())
    answer = ask(drafter, store, max_attempts=3)
    assert (answer.status, answer.attempts) == ("ok", 3)


def test_not_answerable_gives_a_plain_message_with_no_citations_and_no_retry(
    store,
) -> None:
    """If the sources do not contain the answer, the user is told so."""
    drafter = ScriptedDrafter(
        AnswerDraft(answerable=False, answer="", cited_sources=[])
    )
    answer = ask(drafter, store, "how do i delete a claim")
    assert answer.status == "not_in_documentation"
    assert CURRENT in answer.text and "isn't covered" in answer.text
    assert answer.citations == []
    assert len(drafter.calls) == 1


def test_not_answerable_ignores_anything_else_the_model_wrote(store) -> None:
    """Text or citations on a 'not answerable' draft are never shown."""
    draft = AnswerDraft(
        answerable=False, answer="Made-up answer [1]", cited_sources=[1]
    )
    answer = ask(ScriptedDrafter(draft), store)
    assert answer.status == "not_in_documentation"
    assert "Made-up" not in answer.text and answer.citations == []


def test_a_release_with_no_documents_never_calls_the_model(store) -> None:
    """No documents means a fixed message and no model call, so no cost."""
    drafter = ScriptedDrafter()
    answer = ask(drafter, store, release="Kufri 2023.1")
    assert answer.status == "no_documentation_for_release"
    assert "Kufri 2023.1" in answer.text
    assert answer.citations == [] and answer.attempts == 0
    assert drafter.calls == []


def test_an_unknown_release_or_blank_question_is_refused_before_the_model(
    store,
) -> None:
    """Bad input never reaches the model."""
    drafter = ScriptedDrafter()
    with pytest.raises(UnknownReleaseError):
        ask(drafter, store, release="Kufri 2099.9")
    with pytest.raises(ValueError, match="question"):
        ask(drafter, store, question="   ")
    assert drafter.calls == []


def test_the_question_and_release_are_passed_to_the_drafter(store) -> None:
    """The drafter gets the user's exact question and the resolved release."""
    drafter = ScriptedDrafter(good())
    ask(drafter, store, question="  how long does an access token last  ")
    assert drafter.calls[0]["question"] == "  how long does an access token last  "


@pytest.mark.parametrize(
    ("case_id", "status"),
    [("G04", "no_documentation_for_release"), ("G05", "no_documentation_for_release")],
)
def test_golden_cases_g04_and_g05_releases_without_documents(
    case_id: str, status: str, store
) -> None:
    """Golden cases G04 and G05 against the real index: a fixed answer and no model call."""
    case = GOLDEN[case_id]
    drafter = ScriptedDrafter()
    answer = answer_question(
        drafter,
        offline_retriever(),
        case["input"]["question"],
        PRODUCT,
        case["release"],
    )
    assert answer.status == status == case["expect"]["answer"]
    assert answer.citations == [] == case["expect"]["cites"]
    assert drafter.calls == []


def test_golden_case_g06_a_question_the_docs_do_not_cover(store) -> None:
    """Golden case G06: when the sources do not answer it, nothing is invented and nothing is cited."""
    case = GOLDEN["G06"]
    drafter = ScriptedDrafter(
        AnswerDraft(answerable=False, answer="", cited_sources=[])
    )
    answer = ask(drafter, store, case["input"]["question"], case["release"])
    assert case["expect"] == {"answer": "not_in_documentation", "cites": []}
    assert answer.status == "not_in_documentation" and answer.citations == []


@pytest.mark.parametrize(
    ("draft", "count", "expected"),
    [
        (AnswerDraft(answerable=False, answer="", cited_sources=[]), 4, []),
        (good("Fine [1][2].", [1, 2]), 4, []),
        (good("Fine [4].", [4]), 4, []),
        (good("Bad [5].", [5]), 4, ["1 to 4"]),
        (good("Bad [0].", [0]), 4, ["[0]"]),
        (good("No marker.", [1]), 1, []),
        (good("Marker [2].", [1]), 2, ["markers [2]"]),
        (good("x", [1]), 0, ["1 to 0"]),
    ],
)
def test_check_draft_reports_each_problem_in_plain_english(
    draft, count, expected
) -> None:
    """The rule checks on their own: what passes and what is reported."""
    problems = " ".join(check_draft(draft, count))
    assert bool(problems) == bool(expected)
    assert all(fragment in problems for fragment in expected)


def test_the_prompt_asks_for_a_sentence_then_bold_bullets_with_markers_at_the_end_of_each_line() -> (
    None
):
    """The page shows the answer as a list, so the model is asked to write one (known issue: a dense paragraph)."""
    from assistant.answers import SYSTEM_PROMPT

    for needle in (
        "one direct sentence",
        "one bullet per item on its own line starting with '- '",
        "key term in **bold**",
        "whenever the answer names two or more items",
        "never run a list together in one sentence",
        "at the end of the bullet or sentence it supports",
        "never grouped together at the end",
        "Never cite a number that is not listed",
    ):
        assert needle in SYSTEM_PROMPT, needle
