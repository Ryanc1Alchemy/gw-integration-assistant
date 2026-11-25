"""Smoke tests for the Streamlit page, using Streamlit's own AppTest.

The page runs for real, but the agent behind it is the real graph with a scripted model, a fake checker
and a fake creator, so nothing touches OpenAI, the MCP server or the mock API. A separate test in
test_mcp_creator.py covers the real tools end to end.
"""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from assistant.activity_checker import Issue, ValidationReport
from assistant.activity_creator import UNCERTAIN_MESSAGE, CreationResult
from assistant.graph import build_graph
from assistant.openai_retriever import OpenAIRetriever
from tests.fake_search import offline_retriever
from tests.test_activity_draft import REQUEST, VALID, create_label, make_draft
from tests.test_agent_doc_qa import QUESTION, draft
from tests.test_agent_routing import FakeChatModel, FakeChecker, FakeCreator, label
from tests.test_claim_summary import CLAIM, GOOD, FakeClaimSource, narrative
from ui import runtime
from ui.presenter import DRAFT_JSON_CAPTION, GENERIC_ERROR, RETURNED_CAPTION

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
PRODUCT = "Guidewire ClaimCenter"
RELEASE = "Kufri 2024.1"
TODAY = date(2026, 11, 16)
SECRET = "page-test-secret-123456"


@pytest.fixture(scope="module")
def runner() -> runtime.LoopRunner:
    return runtime.LoopRunner()


@pytest.fixture(scope="module")
def retriever() -> OpenAIRetriever:
    return offline_retriever()


@pytest.fixture
def launch(monkeypatch, runner, retriever):
    """Start the page with a scripted agent. Returns (app, services, model, creator)."""

    def start(
        *scripted: Any,
        reports: tuple[ValidationReport, ...] = (VALID,),
        creator: FakeCreator | None = None,
        indexed: dict[str, list[str]] | None = None,
    ):
        model = FakeChatModel(*scripted)
        creator = creator or FakeCreator()
        graph = build_graph(
            model,
            retriever,
            FakeClaimSource(),
            FakeChecker(*reports),
            creator,
            today=lambda: TODAY,
        )
        services = runtime.Services(
            graph, creator, runner, indexed or {PRODUCT: [RELEASE]}
        )
        st.cache_resource.clear()
        monkeypatch.setattr(runtime, "build_services", lambda: services)
        app = AppTest.from_file(APP, default_timeout=30).run()
        assert not app.exception
        return app, services, model, creator

    return start


# ---- reading the page -------------------------------------------------------------------------


def page_text(app: AppTest) -> str:
    """Every piece of text the page shows, as one string."""
    parts: list[str] = []
    for group in (
        app.markdown,
        app.caption,
        app.text,
        app.error,
        app.warning,
        app.info,
        app.success,
    ):
        parts += [str(element.value) for element in group]
    return "\n".join(parts)


def tables(app: AppTest) -> list[dict[str, str]]:
    """Every Field | Value table on the page, as a dictionary of label to value."""
    found = []
    for element in app.markdown:
        text = str(element.value)
        if not text.startswith("| Field | Value |"):
            continue
        rows: dict[str, str] = {}
        for row in text.split("\n")[2:]:
            cells = re.split(r"(?<!\\)\|", row.strip()[1:-1])
            label, value = (re.sub(r"\\(.)", r"\1", c.strip()) for c in cells)
            label = label.replace(" ", " ")
            rows[label] = value
        found.append(rows)
    return found


def buttons(app: AppTest, text: str) -> list[Any]:
    return [b for b in app.button if b.label == text]


def say(app: AppTest, text: str) -> AppTest:
    return app.chat_input[0].set_value(text).run()


# ---- the page loads ---------------------------------------------------------------------------


def test_the_page_loads_with_a_release_badge_and_an_intro(launch) -> None:
    app, *_ = launch()
    assert [s.value for s in app.sidebar.selectbox] == [PRODUCT, RELEASE]
    assert any("current" in s.value for s in app.sidebar.success)
    assert any("indexed" in c.value for c in app.sidebar.caption)
    assert any("Nothing is created until you click" in i.value for i in app.info)
    assert len(app.chat_message) == 0


def test_the_sidebar_offers_the_demo_examples_and_a_reset(launch) -> None:
    app, *_ = launch()
    labels = [b.label for b in app.sidebar.button]
    assert labels == [
        "Reset conversation",
        "Required fields",
        "Summarise a claim",
        "Draft a follow-up",
        "Try a closed claim",
    ]


def test_the_page_says_what_is_missing_when_it_cannot_start(monkeypatch) -> None:
    def fail() -> runtime.Services:
        raise runtime.SetupError("Fill in APPROVAL_SECRET in the .env file.")

    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", fail)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert any("can't start yet" in e.value for e in app.error)
    assert "Fill in APPROVAL_SECRET" in page_text(app)
    assert len(app.chat_input) == 0
    assert buttons(app, "Check again")


def test_an_unexpected_start_up_failure_is_a_plain_message(monkeypatch) -> None:
    def fail() -> runtime.Services:
        raise RuntimeError("secret-looking detail sk-abc123")

    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", fail)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert GENERIC_ERROR in page_text(app) and "sk-abc123" not in page_text(app)


# ---- documentation answers --------------------------------------------------------------------


def test_a_cited_answer_shows_its_text_and_merged_sources(launch) -> None:
    app, *_ = launch(label("doc_question"), draft())
    say(app, QUESTION)
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    text = page_text(app)
    assert QUESTION in text and "A token lasts 3600 seconds" in text
    assert "Sources" in text and "\u00b9" in text and "[1]" not in text
    assert len(app.expander) == 1  # the quoted text is one click away


def test_quoted_documentation_tables_are_drawn_as_real_tables(launch) -> None:
    app, *_ = launch(
        label("doc_question"),
        draft("Fields are listed [1][2][3][4].", cited=[1, 2, 3, 4]),
    )
    say(app, "which fields are required to create an activity")
    quoted = [str(m.value) for m in app.markdown if "| --- |" in str(m.value)]
    pipes_as_text = [str(t.value) for t in app.text if "|---" in str(t.value)]
    assert quoted, "no quoted table was drawn as a table"
    assert all(q.startswith("| ") for q in quoted)
    assert pipes_as_text == [] and not app.code


def test_a_release_without_documentation_is_a_yellow_warning_not_a_red_error(
    launch,
) -> None:
    from contracts.release_messages import no_documentation_message

    app, *_ = launch(label("doc_question"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, QUESTION)
    assert not app.exception
    message = no_documentation_message("Kufri 2023.1")
    assert [
        str(w.value) for w in app.warning if "no documentation" in str(w.value)
    ] == [message]
    assert not app.error  # expected, safe behaviour is not an error
    assert "Sources" not in page_text(app)


def test_the_no_documentation_message_names_only_the_selected_release_twice(
    launch,
) -> None:
    app, *_ = launch(label("doc_question"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.2").run()
    say(app, QUESTION)
    shown = next(
        str(w.value) for w in app.warning if "no documentation" in str(w.value)
    )
    assert shown.count("Kufri 2023.2") == 2
    assert "Kufri 2024.1" not in shown and "Kufri 2023.1" not in shown
    assert "introduc" not in shown.lower()


def test_a_question_the_documentation_does_not_cover_is_also_a_yellow_warning(
    launch,
) -> None:
    app, *_ = launch(
        label("doc_question"),
        draft("unused", cited=[]).model_copy(update={"answerable": False}),
    )
    say(app, "How do I delete a claim?")
    assert [str(w.value) for w in app.warning if "covered" in str(w.value)] == [
        "This isn't covered in the Kufri 2024.1 documentation."
    ]
    assert not app.error


def test_a_normal_cited_answer_is_neither_a_warning_nor_an_error(launch) -> None:
    app, *_ = launch(label("doc_question"), draft())
    say(app, QUESTION)
    assert not app.error and not app.warning
    assert "A token lasts 3600 seconds" in page_text(app)


def test_an_answer_that_is_not_covered_shows_no_sources(launch) -> None:
    app, *_ = launch(
        label("doc_question"),
        draft("unused", cited=[]).model_copy(update={"answerable": False}),
    )
    say(app, "How do I delete a claim?")
    assert "isn't covered" in page_text(app) and "Sources" not in page_text(app)


# ---- claims -----------------------------------------------------------------------------------


def test_a_claim_shows_facts_in_a_table_then_the_checked_wording(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    say(app, "Summarise claim CLM-2024-001")
    assert not app.exception
    facts = tables(app)[0]
    assert facts["Assigned to"] == "adj_jones" and facts["Insured"] == "Maria Ionescu"
    assert facts["Total incurred loss"] == "4,200.00 EUR"
    text = page_text(app)
    assert "In short (AI summary)" in text and GOOD in text
    assert "Written by the AI" not in text  # the owner does not want this line shown


def test_a_claim_without_ai_wording_shows_a_sentence_written_from_the_facts(
    launch,
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"))  # the model has no answer
    say(app, "Summarise claim CLM-2024-001")
    assert not app.exception and len(tables(app)) == 1
    markdown = [str(m.value) for m in app.markdown]
    assert "**In short (written from the claim facts)**" in markdown
    assert "**In short (AI summary)**" not in markdown
    assert any(
        "Open Auto claim CLM-2024-001 for Maria Ionescu, assigned to adj_jones."
        in m.replace("\\", "")  # the page escapes the underscore
        for m in markdown
    )
    assert not app.info and "No AI" not in page_text(app)  # no "no AI" message any more


def test_an_unknown_claim_is_a_plain_warning_with_no_table(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-999"))
    say(app, "Summarise claim CLM-2024-999")
    assert len(tables(app)) == 0
    assert any("No claim with ID" in w.value for w in app.warning)


# ---- drafting and approving -------------------------------------------------------------------


def test_a_draft_shows_the_card_the_checks_the_reference_and_two_buttons(
    launch,
) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    assert not app.exception
    rows = tables(app)[0]
    assert rows["Claim"] == "CLM-2024-001" and rows["Due date"] == "Fri 20/11/2026"
    assert any("All checks passed" in s.value for s in app.success)
    # the key is a technical detail: inside a collapsed expander, not loose on the card
    assert [e.label for e in app.expander] == ["Technical details"]
    assert "Idempotency-Key:" in page_text(app)
    assert "Reference (Idempotency-Key)" not in page_text(app)
    assert len(buttons(app, "Approve")) == 1 and len(buttons(app, "Reject")) == 1
    assert creator.calls == []


def test_approving_creates_once_and_shows_the_created_activity(launch) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert not app.exception
    assert len(creator.calls) == 1
    assert any("Created activity ACT-TEST-0001" in s.value for s in app.success)
    assert len(buttons(app, "Approve")) == 0 and len(buttons(app, "Reject")) == 0
    assert "This draft has been answered" in page_text(app)
    assert len(buttons(app, "Approve again")) == 1


def test_approve_again_shows_the_plain_duplicate_message_and_stays_available(
    launch,
) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    duplicate = CreationResult(
        "duplicate", message=DUPLICATE_MESSAGE
    )  # the API's real wording
    creator = FakeCreator(
        CreationResult("created", {"activityId": "ACT-1", "claimId": "CLM-2024-001"}),
        duplicate,
        duplicate,
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    assert any("Nothing new was created" in i.value for i in app.info)
    assert (
        page_text(app).count("no second activity was made") == 1
    )  # said once, not twice
    assert "This activity has already been created." in page_text(app)
    assert len(buttons(app, "Approve again")) == 1  # still there for another try
    buttons(app, "Approve again")[0].click().run()
    assert len(creator.calls) == 3
    assert creator.calls[0] == creator.calls[1] == creator.calls[2]  # one reference


def test_clicking_approve_again_many_times_shows_the_refusal_once_but_sends_every_time(
    launch,
) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    duplicate = CreationResult("duplicate", message=DUPLICATE_MESSAGE)
    creator = FakeCreator(
        CreationResult("created", {"activityId": "ACT-1", "claimId": "CLM-2024-001"}),
        duplicate,
        duplicate,
        duplicate,
        duplicate,
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    for _ in range(4):
        buttons(app, "Approve again")[0].click().run()
        assert not app.exception
    assert page_text(app).count("Nothing new was created") == 1  # one box, not four
    assert len(creator.calls) == 5  # one create, then every click reached the API
    assert (
        len({str(call) for call in creator.calls}) == 1
    )  # always the same approved draft and key
    assert len(buttons(app, "Approve again")) == 1  # the button is still there


def test_a_different_answer_to_approve_again_is_still_shown(launch) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    duplicate = CreationResult("duplicate", message=DUPLICATE_MESSAGE)
    creator = FakeCreator(
        CreationResult("created", {"activityId": "ACT-1", "claimId": "CLM-2024-001"}),
        duplicate,
        duplicate,
        CreationResult("failed", message="The API did not answer."),
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    shown = len(app.chat_message)
    buttons(app, "Approve again")[0].click().run()
    assert len(app.chat_message) == shown  # same refusal: no new box
    buttons(app, "Approve again")[0].click().run()
    assert len(app.chat_message) == shown + 1  # a different answer is added


def test_a_new_draft_after_a_refusal_gets_its_own_boxes(launch) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    duplicate = CreationResult("duplicate", message=DUPLICATE_MESSAGE)
    creator = FakeCreator(  # two activities, each refused when repeated
        CreationResult("created", {"activityId": "ACT-1", "claimId": "CLM-2024-001"}),
        duplicate,
        CreationResult("created", {"activityId": "ACT-2", "claimId": "CLM-2024-001"}),
        duplicate,
    )
    app, *_ = launch(
        create_label(),
        make_draft(),
        create_label(),
        make_draft(),
        reports=(VALID, VALID),
        creator=creator,
    )
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    say(app, REQUEST)  # a new request starts a new draft
    assert len(buttons(app, "Approve")) == 1 and len(buttons(app, "Reject")) == 1
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    assert not app.exception
    assert page_text(app).count("Nothing new was created") == 2  # one for each activity


# ---- approving again after a create that was not confirmed (G-52) -----------------------------------

CREATED_ACT = {"activityId": "ACT-1", "claimId": "CLM-2024-001"}
NOT_CONFIRMED = CreationResult("failed", message=UNCERTAIN_MESSAGE)


def test_after_an_unconfirmed_create_the_page_offers_approve_again(launch) -> None:
    app, _, _, creator = launch(
        create_label(),
        make_draft(),
        creator=FakeCreator(NOT_CONFIRMED, CreationResult("created", CREATED_ACT)),
    )
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert "The activity was not confirmed" in page_text(app)
    assert "Approving again is safe" in page_text(app)
    assert len(buttons(app, "Approve again")) == 1
    buttons(app, "Approve again")[0].click().run()
    assert not app.exception
    assert (
        len(creator.calls) == 2 and creator.calls[0] == creator.calls[1]
    )  # the same reference
    assert any("Created activity ACT-1" in s.value for s in app.success)
    assert len(buttons(app, "Approve again")) == 1  # now on the created card


def test_a_retry_that_finds_the_first_try_did_work_creates_nothing_new(launch) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    creator = FakeCreator(
        NOT_CONFIRMED,  # the answer was lost, but the activity really was made
        CreationResult("duplicate", message=DUPLICATE_MESSAGE),
    )
    app, _, _, creator = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    assert any("Nothing new was created" in i.value for i in app.info)
    assert not any("Created activity" in s.value for s in app.success)
    assert creator.calls[0] == creator.calls[1]


def test_every_unconfirmed_retry_is_shown_so_the_click_visibly_did_something(
    launch,
) -> None:
    app, _, _, creator = launch(
        create_label(),
        make_draft(),
        creator=FakeCreator(NOT_CONFIRMED, NOT_CONFIRMED, NOT_CONFIRMED),
    )
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    assert page_text(app).count("The activity was not confirmed") == 3
    assert len(creator.calls) == 3 and len(buttons(app, "Approve again")) == 1


def test_a_refused_create_has_no_approve_again_button(launch) -> None:
    refused = CreationResult(
        "refused", message="The draft is not valid, so nothing was created."
    )
    app, *_ = launch(create_label(), make_draft(), creator=FakeCreator(refused))
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert "Nothing has been created" in page_text(app)
    assert len(buttons(app, "Approve again")) == 0


def test_a_newer_message_takes_the_approve_again_button_away(launch) -> None:
    app, _, _, creator = launch(
        create_label(),
        make_draft(),
        create_label(),
        make_draft(),
        reports=(VALID, VALID),
        creator=FakeCreator(NOT_CONFIRMED),
    )
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert len(buttons(app, "Approve again")) == 1
    say(app, REQUEST)  # a new request starts a new draft
    assert len(buttons(app, "Approve again")) == 0
    assert len(buttons(app, "Approve")) == 1
    assert len(creator.calls) == 1


def test_rejecting_writes_nothing_and_says_so(launch) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    buttons(app, "Reject")[0].click().run()
    assert creator.calls == []
    assert any("Rejected. Nothing has been created." in i.value for i in app.info)
    assert len(buttons(app, "Approve")) == 0 and len(buttons(app, "Approve again")) == 0


def test_a_new_message_replaces_a_waiting_draft_so_it_cannot_be_approved(
    launch,
) -> None:
    app, _, _, creator = launch(
        create_label(),
        make_draft(),
        create_label(),
        make_draft(subject="A different subject"),
        reports=(VALID, VALID),
    )
    say(app, REQUEST)
    say(app, "Actually, a different subject please")
    assert len(buttons(app, "Approve")) == 1  # only the new card
    assert "replaced by your newer message" in page_text(app)
    buttons(app, "Approve")[0].click().run()
    assert [call[2]["subject"] for call in creator.calls] == ["A different subject"]


def test_a_closed_claim_shows_the_reason_and_no_buttons(launch) -> None:
    closed = Issue("claimId", "CLAIM_CLOSED", "Claim CLM-2024-002 is Closed.")
    app, _, _, creator = launch(
        create_label("CLM-2024-002"),
        make_draft(claimId="CLM-2024-002", subject="Request the settlement letter"),
        reports=(ValidationReport("checked", False, (closed,)),),
    )
    say(app, "Create a follow-up on CLM-2024-002 to request the settlement letter")
    assert any("CLM-2024-002 is Closed" in e.value for e in app.error)
    assert len(buttons(app, "Approve")) == 0 and creator.calls == []


def test_the_closed_claim_card_gives_the_facts_and_does_not_offer_to_reopen(
    launch,
) -> None:
    """G-47: the page shows what is true; the assistant cannot reopen a claim."""
    from contracts.activity import claim_status_issue

    real = claim_status_issue("CLM-2024-002", "Closed")
    assert real is not None
    closed = Issue(real.field, real.code, real.message)
    app, *_ = launch(
        create_label("CLM-2024-002"),
        make_draft(claimId="CLM-2024-002", subject="Request the settlement letter"),
        reports=(ValidationReport("checked", False, (closed,)),),
    )
    say(app, "Create a follow-up on CLM-2024-002 to request the settlement letter")
    shown = " ".join(e.value for e in app.error)
    assert "Claim CLM-2024-002 is Closed, so no new activities can be added." in shown
    assert "Activities need an Open or Reopened claim." in shown
    assert (
        "eopen the claim first" not in shown and "then create the activity" not in shown
    )
    assert len(buttons(app, "Approve")) == 0


def test_a_check_that_cannot_run_is_a_warning_with_no_approve_button(launch) -> None:
    down = ValidationReport("unavailable", message="The service is busy.")
    app, *_ = launch(create_label(), make_draft(), reports=(down,))
    say(app, REQUEST)
    assert any("not treating it as valid" in w.value for w in app.warning)
    assert len(buttons(app, "Approve")) == 0


def test_corrections_and_a_missing_date_appear_under_please_check(launch) -> None:
    app, *_ = launch(create_label(), make_draft())
    say(app, "Add a follow-up to CLM-2024-001 to chase the police report")
    assert any(
        "Please check" in i.value and "didn't give a due date" in i.value
        for i in app.info
    )


def test_a_refused_creation_is_an_error_and_the_card_is_finished(launch) -> None:
    creator = FakeCreator(CreationResult("refused", message="The claim is Closed."))
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert any("Nothing has been created." in e.value for e in app.error)
    assert len(buttons(app, "Approve again")) == 0


# ---- the release and the conversation ---------------------------------------------------------


def test_changing_the_release_starts_a_new_conversation_and_updates_the_badge(
    launch,
) -> None:
    app, *_ = launch(label("doc_question"), draft())
    say(app, QUESTION)
    assert len(app.chat_message) == 2
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    assert not app.exception
    assert len(app.chat_message) == 0
    assert any("deprecated" in w.value for w in app.sidebar.warning)
    assert any("No documentation is indexed" in c.value for c in app.sidebar.caption)


def captions(app: AppTest) -> list[str]:
    """The orange one-line lists of fields the release lacks, without the colour markup."""
    return [
        str(m.value).removeprefix(":orange[**").removesuffix("**]")
        for m in app.markdown
        if str(m.value).startswith(":orange[**This release doesn't include")
    ]


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        ("Kufri 2024.1", []),
        (
            "Kufri 2023.2",
            [
                "This release doesn't include this claim field, so it isn't shown: Reopen reason"
            ],
        ),
        (
            "Kufri 2023.1",
            [
                "This release doesn't include these claim fields, so they aren't shown: "
                "Total incurred loss, Reopen reason"
            ],
        ),
    ],
)
def test_the_claim_card_names_the_fields_its_release_does_not_have(
    launch, release: str, expected: list[str]
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    app.sidebar.selectbox(key="release").select(release).run()
    say(app, "Summarise claim CLM-2024-001")
    assert not app.exception
    assert captions(app) == expected


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        ("Kufri 2024.1", []),
        ("Kufri 2023.2", []),
        (
            "Kufri 2023.1",
            [
                "This release doesn't include this activity field, so it isn't used: Priority"
            ],
        ),
    ],
)
def test_the_created_card_names_the_fields_its_release_does_not_have(
    launch, release: str, expected: list[str]
) -> None:
    app, *_ = launch(create_label(), make_draft())
    app.sidebar.selectbox(key="release").select(release).run()
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert not app.exception
    assert captions(app) == expected


def infos(app: AppTest) -> list[str]:
    """The yellow "not available" sentences (warning boxes: expected, safe behaviour, not errors)."""
    return [str(w.value) for w in app.warning]


def test_asking_for_a_field_the_release_lacks_shows_the_plain_sentence_in_the_claim_card(
    launch,
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, "What is the reopen reason of CLM-2024-001?")
    assert not app.exception
    assert any(
        "reopen reason" in text and "Kufri 2023.1" in text for text in infos(app)
    )
    assert not app.error  # expected, safe behaviour: a yellow warning, not a red error
    assert "Reopen reason" not in {k for rows in tables(app) for k in rows}


def test_no_sentence_is_shown_on_the_latest_release_or_for_an_ordinary_summary(
    launch,
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    say(app, "What is the reopen reason of CLM-2024-001?")
    assert not any("isn't available" in text for text in infos(app))
    app2, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    app2.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app2, "Summarise claim CLM-2024-001")
    assert not any("isn't available" in text for text in infos(app2))


def test_a_draft_that_asks_for_priority_on_2023_1_shows_the_sentence_and_no_priority(
    launch,
) -> None:
    app, _, _, creator = launch(create_label(), make_draft(priority="high"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, REQUEST + ", high priority")
    assert not app.exception
    assert any("Priority" in text and "Kufri 2023.1" in text for text in infos(app))
    assert not app.error  # a yellow warning, not a red error
    assert "Priority" not in tables(app)[0]
    assert not app.warning or not any("PRIORITY" in str(w.value) for w in app.warning)
    buttons(app, "Approve")[0].click().run()
    assert "priority" not in creator.calls[0][2]


def test_a_draft_on_2023_2_keeps_the_priority_and_shows_no_sentence(launch) -> None:
    app, _, _, creator = launch(create_label(), make_draft(priority="high"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.2").run()
    say(app, REQUEST + ", high priority")
    assert tables(app)[0]["Priority"] == "high"
    assert not any("isn't available" in text for text in infos(app))
    buttons(app, "Approve")[0].click().run()
    assert creator.calls[0][2]["priority"] == "high"


def test_reset_clears_the_conversation_and_any_waiting_draft(launch) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    assert len(buttons(app, "Approve")) == 1
    buttons(app, "Reset conversation")[0].click().run()
    assert len(app.chat_message) == 0 and len(buttons(app, "Approve")) == 0
    assert creator.calls == []


def test_a_quick_start_example_sends_its_text(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    buttons(app, "Summarise a claim")[0].click().run()
    assert not app.exception
    assert app.chat_message[0].markdown[0].value == "Summarise claim CLM-2024-001"
    assert len(tables(app)) == 1


def test_the_draft_quick_start_names_a_real_date(launch) -> None:
    app, *_ = launch(create_label(), make_draft())
    buttons(app, "Draft a follow-up")[0].click().run()
    sent = app.chat_message[0].markdown[0].value
    assert "CLM-2024-001" in sent and " by " in sent


# ---- when something goes wrong ----------------------------------------------------------------


def test_a_model_failure_is_a_plain_error_and_the_page_keeps_working(launch) -> None:
    app, *_ = launch()  # the model has nothing to say: the first call fails
    say(app, "hello")
    assert not app.exception
    assert any(GENERIC_ERROR in e.value for e in app.error)
    assert len(app.chat_input) == 1  # still usable


def test_a_failure_while_a_draft_waits_leaves_nothing_approvable_from_the_old_card(
    launch,
) -> None:
    app, _, _, creator = launch(
        create_label(), make_draft()
    )  # no answer for the next message
    say(app, REQUEST)
    say(app, "and another thing")
    assert any(GENERIC_ERROR in e.value for e in app.error)
    assert len(buttons(app, "Approve")) == 0 and creator.calls == []


def test_an_unsupported_message_is_a_plain_note(launch) -> None:
    app, *_ = launch(label("unsupported"))
    say(app, "hello there")
    assert any("documentation questions" in i.value for i in app.info)


# ---- what must never be on the page -----------------------------------------------------------


def test_no_secret_or_signature_ever_appears_on_the_page(launch) -> None:
    creator = FakeCreator()
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    text = page_text(app).lower()
    for forbidden in ("signature", "approval_secret", "openai_api_key", SECRET, "sk-"):
        assert forbidden.lower() not in text


def test_text_from_a_claim_or_model_cannot_change_how_the_page_renders(launch) -> None:
    app, *_ = launch(
        label("doc_question"),
        draft("A token costs $5 and **lasts** [1].", cited=[1]),
    )
    say(app, QUESTION)
    shown = [m.value for m in app.markdown]
    assert any("\\$5" in value and "**lasts**" in value for value in shown)


# ---- the formatted answer and the loading line ------------------------------------------------


def test_a_list_answer_is_shown_as_a_sentence_then_bullets_with_raised_numbers(
    launch,
) -> None:
    answer = (
        "These fields are required.\n"
        "- **claimId**: the claim, Open or Reopened [1]\n"
        "- **subject**: 1-120 characters [2]"
    )
    app, *_ = launch(label("doc_question"), draft(answer, cited=[1, 2]))
    say(app, QUESTION)
    shown = [
        str(m.value)
        for m in app.markdown
        if "These fields are required." in str(m.value)
    ]
    assert shown, "the answer was not drawn"
    lines = shown[0].split("\n")
    assert lines[0] == "These fields are required." and lines[1] == ""
    assert lines[2].startswith("- **claimId**: the claim") and lines[3].startswith(
        "- **subject**"
    )
    assert "[1]" not in shown[0] and "\u00b9" in lines[2] and "\u00b2" in lines[3]


def test_the_sources_are_one_box_with_the_title_the_section_and_the_file_name(
    launch,
) -> None:
    app, *_ = launch(label("doc_question"), draft())
    say(app, QUESTION)
    boxes = [
        str(m.value)
        for m in app.markdown
        if "`doc" in str(m.value) and "**" in str(m.value)
    ]
    assert boxes and "\u00b9" in boxes[0]
    assert "Sources" in page_text(app)


def test_the_page_says_it_is_getting_ready_while_the_search_model_loads(
    monkeypatch, runner, retriever
) -> None:
    from concurrent.futures import Future

    loading: Future = Future()
    creator = FakeCreator()
    graph = build_graph(
        FakeChatModel(),
        runtime.LazyRetriever(loading),
        FakeClaimSource(),
        FakeChecker(),
        creator,
    )
    services = runtime.Services(
        graph, creator, runner, {PRODUCT: [RELEASE]}, runtime.LazyRetriever(loading)
    )
    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", lambda: services)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert any("Getting ready" in c.value for c in app.caption)
    assert len(app.chat_input) == 1  # the page is usable straight away
    loading.set_result(retriever)
    app.run()
    assert not any("Getting ready" in c.value for c in app.caption)


def test_the_loading_line_talks_about_connecting_to_the_document_search(
    monkeypatch, runner, retriever
) -> None:
    from concurrent.futures import Future

    loading: Future = Future()
    creator = FakeCreator()
    lazy = runtime.LazyRetriever(loading)
    graph = build_graph(
        FakeChatModel(), lazy, FakeClaimSource(), FakeChecker(), creator
    )
    services = runtime.Services(graph, creator, runner, {PRODUCT: [RELEASE]}, lazy)
    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", lambda: services)
    app = AppTest.from_file(APP, default_timeout=30).run()
    line = next(c.value for c in app.caption if "Getting ready" in c.value)
    assert "connecting to the document search" in line
    assert "15 seconds" not in line and "search model" not in line
    assert "Claims and follow-ups already work" in line


def test_a_search_model_that_failed_to_load_is_a_warning_and_claims_still_work(
    monkeypatch, runner
) -> None:
    from concurrent.futures import Future

    broken: Future = Future()
    broken.set_exception(OSError("no model"))
    creator = FakeCreator()
    graph = build_graph(
        FakeChatModel(label("claim_summary", "CLM-2024-001"), narrative()),
        runtime.LazyRetriever(broken),
        FakeClaimSource(),
        FakeChecker(),
        creator,
    )
    services = runtime.Services(
        graph, creator, runner, {PRODUCT: [RELEASE]}, runtime.LazyRetriever(broken)
    )
    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", lambda: services)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert any("documentation search isn't available" in w.value for w in app.warning)
    say(app, "Summarise claim CLM-2024-001")
    assert len(tables(app)) == 1 and not app.exception


def test_the_page_uses_the_centered_layout_so_lines_stay_readable() -> None:
    source = Path(APP).read_text(encoding="utf-8")
    assert 'layout="centered"' in source and 'layout="wide"' not in source


def test_the_loading_line_checks_again_every_two_seconds_only_while_loading(
    monkeypatch, runner, retriever
) -> None:
    from concurrent.futures import Future

    loading: Future = Future()
    creator = FakeCreator()
    graph = build_graph(
        FakeChatModel(),
        runtime.LazyRetriever(loading),
        FakeClaimSource(),
        FakeChecker(),
        creator,
    )
    services = runtime.Services(
        graph, creator, runner, {PRODUCT: [RELEASE]}, runtime.LazyRetriever(loading)
    )
    seen: list[Any] = []
    real = st.fragment

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("run_every"))
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "fragment", spy)
    st.cache_resource.clear()
    monkeypatch.setattr(runtime, "build_services", lambda: services)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert seen == [2]  # still loading: it asks again every two seconds
    loading.set_result(retriever)
    app.run()
    assert seen == [2, None]  # loaded: it stops asking


def test_a_release_that_hides_claim_fields_shows_a_short_ai_summary_on_the_page(
    launch,
) -> None:
    text = "Reopened liability claim after a fall on a wet floor."
    app, *_ = launch(label("claim_summary", "CLM-2024-003"), narrative(text))
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, "Summarise claim CLM-2024-003")
    assert not app.exception
    assert "**In short (AI summary)**" in [str(m.value) for m in app.markdown]
    assert text in page_text(app)
    assert "No AI summary" not in page_text(app)
    assert len(app.expander) == 1  # the claim's own text is one click away


def test_the_latest_release_shows_the_ai_wording_on_the_page(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    say(app, "Summarise claim CLM-2024-001")
    assert "**In short (AI summary)**" in [str(m.value) for m in app.markdown]


# ---- which search is active: not shown on the page --------------------------------------------


def test_the_sidebar_does_not_show_which_search_is_active(launch) -> None:
    app, *_ = launch()
    assert not [c for c in app.sidebar.caption if "Search:" in str(c.value)]


def test_the_claim_card_has_no_developer_caption_above_the_facts(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    say(app, "Summarise claim CLM-2024-001")
    assert not app.exception
    assert "Facts written by code" not in page_text(app)


# ---- the activity JSON: what was checked, sent and returned --------------------------------------------


def shown_json_values(block: Any) -> list[Any]:
    """The JSON objects shown inside a page or an expander, parsed back into data, in order."""
    return [json.loads(element.value) for element in block.json]


def expander(app: AppTest, label: str) -> Any:
    found = [e for e in app.expander if e.label == label]
    assert len(found) == 1, (label, [e.label for e in app.expander])
    return found[0]


def test_the_draft_card_shows_its_json_inside_the_collapsed_technical_details(
    launch,
) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    assert not app.exception
    details = expander(app, "Technical details")
    assert not details.proto.expanded  # collapsed until someone opens it
    captions = [str(c.value) for c in details.caption]
    assert captions[0].startswith("Idempotency-Key: ")
    assert captions[1] == DRAFT_JSON_CAPTION  # the JSON comes below the key
    [sent] = shown_json_values(details)
    assert sent["claimId"] == "CLM-2024-001" and sent["dueDate"] == "2026-11-20"
    assert creator.calls == []  # looking at the JSON creates nothing


def test_the_json_on_the_draft_is_the_body_the_creator_receives_after_approval(
    launch,
) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    [before] = shown_json_values(expander(app, "Technical details"))
    buttons(app, "Approve")[0].click().run()
    assert (
        creator.calls[0][2] == before
    )  # exactly what was shown is exactly what was sent


def test_a_draft_card_has_no_show_the_json_expander(launch) -> None:
    app, *_ = launch(create_label(), make_draft())
    say(app, REQUEST)
    assert [e.label for e in app.expander] == ["Technical details"]


def test_the_created_card_has_a_collapsed_show_the_json_with_what_was_sent_and_returned(
    launch,
) -> None:
    app, _, _, creator = launch(create_label(), make_draft())
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert not app.exception
    assert [e.label for e in app.expander] == ["Technical details", "Show the JSON"]
    assert all(not e.proto.expanded for e in app.expander)  # both stay collapsed
    body, key = creator.calls[0][2], creator.calls[0][3]
    box = expander(app, "Show the JSON")
    captions = [str(c.value) for c in box.caption]
    assert captions == [
        "Sent to the API: POST /claims/CLM-2024-001/activities",
        f"Idempotency-Key: `{key}`",
        RETURNED_CAPTION,
    ]
    sent, returned = shown_json_values(box)
    assert sent == body  # the approved body, exactly
    assert returned["activityId"] == "ACT-TEST-0001"
    assert returned["claimId"] == body["claimId"]


def test_the_path_uses_the_claim_of_the_created_activity(launch) -> None:
    creator = FakeCreator(
        CreationResult("created", {"activityId": "ACT-9", "claimId": "CLM-2024-003"})
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    captions = [str(c.value) for c in expander(app, "Show the JSON").caption]
    assert captions[0] == "Sent to the API: POST /claims/CLM-2024-003/activities"


def test_json_values_are_shown_as_data_never_as_markdown_or_html(launch) -> None:
    nasty = "**bold** <b>x</b> [link](http://example.test) `code` $$x$$"
    creator = FakeCreator(
        CreationResult(
            "created",
            {"activityId": "ACT-1", "claimId": "CLM-2024-001", "subject": nasty},
        )
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    assert not app.exception
    [*_, returned] = shown_json_values(app)
    assert returned["subject"] == nasty  # the JSON holds the text exactly as it came
    rendered = [*app.markdown, *app.caption]
    assert [
        e for e in rendered if nasty in str(e.value)
    ] == []  # and nothing renders it raw


def test_approving_again_keeps_one_show_the_json_and_makes_no_second_activity(
    launch,
) -> None:
    from mock_api.activities import DUPLICATE_MESSAGE

    creator = FakeCreator(  # the real API answers a repeat with a duplicate refusal, not a second activity
        CreationResult("created", {"activityId": "ACT-1", "claimId": "CLM-2024-001"}),
        CreationResult("duplicate", message=DUPLICATE_MESSAGE),
    )
    app, *_ = launch(create_label(), make_draft(), creator=creator)
    say(app, REQUEST)
    buttons(app, "Approve")[0].click().run()
    buttons(app, "Approve again")[0].click().run()
    assert not app.exception
    assert len(creator.calls) == 2  # the same approved draft was sent again
    assert [e.label for e in app.expander].count(
        "Show the JSON"
    ) == 1  # still one created card


# ---- a specific question about a claim: only the answer -----------------------------------------------


CLAIM_TEXT = {"lossDescription": CLAIM["lossDescription"], "notes": CLAIM["notes"]}


def table_inside(block: Any) -> bool:
    return any(str(m.value).startswith("| Field | Value |") for m in block.markdown)


def test_a_specific_question_shows_only_the_answer_with_the_table_in_a_closed_box(
    launch,
) -> None:
    from assistant.claims import ALL_DETAILS_LABEL

    app, _, model, _ = launch(label("claim_summary", "CLM-2024-001", "question"))
    say(app, "who is the insured person on CLM-2024-001")
    assert not app.exception
    markdown = [str(m.value) for m in app.markdown]
    assert "Insured: Maria Ionescu" in markdown
    box = expander(app, ALL_DETAILS_LABEL)
    assert box.proto.expanded is False  # closed until someone opens it
    assert len(tables(app)) == 1 and table_inside(
        box
    )  # the only table is inside the box
    text = page_text(app)
    assert "In short" not in text and "Facts from the claim record" not in text
    assert "Original text from the claim" not in [e.label for e in app.expander]
    assert not app.warning and not app.error
    assert len(model.calls) == 1  # classify only


def test_a_stub_model_that_calls_a_question_a_summary_still_gets_only_the_answer(
    launch,
) -> None:
    from assistant.claims import ALL_DETAILS_LABEL

    app, *_ = launch(label("claim_summary", "CLM-2024-001", "summary"), narrative())
    say(app, "who's the insured on CLM-2024-001?")
    assert not app.exception
    assert "Insured: Maria Ionescu" in [str(m.value) for m in app.markdown]
    assert "In short" not in page_text(app)
    assert [e.label for e in app.expander] == [ALL_DETAILS_LABEL]


def test_a_field_the_release_lacks_shows_only_the_yellow_sentence_and_no_table(
    launch,
) -> None:
    from contracts.release_messages import claim_field_message

    app, _, model, _ = launch(label("claim_summary", "CLM-2024-001", "question"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, "What is the total incurred loss on CLM-2024-001?")
    assert not app.exception and not app.error
    assert [str(w.value) for w in app.main.warning] == [
        claim_field_message("totalIncurredLoss", "Kufri 2023.1")
    ]  # the sidebar badge is not part of the answer
    assert not tables(app) and not app.expander  # nothing else: no table, no box
    assert "In short" not in page_text(app)
    assert len(model.calls) == 1


def test_a_question_naming_no_field_shows_the_claims_own_text_word_for_word(
    launch,
) -> None:
    from assistant.claims import NO_FIELD_MESSAGE

    app, _, model, _ = launch(label("claim_summary", "CLM-2024-001", "question"))
    say(app, "what happened with CLM-2024-001?")
    assert not app.exception
    assert NO_FIELD_MESSAGE in [str(m.value) for m in app.markdown]
    assert [str(t.value) for t in app.text] == [
        CLAIM_TEXT["lossDescription"],
        CLAIM_TEXT["notes"],
    ]
    assert (
        "In short" not in page_text(app) and len(tables(app)) == 1
    )  # table: closed box
    assert len(model.calls) == 1


def test_a_release_that_hides_a_claim_field_shows_no_notes_for_a_question_naming_no_field(
    launch,
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001", "question"))
    app.sidebar.selectbox(key="release").select("Kufri 2023.1").run()
    say(app, "what happened with CLM-2024-001?")
    assert [str(t.value) for t in app.text] == [CLAIM_TEXT["lossDescription"]]
    assert CLAIM_TEXT["notes"] not in page_text(app)


def test_a_summary_that_names_a_field_shows_the_full_card_with_the_answer_on_top(
    launch,
) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001", "question"), narrative())
    say(app, "Summarise CLM-2024-001 and tell me the insured")
    assert not app.exception
    markdown = [str(m.value) for m in app.markdown]
    assert "**Insured: Maria Ionescu**" in markdown  # the answer, above the table
    assert markdown.index("**Insured: Maria Ionescu**") < next(
        i for i, m in enumerate(markdown) if m.startswith("| Field | Value |")
    )
    assert "In short (AI summary)" in page_text(app) and GOOD in page_text(app)
    assert "Show all claim details" not in [e.label for e in app.expander]


def test_a_plain_summary_has_no_answer_lines_and_no_all_details_box(launch) -> None:
    app, *_ = launch(label("claim_summary", "CLM-2024-001"), narrative())
    say(app, "Summarise claim CLM-2024-001")
    assert [e.label for e in app.expander] == ["Original text from the claim"]
    assert not any(str(m.value).startswith("**Insured:") for m in app.markdown)


def test_text_in_a_claim_answer_is_shown_as_data_not_as_markdown_or_html(
    launch, monkeypatch
) -> None:
    from ui.presenter import md_escape

    nasty = "**bold** <b>x</b> [link](http://example.test) `code` $$x$$"
    monkeypatch.setitem(CLAIM, "insuredName", nasty)
    app, *_ = launch(label("claim_summary", "CLM-2024-001", "question"))
    say(app, "who is the insured person on CLM-2024-001")
    assert not app.exception
    assert md_escape(f"Insured: {nasty}") in [str(m.value) for m in app.markdown]
