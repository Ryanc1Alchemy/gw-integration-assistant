"""Tests for the checks on the model's own words and choices in a drafted activity (R3).

The fixed rules (schema, dates, claim status, release) belong to the validate_activity tool. These
checks cover what only the model decided: the wording of the subject and notes, the assignee and the
priority. No model is called.
"""

from typing import Any

import pytest

from assistant.activities import (
    CLAIM_LEVEL_CODES,
    build_feedback,
    check_draft_text,
    date_note,
    draft_lines,
    render_creation_problem,
    render_failed,
    render_ready,
    render_unavailable,
    shown_message,
)
from assistant.activity_checker import Issue
from contracts.activity import REOPEN_HINT, ActivityDraft, claim_status_issue
from data_pack.loaders import DATA_DIR, load_json

CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
C1, C2, C3 = CLAIMS
REQUEST = [
    "Create a follow-up on CLM-2024-001 to request the repair estimate by 20 November 2026"
]


def draft(**changes: Any) -> ActivityDraft:
    base: dict[str, Any] = {
        "claimId": "CLM-2024-001",
        "subject": "Request the repair estimate from AutoFix Bucharest",
        "activityType": "document_request",
        "dueDate": "2026-11-20",
    }
    return ActivityDraft(**(base | changes))


# ---- the subject and notes --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "notes"),
    [
        ("Request the repair estimate from AutoFix Bucharest", None),
        ("Chase the repair estimate", "Vehicle was towed to AutoFix Bucharest."),
        ("Follow up with Maria Ionescu", "Insured contacted on 15/09/2024."),
        ("Request the estimate", "Damage assessment is booked for 18/09/2024."),
        ("Request the estimate", "Needed by 20/11/2026."),
        ("Request the estimate", "Needed by 2026-11-20."),
        ("Review the 4,200 EUR loss", "Total incurred loss is 4,200 EUR."),
    ],
)
def test_wording_that_comes_from_the_claim_or_the_request_is_accepted(
    subject: str, notes: str | None
) -> None:
    assert check_draft_text(draft(subject=subject, notes=notes), C1, REQUEST) == []


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"notes": "The loss is 9,999 EUR."}, "9999"),
        ({"notes": "Call adj_smith about it."}, "adj_smith"),
        ({"notes": "Contact Dan Popescu."}, "Dan"),
        ({"notes": "Appointment on 19/09/2024."}, "19/09/2024"),
        ({"notes": "Appointment on 09/18/2024."}, "09/18/2024"),
        ({"notes": "The claim is Closed."}, "closed"),
        ({"notes": "Three witnesses were seen."}, "three"),
        ({"notes": "You should settle this soon."}, "should"),
        ({"subject": "Chase invoice INV-2024-77"}, "INV-2024-77"),
        ({"subject": "Pay 5000 EUR to the garage"}, "5000"),
        ({"notes": "Phone +40 21 555 0192 for the estimate."}, "555"),
    ],
)
def test_an_invented_detail_in_the_subject_or_notes_is_rejected_and_named(
    changes: dict[str, Any], named: str
) -> None:
    problems = check_draft_text(draft(**changes), C1, REQUEST)
    assert problems, changes
    assert named in " ".join(problems)


def test_the_feedback_names_the_field_not_a_summary() -> None:
    problems = check_draft_text(draft(notes="The loss is 9,999 EUR."), C1, REQUEST)
    assert problems and all("summary" not in p.lower() for p in problems)
    assert problems[0].startswith("The wording in the notes ")
    subject = check_draft_text(draft(subject="Pay 5000 EUR now"), C1, REQUEST)
    assert subject[0].startswith("The wording in the subject ")


def test_a_detail_that_only_the_users_request_supplies_is_allowed() -> None:
    request = [
        "Ask adj_smith to call the garage, invoice INV-2024-77, by 25 November 2026"
    ]
    result = check_draft_text(
        draft(subject="Ask the garage about INV-2024-77", assignedUser="adj_smith"),
        C1,
        request,
    )
    assert result == []


# ---- the assignee and the priority ------------------------------------------------------------


def test_the_claims_own_adjuster_may_be_assigned_without_being_named() -> None:
    assert check_draft_text(draft(assignedUser="adj_jones"), C1, REQUEST) == []


def test_someone_the_user_named_may_be_assigned() -> None:
    request = ["Create a follow-up on CLM-2024-001 and assign it to adj_smith"]
    assert check_draft_text(draft(assignedUser="adj_smith"), C1, request) == []


def test_an_assignee_nobody_asked_for_is_rejected() -> None:
    problems = check_draft_text(draft(assignedUser="adj_smith"), C1, REQUEST)
    assert len(problems) == 1 and "adj_smith" in problems[0]


def test_the_assignee_check_ignores_case() -> None:
    assert check_draft_text(draft(assignedUser="ADJ_JONES"), C1, REQUEST) == []


@pytest.mark.parametrize(
    "request_text",
    [
        "Create a high priority follow-up on CLM-2024-001",
        "This is urgent, please create a follow-up on CLM-2024-001",
        "Create a follow-up on CLM-2024-001, low priority",
        "ASAP follow-up on CLM-2024-001 please",
    ],
)
def test_a_priority_is_allowed_when_the_user_says_how_urgent_it_is(
    request_text: str,
) -> None:
    assert check_draft_text(draft(priority="high"), C1, [request_text]) == []


def test_a_priority_nobody_asked_for_is_rejected() -> None:
    problems = check_draft_text(draft(priority="high"), C1, REQUEST)
    assert len(problems) == 1 and "priority" in problems[0]


def test_no_priority_and_no_assignee_means_nothing_to_check_there() -> None:
    assert check_draft_text(draft(priority=None, assignedUser=None), C1, REQUEST) == []


# ---- feedback and cards -----------------------------------------------------------------------


def test_the_feedback_lists_every_reason_in_plain_words() -> None:
    errors = [Issue("dueDate", "PAST_DATE", "The due date 01/10/2026 is in the past.")]
    text = build_feedback(
        errors, ["The notes contain numbers that are not in the claim data."]
    )
    assert (
        "rejected" in text
        and "dueDate: The due date 01/10/2026 is in the past." in text
    )
    assert "The notes contain numbers" in text and "claim data" in text


def test_the_ready_card_shows_every_field_under_a_fixed_label_and_says_nothing_was_created() -> (
    None
):
    payload = draft(
        assignedUser="adj_jones", priority="high", notes="Needed by 20/11/2026."
    ).to_request()
    card = render_ready(payload, [])
    for line in (
        "- Claim: CLM-2024-001",
        "- Subject: Request the repair estimate from AutoFix Bucharest",
        "- Type: document_request",
        "- Due date: Fri 20/11/2026",
        "- Assigned to: adj_jones",
        "- Priority: high",
        "- Notes: Needed by 20/11/2026.",
    ):
        assert line in card
    assert card.startswith("Draft activity (not created yet):")
    assert "Checks passed." in card and card.endswith("Nothing has been created.")


def test_the_ready_card_leaves_out_fields_the_draft_did_not_set() -> None:
    card = render_ready(draft().to_request(), [])
    assert "Assigned to" not in card and "Priority" not in card and "Notes" not in card


def test_warnings_appear_on_the_ready_card_with_their_codes() -> None:
    warning = Issue(
        "priority", "PRIORITY_IGNORED", "Kufri 2023.1 predates the priority field."
    )
    card = render_ready(draft().to_request(), [warning])
    assert "Checks passed, with warnings:" in card
    assert (
        "- priority: Kufri 2023.1 predates the priority field. [PRIORITY_IGNORED]"
        in card
    )


def test_an_invalid_dates_shown_as_written_not_reformatted() -> None:
    assert "- Due date: 2026-13-45" in "\n".join(draft_lines({"dueDate": "2026-13-45"}))


@pytest.mark.parametrize(
    ("iso", "shown"),
    [
        ("2026-11-23", "Mon 23/11/2026"),
        ("2026-11-24", "Tue 24/11/2026"),
        ("2026-11-25", "Wed 25/11/2026"),
        ("2026-11-26", "Thu 26/11/2026"),
        ("2026-11-27", "Fri 27/11/2026"),
        ("2026-11-28", "Sat 28/11/2026"),
        ("2026-11-29", "Sun 29/11/2026"),
        ("2026-12-04", "Fri 04/12/2026"),
    ],
)
def test_the_due_date_on_the_card_starts_with_its_weekday(iso: str, shown: str) -> None:
    """G-44: the person can see at a glance that "next Friday" really is a Friday."""
    assert f"- Due date: {shown}" in draft_lines({"dueDate": iso})
    assert f"I chose {shown}." in (
        date_note({"dueDate": iso}, ["Draft a follow-up"]) or ""
    )


def test_the_weekday_is_only_on_the_card_not_in_the_json_that_is_sent() -> None:
    payload = {"dueDate": "2026-12-04"}
    assert (
        payload["dueDate"] == "2026-12-04"
    )  # draft_lines reads the payload; it never changes it
    draft_lines(payload)
    assert payload == {"dueDate": "2026-12-04"}


def test_a_field_the_card_does_not_know_is_still_shown() -> None:
    assert "- colour: red" in draft_lines({"claimId": "CLM-2024-001", "colour": "red"})


def test_the_failed_card_lists_every_problem_and_the_last_attempt() -> None:
    errors = [Issue("dueDate", "PAST_DATE", "In the past.")]
    card = render_failed(
        "I couldn't produce a valid draft.",
        errors,
        ["Bad notes."],
        draft().to_request(),
    )
    assert "- dueDate: In the past. [PAST_DATE]" in card and "- Bad notes." in card
    assert "Last attempt (not valid):" in card and card.endswith(
        "Nothing has been created."
    )


def test_the_unavailable_card_never_calls_the_draft_valid() -> None:
    card = render_unavailable("The service is busy.", draft().to_request())
    assert "not treating it as valid" in card and "Draft (unchecked):" in card
    assert "Checks passed" not in card


def test_closed_and_missing_claims_are_claim_level_not_draft_level() -> None:
    assert CLAIM_LEVEL_CODES == {"CLAIM_NOT_FOUND", "CLAIM_CLOSED", "CLAIM_NOT_OPEN"}


# ---- notes the person should look at twice ----------------------------------------------------


@pytest.mark.parametrize(
    "request_text",
    [
        "Create a follow-up on CLM-2024-001 by 20 November 2026",
        "Create a follow-up on CLM-2024-001 due 2026-11-20",
        "Create a follow-up on CLM-2024-001 due 20/11/2026",
        "Create a follow-up on CLM-2024-001 by Friday",
        "Create a follow-up on CLM-2024-001 tomorrow",
        "Create a follow-up on CLM-2024-001 in 5 days",
        "Create a follow-up on CLM-2024-001 next week",
        "Create a follow-up on CLM-2024-001, due in March",
    ],
)
def test_no_note_when_the_user_gave_a_date_in_any_ordinary_way(
    request_text: str,
) -> None:
    assert date_note(draft().to_request(), [request_text]) is None


@pytest.mark.parametrize(
    "request_text",
    [
        "Add a follow-up to CLM-2024-001 to chase the police report",
        "Create an urgent inspection on CLM-2024-001",
        "Make a follow-up for CLM-2024-001",
    ],
)
def test_a_note_names_the_date_chosen_when_the_user_gave_none(
    request_text: str,
) -> None:
    note = date_note(draft().to_request(), [request_text])
    assert note is not None
    assert "didn't give a due date" in note and "20/11/2026" in note
    assert "before approving" in note


def test_a_date_given_in_an_earlier_message_counts() -> None:
    assert (
        date_note(draft().to_request(), ["by 20 November 2026", "make it urgent"])
        is None
    )


def test_the_ready_card_lists_notes_under_please_check() -> None:
    card = render_ready(draft().to_request(), [], ["First thing.", "Second thing."])
    assert "Please check:\n- First thing.\n- Second thing." in card
    assert card.endswith("Nothing has been created.")


def test_the_ready_card_has_no_please_check_when_there_is_nothing_to_note() -> None:
    assert "Please check" not in render_ready(draft().to_request(), [], [])
    assert "Please check" not in render_ready(draft().to_request(), [])


# ---- a closed claim: the card says only what is true (G-47) ------------------------------------------

CLOSED_ISSUE = claim_status_issue("CLM-2024-002", "Closed")
CARD_SENTENCE = (
    "Claim CLM-2024-002 is Closed, so no new activities can be added. "
    "Activities need an Open or Reopened claim."
)


def test_the_contract_keeps_the_trainers_reopen_advice_for_the_api() -> None:
    assert CLOSED_ISSUE is not None
    assert REOPEN_HINT == " Reopen the claim first, then create the activity."
    assert CLOSED_ISSUE.message == CARD_SENTENCE + REOPEN_HINT


def test_the_card_drops_the_reopen_advice_and_keeps_the_facts() -> None:
    assert CLOSED_ISSUE is not None
    assert shown_message(CLOSED_ISSUE.message) == CARD_SENTENCE


@pytest.mark.parametrize(
    "message",
    [
        "The due date 01/10/2026 is in the past.",
        "Claim CLM-2024-099 is Draft, so no new activities can be added. Activities need an Open or Reopened claim.",
        "",
    ],
)
def test_every_other_message_is_shown_exactly_as_written(message: str) -> None:
    assert shown_message(message) == message


def test_a_failed_draft_card_for_a_closed_claim_does_not_offer_to_reopen() -> None:
    assert CLOSED_ISSUE is not None
    issue = Issue(CLOSED_ISSUE.field, CLOSED_ISSUE.code, CLOSED_ISSUE.message)
    card = render_failed("This activity can't be created:", [issue], [], None)
    assert f"- claimId: {CARD_SENTENCE} [CLAIM_CLOSED]" in card
    assert "eopen the claim first" not in card
    assert "Nothing has been created." in card


def test_a_create_time_refusal_for_a_closed_claim_does_not_offer_to_reopen() -> None:
    assert CLOSED_ISSUE is not None
    refusal = (
        "The draft is not valid, so nothing was created. "
        f"Problems: {CLOSED_ISSUE.message} [CLAIM_CLOSED]"
    )
    card = render_creation_problem("refused", refusal)
    assert f"Problems: {CARD_SENTENCE} [CLAIM_CLOSED]" in card
    assert "eopen the claim first" not in card
