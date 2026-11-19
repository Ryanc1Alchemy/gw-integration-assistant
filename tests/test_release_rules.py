"""Tests for the release-aware checks and the shared claim-status check."""

import pytest

from contracts.activity import claim_status_issue
from contracts.release_rules import release_issues

GOOD = {
    "claimId": "CLM-2024-001",
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}


def codes(issues: list) -> list[str]:
    """The codes of a list of issues."""
    return [issue.code for issue in issues]


def test_a_draft_with_no_release_dependent_fields_has_no_issues() -> None:
    """Nothing to report on any release."""
    for release in ("Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"):
        assert release_issues(GOOD, release) == ([], [])


def test_priority_on_the_release_that_predates_it_is_a_warning_not_an_error() -> None:
    """The trainer says 2023.1 silently ignores priority, so it is a warning."""
    errors, warnings = release_issues(GOOD | {"priority": "high"}, "Kufri 2023.1")
    assert errors == []
    assert codes(warnings) == ["PRIORITY_IGNORED"]
    assert warnings[0].field == "priority"
    assert warnings[0].message == (
        "Priority isn't available in Kufri 2023.1, so it will be ignored and the default used."
    )
    assert (
        "Kufri 2023.2" not in warnings[0].message
    )  # never names another release (D22)
    assert "introduced" not in warnings[0].message


@pytest.mark.parametrize("release", ["Kufri 2024.1", "Kufri 2023.2"])
def test_priority_on_a_release_that_has_it_gives_no_warning(release: str) -> None:
    """From 2023.2 the priority field is supported."""
    assert release_issues(GOOD | {"priority": "high"}, release) == ([], [])


def test_an_invalid_priority_is_not_reported_again_here() -> None:
    """The normal validation reports a bad priority, so the release rule stays quiet."""
    assert release_issues(GOOD | {"priority": "urgent"}, "Kufri 2023.1") == ([], [])


def test_a_missing_priority_gives_no_warning() -> None:
    """Only a priority that was actually sent can be ignored."""
    assert release_issues(GOOD, "Kufri 2023.1")[1] == []


def test_document_request_on_a_release_before_2022_1_is_an_error() -> None:
    """The trainer says an older release rejects it. None of the three selectable releases is that old."""
    errors, warnings = release_issues(
        GOOD | {"activityType": "document_request"}, "Kufri 2021.2"
    )
    assert codes(errors) == ["ACTIVITY_TYPE_NOT_SUPPORTED"]
    assert errors[0].field == "activityType"
    assert errors[0].message == (
        "The document_request activity type isn't available in Kufri 2021.2, "
        "so the server would reject it."
    )
    assert (
        "Kufri 2022.1" not in errors[0].message
        and "introduced" not in errors[0].message
    )
    assert warnings == []


@pytest.mark.parametrize("release", ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"])
def test_document_request_is_fine_on_every_selectable_release(release: str) -> None:
    """All three releases in the picker are after 2022.1."""
    assert release_issues(GOOD | {"activityType": "document_request"}, release) == (
        [],
        [],
    )


def test_a_wrongly_cased_activity_type_is_left_to_the_normal_validation() -> None:
    """Only the exact value document_request is checked against the release."""
    assert release_issues(
        GOOD | {"activityType": "Document_Request"}, "Kufri 2021.2"
    ) == (
        [],
        [],
    )


def test_a_release_name_with_no_version_is_an_error() -> None:
    """The version is read from the name, so a name without one cannot be compared."""
    with pytest.raises(ValueError, match="version"):
        release_issues(GOOD | {"priority": "high"}, "Kufri")


@pytest.mark.parametrize("status", ["Open", "Reopened"])
def test_an_open_or_reopened_claim_has_no_status_issue(status: str) -> None:
    """These two states accept activities."""
    assert claim_status_issue("CLM-2024-001", status) is None


def test_a_closed_claim_says_so_and_how_to_fix_it() -> None:
    """The closed-claim message names the claim and tells the user to reopen it."""
    issue = claim_status_issue("CLM-2024-002", "Closed")
    assert issue is not None
    assert (issue.field, issue.code) == ("claimId", "CLAIM_CLOSED")
    assert "CLM-2024-002 is Closed" in issue.message
    assert "Reopen the claim first" in issue.message


@pytest.mark.parametrize("status", ["Draft", "Archived"])
def test_other_states_are_not_open_but_are_not_called_closed(status: str) -> None:
    """Any other state gets CLAIM_NOT_OPEN, without the reopen hint."""
    issue = claim_status_issue("CLM-9", status)
    assert issue is not None
    assert issue.code == "CLAIM_NOT_OPEN"
    assert status in issue.message
    assert "Reopen the claim first" not in issue.message
