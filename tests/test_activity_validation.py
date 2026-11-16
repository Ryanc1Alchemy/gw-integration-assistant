"""Tests for the deterministic activity validation (R3)."""

import copy
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from contracts.activity import (
    ACTIVITY_SCHEMA,
    ActivityDraft,
    ValidationIssue,
    error_body,
    validate_activity,
)
from data_pack.loaders import component_schema, load_activity_example

CLAIM_ID = "CLM-2024-001"
TODAY = date(2026, 11, 1)


def _valid() -> dict[str, Any]:
    """The trainer's example request, copied so a test can change it safely."""
    return copy.deepcopy(load_activity_example())


def _check(payload: Any, today: date = TODAY) -> list[ValidationIssue]:
    """Validate against the example claim with a fixed 'today'."""
    return validate_activity(payload, CLAIM_ID, today=today)


def _codes(issues: list[ValidationIssue]) -> list[str]:
    """The error codes, in order."""
    return [issue.code for issue in issues]


def _fields(issues: list[ValidationIssue]) -> list[str]:
    """The fields the issues point at, in order."""
    return [issue.field for issue in issues]


def test_validation_reads_the_trainers_schema() -> None:
    """The schema used is the trainer's ActivityCreate, not a copy."""
    assert ACTIVITY_SCHEMA == component_schema("ActivityCreate")


def test_trainers_example_is_valid_with_a_fixed_today() -> None:
    """The trainer's example passes when 'today' is before its due date."""
    assert _check(_valid()) == []


def test_trainers_example_is_rejected_once_its_due_date_has_passed() -> None:
    """The example's 5 November due date is now in the past, so it must fail."""
    issues = _check(_valid(), today=date(2026, 11, 6))
    assert _codes(issues) == ["PAST_DATE"]
    assert "05/11/2026" in issues[0].message
    assert "06/11/2026" in issues[0].message


@pytest.mark.parametrize("name", ["claimId", "subject", "activityType", "dueDate"])
def test_each_required_field_is_reported_when_missing(name: str) -> None:
    """A missing required field gives REQUIRED_FIELD for that field."""
    payload = _valid()
    del payload[name]
    issues = _check(payload)
    assert (name, "REQUIRED_FIELD") in [(i.field, i.code) for i in issues]


@pytest.mark.parametrize("name", ["assignedUser", "priority", "notes"])
def test_optional_fields_can_be_left_out(name: str) -> None:
    """The three optional fields are not required."""
    payload = _valid()
    del payload[name]
    assert _check(payload) == []


def test_every_problem_is_reported_at_once() -> None:
    """Several mistakes in one draft all appear in a single answer."""
    payload = {
        "claimId": "CLM-2024-999",
        "activityType": "FollowUp",
        "dueDate": "2026-10-01",
        "subject": 7,
        "colour": "red",
    }
    issues = _check(payload)
    assert set(_codes(issues)) == {
        "INVALID_ACTIVITY_TYPE",
        "INVALID_TYPE",
        "UNSUPPORTED_FIELD",
        "CLAIM_ID_MISMATCH",
        "PAST_DATE",
    }


@pytest.mark.parametrize("value", ["inspection", "followup", "document_request"])
def test_the_three_activity_types_are_valid(value: str) -> None:
    """Each allowed activityType passes."""
    assert _check(_valid() | {"activityType": value}) == []


@pytest.mark.parametrize(
    "value", ["FollowUp", "INSPECTION", "document-request", "", "call"]
)
def test_activity_type_is_case_sensitive_and_exact(value: str) -> None:
    """Anything but the exact three values is rejected."""
    issues = _check(_valid() | {"activityType": value})
    assert _codes(issues) == ["INVALID_ACTIVITY_TYPE"]
    assert "case-sensitive" in issues[0].message


@pytest.mark.parametrize("value", ["low", "normal", "high"])
def test_the_three_priorities_are_valid(value: str) -> None:
    """Each allowed priority passes."""
    assert _check(_valid() | {"priority": value}) == []


@pytest.mark.parametrize("value", ["urgent", "HIGH", ""])
def test_other_priorities_are_rejected(value: str) -> None:
    """Priority has exactly three values."""
    assert _codes(_check(_valid() | {"priority": value})) == ["INVALID_PRIORITY"]


def test_subject_of_120_characters_is_valid() -> None:
    """The subject limit is inclusive."""
    assert _check(_valid() | {"subject": "x" * 120}) == []


def test_subject_over_120_characters_is_rejected_not_truncated() -> None:
    """A 121-character subject fails, because the real server would silently cut it."""
    issues = _check(_valid() | {"subject": "x" * 121})
    assert _codes(issues) == ["SUBJECT_TOO_LONG"]
    assert "121" in issues[0].message


def test_empty_subject_is_rejected() -> None:
    """The subject must have at least one character."""
    assert _codes(_check(_valid() | {"subject": ""})) == ["SUBJECT_EMPTY"]


def test_notes_of_500_characters_is_valid_and_501_is_rejected() -> None:
    """The notes limit is inclusive."""
    assert _check(_valid() | {"notes": "x" * 500}) == []
    assert _codes(_check(_valid() | {"notes": "x" * 501})) == ["NOTES_TOO_LONG"]


def test_due_date_today_and_later_are_valid() -> None:
    """Today is allowed, following doc2's validation rule 3."""
    assert _check(_valid() | {"dueDate": "2026-11-01"}) == []
    assert _check(_valid() | {"dueDate": "2026-12-25"}) == []


def test_due_date_yesterday_is_rejected() -> None:
    """A date before today is PAST_DATE."""
    issues = _check(_valid() | {"dueDate": "2026-10-31"})
    assert _codes(issues) == ["PAST_DATE"]
    assert issues[0].message.startswith("dueDate must be today or a future date.")


@pytest.mark.parametrize(
    "value",
    [
        "20261105",
        "2026-02-30",
        "2026-11-5",
        "05/11/2026",
        "5 November 2026",
        "2026-11-05T10:00:00Z",
    ],
)
def test_due_date_must_be_exactly_yyyy_mm_dd(value: str) -> None:
    """Other layouts, including the UK format, are rejected by the API contract."""
    issues = _check(_valid() | {"dueDate": value})
    assert _codes(issues) == ["INVALID_DATE_FORMAT"]
    assert "YYYY-MM-DD" in issues[0].message


def test_due_date_that_is_not_text_is_one_type_error_only() -> None:
    """A number gets INVALID_TYPE and no extra date-rule error on top."""
    assert _codes(_check(_valid() | {"dueDate": 20261105})) == ["INVALID_TYPE"]


@pytest.mark.parametrize("name", ["claimId", "subject", "assignedUser", "notes"])
def test_text_fields_must_be_text(name: str) -> None:
    """A number in a text field is INVALID_TYPE for that field."""
    issues = _check(_valid() | {name: 123})
    assert (name, "INVALID_TYPE") in [(i.field, i.code) for i in issues]


@pytest.mark.parametrize("field", ["description", "status", "createdAt", "claim"])
def test_unsupported_fields_are_rejected(field: str) -> None:
    """Any field the trainer's schema does not define is rejected, even a plausible one."""
    issues = _check(_valid() | {field: "x"})
    assert _codes(issues) == ["UNSUPPORTED_FIELD"]
    assert _fields(issues) == [field]


def test_claim_id_must_match_the_url() -> None:
    """The body's claimId has to be the claim in the URL."""
    issues = validate_activity(_valid(), "CLM-2024-002", today=TODAY)
    assert _codes(issues) == ["CLAIM_ID_MISMATCH"]
    assert "CLM-2024-002" in issues[0].message


@pytest.mark.parametrize("payload", [None, "text", 5, [], [_valid()]])
def test_a_body_that_is_not_an_object_is_rejected(payload: Any) -> None:
    """Non-object bodies give one clear error and no crash."""
    issues = _check(payload)
    assert _codes(issues) == ["INVALID_TYPE"]
    assert _fields(issues) == ["(body)"]


def test_validation_does_not_change_the_payload() -> None:
    """The draft passed in is left exactly as it was."""
    payload = _valid() | {"colour": "red", "subject": "x" * 200}
    before = copy.deepcopy(payload)
    _check(payload)
    assert payload == before


def test_default_today_is_the_real_utc_date() -> None:
    """Without a fixed date, yesterday fails and tomorrow passes."""
    today = datetime.now(UTC).date()
    tomorrow = (today + timedelta(days=1)).isoformat()
    assert validate_activity(_valid() | {"dueDate": tomorrow}, CLAIM_ID) == []
    assert _codes(
        validate_activity(_valid() | {"dueDate": "2000-01-01"}, CLAIM_ID)
    ) == ["PAST_DATE"]


def test_error_body_has_the_shape_from_doc3() -> None:
    """The error body matches doc3's standard format."""
    issues = _check(_valid() | {"dueDate": "2026-10-31"})
    body = error_body(issues, CLAIM_ID, now=datetime(2026, 11, 1, 9, 45, tzinfo=UTC))
    assert body == {
        "timestamp": "2026-11-01T09:45:00Z",
        "status": 400,
        "error": "Bad Request",
        "errors": [issue.model_dump() for issue in issues],
        "path": "/claims/CLM-2024-001/activities",
    }
    assert set(body["errors"][0]) == {"field", "code", "message"}


def test_every_issue_has_a_plain_english_message() -> None:
    """No issue is returned with an empty message."""
    payload = {
        "claimId": 1,
        "extra": 1,
        "dueDate": "nope",
        "activityType": "x",
        "subject": "",
    }
    assert all(issue.message for issue in _check(payload))


def _constraints(prop: dict[str, Any]) -> dict[str, Any]:
    """The constraints both sides define: type, allowed values and length limits."""
    if "anyOf" in prop:
        prop = next(option for option in prop["anyOf"] if option.get("type") != "null")
    return {k: prop[k] for k in ("type", "enum", "minLength", "maxLength") if k in prop}


def test_drafting_model_matches_the_trainers_schema() -> None:
    """The model the AI fills in has the same fields, required list and limits."""
    model = ActivityDraft.model_json_schema()
    assert set(model["properties"]) == set(ACTIVITY_SCHEMA["properties"])
    assert set(model["required"]) == set(ACTIVITY_SCHEMA["required"])
    for name, prop in ACTIVITY_SCHEMA["properties"].items():
        assert _constraints(model["properties"][name]) == _constraints(prop), name


def test_a_drafted_activity_validates_and_omits_unset_fields() -> None:
    """A draft turns into a request body that passes validation."""
    draft = ActivityDraft(
        claimId=CLAIM_ID,
        subject="Request the police report",
        activityType="document_request",
        dueDate="2026-11-20",
    )
    request = draft.to_request()
    assert set(request) == {"claimId", "subject", "activityType", "dueDate"}
    assert _check(request) == []


def test_drafting_model_rejects_what_the_validator_rejects() -> None:
    """The model refuses an unknown field and a wrongly cased activity type."""
    base = {
        "claimId": CLAIM_ID,
        "subject": "s",
        "activityType": "followup",
        "dueDate": "2026-11-20",
    }
    with pytest.raises(ValidationError):
        ActivityDraft.model_validate(base | {"colour": "red"})
    with pytest.raises(ValidationError):
        ActivityDraft.model_validate(base | {"activityType": "FollowUp"})
