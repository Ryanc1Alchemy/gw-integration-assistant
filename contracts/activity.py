"""Deterministic validation of an activity draft (R3).

No language model is involved. The rules come from the trainer's ActivityCreate schema
(read from the trainer's OpenAPI file) and from the validation rules in doc2. Every problem
is reported at once, in the error format described in doc3.

Dates are written ``YYYY-MM-DD`` in the API, as the trainer requires. Messages show dates
in UK format (DD/MM/YYYY) for people.
"""

import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaError
from pydantic import BaseModel, ConfigDict, Field

from data_pack.loaders import component_schema

ACTIVITY_SCHEMA: dict[str, Any] = component_schema("ActivityCreate")
BODY = "(body)"

_VALIDATOR = Draft202012Validator(ACTIVITY_SCHEMA)
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TOO_LONG_CODES = {"subject": "SUBJECT_TOO_LONG", "notes": "NOTES_TOO_LONG"}
OPEN_STATES = ("Open", "Reopened")
# The trainer's own advice for a closed claim (doc2, the 409 row). It is right for someone calling the API, so the API
# and the validation tool keep it as written. The assistant's chat cards leave it out: the assistant cannot reopen a claim.
REOPEN_HINT = " Reopen the claim first, then create the activity."


class ValidationIssue(BaseModel):
    """One problem found in a draft, in the shape of doc3's ``errors[]`` entries."""

    field: str
    code: str
    message: str


class ActivityDraft(BaseModel):
    """The shape the language model fills in when drafting an activity.

    It mirrors the trainer's ActivityCreate schema. It is not used to validate: the checks
    in ``validate_activity`` are the authority, and a test keeps the two in step.
    """

    model_config = ConfigDict(extra="forbid")

    claimId: str
    subject: str = Field(min_length=1, max_length=120)
    activityType: Literal["inspection", "followup", "document_request"]
    dueDate: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    assignedUser: str | None = None
    priority: Literal["low", "normal", "high"] | None = None
    notes: str | None = Field(default=None, max_length=500)

    def to_request(self) -> dict[str, Any]:
        """Return the request body, leaving out fields the draft did not set."""
        return self.model_dump(exclude_none=True)


def _uk(day: date) -> str:
    """Format a date the UK way, for messages shown to people."""
    return day.strftime("%d/%m/%Y")


def _required_issues(payload: dict[str, Any]) -> list[ValidationIssue]:
    """Report each required field that is missing."""
    return [
        ValidationIssue(
            field=name,
            code="REQUIRED_FIELD",
            message=f"{name} is required but was not provided.",
        )
        for name in ACTIVITY_SCHEMA["required"]
        if name not in payload
    ]


def _issue_for(field: str, error: SchemaError) -> ValidationIssue:
    """Turn one schema error into a plain-English issue."""
    value = error.instance
    limit = error.validator_value
    match error.validator:
        case "type":
            return ValidationIssue(
                field=field,
                code="INVALID_TYPE",
                message=f"{field} must be text, but a {type(value).__name__} was sent.",
            )
        case "enum":
            allowed = ", ".join(limit)
            codes = {
                "activityType": "INVALID_ACTIVITY_TYPE",
                "priority": "INVALID_PRIORITY",
            }
            note = " (case-sensitive)" if field == "activityType" else ""
            return ValidationIssue(
                field=field,
                code=codes.get(field, "INVALID_VALUE"),
                message=f"{field} must be exactly one of: {allowed}{note}. You sent {value!r}.",
            )
        case "minLength":
            return ValidationIssue(
                field=field,
                code="SUBJECT_EMPTY" if field == "subject" else "TOO_SHORT",
                message=f"{field} cannot be empty.",
            )
        case "maxLength":
            hint = (
                " The real server would silently cut it off, so shorten it first."
                if field == "subject"
                else ""
            )
            return ValidationIssue(
                field=field,
                code=_TOO_LONG_CODES.get(field, "TOO_LONG"),
                message=f"{field} is {len(value)} characters; the limit is {limit}.{hint}",
            )
        case _:
            return ValidationIssue(
                field=field, code="INVALID_VALUE", message=error.message
            )


def _schema_issues(payload: dict[str, Any]) -> list[ValidationIssue]:
    """Check types, allowed values and length limits against the trainer's schema."""
    errors = sorted(
        (
            error
            for error in _VALIDATOR.iter_errors(payload)
            if error.validator != "required"
        ),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    return [
        _issue_for(str(error.absolute_path[0]) if error.absolute_path else BODY, error)
        for error in errors
    ]


def _unsupported_issues(payload: dict[str, Any]) -> list[ValidationIssue]:
    """Reject any field the trainer's schema does not define (R3)."""
    supported = list(ACTIVITY_SCHEMA["properties"])
    return [
        ValidationIssue(
            field=str(key),
            code="UNSUPPORTED_FIELD",
            message=f"{key!r} is not a supported field. Supported fields: {', '.join(supported)}.",
        )
        for key in payload
        if key not in ACTIVITY_SCHEMA["properties"]
    ]


def _claim_id_issues(payload: dict[str, Any], claim_id: str) -> list[ValidationIssue]:
    """The claim ID in the body must match the claim in the URL."""
    sent = payload.get("claimId")
    if isinstance(sent, str) and sent != claim_id:
        return [
            ValidationIssue(
                field="claimId",
                code="CLAIM_ID_MISMATCH",
                message=f"claimId {sent!r} does not match the claim in the URL ({claim_id!r}).",
            )
        ]
    return []


def _due_date_issues(payload: dict[str, Any], today: date) -> list[ValidationIssue]:
    """The due date must be YYYY-MM-DD, a real date, and today or later (UTC)."""
    value = payload.get("dueDate")
    if not isinstance(value, str):
        return []  # a missing or wrongly typed value is reported by the earlier checks
    bad_format = ValidationIssue(
        field="dueDate",
        code="INVALID_DATE_FORMAT",
        message=f"dueDate must be written as YYYY-MM-DD, for example 2026-11-20. You sent {value!r}.",
    )
    if not _DATE_PATTERN.match(value):
        return [bad_format]
    try:
        due = date.fromisoformat(value)
    except ValueError:
        return [bad_format]
    if due < today:
        return [
            ValidationIssue(
                field="dueDate",
                code="PAST_DATE",
                message=(
                    "dueDate must be today or a future date. "
                    f"{_uk(due)} has already passed (today is {_uk(today)})."
                ),
            )
        ]
    return []


def validate_activity(
    payload: Any, claim_id: str, today: date | None = None
) -> list[ValidationIssue]:
    """Check a drafted activity and return every problem found (an empty list means valid).

    Args:
        payload: The request body as parsed JSON.
        claim_id: The claim the activity is being added to (the URL's claim ID).
        today: Today's date in UTC. Tests pass a fixed date; leave it out to use the real one.
    """
    if not isinstance(payload, dict):
        return [
            ValidationIssue(
                field=BODY,
                code="INVALID_TYPE",
                message="The request body must be a JSON object.",
            )
        ]
    today = today or datetime.now(UTC).date()
    return [
        *_required_issues(payload),
        *_schema_issues(payload),
        *_unsupported_issues(payload),
        *_claim_id_issues(payload, claim_id),
        *_due_date_issues(payload, today),
    ]


def claim_status_issue(claim_id: str, status: str) -> ValidationIssue | None:
    """Activities can only be added to an Open or Reopened claim (doc2, validation rule 1)."""
    if status in OPEN_STATES:
        return None
    closed = status == "Closed"
    hint = REOPEN_HINT if closed else ""
    return ValidationIssue(
        field="claimId",
        code="CLAIM_CLOSED" if closed else "CLAIM_NOT_OPEN",
        message=(
            f"Claim {claim_id} is {status}, so no new activities can be added. "
            f"Activities need an Open or Reopened claim.{hint}"
        ),
    )


def error_body(
    issues: list[ValidationIssue], claim_id: str, now: datetime | None = None
) -> dict[str, Any]:
    """Build doc3's standard 400 error body for a list of issues."""
    moment = now or datetime.now(UTC)
    return {
        "timestamp": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": 400,
        "error": "Bad Request",
        "errors": [issue.model_dump() for issue in issues],
        "path": f"/claims/{claim_id}/activities",
    }
