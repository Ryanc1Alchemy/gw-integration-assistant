"""Release-aware checks for an activity draft, from the trainer's version notes.

A release that predates a feature handles it in one of two ways, and doc2 section 6 says which:
a ``priority`` sent to a release before 2023.2 is silently ignored (a warning here), and a
``document_request`` sent to a release before 2022.1 is rejected with a 400 (an error here).
"""

from typing import Any

from contracts.activity import ACTIVITY_SCHEMA, ValidationIssue
from contracts.releases import FEATURE_INTRODUCED_IN, supports


def _since(feature: str) -> str:
    """The release that introduced a feature, as a name such as 'Kufri 2023.2'."""
    year, number = FEATURE_INTRODUCED_IN[feature]
    return f"Kufri {year}.{number}"


def release_issues(
    payload: dict[str, Any], release: str
) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    """Return (errors, warnings) for fields the selected release does not support.

    Only values that are otherwise valid are checked, so a mistake such as an invalid priority
    is reported once, by the normal validation, and not again here.
    """
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    priorities = ACTIVITY_SCHEMA["properties"]["priority"]["enum"]
    if payload.get("priority") in priorities and not supports(release, "priority"):
        warnings.append(
            ValidationIssue(
                field="priority",
                code="PRIORITY_IGNORED",
                message=(
                    f"{release} predates the priority field (introduced in "
                    f"{_since('priority')}), so the server will ignore it and use the default."
                ),
            )
        )
    if payload.get("activityType") == "document_request" and not supports(
        release, "document_request"
    ):
        errors.append(
            ValidationIssue(
                field="activityType",
                code="ACTIVITY_TYPE_NOT_SUPPORTED",
                message=(
                    f"{release} predates the document_request activity type (introduced in "
                    f"{_since('document_request')}), so the server would reject it."
                ),
            )
        )
    return errors, warnings
