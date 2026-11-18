"""The releases the trainer lists in doc3, and how a requested release is resolved."""

import re
from functools import cache
from typing import Any

from data_pack.loaders import SupportedRelease, load_supported_releases

# The first release that supports each feature, from the trainer's version notes:
# doc2 section 6 (priority, document_request) and doc1 section 7 (reopenReason,
# totalIncurredLoss). A release before that version does not support the feature.
FEATURE_INTRODUCED_IN: dict[str, tuple[int, int]] = {
    "priority": (2023, 2),
    "document_request": (2022, 1),
    "reopenReason": (2024, 1),
    "totalIncurredLoss": (2023, 2),
}


class UnknownReleaseError(ValueError):
    """The requested release is not one the trainer lists."""


@cache
def supported_releases() -> tuple[SupportedRelease, ...]:
    """The releases from the trainer's supported-release table."""
    return tuple(load_supported_releases())


def release_names() -> list[str]:
    """The names of the supported releases, in the trainer's order."""
    return [item.release for item in supported_releases()]


def latest_release() -> str:
    """The release used when none is requested: the one doc3 marks as Current."""
    return next(
        item.release for item in supported_releases() if item.status == "Current"
    )


def resolve_release(requested: str | None) -> str:
    """Return the release to use. No release means the latest; an unknown one is an error."""
    if requested is None:
        return latest_release()
    name = requested.strip()
    if name in release_names():
        return name
    raise UnknownReleaseError(
        f"Unknown release {requested!r}. Supported releases: {', '.join(release_names())}."
    )


def _version(release: str) -> tuple[int, int]:
    """Read the year and number from a release name such as 'Kufri 2023.2'."""
    match = re.search(r"(\d{4})\.(\d+)$", release)
    if match is None:
        raise ValueError(f"Cannot read a version from release {release!r}.")
    return int(match[1]), int(match[2])


def supports(release: str, feature: str) -> bool:
    """Whether the release supports the feature, according to the trainer's version notes."""
    return _version(release) >= FEATURE_INTRODUCED_IN[feature]


# Every field of the trainer's Claim, Activity and ActivityCreate schemas (contracts/claimcenter_openapi.json),
# plus lossDescription, which the claims data has but the schema does not list. None means the field is in
# every release; a name means it only exists from the release that FEATURE_INTRODUCED_IN gives that feature.
# Anything that shows claim or activity data must go through fields_for_release, so a field a release
# does not have can never be shown. A test fails if a schema field is missing from this table.
FIELD_FEATURES: dict[str, dict[str, str | None]] = {
    "Claim": {
        "claimId": None,
        "claimNumber": None,
        "status": None,
        "assignedUser": None,
        "lossDate": None,
        "lossType": None,
        "insuredName": None,
        "insuredPolicy": None,
        "totalIncurredLoss": "totalIncurredLoss",
        "currency": None,  # the docs give no release for it, so it is in every release
        "reopenReason": "reopenReason",
        "notes": None,
        "createdAt": None,
        "updatedAt": None,
        "lossDescription": None,
    },
    "Activity": {
        "activityId": None,
        "claimId": None,
        "subject": None,
        "activityType": None,
        "dueDate": None,
        "status": None,
        "assignedUser": None,
        "priority": "priority",
        "notes": None,
        "createdAt": None,
        "updatedAt": None,
    },
    "ActivityCreate": {
        "claimId": None,
        "subject": None,
        "activityType": None,
        "dueDate": None,
        "assignedUser": None,
        "priority": "priority",
        "notes": None,
    },
}


class UnclassifiedFieldError(ValueError):
    """A record has a field that FIELD_FEATURES does not classify, so no release rule can be applied."""


def field_available(record_type: str, field: str, release: str) -> bool:
    """Whether the release has this field of a Claim, Activity or ActivityCreate."""
    try:
        feature = FIELD_FEATURES[record_type][field]
    except KeyError:
        raise UnclassifiedFieldError(
            f"{record_type} field {field!r} is not classified in FIELD_FEATURES."
        ) from None
    return feature is None or supports(release, feature)


def fields_for_release(
    record_type: str, record: dict[str, Any], release: str
) -> dict[str, Any]:
    """A copy of a claim or activity without the fields the release does not have.

    An unclassified field raises, so a new field cannot slip through unfiltered.
    """
    return {
        field: value
        for field, value in record.items()
        if field_available(record_type, field, release)
    }


def unavailable_fields(record_type: str, release: str) -> list[str]:
    """The fields of this record type that the release does not have, in table order."""
    return [
        field
        for field in FIELD_FEATURES[record_type]
        if not field_available(record_type, field, release)
    ]
