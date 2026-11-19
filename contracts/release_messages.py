"""The plain sentences shown when a release does not have something (decision D22).

Only answer from what the selected release has. If it does not have the information, say so plainly.
Every sentence here is built by code from the field list in ``contracts/releases.py``: never by the
model, and never naming another release or saying which release introduced something. A sentence can
only be built for a field the selected release really lacks, so it can never be false.
"""

import re
from typing import Any

from contracts.releases import (
    FIELD_FEATURES,
    field_available,
    fields_for_release,
    unavailable_fields,
)

# What a person might type for each field that only some releases have. Whole phrases, never single
# words, so a status such as "Reopened" does not count as asking for the reopen reason. A test fails
# if a field that depends on a release has no phrases here.
FIELD_PHRASES: dict[str, tuple[str, ...]] = {
    "totalIncurredLoss": (
        "totalIncurredLoss",
        "total incurred loss",
        "total incurred",
        "incurred loss",
    ),
    "reopenReason": (
        "reopenReason",
        "reopen reason",
        "reopening reason",
        "reason for reopening",
        "reason for the reopening",
        "why it was reopened",
        "why was it reopened",
        "why the claim was reopened",
        "why was the claim reopened",
    ),
    "priority": ("priority", "urgent", "urgently", "urgency", "asap"),
}


def lacks_claim_fields(release: str) -> bool:
    """Whether the release is missing any claim field.

    On such a release the AI wording of the notes is not shown: the notes are the claim's own text and
    can describe something the release hides, so the page shows the facts and the original text only.
    """
    return bool(unavailable_fields("Claim", release))


def field_name(field: str) -> str:
    """A field name as plain words: reopenReason -> "reopen reason"."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", field).lower()


def _check_missing(record_type: str, field: str, release: str) -> None:
    """Refuse to say "not available" about a field the release does have."""
    if field_available(record_type, field, release):
        raise ValueError(f"{release} has the {record_type} field {field!r}.")


def claim_field_message(field: str, release: str) -> str:
    """The sentence for a claim field the release does not have."""
    _check_missing("Claim", field, release)
    return f"The {field_name(field)} isn't available in {release}, so it can't be shown for this release."


def activity_field_message(field: str, release: str) -> str:
    """The sentence for an activity field the release does not have."""
    _check_missing("ActivityCreate", field, release)
    name = field_name(field)
    return f"{name[0].upper()}{name[1:]} isn't available in {release}, so it won't be applied to this activity."


def no_documentation_message(release: str) -> str:
    """The sentence for a documentation question on a release that has no documentation."""
    return (
        f"There's no documentation for {release}, so I can't answer this. I won't use another "
        f"release's documentation, because it may not apply to {release}."
    )


def _pattern(phrase: str) -> re.Pattern[str]:
    """A phrase as a pattern: spaces may be spaces, dashes or underscores, and it must stand alone."""
    body = r"[\s_-]+".join(re.escape(word) for word in phrase.lower().split())
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


def requested_unavailable(record_type: str, text: str, release: str) -> list[str]:
    """The fields of this record type that the person named and the release does not have."""
    lowered = text.lower()
    return [
        field
        for field in unavailable_fields(record_type, release)
        if any(_pattern(phrase).search(lowered) for phrase in FIELD_PHRASES[field])
    ]


def drop_unavailable_request_fields(
    payload: dict[str, Any], release: str
) -> tuple[dict[str, Any], list[str]]:
    """The activity request without the fields the release does not have, and the fields dropped.

    Used on the draft before it is checked, so the check, the approval that is signed and the request
    sent to the API all describe exactly the same thing.
    """
    kept = fields_for_release("ActivityCreate", payload, release)
    return kept, [field for field in payload if field not in kept]


def fields_that_need_phrases() -> list[str]:
    """Every field that depends on a release, for the test that keeps FIELD_PHRASES complete."""
    return sorted(
        {
            field
            for fields in FIELD_FEATURES.values()
            for field, feature in fields.items()
            if feature is not None
        }
    )
