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


# What a person might type for EVERY claim field in the facts table, so a specific question can be answered
# with just that field (see ``requested_claim_fields``). The two fields that depend on a release reuse the
# phrases above, so each phrase list exists once. Whole phrases where a single word would be ambiguous.
CLAIM_FIELD_PHRASES: dict[str, tuple[str, ...]] = {
    "claimId": ("claimId", "claim id", "claim identifier"),
    "claimNumber": ("claimNumber", "claim number", "claim no"),
    "status": ("status", "current status"),
    "assignedUser": (
        "assignedUser",
        "assigned",
        "adjuster",
        "handler",
        "handled by",
        "who is handling",
        "who handles",
    ),
    "lossType": ("lossType", "loss type", "type of loss", "kind of loss"),
    "lossDate": (
        "lossDate",
        "loss date",
        "date of loss",
        "date of the loss",
        "when did it happen",
        "when did it occur",
        "when did the loss happen",
        "when did the loss occur",
    ),
    "insuredName": (
        "insuredName",
        "insured",
        "insured person",
        "policyholder",
        "policy holder",
    ),
    "insuredPolicy": ("insuredPolicy", "insured policy", "policy", "policy number"),
    "totalIncurredLoss": FIELD_PHRASES["totalIncurredLoss"],
    "reopenReason": FIELD_PHRASES["reopenReason"],
    "createdAt": ("createdAt", "created", "creation date", "opened"),
    "updatedAt": (
        "updatedAt",
        "updated",
        "last updated",
        "last modified",
        "last changed",
    ),
}

# Words that mean the person wants the whole claim explained, not one detail.
SUMMARY_PHRASES = (
    "summarise",
    "summarize",
    "summary",
    "overview",
    "tell me about",
    "understanding",
    "explain the claim",
)


def asks_for_summary(text: str) -> bool:
    """Whether the message uses a word that asks for the whole claim to be summarised."""
    lowered = text.lower()
    return any(_pattern(phrase).search(lowered) for phrase in SUMMARY_PHRASES)


def requested_claim_fields(text: str) -> list[str]:
    """The claim fields the person named, in the order they asked, each once.

    Code reads the person's own words; the model plays no part. When one phrase sits inside a longer
    phrase for another field ("policy" inside "policy holder"), only the longer one counts.
    """
    lowered = text.lower()
    found: list[tuple[int, int, str]] = []  # (start, end, field)
    for field, phrases in CLAIM_FIELD_PHRASES.items():
        for phrase in phrases:
            for match in _pattern(phrase).finditer(lowered):
                found.append((match.start(), match.end(), field))
    kept = [
        item
        for item in found
        if not any(
            other[2] != item[2]
            and other[0] <= item[0]
            and item[1] <= other[1]
            and (other[1] - other[0]) > (item[1] - item[0])
            for other in found
        )
    ]
    fields: list[str] = []
    for _, _, field in sorted(kept):
        if field not in fields:
            fields.append(field)
    return fields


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
