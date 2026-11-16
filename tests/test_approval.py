"""Tests for signed approval records."""

from datetime import UTC, datetime, timedelta

import pytest

from mcp_server.approval import (
    ApprovalError,
    _sign,
    fingerprint,
    issue_approval,
    new_idempotency_key,
    secret_from_env,
    verify_approval,
)

SECRET = "a-test-secret-that-is-long-enough"
NOW = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)
CLAIM = "CLM-2024-001"
RELEASE = "Kufri 2024.1"
KEY = "key-approval-1"
DRAFT = {
    "claimId": CLAIM,
    "subject": "Request the police report",
    "activityType": "followup",
    "dueDate": "2026-11-20",
}


def approval(at: datetime = NOW, **overrides) -> dict:
    """An approval for DRAFT, issued at the given time."""
    return issue_approval(
        overrides.get("secret", SECRET),
        overrides.get("claim_id", CLAIM),
        overrides.get("release", RELEASE),
        overrides.get("activity", DRAFT),
        overrides.get("key", KEY),
        at,
    )


def verify(record, now: datetime = NOW, **overrides) -> str:
    """Verify a record against DRAFT unless told otherwise."""
    return verify_approval(
        overrides.get("secret", SECRET),
        record,
        overrides.get("claim_id", CLAIM),
        overrides.get("release", RELEASE),
        overrides.get("activity", DRAFT),
        now,
    )


def refused(record, now: datetime = NOW, **overrides) -> ApprovalError:
    """Verify and return the error it raises."""
    with pytest.raises(ApprovalError) as raised:
        verify(record, now, **overrides)
    return raised.value


def test_an_issued_approval_verifies_and_returns_its_idempotency_key() -> None:
    """The round trip works and hands back the key for the write."""
    assert verify(approval()) == KEY


def test_an_approval_has_exactly_the_key_the_time_and_the_signature() -> None:
    """Nothing else is carried in the record."""
    record = approval()
    assert set(record) == {"idempotency_key", "approved_at", "signature"}
    assert record["approved_at"] == "2026-11-16T09:00:00Z"


def test_the_fingerprint_ignores_the_order_of_fields_in_the_draft() -> None:
    """The same draft written in a different order is the same draft."""
    shuffled = dict(reversed(list(DRAFT.items())))
    assert fingerprint(CLAIM, RELEASE, DRAFT) == fingerprint(CLAIM, RELEASE, shuffled)


@pytest.mark.parametrize(
    "change",
    [
        {"claim_id": "CLM-2024-002"},
        {"release": "Kufri 2023.1"},
        {"activity": DRAFT | {"subject": "Something else"}},
        {"activity": DRAFT | {"notes": "extra"}},
    ],
)
def test_the_fingerprint_changes_when_anything_it_covers_changes(change: dict) -> None:
    """Claim, release, any value and any extra field all change the fingerprint."""
    base = fingerprint(CLAIM, RELEASE, DRAFT)
    changed = fingerprint(
        change.get("claim_id", CLAIM),
        change.get("release", RELEASE),
        change.get("activity", DRAFT),
    )
    assert changed != base


@pytest.mark.parametrize(
    "change",
    [
        {"activity": DRAFT | {"subject": "Changed after approval"}},
        {"claim_id": "CLM-2024-003"},
        {"release": "Kufri 2023.2"},
        {"secret": "a-different-secret-of-sufficient-length"},
    ],
)
def test_an_approval_does_not_fit_a_changed_draft_claim_release_or_secret(
    change: dict,
) -> None:
    """Verifying against anything other than what was approved is refused as invalid."""
    error = refused(approval(), **change)
    assert error.code == "APPROVAL_INVALID"
    assert "nothing was created" in error.message


def test_a_changed_key_time_or_signature_is_refused() -> None:
    """Tampering with any field of the record breaks the signature."""
    original = approval()
    flipped = original["signature"][:-1] + (
        "0" if original["signature"][-1] != "0" else "1"
    )
    for tampered in (
        original | {"idempotency_key": "another-key"},
        original | {"approved_at": "2026-11-16T09:01:00Z"},
        original | {"signature": flipped},
    ):
        assert refused(tampered).code == "APPROVAL_INVALID"


@pytest.mark.parametrize("record", [None, "approved", 5, [], {}])
def test_a_missing_or_non_object_approval_is_required(record) -> None:
    """No usable approval at all gives APPROVAL_REQUIRED."""
    assert refused(record).code == "APPROVAL_REQUIRED"


@pytest.mark.parametrize(
    "broken",
    [
        {"idempotency_key": ""},
        {"approved_at": ""},
        {"signature": ""},
        {"signature": 123},
        {"idempotency_key": None},
    ],
)
def test_an_incomplete_approval_is_invalid(broken: dict) -> None:
    """Every field must be present and a non-empty string."""
    assert refused(approval() | broken).code == "APPROVAL_INVALID"


@pytest.mark.parametrize("field", ["idempotency_key", "approved_at", "signature"])
def test_a_missing_field_is_invalid(field: str) -> None:
    """Leaving any one field out is refused."""
    record = approval()
    del record[field]
    assert refused(record).code == "APPROVAL_INVALID"


def test_a_correctly_signed_but_unreadable_time_is_invalid() -> None:
    """Even a genuine signature cannot make a nonsense time acceptable."""
    odd = "yesterday afternoon"
    signature = _sign(SECRET, fingerprint(CLAIM, RELEASE, DRAFT), KEY, odd)
    record = {"idempotency_key": KEY, "approved_at": odd, "signature": signature}
    assert refused(record).code == "APPROVAL_INVALID"


def test_an_approval_is_valid_for_ten_minutes_and_not_a_second_longer() -> None:
    """The boundary: exactly ten minutes old still works, one second more is expired."""
    record = approval()
    assert verify(record, NOW + timedelta(minutes=10)) == KEY
    error = refused(record, NOW + timedelta(minutes=10, seconds=1))
    assert error.code == "APPROVAL_EXPIRED"
    assert "10 minutes" in error.message
    assert "approve again" in error.message.lower()
    assert "nothing was created" in error.message


def test_an_approval_dated_in_the_future_is_refused_beyond_a_small_tolerance() -> None:
    """A clock that differs by a few seconds is fine, but a far-future approval is not."""
    assert verify(approval(NOW + timedelta(seconds=30))) == KEY
    assert refused(approval(NOW + timedelta(seconds=31))).code == "APPROVAL_INVALID"


def test_approving_again_after_expiry_gives_a_working_approval_for_the_same_key() -> (
    None
):
    """The 'approve again' flow: a fresh approval for the same draft and key verifies."""
    expired_at = NOW + timedelta(minutes=30)
    assert refused(approval(), expired_at).code == "APPROVAL_EXPIRED"
    assert verify(approval(expired_at), expired_at) == KEY


def test_refusals_never_contain_the_secret_or_the_signature() -> None:
    """Error messages cannot leak what makes approvals unforgeable."""
    record = approval()
    messages = [
        refused(record, activity=DRAFT | {"subject": "x"}).message,
        refused(record, NOW + timedelta(hours=1)).message,
        refused({}).message,
    ]
    for message in messages:
        assert SECRET not in message
        assert record["signature"] not in message


def test_each_new_idempotency_key_is_different_and_non_empty() -> None:
    """Keys are unique, so two drafts never share one."""
    keys = {new_idempotency_key() for _ in range(200)}
    assert len(keys) == 200
    assert all(isinstance(key, str) and key for key in keys)


def test_the_secret_is_read_from_the_environment() -> None:
    """A long enough value is returned as it is."""
    assert secret_from_env({"APPROVAL_SECRET": SECRET}) == SECRET


def test_a_missing_secret_is_named_and_stops_startup() -> None:
    """The error says which variable to set."""
    with pytest.raises(RuntimeError, match="APPROVAL_SECRET"):
        secret_from_env({})


def test_a_short_secret_is_refused_without_repeating_it() -> None:
    """A weak secret is rejected, and the message does not show the value."""
    with pytest.raises(RuntimeError) as raised:
        secret_from_env({"APPROVAL_SECRET": "too-short"})
    assert "APPROVAL_SECRET" in str(raised.value)
    assert "16" in str(raised.value)
    assert "too-short" not in str(raised.value)
