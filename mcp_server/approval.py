"""Signed approval records: the proof that a person approved one exact draft.

When the person clicks Approve, plain code (never the language model) calls ``issue_approval``.
The record is signed with ``APPROVAL_SECRET``, which the model never sees, so the model cannot
forge one. The signature covers the claim, the release, the exact draft, the Idempotency-Key and
the time, so changing any of them invalidates the approval. An approval is valid for ten minutes
from the moment it was issued.
"""

import hashlib
import hmac
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

APPROVAL_MAX_AGE = timedelta(minutes=10)
FUTURE_TOLERANCE = timedelta(seconds=30)
MIN_SECRET_LENGTH = 16
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_FIELDS = ("idempotency_key", "approved_at", "signature")


class ApprovalError(Exception):
    """An approval is missing, invalid or expired, so nothing may be written."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def new_idempotency_key() -> str:
    """A fresh unique ID for one drafted activity, made when the draft is made."""
    return str(uuid.uuid4())


def fingerprint(claim_id: str, release: str, activity: Mapping[str, Any]) -> str:
    """A hash of the claim, release and exact draft. Key order in the draft does not matter."""
    canonical = json.dumps(
        {"claimId": claim_id, "release": release, "activity": activity},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sign(secret: str, print_: str, idempotency_key: str, approved_at: str) -> str:
    """The signature over the draft's fingerprint, the key and the approval time."""
    message = f"{print_}|{idempotency_key}|{approved_at}".encode()
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def issue_approval(
    secret: str,
    claim_id: str,
    release: str,
    activity: Mapping[str, Any],
    idempotency_key: str,
    now: datetime | None = None,
) -> dict[str, str]:
    """Sign an approval for this exact draft. Call this only after a person has approved it."""
    approved_at = (now or datetime.now(UTC)).strftime(_TIME_FORMAT)
    signature = _sign(
        secret, fingerprint(claim_id, release, activity), idempotency_key, approved_at
    )
    return {
        "idempotency_key": idempotency_key,
        "approved_at": approved_at,
        "signature": signature,
    }


def verify_approval(
    secret: str,
    approval: Any,
    claim_id: str,
    release: str,
    activity: Mapping[str, Any],
    now: datetime,
) -> str:
    """Return the approval's Idempotency-Key if it is valid for this draft, else raise ApprovalError."""
    if not isinstance(approval, dict) or not approval:
        raise ApprovalError(
            "APPROVAL_REQUIRED",
            "No approval was provided, so nothing was created. A person must approve the draft first.",
        )
    if not all(
        isinstance(approval.get(name), str) and approval[name] for name in _FIELDS
    ):
        raise ApprovalError(
            "APPROVAL_INVALID",
            "The approval record is incomplete, so nothing was created.",
        )
    expected = _sign(
        secret,
        fingerprint(claim_id, release, activity),
        approval["idempotency_key"],
        approval["approved_at"],
    )
    if not hmac.compare_digest(expected.encode(), approval["signature"].encode()):
        raise ApprovalError(
            "APPROVAL_INVALID",
            "The approval does not match this draft, claim and release, so nothing was created. "
            "If the draft changed, it needs a new approval.",
        )
    try:
        approved_at = datetime.strptime(approval["approved_at"], _TIME_FORMAT).replace(
            tzinfo=UTC
        )
    except ValueError as exc:
        raise ApprovalError(
            "APPROVAL_INVALID", "The approval time could not be read."
        ) from exc
    age = now - approved_at
    if age > APPROVAL_MAX_AGE:
        minutes = int(APPROVAL_MAX_AGE.total_seconds() // 60)
        raise ApprovalError(
            "APPROVAL_EXPIRED",
            f"This approval has expired (approvals are valid for {minutes} minutes), so "
            "nothing was created. Please approve again.",
        )
    if age < -FUTURE_TOLERANCE:
        raise ApprovalError(
            "APPROVAL_INVALID",
            "The approval is dated in the future, so nothing was created.",
        )
    return approval["idempotency_key"]


def secret_from_env(environ: Mapping[str, str]) -> str:
    """Read APPROVAL_SECRET, naming the variable (never its value) if it is missing or too short."""
    secret = environ.get("APPROVAL_SECRET", "")
    if not secret:
        raise RuntimeError("Set APPROVAL_SECRET in .env (see .env.example).")
    if len(secret) < MIN_SECRET_LENGTH:
        raise RuntimeError(
            f"APPROVAL_SECRET must be at least {MIN_SECRET_LENGTH} characters long "
            "(see .env.example)."
        )
    return secret
