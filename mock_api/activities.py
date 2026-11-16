"""In-memory activities for the mock API (lost when the server stops)."""

import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any

from contracts.releases import supports
from data_pack.loaders import component_schema

ACTIVITY_STATUSES: list[str] = component_schema("Activity")["properties"]["status"][
    "enum"
]
DUPLICATE_MESSAGE = (
    "This activity has already been created. Your approval was used once, so no second "
    "activity was made. Check the claim's activity list."
)


class DuplicateKeyError(Exception):
    """An Idempotency-Key that was already used to create an activity."""


class ActivityStore:
    """Creates and lists activities, and remembers which Idempotency-Keys were used."""

    def __init__(self, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._by_claim: dict[str, list[dict[str, Any]]] = {}
        self._keys: set[str] = set()
        self._counter = 0

    def has_key(self, key: str) -> bool:
        """Whether the key has already been used to create an activity."""
        with self._lock:
            return key in self._keys

    def create(
        self, claim: dict[str, Any], payload: dict[str, Any], release: str, key: str
    ) -> dict[str, Any]:
        """Create an activity, or raise DuplicateKeyError if the key was used before."""
        with self._lock:
            if key in self._keys:
                raise DuplicateKeyError(key)
            self._counter += 1
            now = self._clock()
            stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            # A release that predates the priority field silently ignores it (doc2 section 6).
            keeps_priority = "priority" in payload and supports(release, "priority")
            activity: dict[str, Any] = {
                "activityId": f"ACT-{now.year}-{self._counter:04d}",
                "claimId": claim["claimId"],
                "subject": payload["subject"],
                "activityType": payload["activityType"],
                "dueDate": payload["dueDate"],
                "status": "Open",
                "assignedUser": payload.get("assignedUser") or claim["assignedUser"],
                "priority": payload["priority"] if keeps_priority else "normal",
                "createdAt": stamp,
                "updatedAt": stamp,
            }
            if "notes" in payload:
                activity["notes"] = payload["notes"]
            self._by_claim.setdefault(claim["claimId"], []).append(activity)
            self._keys.add(key)
            return dict(activity)

    def list_for_claim(
        self, claim_id: str, status: str | None = None
    ) -> list[dict[str, Any]]:
        """A claim's activities, newest first, optionally only those with one status."""
        with self._lock:
            activities = list(reversed(self._by_claim.get(claim_id, [])))
        return [a for a in activities if status is None or a["status"] == status]
