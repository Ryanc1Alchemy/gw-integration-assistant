"""The interface the agent uses to create an approved activity, and the plain shapes it returns.

Nothing here imports FastMCP, httpx, the mock API or the approval secret. The graph only knows this
interface. The real creator holds the secret itself and makes the signed approval at the moment a
person approves, so neither the graph nor the language model ever sees the secret or the record.
"""

import uuid
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from assistant.activity_checker import Issue

CreationStatus = Literal["created", "duplicate", "refused", "failed"]

UNCERTAIN_MESSAGE = (
    "I couldn't confirm whether the activity was created. Check the claim's activity list. "
    "Approving again is safe: the same reference number stops a second activity being made."
)


@dataclass(frozen=True)
class CreationResult:
    """The outcome of one attempt to create an approved activity.

    * ``created``: the activity exists (``activity`` holds it as the API returned it).
    * ``duplicate``: this approval was already used, so no second activity was made.
    * ``refused``: the rules or the approval said no, so nothing was written.
    * ``failed``: the attempt did not finish; ``message`` says what is known.
    """

    status: CreationStatus
    activity: dict[str, Any] | None = None
    warnings: tuple[Issue, ...] = ()
    message: str = ""


def new_idempotency_key() -> str:
    """A fresh unique reference for one drafted activity, made when the draft is ready."""
    return str(uuid.uuid4())


@runtime_checkable
class ActivityCreator(Protocol):
    """Anything that can create one approved activity. Call it only after a person has approved."""

    async def create(
        self,
        claim_id: str,
        release: str,
        activity: dict[str, Any],
        idempotency_key: str,
    ) -> CreationResult:
        """Create the activity once. A repeat with the same key must not create a second one."""
