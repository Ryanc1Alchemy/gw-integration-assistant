"""Load the golden cases from ``tests/golden/cases.json`` as typed objects.

The same file is read by the unit tests, so there is one list of cases and two ways to run it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CASES_PATH = Path(__file__).resolve().parents[1] / "tests" / "golden" / "cases.json"
REQUIRED_KEYS = {
    "id",
    "criterion",
    "outcome",
    "runner",
    "title",
    "release",
    "input",
    "expect",
}


@dataclass(frozen=True)
class Case:
    """One golden case: what to do, on which release, and what must be true afterwards."""

    id: str
    criterion: str
    outcome: str  # "pass" or "safe_failure"
    runner: str  # "deterministic", "mock_api" or "agent"
    title: str
    release: str
    input: dict[str, Any]
    expect: dict[str, Any]

    @property
    def needs_model(self) -> bool:
        """Whether the case needs the language model (only the agent cases do)."""
        return self.runner == "agent"


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """Read every case, refusing a case that is missing a field."""
    raw = json.loads(path.read_text(encoding="utf-8"))["cases"]
    cases = []
    for item in raw:
        missing = REQUIRED_KEYS - set(item)
        if missing:
            raise ValueError(
                f"Golden case {item.get('id', '?')} is missing {sorted(missing)}."
            )
        cases.append(Case(**{key: item[key] for key in REQUIRED_KEYS}))
    return cases
