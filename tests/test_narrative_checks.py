"""Proof that the model's one sentence is checked fairly: natural retellings pass, inventions fail.

The sentence is checked against the free-text fields only (the same fields the model was shown), so it
must not repeat facts that code already shows, such as the status, the amount or a person's name.
No model is called.
"""

from typing import Any

import pytest

from assistant.claims import check_summary, narrative_fields
from data_pack.loaders import DATA_DIR, load_json

CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
C1, C2, C3 = CLAIMS

GOOD: list[tuple[str, dict[str, Any], str]] = [
    (
        "c1-collision",
        C1,
        "A rear-end collision on the A1 motorway near Pitesti involved a third-party vehicle "
        "(B-44-XYZ). Airbags deployed, there was no personal injury at the scene, and the vehicle "
        "was towed to AutoFix Bucharest.",
    ),
    (
        "c1-appointment",
        C1,
        "The insured was contacted the same day, and a damage assessment appointment is booked for "
        "18/09/2024 at AutoFix Bucharest.",
    ),
    (
        "c1-short",
        C1,
        "After a rear-end collision near Pitesti, the vehicle was towed to AutoFix Bucharest, where "
        "an assessment is booked for 18/09/2024.",
    ),
    (
        "c1-injury",
        C1,
        "No personal injury was reported at the scene of the collision, and the airbags deployed.",
    ),
    (
        "c2-flood",
        C2,
        "A burst water pipe on the second floor flooded the server room, damaging approximately 12 "
        "servers and network switches beyond repair.",
    ),
    (
        "c2-building",
        C2,
        "Building damage was limited to floor and ceiling tiles.",
    ),
    (
        "c2-settlement",
        C2,
        "A final settlement was agreed with the insured on 10/09/2024, a payment of EUR 18,500 was "
        "issued by bank transfer, and the claim was closed on 12/09/2024.",
    ),
    (
        "c2-short",
        C2,
        "Flooding in the server room followed a burst pipe, and the final settlement was paid by "
        "bank transfer.",
    ),
    (
        "c3-incident",
        C3,
        "A third-party claimant slipped on a wet floor at Popescu Consulting in Bucharest, and the "
        "claim was first settled for EUR 2,200.",
    ),
    (
        "c3-reopen",
        C3,
        "The claim was reopened on 02/10/2024 after the claimant submitted a specialist orthopaedic "
        "report dated 28/09/2024 documenting a previously undiagnosed lumbar disc injury.",
    ),
    (
        "c3-counsel",
        C3,
        "Legal counsel for the claimant requested a revised settlement assessment, and an independent "
        "medical examination is scheduled for 25/10/2024.",
    ),
    (
        "c3-reassigned",
        C3,
        "The claim was reassigned to adj_jones for review following new medical evidence.",
    ),
]

BAD: list[tuple[str, dict[str, Any], str, str]] = [
    (
        "c1-assignee",
        C1,
        "The claim is assigned to adj_smith.",
        "adj_smith",
    ),
    ("c1-insured-name", C1, "Maria Ionescu was contacted the same day.", "Maria"),
    ("c1-status", C1, "The claim is Open.", "open"),
    ("c1-amount", C1, "The loss is 4,200 EUR.", "4200"),
    ("c1-wrong-place", C1, "The collision was near Cluj.", "Cluj"),
    ("c1-date", C1, "The appointment is on 19/09/2024.", "19/09/2024"),
    ("c1-date-order", C1, "The appointment is on 09/18/2024.", "09/18/2024"),
    ("c1-count", C1, "Three witnesses saw the collision.", "three"),
    ("c1-advice", C1, "The insured should call the garage.", "should"),
    ("c2-status", C2, "The claim is reopened.", "reopened"),
    ("c2-amount", C2, "A payment of EUR 19,500 was issued.", "19500"),
    ("c2-servers", C2, "About 20 servers were damaged.", "20"),
    ("c3-closed", C3, "The claim was closed on 02/10/2024.", "closed"),
    ("c3-person", C3, "The claim was reassigned to adj_smith.", "adj_smith"),
    ("c3-prediction", C3, "The settlement is likely to increase.", "likely"),
]


@pytest.mark.parametrize(
    ("claim", "text"),
    [(claim, text) for _, claim, text in GOOD],
    ids=[case_id for case_id, _, _ in GOOD],
)
def test_a_natural_retelling_of_the_notes_is_accepted(
    claim: dict[str, Any], text: str
) -> None:
    assert check_summary(text, narrative_fields(claim)) == []


@pytest.mark.parametrize(
    ("claim", "text", "named"),
    [(claim, text, named) for _, claim, text, named in BAD],
    ids=[case_id for case_id, _, _, _ in BAD],
)
def test_a_retelling_that_adds_something_not_in_the_notes_is_rejected_and_named(
    claim: dict[str, Any], text: str, named: str
) -> None:
    problems = check_summary(text, narrative_fields(claim))
    assert problems, text
    assert named in " ".join(problems)


def test_every_claim_has_at_least_four_good_retellings() -> None:
    for claim in CLAIMS:
        count = sum(1 for _, c, _ in GOOD if c is claim)
        assert count >= 4, claim["claimId"]
