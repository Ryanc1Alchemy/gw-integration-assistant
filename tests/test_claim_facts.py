"""Tests that the claim's facts are built by code, under fixed labels, and can never be crossed.

These are the answer to "don't mislead me": who a claim is assigned to, who the insured is, the status,
the amount and the dates come straight from their own fields. No model is involved, so none is used here.
"""

from typing import Any

import pytest

from assistant.claims import (
    AI_SUMMARY_LABEL,
    FACTS_SUMMARY_LABEL,
    Fact,
    claim_facts,
    claim_summary_sentence,
    narrative_fields,
    render_claim,
)
from data_pack.loaders import DATA_DIR, load_json

CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
C1, C2, C3 = CLAIMS

# Written by hand, independently of the code: the field behind each label.
LABEL_TO_FIELD = {
    "Claim": "claimId",
    "Claim number": "claimNumber",
    "Status": "status",
    "Assigned to": "assignedUser",
    "Loss type": "lossType",
    "Insured": "insuredName",
    "Policy": "insuredPolicy",
    "Reopen reason": "reopenReason",
}
DATE_LABELS = {
    "Loss date": "lossDate",
    "Created": "createdAt",
    "Last updated": "updatedAt",
}


def as_dict(facts: list[Fact]) -> dict[str, str]:
    return {fact.label: fact.value for fact in facts}


def test_claim_one_gives_exactly_these_labelled_facts_in_this_order() -> None:
    assert [(f.label, f.value) for f in claim_facts(C1)] == [
        ("Claim", "CLM-2024-001"),
        ("Claim number", "00123456"),
        ("Status", "Open"),
        ("Assigned to", "adj_jones"),
        ("Loss type", "Auto"),
        ("Loss date", "15/09/2024"),
        ("Insured", "Maria Ionescu"),
        ("Policy", "POL-AUTO-77821"),
        ("Total incurred loss", "4,200.00 EUR"),
        ("Created", "15/09/2024"),
        ("Last updated", "16/09/2024"),
    ]


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda claim: claim["claimId"])
def test_every_fact_comes_from_its_own_field(claim: dict[str, Any]) -> None:
    """Each label holds its own field's value and no other field's, for all three claims."""
    facts = as_dict(claim_facts(claim))
    for label, field in LABEL_TO_FIELD.items():
        if claim[field] is None:
            assert label not in facts
        else:
            assert facts[label] == claim[field], label
    for label, field in DATE_LABELS.items():
        year, month, day = claim[field][:10].split("-")
        assert facts[label] == f"{day}/{month}/{year}", label
    amount = f"{claim['totalIncurredLoss']:,.2f} {claim['currency']}"
    assert facts["Total incurred loss"] == amount


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda claim: claim["claimId"])
def test_no_two_labels_share_a_name_or_id_value(claim: dict[str, Any]) -> None:
    """Swap-proof: a person, ID or status value sits under exactly one label."""
    facts = claim_facts(claim)
    named = [f.value for f in facts if f.label in LABEL_TO_FIELD]
    assert len(facts) == len({f.label for f in facts})
    # CLM-2024-003 is assigned to and reassigned to adj_jones, but only one label may hold it.
    assert sum(value == claim["assignedUser"] for value in named) == 1
    assert sum(value == claim["insuredName"] for value in named) == 1


def test_a_value_swapped_in_the_claim_follows_its_own_label() -> None:
    """If the data swapped the adjuster and the insured, each fact would still sit under its label."""
    swapped = C1 | {
        "assignedUser": C1["insuredName"],
        "insuredName": C1["assignedUser"],
    }
    facts = as_dict(claim_facts(swapped))
    assert facts["Assigned to"] == "Maria Ionescu" and facts["Insured"] == "adj_jones"


def test_the_reopen_reason_is_shown_only_when_there_is_one() -> None:
    assert "Reopen reason" not in as_dict(claim_facts(C1))
    assert "Reopen reason" not in as_dict(claim_facts(C2))
    assert as_dict(claim_facts(C3))["Reopen reason"] == C3["reopenReason"]


@pytest.mark.parametrize(
    ("claim", "amount"),
    [(C1, "4,200.00 EUR"), (C2, "18,500.00 EUR"), (C3, "7,800.00 EUR")],
)
def test_the_amount_is_shown_with_its_own_currency(
    claim: dict[str, Any], amount: str
) -> None:
    assert as_dict(claim_facts(claim))["Total incurred loss"] == amount


def test_an_amount_with_no_currency_is_shown_without_inventing_one() -> None:
    claim = {k: v for k, v in C1.items() if k != "currency"}
    assert as_dict(claim_facts(claim))["Total incurred loss"] == "4,200.00"


def test_a_field_the_labels_do_not_know_is_still_shown_under_its_own_name() -> None:
    facts = as_dict(claim_facts(C1 | {"newApiField": "x", "emptyField": None}))
    assert facts["newApiField"] == "x" and "emptyField" not in facts


def test_the_free_text_is_not_a_fact_and_the_currency_is_not_a_separate_fact() -> None:
    labels = as_dict(claim_facts(C1))
    values = " ".join(labels.values())
    assert C1["lossDescription"] not in values and C1["notes"] not in values
    assert "currency" not in labels and "lossDescription" not in labels


def test_the_model_may_retell_only_the_free_text_fields() -> None:
    assert set(narrative_fields(C1)) == {"lossDescription", "notes"}
    assert set(narrative_fields(C3)) == {"lossDescription", "notes", "reopenReason"}
    for sensitive in ("insuredName", "assignedUser", "totalIncurredLoss", "status"):
        assert sensitive not in narrative_fields(C1)


def test_the_reply_lists_the_facts_then_the_wording_then_the_original_text() -> None:
    text = render_claim(C1, claim_facts(C1), "A retelling.")
    assert (
        text.index("Facts from the claim record:")
        < text.index("- Assigned to: adj_jones")
        < text.index(AI_SUMMARY_LABEL)
        < text.index("A retelling.")
        < text.index("Original text:")
        < text.index(f"- Notes: {C1['notes']}")
    )
    assert f"- Loss description: {C1['lossDescription']}" in text


def test_a_reply_without_ai_wording_shows_the_sentence_from_the_facts() -> None:
    summary = claim_summary_sentence(C1)
    text = render_claim(C1, claim_facts(C1), None, None, summary)
    assert (
        FACTS_SUMMARY_LABEL in text and summary in text and AI_SUMMARY_LABEL not in text
    )
    assert "No AI" not in text  # no "no AI" message any more
    assert "- Status: Open" in text and "Original text:" in text
