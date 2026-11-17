"""Proof that the claim-summary checks work as the demo needs.

Two corpora, written the way a model phrases things:
* GOOD summaries for each trainer claim. Every one must pass, so a good answer is not rejected.
* BAD summaries that each invent exactly one thing. Every one must be rejected, with feedback that
  names the problem.

No model is called. The rules are plain code, so these tests are fast and exact.
"""

from typing import Any

import pytest

from assistant.claims import check_summary
from data_pack.loaders import DATA_DIR, load_json

CLAIMS: list[dict[str, Any]] = load_json(DATA_DIR / "claims.json")
C1, C2, C3 = CLAIMS

GOOD: list[tuple[str, dict[str, Any], str]] = [
    # ---- CLM-2024-001: Open, Auto, adj_jones, 4,200 EUR ----
    (
        "c1-plain",
        C1,
        "Claim CLM-2024-001 (claim number 00123456) is Open and assigned to adj_jones. The loss was an "
        "Auto rear-end collision on 15/09/2024, with a total incurred loss of 4,200 EUR.",
    ),
    (
        "c1-insured",
        C1,
        "Maria Ionescu's auto policy POL-AUTO-77821 has an open claim for a rear-end collision on the "
        "A1 motorway near Pitesti. The incurred loss so far is EUR 4,200.",
    ),
    (
        "c1-scene",
        C1,
        "The insured, Maria Ionescu, reported a rear-end collision on 15/09/2024. A third-party vehicle "
        "(B-44-XYZ) was involved, airbags deployed, and no personal injury was reported at the scene.",
    ),
    (
        "c1-repair",
        C1,
        "The vehicle was towed to AutoFix Bucharest. A damage assessment appointment is booked for "
        "18/09/2024 at AutoFix Bucharest, and the insured was contacted on the day of the loss.",
    ),
    (
        "c1-dates",
        C1,
        "Claim CLM-2024-001 was created on 15/09/2024 and last updated on 16/09/2024. Its status is "
        "Open and the loss type is Auto.",
    ),
    (
        "c1-amount",
        C1,
        "This open Auto claim for 4200.00 EUR is assigned to adj_jones. The insured was contacted the "
        "same day.",
    ),
    (
        "c1-euros",
        C1,
        "The total incurred loss is 4,200 euros, and the claim is open.",
    ),
    # ---- CLM-2024-002: Closed, Property, adj_smith, 18,500 EUR ----
    (
        "c2-plain",
        C2,
        "Claim CLM-2024-002 is Closed. Tech Solutions SRL had a property loss on 03/08/2024 totalling "
        "18,500 EUR.",
    ),
    (
        "c2-damage",
        C2,
        "A burst water pipe on the second floor flooded the server room, and approximately 12 servers "
        "and network switches were damaged beyond repair.",
    ),
    (
        "c2-settlement",
        C2,
        "A final settlement was agreed with the insured on 10/09/2024. A payment of EUR 18,500 was "
        "issued by bank transfer, and the claim was closed on 12/09/2024.",
    ),
    (
        "c2-adjuster",
        C2,
        "The claim is assigned to adj_smith and was last updated on 12/09/2024.",
    ),
    (
        "c2-structure",
        C2,
        "Structural damage was limited to floor and ceiling tiles. The policy is POL-PROP-44512.",
    ),
    (
        "c2-numbers",
        C2,
        "Claim 00123457 for Tech Solutions SRL was created on 03/08/2024 and closed on 12/09/2024, "
        "with a total incurred loss of 18500.00 EUR.",
    ),
    # ---- CLM-2024-003: Reopened, Liability, adj_jones, 7,800 EUR ----
    (
        "c3-plain",
        C3,
        "Claim CLM-2024-003 is Reopened and assigned to adj_jones. Alexandru Popescu's liability claim "
        "has a total incurred loss of 7,800 EUR.",
    ),
    (
        "c3-incident",
        C3,
        "A third-party claimant slipped on a wet floor at Popescu Consulting, Str. Victoriei 12, "
        "Bucharest, on 22/07/2024. The claim was first settled for EUR 2,200.",
    ),
    (
        "c3-reopen",
        C3,
        "The claim was reopened on 02/10/2024 after new medical evidence was received. An independent "
        "medical examination is scheduled for 25/10/2024.",
    ),
    (
        "c3-report",
        C3,
        "A specialist orthopaedic report dated 28/09/2024 documented a previously undiagnosed lumbar "
        "disc injury, and legal counsel for the claimant requested a revised settlement assessment.",
    ),
    (
        "c3-labels",
        C3,
        "The status is Reopened. Loss type is Liability, and the policy is POL-LIAB-99043.",
    ),
    (
        "c3-history",
        C3,
        "The initial medical report cited a minor soft-tissue injury, and the claim was initially "
        "settled for 2,200 EUR before being reopened.",
    ),
    (
        "c3-reassigned",
        C3,
        "The claim was reassigned to adj_jones for review and last updated on 02/10/2024.",
    ),
]

# (id, claim, summary, text the feedback must contain). Each summary invents exactly one thing.
BAD: list[tuple[str, dict[str, Any], str, str]] = [
    ("c1-status-closed", C1, "Claim CLM-2024-001 is Closed.", "closed"),
    ("c1-status-reopened", C1, "The claim has been Reopened.", "reopened"),
    ("c1-loss-type", C1, "This is a Property claim.", "property"),
    ("c1-currency-code", C1, "The total incurred loss is 4,200 USD.", "usd"),
    ("c1-currency-symbol", C1, "The total incurred loss is $4,200.", "$"),
    ("c1-wrong-surname", C1, "The insured, Maria Popescu, was contacted.", "Popescu"),
    ("c1-wrong-place", C1, "The collision was on the A1 near Cluj.", "Cluj"),
    ("c1-wrong-adjuster", C1, "It is assigned to adj_smith.", "adj_smith"),
    ("c1-wrong-policy", C1, "The policy is POL-AUTO-99999.", "POL-AUTO-99999"),
    ("c1-wrong-policy-letters", C1, "The policy is POL-LIAB-77821.", "POL-LIAB-77821"),
    ("c1-wrong-claim-id", C1, "This relates to claim CLM-2024-002.", "CLM-2024-002"),
    ("c1-date-order", C1, "The loss happened on 09/15/2024.", "09/15/2024"),
    ("c1-date-invented", C1, "The loss happened on 20/09/2024.", "20/09/2024"),
    ("c1-date-written", C1, "The loss happened on 15 October 2024.", "15 October 2024"),
    ("c1-date-iso", C1, "The loss happened on 2024-09-19.", "2024-09-19"),
    ("c1-amount", C1, "The total incurred loss is 9,999 EUR.", "9999"),
    ("c1-count-digit", C1, "3 vehicles were involved.", "3"),
    ("c1-count-word", C1, "Two vehicles were involved.", "two"),
    ("c1-thousand-word", C1, "The loss is about four thousand EUR.", "thousand"),
    ("c1-advice-should", C1, "The adjuster should settle this soon.", "should"),
    ("c1-prediction", C1, "The claim is likely to close next month.", "likely"),
    ("c1-recommend", C1, "We recommend approving the payment.", "recommend"),
    ("c1-expected", C1, "A payment is expected this week.", "expected"),
    ("c2-status-open", C2, "Claim CLM-2024-002 is Open.", "open"),
    ("c2-currency", C2, "The total incurred loss is 18,500 GBP.", "gbp"),
    ("c2-date", C2, "The claim was closed on 12/10/2024.", "12/10/2024"),
    ("c2-adjuster", C2, "It is assigned to adj_jones.", "adj_jones"),
    ("c2-company", C2, "The insured is Tech Industries SRL.", "Industries"),
    ("c2-count", C2, "About 20 servers were damaged.", "20"),
    ("c3-first-name", C3, "The insured is Maria Popescu.", "Maria"),
    ("c3-status-closed", C3, "Claim CLM-2024-003 is Closed.", "closed"),
    ("c3-amount", C3, "The claim was first settled for EUR 2,500.", "2500"),
    ("c3-date-order", C3, "The examination is on 10/25/2024.", "10/25/2024"),
    ("c3-place", C3, "The incident was at an office in Cluj.", "Cluj"),
    ("c3-advice", C3, "Legal counsel recommends a higher settlement.", "recommend"),
    ("c3-loss-type", C3, "This is an Auto claim.", "auto"),
]


@pytest.mark.parametrize(
    ("claim", "text"),
    [(claim, text) for _, claim, text in GOOD],
    ids=[case_id for case_id, _, _ in GOOD],
)
def test_a_natural_good_summary_is_accepted(claim: dict[str, Any], text: str) -> None:
    """A false rejection costs a retry or the exact-fields fallback, so none of these may fail."""
    assert check_summary(text, claim) == []


def test_the_good_corpus_covers_every_claim_at_least_six_times() -> None:
    counts = {claim["claimId"]: 0 for claim in CLAIMS}
    for _, claim, _ in GOOD:
        counts[claim["claimId"]] += 1
    assert all(count >= 6 for count in counts.values()), counts


@pytest.mark.parametrize(
    ("claim", "text", "named"),
    [(claim, text, named) for _, claim, text, named in BAD],
    ids=[case_id for case_id, _, _, _ in BAD],
)
def test_a_summary_that_invents_one_thing_is_rejected_and_the_feedback_names_it(
    claim: dict[str, Any], text: str, named: str
) -> None:
    problems = check_summary(text, claim)
    assert len(problems) == 1, problems
    assert named in problems[0]


def test_the_bad_corpus_has_at_least_fifteen_cases_and_all_are_distinct() -> None:
    assert len(BAD) >= 15 and len({text for _, _, text, _ in BAD}) == len(BAD)


# ---- the rules in detail ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The loss was on 15/09/2024.",
        "The loss was on 2024-09-15.",
        "The loss was on 15 September 2024.",
        "The loss was on 15th September 2024.",
        "The loss was on September 15, 2024.",
        "The loss was on 15 Sep 2024.",
        "The loss was on 15.09.2024.",
        "The loss was on 15/9/2024.",
    ],
)
def test_a_real_claim_date_is_accepted_however_it_is_written(text: str) -> None:
    assert check_summary(text, C1) == []


@pytest.mark.parametrize(
    "text",
    [
        "The loss was on 09/15/2024.",
        "The loss was on 31/02/2024.",
        "It was on 00/09/2024.",
    ],
)
def test_a_date_that_is_not_a_real_date_is_rejected(text: str) -> None:
    assert any("dates" in problem for problem in check_summary(text, C1))


def test_a_date_inside_the_notes_counts_as_a_claim_date() -> None:
    """Claim 3's examination date lives only in its notes, and may be used."""
    assert check_summary("The examination is on 25/10/2024.", C3) == []


def test_a_word_the_claim_itself_uses_is_allowed_even_if_it_is_a_category_word() -> (
    None
):
    """A reopened claim whose notes mention an earlier closure may say it was closed."""
    claim = C3 | {
        "notes": "Claim was closed on 2024-08-01, then reopened on 2024-10-02."
    }
    assert (
        check_summary("The claim was closed on 01/08/2024 and then reopened.", claim)
        == []
    )
    assert check_summary("The claim was closed on 01/08/2024.", C3)


def test_advice_and_spelled_numbers_are_allowed_when_the_claim_itself_says_them() -> (
    None
):
    claim = C1 | {"notes": "Three witnesses. Adjuster should call the insured."}
    text = "Three witnesses are noted, and the adjuster should call the insured."
    assert check_summary(text, claim) == []
    assert len(check_summary(text, C1)) == 2


def test_a_sentence_opening_word_is_not_mistaken_for_a_name() -> None:
    text = (
        "Damage was limited. Airbags deployed. Towing followed. Open since 15/09/2024."
    )
    assert check_summary(text, C1) == []


def test_a_new_name_at_the_start_of_a_sentence_is_still_caught() -> None:
    problems = check_summary("Dan Ionescu was contacted.", C1)
    assert len(problems) == 1 and "Dan" in problems[0]


def test_the_feedback_tells_the_model_how_to_fix_each_kind_of_problem() -> None:
    text = (
        "Claim CLM-2024-099 is Closed and assigned to adj_smith. Dan Brown, who lost 9,999 EUR on "
        "09/15/2024, should expect two payments."
    )
    feedback = " ".join(check_summary(text, C1))
    for hint in (
        "numbers that are not in the claim data",
        "dates that are not dates in the claim data",
        "IDs that are not in the claim data",
        "status, type or currency words",
        "names people, places or things",
        "numbers written as words",
        "advice or predictions",
    ):
        assert hint in feedback, hint


def test_a_known_limit_a_real_date_used_for_the_wrong_event_is_not_caught() -> None:
    """Documented, not hidden: 16/09/2024 is the update date, so it passes as the loss date.

    The exact fields are always shown beside the summary for this reason.
    """
    assert check_summary("The loss happened on 16/09/2024.", C1) == []
