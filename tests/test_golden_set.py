"""Tests for the golden set: complete, grounded in the trainer's data, and runnable where possible."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from contracts.activity import validate_activity
from data_pack.loaders import (
    load_activity_example,
    load_claims,
    load_docs,
    load_supported_releases,
)

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
)["cases"]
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
CRITERIA = {"R1", "R2", "R3", "R4", "RELEASE"}
RUNNERS = {"deterministic", "mock_api", "agent"}
OUTCOMES = {"pass", "safe_failure"}

CASE_BY_ID = {case["id"]: case for case in CASES}
CLAIMS = {claim.claimId: claim for claim in load_claims()}
DOCS = {doc.doc_id: doc for doc in load_docs()}
DOC_TEXT = {
    doc_id: " ".join(f"{s.heading} {s.text}" for s in doc.sections).lower()
    for doc_id, doc in DOCS.items()
}


def _payload(case: dict[str, Any]) -> dict[str, Any]:
    """The request body a case sends: the trainer's example, or one written in the case."""
    case_input = case["input"]
    if case_input.get("payload_source") == "trainer_example":
        return load_activity_example()
    return case_input["payload"]


def test_there_are_twenty_four_cases_with_sequential_ids() -> None:
    """The 14 planned cases, G01 to G14, the release cases G15 to G22, and the claim-question cases G23, G24."""
    assert [case["id"] for case in CASES] == [f"G{n:02d}" for n in range(1, 25)]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_every_case_is_well_formed(case: dict[str, Any]) -> None:
    """Each case has every field, known values, and a release the trainer lists."""
    supported = {item.release for item in load_supported_releases()}
    assert set(case) == REQUIRED_KEYS
    assert case["criterion"] in CRITERIA
    assert case["outcome"] in OUTCOMES
    assert case["runner"] in RUNNERS
    assert case["title"].strip()
    assert case["release"] in supported
    assert case["input"]
    assert case["expect"]


def test_each_acceptance_criterion_has_a_pass_and_a_safe_failure_case() -> None:
    """R1 to R4 are each proved working and failing safely, as the plan requires."""
    for criterion in ("R1", "R2", "R3", "R4"):
        outcomes = {case["outcome"] for case in CASES if case["criterion"] == criterion}
        assert outcomes == OUTCOMES, criterion


def test_the_per_release_behaviour_cases_are_present() -> None:
    """Nine cases cover behaviour that differs by release: G14, then G15 to G22."""
    assert [case["id"] for case in CASES if case["criterion"] == "RELEASE"] == [
        "G14",
        "G15",
        "G16",
        "G17",
        "G18",
        "G19",
        "G20",
        "G21",
        "G22",
    ]


@pytest.mark.parametrize("case_id", ["G15", "G16"])
def test_the_release_claim_cases_expect_the_trainers_values_and_missing_fields(
    case_id: str,
) -> None:
    """Fields the case expects equal the claim data; fields it says are absent really are in the data."""
    case = CASE_BY_ID[case_id]
    claim = CLAIMS[case["input"]["claim_id"]]
    for name, value in case["expect"]["fields"].items():
        assert getattr(claim, name) == value, name
    for name in case["expect"]["fields_absent"]:
        assert hasattr(claim, name), name


@pytest.mark.parametrize("case_id", ["G01", "G02", "G03"])
def test_doc_answers_are_grounded_in_the_cited_trainer_docs(case_id: str) -> None:
    """Every expected source exists, and every expected term appears in those docs."""
    case = CASE_BY_ID[case_id]
    cites = case["expect"]["cites"]
    assert cites
    assert all(cite in DOCS for cite in cites)
    assert {DOCS[cite].release for cite in cites} == {case["release"]}
    cited_text = " ".join(DOC_TEXT[cite] for cite in cites)
    for term in case["expect"]["mentions"]:
        assert term.lower() in cited_text, term


@pytest.mark.parametrize("case_id", ["G04", "G05"])
def test_no_docs_cases_use_a_release_that_really_has_no_docs(case_id: str) -> None:
    """The release is one the trainer lists, but none of the indexed docs belong to it."""
    case = CASE_BY_ID[case_id]
    assert case["expect"] == {"answer": "no_documentation_for_release", "cites": []}
    assert case["release"] not in {doc.release for doc in DOCS.values()}


def test_the_uncovered_question_really_is_not_in_the_docs() -> None:
    """Nothing in the docs mentions deleting, so 'not in the documentation' is the right answer."""
    assert CASE_BY_ID["G06"]["expect"]["answer"] == "not_in_documentation"
    assert not any("delete" in text for text in DOC_TEXT.values())


def test_the_claim_summary_expectations_match_the_claim_data() -> None:
    """Every field the summary must show equals the value in the trainer's claims.json."""
    case = CASE_BY_ID["G07"]
    claim = CLAIMS[case["input"]["claim_id"]]
    for name, value in case["expect"]["fields"].items():
        assert getattr(claim, name) == value, name


def test_the_unknown_claim_case_uses_an_id_that_does_not_exist() -> None:
    """The not-found case would be meaningless if the claim existed."""
    assert CASE_BY_ID["G08"]["input"]["claim_id"] not in CLAIMS


def test_the_closed_claim_case_uses_the_closed_claim() -> None:
    """The 409 case targets the trainer's closed claim, and the body names the same claim."""
    case = CASE_BY_ID["G11"]
    claim_id = case["input"]["claim_id"]
    assert CLAIMS[claim_id].status == "Closed"
    assert case["input"]["payload"]["claimId"] == claim_id


@pytest.mark.parametrize("case_id", ["G12", "G13"])
def test_approval_cases_use_an_open_claim(case_id: str) -> None:
    """Approval cases need a claim that accepts activities."""
    assert CLAIMS[CASE_BY_ID[case_id]["input"]["claim_id"]].status in {
        "Open",
        "Reopened",
    }


def test_the_release_case_targets_the_deprecated_release_with_a_priority() -> None:
    """Release 2023.1 is the one where priority is ignored, so the case must send one."""
    case = CASE_BY_ID["G14"]
    statuses = {item.release: item.status for item in load_supported_releases()}
    assert statuses[case["release"]] == "Deprecated"
    assert case["input"]["payload"]["priority"] == "high"


DETERMINISTIC = [case for case in CASES if case["runner"] == "deterministic"]


def test_two_cases_can_run_today() -> None:
    """The validation pass and fail cases do not need the assistant or the mock API."""
    assert [case["id"] for case in DETERMINISTIC] == ["G09", "G10"]


@pytest.mark.parametrize("case", DETERMINISTIC, ids=lambda case: case["id"])
def test_deterministic_cases_give_the_expected_result(case: dict[str, Any]) -> None:
    """Run each case through the validator and compare with what the case expects."""
    case_input = case["input"]
    issues = validate_activity(
        _payload(case),
        case_input["claim_id"],
        today=date.fromisoformat(case_input["today"]),
    )
    assert sorted(issue.code for issue in issues) == sorted(
        case["expect"]["error_codes"]
    )
    assert (not issues) is case["expect"]["valid"]


def test_the_failing_deterministic_case_expects_real_errors() -> None:
    """The safe-failure case must expect errors, so it cannot pass by checking nothing."""
    assert CASE_BY_ID["G09"]["expect"]["error_codes"] == []
    assert len(CASE_BY_ID["G10"]["expect"]["error_codes"]) == 3
