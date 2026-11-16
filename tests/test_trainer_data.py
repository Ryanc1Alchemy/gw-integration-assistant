"""Tests for the trainer's data pack: the files are intact and load as supplied."""

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from data_pack.loaders import (
    DOCS_DIR,
    Claim,
    component_schema,
    load_activity_example,
    load_claims,
    load_docs,
    load_glossary,
    load_json,
    load_openapi,
    load_supported_releases,
    parse_doc,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS: dict[str, str] = json.loads(
    (Path(__file__).parent / "trainer_checksums.json").read_text(encoding="utf-8")
)


def _validator(schema_name: str) -> Draft202012Validator:
    """Build a format-checking validator for one schema of the trainer's OpenAPI."""
    schema = component_schema(schema_name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@pytest.mark.parametrize("relative_path", sorted(CHECKSUMS))
def test_trainer_file_is_unchanged(relative_path: str) -> None:
    """Each trainer file still matches the checksum recorded when it was copied in."""
    digest = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
    assert digest == CHECKSUMS[relative_path]


def test_checksums_cover_every_trainer_file() -> None:
    """No trainer file is missing from the checksum list, and no doc is added unguarded."""
    docs_on_disk = {f"data/docs/{path.name}" for path in DOCS_DIR.glob("*")}
    expected = docs_on_disk | {
        "data/claims.json",
        "data/activity_example.json",
        "data/glossary.md",
        "contracts/claimcenter_openapi.json",
    }
    assert set(CHECKSUMS) == expected
    assert len(docs_on_disk) == 3


def test_claims_load_as_supplied() -> None:
    """The three claims keep their ids and the Open, Closed and Reopened states."""
    claims = load_claims()
    assert [claim.claimId for claim in claims] == [
        "CLM-2024-001",
        "CLM-2024-002",
        "CLM-2024-003",
    ]
    assert [claim.status for claim in claims] == ["Open", "Closed", "Reopened"]


def test_claims_match_the_openapi_claim_schema() -> None:
    """Every claim passes the trainer's own Claim schema, including null reopenReason."""
    validator = _validator("Claim")
    raw_claims = load_json(ROOT / "data" / "claims.json")
    assert len(raw_claims) == 3
    for raw in raw_claims:
        validator.validate(raw)
    assert raw_claims[0]["reopenReason"] is None
    assert isinstance(raw_claims[2]["reopenReason"], str)


def test_claim_model_rejects_an_unexpected_field() -> None:
    """The claim model is strict, so a stray field in the data would be noticed."""
    raw = load_json(ROOT / "data" / "claims.json")[0] | {"invented": "value"}
    with pytest.raises(ValidationError):
        Claim.model_validate(raw)


def test_activity_example_matches_the_activity_create_schema() -> None:
    """The trainer's example request is valid against ActivityCreate."""
    _validator("ActivityCreate").validate(load_activity_example())


def test_activity_create_schema_enforces_required_fields() -> None:
    """The loaded ActivityCreate schema really rejects a request missing dueDate."""
    request = load_activity_example()
    del request["dueDate"]
    errors = list(_validator("ActivityCreate").iter_errors(request))
    assert any("dueDate" in error.message for error in errors)


def test_activity_create_schema_rejects_a_wrongly_cased_activity_type() -> None:
    """activityType is case-sensitive, as the trainer's docs say."""
    request = load_activity_example() | {"activityType": "FollowUp"}
    assert list(_validator("ActivityCreate").iter_errors(request))


@pytest.mark.parametrize("doc", load_docs(), ids=lambda doc: doc.doc_id)
def test_each_doc_has_release_scoped_metadata(doc) -> None:
    """Each doc exposes product, release, doc_id and numbered sections for retrieval."""
    assert doc.product == "Guidewire ClaimCenter"
    assert doc.release == "Kufri 2024.1"
    assert doc.doc_id.startswith("doc")
    assert doc.title
    assert len(doc.sections) >= 5
    assert all(section.heading and section.text for section in doc.sections)


def test_three_docs_load_in_order() -> None:
    """The three trainer docs load in file-name order."""
    assert [doc.doc_id for doc in load_docs()] == [
        "doc1_claim_lifecycle",
        "doc2_activity_creation",
        "doc3_auth_and_versioning",
    ]


def test_supported_releases_come_from_the_versioning_doc() -> None:
    """The release list matches the table in doc3."""
    releases = {item.release: item.status for item in load_supported_releases()}
    assert releases == {
        "Kufri 2024.1": "Current",
        "Kufri 2023.2": "Supported",
        "Kufri 2023.1": "Deprecated",
    }


def test_every_doc_release_is_a_supported_release() -> None:
    """A doc may only be tagged with a release the trainer lists."""
    supported = {item.release for item in load_supported_releases()}
    assert {doc.release for doc in load_docs()} <= supported


def test_doc_without_a_header_is_rejected(tmp_path: Path) -> None:
    """A doc with no Product/Release line cannot be given metadata, so it fails loudly."""
    path = tmp_path / "doc9_missing.md"
    path.write_text("# Title\n\n## 1. Overview\n\nText.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Product/Release"):
        parse_doc(path)


def test_glossary_has_the_trainers_sixteen_terms() -> None:
    """The glossary loads every row of the trainer's table."""
    terms = {item.term: item.definition for item in load_glossary()}
    assert len(terms) == 16
    assert "X-GW-Release" in terms
    assert "activityType" in terms
    assert all(terms.values())


def test_openapi_has_the_expected_paths() -> None:
    """The trainer's API schema defines the endpoints the mock API will follow."""
    paths = load_openapi()["paths"]
    assert set(paths) == {
        "/auth/token",
        "/claims/{claimId}",
        "/claims/{claimId}/activities",
    }
    assert set(paths["/claims/{claimId}/activities"]) == {"get", "post"}


def test_schema_conversion_leaves_the_source_file_untouched() -> None:
    """Making a JSON Schema from the OpenAPI must not alter the loaded document."""
    openapi = load_openapi()
    component_schema("Claim", openapi)
    assert openapi["components"]["schemas"]["Claim"]["properties"]["reopenReason"][
        "nullable"
    ]
