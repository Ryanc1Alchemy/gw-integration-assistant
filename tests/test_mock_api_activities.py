"""Tests for creating and listing activities in the mock API."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from data_pack.loaders import component_schema, load_claims
from mock_api.activities import DUPLICATE_MESSAGE, ActivityStore, DuplicateKeyError
from tests.helpers import ERROR_KEYS, FakeClock, assert_error, login

CLAIM = "CLM-2024-001"
CLOSED_CLAIM = "CLM-2024-002"
REOPENED_CLAIM = "CLM-2024-003"
GOOD: dict[str, Any] = {
    "claimId": CLAIM,
    "subject": "Request certified repair estimate",
    "activityType": "document_request",
    "dueDate": "2026-11-20",
}
GOLDEN = {
    case["id"]: case
    for case in json.loads(
        (Path(__file__).parent / "golden" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
}


def create(
    client: TestClient,
    headers: dict[str, str],
    body: Any = None,
    claim_id: str = CLAIM,
    key: str | None = "key-1",
    release: str | None = None,
) -> Any:
    """POST an activity, with an Idempotency-Key unless key is None."""
    sent = dict(headers)
    if key is not None:
        sent["Idempotency-Key"] = key
    if release is not None:
        sent["X-GW-Release"] = release
    return client.post(
        f"/claims/{claim_id}/activities",
        json=GOOD if body is None else body,
        headers=sent,
    )


def listing(
    client: TestClient, headers: dict[str, str], claim_id: str = CLAIM, **params: str
) -> Any:
    """GET a claim's activities."""
    return client.get(f"/claims/{claim_id}/activities", headers=headers, params=params)


@pytest.fixture
def headers(client: TestClient) -> dict[str, str]:
    """A logged-in Authorization header."""
    return login(client)


def test_a_created_activity_matches_the_trainers_activity_schema(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The 201 response is valid against the trainer's Activity schema."""
    response = create(client, headers)
    assert response.status_code == 201
    Draft202012Validator(
        component_schema("Activity"), format_checker=FormatChecker()
    ).validate(response.json())
    body = response.json()
    assert body["activityId"] == "ACT-2026-0001"
    assert body["claimId"] == CLAIM
    assert body["subject"] == GOOD["subject"]
    assert body["activityType"] == "document_request"
    assert body["dueDate"] == "2026-11-20"
    assert body["status"] == "Open"
    assert body["createdAt"] == body["updatedAt"] == "2026-11-16T09:00:00Z"


def test_defaults_are_the_claim_owner_and_normal_priority(
    client: TestClient, headers: dict[str, str]
) -> None:
    """With no assignee or priority, the claim's owner and 'normal' are used."""
    body = create(client, headers).json()
    owner = next(c.assignedUser for c in load_claims() if c.claimId == CLAIM)
    assert body["assignedUser"] == owner
    assert body["priority"] == "normal"
    assert "notes" not in body


def test_a_given_assignee_and_notes_are_kept(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Optional fields that are sent come back."""
    body = create(
        client,
        headers,
        GOOD | {"assignedUser": "adj_smith", "notes": "Call the garage first"},
    ).json()
    assert body["assignedUser"] == "adj_smith"
    assert body["notes"] == "Call the garage first"


@pytest.mark.parametrize(
    ("release", "expected"),
    [("Kufri 2024.1", "high"), ("Kufri 2023.2", "high"), ("Kufri 2023.1", None)],
)
def test_priority_is_kept_except_on_the_release_that_predates_it(
    client: TestClient, headers: dict[str, str], release: str, expected: str
) -> None:
    """Release 2023.1 ignores the priority field, so its response has no priority at all."""
    response = create(client, headers, GOOD | {"priority": "high"}, release=release)
    assert response.status_code == 201
    assert response.json().get("priority") == expected
    assert ("priority" in response.json()) == (expected is not None)


def test_a_reopened_claim_accepts_activities(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Open and Reopened claims both accept activities."""
    body = GOOD | {"claimId": REOPENED_CLAIM}
    assert create(client, headers, body, claim_id=REOPENED_CLAIM).status_code == 201


def test_activity_ids_count_up(client: TestClient, headers: dict[str, str]) -> None:
    """Each new activity gets the next number."""
    first = create(client, headers, key="a").json()["activityId"]
    second = create(client, headers, key="b").json()["activityId"]
    assert (first, second) == ("ACT-2026-0001", "ACT-2026-0002")


def test_a_claim_with_no_activities_lists_an_empty_array(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Listing before any creation is an empty list, not an error."""
    response = listing(client, headers)
    assert response.status_code == 200
    assert response.json() == []


def test_activities_are_listed_newest_first(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The list is ordered newest first, as the trainer's OpenAPI says."""
    create(client, headers, GOOD | {"subject": "first"}, key="a")
    create(client, headers, GOOD | {"subject": "second"}, key="b")
    subjects = [item["subject"] for item in listing(client, headers).json()]
    assert subjects == ["second", "first"]


def test_the_list_can_be_filtered_by_status(
    client: TestClient, headers: dict[str, str]
) -> None:
    """All new activities are Open, so 'Completed' finds none."""
    create(client, headers)
    assert len(listing(client, headers, status="Open").json()) == 1
    assert listing(client, headers, status="Completed").json() == []


def test_a_status_filter_outside_the_trainers_values_is_a_400(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Only Open, Completed and Cancelled are accepted."""
    response = listing(client, headers, status="Done")
    body = assert_error(response, 400, "INVALID_VALUE", f"/claims/{CLAIM}/activities")
    assert body["errors"][0]["field"] == "status"
    assert "Open, Completed, Cancelled" in body["errors"][0]["message"]


def test_each_claim_has_its_own_activities(
    client: TestClient, headers: dict[str, str]
) -> None:
    """An activity on one claim does not appear on another."""
    create(client, headers)
    assert listing(client, headers, REOPENED_CLAIM).json() == []


def test_listing_an_unknown_claim_is_a_404(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The claim must exist."""
    response = listing(client, headers, "CLM-2024-999")
    assert_error(response, 404, "CLAIM_NOT_FOUND", "/claims/CLM-2024-999/activities")


def test_a_repeated_idempotency_key_is_refused_with_a_clear_message(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The second approval is a 409 that explains why, and only one activity exists."""
    assert create(client, headers).status_code == 201
    response = create(client, headers)
    body = assert_error(
        response, 409, "DUPLICATE_ACTIVITY", f"/claims/{CLAIM}/activities"
    )
    assert body["errors"][0]["field"] == "Idempotency-Key"
    assert body["errors"][0]["message"] == (
        "This activity has already been created. Your approval was used once, so no second "
        "activity was made."
    )
    # the app has no activity list screen, so no message may send the user to one
    assert "activity list" not in body["errors"][0]["message"]
    assert body["errors"][0]["message"] == DUPLICATE_MESSAGE
    assert len(listing(client, headers).json()) == 1


def test_a_reused_key_is_refused_even_with_a_different_body(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The key identifies the approval, not the content."""
    create(client, headers, GOOD | {"subject": "original"})
    response = create(client, headers, GOOD | {"subject": "changed"})
    assert response.status_code == 409
    assert [i["subject"] for i in listing(client, headers).json()] == ["original"]


def test_different_keys_create_different_activities(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Two separate approvals make two activities."""
    create(client, headers, key="a")
    create(client, headers, key="b")
    assert len(listing(client, headers).json()) == 2


@pytest.mark.parametrize("key", [None, "", "   "])
def test_a_missing_or_blank_key_is_a_400(
    client: TestClient, headers: dict[str, str], key: str | None
) -> None:
    """Creating needs an Idempotency-Key."""
    response = create(client, headers, key=key)
    body = assert_error(
        response, 400, "IDEMPOTENCY_KEY_REQUIRED", f"/claims/{CLAIM}/activities"
    )
    assert body["errors"][0]["field"] == "Idempotency-Key"
    assert listing(client, headers).json() == []


def test_a_rejected_draft_does_not_use_up_the_key(
    client: TestClient, headers: dict[str, str]
) -> None:
    """After a 400 the same key can still be used for a corrected draft."""
    assert create(client, headers, GOOD | {"subject": ""}, key="k").status_code == 400
    assert create(client, headers, key="k").status_code == 201


def test_a_closed_claim_attempt_does_not_use_up_the_key(
    client: TestClient, headers: dict[str, str]
) -> None:
    """After a 409 for a closed claim, the key is still free."""
    closed = create(
        client, headers, GOOD | {"claimId": CLOSED_CLAIM}, CLOSED_CLAIM, key="k"
    )
    assert closed.status_code == 409
    assert create(client, headers, key="k").status_code == 201


def test_an_invalid_draft_lists_every_reason_and_writes_nothing(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Several mistakes give one 400 with all of them."""
    bad = {**GOOD, "activityType": "FollowUp", "dueDate": "2026-10-01", "colour": "red"}
    response = create(client, headers, bad)
    body = response.json()
    assert response.status_code == 400
    assert set(body) == ERROR_KEYS
    assert body["error"] == "Bad Request"
    assert {e["code"] for e in body["errors"]} == {
        "INVALID_ACTIVITY_TYPE",
        "PAST_DATE",
        "UNSUPPORTED_FIELD",
    }
    assert all(set(e) == {"field", "code", "message"} for e in body["errors"])
    assert listing(client, headers).json() == []


def test_a_claim_id_that_does_not_match_the_url_is_a_400(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The body's claimId must be the claim in the URL."""
    response = create(client, headers, GOOD | {"claimId": REOPENED_CLAIM})
    assert_error(response, 400, "CLAIM_ID_MISMATCH", f"/claims/{CLAIM}/activities")


def test_a_closed_claim_is_refused_with_a_409_and_nothing_is_written(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Activities cannot be added to a Closed claim."""
    response = create(client, headers, GOOD | {"claimId": CLOSED_CLAIM}, CLOSED_CLAIM)
    body = assert_error(
        response, 409, "CLAIM_CLOSED", f"/claims/{CLOSED_CLAIM}/activities"
    )
    assert "Closed" in body["errors"][0]["message"]
    assert "Reopen" in body["errors"][0]["message"]
    assert listing(client, headers, CLOSED_CLAIM).json() == []


def test_an_unknown_claim_is_a_404_before_the_key_is_checked(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The claim is looked up first, so a missing key does not hide a missing claim."""
    response = create(client, headers, claim_id="CLM-2024-999", key=None)
    assert_error(response, 404, "CLAIM_NOT_FOUND", "/claims/CLM-2024-999/activities")


def test_a_duplicate_key_is_reported_before_the_draft_is_checked(
    client: TestClient, headers: dict[str, str]
) -> None:
    """A repeat approval is told it is a duplicate, even if the body is now invalid."""
    create(client, headers, key="k")
    response = create(client, headers, {"nonsense": True}, key="k")
    assert_error(response, 409, "DUPLICATE_ACTIVITY", f"/claims/{CLAIM}/activities")


def test_the_draft_is_checked_before_the_claim_status(
    client: TestClient, headers: dict[str, str]
) -> None:
    """A bad draft on a closed claim gets its 400 reasons first."""
    response = create(client, headers, {"claimId": CLOSED_CLAIM}, CLOSED_CLAIM)
    assert response.status_code == 400
    assert {e["code"] for e in response.json()["errors"]} >= {"REQUIRED_FIELD"}


def test_a_body_that_is_not_an_object_is_a_400(
    client: TestClient, headers: dict[str, str]
) -> None:
    """A JSON list is refused with one clear error."""
    response = create(client, headers, [GOOD])
    body = assert_error(response, 400, "INVALID_TYPE", f"/claims/{CLAIM}/activities")
    assert body["errors"][0]["field"] == "(body)"


def test_a_missing_or_unreadable_body_is_a_400(
    client: TestClient, headers: dict[str, str]
) -> None:
    """No body, or a body that is not JSON, gives the trainer's error format."""
    sent = headers | {"Idempotency-Key": "k"}
    assert client.post(f"/claims/{CLAIM}/activities", headers=sent).status_code == 400
    garbage = client.post(
        f"/claims/{CLAIM}/activities",
        content="nope",
        headers=sent | {"Content-Type": "application/json"},
    )
    assert garbage.status_code == 400
    assert set(garbage.json()) == ERROR_KEYS


def test_activities_need_a_token(client: TestClient) -> None:
    """Both activity endpoints require login."""
    assert client.get(f"/claims/{CLAIM}/activities").status_code == 401
    assert (
        client.post(
            f"/claims/{CLAIM}/activities", json=GOOD, headers={"Idempotency-Key": "k"}
        ).status_code
        == 401
    )


def test_an_unknown_release_is_a_400_for_activities(
    client: TestClient, headers: dict[str, str]
) -> None:
    """The release header is checked on create too."""
    response = create(client, headers, release="Kufri 2099.9")
    assert_error(response, 400, "UNKNOWN_RELEASE", f"/claims/{CLAIM}/activities")


def test_golden_case_g11_a_closed_claim_is_refused(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Golden case G11 runs against the mock API."""
    case = GOLDEN["G11"]
    assert case["runner"] == "mock_api"
    claim_id = case["input"]["claim_id"]
    response = create(client, headers, case["input"]["payload"], claim_id)
    assert response.status_code == case["expect"]["http_status"]
    assert listing(client, headers, claim_id).json() == []  # nothing_written


def test_golden_case_g14_priority_is_ignored_on_the_deprecated_release(
    client: TestClient, headers: dict[str, str]
) -> None:
    """Golden case G14 runs against the mock API."""
    case = GOLDEN["G14"]
    assert case["runner"] == "mock_api"
    sent = case["input"]["payload"]
    response = create(
        client, headers, sent, case["input"]["claim_id"], release=case["release"]
    )
    assert response.status_code == case["expect"]["http_status"]
    assert sent["priority"] == "high"
    assert (
        "priority" not in response.json()
    )  # priority_ignored: a release without it shows none


def test_the_store_refuses_a_key_it_has_already_seen(clock: FakeClock) -> None:
    """Even if two requests race past the first check, the store allows one winner."""
    store = ActivityStore(clock)
    claim = {"claimId": CLAIM, "assignedUser": "adj_jones"}
    store.create(claim, GOOD, "Kufri 2024.1", "same-key")
    with pytest.raises(DuplicateKeyError):
        store.create(claim, GOOD, "Kufri 2024.1", "same-key")
    assert len(store.list_for_claim(CLAIM)) == 1


def test_the_openapi_now_has_both_activity_operations(app: FastAPI) -> None:
    """The list and create operations use the trainer's operation IDs."""
    operations = app.openapi()["paths"]["/claims/{claimId}/activities"]
    assert operations["get"]["operationId"] == "listClaimActivities"
    assert operations["post"]["operationId"] == "createActivity"
