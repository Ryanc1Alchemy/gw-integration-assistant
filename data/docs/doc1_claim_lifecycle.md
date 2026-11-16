# ClaimCenter Claim Lifecycle
**Product:** Guidewire ClaimCenter  |  **Release:** Kufri 2024.1  |  **Audience:** Integration Developers

---

## 1. Overview

A claim in ClaimCenter moves through a defined lifecycle from first notice of loss (FNOL) to
final closure. Each status transition is enforced at the API layer; invalid transitions return
HTTP 409 Conflict. Integration code must read the current status before attempting any change.

---

## 2. Claim Statuses

| Status   | Code      | Description |
|----------|-----------|-------------|
| Draft    | Draft     | Claim created but not yet submitted. Mandatory fields may be incomplete. Financial reserves cannot be set. |
| Open     | Open      | Claim submitted and assigned to an adjuster. Reserves may be set. Activities can be created. |
| Closed   | Closed    | Claim fully resolved. No new financial transactions or activities permitted. |
| Reopened | Reopened  | Previously closed claim reactivated due to new evidence or dispute. All Open-status rules apply. |

---

## 3. Status Transition Rules

Allowed transitions:

    Draft    --> Open      Requires: assignedUser, lossDate, lossType
    Open     --> Closed    Requires: role=adjuster, all mandatory reserves confirmed
    Closed   --> Reopened  Requires: reopenReason (Kufri 2024.1+)
    Reopened --> Closed    Requires: role=adjuster

Key constraints:
- Transitioning Draft to Open requires assignedUser to reference a user with the adjuster role.
- Attempting POST /claims/{claimId}/activities on a Closed claim returns HTTP 409.
- The reopenReason field is required when reopening a Closed claim.
  This field was introduced in Kufri 2024.1 and does not exist in earlier releases.
  Requests referencing it against an older release receive HTTP 400.

---

## 4. Key Claim Fields

| Field             | Type   | Mutable | Description |
|-------------------|--------|---------|-------------|
| claimId           | string | No      | System-generated unique identifier, e.g. CLM-2024-001. |
| claimNumber       | string | No      | Human-readable reference assigned at FNOL, e.g. 00123456. |
| status            | enum   | Yes     | Current lifecycle status: Draft, Open, Closed, Reopened. |
| assignedUser      | string | Yes     | User ID of the responsible adjuster. Required at Open transition. |
| lossDate          | date   | No      | Date the covered event occurred. ISO 8601 format: YYYY-MM-DD. |
| lossType          | enum   | No      | Category: Auto, Property, Liability, WorkersComp, Marine. |
| insuredName       | string | No      | Full legal name of the insured party. |
| insuredPolicy     | string | No      | Policy number linked to this claim. |
| totalIncurredLoss | number | Yes     | Total financial exposure including reserves and payments. Kufri 2023.2+. |
| currency          | string | No      | ISO 4217 currency code, e.g. EUR or USD. |
| reopenReason      | string | Yes     | Required when reopening a closed claim. Max 500 characters. Kufri 2024.1+. |
| notes             | string | Yes     | Adjuster free-text notes visible in the claim file. Max 2000 characters. |

---

## 5. Relevant REST Endpoints

| Method | Path                         | Description |
|--------|------------------------------|-------------|
| GET    | /claims/{claimId}            | Retrieve full claim including current status and all fields. |
| PATCH  | /claims/{claimId}            | Update one or more mutable fields. Include only changed fields. |
| GET    | /claims/{claimId}/activities | List all activities linked to the claim. |
| POST   | /claims/{claimId}/activities | Create a new activity. Claim must be Open or Reopened. |

---

## 6. PATCH Request Example - Draft to Open

Request:

    PATCH /claims/CLM-2024-001 HTTP/1.1
    Authorization: Bearer eyJhbGciOiJSUzI1NiJ9...
    Content-Type: application/json
    X-GW-Release: Kufri 2024.1

    {
      "status": "Open",
      "assignedUser": "adj_jones",
      "notes": "Claim reviewed at FNOL. Vehicle inspection scheduled."
    }

Success response HTTP 200:

    {
      "claimId": "CLM-2024-001",
      "status": "Open",
      "assignedUser": "adj_jones",
      "updatedAt": "2024-09-16T08:30:00Z"
    }

---

## 7. Version Compatibility Notes

| Feature                  | Introduced In |
|--------------------------|---------------|
| reopenReason field       | Kufri 2024.1  |
| totalIncurredLoss field  | Kufri 2023.2  |
| X-GW-Release enforcement | Kufri 2023.1  |

Always include the X-GW-Release header. Omitting it makes the API default to the latest server
release, which may enforce field requirements not present in the release you are integrating against.
