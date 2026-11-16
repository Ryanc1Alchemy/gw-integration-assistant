# Creating and Managing Activities in ClaimCenter
**Product:** Guidewire ClaimCenter  |  **Release:** Kufri 2024.1  |  **Audience:** Integration Developers

---

## 1. Overview

An Activity is a task item linked to an Open or Reopened claim. Activities coordinate work across
adjusters, inspectors and external vendors. They appear in the Claims workqueue and can trigger
email notifications when assigned to a specific user.

Common activity use cases:
- Scheduling a vehicle or property inspection.
- Requesting a document from the insured or a third party.
- Flagging a follow-up action for the assigned adjuster.

---

## 2. Activity Fields

| Field        | Type   | Required | Constraints                 | Description |
|--------------|--------|----------|-----------------------------|-------------|
| claimId      | string | Yes      | Claim must be Open/Reopened | The claim this activity belongs to. |
| subject      | string | Yes      | 1-120 chars                 | Short description. Server silently truncates at 120; validate client-side. |
| activityType | enum   | Yes      | Case-sensitive              | Exactly one of: inspection, followup, document_request. |
| dueDate      | string | Yes      | YYYY-MM-DD, future date     | Target completion date. Past dates are rejected with HTTP 400. |
| assignedUser | string | No       | Valid user ID               | Assignee. Defaults to claim owner if omitted. |
| priority     | string | No       | Default: normal             | Urgency level: low, normal, high. Kufri 2023.2+. |
| notes        | string | No       | Max 500 chars               | Free-text context visible to the assignee. |

---

## 3. Validation Rules

1. Claim status check: Parent claim must be Open or Reopened. Closed claims return HTTP 409.
2. dueDate format: Must be YYYY-MM-DD. Wrong format returns HTTP 400 with an errors array.
3. dueDate future check: Date must be today or later (server evaluates in UTC). Past dates return HTTP 400.
4. activityType values: The three allowed values are case-sensitive. FollowUp or INSPECTION are rejected with HTTP 400.
5. subject length: Values over 120 characters are silently truncated. Always validate client-side to avoid data loss.
6. notes length: Values over 500 characters return HTTP 400.

---

## 4. Create Activity Request and Response

Request:

    POST /claims/CLM-2024-001/activities HTTP/1.1
    Authorization: Bearer eyJhbGciOiJSUzI1NiJ9...
    Content-Type: application/json
    X-GW-Release: Kufri 2024.1

    {
      "claimId": "CLM-2024-001",
      "subject": "Request certified repair estimate from approved repairer",
      "activityType": "document_request",
      "dueDate": "2026-11-05",
      "assignedUser": "adj_jones",
      "priority": "high",
      "notes": "Insured confirmed vehicle at AutoFix Bucharest. Estimate required within 5 business days."
    }

Success response HTTP 201 Created:

    {
      "activityId": "ACT-2024-0055",
      "claimId": "CLM-2024-001",
      "subject": "Request certified repair estimate from approved repairer",
      "activityType": "document_request",
      "dueDate": "2026-11-05",
      "status": "Open",
      "assignedUser": "adj_jones",
      "priority": "high",
      "createdAt": "2026-10-21T10:15:00Z"
    }

---

## 5. Error Reference

| HTTP Code | Condition                             | Resolution |
|-----------|---------------------------------------|------------|
| 400       | dueDate in the past or wrong format   | Use YYYY-MM-DD with a today-or-future date |
| 400       | activityType not in allowed values    | Use exactly: inspection, followup, document_request |
| 400       | notes exceeds 500 characters          | Truncate notes client-side before sending |
| 401       | Token missing or expired              | Re-authenticate via POST /auth/token |
| 403       | User lacks create-activity permission | Verify user role in ClaimCenter administration |
| 404       | claimId not found                     | Verify with GET /claims/{claimId} |
| 409       | Claim status is Closed                | Reopen the claim first, then create the activity |

---

## 6. Version Notes

| Feature                       | Introduced In |
|-------------------------------|---------------|
| priority field                | Kufri 2023.2  |
| document_request activityType | Kufri 2022.1  |

Requests sending the priority field against a pre-2023.2 release have the field silently ignored.
Requests using document_request against a pre-2022.1 release receive HTTP 400 (invalid activityType).
