# API Authentication and Versioning
**Product:** Guidewire ClaimCenter  |  **Release:** Kufri 2024.1  |  **Audience:** Integration Developers

---

## 1. Authentication

ClaimCenter REST API uses short-lived Bearer tokens obtained from a dedicated token endpoint.
Tokens are scoped to a single API client and expire after 3600 seconds (1 hour).

### 1.1 Obtaining a Token

Request:

    POST /auth/token HTTP/1.1
    Content-Type: application/json

    {
      "client_id": "my-integration-client",
      "client_secret": "s3cr3t-v4lue"
    }

Success response HTTP 200:

    {
      "access_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
      "token_type": "Bearer",
      "expires_in": 3600
    }

### 1.2 Using the Token

Include the token in the Authorization header of every subsequent API call:

    Authorization: Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...

Best practices:
- Cache the token and reuse it until near expiry. Do not request a new token per API call.
- Refresh the token after approximately 3300 seconds to avoid mid-operation 401 errors.
- Never log or persist the raw token value. Treat it as a password.
- Use TLS 1.2 or higher for all API communication. Plain HTTP is rejected.

---

## 2. Release Versioning

Every request should include the Guidewire release version in the X-GW-Release HTTP header:

    X-GW-Release: Kufri 2024.1

Behaviour without the header:
- The API defaults to the latest release installed on the server.
- Server upgrades can silently change validation behaviour if the header is omitted.
- Always pin the release header to the version your integration was developed and tested against.

Supported release values for this environment:

| Release Value   | Status      | Notes |
|-----------------|-------------|-------|
| Kufri 2024.1    | Current     | Includes reopenReason, totalIncurredLoss fields. |
| Kufri 2023.2    | Supported   | No new features backported. |
| Kufri 2023.1    | Deprecated  | Scheduled for removal Q2 2025. Avoid for new integrations. |

---

## 3. Standard Error Response Format

All 4xx and 5xx responses return a JSON body with the following structure:

    {
      "timestamp": "2024-10-21T09:45:00Z",
      "status": 400,
      "error": "Bad Request",
      "errors": [
        {
          "field": "dueDate",
          "code": "PAST_DATE",
          "message": "dueDate must be today or a future date."
        }
      ],
      "path": "/claims/CLM-2024-001/activities"
    }

| HTTP Code | Meaning |
|-----------|---------|
| 400       | Validation error. Check the errors array in the response body. |
| 401       | Authentication failed or token expired. Re-authenticate. |
| 403       | Insufficient permissions for this operation. |
| 404       | Resource not found. Verify the ID. |
| 409       | Conflict, e.g. duplicate activity or Closed claim. |
| 429       | Rate limit exceeded. Retry after the Retry-After header value. |
| 500       | Internal server error. Retry with exponential back-off. |

---

## 4. Rate Limiting

The mock API enforces 100 requests per minute per client_id.
Exceeding this limit returns HTTP 429 with a Retry-After header (value in seconds).

Recommended strategy:
- Implement exponential back-off starting at 1 second for 429 and 500 responses.
- Batch read operations (e.g. fetch multiple claims in sequence) rather than in parallel bursts.
- Log all 429 responses with timestamp and path to identify integration hotspots.

---

## 5. Security Considerations

- client_id and client_secret must be stored in environment variables or a secrets manager.
  Never hardcode credentials in source code or configuration files committed to version control.
- Rotate client_secret at least every 90 days or immediately upon suspected compromise.
- The integration service account should hold the minimum required ClaimCenter roles:
  adjuster_read for read-only operations; adjuster_write to create or update claims and activities.
