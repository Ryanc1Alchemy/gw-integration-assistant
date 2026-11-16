# Guidewire ClaimCenter Glossary
**Product:** Guidewire ClaimCenter  |  **Release:** Kufri 2024.1

---

| Term             | Definition |
|------------------|------------|
| Claim            | A formal request by an insured for financial compensation under an insurance policy following a covered loss event. |
| Activity         | A task item linked to a claim that tracks work to be completed, such as an inspection, document request, or follow-up action. |
| Adjuster         | A ClaimCenter user with authority to assess, manage, set reserves, and close claims. Required role for Open and Close transitions. |
| FNOL             | First Notice of Loss. The initial report submitted by or on behalf of the insured when a covered event occurs. |
| Insured          | The person or legal entity covered by the insurance policy. |
| Loss Date        | The date on which the covered event (loss) occurred. Used for coverage validation and reporting. |
| Loss Type        | The category of the covered loss: Auto, Property, Liability, WorkersComp, or Marine. |
| Policy           | The insurance contract that defines coverage, limits, exclusions and the insured party. |
| Reserve          | A financial provision set aside by the insurer to cover the estimated cost of an open claim. |
| Reopened         | A claim status indicating that a previously Closed claim has been reactivated due to new evidence or a dispute. |
| reopenReason     | A free-text field (max 500 chars) required when transitioning a claim from Closed to Reopened. Introduced in Kufri 2024.1. |
| activityType     | The classification of an activity. Allowed values (case-sensitive): inspection, followup, document_request. |
| dueDate          | The target date by which an activity must be completed. Must be a present or future date in YYYY-MM-DD format. |
| X-GW-Release     | HTTP request header specifying the Guidewire product release version, e.g. "Kufri 2024.1". Used to pin API behaviour to a specific release. |
| Bearer Token     | A short-lived credential (JWT) used to authenticate API requests. Obtained via POST /auth/token and valid for 3600 seconds. |
| totalIncurredLoss| The total financial exposure on a claim, including outstanding reserves and payments already made. Introduced in Kufri 2023.2. |
