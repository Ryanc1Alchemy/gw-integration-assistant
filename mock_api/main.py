"""The mock ClaimCenter API: health, login, claims and activities.

It follows the trainer's OpenAPI file (``contracts/claimcenter_openapi.json``). Claims are
returned exactly as supplied in the trainer's ``claims.json``. Editing a claim (PATCH)
comes in a later branch.
"""

import os
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, Header, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from contracts.activity import validate_activity
from contracts.releases import UnknownReleaseError, resolve_release
from data_pack.loaders import DATA_DIR, load_json
from mock_api.activities import (
    ACTIVITY_STATUSES,
    DUPLICATE_MESSAGE,
    ActivityStore,
    DuplicateKeyError,
)
from mock_api.auth import TokenStore, credentials_match, parse_bearer
from mock_api.errors import ApiError, ApiErrors, install_error_handlers
from mock_api.rate_limit import RateLimiter
from mock_api.settings import Settings

OPEN_STATES = ("Open", "Reopened")


class TokenRequest(BaseModel):
    """The body of POST /auth/token."""

    client_id: str
    client_secret: str


class TokenResponse(BaseModel):
    """The token the API hands out."""

    access_token: str
    token_type: str = "Bearer"
    expires_in: int


def create_app(settings: Settings) -> FastAPI:
    """Build the API. Tests pass their own settings and clock."""
    app = FastAPI(
        title="ClaimCenter Mock API",
        description="Fictional mock of the Guidewire ClaimCenter REST API for integration training. "
        "Not a real Guidewire product.",
    )
    install_error_handlers(app, settings.clock)
    tokens = TokenStore(settings.token_ttl_seconds, settings.clock)
    limiter = RateLimiter(settings.rate_limit_per_minute, settings.clock)
    store = ActivityStore(settings.clock)
    claims: dict[str, dict[str, Any]] = {
        claim["claimId"]: claim for claim in load_json(DATA_DIR / "claims.json")
    }

    def request_release(
        authorization: Annotated[str | None, Header()] = None,
        x_gw_release: Annotated[str | None, Header()] = None,
    ) -> str:
        """Check the token, count the request, and work out which release to behave as."""
        client_id = tokens.client_for(parse_bearer(authorization))
        limiter.check(client_id)
        try:
            return resolve_release(x_gw_release)
        except UnknownReleaseError as exc:
            raise ApiError(
                400, "UNKNOWN_RELEASE", str(exc), field="X-GW-Release"
            ) from exc

    def find_claim(claim_id: str) -> dict[str, Any]:
        """Return the claim, or raise a 404 if it does not exist."""
        claim = claims.get(claim_id)
        if claim is None:
            raise ApiError(
                404,
                "CLAIM_NOT_FOUND",
                f"No claim with ID {claim_id!r} exists.",
                field="claimId",
            )
        return claim

    @app.get("/health")
    def health() -> dict[str, str]:
        """Say the server is running. No token needed."""
        return {"status": "ok"}

    @app.post("/auth/token", operation_id="postAuthToken")
    def post_auth_token(body: TokenRequest) -> TokenResponse:
        """Exchange the demo client credentials for a short-lived Bearer token."""
        limiter.check(body.client_id)
        if not credentials_match(
            settings.client_id,
            settings.client_secret,
            body.client_id,
            body.client_secret,
        ):
            raise ApiError(
                401,
                "INVALID_CREDENTIALS",
                "The client_id or client_secret is not correct.",
                field="client_secret",
            )
        return TokenResponse(
            access_token=tokens.issue(body.client_id),
            expires_in=settings.token_ttl_seconds,
        )

    @app.get("/claims/{claimId}", operation_id="getClaimById", response_model=None)
    def get_claim_by_id(
        claimId: str, release: Annotated[str, Depends(request_release)]
    ) -> dict[str, Any]:
        """Return one claim exactly as supplied, or a 404 if it does not exist."""
        return find_claim(claimId)

    @app.get(
        "/claims/{claimId}/activities",
        operation_id="listClaimActivities",
        response_model=None,
    )
    def list_claim_activities(
        claimId: str,
        release: Annotated[str, Depends(request_release)],
        status: Annotated[str | None, Query()] = None,
    ) -> list[dict[str, Any]]:
        """List a claim's activities, newest first, optionally filtered by status."""
        find_claim(claimId)
        if status is not None and status not in ACTIVITY_STATUSES:
            raise ApiError(
                400,
                "INVALID_VALUE",
                f"status must be one of: {', '.join(ACTIVITY_STATUSES)}. You sent {status!r}.",
                field="status",
            )
        return store.list_for_claim(claimId, status)

    @app.post(
        "/claims/{claimId}/activities",
        operation_id="createActivity",
        status_code=201,
        response_model=None,
    )
    def create_activity(
        claimId: str,
        payload: Annotated[Any, Body()],
        release: Annotated[str, Depends(request_release)],
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> JSONResponse:
        """Create an activity on an open claim, at most once for each Idempotency-Key.

        The checks run in this order: the claim exists, the key is present, the key has not
        been used, the draft is valid, and the claim is open.
        """
        claim = find_claim(claimId)
        key = (idempotency_key or "").strip()
        if not key:
            raise ApiError(
                400,
                "IDEMPOTENCY_KEY_REQUIRED",
                "Send an Idempotency-Key header. It must be unique for each approved "
                "activity, so a repeated request cannot create a duplicate.",
                field="Idempotency-Key",
            )
        if store.has_key(key):
            raise ApiError(
                409, "DUPLICATE_ACTIVITY", DUPLICATE_MESSAGE, field="Idempotency-Key"
            )
        issues = validate_activity(payload, claimId, today=settings.clock().date())
        if issues:
            raise ApiErrors(400, [issue.model_dump() for issue in issues])
        if claim["status"] not in OPEN_STATES:
            code = "CLAIM_CLOSED" if claim["status"] == "Closed" else "CLAIM_NOT_OPEN"
            hint = (
                " Reopen the claim first, then create the activity."
                if claim["status"] == "Closed"
                else ""
            )
            raise ApiError(
                409,
                code,
                f"Claim {claimId} is {claim['status']}, so no new activities can be added. "
                f"Activities need an Open or Reopened claim.{hint}",
                field="claimId",
            )
        try:
            activity = store.create(claim, payload, release, key)
        except DuplicateKeyError as exc:
            raise ApiError(
                409, "DUPLICATE_ACTIVITY", DUPLICATE_MESSAGE, field="Idempotency-Key"
            ) from exc
        return JSONResponse(activity, status_code=201)

    return app


def create_app_from_env() -> FastAPI:
    """Build the API from ``.env``. Run it with ``uvicorn mock_api.main:create_app_from_env --factory``."""
    load_dotenv()
    return create_app(Settings.from_env(os.environ))
