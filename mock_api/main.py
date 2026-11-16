"""The mock ClaimCenter API: health, login and reading a claim.

It follows the trainer's OpenAPI file (``contracts/claimcenter_openapi.json``). Claims are
returned exactly as supplied in the trainer's ``claims.json``.
"""

import os
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header
from pydantic import BaseModel

from contracts.releases import UnknownReleaseError, resolve_release
from data_pack.loaders import DATA_DIR, load_json
from mock_api.auth import TokenStore, credentials_match, parse_bearer
from mock_api.errors import ApiError, install_error_handlers
from mock_api.rate_limit import RateLimiter
from mock_api.settings import Settings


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
        claim = claims.get(claimId)
        if claim is None:
            raise ApiError(
                404,
                "CLAIM_NOT_FOUND",
                f"No claim with ID {claimId!r} exists.",
                field="claimId",
            )
        return claim

    return app


def create_app_from_env() -> FastAPI:
    """Build the API from ``.env``. Run it with ``uvicorn mock_api.main:create_app_from_env --factory``."""
    load_dotenv()
    return create_app(Settings.from_env(os.environ))
