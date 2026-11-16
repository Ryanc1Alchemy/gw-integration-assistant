"""Errors in the trainer's format (doc3): timestamp, status, error, errors[], path."""

from collections.abc import Callable, Mapping
from datetime import datetime
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class ApiError(Exception):
    """An error the API reports to the caller in the trainer's error format."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        field: str = "",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.field = field
        self.headers = dict(headers or {})


class ApiErrors(Exception):
    """An error response that lists several problems at once, each as an errors[] entry."""

    def __init__(self, status: int, entries: list[dict[str, str]]) -> None:
        super().__init__(f"{len(entries)} problem(s)")
        self.status = status
        self.entries = entries


def build_error_body(
    status: int, errors: list[dict[str, str]], path: str, now: datetime
) -> dict[str, Any]:
    """Build the standard error body described in doc3."""
    return {
        "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
        "error": HTTPStatus(status).phrase,
        "errors": errors,
        "path": path,
    }


def _entry(field: str, code: str, message: str) -> dict[str, str]:
    """One item of the errors[] list."""
    return {"field": field, "code": code, "message": message}


def install_error_handlers(app: FastAPI, clock: Callable[[], datetime]) -> None:
    """Make every error the app can raise use the trainer's error body."""

    def respond(
        request: Request,
        status: int,
        errors: list[dict[str, str]],
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        body = build_error_body(status, errors, request.url.path, clock())
        return JSONResponse(body, status_code=status, headers=dict(headers or {}))

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return respond(
            request, exc.status, [_entry(exc.field, exc.code, exc.message)], exc.headers
        )

    @app.exception_handler(ApiErrors)
    async def handle_api_errors(request: Request, exc: ApiErrors) -> JSONResponse:
        return respond(request, exc.status, exc.entries)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = []
        for item in exc.errors():
            location = [str(part) for part in item["loc"][1:]] or [str(item["loc"][0])]
            name = ".".join(location)
            if item["type"] == "missing":
                errors.append(_entry(name, "REQUIRED_FIELD", f"{name} is required."))
            else:
                errors.append(_entry(name, "INVALID_VALUE", f"{name}: {item['msg']}"))
        return respond(request, 400, errors)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = HTTPStatus(exc.status_code).phrase.upper().replace(" ", "_")
        return respond(request, exc.status_code, [_entry("", code, str(exc.detail))])

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        message = "Something went wrong on the server. Try again later."
        return respond(request, 500, [_entry("", "INTERNAL_ERROR", message)])
