"""Shared fixtures: a mock API whose clock the tests control."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mock_api.main import create_app
from mock_api.settings import Settings
from tests.helpers import CLIENT_ID, CLIENT_SECRET, FakeClock


@pytest.fixture
def clock() -> FakeClock:
    """A fake clock that starts on 16 November 2026."""
    return FakeClock()


@pytest.fixture
def app(clock: FakeClock) -> FastAPI:
    """The mock API with a test credential and the fake clock."""
    return create_app(
        Settings(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, clock=clock)
    )


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """A client for the mock API."""
    return TestClient(app)
