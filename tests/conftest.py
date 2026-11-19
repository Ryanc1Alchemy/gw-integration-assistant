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


@pytest.fixture(autouse=True)
def no_saved_store_id(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test reads or writes the real file where ``sync`` saves the store's ID.

    Each test starts as on a fresh clone (nothing saved), so a saved ID on the developer's own machine can
    never change a result, and a test can never overwrite it.
    """
    from assistant import openai_store

    monkeypatch.setattr(
        openai_store,
        "STORE_ID_FILE",
        tmp_path_factory.mktemp("store_id") / ".env.vector-store",
    )
