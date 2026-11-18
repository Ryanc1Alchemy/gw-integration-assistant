"""A fresh, in-memory copy of the whole app for one golden case.

Each case gets its own mock API, MCP server and agent graph, so one case cannot change another's
result (an approval used, an activity created). The clock is fixed, so results do not change from day
to day. Only the language model and the document search are passed in: the real ones for a live run,
scripted fakes in the runner's own tests.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from fastapi.testclient import TestClient
from fastmcp import Client
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from assistant.graph import build_graph
from assistant.mcp_activities import McpActivityChecker
from assistant.mcp_claims import McpClaimSource
from assistant.mcp_creator import McpActivityCreator
from assistant.retriever import Retriever
from mcp_server.mock_client import MockApiClient
from mcp_server.server import build_server
from mock_api.main import create_app
from mock_api.settings import Settings

PRODUCT = "Guidewire ClaimCenter"
CLIENT_ID = "evaluation-client"
CLIENT_SECRET = "evaluation-client-password"
APPROVAL_SECRET = "evaluation-approval-secret-value"
TODAY = date(2026, 11, 16)
NOW = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)


@dataclass
class Posted:
    """One activity the app tried to create: what it sent and what the API answered."""

    status: int
    body: dict[str, Any]
    response: dict[str, Any]


class Recorder:
    """The mock API's test client, remembering every activity request and its answer."""

    def __init__(self, inner: TestClient) -> None:
        self.inner = inner
        self.posted: list[Posted] = []

    def get(self, url: str, *, headers: dict[str, str]) -> Any:
        return self.inner.get(url, headers=headers)

    def post(self, url: str, *, json: Any, headers: dict[str, str]) -> Any:
        response = self.inner.post(url, json=json, headers=headers)
        if isinstance(json, dict) and "claimId" in json:  # an activity, not the login
            self.posted.append(Posted(response.status_code, json, response.json()))
        return response


class World:
    """The app for one case: the API, the MCP server and (when a model is given) the agent graph."""

    def __init__(
        self, model: BaseChatModel | None, retriever: Retriever | None
    ) -> None:
        app = create_app(
            Settings(
                client_id=CLIENT_ID, client_secret=CLIENT_SECRET, clock=lambda: NOW
            )
        )
        self.http = Recorder(TestClient(app))
        api = MockApiClient(self.http, CLIENT_ID, CLIENT_SECRET)
        self.server = build_server(
            api, clock=lambda: NOW, approval_secret=APPROVAL_SECRET
        )
        self.mcp = Client(self.server)
        self.creator = McpActivityCreator(self.mcp, APPROVAL_SECRET, clock=lambda: NOW)
        self.config: dict[str, Any] = {"configurable": {"thread_id": "evaluation"}}
        self.graph = None
        if model is not None and retriever is not None:
            self.graph = build_graph(
                model,
                retriever,
                McpClaimSource(self.mcp),
                McpActivityChecker(self.mcp),
                self.creator,
                today=lambda: TODAY,
            )

    def api_headers(self, release: str) -> dict[str, str]:
        """Headers for talking to the mock API directly: a fresh login and the release."""
        login = self.http.inner.post(
            "/auth/token", json={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
        )
        return {
            "Authorization": f"Bearer {login.json()['access_token']}",
            "X-GW-Release": release,
        }

    def activities(self, claim_id: str, release: str) -> list[dict[str, Any]]:
        """The activities the API holds for a claim."""
        response = self.http.inner.get(
            f"/claims/{claim_id}/activities", headers=self.api_headers(release)
        )
        return response.json()

    async def ask(self, release: str, text: str) -> dict[str, Any]:
        """One user message through the agent graph; returns the graph's final state."""
        assert self.graph is not None, "this case needs a model"
        return await self.graph.ainvoke(
            {"messages": [HumanMessage(text)], "product": PRODUCT, "release": release},
            self.config,
        )
