"""Everything the page needs behind the scenes: the agent, the tools and one background event loop.

Streamlit runs the page's script again on every click, and the agent's tools are asynchronous. So the
expensive things are built once (see ``get_services`` in ``app.py``), and every call to the agent goes
to one background event loop, which keeps a single connection to the MCP server open. The MCP server
runs as its own process over stdio (decision D4); the mock ClaimCenter API runs as another.

The slow part of starting is the search model (about 12 of the 16 seconds), and claims and follow-ups
do not need it. So the page appears at once: the model loads in a background thread, the agent is given
a ``LazyRetriever`` that waits for it only when a documentation question is asked, and the MCP server
is started in the background too.

Every call to the agent goes through ``Services``, which turns any failure into a plain message
(known gap G-24) so the page never shows a traceback or a key.
"""

import asyncio
import os
import sys
import threading
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from assistant.activity_creator import ActivityCreator
from assistant.graph import approve_again
from assistant.retrieval_backend import (
    BackendSettingsError,
    check_backend_settings,
    make_retriever,
    read_backend,
)
from assistant.retriever import RetrievalBackendError, RetrievalResult, Retriever
from data_pack.loaders import load_docs
from mcp_server.approval import secret_from_env
from ui.presenter import DEFAULT_PRODUCT, SEARCH_UNAVAILABLE, friendly_error

ROOT = Path(__file__).resolve().parents[1]
CALL_TIMEOUT_SECONDS = 120
SEARCH_WAIT_SECONDS = 120
DEFAULT_API_URL = "http://localhost:8080"
START_API_HINT = "uv run uvicorn mock_api.main:create_app_from_env --factory --host 127.0.0.1 --port 8080"
SERVER_NAMES = (
    "MOCK_CLIENT_ID",
    "MOCK_CLIENT_SECRET",
    "APPROVAL_SECRET",
    "MOCK_API_URL",
    "SHOW_TOOL_ERRORS",  # optional: 1 shows the MCP library's tool-refusal log lines again
)
REQUIRED_NAMES = (
    "OPENAI_API_KEY",
    "MOCK_CLIENT_ID",
    "MOCK_CLIENT_SECRET",
    "APPROVAL_SECRET",
)


class SetupError(Exception):
    """Something the page needs is missing. ``message`` is plain English and names no secret value."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class SearchUnavailable(RuntimeError):
    """The documentation search could not be loaded, so documentation questions cannot be answered."""


class LazyRetriever:
    """A Retriever whose index is still loading in the background. It waits only when it is asked."""

    def __init__(self, loading: "Future[Retriever]") -> None:
        self._loading = loading

    def ready(self) -> bool:
        """Whether the index has finished loading successfully."""
        return self._loading.done() and self._loading.exception() is None

    def failed(self) -> bool:
        """Whether loading finished with an error."""
        return self._loading.done() and self._loading.exception() is not None

    def problem(self) -> str | None:
        """A plain message when the search itself said what is wrong (e.g. the document store expired)."""
        if not self.failed():
            return None
        error = self._loading.exception()
        return str(error) if isinstance(error, RetrievalBackendError) else None

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        """Wait for the index if it is still loading, then search it."""
        try:
            retriever = self._loading.result(timeout=SEARCH_WAIT_SECONDS)
        except RetrievalBackendError:
            raise  # it already carries a plain message, e.g. "the document store has expired"
        except Exception as error:
            raise SearchUnavailable("The search model could not be loaded.") from error
        return retriever.retrieve(question, product, release)


class LoopRunner:
    """One event loop in a background thread, so async tools can be called from the page's sync code."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(
        self, coroutine: Coroutine[Any, Any, Any], timeout: float = CALL_TIMEOUT_SECONDS
    ) -> Any:
        """Run a coroutine on the loop and wait for its result. A timeout cancels it."""
        future: Future[Any] = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise


@dataclass(frozen=True)
class Outcome:
    """What one call to the agent came back with: a result, a waiting approval, or a plain error."""

    result: dict[str, Any] | None = None
    waiting: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class Status:
    """How ready the assistant is. Only documentation questions wait for the search model."""

    ready: bool
    error: str | None = None


@dataclass
class Services:
    """The agent and what the page needs to show: the graph, the creator, and the indexed releases."""

    graph: CompiledStateGraph
    creator: ActivityCreator
    runner: LoopRunner
    indexed: Mapping[str, list[str]] = field(default_factory=dict)
    search: LazyRetriever | None = None
    backend: str = (
        "openai"  # which search answers documentation questions: openai or local
    )

    def status(self) -> Status:
        """Whether the search model has finished loading (always ready when there is nothing to load)."""
        if self.search is None or self.search.ready():
            return Status(True)
        if self.search.failed():
            return Status(False, self.search.problem() or SEARCH_UNAVAILABLE)
        return Status(False)

    def products(self) -> list[str]:
        """The products that have documentation indexed (ClaimCenter, by default)."""
        return sorted(self.indexed) or [DEFAULT_PRODUCT]

    def has_docs(self, product: str, release: str) -> bool:
        """Whether documentation is indexed for this product and release."""
        return release in self.indexed.get(product, [])

    def _call(self, coroutine: Coroutine[Any, Any, Any]) -> Any:
        return self.runner.run(coroutine)

    def _outcome(self, state: dict[str, Any]) -> Outcome:
        interrupts = state.get("__interrupt__")
        return Outcome(
            result=state.get("result"),
            waiting=interrupts[0].value if interrupts else None,
        )

    def ask(self, text: str, product: str, release: str, thread_id: str) -> Outcome:
        """Send one user message. A failure becomes a plain message, never an exception."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self._call(
                self.graph.ainvoke(
                    {
                        "messages": [HumanMessage(text)],
                        "product": product,
                        "release": release,
                    },
                    config,
                )
            )
        except Exception as error:  # noqa: BLE001 - shown as a plain message
            return Outcome(error=friendly_error(error))
        return self._outcome(state)

    def decide(self, answer: str, thread_id: str) -> Outcome:
        """Answer the waiting approval. Only the exact string "approve" creates anything."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self._call(self.graph.ainvoke(Command(resume=answer), config))
        except Exception as error:  # noqa: BLE001
            return Outcome(error=friendly_error(error))
        return self._outcome(state)

    def repeat(self, thread_id: str) -> Outcome:
        """Send the approved draft again with the same reference (the API makes no second activity)."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = self._call(approve_again(self.graph, config, self.creator))
        except Exception as error:  # noqa: BLE001
            return Outcome(error=friendly_error(error))
        return Outcome(result=result)


def missing_setting_names(environ: Mapping[str, str]) -> list[str]:
    """The names (never the values) of the settings that are not filled in."""
    return [name for name in REQUIRED_NAMES if not environ.get(name, "").strip()]


def check_mock_api(base_url: str, timeout: float = 3) -> None:
    """Raise SetupError with the command to run if the mock API is not answering."""
    try:
        httpx.get(f"{base_url.rstrip('/')}/health", timeout=timeout).raise_for_status()
    except httpx.HTTPError as error:
        raise SetupError(
            f"The mock ClaimCenter API is not running at {base_url}. Start it in another "
            f"terminal with:\n\n{START_API_HINT}"
        ) from error


def connected_openai_search(environ: Mapping[str, str]) -> Retriever:
    """Connect to the OpenAI document store and check it is still there (it expires after 30 idle days)."""
    retriever = make_retriever("openai", environ)
    retriever.check_store()  # type: ignore[attr-defined]  # only the OpenAI search has it
    return retriever


def load_search() -> Retriever:
    """Load the embedding model and index the trainer's documents. This is the slow part of starting."""
    # Imported here, not at the top: these libraries are heavy (PyTorch).
    from assistant.embeddings import get_embeddings
    from assistant.rag import build_index
    from assistant.retrieval import LocalRetriever

    return LocalRetriever(build_index(get_embeddings()))


def _load_in_background(
    loading: "Future[Retriever]", load: Callable[[], Retriever]
) -> None:
    """Run the slow load, and hand the result (or the error) to whoever is waiting for it."""
    try:
        loading.set_result(load())
    except BaseException as error:  # noqa: BLE001 - kept and shown as a plain message
        loading.set_exception(error)


def start_loading(load: Callable[[], Retriever]) -> LazyRetriever:
    """Start the slow load in a background thread and return at once with a retriever that waits for it."""
    loading: Future[Retriever] = Future()
    threading.Thread(
        target=_load_in_background, args=(loading, load), daemon=True
    ).start()
    return LazyRetriever(loading)


async def _start_tools(client: Any) -> None:
    """Connect once, so the MCP server process is already running when the first claim is asked for."""
    async with client:
        await client.list_tools()


def _warm_tools(runner: LoopRunner, client: Any) -> None:
    try:
        runner.run(_start_tools(client))
    except Exception:  # noqa: BLE001 - the first real call will report any problem
        pass


def indexed_from_documents() -> dict[str, list[str]]:
    """The products and releases the trainer's documents cover. Instant: it only reads the files."""
    found: dict[str, set[str]] = {}
    for doc in load_docs():
        found.setdefault(doc.product, set()).add(doc.release)
    return {product: sorted(releases) for product, releases in found.items()}


def build_services(
    environ: Mapping[str, str] | None = None,
    load: Callable[[], Retriever] = load_search,
) -> Services:
    """Build the real agent quickly: the slow search model loads in the background.

    Raises ``SetupError`` with a plain message if a setting is missing or the mock API is down.
    """
    # These imports are heavy (the OpenAI client, FastMCP), so they wait until the page needs them.
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    from assistant.graph import build_graph
    from assistant.llm import get_llm
    from assistant.mcp_activities import McpActivityChecker
    from assistant.mcp_claims import McpClaimSource
    from assistant.mcp_creator import McpActivityCreator

    if environ is None:  # the real app: the program reads its own .env
        load_dotenv(ROOT / ".env")
        environ = os.environ
    missing = missing_setting_names(environ)
    if missing:
        raise SetupError(
            "These settings are not filled in yet, in the .env file: "
            + ", ".join(missing)
            + ". See .env.example for what each one is."
        )
    try:
        secret = secret_from_env(environ)
    except RuntimeError as error:
        raise SetupError(str(error)) from error
    try:
        backend = read_backend(environ)
        check_backend_settings(backend, environ)
    except BackendSettingsError as error:
        raise SetupError(error.message) from error
    check_mock_api(environ.get("MOCK_API_URL") or DEFAULT_API_URL)
    loader = load
    if backend == "openai" and load is load_search:
        loader = lambda: connected_openai_search(environ)  # noqa: E731 - connects, no local model to load
    search = start_loading(loader)
    runner = LoopRunner()
    client = Client(
        StdioTransport(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            env={name: environ[name] for name in SERVER_NAMES if environ.get(name)},
            cwd=str(ROOT),
        )
    )
    threading.Thread(target=_warm_tools, args=(runner, client), daemon=True).start()
    creator = McpActivityCreator(client, secret)
    graph = build_graph(
        get_llm(),
        search,
        McpClaimSource(client),
        McpActivityChecker(client),
        creator,
    )
    return Services(graph, creator, runner, indexed_from_documents(), search, backend)
