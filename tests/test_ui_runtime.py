"""Tests for what runs behind the page: the background loop, plain-message errors and the setup checks.

No test calls OpenAI, reads .env or starts a server. The agent is a scripted fake graph or the real graph
with scripted models.
"""

import asyncio
import threading
import time
from concurrent.futures import Future
from typing import Any

import httpx
import pytest
from langgraph.types import Command

from assistant.graph import build_graph
from tests.test_activity_draft import REQUEST, VALID, create_label, make_draft
from tests.test_agent_doc_qa import draft as answer_draft
from tests.test_agent_routing import (
    FakeChatModel,
    FakeChecker,
    FakeCreator,
    FakeRetriever,
    label,
)
from tests.test_claim_summary import FakeClaimSource
from ui import runtime
from ui.presenter import (
    AI_LIMIT_ERROR,
    GENERIC_ERROR,
    SEARCH_UNAVAILABLE,
    SLOW_ERROR,
)

PRODUCT = "Guidewire ClaimCenter"
RELEASE = "Kufri 2024.1"
FULL_ENVIRON = {
    "OPENAI_API_KEY": "openai-setting-value-for-tests",
    "OPENAI_VECTOR_STORE_ID": "vs_store_for_tests",  # these tests inject their own search; the OpenAI search has its own tests
    "MOCK_CLIENT_ID": "client-id-value",
    "MOCK_CLIENT_SECRET": "client-secret-value",
    "APPROVAL_SECRET": "approval-secret-value-123456",
}


@pytest.fixture(scope="module")
def runner() -> runtime.LoopRunner:
    return runtime.LoopRunner()


def real_graph(*scripted: Any, creator: FakeCreator | None = None):
    creator = creator or FakeCreator()
    graph = build_graph(
        FakeChatModel(*scripted),
        FakeRetriever(),
        FakeClaimSource(),
        FakeChecker(VALID),
        creator,
    )
    return graph, creator


def services(graph: Any, creator: Any, runner: runtime.LoopRunner) -> runtime.Services:
    return runtime.Services(graph, creator, runner, {PRODUCT: [RELEASE]})


# ---- the background loop ----------------------------------------------------------------------


def test_the_loop_runs_a_coroutine_on_another_thread_and_returns_its_result(
    runner,
) -> None:
    async def where() -> tuple[str, int]:
        await asyncio.sleep(0)
        return threading.current_thread().name, 7

    name, value = runner.run(where())
    assert value == 7 and name != threading.current_thread().name


def test_one_loop_serves_many_calls_so_a_connection_can_stay_open(runner) -> None:
    async def loop_id() -> int:
        return id(asyncio.get_running_loop())

    assert len({runner.run(loop_id()) for _ in range(5)}) == 1


def test_a_call_that_takes_too_long_times_out_instead_of_hanging(runner) -> None:
    async def forever() -> None:
        await asyncio.sleep(60)

    with pytest.raises(TimeoutError):
        runner.run(forever(), timeout=0.2)


def test_an_exception_inside_a_call_reaches_the_caller(runner) -> None:
    async def boom() -> None:
        raise ValueError("inside")

    with pytest.raises(ValueError, match="inside"):
        runner.run(boom())


# ---- talking to the agent ---------------------------------------------------------------------


def test_a_draft_comes_back_as_a_waiting_approval(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    outcome = services(graph, creator, runner).ask(REQUEST, PRODUCT, RELEASE, "t1")
    assert outcome.error is None
    assert outcome.result and outcome.result["status"] == "ready_for_approval"
    assert outcome.waiting and outcome.waiting["type"] == "approve_activity"
    assert creator.calls == []


def test_approving_creates_and_the_outcome_is_the_created_result(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    svc.ask(REQUEST, PRODUCT, RELEASE, "t1")
    outcome = svc.decide("approve", "t1")
    assert outcome.waiting is None and outcome.result["status"] == "created"
    assert len(creator.calls) == 1


def test_rejecting_writes_nothing(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    svc.ask(REQUEST, PRODUCT, RELEASE, "t1")
    outcome = svc.decide("reject", "t1")
    assert outcome.result["status"] == "rejected" and creator.calls == []


def test_repeating_goes_through_the_same_reference(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    svc.ask(REQUEST, PRODUCT, RELEASE, "t1")
    svc.decide("approve", "t1")
    svc.repeat("t1")
    assert len(creator.calls) == 2 and creator.calls[0] == creator.calls[1]


def test_repeating_with_nothing_approved_does_nothing(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    svc.ask(REQUEST, PRODUCT, RELEASE, "t1")
    assert svc.repeat("t1").result["status"] == "nothing_to_repeat"
    assert creator.calls == []


# ---- failures become plain messages (G-24) ----------------------------------------------------


class BrokenGraph:
    """A graph whose every call fails with the given error."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error

    async def aget_state(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            type("RateLimitError", (Exception,), {})("429 from sk-secret-123"),
            AI_LIMIT_ERROR,
        ),
        (KeyError("anything"), GENERIC_ERROR),
        (TimeoutError(), SLOW_ERROR),
    ],
)
def test_a_failing_agent_gives_a_plain_message_not_an_exception(
    runner, error, expected
) -> None:
    svc = services(BrokenGraph(error), FakeCreator(), runner)
    for outcome in (
        svc.ask("hello", PRODUCT, RELEASE, "t"),
        svc.decide("approve", "t"),
        svc.repeat("t"),
    ):
        assert outcome.error == expected and outcome.result is None
        assert "sk-" not in outcome.error and "429" not in outcome.error


def test_a_model_that_runs_out_of_answers_is_a_plain_message(runner) -> None:
    graph, creator = real_graph()  # nothing scripted: the first model call fails
    outcome = services(graph, creator, runner).ask("hello", PRODUCT, RELEASE, "t")
    assert outcome.error == GENERIC_ERROR


def test_the_conversation_still_works_after_a_failure(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    assert svc.ask("   ", PRODUCT, "Kufri 1999.9", "t").result["route"] == "rejected"
    assert svc.ask(REQUEST, PRODUCT, RELEASE, "t").waiting is not None


def test_resuming_the_graph_directly_still_needs_the_exact_word(runner) -> None:
    graph, creator = real_graph(create_label(), make_draft())
    svc = services(graph, creator, runner)
    svc.ask(REQUEST, PRODUCT, RELEASE, "t1")
    runner.run(
        graph.ainvoke(Command(resume="Approve"), {"configurable": {"thread_id": "t1"}})
    )
    assert creator.calls == []


# ---- the services' small helpers --------------------------------------------------------------


def test_the_products_and_documentation_come_from_what_is_indexed(runner) -> None:
    svc = runtime.Services(None, None, runner, {PRODUCT: [RELEASE]})  # type: ignore[arg-type]
    assert svc.products() == [PRODUCT]
    assert svc.has_docs(PRODUCT, RELEASE) and not svc.has_docs(PRODUCT, "Kufri 2023.2")
    assert not svc.has_docs("Other", RELEASE)


def test_with_nothing_indexed_the_default_product_is_still_offered(runner) -> None:
    assert runtime.Services(None, None, runner).products() == [PRODUCT]  # type: ignore[arg-type]


# ---- setup checks -----------------------------------------------------------------------------


def test_missing_settings_are_named_and_their_values_are_never_shown() -> None:
    environ = FULL_ENVIRON | {"MOCK_CLIENT_SECRET": "  ", "APPROVAL_SECRET": ""}
    assert runtime.missing_setting_names(environ) == [
        "MOCK_CLIENT_SECRET",
        "APPROVAL_SECRET",
    ]
    assert runtime.missing_setting_names(FULL_ENVIRON) == []


def test_building_without_settings_explains_what_to_fill_in_and_leaks_nothing() -> None:
    environ = FULL_ENVIRON | {"OPENAI_API_KEY": ""}
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(environ)
    message = raised.value.message
    assert "OPENAI_API_KEY" in message and ".env" in message
    for value in environ.values():
        assert not value or value not in message


def test_a_too_short_approval_secret_is_explained_by_name() -> None:
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(FULL_ENVIRON | {"APPROVAL_SECRET": "short"})
    assert "APPROVAL_SECRET" in raised.value.message and "16" in raised.value.message


def test_an_api_that_is_not_running_gives_the_command_to_start_it(monkeypatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(FULL_ENVIRON | {"MOCK_API_URL": "http://localhost:9"})
    assert "not running at http://localhost:9" in raised.value.message
    assert runtime.START_API_HINT in raised.value.message


def test_an_api_that_answers_passes_the_check(monkeypatch) -> None:
    seen: list[str] = []

    def ok(url: str, **kwargs: Any) -> httpx.Response:
        seen.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", ok)
    runtime.check_mock_api("http://localhost:8080/")
    assert seen == ["http://localhost:8080/health"]


def test_an_api_that_answers_with_an_error_fails_the_check(monkeypatch) -> None:
    def bad(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(500, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", bad)
    with pytest.raises(runtime.SetupError):
        runtime.check_mock_api("http://localhost:8080")


def test_the_setup_checks_do_not_read_the_env_file_when_settings_are_passed_in(
    monkeypatch,
) -> None:
    called: list[Any] = []
    monkeypatch.setattr(runtime, "load_dotenv", lambda *a, **k: called.append(a))
    with pytest.raises(runtime.SetupError):
        runtime.build_services({})
    assert called == []


# ---- connecting to the document search in the background -----------------------------------------------


class Searcher:
    """A finished search index: it answers with one fixed piece of text."""

    def retrieve(self, question: str, product: str, release: str):
        return FakeRetriever().retrieve(question, product, release)


def loaded(result: Any = None) -> Future:
    future: Future = Future()
    future.set_result(result or Searcher())
    return future


def failed() -> Future:
    future: Future = Future()
    future.set_exception(OSError("could not read the model with sk-secret-1"))
    return future


def test_the_lazy_retriever_reports_loading_ready_and_failed() -> None:
    waiting: Future = Future()
    lazy = runtime.LazyRetriever(waiting)
    assert not lazy.ready() and not lazy.failed()
    waiting.set_result(Searcher())
    assert lazy.ready() and not lazy.failed()
    broken = runtime.LazyRetriever(failed())
    assert broken.failed() and not broken.ready()


def test_a_search_asked_early_waits_for_the_load_and_then_answers() -> None:
    waiting: Future = Future()
    lazy = runtime.LazyRetriever(waiting)
    threading.Timer(0.3, waiting.set_result, args=(Searcher(),)).start()
    start = time.time()
    result = lazy.retrieve("question", "Guidewire ClaimCenter", "Kufri 2024.1")
    assert time.time() - start >= 0.25
    assert result.status == "no_documentation_for_release"  # the fixed fake's answer


def test_a_search_after_a_failed_load_says_the_search_is_unavailable() -> None:
    with pytest.raises(runtime.SearchUnavailable) as raised:
        runtime.LazyRetriever(failed()).retrieve("q", "p", "r")
    assert "sk-secret" not in str(raised.value)


def test_a_search_that_never_finishes_loading_gives_up(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "SEARCH_WAIT_SECONDS", 0.2)
    with pytest.raises(runtime.SearchUnavailable):
        runtime.LazyRetriever(Future()).retrieve("q", "p", "r")


def test_the_background_loader_hands_over_the_result_or_the_error() -> None:
    good: Future = Future()
    runtime._load_in_background(good, lambda: "index")
    assert good.result() == "index"
    bad: Future = Future()

    def boom() -> str:
        raise OSError("no model")

    runtime._load_in_background(bad, boom)
    assert isinstance(bad.exception(), OSError)


def test_the_status_follows_the_search_model(runner) -> None:
    def status(search) -> runtime.Status:
        return runtime.Services(None, None, runner, {}, search).status()  # type: ignore[arg-type]

    assert status(None) == runtime.Status(True)
    assert status(runtime.LazyRetriever(Future())) == runtime.Status(False)
    assert status(runtime.LazyRetriever(loaded())) == runtime.Status(True)
    assert status(runtime.LazyRetriever(failed())) == runtime.Status(
        False, SEARCH_UNAVAILABLE
    )


def test_the_indexed_releases_come_from_the_documents_instantly_and_match_the_store() -> (
    None
):
    """The page's release list is read from the trainer's files, and equals what the store is given."""
    from assistant.openai_store import section_files
    from data_pack.loaders import load_docs

    uploaded: dict[str, set[str]] = {}
    for item in section_files(load_docs()):
        uploaded.setdefault(item.attributes["product"], set()).add(
            item.attributes["release"]
        )
    expected = {product: sorted(releases) for product, releases in uploaded.items()}
    assert runtime.indexed_from_documents() == expected


def lazy_graph(loading: Future, *scripted: Any, creator: FakeCreator | None = None):
    creator = creator or FakeCreator()
    graph = build_graph(
        FakeChatModel(*scripted),
        runtime.LazyRetriever(loading),
        FakeClaimSource(),
        FakeChecker(VALID),
        creator,
    )
    return graph, creator


def test_claims_and_follow_ups_work_while_the_search_model_is_still_loading(
    runner,
) -> None:
    graph, creator = lazy_graph(
        Future(), create_label(), make_draft()
    )  # never finishes loading
    svc = services(graph, creator, runner)
    start = time.time()
    outcome = svc.ask(REQUEST, PRODUCT, RELEASE, "early")
    assert time.time() - start < 5
    assert outcome.waiting is not None and outcome.error is None
    assert svc.decide("approve", "early").result["status"] == "created"


def test_a_documentation_question_asked_early_waits_then_gets_its_answer(
    runner,
) -> None:
    waiting: Future = Future()
    graph, creator = lazy_graph(waiting, label("doc_question"), answer_draft())
    svc = services(graph, creator, runner)
    from tests.fake_search import offline_retriever

    index = offline_retriever()
    threading.Timer(0.4, waiting.set_result, args=(index,)).start()
    start = time.time()
    outcome = svc.ask(
        "how long does an access token last", PRODUCT, RELEASE, "early-doc"
    )
    assert time.time() - start >= 0.35
    assert outcome.error is None and outcome.result["route"] == "doc_question"


def test_a_documentation_question_after_a_failed_load_gets_the_plain_message(
    runner,
) -> None:
    graph, creator = lazy_graph(failed(), label("doc_question"))
    outcome = services(graph, creator, runner).ask(
        "how long does a token last", PRODUCT, RELEASE, "bad"
    )
    assert outcome.error == SEARCH_UNAVAILABLE and outcome.result is None
    assert "sk-secret" not in outcome.error


def test_starting_the_load_returns_at_once_and_the_model_arrives_later() -> None:
    def slow() -> Searcher:
        time.sleep(0.8)
        return Searcher()

    start = time.time()
    search = runtime.start_loading(slow)
    assert time.time() - start < 0.4  # the caller is not held up by the slow load
    assert not search.ready() and not search.failed()
    search.retrieve("q", "Guidewire ClaimCenter", "Kufri 2024.1")  # waits for the rest
    assert search.ready()


def test_a_load_that_raises_is_reported_as_failed_not_lost() -> None:
    def boom() -> Searcher:
        raise OSError("no disk")

    search = runtime.start_loading(boom)
    with pytest.raises(runtime.SearchUnavailable):
        search.retrieve("q", "p", "r")
    assert search.failed()
