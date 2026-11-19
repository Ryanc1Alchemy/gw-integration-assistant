"""Tests for setting up the document search: the OpenAI vector store, the only document search.

Everything uses fakes: OpenAI is a fake client, so nothing here calls OpenAI or reads a key.
"""

import sys
from pathlib import Path
from typing import Any

import pytest

from assistant import openai_store
from assistant.openai_retriever import EXPIRED_MESSAGE, OpenAIRetriever
from assistant.retrieval_backend import (
    BackendSettingsError,
    check_backend_settings,
    make_retriever,
)
from assistant.retriever import RetrievalBackendError
from evaluation import run
from tests.fake_openai import FakeOpenAI
from tests.test_agent_routing import FakeChatModel
from tests.test_ui_runtime import FULL_ENVIRON, Searcher, loaded
from ui import runtime
from ui.presenter import SEARCH_UNAVAILABLE, friendly_error

KEY = FULL_ENVIRON["OPENAI_API_KEY"]
NO_STORE_ENVIRON = {
    k: v for k, v in FULL_ENVIRON.items() if k != "OPENAI_VECTOR_STORE_ID"
}
STORE = "vs_test_store_123"
OPENAI_ENV = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": STORE}


# ---- there is one search, and an old RETRIEVAL_BACKEND setting changes nothing -------------------


@pytest.mark.parametrize("value", ["local", "chroma", "", "openai"])
def test_an_old_retrieval_backend_setting_is_ignored(value: str) -> None:
    """A .env written when there was a choice still works: the document search is always OpenAI."""
    environ = OPENAI_ENV | {"RETRIEVAL_BACKEND": value}
    check_backend_settings(environ)  # no error
    retriever = make_retriever(environ, lambda e: FakeOpenAI())
    assert isinstance(retriever, OpenAIRetriever)


def test_the_local_search_code_is_gone() -> None:
    import importlib

    for name in (
        "assistant.embeddings",
        "assistant.rag",
        "assistant.retrieval",
        "assistant.ask",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_the_retrieval_setting_is_not_in_the_example_env_file() -> None:
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text(
        encoding="utf-8"
    )
    assert "RETRIEVAL_BACKEND" not in example


# ---- missing settings: one plain message, never a silent fallback -------------------------------


def test_openai_without_a_store_says_it_is_not_set_up_and_gives_one_command() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings({"OPENAI_API_KEY": KEY})
    message = raised.value.message
    assert "isn't set up yet" in message and "start the app again" in message
    assert message.endswith("uv run python -m assistant.openai_store sync")
    assert "copy" not in message.lower() and "OPENAI_VECTOR_STORE_ID" not in message


def test_a_saved_store_id_is_enough_so_nothing_needs_copying_into_env(
    tmp_path: Path,
) -> None:
    saved = tmp_path / "saved-id"
    openai_store.save_store_id(STORE, saved)
    check_backend_settings({"OPENAI_API_KEY": KEY}, saved)  # no error
    client = FakeOpenAI()
    retriever = make_retriever({"OPENAI_API_KEY": KEY}, lambda e: client, saved)
    assert isinstance(retriever, OpenAIRetriever) and retriever._store_id == STORE


def test_the_saved_store_id_wins_over_an_old_one_in_the_settings(
    tmp_path: Path,
) -> None:
    saved = tmp_path / "saved-id"
    openai_store.save_store_id("vs_new_one", saved)
    retriever = make_retriever(
        OPENAI_ENV | {"OPENAI_VECTOR_STORE_ID": "vs_old_dead"},
        lambda e: FakeOpenAI(),
        saved,
    )
    assert retriever._store_id == "vs_new_one"


def test_openai_without_a_key_names_the_key() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings({"OPENAI_VECTOR_STORE_ID": STORE})
    assert "OPENAI_API_KEY" in raised.value.message


def test_openai_with_both_missing_names_the_key_first_and_gives_one_message() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings({"OPENAI_API_KEY": "  "})
    message = raised.value.message
    assert message.startswith("Document search needs OPENAI_API_KEY")
    assert "RETRIEVAL_BACKEND" not in message


def test_the_message_never_contains_a_setting_value() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings({"OPENAI_API_KEY": KEY})
    assert KEY not in raised.value.message


# ---- building the retriever -------------------------------------------------------------------


def test_the_search_builds_an_openai_retriever_for_the_store_in_the_settings() -> None:
    client = FakeOpenAI()
    retriever = make_retriever(
        OPENAI_ENV | {"OPENAI_VECTOR_STORE_ID": f" {STORE} "},
        lambda env: client,
    )
    assert isinstance(retriever, OpenAIRetriever) and retriever._store_id == STORE
    assert retriever._client is client


def test_the_search_refuses_without_its_settings_and_builds_no_client() -> None:
    built: list[Any] = []
    with pytest.raises(BackendSettingsError):
        make_retriever({"OPENAI_API_KEY": KEY}, lambda env: built.append(env))
    assert built == []


def test_importing_the_setup_does_not_load_the_openai_library_or_the_old_search_model() -> (
    None
):
    import subprocess
    from pathlib import Path

    code = (
        "import sys, assistant.retrieval_backend; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('openai', 'sentence_transformers', 'torch')]; "
        "sys.exit(1 if bad else 0)"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# ---- the app's start-up -----------------------------------------------------------------------


def build(monkeypatch: pytest.MonkeyPatch, environ: dict[str, str], **kwargs: Any):
    """build_services with the slow and external parts replaced, returning the services and the loader."""
    import assistant.llm

    monkeypatch.setattr(runtime, "check_mock_api", lambda url: None)
    monkeypatch.setattr(runtime, "_warm_tools", lambda *a, **k: None)
    monkeypatch.setattr(assistant.llm, "get_llm", lambda: FakeChatModel())
    seen: dict[str, Any] = {}

    def start(load: Any) -> runtime.LazyRetriever:
        seen["load"] = load
        return runtime.LazyRetriever(loaded())

    monkeypatch.setattr(runtime, "start_loading", start)
    return runtime.build_services(environ, **kwargs), seen


class CheckedSearcher(Searcher):
    """A connected OpenAI search: it records that the start-up check was made."""

    checked = 0

    def check_store(self) -> None:
        CheckedSearcher.checked += 1


def test_start_up_uses_the_openai_search_and_checks_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[Any] = []
    CheckedSearcher.checked = 0
    monkeypatch.setattr(
        runtime,
        "make_retriever",
        lambda env: (made.append(env), CheckedSearcher())[1],
    )
    environ = FULL_ENVIRON | {"OPENAI_VECTOR_STORE_ID": STORE}
    _, seen = build(monkeypatch, environ)
    assert seen["load"]() is not None and made == [environ]
    assert CheckedSearcher.checked == 1  # the store was checked when the app started


def test_an_injected_loader_is_still_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = lambda: Searcher()  # noqa: E731
    environ = FULL_ENVIRON | {"OPENAI_VECTOR_STORE_ID": STORE}
    _, seen = build(monkeypatch, environ, load=mine)
    assert seen["load"] is mine


def test_start_up_stops_with_the_plain_message_when_openai_settings_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(runtime, "start_loading", lambda load: started.append(load))
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(NO_STORE_ENVIRON)
    message = raised.value.message
    assert "isn't set up yet" in message and "assistant.openai_store sync" in message
    assert started == []  # nothing started, and nothing else answers instead


def test_an_openai_search_failure_shows_its_own_plain_message() -> None:
    assert friendly_error(RetrievalBackendError(EXPIRED_MESSAGE)) == EXPIRED_MESSAGE
    assert friendly_error(RetrievalBackendError("")) == SEARCH_UNAVAILABLE
    assert friendly_error(runtime.SearchUnavailable("x")) == SEARCH_UNAVAILABLE


def failed_with(error: Exception) -> runtime.LazyRetriever:
    from concurrent.futures import Future

    future: Future = Future()
    future.set_exception(error)
    return runtime.LazyRetriever(future)


def test_an_expired_store_found_at_start_up_is_shown_in_plain_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeOpenAI()
    store_id = openai_store.sync(client, None, openai_store.load_docs(), lambda _: None)
    client.stores[store_id].status = "expired"  # type: ignore[attr-defined]
    monkeypatch.setattr(
        runtime, "make_retriever", lambda env: OpenAIRetriever(client, store_id)
    )
    with pytest.raises(RetrievalBackendError) as raised:
        runtime.connected_openai_search({})
    assert str(raised.value) == EXPIRED_MESSAGE


def test_the_page_status_says_the_store_expired_not_that_a_model_failed() -> None:
    search = failed_with(RetrievalBackendError(EXPIRED_MESSAGE))
    services = runtime.Services(None, None, None, search=search)  # type: ignore[arg-type]
    status = services.status()
    assert status.ready is False and status.error == EXPIRED_MESSAGE


def test_a_model_load_failure_still_shows_the_generic_search_message() -> None:
    search = failed_with(OSError("could not read the model with sk-secret-1"))
    services = runtime.Services(None, None, None, search=search)  # type: ignore[arg-type]
    assert services.status().error == SEARCH_UNAVAILABLE


def test_a_documentation_question_after_a_failed_start_up_gets_the_plain_message() -> (
    None
):
    search = failed_with(RetrievalBackendError(EXPIRED_MESSAGE))
    with pytest.raises(RetrievalBackendError) as raised:
        search.retrieve("How long does a token last?", "p", "r")
    assert friendly_error(raised.value) == EXPIRED_MESSAGE


# ---- the golden-set runner --------------------------------------------------------------------


def test_the_runner_says_which_search_a_live_run_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run,
        "real_setup",
        lambda: (lambda case: FakeChatModel(), Searcher()),
    )
    monkeypatch.setattr(run, "run_cases", lambda *a, **k: [])
    lines: list[str] = []
    run.main(["--case", "G07"], out=lines.append)
    assert "Search: openai." in lines[0]


def test_a_missing_openai_setting_stops_the_runner_with_the_plain_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import assistant.llm

    monkeypatch.setattr(assistant.llm, "get_llm", lambda: FakeChatModel())
    monkeypatch.delenv("OPENAI_VECTOR_STORE_ID", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-tests")
    code = run.main(["--case", "G07"], out=lambda _: None)  # openai is the default
    err = capsys.readouterr().err
    assert (
        code == 2
        and "assistant.openai_store sync" in err
        and "fake-key-for-tests" not in err
    )


def test_the_runner_has_no_backend_choice_any_more() -> None:
    with pytest.raises(SystemExit):
        run.main(["--backend", "local"], out=lambda _: None)
    import inspect

    assert not inspect.signature(run.real_setup).parameters
