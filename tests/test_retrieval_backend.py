"""Tests for choosing the search backend: local (the default) or the OpenAI vector store.

Everything uses fakes. The local search is built with the fake embedder, and OpenAI is a fake client, so
nothing here calls OpenAI, loads the real search model or reads a key.
"""

import sys
from typing import Any

import pytest

from assistant import retrieval_backend as backend
from assistant.openai_retriever import OpenAIRetriever
from assistant.retrieval import LocalRetriever
from assistant.retrieval_backend import (
    BackendSettingsError,
    check_backend_settings,
    make_retriever,
    read_backend,
)
from assistant.retriever import RetrievalBackendError
from evaluation import run
from tests.fake_embeddings import FakeEmbeddings
from tests.fake_openai import FakeOpenAI
from tests.test_agent_routing import FakeChatModel
from tests.test_ui_runtime import FULL_ENVIRON, Searcher, loaded
from ui import runtime
from ui.presenter import SEARCH_UNAVAILABLE, friendly_error

KEY = FULL_ENVIRON["OPENAI_API_KEY"]
STORE = "vs_test_store_123"
OPENAI_ENV = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": STORE}


# ---- reading the setting ----------------------------------------------------------------------


def test_local_is_the_default() -> None:
    assert read_backend({}) == "local"
    assert read_backend({"RETRIEVAL_BACKEND": ""}) == "local"
    assert read_backend({"RETRIEVAL_BACKEND": "   "}) == "local"


@pytest.mark.parametrize("value", ["openai", "OpenAI", " openai ", "OPENAI"])
def test_openai_can_be_chosen_in_any_case(value: str) -> None:
    assert read_backend({"RETRIEVAL_BACKEND": value}) == "openai"


@pytest.mark.parametrize("value", ["chroma", "bedrock", "locl", "true"])
def test_any_other_value_is_refused_with_a_plain_message(value: str) -> None:
    with pytest.raises(BackendSettingsError) as raised:
        read_backend({"RETRIEVAL_BACKEND": value})
    assert "local or openai" in raised.value.message and ".env" in raised.value.message


# ---- missing settings: one plain message, never a silent fallback -------------------------------


def test_the_local_backend_needs_no_openai_settings() -> None:
    check_backend_settings("local", {})  # no error


def test_openai_without_a_store_id_explains_how_to_get_one() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings("openai", {"OPENAI_API_KEY": KEY})
    message = raised.value.message
    assert "OPENAI_VECTOR_STORE_ID" in message and ".env" in message
    assert "uv run python -m assistant.openai_store sync" in message
    assert "RETRIEVAL_BACKEND=local" in message


def test_openai_without_a_key_names_the_key() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings("openai", {"OPENAI_VECTOR_STORE_ID": STORE})
    assert "OPENAI_API_KEY" in raised.value.message


def test_openai_with_both_missing_gives_one_message_naming_both() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings("openai", {"OPENAI_API_KEY": "  "})
    message = raised.value.message
    assert "OPENAI_API_KEY and OPENAI_VECTOR_STORE_ID are not filled in" in message


def test_the_message_never_contains_a_setting_value() -> None:
    with pytest.raises(BackendSettingsError) as raised:
        check_backend_settings("openai", {"OPENAI_API_KEY": KEY})
    assert KEY not in raised.value.message


# ---- building the retriever -------------------------------------------------------------------


def test_the_openai_backend_builds_an_openai_retriever_for_the_store_in_the_settings() -> (
    None
):
    client = FakeOpenAI()
    retriever = make_retriever(
        "openai",
        OPENAI_ENV | {"OPENAI_VECTOR_STORE_ID": f" {STORE} "},
        lambda env: client,
    )
    assert isinstance(retriever, OpenAIRetriever) and retriever._store_id == STORE
    assert retriever._client is client


def test_the_openai_backend_refuses_without_its_settings_and_builds_no_client() -> None:
    built: list[Any] = []
    with pytest.raises(BackendSettingsError):
        make_retriever("openai", {"OPENAI_API_KEY": KEY}, lambda env: built.append(env))
    assert built == []


def test_the_local_backend_builds_the_local_retriever_and_never_touches_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assistant.embeddings

    monkeypatch.setattr(
        assistant.embeddings, "get_embeddings", lambda: FakeEmbeddings()
    )
    built: list[Any] = []
    retriever = make_retriever("local", {}, lambda env: built.append(env))
    assert isinstance(retriever, LocalRetriever) and built == []


def test_importing_the_switch_does_not_load_the_openai_library_or_the_search_model() -> (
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


def test_start_up_defaults_to_the_local_search(monkeypatch: pytest.MonkeyPatch) -> None:
    services, seen = build(monkeypatch, FULL_ENVIRON)
    assert services.backend == "local" and seen["load"] is runtime.load_search


def test_start_up_uses_the_openai_search_when_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        runtime,
        "make_retriever",
        lambda name, env: (made.append((name, env)), Searcher())[1],
    )
    environ = FULL_ENVIRON | {
        "RETRIEVAL_BACKEND": "openai",
        "OPENAI_VECTOR_STORE_ID": STORE,
    }
    services, seen = build(monkeypatch, environ)
    assert services.backend == "openai"
    assert seen["load"]() is not None and made == [("openai", environ)]


def test_an_injected_loader_is_still_respected_whatever_the_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = lambda: Searcher()  # noqa: E731
    environ = FULL_ENVIRON | {
        "RETRIEVAL_BACKEND": "openai",
        "OPENAI_VECTOR_STORE_ID": STORE,
    }
    _, seen = build(monkeypatch, environ, load=mine)
    assert seen["load"] is mine


def test_start_up_stops_with_the_plain_message_when_openai_settings_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(runtime, "start_loading", lambda load: started.append(load))
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(FULL_ENVIRON | {"RETRIEVAL_BACKEND": "openai"})
    message = raised.value.message
    assert (
        "OPENAI_VECTOR_STORE_ID" in message and "assistant.openai_store sync" in message
    )
    assert started == []  # nothing fell back to the local search


def test_start_up_refuses_an_unknown_backend_with_a_plain_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(runtime.SetupError) as raised:
        runtime.build_services(FULL_ENVIRON | {"RETRIEVAL_BACKEND": "chroma"})
    assert "local or openai" in raised.value.message


def test_an_openai_search_failure_is_shown_as_the_search_unavailable_message() -> None:
    assert friendly_error(RetrievalBackendError("x")) == SEARCH_UNAVAILABLE


# ---- the golden-set runner --------------------------------------------------------------------


def test_the_runner_passes_the_chosen_backend_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    def fake_setup(backend: str = "local") -> Any:
        asked.append(backend)
        raise RuntimeError("stop here")

    monkeypatch.setattr(run, "real_setup", fake_setup)
    for argv in (
        ["--case", "G07"],
        ["--case", "G07", "--backend", "openai"],
        ["--case", "G07", "--backend", "local"],
    ):
        run.main(argv, out=lambda _: None)
    assert asked == ["local", "openai", "local"]


def test_the_runner_refuses_an_unknown_backend() -> None:
    with pytest.raises(SystemExit):
        run.main(["--backend", "chroma"], out=lambda _: None)


def test_the_runner_says_which_search_a_live_run_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run,
        "real_setup",
        lambda backend="local": (lambda case: FakeChatModel(), Searcher()),
    )
    monkeypatch.setattr(run, "run_cases", lambda *a, **k: [])
    lines: list[str] = []
    run.main(["--case", "G07", "--backend", "openai"], out=lines.append)
    assert "Search: openai." in lines[0]


def test_a_missing_openai_setting_stops_the_runner_with_the_plain_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import assistant.llm

    monkeypatch.setattr(assistant.llm, "get_llm", lambda: FakeChatModel())
    monkeypatch.delenv("OPENAI_VECTOR_STORE_ID", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-tests")
    code = run.main(["--case", "G07", "--backend", "openai"], out=lambda _: None)
    err = capsys.readouterr().err
    assert (
        code == 2
        and "OPENAI_VECTOR_STORE_ID" in err
        and "fake-key-for-tests" not in err
    )


def test_the_module_exposes_the_two_backends_and_the_default() -> None:
    assert (
        backend.BACKENDS == ("local", "openai") and backend.DEFAULT_BACKEND == "local"
    )
