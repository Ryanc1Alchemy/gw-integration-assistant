"""Tests for the one-command launcher. No server is started and no browser is opened."""

import subprocess
import sys
from typing import Any

import httpx
import pytest

from ui import launch
from ui.runtime import ROOT


class FakeProcess:
    """Stands in for a started process: records how it was stopped."""

    def __init__(self, alive: bool = True, slow_to_stop: bool = False) -> None:
        self.alive, self.slow = alive, slow_to_stop
        self.terminated = self.killed = False

    def poll(self) -> int | None:
        return None if self.alive else 1

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        if self.slow:
            raise subprocess.TimeoutExpired("api", timeout or 0)
        self.alive = False
        return 0

    def kill(self) -> None:
        self.killed, self.alive = True, False


class Fixture:
    """Wires the launcher to fakes and records what it did."""

    def __init__(
        self, monkeypatch, up: list[bool], process: FakeProcess | None = None
    ) -> None:
        self.up = list(up)
        self.process = process or FakeProcess()
        self.started = 0
        self.ran: list[tuple[list[str], Any]] = []
        self.page_result: Any = 0
        monkeypatch.setattr(launch, "api_is_up", self.is_up)
        monkeypatch.setattr(launch, "start_api", self.start)
        monkeypatch.setattr(launch.subprocess, "run", self.run)

    def is_up(self, url: str = "", timeout: float = 0) -> bool:
        return self.up.pop(0) if len(self.up) > 1 else self.up[0]

    def start(self) -> FakeProcess:
        self.started += 1
        return self.process

    def run(self, command: list[str], cwd: Any = None, **kwargs: Any) -> Any:
        self.ran.append((command, cwd))
        if isinstance(self.page_result, BaseException):
            raise self.page_result
        return subprocess.CompletedProcess(command, self.page_result)


# ---- the main command -------------------------------------------------------------------------


def test_a_running_api_is_reused_and_left_running(monkeypatch, capsys) -> None:
    fx = Fixture(monkeypatch, up=[True])
    assert launch.main() == 0
    assert fx.started == 0 and not fx.process.terminated
    assert "already running" in capsys.readouterr().out
    assert fx.ran == [([sys.executable, "-m", "streamlit", "run", "ui/app.py"], ROOT)]


def test_a_stopped_api_is_started_waited_for_and_stopped_afterwards(
    monkeypatch, capsys
) -> None:
    fx = Fixture(monkeypatch, up=[False, False, True])
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    assert launch.main() == 0
    assert fx.started == 1 and fx.process.terminated
    assert len(fx.ran) == 1
    assert "Starting the mock ClaimCenter API" in capsys.readouterr().out


def test_the_page_is_opened_only_after_the_api_answers(monkeypatch) -> None:
    order: list[str] = []
    fx = Fixture(monkeypatch, up=[False, True])
    monkeypatch.setattr(launch, "start_api", lambda: order.append("api") or fx.process)
    monkeypatch.setattr(
        launch.subprocess,
        "run",
        lambda *a, **k: order.append("page") or subprocess.CompletedProcess(a, 0),
    )
    launch.main()
    assert order == ["api", "page"]


def test_the_exit_code_of_the_page_is_passed_on(monkeypatch) -> None:
    fx = Fixture(monkeypatch, up=[True])
    fx.page_result = 3
    assert launch.main() == 3


def test_ctrl_c_stops_the_api_this_launcher_started(monkeypatch) -> None:
    fx = Fixture(monkeypatch, up=[False, True])
    fx.page_result = KeyboardInterrupt()
    assert launch.main() == 0
    assert fx.process.terminated


def test_an_error_in_the_page_still_stops_the_api_it_started(monkeypatch) -> None:
    fx = Fixture(monkeypatch, up=[False, True])
    fx.page_result = RuntimeError("page crashed")
    with pytest.raises(RuntimeError):
        launch.main()
    assert fx.process.terminated


def test_an_api_that_never_starts_is_reported_and_the_page_is_not_opened(
    monkeypatch, capsys
) -> None:
    fx = Fixture(monkeypatch, up=[False], process=FakeProcess(alive=False))
    assert launch.main() == 1
    out = capsys.readouterr().out
    assert "did not start" in out and "MOCK_CLIENT_ID" in out and launch.API_PORT in out
    assert fx.ran == []


# ---- waiting ----------------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_it_waits_until_the_api_answers() -> None:
    clock, answers = Clock(), iter([False, False, False, True])
    ok = launch.wait_for_api(
        "u",
        lambda: True,
        timeout=10,
        interval=0.5,
        is_up=lambda u: next(answers),
        sleep=clock.sleep,
        clock=clock,
    )
    assert ok and clock.now == pytest.approx(1.5)


def test_it_gives_up_after_the_timeout() -> None:
    clock = Clock()
    ok = launch.wait_for_api(
        "u",
        lambda: True,
        timeout=3,
        interval=1,
        is_up=lambda u: False,
        sleep=clock.sleep,
        clock=clock,
    )
    assert not ok and clock.now == pytest.approx(3)


def test_it_gives_up_at_once_if_the_api_process_has_stopped() -> None:
    clock = Clock()
    ok = launch.wait_for_api(
        "u",
        lambda: False,
        timeout=25,
        interval=1,
        is_up=lambda u: False,
        sleep=clock.sleep,
        clock=clock,
    )
    assert not ok and clock.now == 0


# ---- stopping ---------------------------------------------------------------------------------


def test_stopping_terminates_a_running_process() -> None:
    process = FakeProcess()
    launch.stop(process)  # type: ignore[arg-type]
    assert process.terminated and not process.killed


def test_a_process_that_will_not_stop_is_killed() -> None:
    process = FakeProcess(slow_to_stop=True)
    launch.stop(process)  # type: ignore[arg-type]
    assert process.terminated and process.killed


def test_nothing_started_means_nothing_is_stopped() -> None:
    launch.stop(None)
    finished = FakeProcess(alive=False)
    launch.stop(finished)  # type: ignore[arg-type]
    assert not finished.terminated


# ---- the real helpers -------------------------------------------------------------------------


def test_the_api_check_is_true_only_for_a_healthy_answer(monkeypatch) -> None:
    def respond(status: int):
        return lambda url, **kw: httpx.Response(
            status, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", respond(200))
    assert launch.api_is_up("http://localhost:8080/") is True
    monkeypatch.setattr(httpx, "get", respond(500))
    assert launch.api_is_up() is False

    def refuse(*a: Any, **k: Any):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    assert launch.api_is_up() is False


def test_the_api_is_started_with_the_current_python_on_the_local_port(
    monkeypatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_popen(command: list[str], **kwargs: Any) -> FakeProcess:
        seen["command"], seen["kwargs"] = command, kwargs
        return FakeProcess()

    monkeypatch.setattr(launch.subprocess, "Popen", fake_popen)
    launch.start_api()
    command = seen["command"]
    assert command[:3] == [sys.executable, "-m", "uvicorn"]
    assert "mock_api.main:create_app_from_env" in command and "--factory" in command
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8080"
    assert seen["kwargs"]["cwd"] == ROOT
