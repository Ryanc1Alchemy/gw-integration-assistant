"""One command to run the whole demo:

    uv run python -m ui.launch

It starts the mock ClaimCenter API (unless one is already answering), waits until it is ready, opens
the page in your browser, and stops the API again when you press Ctrl+C. The MCP server is started
by the page itself, so there is nothing else to run.
"""

import subprocess
import sys
import time
from collections.abc import Callable

import httpx

from ui.runtime import DEFAULT_API_URL, ROOT

API_HOST = "127.0.0.1"
API_PORT = "8080"
START_TIMEOUT_SECONDS = 25
STOP_TIMEOUT_SECONDS = 5


def api_is_up(url: str = DEFAULT_API_URL, timeout: float = 1.5) -> bool:
    """Whether the mock API is answering its health check."""
    try:
        httpx.get(f"{url.rstrip('/')}/health", timeout=timeout).raise_for_status()
    except httpx.HTTPError:
        return False
    return True


def start_api() -> subprocess.Popen[bytes]:
    """Start the mock API as its own process. It reads its settings from .env itself."""
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "mock_api.main:create_app_from_env",
            "--factory",
            "--host",
            API_HOST,
            "--port",
            API_PORT,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_api(
    url: str,
    alive: Callable[[], bool],
    timeout: float = START_TIMEOUT_SECONDS,
    interval: float = 0.5,
    is_up: Callable[[str], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait until the API answers. Give up early if its process has already stopped."""
    check = is_up or api_is_up
    deadline = clock() + timeout
    while clock() < deadline:
        if check(url):
            return True
        if not alive():
            return False
        sleep(interval)
    return check(url)


def stop(process: subprocess.Popen[bytes] | None) -> None:
    """Stop a process this launcher started. A process it did not start is never touched."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> int:
    """Start the API if needed, run the page until it is closed, then stop what was started."""
    started: subprocess.Popen[bytes] | None = None
    if api_is_up():
        print("The mock ClaimCenter API is already running, so I will use it.")
    else:
        print("Starting the mock ClaimCenter API...")
        started = start_api()
        proc = started
        if not wait_for_api(DEFAULT_API_URL, alive=lambda: proc.poll() is None):
            stop(started)
            print(
                "The mock API did not start. Check that .env has MOCK_CLIENT_ID and "
                f"MOCK_CLIENT_SECRET, and that nothing else is using port {API_PORT}."
            )
            return 1
    print("Opening the page. Press Ctrl+C here to stop everything.")
    try:
        return subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "ui/app.py"], cwd=ROOT
        ).returncode
    except KeyboardInterrupt:
        return 0
    finally:
        stop(started)


if __name__ == "__main__":
    sys.exit(main())
