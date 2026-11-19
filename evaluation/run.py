"""Run the golden set and print a pass/fail table.

    uv run python -m evaluation.run              # every case, with the real OpenAI model
    uv run python -m evaluation.run --no-ai      # only the cases that need no model (free)
    uv run python -m evaluation.run --backend openai   # search the OpenAI vector store (default: local)
    uv run python -m evaluation.run --case G07   # one case (repeat --case for several)
    uv run python -m evaluation.run --verbose    # also say what each passing case confirmed
    uv run python -m evaluation.run --debug      # also show the MCP library's tool-error log lines

Every case runs against a fresh in-memory copy of the real app (mock API, MCP server and agent graph).
Only the language model is the real one, so a run makes a few dozen small model calls. It needs
``OPENAI_API_KEY`` in ``.env``; the key is read by the app's own loader and is never printed.

Exit code: 0 if no case failed, 1 if any case failed, 2 if the run could not start.
"""

import argparse
import asyncio
import logging
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from assistant.llm import MODEL
from assistant.retriever import Retriever
from evaluation.cases import Case, load_cases
from evaluation.checks import Result, pick_check
from evaluation.world import World

CASE_TIMEOUT_SECONDS = 180.0
CALLS_PER_AGENT_CASE = (
    2  # one to route the message, about one more to answer, retell or draft
)

ModelFactory = Callable[[Case], BaseChatModel]

# The MCP library logs "Error calling tool ..." whenever a tool refuses something. Several golden cases
# are meant to be refused (an unknown claim, a duplicate approval, creating without approval), so those
# lines look like failures but are not. They are hidden by default and shown again with --debug.
_TOOL_LOGGER = "fastmcp.server.server"


class _ExpectedToolErrors(logging.Filter):
    """Drops only the library's "Error calling tool" lines and nothing else."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Error calling tool")


@contextmanager
def quiet_tool_errors(enabled: bool = True) -> Iterator[None]:
    """Hide the expected tool-error log lines while the cases run (unless disabled)."""
    logger = logging.getLogger(_TOOL_LOGGER)
    hide = _ExpectedToolErrors()
    if enabled:
        logger.addFilter(hide)
    try:
        yield
    finally:
        logger.removeFilter(hide)


@dataclass(frozen=True)
class Outcome:
    """What happened to one case: PASS, FAIL or SKIPPED, with the reason in one line."""

    case: Case
    status: str
    reason: str
    seconds: float = 0.0


def redact(text: str) -> str:
    """Hide anything shaped like an API key, so an error can never leak one."""
    return re.sub(r"sk-[A-Za-z0-9_*.\-]{6,}", "sk-[hidden]", text)


async def _run_one(
    case: Case,
    make_model: ModelFactory | None,
    retriever: Retriever | None,
    timeout: float,
) -> Outcome:
    started = time.monotonic()
    if case.needs_model and make_model is None:
        return Outcome(case, "SKIPPED", "needs the model (run without --no-ai)")
    check = pick_check(case)
    if check is None:
        return Outcome(case, "FAIL", "the runner does not know how to judge this case")
    try:
        model = make_model(case) if case.needs_model and make_model else None
        world = World(model, retriever if case.needs_model else None)
        result: Result = await asyncio.wait_for(check(case, world), timeout)
    except TimeoutError:
        return Outcome(case, "FAIL", f"timed out after {timeout:.0f} seconds")
    except Exception as error:  # a crash is a failed case, never a crashed run
        message = redact(f"{type(error).__name__}: {error}")
        return Outcome(case, "FAIL", f"error: {message[:200]}")
    status = "PASS" if result.passed else "FAIL"
    return Outcome(case, status, result.reason, time.monotonic() - started)


async def run_cases_async(
    cases: Sequence[Case],
    make_model: ModelFactory | None,
    retriever: Retriever | None,
    timeout: float = CASE_TIMEOUT_SECONDS,
    on_done: Callable[[Outcome], None] | None = None,
) -> list[Outcome]:
    """Run the cases one after another, each in its own fresh world."""
    outcomes = []
    for case in cases:
        outcome = await _run_one(case, make_model, retriever, timeout)
        outcomes.append(outcome)
        if on_done:
            on_done(outcome)
    return outcomes


def run_cases(
    cases: Sequence[Case],
    make_model: ModelFactory | None,
    retriever: Retriever | None,
    timeout: float = CASE_TIMEOUT_SECONDS,
    on_done: Callable[[Outcome], None] | None = None,
) -> list[Outcome]:
    """Run the cases and return what happened to each."""
    return asyncio.run(run_cases_async(cases, make_model, retriever, timeout, on_done))


# ---- the table --------------------------------------------------------------------------------


def _kind(case: Case) -> str:
    return "safe failure" if case.outcome == "safe_failure" else "pass case"


def render_row(outcome: Outcome, verbose: bool = False) -> list[str]:
    """One table row, and a second line giving the reason when it matters."""
    case = outcome.case
    title = case.title if len(case.title) <= 58 else case.title[:55] + "..."
    lines = [
        f"{case.id:<4} {case.criterion:<8} {_kind(case):<13} {outcome.status:<8} {title}"
    ]
    if outcome.status == "FAIL" or (verbose and outcome.status == "PASS"):
        label = "why" if outcome.status == "FAIL" else "confirmed"
        lines.append(f"     {label}: {outcome.reason}")
    return lines


HEADER = f"{'ID':<4} {'Req':<8} {'Kind':<13} {'Result':<8} Case"


def render_summary(outcomes: Sequence[Outcome]) -> str:
    """The last lines: counts and the verdict."""
    passed = sum(o.status == "PASS" for o in outcomes)
    failed = sum(o.status == "FAIL" for o in outcomes)
    skipped = sum(o.status == "SKIPPED" for o in outcomes)
    ran = passed + failed
    line = f"{passed} of {ran} passed"
    if skipped:
        line += f", {skipped} skipped (they need the model)"
    verdict = (
        "ALL PASSED" if not failed and ran else "FAILED" if failed else "NOTHING RUN"
    )
    return f"\n{line}. {verdict}."


def exit_code(outcomes: Sequence[Outcome]) -> int:
    """1 if any case failed, otherwise 0."""
    return 1 if any(o.status == "FAIL" for o in outcomes) else 0


# ---- the command ------------------------------------------------------------------------------


def real_setup(backend: str = "local") -> tuple[ModelFactory, Retriever]:
    """The real model and the real document search. Raises a plain error if a setting is missing."""
    # Imported here so that importing this module (and its tests) stays fast.
    import os

    from assistant.llm import get_llm
    from assistant.retrieval_backend import BackendSettingsError, make_retriever

    model = get_llm()  # raises a clear error naming OPENAI_API_KEY if it is not set
    try:
        retriever = make_retriever(backend, os.environ)
    except BackendSettingsError as error:
        raise RuntimeError(error.message) from error
    return (lambda case: model), retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluation.run", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--case", action="append", metavar="ID", help="run only this case (repeatable)"
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="run only the cases that need no model; the rest are skipped",
    )
    parser.add_argument(
        "--backend",
        choices=["local", "openai"],
        default="local",
        help="which document search to use (default: local)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="say what each passing case confirmed"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="also show the MCP library's 'Error calling tool' log lines",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=CASE_TIMEOUT_SECONDS,
        help="seconds allowed for each case",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    make_model: ModelFactory | None = None,
    retriever: Retriever | None = None,
    out: Callable[[str], None] = print,
) -> int:
    """Run the golden set. The model and search can be supplied, which is how the tests avoid OpenAI."""
    args = build_parser().parse_args(argv)
    cases = load_cases()
    if args.case:
        known = {case.id: case for case in cases}
        unknown = [name for name in args.case if name not in known]
        if unknown:
            print(
                f"Unknown case(s): {', '.join(unknown)}. Cases: {', '.join(known)}.",
                file=sys.stderr,
            )
            return 2
        cases = [known[name] for name in args.case]
    use_ai = not args.no_ai
    needs_model = use_ai and any(case.needs_model for case in cases)
    live = False
    if needs_model and make_model is None:
        try:
            make_model, retriever = real_setup(args.backend)
        except RuntimeError as error:
            print(
                f"{error} Or run with --no-ai to run only the cases that need no model.",
                file=sys.stderr,
            )
            return 2
        live = True
    if not use_ai:
        make_model = None
    note = ""
    if live:
        calls = sum(case.needs_model for case in cases) * CALLS_PER_AGENT_CASE
        note = f" Using the real model ({MODEL}); about {calls} small calls. Search: {args.backend}."
    out(f"Golden set: {len(cases)} case(s).{note}")
    out("")
    out(HEADER)
    out("-" * len(HEADER))

    def show(outcome: Outcome) -> None:
        for line in render_row(outcome, args.verbose):
            out(line)

    with quiet_tool_errors(not args.debug):
        outcomes = run_cases(cases, make_model, retriever, args.timeout, show)
    out(render_summary(outcomes))
    return exit_code(outcomes)


if __name__ == "__main__":
    raise SystemExit(main())
