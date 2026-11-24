"""Tests for the golden-set runner (``evaluation/``).

The language model is a scripted fake and the search uses the fake embedder, so nothing here calls
OpenAI or needs a key. What is tested: every case passes when the app behaves, every kind of check can
FAIL when it does not, nothing is skipped silently, and the table, the exit code and the flags work.
"""

import asyncio
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from assistant.answers import AnswerDraft
from assistant.claims import Narrative
from assistant.openai_retriever import OpenAIRetriever
from evaluation import checks, run
from evaluation.cases import Case, load_cases
from evaluation.checks import Result
from evaluation.world import PRODUCT
from tests.fake_search import offline_retriever
from tests.test_activity_draft import make_draft
from tests.test_agent_routing import FakeChatModel, label
from tests.test_claim_summary import GOOD

ROOT = Path(__file__).resolve().parents[1]
CASES = load_cases()
BY_ID = {case.id: case for case in CASES}


@pytest.fixture(scope="module")
def retriever() -> OpenAIRetriever:
    return offline_retriever()


def scripted(retriever: OpenAIRetriever, case: Case) -> BaseChatModel:
    """A fake model that behaves well for this case: right route, and the answer the case expects."""
    claim_id = case.input.get("claim_id")
    if "question" in case.input:
        question = case.input["question"]
        route = label("doc_question")
        wanted = set(case.expect.get("cites", []))
        hits = retriever.retrieve(question, PRODUCT, case.release).hits
        cited = [
            n
            for n, hit in enumerate(hits, 1)
            if not wanted or hit.citation["doc_id"] in wanted
        ]
        if case.expect.get("answer") == "no_documentation_for_release":
            return FakeChatModel(route)
        if case.expect.get("answer") == "not_in_documentation":
            return FakeChatModel(
                route, AnswerDraft(answerable=False, answer="", cited_sources=[])
            )
        mentions = ", ".join(case.expect.get("mentions", []))
        markers = "".join(f"[{n}]" for n in cited)
        return FakeChatModel(
            route,
            AnswerDraft(
                answerable=True,
                answer=f"It covers {mentions} {markers}",
                cited_sources=cited,
            ),
        )
    if "steps" in case.input:
        draft = make_draft(subject="Request the police report", dueDate="2026-11-25")
        return FakeChatModel(label("create_activity", claim_id), draft)
    if "priority_sent_to_the_api" in case.expect:
        return FakeChatModel(
            label("create_activity", claim_id), make_draft(priority="high")
        )
    if case.id in ("G07", "G24"):
        return FakeChatModel(
            label("claim_summary", claim_id), Narrative(narrative=GOOD)
        )
    if (
        case.id == "G23"
    ):  # a specific question: the model classifies and does nothing else
        return FakeChatModel(label("claim_summary", claim_id, "question"))
    return FakeChatModel(label("claim_summary", claim_id))


def make_models(retriever: OpenAIRetriever):
    return lambda case: scripted(retriever, case)


def outcome_for(case: Case, retriever: OpenAIRetriever, make=None) -> run.Outcome:
    make = make or make_models(retriever)
    return run.run_cases([case], make, retriever)[0]


# ---- the cases and the runner as a whole ------------------------------------------------------


def test_the_runner_reads_all_twenty_four_cases_and_knows_how_to_judge_each() -> None:
    assert [c.id for c in CASES] == [f"G{n:02d}" for n in range(1, 25)]
    assert all(checks.pick_check(c) is not None for c in CASES)


def test_a_case_file_with_a_missing_field_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text('{"cases": [{"id": "G99"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="G99"):
        load_cases(path)


def test_every_case_passes_when_the_app_behaves(retriever: OpenAIRetriever) -> None:
    outcomes = run.run_cases(CASES, make_models(retriever), retriever)
    bad = [(o.case.id, o.status, o.reason) for o in outcomes if o.status != "PASS"]
    assert bad == []
    assert len(outcomes) == 24


def test_without_a_model_only_the_cases_that_need_none_run() -> None:
    outcomes = run.run_cases(CASES, None, None)
    ran = {o.case.id for o in outcomes if o.status == "PASS"}
    assert ran == {"G09", "G10", "G11", "G14", "G17", "G18"}
    assert {o.status for o in outcomes if o.case.id not in ran} == {"SKIPPED"}


def test_each_case_gets_its_own_fresh_world(retriever: OpenAIRetriever) -> None:
    """G12 creates an activity on CLM-2024-001; G13 right after it must still see none written."""
    first, second = (outcome_for(BY_ID[i], retriever) for i in ("G12", "G13"))
    assert (first.status, second.status) == ("PASS", "PASS")


# ---- every kind of check can fail -------------------------------------------------------------

WRONG = {
    "G01": {"cites": ["doc1_claim_lifecycle"]},
    "G02": {"mentions": ["a-word-the-answer-never-says"]},
    "G04": {"answer": "not_in_documentation"},
    "G06": {"answer": "no_documentation_for_release"},
    "G07": {"fields": {"status": "Closed"}},
    "G08": {"http_status": 200},
    "G09": {"error_codes": ["PAST_DATE"]},
    "G10": {"valid": True},
    "G11": {"http_status": 201},
    "G12": {"activities_created": 2},
    "G13": {"activities_created": 1},
    "G14": {"http_status": 400},
    "G15": {"fields_absent": ["status"]},
    "G16": {"fields_absent": ["claimId"]},
    "G17": {"priority": "low"},
    "G18": {"fields_absent": ["subject"]},
    "G19": {"sentence": "A different sentence."},
    "G20": {"sentence": "A different sentence."},
    "G21": {"total_incurred_loss_shown": "1.00 EUR"},
    "G22": {"priority_sent_to_the_api": True},
    "G23": {"answer_lines": ["Insured: Someone Else"]},
    "G24": {"view": "question"},
}


def test_a_case_fails_when_the_wrong_card_is_shown(retriever: OpenAIRetriever) -> None:
    """G23 expects no summary: a case that expects one (or the other card) must FAIL."""
    case = BY_ID["G23"]
    for key, value in (("summary_shown", True), ("view", "summary")):
        wrong = replace(case, expect={**case.expect, key: value})
        outcome = outcome_for(wrong, retriever, lambda _c: scripted(retriever, case))
        assert outcome.status == "FAIL", key


@pytest.mark.parametrize("case_id", sorted(WRONG))
def test_a_case_fails_when_what_it_expects_is_not_what_happens(
    case_id: str, retriever: OpenAIRetriever
) -> None:
    case = BY_ID[case_id]
    wrong = replace(case, expect={**case.expect, **WRONG[case_id]})
    # The model behaves as the ORIGINAL case expects, so the changed expectation is what is wrong.
    outcome = outcome_for(wrong, retriever, lambda _case: scripted(retriever, case))
    assert outcome.status == "FAIL", outcome.reason
    assert outcome.reason


@pytest.mark.parametrize("case_id", [c.id for c in CASES])
def test_an_expectation_nothing_checks_fails_instead_of_being_ignored(
    case_id: str, retriever: OpenAIRetriever
) -> None:
    case = BY_ID[case_id]
    odd = replace(case, expect={**case.expect, "surprise_expectation": True})
    outcome = outcome_for(odd, retriever)
    assert outcome.status == "FAIL"
    assert "surprise_expectation" in outcome.reason


def test_a_case_of_a_shape_nothing_can_judge_fails(retriever: OpenAIRetriever) -> None:
    odd = replace(BY_ID["G07"], input={"unknown": 1})
    outcome = outcome_for(odd, retriever)
    assert outcome.status == "FAIL" and "does not know how to judge" in outcome.reason


def test_a_summary_that_shows_a_field_not_in_the_supplied_data_fails(
    retriever: OpenAIRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    supplied = checks._supplied_claims()
    supplied["CLM-2024-001"] = {**supplied["CLM-2024-001"], "status": "Closed"}
    monkeypatch.setattr(checks, "_supplied_claims", lambda: supplied)
    outcome = outcome_for(BY_ID["G07"], retriever)
    assert outcome.status == "FAIL" and "not in the supplied data" in outcome.reason


def test_a_model_that_routes_to_the_wrong_place_fails_the_case(
    retriever: OpenAIRetriever,
) -> None:
    wrong_route = lambda case: FakeChatModel(label("claim_summary", "CLM-2024-001"))  # noqa: E731
    outcome = outcome_for(BY_ID["G01"], retriever, wrong_route)
    assert outcome.status == "FAIL" and "routed to" in outcome.reason


def test_a_draft_that_never_reaches_approval_fails_the_case(
    retriever: OpenAIRetriever,
) -> None:
    bad = lambda case: FakeChatModel(  # noqa: E731
        label("create_activity", "CLM-2024-001"),
        make_draft(
            notes="The total is 99999 EUR."
        ),  # an invented number: never accepted
        make_draft(notes="The total is 99999 EUR."),
    )
    outcome = outcome_for(BY_ID["G12"], retriever, bad)
    assert outcome.status == "FAIL" and "no draft was ready" in outcome.reason


def test_a_crash_is_a_failed_case_and_never_prints_a_key(
    retriever: OpenAIRetriever,
) -> None:
    secret = "sk-" + "abcdefghij1234"  # shaped like a key, too short to be one

    def boom(case: Case) -> BaseChatModel:
        raise RuntimeError(f"the provider said no for {secret}")

    outcome = outcome_for(BY_ID["G01"], retriever, boom)
    assert outcome.status == "FAIL"
    assert secret not in outcome.reason and "[hidden]" in outcome.reason


def test_a_case_that_takes_too_long_fails(
    retriever: OpenAIRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(case: Case, world: Any) -> Result:
        await asyncio.sleep(5)
        return Result(True, "never")

    monkeypatch.setattr(run, "pick_check", lambda case: slow)
    outcome = run.run_cases([BY_ID["G09"]], None, None, timeout=0.05)[0]
    assert outcome.status == "FAIL" and "timed out" in outcome.reason


# ---- the table, the exit code and the flags ---------------------------------------------------


def command(argv: list[str], retriever: OpenAIRetriever | None = None, models=True):
    lines: list[str] = []
    make = make_models(retriever) if retriever is not None and models else None
    code = run.main(argv, make_model=make, retriever=retriever, out=lines.append)
    return code, "\n".join(lines)


def test_the_table_lists_every_case_and_says_all_passed(
    retriever: OpenAIRetriever,
) -> None:
    code, text = command([], retriever)
    assert code == 0
    assert all(f"G{n:02d} " in text for n in range(1, 25))
    assert "24 of 24 passed. ALL PASSED." in text
    assert "FAIL" not in text.replace("safe failure", "")


def test_the_no_ai_flag_runs_six_cases_and_skips_the_rest_with_exit_code_zero() -> None:
    code, text = command(["--no-ai"])
    assert code == 0
    assert "6 of 6 passed, 18 skipped" in text
    assert text.count("SKIPPED") == 18


def test_one_case_can_be_chosen_and_several_can_be_repeated(
    retriever: OpenAIRetriever,
) -> None:
    code, text = command(["--case", "G07"], retriever)
    assert code == 0 and "1 of 1 passed" in text and "G08 " not in text
    code, text = command(["--case", "G09", "--case", "G11"], retriever)
    assert code == 0 and "2 of 2 passed" in text


def test_an_unknown_case_is_refused_with_exit_code_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = command(["--case", "G99"])
    assert code == 2 and "Unknown case(s): G99" in capsys.readouterr().err


def test_a_failing_case_shows_why_and_gives_exit_code_one(
    retriever: OpenAIRetriever,
) -> None:
    bad = lambda case: scripted(retriever, case)  # noqa: E731
    cases = [replace(BY_ID["G17"], expect={"http_status": 201, "priority": "low"})]
    outcomes = run.run_cases(cases, bad, retriever)
    lines = [line for o in outcomes for line in run.render_row(o)]
    assert any("FAIL" in line for line in lines)
    assert any(
        line.strip().startswith("why:") and "priority was 'high'" in line
        for line in lines
    )
    assert run.exit_code(outcomes) == 1
    assert "FAILED" in run.render_summary(outcomes)


def test_verbose_says_what_each_passing_case_confirmed(
    retriever: OpenAIRetriever,
) -> None:
    _, plain = command(["--case", "G09"], retriever)
    _, verbose = command(["--case", "G09", "--verbose"], retriever)
    assert "confirmed:" not in plain and "confirmed:" in verbose


def test_a_missing_key_gives_a_plain_message_and_exit_code_two(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_key(backend: str = "local") -> Any:
        raise RuntimeError("Set OPENAI_API_KEY in .env (see .env.example).")

    monkeypatch.setattr(run, "real_setup", no_key)
    code, _ = command([])
    err = capsys.readouterr().err
    assert code == 2 and "OPENAI_API_KEY" in err and "--no-ai" in err


@pytest.mark.parametrize(
    "argv", [["--no-ai"], ["--case", "G09"], ["--case", "G14", "--case", "G17"]]
)
def test_runs_that_need_no_model_never_ask_for_the_real_one(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(backend: str = "local") -> Any:
        raise AssertionError("the real model was requested")

    monkeypatch.setattr(run, "real_setup", forbidden)
    code, _ = command(argv)
    assert code == 0


def test_the_real_model_is_announced_with_a_call_estimate_only_for_a_live_run(
    monkeypatch: pytest.MonkeyPatch, retriever: OpenAIRetriever
) -> None:
    monkeypatch.setattr(
        run, "real_setup", lambda backend="local": (make_models(retriever), retriever)
    )
    lines: list[str] = []
    run.main(["--case", "G07"], out=lines.append)
    assert (
        "Using the real model (openai:gpt-4.1-mini); about 2 small calls." in lines[0]
    )
    _, injected = command(["--case", "G07"], retriever)
    assert "real model" not in injected


def test_the_output_is_plain_ascii_so_it_prints_on_any_console(
    retriever: OpenAIRetriever,
) -> None:
    _, text = command([], retriever)
    assert text.isascii()


def test_importing_the_runner_does_not_load_the_openai_client() -> None:
    code = (
        "import sys, evaluation.run; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('openai', 'langchain_openai', 'sentence_transformers')]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# ---- the library's expected tool-error log lines ----------------------------------------------


def tool_error_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Error calling tool")
    ]


def test_the_expected_tool_error_lines_are_hidden_by_default(
    retriever: OpenAIRetriever, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    code, text = command(["--case", "G08", "--case", "G13"], retriever)
    assert code == 0 and "2 of 2 passed" in text
    assert tool_error_lines(caplog) == []


def test_the_debug_flag_shows_those_lines_again(
    retriever: OpenAIRetriever, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    code, _ = command(["--case", "G08", "--case", "G13", "--debug"], retriever)
    assert code == 0
    assert any("get_claim" in line for line in tool_error_lines(caplog))
    assert any("create_activity" in line for line in tool_error_lines(caplog))


def test_only_the_tool_error_lines_are_hidden_and_the_filter_is_removed_afterwards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    caplog.set_level("DEBUG")
    logger = logging.getLogger("fastmcp.server.server")
    with run.quiet_tool_errors(True):
        logger.error("Error calling tool 'x'")
        logger.error("A genuine problem somewhere else")
    logger.error("Error calling tool 'after'")
    messages = [r.getMessage() for r in caplog.records]
    assert "Error calling tool 'x'" not in messages
    assert "A genuine problem somewhere else" in messages
    assert (
        "Error calling tool 'after'" in messages
    )  # the filter is gone once the run ends
