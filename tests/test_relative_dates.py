"""Tests for the due date that plain code decides, so the model cannot take one from the claim (G-44).

Every test uses a fixed "today" so the answers never change. Thursday 19 November 2026 is used for most.
Nothing here calls a model or the network.
"""

from datetime import date

import pytest

from assistant import relative_dates
from assistant.relative_dates import DATE_WORDS, DueDate, resolve_due_date

THURSDAY = date(2026, 11, 19)
CLAIM_ONLY = "Create a follow-up on CLM-2024-001 to chase the police report"


def day_for(text: str, today: date = THURSDAY) -> date | None:
    decided = resolve_due_date([text], today)
    return decided.day if decided else None


# ---- the default ------------------------------------------------------------------------------


def test_no_date_in_the_request_gives_seven_days_after_today() -> None:
    assert resolve_due_date([CLAIM_ONLY], THURSDAY) == DueDate(
        date(2026, 11, 26), "default"
    )


def test_an_empty_request_list_also_gives_the_default() -> None:
    assert resolve_due_date([], THURSDAY) == DueDate(date(2026, 11, 26), "default")


def test_the_claim_id_and_plain_words_are_not_mistaken_for_a_date() -> None:
    for text in (
        "Follow up on CLM-2024-001",
        "Create a monthly review",
        "Chase the estimate and the invoice",
    ):
        assert resolve_due_date([text], THURSDAY).source == "default", text


# ---- a full date the user wrote ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "by 30 November 2026",
        "by 30th November 2026",
        "by 30 Nov 2026",
        "by November 30, 2026",
        "by 30/11/2026",
        "by 30.11.2026",
        "by 2026-11-30",
    ],
)
def test_a_full_date_is_read_day_first(text: str) -> None:
    decided = resolve_due_date([text], THURSDAY)
    assert decided == DueDate(date(2026, 11, 30), "explicit")


def test_a_slash_date_is_day_first_not_month_first() -> None:
    assert day_for("due 03/12/2026") == date(2026, 12, 3)  # 3 December, not 12 March
    assert day_for("due 11/12/2026") == date(
        2026, 12, 11
    )  # 11 December, not 12 November


@pytest.mark.parametrize(
    "text", ["due 1 October 2026", "due 18/11/2026", "due 2024-09-18"]
)
def test_a_date_that_has_passed_is_left_to_the_model_and_the_validator(
    text: str,
) -> None:
    assert resolve_due_date([text], THURSDAY) is None


def test_today_itself_is_allowed() -> None:
    assert day_for("due 19 November 2026") == THURSDAY


@pytest.mark.parametrize(
    "text",
    [
        "due 31 February 2026",
        "due 30/02/2027",
        "from 1 December 2026 to 5 December 2026",
        "by 30 November 2026 or 1 December 2026",
    ],
)
def test_an_impossible_or_ambiguous_date_is_left_alone(text: str) -> None:
    assert resolve_due_date([text], THURSDAY) is None


def test_the_same_date_written_twice_is_still_one_date() -> None:
    assert day_for("by 30 November 2026 (30/11/2026)") == date(2026, 11, 30)


# ---- a day and month with no year -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("by 30 November", date(2026, 11, 30)),
        ("by 5th of December", date(2026, 12, 5)),
        ("by December 5", date(2026, 12, 5)),
        ("by 19 November", date(2026, 11, 19)),  # today counts
        ("by 18 November", date(2027, 11, 18)),  # already passed this year: next year
        ("by 1 Jan", date(2027, 1, 1)),
        ("by 29 February", date(2028, 2, 29)),  # the next leap year
    ],
)
def test_a_day_and_month_means_the_next_time_it_comes_round(
    text: str, expected: date
) -> None:
    assert day_for(text) == expected


def test_a_day_and_month_that_do_not_exist_are_left_alone() -> None:
    assert day_for("by 30 February") is None
    assert day_for("by 31 April") is None


# ---- relative phrases (today is Thursday 19 November 2026) ---------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tomorrow", date(2026, 11, 20)),
        ("due tomorrow", date(2026, 11, 20)),
        ("due today", date(2026, 11, 19)),
        ("in 3 days", date(2026, 11, 22)),
        ("in 1 day", date(2026, 11, 20)),
        ("in two weeks", date(2026, 12, 3)),
        ("in 2 weeks", date(2026, 12, 3)),
        ("in a week", date(2026, 11, 26)),
        ("in ten days", date(2026, 11, 29)),
        ("by the end of the month", date(2026, 11, 30)),
        ("by end of this month", date(2026, 11, 30)),
        ("by the end of next month", date(2026, 12, 31)),
    ],
)
def test_clear_phrases_are_worked_out_from_today(text: str, expected: date) -> None:
    assert day_for(f"Create a follow-up on CLM-2024-001 {text}") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("by Friday", date(2026, 11, 20)),
        ("by this Friday", date(2026, 11, 20)),
        ("on Monday", date(2026, 11, 23)),
        ("on Thursday", date(2026, 11, 26)),  # today is Thursday: the NEXT one
        ("by next Friday", date(2026, 11, 27)),  # the Friday of next week
        ("by next Monday", date(2026, 11, 23)),
        ("by next Thursday", date(2026, 11, 26)),
        ("by next Sunday", date(2026, 11, 29)),
    ],
)
def test_weekdays_and_next_weekdays(text: str, expected: date) -> None:
    assert day_for(text) == expected


def test_next_friday_means_the_following_week_from_every_day_of_the_week() -> None:
    # Monday 16 to Sunday 22 November 2026: "next Friday" is always Friday 27 November
    for number in range(16, 23):
        assert day_for("by next Friday", date(2026, 11, number)) == date(2026, 11, 27)


def test_next_friday_can_be_switched_to_the_very_next_friday(monkeypatch) -> None:
    monkeypatch.setattr(relative_dates, "NEXT_MEANS_FOLLOWING_WEEK", False)
    assert day_for("by next Friday") == date(2026, 11, 20)
    assert day_for("by next Thursday") == date(2026, 11, 26)


def test_a_weekday_name_is_case_insensitive() -> None:
    assert day_for("BY FRIDAY") == day_for("by friday") == date(2026, 11, 20)


@pytest.mark.parametrize(
    "text",
    [
        "next week",
        "soon",
        "by next month",
        "in a few days",
        "in 400 days",
        "in 0 days",
        "follow up on today's call",
    ],
)
def test_phrases_that_cannot_be_worked_out_are_left_to_the_model(text: str) -> None:
    assert DATE_WORDS.search(text) or text == "soon"
    if text == "soon":  # no date word at all: the default applies
        assert resolve_due_date([text], THURSDAY).source == "default"
    else:
        assert resolve_due_date([text], THURSDAY) is None


def test_two_different_phrases_are_ambiguous_and_left_alone() -> None:
    assert day_for("tomorrow or by next Friday") is None
    assert day_for("by Friday and in 3 days") is None


def test_the_same_phrase_twice_is_not_ambiguous() -> None:
    assert day_for("tomorrow, yes tomorrow") == date(2026, 11, 20)


def test_a_full_date_wins_over_a_phrase_in_the_same_message() -> None:
    assert day_for("tomorrow, actually by 30 November 2026") == date(2026, 11, 30)


# ---- the calendar's awkward corners ---------------------------------------------------------


def test_end_of_month_works_on_the_last_day_and_across_years() -> None:
    assert day_for("by the end of the month", date(2026, 11, 30)) == date(2026, 11, 30)
    assert day_for("by the end of the month", date(2026, 12, 15)) == date(2026, 12, 31)
    assert day_for("by the end of next month", date(2026, 12, 15)) == date(2027, 1, 31)


def test_end_of_month_knows_february_and_leap_years() -> None:
    assert day_for("by the end of the month", date(2027, 2, 3)) == date(2027, 2, 28)
    assert day_for("by the end of the month", date(2028, 2, 3)) == date(2028, 2, 29)
    assert day_for("by the end of next month", date(2027, 1, 20)) == date(2027, 2, 28)


def test_in_n_days_crosses_month_and_year_ends() -> None:
    assert day_for("in 3 days", date(2026, 12, 30)) == date(2027, 1, 2)
    assert day_for("in 2 weeks", date(2028, 2, 20)) == date(2028, 3, 5)


def test_a_plain_weekday_on_that_weekday_means_next_week() -> None:
    assert day_for("by Friday", date(2026, 11, 20)) == date(2026, 11, 27)


# ---- several messages ---------------------------------------------------------------------


def test_the_newest_message_that_mentions_a_date_decides() -> None:
    assert resolve_due_date(
        ["Create a follow-up by tomorrow", "make it urgent"], THURSDAY
    ) == DueDate(date(2026, 11, 20), "relative")
    assert day_for("x") == date(2026, 11, 26)  # sanity: default for a dateless message
    decided = resolve_due_date(
        ["Create a follow-up by tomorrow", "actually by Monday"], THURSDAY
    )
    assert decided is not None and decided.day == date(2026, 11, 23)


def test_a_newer_unclear_date_is_not_overridden_by_an_older_clear_one() -> None:
    assert (
        resolve_due_date(["Create it by tomorrow", "no, next week"], THURSDAY) is None
    )


def test_no_message_with_a_date_means_the_default() -> None:
    decided = resolve_due_date(["Create a follow-up", "make it urgent"], THURSDAY)
    assert decided == DueDate(date(2026, 11, 26), "default")


# ---- safety -----------------------------------------------------------------------------------


def test_a_decided_date_is_never_in_the_past() -> None:
    texts = [
        "tomorrow",
        "today",
        "by Friday",
        "by next Monday",
        "in 2 weeks",
        "by the end of the month",
        "by 1 Jan",
        "by 18 November",
        CLAIM_ONLY,
    ]
    for number in range(16, 31):
        today = date(2026, 11, number)
        for text in texts:
            decided = resolve_due_date([text], today)
            assert decided is None or decided.day >= today, (text, today)


def test_the_module_never_imports_a_model_or_the_network() -> None:
    import ast
    from pathlib import Path

    tree = ast.parse(Path(relative_dates.__file__).read_text(encoding="utf-8"))
    imported = {
        (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (node.names if isinstance(node, ast.Import) else [node])
    }
    for forbidden in ("langchain", "openai", "httpx", "requests", "socket", "fastmcp"):
        assert not any(name.startswith(forbidden) for name in imported), forbidden
