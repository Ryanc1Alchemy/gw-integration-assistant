"""Work out the due date of a follow-up in plain code, so the AI model does not have to guess it (G-44).

The model sometimes took a date from the claim (for example 18/09/2024) or failed on "next Friday".
Dates are facts, so code decides them wherever it can:

* the user gave no date            -> 7 days after today (the documented default)
* the user wrote one full date     -> that date ("30 November 2026", "30/11/2026", "2026-11-30")
* the user wrote a day and month   -> its next occurrence on or after today ("30 November")
* the user used a clear phrase     -> tomorrow, today, in 3 days, in 2 weeks, Friday, next Friday,
                                     end of the month, end of next month

Anything else ("soon", "next week", two different dates, a date that has already passed) returns ``None``
and the model's own date is used as before: the validator still rejects a past date. This module never
calls a model and never touches the network, so it is the same every time.

Weekday rules (day-first, UK style): a plain weekday ("Friday", "this Friday") is the first such day
AFTER today; "next Friday" is that weekday in NEXT week (Monday to Sunday), which is the usual meaning
in an office. Change ``NEXT_MEANS_FOLLOWING_WEEK`` to make "next Friday" the very next Friday instead.
"""

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from assistant.claims import _MONTH_NUMBERS, _MONTHS, _dates_in, _make_date

DEFAULT_DAYS = 7
MAX_DAYS_AHEAD = 366
NEXT_MEANS_FOLLOWING_WEEK = True

# Any sign that the user said something about a date. Also used to decide whether to say "you didn't give
# a due date". It is deliberately wide: when unsure, the model's own choice is left alone.
DATE_WORDS = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|"
    r"\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|"
    r"\b(today|tomorrow|tonight|week|weeks|month|months|day|days)\b",
    re.IGNORECASE,
)

_WEEKDAYS = {name.lower(): number for number, name in enumerate(calendar.day_name)}
_WEEKDAY_NAMES = "|".join(_WEEKDAYS)
_NUMBER_WORDS = {
    word: number
    for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), 1
    )
} | {"a": 1, "an": 1}

_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTHS})\b", re.IGNORECASE
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTHS})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.IGNORECASE
)
_IN_N = re.compile(
    rf"\bin\s+(\d{{1,3}}|{'|'.join(_NUMBER_WORDS)})\s+(day|days|week|weeks)\b",
    re.IGNORECASE,
)
_NEXT_WEEKDAY = re.compile(rf"\bnext\s+({_WEEKDAY_NAMES})\b", re.IGNORECASE)
_WEEKDAY = re.compile(rf"\b({_WEEKDAY_NAMES})\b", re.IGNORECASE)
_END_OF_NEXT_MONTH = re.compile(r"\bend\s+of\s+next\s+month\b", re.IGNORECASE)
_END_OF_MONTH = re.compile(r"\bend\s+of\s+(?:the\s+|this\s+)?month\b", re.IGNORECASE)
_TOMORROW = re.compile(r"\btomorrow\b", re.IGNORECASE)
_TODAY = re.compile(r"\btoday\b(?!['’]s)", re.IGNORECASE)


@dataclass(frozen=True)
class DueDate:
    """The date decided by code, and why: ``default``, ``explicit`` or ``relative``."""

    day: date
    source: str


def _last_day_of_month(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _next_month(today: date) -> tuple[int, int]:
    return (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)


def _next_occurrence(month: int, day: int, today: date) -> date | None:
    """The first real date with this month and day on or after today (this year or the next few)."""
    for year in range(today.year, today.year + 5):  # 29 February needs a leap year
        found = _make_date(year, month, day)
        if found is not None and found >= today:
            return found
    return None


def _phrases(text: str, today: date) -> list[date | None]:
    """Every date or relative phrase found in a text. ``None`` stands for one that cannot be read."""
    found: list[date | None] = []

    def take(pattern: re.Pattern[str], work: str, make) -> str:
        for match in pattern.finditer(work):
            found.append(make(match))
        return pattern.sub(" ", work)

    work = text
    work = take(
        _END_OF_NEXT_MONTH, work, lambda m: _last_day_of_month(*_next_month(today))
    )
    work = take(
        _END_OF_MONTH, work, lambda m: _last_day_of_month(today.year, today.month)
    )
    work = take(
        _DAY_MONTH,
        work,
        lambda m: _next_occurrence(_MONTH_NUMBERS[m[2].lower()], int(m[1]), today),
    )
    work = take(
        _MONTH_DAY,
        work,
        lambda m: _next_occurrence(_MONTH_NUMBERS[m[1].lower()], int(m[2]), today),
    )

    def in_n(m: re.Match[str]) -> date | None:
        count = _NUMBER_WORDS.get(m[1].lower()) or int(m[1])
        days = count * (7 if m[2].lower().startswith("week") else 1)
        return today + timedelta(days=days) if 0 < days <= MAX_DAYS_AHEAD else None

    work = take(_IN_N, work, in_n)

    def next_weekday(m: re.Match[str]) -> date:
        target = _WEEKDAYS[m[1].lower()]
        if NEXT_MEANS_FOLLOWING_WEEK:
            monday = today - timedelta(days=today.weekday())
            return monday + timedelta(days=7 + target)
        return today + timedelta(days=(target - today.weekday()) % 7 or 7)

    work = take(_NEXT_WEEKDAY, work, next_weekday)
    work = take(
        _WEEKDAY,
        work,
        lambda m: (
            today + timedelta(days=(_WEEKDAYS[m[1].lower()] - today.weekday()) % 7 or 7)
        ),
    )
    work = take(_TOMORROW, work, lambda m: today + timedelta(days=1))
    take(_TODAY, work, lambda m: today)
    return found


def _decide(text: str, today: date) -> DueDate | None:
    """The date one message asks for, or None when it is missing, unclear or already past."""
    full = _dates_in(text)
    if full:
        days = {day for _, day in full}
        if len(days) != 1 or None in days:
            return None  # two different dates, or one that is not a real date
        (day,) = days
        return DueDate(day, "explicit") if day is not None and day >= today else None
    phrases = _phrases(text, today)
    days = set(phrases)
    if len(days) != 1 or None in days:
        return None  # nothing readable, two different dates, or one we cannot work out
    (day,) = days
    return DueDate(day, "relative") if day is not None and day >= today else None


def resolve_due_date(requests: Sequence[str], today: date) -> DueDate | None:
    """The due date that code can decide from the user's recent requests, or None to leave it to the model.

    The newest request that says anything about a date decides. If none does, the default applies.
    """
    for text in reversed(requests):
        if DATE_WORDS.search(text):
            return _decide(text, today)
    return DueDate(today + timedelta(days=DEFAULT_DAYS), "default")
