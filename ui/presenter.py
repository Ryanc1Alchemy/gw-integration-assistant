"""Plain functions that turn the agent's results into what the page shows.

Nothing here imports Streamlit, so every rule is tested without a browser: the release badge, merging
repeated source lines, escaping text so a claim or a model never changes how the page renders (only
bullets, bold and code get through), tables, superscript source numbers, the quick-start examples, and
the plain messages shown when something goes wrong, and the captions and JSON the cards show.
"""

import copy
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal
from urllib.parse import quote

from contracts.releases import unavailable_fields

Level = Literal["success", "info", "warning"]

DEFAULT_PRODUCT = "Guidewire ClaimCenter"
_LEVELS: dict[str, Level] = {
    "current": "success",
    "supported": "info",
    "deprecated": "warning",
}
_MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]<>#+!|~$])")

AI_ERROR = (
    "I couldn't get an answer from the AI service. Nothing was created. "
    "Please try again in a moment."
)
AI_LIMIT_ERROR = (
    "The AI service is not accepting requests right now (a rate limit or the account's credit). "
    "Nothing was created. Please try again shortly."
)
AI_KEY_ERROR = (
    "The AI service did not accept the key set in .env, so I can't answer. "
    "Nothing was created."
)
SLOW_ERROR = "That took too long, so I stopped. Nothing was created. Please try again."
SEARCH_UNAVAILABLE = (
    "The documentation search isn't available right now (its model could not be loaded), so I "
    "can't answer documentation questions. Claims and follow-up activities still work."
)
GENERIC_ERROR = (
    "Something went wrong and I couldn't finish that. Nothing was created. "
    "Please try again, or reset the conversation."
)


@dataclass(frozen=True)
class Badge:
    """How a release is shown in the sidebar."""

    text: str
    level: Level
    docs_note: str


def release_badge(release: str, status: str, docs_indexed: bool) -> Badge:
    """The release, its status and whether its documentation is available, as plain words."""
    kind = status.strip().lower()
    text = f"{release} · {kind}"
    if kind == "deprecated":
        text += " (avoid for new integrations)"
    note = (
        "Documentation for this release is indexed."
        if docs_indexed
        else "No documentation is indexed for this release, so documentation questions "
        "cannot be answered from it. Claims and follow-ups still work."
    )
    return Badge(text, _LEVELS.get(kind, "info"), note)


@dataclass(frozen=True)
class MergedSource:
    """All the numbered sources that come from the same section of the same document."""

    numbers: tuple[int, ...]
    title: str
    section: str
    doc_id: str
    quotes: tuple[tuple[int, str], ...]


def merge_sources(citations: list[dict[str, Any]]) -> list[MergedSource]:
    """Group sources by document and section, in order of first appearance.

    A table question can cite seven rows of one table. Showing them as one line (with every quoted
    row still available) keeps the list readable without hiding any source.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for citation in citations:
        groups.setdefault((citation["doc_id"], citation["section"]), []).append(
            citation
        )
    return [
        MergedSource(
            numbers=tuple(c["number"] for c in items),
            title=items[0]["title"],
            section=items[0]["section"],
            doc_id=items[0]["doc_id"],
            quotes=tuple((c["number"], c["text"]) for c in items),
        )
        for items in groups.values()
    ]


_SUPERSCRIPT = str.maketrans(
    "0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
)
_THIN_SPACE = "\u2009"
_CITATION = re.compile(r" ?\[(\d+(?:\s*,\s*\d+)*)\]")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*)$")
_INLINE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`)")


def superscript(number: int) -> str:
    """A source number as small raised digits, such as 12 -> \u00b9\u00b2."""
    return str(number).translate(_SUPERSCRIPT)


def cite_marks(text: str) -> str:
    """Turn source markers such as [1][5] or [1, 2] into small raised numbers, kept apart by thin spaces."""

    def marks(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        return _THIN_SPACE + _THIN_SPACE.join(superscript(n) for n in numbers)

    return _CITATION.sub(marks, text)


def source_markdown(source: MergedSource) -> str:
    """One source for the Sources box: raised numbers, bold title, section, then the file name."""
    marks = _THIN_SPACE.join(superscript(n) for n in source.numbers)
    return f"{marks} **{md_escape(source.title)}** \u00b7 {md_escape(source.section)}  \n`{source.doc_id}`"


def md_escape(text: str) -> str:
    """Escape what Markdown (and Streamlit's maths) would otherwise act on, so text shows as written."""
    return _MARKDOWN_SPECIALS.sub(r"\\\1", text)


def md_lines(text: str) -> str:
    """A code-built message as safe Markdown: dash lines stay a list, everything else is escaped."""
    out = []
    for line in text.split("\n"):
        if line.startswith("- "):
            out.append("- " + md_escape(line[2:]))
        else:
            out.append(md_escape(line))
    return "\n".join(out)


def quick_starts(today: date) -> list[tuple[str, str]]:
    """The demo script as four one-click examples, with a real date so the draft is predictable."""
    due = today + timedelta(days=7)
    return [
        ("Required fields", "Which fields are required to create an activity?"),
        ("Summarise a claim", "Summarise claim CLM-2024-001"),
        (
            "Draft a follow-up",
            "Create a follow-up on CLM-2024-001 to request the police report "
            f"by {due.day} {due:%B %Y}",
        ),
        (
            "Try a closed claim",
            "Create a follow-up on CLM-2024-002 to request the settlement letter",
        ),
    ]


def friendly_error(error: BaseException) -> str:
    """A plain message for any failure. It never includes the raw error, which could hold a key."""
    name = type(error).__name__.lower()
    if "retrievalbackenderror" in name and str(error).strip():
        return str(
            error
        )  # the search wrote this message itself, in plain English, with no raw text
    if "searchunavailable" in name or "retrievalbackenderror" in name:
        return SEARCH_UNAVAILABLE
    if isinstance(error, TimeoutError) or "timeout" in name:
        return SLOW_ERROR
    if "ratelimit" in name or "quota" in name:
        return AI_LIMIT_ERROR
    if "authentication" in name or "permissiondenied" in name:
        return AI_KEY_ERROR
    if "connection" in name or "apierror" in name or "internalserver" in name:
        return AI_ERROR
    return GENERIC_ERROR


# "Approve again" belongs to a card whose create either worked or was not confirmed (the connection dropped, or the
# API could not be reached). It sends the same draft with the same reference, so it is safe in both cases: the API
# never makes a second activity (G-52). It does NOT belong to a refusal (the rules or the approval said no): sending
# the same draft again would be refused again.
REPEATABLE_STATUSES = ("created", "create_failed")


def repeatable_entry_id(history: list[dict[str, Any]]) -> int:
    """The id of the card that "Approve again" belongs to, or -1 for none.

    It is the latest card whose create worked or was not confirmed, but only while nothing the user typed has
    come after it: a newer message starts a new draft, and an old approval must not be repeatable from a stale card.
    """
    for entry in reversed(history):
        if entry["role"] == "user":
            return -1
        result = entry.get("result") or {}
        if (
            result.get("route") == "create_activity"
            and result.get("status") in REPEATABLE_STATUSES
        ):
            return entry["id"]
    return -1


def _says(result: dict[str, Any] | None, error: str | None) -> tuple[str, ...]:
    """What an outcome tells the reader: its route, status and message, or its error text."""
    if error:
        return ("error", error)
    result = result or {}
    return (
        str(result.get("route")),
        str(result.get("status")),
        str(result.get("message")),
    )


def repeats_last_outcome(
    history: list[dict[str, Any]], result: dict[str, Any] | None, error: str | None
) -> bool:
    """Whether this outcome says exactly what the newest chat entry already says.

    Used for "Approve again": the API refuses every repeat with the same message, so a second box with
    the same words adds nothing. The repeat is still sent each time; only the extra box is left out.
    A newer message from the user, or a different answer, is always shown. A create that was not confirmed is
    always shown too: the person pressed the button to try again, so they must see that it ran (G-52).
    """
    if (result or {}).get("status") == "create_failed":
        return False
    if not history or history[-1]["role"] != "assistant":
        return False
    last = history[-1]
    if last.get("waiting"):
        return False
    return _says(result, error) == _says(last.get("result"), last.get("error"))


def _inline(text: str) -> str:
    """One line of text with only bold and code kept; everything else is escaped."""
    out = []
    for part in _INLINE.split(text):
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append("**" + md_escape(part[2:-2]) + "**")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(part)
        else:
            out.append(md_escape(part))
    return "".join(out)


def format_answer(text: str) -> str:
    """A model's answer as safe Markdown: bullets, bold and code are kept, source markers become raised
    numbers, and everything else is escaped, so the model can never change how the page renders."""
    out: list[str] = []
    in_list = False
    for line in cite_marks(text).split("\n"):
        bullet = _BULLET.match(line)
        if bullet:
            if not in_list and out and out[-1] != "":
                out.append("")
            out.append("- " + _inline(bullet.group(1)))
            in_list = True
        else:
            if in_list and line.strip():
                out.append("")
            out.append(_inline(line))
            in_list = False
    return "\n".join(out).strip()


def unavailable_caption(record_type: str, release: str) -> str | None:
    """One line naming the fields this release does not have, or None when it has them all.

    It is built from the same classification the API uses, so the page and the API cannot disagree.
    """
    names = [
        re.sub(r"(?<!^)(?=[A-Z])", " ", field).capitalize()
        for field in unavailable_fields(record_type, release)
    ]
    if not names:
        return None
    many = len(names) > 1
    noun = record_type.lower()  # "claim" or "activity"
    outcome = "aren't shown" if noun == "claim" else "aren't used"
    if not many:
        outcome = outcome.replace("aren't", "isn't")
    return (
        f"This release doesn't include {'these' if many else 'this'} {noun} "
        f"field{'s' if many else ''}, so {'they' if many else 'it'} {outcome}: "
        f"{', '.join(names)}"
    )


NO_BREAK_SPACE = " "


def md_table(
    rows: list[tuple[str, str]], headers: tuple[str, str] = ("Field", "Value")
) -> str:
    """Pairs as a Markdown table with no row-number column. Every cell is escaped and kept on one line."""

    def cell(value: str) -> str:
        return md_escape(" ".join(str(value).split()))

    lines = [f"| {headers[0]} | {headers[1]} |", "| --- | --- |"]
    # A label never wraps ("Due date" stays on one line), so the first column is as wide as its longest label.
    lines += [
        f"| {cell(label).replace(' ', NO_BREAK_SPACE)} | {cell(value)} |"
        for label, value in rows
    ]
    return "\n".join(lines)


_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")


def _cells(line: str) -> list[str]:
    """The cells of one documentation table row, with the outer pipes removed."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    """Whether a line is the dashes row under a table header, such as |---|---|."""
    cells = _cells(line)
    return bool(cells) and all(_SEPARATOR_CELL.match(cell) for cell in cells)


def quote_markdown(text: str) -> str:
    """A quoted documentation piece as safe Markdown, with its tables drawn as real tables.

    A run of lines that starts with a header row and a dashes row becomes a table whose cells are
    escaped; every other line is escaped text. Nothing in the quote can add its own formatting.
    """
    lines = text.split("\n")
    out: list[str] = []
    prose: list[str] = []

    def flush() -> None:
        if prose:
            out.append("  \n".join(md_escape(line.strip()) for line in prose))
            prose.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            line.strip().startswith("|")
            and i + 1 < len(lines)
            and _is_separator(lines[i + 1])
        ):
            flush()
            header = _cells(line)
            table = [
                "| " + " | ".join(md_escape(c) for c in header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = _cells(lines[i])
                row = (row + [""] * len(header))[: len(header)]
                table.append("| " + " | ".join(md_escape(c) for c in row) + " |")
                i += 1
            out.append("\n".join(table))
            continue
        if line.strip():
            prose.append(line)
        else:
            flush()
        i += 1
    flush()
    return "\n\n".join(out)


# ---- the activity JSON the cards can show -----------------------------------------------------------

DRAFT_JSON_CAPTION = "The JSON that will be checked and sent"
# The mock API answers a successful create with 201 (a test keeps this caption true), and the created
# card is only drawn after a successful create.
RETURNED_CAPTION = "Returned by the API: 201 Created"


def activity_path(claim_id: str) -> str:
    """The path an activity is created at, with the claim ID encoded so it cannot change the path.

    The MCP server builds the same path (a test keeps the two equal), so the page shows what was really called.
    """
    return f"/claims/{quote(str(claim_id), safe='')}/activities"


def sent_caption(claim_id: str) -> str:
    """The caption above the JSON that was sent, as safe Markdown."""
    return md_escape(f"Sent to the API: POST {activity_path(claim_id)}")


def claim_id_of(result: dict[str, Any]) -> str:
    """The claim an activity belongs to: the one the API returned, else the one in the approved draft."""
    for part in (result.get("activity"), result.get("draft")):
        if isinstance(part, dict) and part.get("claimId"):
            return str(part["claimId"])
    return ""


def shown_json(
    result: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The two JSON objects a card shows: the draft that is checked and sent, and what the API returned.

    They are copies, so showing them can never change the result. Neither is filtered here: the draft step
    and the API have already left out every field the selected release lacks.
    """
    draft, activity = result.get("draft"), result.get("activity")
    return (
        copy.deepcopy(draft) if isinstance(draft, dict) else None,
        copy.deepcopy(activity) if isinstance(activity, dict) else None,
    )
