"""Tests for the page's pure helpers: the badge, merged sources, safe text, examples and error messages."""

from datetime import date

import pytest

from ui.presenter import (
    AI_ERROR,
    AI_KEY_ERROR,
    AI_LIMIT_ERROR,
    DRAFT_JSON_CAPTION,
    GENERIC_ERROR,
    RETURNED_CAPTION,
    SEARCH_UNAVAILABLE,
    SLOW_ERROR,
    activity_path,
    cite_marks,
    claim_id_of,
    format_answer,
    friendly_error,
    md_escape,
    md_lines,
    md_table,
    merge_sources,
    quick_starts,
    quote_markdown,
    release_badge,
    repeatable_entry_id,
    repeats_last_outcome,
    sent_caption,
    shown_json,
    source_markdown,
    superscript,
)


def citation(
    number: int, doc: str = "doc2", section: str = "2. Fields", text: str = "t"
) -> dict:
    return {
        "number": number,
        "doc_id": doc,
        "section": section,
        "title": f"Title of {doc}",
        "text": text,
    }


# ---- the release badge ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "level"),
    [("Current", "success"), ("Supported", "info"), ("Deprecated", "warning")],
)
def test_the_badge_colour_follows_the_releases_status(status: str, level: str) -> None:
    badge = release_badge("Kufri 2024.1", status, True)
    assert badge.level == level and badge.text.startswith("Kufri 2024.1 · ")
    assert status.lower() in badge.text


def test_a_deprecated_release_says_to_avoid_it() -> None:
    assert (
        "avoid for new integrations"
        in release_badge("Kufri 2023.1", "Deprecated", False).text
    )


def test_an_unknown_status_is_shown_neutrally() -> None:
    assert release_badge("Kufri 9", "Experimental", True).level == "info"


def test_the_badge_says_whether_documentation_is_available() -> None:
    assert "indexed" in release_badge("Kufri 2024.1", "Current", True).docs_note
    missing = release_badge("Kufri 2023.2", "Supported", False).docs_note
    assert (
        "No documentation is indexed" in missing
        and "Claims and follow-ups still work" in missing
    )


# ---- sources ----------------------------------------------------------------------------------


def test_sources_from_one_section_become_one_line_and_every_quote_is_kept() -> None:
    merged = merge_sources(
        [citation(1, text="a"), citation(2, text="b"), citation(4, text="c")]
    )
    assert len(merged) == 1
    assert merged[0].numbers == (1, 2, 4)
    assert merged[0].quotes == ((1, "a"), (2, "b"), (4, "c"))
    shown = source_markdown(merged[0])
    assert shown.startswith("\u00b9\u2009\u00b2\u2009\u2074 **Title of doc2** \u00b7 ")
    assert shown.endswith("\n`doc2`") and "Fields" in shown


def test_different_sections_stay_separate_in_order_of_first_appearance() -> None:
    merged = merge_sources(
        [
            citation(1, "doc2", "2. Fields"),
            citation(2, "doc3", "3. Errors"),
            citation(3, "doc2", "2. Fields"),
            citation(5, "doc2", "5. Errors"),
        ]
    )
    assert [m.numbers for m in merged] == [(1, 3), (2,), (5,)]
    assert [m.section for m in merged] == ["2. Fields", "3. Errors", "5. Errors"]


def test_the_same_section_name_in_two_documents_is_not_merged() -> None:
    merged = merge_sources(
        [citation(1, "doc1", "1. Overview"), citation(2, "doc2", "1. Overview")]
    )
    assert len(merged) == 2


def test_no_sources_gives_an_empty_list() -> None:
    assert merge_sources([]) == []


# ---- safe text --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain", "plain"),
        ("4,200 EUR", "4,200 EUR"),
        ("$4,200", "\\$4,200"),
        ("a $b$ c", "a \\$b\\$ c"),
        ("**bold**", "\\*\\*bold\\*\\*"),
        ("adj_jones", "adj\\_jones"),
        ("`code`", "\\`code\\`"),
        ("[link](x)", "\\[link\\](x)"),
        ("<b>x</b>", "\\<b\\>x\\</b\\>"),
        ("# heading", "\\# heading"),
        ("back\\slash", "back\\\\slash"),
    ],
)
def test_text_is_escaped_so_it_cannot_change_how_the_page_renders(
    text: str, expected: str
) -> None:
    assert md_escape(text) == expected


def test_dash_lines_stay_a_list_but_their_text_is_escaped() -> None:
    text = "Heading *x*\n- Notes: pay $5\n- Loss: a_b"
    assert md_lines(text) == "Heading \\*x\\*\n- Notes: pay \\$5\n- Loss: a\\_b"


# ---- the examples -----------------------------------------------------------------------------


def test_the_quick_starts_follow_the_demo_script_with_a_real_date() -> None:
    items = quick_starts(date(2026, 11, 17))
    assert [label for label, _ in items] == [
        "Required fields",
        "Summarise a claim",
        "Draft a follow-up",
        "Try a closed claim",
    ]
    texts = dict(items)
    assert "CLM-2024-001" in texts["Summarise a claim"]
    assert texts["Draft a follow-up"].endswith("by 24 November 2026")
    assert "CLM-2024-002" in texts["Try a closed claim"]


def test_the_quick_start_date_is_a_week_from_the_given_day_even_across_a_month_end() -> (
    None
):
    assert quick_starts(date(2026, 11, 28))[2][1].endswith("by 5 December 2026")


# ---- error messages ---------------------------------------------------------------------------


def named(name: str, message: str = "boom") -> Exception:
    return type(name, (Exception,), {})(message)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError("x"), SLOW_ERROR),
        (named("APITimeoutError"), SLOW_ERROR),
        (named("RateLimitError"), AI_LIMIT_ERROR),
        (named("InsufficientQuotaError"), AI_LIMIT_ERROR),
        (named("AuthenticationError"), AI_KEY_ERROR),
        (named("PermissionDeniedError"), AI_KEY_ERROR),
        (named("APIConnectionError"), AI_ERROR),
        (named("InternalServerError"), AI_ERROR),
        (ValueError("anything else"), GENERIC_ERROR),
        (KeyError("x"), GENERIC_ERROR),
    ],
)
def test_each_kind_of_failure_gets_a_plain_message(
    error: Exception, expected: str
) -> None:
    assert friendly_error(error) == expected


def test_an_error_message_never_repeats_the_raw_error_which_could_hold_a_key() -> None:
    error = named("AuthenticationError", "Incorrect API key provided: sk-abc123def456")
    message = friendly_error(error)
    assert "sk-" not in message and "abc123" not in message
    assert "Nothing was created" in message


# ---- which card may be approved again ---------------------------------------------------------


def created(entry_id: int) -> dict:
    return {
        "id": entry_id,
        "role": "assistant",
        "result": {"route": "create_activity", "status": "created"},
    }


def other(entry_id: int, status: str = "duplicate") -> dict:
    return {
        "id": entry_id,
        "role": "assistant",
        "result": {"route": "create_activity", "status": status},
    }


def user(entry_id: int) -> dict:
    return {"id": entry_id, "role": "user", "text": "x", "result": None}


def test_the_latest_created_card_can_be_approved_again() -> None:
    assert repeatable_entry_id([user(1), created(2)]) == 2


def test_it_stays_available_after_an_approve_again_result() -> None:
    assert repeatable_entry_id([user(1), created(2), other(3), other(4)]) == 2


def test_a_newer_user_message_ends_the_chance_to_approve_the_old_card_again() -> None:
    assert (
        repeatable_entry_id(
            [user(1), created(2), user(3), other(4, "ready_for_approval")]
        )
        == -1
    )


def test_nothing_to_repeat_when_nothing_was_created() -> None:
    assert repeatable_entry_id([]) == -1
    assert repeatable_entry_id([user(1), other(2, "rejected")]) == -1


# ---- a create that was not confirmed can be approved again (G-52) -----------------------------------


def test_a_card_whose_create_was_not_confirmed_can_be_approved_again() -> None:
    assert repeatable_entry_id([user(1), other(2, "create_failed")]) == 2


def test_the_latest_of_a_created_card_and_an_unconfirmed_one_gets_the_button() -> None:
    assert repeatable_entry_id([user(1), created(2), other(3, "create_failed")]) == 3
    assert repeatable_entry_id([user(1), other(2, "create_failed"), created(3)]) == 3


@pytest.mark.parametrize(
    "status",
    [
        "create_refused",  # the rules or the approval said no: sending it again would be refused again
        "claim_not_open",
        "draft_invalid",
        "duplicate",
        "rejected",
        "ready_for_approval",
        "nothing_to_repeat",
    ],
)
def test_only_a_created_or_unconfirmed_card_gets_the_button(status: str) -> None:
    assert repeatable_entry_id([user(1), other(2, status)]) == -1


def test_a_newer_message_ends_the_chance_to_retry_an_unconfirmed_create() -> None:
    history = [
        user(1),
        other(2, "create_failed"),
        user(3),
        other(4, "ready_for_approval"),
    ]
    assert repeatable_entry_id(history) == -1


def test_the_button_stays_on_the_unconfirmed_card_after_a_duplicate_answer() -> None:
    assert repeatable_entry_id([user(1), other(2, "create_failed"), other(3)]) == 2


# ---- the same refusal is shown once -----------------------------------------------------------------

REFUSAL = {
    "route": "create_activity",
    "status": "duplicate",
    "message": "Nothing new was created. This activity has already been created.",
}


def refusal(entry_id: int, message: str = REFUSAL["message"]) -> dict:
    return {
        "id": entry_id,
        "role": "assistant",
        "result": {**REFUSAL, "message": message},
        "waiting": None,
        "error": None,
    }


def test_a_refusal_that_says_what_the_newest_box_says_is_not_shown_again() -> None:
    history = [user(1), created(2), refusal(3)]
    assert repeats_last_outcome(history, dict(REFUSAL), None)


def test_a_different_message_status_or_route_is_shown() -> None:
    history = [user(1), created(2), refusal(3)]
    assert not repeats_last_outcome(history, {**REFUSAL, "message": "Another."}, None)
    assert not repeats_last_outcome(
        history, {**REFUSAL, "status": "create_failed"}, None
    )
    assert not repeats_last_outcome(
        history, {**REFUSAL, "route": "claim_summary"}, None
    )


def test_the_first_refusal_after_the_created_card_is_shown() -> None:
    assert not repeats_last_outcome([user(1), created(2)], dict(REFUSAL), None)


def test_an_empty_history_or_a_newer_user_message_always_shows_the_outcome() -> None:
    assert not repeats_last_outcome([], dict(REFUSAL), None)
    assert not repeats_last_outcome([refusal(1), user(2)], dict(REFUSAL), None)


def test_only_an_assistant_entry_can_be_repeated_even_if_a_user_entry_looks_the_same() -> (
    None
):
    lookalike = {**user(2), "result": dict(REFUSAL), "waiting": None, "error": None}
    assert not repeats_last_outcome([refusal(1), lookalike], dict(REFUSAL), None)


def test_a_card_that_is_waiting_for_a_decision_is_never_treated_as_a_repeat() -> None:
    waiting = {**refusal(3), "waiting": {"card": "x"}}
    assert not repeats_last_outcome([user(1), waiting], dict(REFUSAL), None)


def test_an_unconfirmed_create_is_shown_every_time_so_the_retry_visibly_ran() -> None:
    failed = {
        "route": "create_activity",
        "status": "create_failed",
        "message": "The activity was not confirmed.",
    }
    entry = {
        "id": 3,
        "role": "assistant",
        "result": failed,
        "waiting": None,
        "error": None,
    }
    assert not repeats_last_outcome([user(1), entry], dict(failed), None)


def test_the_same_error_twice_is_shown_once_and_a_different_one_is_shown() -> None:
    err = {
        "id": 3,
        "role": "assistant",
        "result": None,
        "waiting": None,
        "error": "Boom.",
    }
    assert repeats_last_outcome([user(1), err], None, "Boom.")
    assert not repeats_last_outcome([user(1), err], None, "Different.")
    assert not repeats_last_outcome([user(1), err], dict(REFUSAL), None)


# ---- raised source numbers --------------------------------------------------------------------


def test_numbers_become_small_raised_digits() -> None:
    assert [superscript(n) for n in (1, 5, 10, 12, 0)] == [
        "\u00b9",
        "\u2075",
        "\u00b9\u2070",
        "\u00b9\u00b2",
        "\u2070",
    ]


def test_grouped_markers_stay_apart_so_one_and_five_never_read_as_fifteen() -> None:
    assert cite_marks("Yes [1][5].") == "Yes\u2009\u00b9\u2009\u2075."
    assert cite_marks("Yes [1, 2,3]") == "Yes\u2009\u00b9\u2009\u00b2\u2009\u00b3"
    assert cite_marks("Fields [12]") == "Fields\u2009\u00b9\u00b2"


def test_text_that_only_looks_like_a_marker_is_left_alone() -> None:
    assert cite_marks("see [a] and [1a] and []") == "see [a] and [1a] and []"


# ---- the model's answer as safe Markdown ------------------------------------------------------

ANSWER = (
    "These fields are required.\n"
    "- **claimId**: the claim, Open or Reopened [1]\n"
    "- **subject**: 1-120 characters [5]\n"
    "- **dueDate**: a future date [6][7]"
)


def test_a_sentence_then_bullets_becomes_a_list_with_bold_terms_and_raised_numbers() -> (
    None
):
    shown = format_answer(ANSWER)
    lines = shown.split("\n")
    assert lines[0] == "These fields are required."
    assert lines[1] == "" and lines[2].startswith(
        "- **claimId**: the claim, Open or Reopened"
    )
    assert lines[2].endswith("\u2009\u00b9") and lines[4].endswith(
        "\u2009\u2076\u2009\u2077"
    )
    assert "[" not in shown


@pytest.mark.parametrize(
    "bullet", ["- item", "* item", "\u2022 item", "1. item", "2) item"]
)
def test_every_common_bullet_style_becomes_a_dash_list_item(bullet: str) -> None:
    assert format_answer("Intro.\n" + bullet).endswith("\n- item")


def test_a_list_gets_a_blank_line_before_it_and_after_it() -> None:
    shown = format_answer("Intro.\n- a\n- b\nOutro.")
    assert shown == "Intro.\n\n- a\n- b\n\nOutro."


def test_everything_else_the_model_writes_is_escaped_so_it_cannot_change_the_page() -> (
    None
):
    shown = format_answer(
        "Cost $5 <b>x</b> [link](http://x) # head | a_b ~~s~~\n- **bad ** and *italic*"
    )
    assert "\\$5" in shown and "\\<b\\>" in shown and "\\[link\\]" in shown
    assert "\\#" in shown and "\\|" in shown and "a\\_b" in shown and "\\~\\~" in shown
    assert "\\*italic\\*" in shown


def test_bold_and_code_are_kept_but_their_insides_are_still_escaped() -> None:
    shown = format_answer("Use **a_b <x>** and `code_here` now")
    assert "**a\\_b \\<x\\>**" in shown and "`code_here`" in shown


def test_an_unfinished_bold_is_not_turned_into_formatting() -> None:
    assert format_answer("a **b") == "a \\*\\*b"


def test_an_empty_answer_stays_empty() -> None:
    assert format_answer("") == ""


# ---- tables -----------------------------------------------------------------------------------


def test_a_table_has_a_header_and_one_row_per_pair_and_no_index_column() -> None:
    table = md_table([("Assigned to", "adj_jones"), ("Insured", "Maria Ionescu")])
    assert table.split("\n") == [
        "| Field | Value |",
        "| --- | --- |",
        "| Assigned to | adj\\_jones |",
        "| Insured | Maria Ionescu |",
    ]


def test_a_label_never_wraps_but_a_value_still_can() -> None:
    row = md_table([("Total incurred loss", "4,200.00 EUR and more words")]).split(
        "\n"
    )[2]
    label, value = row.strip("|").split("|")
    assert " " not in label.strip() and " " in label
    assert value.strip() == "4,200.00 EUR and more words"


def test_a_cell_cannot_break_the_table_with_a_bar_or_a_line_break() -> None:
    table = md_table([("Notes", "a | b\nc\n\nd"), ("Cost", "$5")])
    rows = table.split("\n")
    assert len(rows) == 4 and rows[2] == "| Notes | a \\| b c d |"
    assert rows[3] == "| Cost | \\$5 |"


def test_a_table_with_no_rows_is_just_its_header() -> None:
    assert md_table([]).split("\n") == ["| Field | Value |", "| --- | --- |"]


def test_the_search_being_unavailable_has_its_own_plain_message() -> None:
    error = type("SearchUnavailable", (RuntimeError,), {})(
        "model failed with sk-secret-1"
    )
    assert friendly_error(error) == SEARCH_UNAVAILABLE
    assert "Claims and follow-up activities still work" in SEARCH_UNAVAILABLE


TABLE_QUOTE = (
    "| Field | Type | Required |\n"
    "|-------|------|----------|\n"
    "| subject | string | Yes |\n"
    "| notes | string | No |"
)


def test_a_documentation_table_is_drawn_as_a_real_table() -> None:
    lines = quote_markdown(TABLE_QUOTE).split("\n")
    assert lines[0] == "| Field | Type | Required |"
    assert lines[1] == "| --- | --- | --- |"
    assert lines[2:] == ["| subject | string | Yes |", "| notes | string | No |"]


def test_text_before_and_after_a_table_stays_separate_paragraphs() -> None:
    out = quote_markdown("Intro line\n\n" + TABLE_QUOTE + "\n\nClosing line")
    parts = out.split("\n\n")
    assert parts[0] == "Intro line" and parts[-1] == "Closing line"
    assert parts[1].startswith("| Field |")


def test_table_cells_are_escaped_and_cannot_add_formatting() -> None:
    quote = "| A | B |\n|---|---|\n| **bold** | [link](x) <b>t</b> |"
    out = quote_markdown(quote)
    assert "**bold**" not in out and "<b>" not in out and "[link](x)" not in out
    assert r"\*\*bold\*\*" in out


def test_a_short_row_is_padded_and_a_long_row_is_trimmed_to_the_header() -> None:
    quote = "| A | B |\n|---|---|\n| only |\n| 1 | 2 | 3 |"
    rows = quote_markdown(quote).split("\n")[2:]
    assert rows == ["| only |  |", "| 1 | 2 |"]


def test_a_line_starting_with_a_pipe_but_no_dashes_row_is_plain_escaped_text() -> None:
    out = quote_markdown("| not | a table\nsecond line")
    assert "---" not in out
    assert out == "\\| not \\| a table  \nsecond line"


def test_plain_quotes_keep_their_lines_and_lose_leading_spaces() -> None:
    out = quote_markdown("    POST /auth/token\n    Content-Type: x")
    assert out.startswith("POST") and "  \nContent" in out


def test_the_caption_lists_the_fields_a_release_lacks_and_is_empty_when_it_has_all() -> (
    None
):
    from ui.presenter import unavailable_caption

    assert unavailable_caption("Claim", "Kufri 2024.1") is None
    assert unavailable_caption("Activity", "Kufri 2023.2") is None
    assert (
        unavailable_caption("Claim", "Kufri 2023.2")
        == "This release doesn't include this claim field, so it isn't shown: Reopen reason"
    )
    assert (
        unavailable_caption("Claim", "Kufri 2023.1")
        == "This release doesn't include these claim fields, so they aren't shown: "
        "Total incurred loss, Reopen reason"
    )
    assert (
        unavailable_caption("Activity", "Kufri 2023.1")
        == "This release doesn't include this activity field, so it isn't used: Priority"
    )
    for release in ("Kufri 2023.1", "Kufri 2023.2"):  # never names a release at all
        assert "Kufri" not in (unavailable_caption("Claim", release) or "")


# ---- the activity JSON the cards can show -------------------------------------------------------------


def test_the_activity_path_is_built_from_the_claim_id() -> None:
    assert activity_path("CLM-2024-001") == "/claims/CLM-2024-001/activities"


@pytest.mark.parametrize(
    "claim_id",
    ["CLM-2024-001", "a/b", "../x", "x y", "CLM 1?x=1#f", "\u00e9", "a%2Fb", "x" * 40],
)
def test_the_activity_path_is_the_one_the_mcp_server_calls(claim_id: str) -> None:
    """The page shows what was really called: it must always equal the server's own path."""
    from mcp_server.server import _claim_path

    assert activity_path(claim_id) == f"{_claim_path(claim_id)}/activities"


def test_an_awkward_claim_id_cannot_change_the_path() -> None:
    path = activity_path("../../admin?x=1#frag")
    assert path.count("/") == 3  # /claims/<one piece>/activities
    assert "?" not in path and "#" not in path


def test_the_sent_caption_names_the_post_and_the_path() -> None:
    assert (
        sent_caption("CLM-2024-001")
        == "Sent to the API: POST /claims/CLM-2024-001/activities"
    )


def test_the_sent_caption_is_safe_markdown() -> None:
    caption = sent_caption("a_b~c*d")
    assert (
        "a\\_b\\~c%2Ad" in caption
    )  # the underscore and tilde are escaped, the star is encoded


def test_the_claim_id_comes_from_the_activity_then_the_draft() -> None:
    assert claim_id_of({"activity": {"claimId": "A"}, "draft": {"claimId": "B"}}) == "A"
    assert claim_id_of({"draft": {"claimId": "B"}}) == "B"
    assert claim_id_of({"activity": "not a dict", "draft": {"claimId": "C"}}) == "C"
    assert claim_id_of({"activity": {}, "draft": {}}) == ""
    assert claim_id_of({}) == ""


def test_the_two_captions_are_exactly_the_agreed_wording() -> None:
    assert DRAFT_JSON_CAPTION == "The JSON that will be checked and sent"
    assert RETURNED_CAPTION == "Returned by the API: 201 Created"


def test_the_returned_caption_is_true_the_mock_api_answers_a_create_with_201(
    client,
) -> None:
    from tests.helpers import login

    body = {
        "claimId": "CLM-2024-001",
        "subject": "s",
        "activityType": "followup",
        "dueDate": "2026-11-20",
    }
    headers = login(client) | {"Idempotency-Key": "json-view-1"}
    reply = client.post(activity_path("CLM-2024-001"), json=body, headers=headers)
    assert reply.status_code == 201
    assert RETURNED_CAPTION.endswith(f"{reply.status_code} Created")


def test_the_shown_json_is_a_copy_so_showing_it_never_changes_the_result() -> None:
    result = {"draft": {"claimId": "X", "n": [1]}, "activity": {"activityId": "A"}}
    sent, returned = shown_json(result)
    assert sent == result["draft"] and returned == result["activity"]
    assert sent is not result["draft"] and sent["n"] is not result["draft"]["n"]
    sent["claimId"] = "changed"
    assert result["draft"]["claimId"] == "X"


def test_missing_or_odd_json_is_none_not_an_error() -> None:
    assert shown_json({}) == (None, None)
    assert shown_json({"draft": "text", "activity": ["list"]}) == (None, None)
