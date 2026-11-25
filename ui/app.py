"""The demo page: pick a release, ask about the docs or a claim, draft a follow-up, approve it.

Start everything with one command:

    uv run python -m ui.launch

Streamlit runs this script again on every click. The agent and the tools are built once and cached, and
the document search connects in the background so the page appears at once. The conversation lives in
``st.session_state``. Nothing is created until the person clicks Approve, and a new message replaces a
waiting draft, so a stale card can never be approved.
"""

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from assistant.activities import created_rows, draft_rows
from assistant.claims import (  # noqa: E402
    AI_SUMMARY_LABEL,
    ALL_DETAILS_LABEL,
    FACTS_SUMMARY_LABEL,
    NO_TEXT_MESSAGE,
)
from contracts.releases import latest_release, supported_releases  # noqa: E402
from ui import runtime  # noqa: E402
from ui.presenter import (  # noqa: E402
    DRAFT_JSON_CAPTION,
    RETURNED_CAPTION,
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
    unavailable_caption,
)

INTRO = (
    "Ask about the ClaimCenter documentation, summarise a claim (try **CLM-2024-001**, "
    "**CLM-2024-002** or **CLM-2024-003**), or ask for a follow-up activity. "
    "Nothing is created until you click **Approve**."
)
LOADING = "Getting ready: connecting to the document search. Claims and follow-ups already work."
SLOW_FIRST_QUESTION = (
    "Working on it. The document search is still getting ready, so a documentation question "
    "may take a little longer."
)
ERROR_STATUSES = {
    "create_refused",
    "create_failed",
    "claim_not_open",
    "draft_invalid",
    "lookup_failed",
    "not_found",
}
WARNING_STATUSES = {"validation_unavailable"}

st.set_page_config(page_title="ClaimCenter API Assistant", layout="centered")


@st.cache_resource(show_spinner="Starting the assistant...")
def get_services() -> runtime.Services:
    """Build the agent once and keep it for every rerun and every session."""
    return runtime.build_services()


# ---- conversation state -----------------------------------------------------------------------


def init_state() -> None:
    st.session_state.setdefault("thread_id", str(uuid4()))
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("next_id", 1)


def reset() -> None:
    """A fresh conversation: a new thread, no history. Used by the release picker and the button."""
    st.session_state.thread_id = str(uuid4())
    st.session_state.history = []
    st.session_state.pop("queued", None)


def queue(text: str) -> None:
    st.session_state.queued = text


def _add(role: str, **fields: Any) -> dict[str, Any]:
    entry = {
        "id": st.session_state.next_id,
        "role": role,
        "text": None,
        "result": None,
        "waiting": None,
        "error": None,
        "state": "active",
        **fields,
    }
    st.session_state.next_id += 1
    st.session_state.history.append(entry)
    return entry


def _supersede_waiting() -> None:
    """A new message replaces any draft that was waiting: its buttons go and it can't be approved."""
    for entry in st.session_state.history:
        if entry["waiting"] and entry["state"] == "active":
            entry["state"] = "replaced"


def _add_outcome(outcome: runtime.Outcome) -> None:
    _add(
        "assistant", result=outcome.result, waiting=outcome.waiting, error=outcome.error
    )


def submit(text: str) -> None:
    services = get_services()
    _supersede_waiting()
    _add("user", text=text)
    waiting_text = (
        "Working on it..." if services.status().ready else SLOW_FIRST_QUESTION
    )
    with st.spinner(waiting_text):
        outcome = services.ask(
            text,
            st.session_state.product,
            st.session_state.release,
            st.session_state.thread_id,
        )
    _add_outcome(outcome)


def _decide(entry_id: int, answer: str) -> None:
    for entry in st.session_state.history:
        if entry["id"] == entry_id and entry["state"] == "active":
            entry["state"] = "decided"
            outcome = get_services().decide(answer, st.session_state.thread_id)
            _add_outcome(outcome)
            return


def approve(entry_id: int) -> None:
    _decide(entry_id, "approve")


def reject(entry_id: int) -> None:
    _decide(entry_id, "reject")


def repeat() -> None:
    """Send the approved draft again. The repeat always goes to the API; a refusal that says what the
    newest box already says is not shown a second time."""
    outcome = get_services().repeat(st.session_state.thread_id)
    if not repeats_last_outcome(
        st.session_state.history, outcome.result, outcome.error
    ):
        _add_outcome(outcome)


# ---- drawing ----------------------------------------------------------------------------------


def table(rows: list[tuple[str, str]]) -> None:
    st.markdown(md_table(rows))


# When the documentation cannot answer, that is expected and safe, so it is a yellow warning, not a red error.
NOT_ANSWERED = ("no_documentation_for_release", "not_in_documentation")


def draw_answer(result: dict[str, Any]) -> None:
    if result.get("status") in NOT_ANSWERED:
        st.warning(md_escape(result["message"]))
        return
    st.markdown(format_answer(result["message"]))
    sources = merge_sources(result.get("citations", []))
    if not sources:
        return
    with st.container(border=True):
        st.markdown("**Sources**")
        for source in sources:
            st.markdown(source_markdown(source))
        with st.expander("Show the quoted text"):
            for source in sources:
                for number, quote in source.quotes:
                    st.markdown(
                        f"{superscript(number)} **{md_escape(source.section)}**"
                    )
                    st.markdown(quote_markdown(quote))


def draw_unavailable(record_type: str) -> None:
    """A caption naming the fields the selected release does not have. Nothing on the latest release."""
    caption = unavailable_caption(record_type, st.session_state.release)
    if caption:
        # orange text, like the yellow warning boxes, so it stands out from the grey captions
        st.markdown(f":orange[**{caption}**]")


def draw_claim_answer(result: dict[str, Any], view: str) -> None:
    """Only what was asked: the answer lines, or the claim's own text. The table is one click away."""
    lines = result.get("answer", [])
    for line in lines:
        if line["kind"] == "unavailable":
            st.warning(
                md_escape(line["text"])
            )  # yellow, like every "not available" sentence
        else:
            st.markdown(md_escape(line["text"]))
    for part in result.get("own_text", []):
        st.markdown(f"**{md_escape(part['label'])}**")
        st.text(part["text"])  # word for word, never rendered as markdown
    if view == "no_field" and not result.get("own_text"):
        st.markdown(md_escape(NO_TEXT_MESSAGE))
    if any(line["kind"] != "unavailable" for line in lines):
        with st.expander(ALL_DETAILS_LABEL):
            table([(f["label"], f["value"]) for f in result["facts"]])


def draw_claim(result: dict[str, Any]) -> None:
    if "facts" not in result:
        st.warning(md_lines(result["message"]))
        return
    claim = result["claim"]
    view = result.get("view", "summary")
    if view in ("question", "no_field"):
        draw_claim_answer(result, view)
        return
    with st.container(border=True):
        st.markdown(
            f"#### Claim {md_escape(claim['claimId'])} · {md_escape(claim['status'])}"
        )
        for line in result.get(
            "answer", []
        ):  # the answer to a field named in a summary request
            st.markdown(f"**{md_escape(line['text'])}**")
        table([(f["label"], f["value"]) for f in result["facts"]])
        for sentence in result.get("not_available", []):
            st.warning(md_escape(sentence))
        draw_unavailable("Claim")
    if result.get("narrative"):
        st.markdown(f"**{AI_SUMMARY_LABEL}**")
        st.markdown(format_answer(result["narrative"]))
    elif result.get("summary"):
        st.markdown(f"**{FACTS_SUMMARY_LABEL}**")
        st.markdown(md_escape(result["summary"]))
    with st.expander("Original text from the claim"):
        for label, field in (
            ("Loss description", "lossDescription"),
            ("Notes", "notes"),
        ):
            if claim.get(field):
                st.markdown(f"**{label}**")
                st.text(claim[field])


def draw_activity(entry: dict[str, Any], repeatable: bool) -> None:
    result = entry["result"]
    status = result.get("status")
    if status == "ready_for_approval":
        draw_draft(entry)
    elif status == "created":
        draw_created(entry, repeatable)
    elif status in ERROR_STATUSES:
        st.error(md_lines(result["message"]))
        # The message says approving again is safe, so the page offers it (G-52).
        if status == "create_failed" and repeatable:
            draw_approve_again(entry)
    elif status in WARNING_STATUSES:
        st.warning(md_lines(result["message"]))
    else:
        st.info(md_lines(result["message"]))


def draw_draft(entry: dict[str, Any]) -> None:
    result = entry["result"]
    validation = result.get("validation", {})
    with st.container(border=True):
        st.markdown("#### Draft activity")
        st.caption("Not created yet. Nothing is written until you approve.")
        table(draft_rows(result["draft"]))
        for sentence in result.get("not_available", []):
            st.warning(md_escape(sentence))
        st.success("All checks passed.")
        for warning in validation.get("warnings", []):
            st.warning(md_escape(f"{warning['field']}: {warning['message']}"))
        if result.get("notes"):
            st.info(
                "**Please check**\n\n"
                + "\n".join(f"- {md_escape(n)}" for n in result["notes"])
            )
        if result.get("idempotency_key"):
            with st.expander("Technical details"):
                st.caption(f"Idempotency-Key: `{result['idempotency_key']}`")
                sent, _ = shown_json(result)
                if sent is not None:
                    st.caption(DRAFT_JSON_CAPTION)
                    st.json(sent)  # data, never rendered as markdown or HTML
        if entry["state"] == "active" and entry["waiting"]:
            approve_col, reject_col, _ = st.columns([1, 1, 3])
            approve_col.button(
                "Approve",
                key=f"approve-{entry['id']}",
                type="primary",
                on_click=approve,
                args=(entry["id"],),
                use_container_width=True,
            )
            reject_col.button(
                "Reject",
                key=f"reject-{entry['id']}",
                on_click=reject,
                args=(entry["id"],),
                use_container_width=True,
            )
        elif entry["state"] == "replaced":
            st.caption(
                "This draft was replaced by your newer message, so it can no longer be approved."
            )
        else:
            st.caption("This draft has been answered.")


def draw_created(entry: dict[str, Any], repeatable: bool) -> None:
    result = entry["result"]
    activity = result["activity"]
    with st.container(border=True):
        st.success(f"Created activity {activity.get('activityId', '')}")
        table(created_rows(activity))
        draw_unavailable("Activity")
        for warning in result.get("validation", {}).get("warnings", []):
            st.warning(md_escape(f"{warning['field']}: {warning['message']}"))
        sent, returned = shown_json(result)
        with st.expander("Show the JSON"):
            if claim_id_of(result):
                st.caption(sent_caption(claim_id_of(result)))
            if result.get("idempotency_key"):
                st.caption(f"Idempotency-Key: `{result['idempotency_key']}`")
            if sent is not None:
                st.json(sent)
            st.caption(RETURNED_CAPTION)
            if returned is not None:
                st.json(returned)
        if repeatable:
            draw_approve_again(entry)


def draw_approve_again(entry: dict[str, Any]) -> None:
    """The "Approve again" button, on a created card and on a card whose create was not confirmed."""
    st.button(
        "Approve again",
        key=f"again-{entry['id']}",
        on_click=repeat,
        help="Sends the same approved draft again with the same reference. "
        "The API makes no second activity.",
    )


def draw_entry(entry: dict[str, Any], repeatable_id: int) -> None:
    if entry["role"] == "user":
        with st.chat_message("user"):
            st.markdown(md_escape(entry["text"]))
        return
    with st.chat_message("assistant"):
        if entry["error"]:
            st.error(entry["error"])
            return
        result = entry["result"]
        route = result.get("route")
        if route == "doc_question":
            draw_answer(result)
        elif route == "claim_summary":
            draw_claim(result)
        elif route == "create_activity":
            draw_activity(entry, entry["id"] == repeatable_id)
        else:
            st.info(md_lines(result["message"]))


# ---- the page ---------------------------------------------------------------------------------


def _status_body(services: runtime.Services, was_ready: bool) -> None:
    """The loading line. While the document search connects it checks again every two seconds."""
    status = services.status()
    if status.ready and not was_ready:
        st.rerun()  # one full refresh, then this line disappears and stops checking
    if status.error:
        st.warning(status.error)
    elif not status.ready:
        st.caption(LOADING)


def draw_status(services: runtime.Services) -> None:
    status = services.status()
    polling = not status.ready and not status.error
    st.fragment(run_every=2 if polling else None)(_status_body)(services, status.ready)


def draw_sidebar(services: runtime.Services) -> None:
    with st.sidebar:
        st.title("ClaimCenter API Assistant")
        st.selectbox("Product", services.products(), key="product", on_change=reset)
        releases = [item.release for item in supported_releases()]
        st.selectbox(
            "Release",
            releases,
            index=releases.index(latest_release()),
            key="release",
            on_change=reset,
            help="Changing the release starts a new conversation.",
        )
        status = next(
            i.status
            for i in supported_releases()
            if i.release == st.session_state.release
        )
        badge = release_badge(
            st.session_state.release,
            status,
            services.has_docs(st.session_state.product, st.session_state.release),
        )
        getattr(st, badge.level)(badge.text)
        st.caption(badge.docs_note)
        st.button("Reset conversation", on_click=reset)
        st.subheader("Try it")
        for label, text in quick_starts(datetime.now(UTC).date()):
            st.button(
                label,
                key=f"try-{label}",
                on_click=queue,
                args=(text,),
                use_container_width=True,
            )


def main() -> None:
    try:
        services = get_services()
    except runtime.SetupError as error:
        st.title("ClaimCenter API Assistant")
        st.error("The assistant can't start yet.")
        st.markdown(error.message)
        st.button("Check again")
        st.stop()
    except Exception as error:  # noqa: BLE001 - shown as a plain message
        st.title("ClaimCenter API Assistant")
        st.error(friendly_error(error))
        st.button("Check again")
        st.stop()
    init_state()
    draw_sidebar(services)
    draw_status(services)
    typed = st.chat_input(
        "Ask about the docs, a claim, or request a follow-up activity"
    )
    text = st.session_state.pop("queued", None) or typed
    if text:
        submit(text)
    if not st.session_state.history:
        st.info(INTRO)
    repeatable = repeatable_entry_id(st.session_state.history)
    for entry in st.session_state.history:
        draw_entry(entry, repeatable)


main()
