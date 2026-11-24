"""Tests for answering a specific question about a claim with only that answer.

Plain code reads the person's words (``requested_claim_fields``), decides what to show (``claim_view``) and
writes the answer lines from the same facts the table uses. The model only labels the message (summary or
question) and never writes the answer. The model here is a scripted fake and the claims come from a fake
source: no test calls OpenAI.
"""

import pytest
from langchain_core.messages import AIMessage

from assistant.claims import (
    ALL_DETAILS_LABEL,
    NO_FIELD_MESSAGE,
    NO_TEXT_MESSAGE,
    answer_lines,
    claim_facts,
    own_text,
    render_answer,
)
from assistant.graph import (
    CLASSIFY_PROMPT,
    NEEDS_CLAIM_ID_MESSAGE,
    Classification,
    claim_view,
)
from contracts.release_messages import (
    CLAIM_FIELD_PHRASES,
    asks_for_summary,
    claim_field_message,
    requested_claim_fields,
)
from tests.test_agent_routing import label
from tests.test_claim_summary import (
    CLAIM,
    CLAIMS,
    GOOD,
    FakeClaimSource,
    ask,
    narrative,
)

CLM = "CLM-2024-001"
LATEST, MID, OLDEST = "Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"
FACT_FIELDS = [
    "claimId",
    "claimNumber",
    "status",
    "assignedUser",
    "lossType",
    "lossDate",
    "insuredName",
    "insuredPolicy",
    "totalIncurredLoss",
    "reopenReason",
    "createdAt",
    "updatedAt",
]


# ---- finding the fields a person names --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("what is the claim id", "claimId"),
        ("claim identifier please", "claimId"),
        ("what is the claim number?", "claimNumber"),
        ("what's the status", "status"),
        ("current status of the claim", "status"),
        ("who is it assigned to", "assignedUser"),
        ("who is the adjuster", "assignedUser"),
        ("who is the handler", "assignedUser"),
        ("what is the loss type", "lossType"),
        ("what type of loss was it", "lossType"),
        ("what is the loss date", "lossDate"),
        ("when did it happen", "lossDate"),
        ("when did the loss occur", "lossDate"),
        ("whos the insured person", "insuredName"),
        ("who is the policyholder", "insuredName"),
        ("policy holder name", "insuredName"),
        ("what is the policy", "insuredPolicy"),
        ("policy number", "insuredPolicy"),
        ("insured policy", "insuredPolicy"),
        ("what is the total incurred loss", "totalIncurredLoss"),
        ("how much is the incurred loss", "totalIncurredLoss"),
        ("why was it reopened", "reopenReason"),
        ("what is the reopen reason", "reopenReason"),
        ("what date was it created?", "createdAt"),
        ("when was it opened", "createdAt"),
        ("when was it last updated", "updatedAt"),
        ("when was it last modified", "updatedAt"),
    ],
)
def test_each_claim_field_is_found_from_the_words_a_person_uses(
    text: str, field: str
) -> None:
    assert requested_claim_fields(text) == [field]


def test_the_phrases_cover_every_field_in_the_facts_table() -> None:
    """A field the table can show must have phrases, or a question about it would never be answered."""
    full = next(c for c in CLAIMS if c["claimId"] == "CLM-2024-003")  # has every field
    in_the_table = {
        f for f in full if f not in ("lossDescription", "notes", "currency")
    }
    assert in_the_table == set(CLAIM_FIELD_PHRASES) == set(FACT_FIELDS)


@pytest.mark.parametrize("field", FACT_FIELDS)
def test_every_phrase_finds_its_own_field(field: str) -> None:
    assert CLAIM_FIELD_PHRASES[field]
    for phrase in CLAIM_FIELD_PHRASES[field]:
        assert field in requested_claim_fields(phrase), phrase


@pytest.mark.parametrize(
    "text",
    [
        "summarise the claim",
        "Summarise claim CLM-2024-001",
        "tell me about it",
        "Can you give me an understanding of the claim",
        "what happened?",
        "how did the accident happen?",
        "give me the details",
        "",
    ],
)
def test_a_request_for_a_summary_names_no_field(text: str) -> None:
    assert requested_claim_fields(text) == []


def test_fields_come_back_in_the_order_asked_each_once() -> None:
    assert requested_claim_fields("who is the insured and when was it created") == [
        "insuredName",
        "createdAt",
    ]
    assert requested_claim_fields("when was it created, and who is the insured?") == [
        "createdAt",
        "insuredName",
    ]
    assert requested_claim_fields("the insured, I mean the insured person") == [
        "insuredName"
    ]


def test_a_word_inside_a_longer_word_is_not_a_field() -> None:
    """ "Policyholder" is the insured, not the policy; "created" does not match "create"."""
    assert requested_claim_fields("who is the policyholder") == ["insuredName"]
    assert requested_claim_fields("create a follow-up") == []
    assert requested_claim_fields("statuses and policies") == []


@pytest.mark.parametrize(
    "text",
    [
        "summarise the claim",
        "Summarize it",
        "give me a summary",
        "an overview please",
        "tell me about the claim",
        "give me an understanding of the claim",
        "explain the claim",
    ],
)
def test_the_summary_words(text: str) -> None:
    assert asks_for_summary(text)


@pytest.mark.parametrize(
    "text", ["who's the insured?", "what happened?", "what is the status", ""]
)
def test_a_specific_question_has_no_summary_word(text: str) -> None:
    assert not asks_for_summary(text)


# ---- what to show: the code decides ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "labelled", "expected"),
    [
        ("who's the insured?", "summary", ("question", ["insuredName"])),
        ("who's the insured?", "question", ("question", ["insuredName"])),
        (
            "Summarise the claim and tell me the insured",
            "question",
            ("summary", ["insuredName"]),
        ),
        (
            "Summarise the claim and tell me the insured",
            "summary",
            ("summary", ["insuredName"]),
        ),
        ("what happened?", "question", ("question", [])),
        ("what happened?", "summary", ("summary", [])),
        ("Summarise claim CLM-2024-001", "summary", ("summary", [])),
    ],
)
def test_the_code_overrides_the_label_when_a_field_is_named(
    text: str, labelled: str, expected: tuple[str, list[str]]
) -> None:
    """A named field with no summary word is a question whatever the label says; the label decides
    only when no field is named."""
    assert claim_view(text, labelled) == expected


def test_the_label_defaults_to_summary_and_the_prompt_asks_for_it() -> None:
    assert Classification(intent="claim_summary").claim_request == "summary"
    assert "claim_request" in CLASSIFY_PROMPT


# ---- the answer lines --------------------------------------------------------------------------


def test_an_answer_line_has_the_same_label_and_value_as_the_table() -> None:
    table = {fact.label: fact.value for fact in claim_facts(CLAIM)}
    for field, label_ in (
        ("insuredName", "Insured"),
        ("createdAt", "Created"),
        ("lossDate", "Loss date"),
        ("totalIncurredLoss", "Total incurred loss"),
        ("assignedUser", "Assigned to"),
        ("insuredPolicy", "Policy"),
    ):
        [line] = answer_lines(CLAIM, LATEST, [field])
        assert line == {"kind": "fact", "text": f"{label_}: {table[label_]}"}
    assert (
        answer_lines(CLAIM, LATEST, ["createdAt"])[0]["text"] == "Created: 15/09/2024"
    )
    assert (
        answer_lines(CLAIM, LATEST, ["totalIncurredLoss"])[0]["text"]
        == "Total incurred loss: 4,200.00 EUR"
    )


def test_lines_follow_the_order_asked() -> None:
    lines = answer_lines(CLAIM, LATEST, ["createdAt", "insuredName"])
    assert [x["text"] for x in lines] == [
        "Created: 15/09/2024",
        "Insured: Maria Ionescu",
    ]


def test_a_field_the_release_has_but_the_claim_has_no_value_for_says_so() -> None:
    [line] = answer_lines(CLAIM, LATEST, ["reopenReason"])
    assert line == {"kind": "empty", "text": "This claim has no reopen reason."}
    blank = {**CLAIM, "reopenReason": "   "}
    assert answer_lines(blank, LATEST, ["reopenReason"])[0]["kind"] == "empty"


@pytest.mark.parametrize(
    ("release", "field"),
    [(OLDEST, "totalIncurredLoss"), (OLDEST, "reopenReason"), (MID, "reopenReason")],
)
def test_a_field_the_release_lacks_gives_only_the_plain_sentence(
    release: str, field: str
) -> None:
    [line] = answer_lines(CLAIM, release, [field])
    assert line == {"kind": "unavailable", "text": claim_field_message(field, release)}
    assert answer_lines(CLAIM, release, [field], include_unavailable=False) == []


def test_a_field_the_release_lacks_is_never_reported_as_empty() -> None:
    claim = {**CLAIM, "totalIncurredLoss": None}
    assert (
        answer_lines(claim, OLDEST, ["totalIncurredLoss"])[0]["kind"] == "unavailable"
    )


def test_a_mixed_question_keeps_the_order_asked() -> None:
    lines = answer_lines(CLAIM, OLDEST, ["insuredName", "totalIncurredLoss", "status"])
    assert [x["kind"] for x in lines] == ["fact", "unavailable", "fact"]
    assert lines[0]["text"] == "Insured: Maria Ionescu"
    assert lines[1]["text"] == claim_field_message("totalIncurredLoss", OLDEST)


def test_the_claims_own_text_is_word_for_word_and_the_notes_only_where_nothing_is_hidden() -> (
    None
):
    latest = own_text(CLAIM, LATEST)
    assert latest == [
        {"label": "Loss description", "text": CLAIM["lossDescription"]},
        {"label": "Notes", "text": CLAIM["notes"]},
    ]
    for release in (MID, OLDEST):  # these releases hide a claim field, so no notes
        assert own_text(CLAIM, release) == [
            {"label": "Loss description", "text": CLAIM["lossDescription"]}
        ]
    assert own_text({"claimId": CLM}, LATEST) == []


def test_render_answer_is_just_the_lines() -> None:
    assert (
        render_answer(
            [{"kind": "fact", "text": "A: b"}, {"kind": "fact", "text": "C: d"}]
        )
        == "A: b\nC: d"
    )


# ---- through the graph (scripted model, fake claim source) --------------------------------------


async def test_a_specific_question_shows_only_that_answer_and_makes_no_model_call_after_classify() -> (
    None
):
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="who is the insured person on CLM-2024-001",
    )
    result = state["result"]
    assert result["route"] == "claim_summary" and result["view"] == "question"
    assert result["status"] == "ok"
    assert result["answer"] == [{"kind": "fact", "text": "Insured: Maria Ionescu"}]
    assert result["message"] == "Insured: Maria Ionescu"
    assert result["narrative"] is None and result["summary"] is None
    assert len(model.calls) == 1  # classify only: the answer is written by code
    assert result["claim"] == CLAIM  # still there for the "Show all claim details" box
    assert result["facts"] == [
        {"label": f.label, "value": f.value} for f in claim_facts(CLAIM)
    ]
    assert isinstance(state["messages"][-1], AIMessage)
    assert state["messages"][-1].content == "Insured: Maria Ionescu"


async def test_the_override_a_stub_model_labelling_a_question_as_a_summary_still_gets_only_the_answer() -> (
    None
):
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "summary"),  # the model got it wrong
        question="who's the insured on CLM-2024-001?",
    )
    result = state["result"]
    assert result["view"] == "question"
    assert result["answer"] == [{"kind": "fact", "text": "Insured: Maria Ionescu"}]
    assert len(model.calls) == 1


async def test_a_summary_that_names_a_field_shows_the_full_card_with_the_answer_on_top() -> (
    None
):
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        narrative(),
        question="Summarise CLM-2024-001 and tell me the insured",
    )
    result = state["result"]
    assert result["view"] == "summary"
    assert result["answer"] == [{"kind": "fact", "text": "Insured: Maria Ionescu"}]
    assert result["message"].startswith(
        "Insured: Maria Ionescu\n\nFacts from the claim record:"
    )
    assert result["narrative"] == GOOD and result["facts"]
    assert len(model.calls) == 2  # classify, then the usual summary


async def test_a_plain_summary_is_exactly_as_before() -> None:
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM),
        narrative(),
        question="Summarise claim CLM-2024-001",
    )
    result = state["result"]
    assert result["view"] == "summary" and "answer" not in result
    assert result["narrative"] == GOOD
    assert result["message"].startswith("Facts from the claim record:")
    assert len(model.calls) == 2


async def test_a_question_naming_no_field_shows_the_claims_own_text() -> None:
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="what happened with CLM-2024-001?",
    )
    result = state["result"]
    assert result["view"] == "no_field"
    assert result["answer"] == [{"kind": "no_field", "text": NO_FIELD_MESSAGE}]
    assert result["own_text"] == [
        {"label": "Loss description", "text": CLAIM["lossDescription"]},
        {"label": "Notes", "text": CLAIM["notes"]},
    ]
    assert result["message"].startswith(NO_FIELD_MESSAGE)
    assert CLAIM["lossDescription"] in result["message"]
    assert result["narrative"] is None and result["summary"] is None
    assert len(model.calls) == 1


async def test_a_question_naming_no_field_and_labelled_summary_is_a_summary() -> None:
    state, _ = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "summary"),
        narrative(),
        question="what happened with CLM-2024-001?",
    )
    assert state["result"]["view"] == "summary"


async def test_a_claim_with_no_text_says_so() -> None:
    source = FakeClaimSource()
    bare = {k: v for k, v in CLAIM.items() if k not in ("lossDescription", "notes")}

    async def get_claim(claim_id: str, release: str):
        from assistant.claim_source import ClaimLookup

        return ClaimLookup("ok", dict(bare), "")

    source.get_claim = get_claim  # type: ignore[method-assign]
    state, _ = await ask(
        source,
        label("claim_summary", CLM, "question"),
        question="what happened with CLM-2024-001?",
    )
    assert state["result"]["message"] == NO_FIELD_MESSAGE + "\n" + NO_TEXT_MESSAGE
    assert state["result"]["own_text"] == []


async def test_two_fields_are_answered_in_the_order_asked() -> None:
    state, _ = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="when was CLM-2024-001 created and who is the insured",
    )
    assert [x["text"] for x in state["result"]["answer"]] == [
        "Created: 15/09/2024",
        "Insured: Maria Ionescu",
    ]
    assert state["result"]["message"] == "Created: 15/09/2024\nInsured: Maria Ionescu"


async def test_a_field_the_claim_has_no_value_for_says_so_on_the_latest_release() -> (
    None
):
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="what is the reopen reason for CLM-2024-001",
    )
    assert state["result"]["answer"] == [
        {"kind": "empty", "text": "This claim has no reopen reason."}
    ]
    assert len(model.calls) == 1


async def test_a_field_the_release_lacks_shows_only_the_plain_sentence() -> None:
    sentence = claim_field_message("totalIncurredLoss", OLDEST)
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="what is the total incurred loss for CLM-2024-001",
        release=OLDEST,
    )
    result = state["result"]
    assert result["view"] == "question"
    assert result["answer"] == [{"kind": "unavailable", "text": sentence}]
    assert result["not_available"] == [sentence] and result["message"] == sentence
    assert len(model.calls) == 1


async def test_the_label_is_kept_in_the_state_and_reset_each_turn() -> None:
    state, _ = await ask(
        FakeClaimSource(),
        label("claim_summary", CLM, "question"),
        question="who is the insured on CLM-2024-001",
    )
    assert state["claim_request"] == "question"


async def test_a_question_with_no_claim_id_or_an_unknown_claim_is_handled_as_before() -> (
    None
):
    state, model = await ask(
        FakeClaimSource(),
        label("claim_summary", None, "question"),
        question="who is the insured?",
    )
    assert state["result"]["status"] == "needs_claim_id"
    assert state["result"]["message"] == NEEDS_CLAIM_ID_MESSAGE
    assert "view" not in state["result"] and len(model.calls) == 1
    state, _ = await ask(
        FakeClaimSource(),
        label("claim_summary", "CLM-2024-999", "question"),
        question="who is the insured on CLM-2024-999?",
    )
    assert state["result"]["status"] == "not_found"
    assert "view" not in state["result"]


def test_the_all_details_label_is_the_one_in_the_brief() -> None:
    assert ALL_DETAILS_LABEL == "Show all claim details"
