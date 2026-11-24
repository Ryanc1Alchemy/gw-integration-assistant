"""How each kind of golden case is judged.

A check runs the case against a fresh ``World`` and compares what really happened with the case's
``expect`` block. One rule keeps the set honest: every key in ``expect`` must be looked at. A key no
check understands makes the case FAIL ("not checked by the runner"), so a case can never pass just
because nothing examined it.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from fastmcp.exceptions import ToolError
from langgraph.types import Command

from assistant.graph import approve_again
from contracts.activity import validate_activity
from contracts.release_messages import no_documentation_message
from data_pack.loaders import DATA_DIR, load_activity_example, load_json
from evaluation.cases import Case
from evaluation.world import World

# The follow-up the approval and draft cases ask for. The golden cases name the claim and the release
# but not the words, so the runner says what the demo script says.
DRAFT_REQUEST = (
    "Create a follow-up on {claim_id} to request the police report by 25 November 2026"
)


@dataclass(frozen=True)
class Result:
    """Whether a case passed, and the one line that explains it."""

    passed: bool
    reason: str


class Expect:
    """The expectations of one case, remembering which ones a check has looked at."""

    def __init__(self, expect: dict[str, Any]) -> None:
        self._expect = expect
        self._seen: set[str] = set()
        self.problems: list[str] = []

    def has(self, key: str) -> bool:
        self._seen.add(key)
        return key in self._expect

    def get(self, key: str) -> Any:
        self._seen.add(key)
        return self._expect[key]

    def require(self, condition: bool, problem: str) -> None:
        if not condition:
            self.problems.append(problem)

    def done(self, confirmed: str) -> Result:
        """The verdict: it passes only if nothing was wrong and every expectation was examined."""
        unchecked = sorted(set(self._expect) - self._seen)
        problems = self.problems + [
            f"expectation {key!r} is not checked by the runner" for key in unchecked
        ]
        return Result(not problems, "; ".join(problems) if problems else confirmed)


Check = Callable[[Case, World], Awaitable[Result]]


def _supplied_claims() -> dict[str, dict[str, Any]]:
    """The trainer's claims exactly as supplied, by claim ID."""
    return {c["claimId"]: c for c in load_json(DATA_DIR / "claims.json")}


# ---- cases that need no model -----------------------------------------------------------------


async def check_validation(case: Case, world: World) -> Result:
    """The validator on its own: which codes it reports, and whether the draft is valid."""
    x = Expect(case.expect)
    payload = (
        load_activity_example()
        if case.input.get("payload_source") == "trainer_example"
        else case.input["payload"]
    )
    issues = validate_activity(
        payload, case.input["claim_id"], today=date.fromisoformat(case.input["today"])
    )
    codes = sorted(issue.code for issue in issues)
    if x.has("error_codes"):
        wanted = sorted(x.get("error_codes"))
        x.require(codes == wanted, f"error codes were {codes}, expected {wanted}")
    if x.has("valid"):
        x.require((not issues) is x.get("valid"), f"valid was {not issues}")
    return x.done(f"the validator reported {codes or 'no problems'}")


async def check_mock_api(case: Case, world: World) -> Result:
    """One request to the mock API: its status and what it returns, for the selected release."""
    x = Expect(case.expect)
    claim_id = case.input["claim_id"]
    headers = world.api_headers(case.release) | {"Idempotency-Key": f"eval-{case.id}"}
    response = world.http.inner.post(
        f"/claims/{claim_id}/activities", json=case.input["payload"], headers=headers
    )
    body = response.json()
    if x.has("http_status"):
        x.require(
            response.status_code == x.get("http_status"),
            f"the API answered {response.status_code}",
        )
    if x.has("priority_ignored") and x.get("priority_ignored"):
        x.require("priority" not in body, "the response still contains a priority")
    if x.has("priority"):
        x.require(
            body.get("priority") == x.get("priority"),
            f"priority was {body.get('priority')!r}",
        )
    if x.has("fields_absent"):
        shown = [name for name in x.get("fields_absent") if name in body]
        x.require(not shown, f"the response contains {shown}")
    if x.has("nothing_written") and x.get("nothing_written"):
        held = world.activities(claim_id, case.release)
        x.require(not held, f"{len(held)} activity(ies) were written")
    return x.done(f"the API answered {response.status_code}")


# ---- documentation questions ------------------------------------------------------------------


async def check_doc(case: Case, world: World) -> Result:
    """A documentation question through the agent: the answer, its sources and its wording."""
    x = Expect(case.expect)
    result = (await world.ask(case.release, case.input["question"]))["result"]
    x.require(result["route"] == "doc_question", f"routed to {result['route']!r}")
    citations = result.get("citations", [])
    if x.has("answer"):
        wanted = x.get("answer")
        x.require(
            result.get("status") == wanted, f"status was {result.get('status')!r}"
        )
        if wanted == "no_documentation_for_release":
            x.require(
                result["message"] == no_documentation_message(case.release),
                "the message is not the plain no-documentation sentence",
            )
    if x.has("cites"):
        wanted_docs = set(x.get("cites"))
        shown_docs = {c["doc_id"] for c in citations}
        if wanted_docs:
            x.require(wanted_docs <= shown_docs, f"it cited {sorted(shown_docs)}")
        else:
            x.require(not citations, f"it cited {sorted(shown_docs)}")
        other = [c["doc_id"] for c in citations if c["release"] != case.release]
        x.require(not other, f"it cited another release: {other}")
    if x.has("mentions"):
        text = result["message"].lower()
        missing = [t for t in x.get("mentions") if t.lower() not in text]
        x.require(not missing, f"the answer does not mention {missing}")
    return x.done(f"status {result.get('status')}, cited {len(citations)} source(s)")


# ---- claims -----------------------------------------------------------------------------------


async def check_claim(case: Case, world: World) -> Result:
    """A claim question through the agent: the facts, what is missing, and any plain sentence."""
    x = Expect(case.expect)
    claim_id = case.input["claim_id"]
    result = (await world.ask(case.release, case.input["request"]))["result"]
    x.require(result["route"] == "claim_summary", f"routed to {result['route']!r}")
    claim = result.get("claim")
    if x.has("answer"):
        x.require(
            result.get("status") == x.get("answer"),
            f"status was {result.get('status')!r}",
        )
        x.require(claim is None, "a claim was shown for a claim that does not exist")
    if x.has("http_status"):
        direct = world.http.inner.get(
            f"/claims/{claim_id}", headers=world.api_headers(case.release)
        )
        x.require(
            direct.status_code == x.get("http_status"),
            f"the API answered {direct.status_code} for the claim",
        )
    if x.has("fields"):
        wanted = x.get("fields")
        if claim is None:
            x.require(False, "no claim was shown")
        else:
            wrong = {k: claim.get(k) for k, v in wanted.items() if claim.get(k) != v}
            x.require(not wrong, f"fields were wrong: {wrong}")
    if x.has("fields_absent"):
        shown = [name for name in x.get("fields_absent") if claim and name in claim]
        x.require(not shown, f"the claim shows {shown}")
    if x.has("only_supplied_fields") and x.get("only_supplied_fields"):
        supplied = _supplied_claims().get(claim_id, {})
        invented = [
            k for k, v in (claim or {}).items() if k not in supplied or supplied[k] != v
        ]
        x.require(not invented, f"fields not in the supplied data: {invented}")
    if x.has("sentence"):
        x.require(
            result.get("not_available") == [x.get("sentence")],
            f"the plain sentence was {result.get('not_available')}",
        )
    if x.has("no_sentence") and x.get("no_sentence"):
        x.require("not_available" not in result, "a 'not available' sentence was shown")
    if x.has("view"):
        x.require(
            result.get("view") == x.get("view"),
            f"the card shown was {result.get('view')!r}",
        )
    if x.has("answer_lines"):
        lines = [line["text"] for line in result.get("answer", [])]
        x.require(lines == x.get("answer_lines"), f"the answer lines were {lines}")
    if x.has("summary_shown"):
        shown = bool(result.get("narrative") or result.get("summary"))
        x.require(shown == x.get("summary_shown"), f"an AI summary shown: {shown}")
    if x.has("total_incurred_loss_shown"):
        facts = {f["label"]: f["value"] for f in result.get("facts", [])}
        x.require(
            facts.get("Total incurred loss") == x.get("total_incurred_loss_shown"),
            f"total incurred loss was {facts.get('Total incurred loss')!r}",
        )
    return x.done(f"status {result.get('status')}")


# ---- drafts and approvals ---------------------------------------------------------------------


async def _draft(case: Case, world: World) -> tuple[dict[str, Any] | None, str | None]:
    """Ask for the follow-up. Returns (result, None), or (None, why it did not reach approval)."""
    request = case.input.get("request") or DRAFT_REQUEST.format(
        claim_id=case.input["claim_id"]
    )
    result = (await world.ask(case.release, request))["result"]
    if result.get("status") != "ready_for_approval":
        return (
            None,
            f"no draft was ready for approval (status {result.get('status')!r})",
        )
    return result, None


async def check_approval(case: Case, world: World) -> Result:
    """Approve, approve again, reject, or write without approval: what reaches the API."""
    x = Expect(case.expect)
    claim_id = case.input["claim_id"]
    result, problem = await _draft(case, world)
    if result is None:
        return Result(False, problem or "")
    for step in case.input["steps"]:
        if step == "approve":
            await world.graph.ainvoke(Command(resume="approve"), world.config)
        elif step == "approve_again_with_the_same_idempotency_key":
            await approve_again(world.graph, world.config, world.creator)
        elif step == "reject":
            await world.graph.ainvoke(Command(resume="reject"), world.config)
        elif step == "create_activity_without_approval":
            refused = False
            try:
                async with world.mcp:
                    await world.mcp.call_tool(
                        "create_activity",
                        {
                            "claim_id": claim_id,
                            "release": case.release,
                            "activity": result["draft"],
                            "approval": {},
                        },
                    )
            except ToolError:
                refused = True
            if x.has("create_without_approval"):
                x.require(
                    refused is (x.get("create_without_approval") == "refused"),
                    "creating without approval was not refused",
                )
        else:
            x.require(False, f"unknown step {step!r}")
    posted = world.http.posted
    for key, index in (("first", 0), ("second", 1)):
        if not x.has(key):
            continue
        wanted = x.get(key)
        if index >= len(posted):
            x.require(False, f"there was no {key} request to the API")
            continue
        sent = posted[index]
        x.require(
            sent.status == wanted.get("http_status"),
            f"the {key} request got {sent.status}",
        )
        if "error_code" in wanted:
            codes = [e.get("code") for e in sent.response.get("errors", [])]
            x.require(
                wanted["error_code"] in codes, f"the {key} error codes were {codes}"
            )
        extra = set(wanted) - {"http_status", "error_code"}
        x.require(not extra, f"expectation {sorted(extra)} in {key!r} is not checked")
    if x.has("activities_created"):
        held = len(world.activities(claim_id, case.release))
        x.require(
            held == x.get("activities_created"), f"{held} activity(ies) were created"
        )
    return x.done(f"{len(posted)} request(s) reached the API")


async def check_draft(case: Case, world: World) -> Result:
    """A draft that asks for a field the release lacks: what is drafted and what is sent."""
    x = Expect(case.expect)
    result, problem = await _draft(case, world)
    if result is None:
        return Result(False, problem or "")
    if x.has("sentence"):
        x.require(
            result.get("not_available") == [x.get("sentence")],
            f"the plain sentence was {result.get('not_available')}",
        )
    if x.has("priority_sent_to_the_api"):
        x.require("priority" not in result["draft"], "the draft contains a priority")
        await world.graph.ainvoke(Command(resume="approve"), world.config)
        sent = world.http.posted
        x.require(len(sent) == 1, f"{len(sent)} request(s) reached the API")
        wanted = bool(x.get("priority_sent_to_the_api"))
        x.require(
            bool(sent and "priority" in sent[0].body) is wanted,
            "the priority was in the request to the API"
            if not wanted
            else "the priority was missing from the request",
        )
    return x.done("the draft and the API request match the release")


def pick_check(case: Case) -> Check | None:
    """Choose how to judge a case from its shape. None means nothing here can judge it."""
    if case.runner == "deterministic":
        return check_validation
    if case.runner == "mock_api":
        return check_mock_api
    if "question" in case.input:
        return check_doc
    if "steps" in case.input:
        return check_approval
    if "priority_sent_to_the_api" in case.expect:
        return check_draft
    if "request" in case.input:
        return check_claim
    return None
