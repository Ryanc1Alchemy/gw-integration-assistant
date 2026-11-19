"""Tests for the small command that tries the assistant. It is run here with a scripted drafter."""

import pytest

from assistant.answers import AnswerDraft
from assistant.ask import format_answer, main
from assistant.rag import build_index
from tests.fake_embeddings import FakeEmbeddings

QUESTION = "how long does an access token last"


class ScriptedDrafter:
    """Returns one scripted draft and records the release it was asked about."""

    def __init__(self, draft: AnswerDraft) -> None:
        self.draft_result = draft
        self.releases: list[str] = []

    def draft(self, question, release, sources, feedback=None) -> AnswerDraft:
        self.releases.append(release)
        return self.draft_result


@pytest.fixture(scope="module")
def store():
    """The trainer's documents with the fake embedder."""
    return build_index(FakeEmbeddings())


def run(argv: list[str], store, draft: AnswerDraft):
    """Run the command with a scripted drafter and collect what it prints."""
    lines: list[str] = []
    drafter = ScriptedDrafter(draft)
    code = main(argv, drafter=drafter, store=store, out=lines.append)
    return code, "\n".join(lines), drafter


GOOD = AnswerDraft(
    answerable=True, answer="A token lasts 3600 seconds [1].", cited_sources=[1]
)


def test_a_good_answer_prints_the_text_and_its_sources_and_exits_zero(store) -> None:
    """The answer, then a numbered list of where it came from."""
    code, output, _ = run([QUESTION], store, GOOD)
    assert code == 0
    assert output.splitlines()[0] == "A token lasts 3600 seconds [1]."
    assert "Sources (Guidewire ClaimCenter, Kufri 2024.1):" in output
    assert "  [1] " in output and "doc" in output


def test_the_release_defaults_to_the_current_one(store) -> None:
    """With no --release the current release is used."""
    _, _, drafter = run([QUESTION], store, GOOD)
    assert drafter.releases == ["Kufri 2024.1"]


def test_a_release_with_no_documents_says_so_and_exits_one_without_asking_the_model(
    store,
) -> None:
    """The fixed message is printed and the model is never called."""
    code, output, drafter = run([QUESTION, "--release", "Kufri 2023.2"], store, GOOD)
    assert code == 1
    assert (
        "There's no documentation for Kufri 2023.2, so I can't answer this. I won't use another release's documentation, because it may not apply to Kufri 2023.2."
        in output
    )
    assert "Sources" not in output
    assert drafter.releases == []


def test_not_in_the_documentation_exits_one_with_no_sources(store) -> None:
    """A question the sources cannot answer prints the plain message."""
    draft = AnswerDraft(answerable=False, answer="", cited_sources=[])
    code, output, _ = run(["how do i delete a claim"], store, draft)
    assert code == 1
    assert "isn't covered in the Kufri 2024.1 documentation" in output
    assert "Sources" not in output


def test_an_unknown_release_prints_an_error_and_exits_two(store) -> None:
    """A release the trainer does not list is reported, not searched."""
    code, output, drafter = run([QUESTION, "--release", "Kufri 2099.9"], store, GOOD)
    assert code == 2
    assert output.startswith("Error: Unknown release")
    assert drafter.releases == []


def test_a_blank_question_prints_an_error_and_exits_two(store) -> None:
    """There is nothing to search for."""
    code, output, _ = run(["   "], store, GOOD)
    assert code == 2 and output.startswith("Error:")


def test_format_answer_without_citations_is_just_the_text() -> None:
    """No sources, no 'Sources' heading."""
    from assistant.answers import Answer

    answer = Answer(
        "not_in_documentation",
        "Not covered.",
        [],
        "Guidewire ClaimCenter",
        "Kufri 2024.1",
        1,
    )
    assert format_answer(answer) == "Not covered."
