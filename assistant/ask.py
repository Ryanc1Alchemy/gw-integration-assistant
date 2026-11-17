"""Try the documentation assistant from the command line.

    uv run python -m assistant.ask "Which fields are required to create an activity?"
    uv run python -m assistant.ask "How long does a token last?" --release "Kufri 2023.2"

It builds the search index from the trainer's documents, retrieves only the selected release's
pieces, and asks OpenAI for a cited answer. It needs ``OPENAI_API_KEY`` in ``.env``. The key is
never printed. Each question makes one or two model calls.
"""

import argparse
import sys
from collections.abc import Callable, Sequence

from langchain_core.vectorstores import InMemoryVectorStore

from assistant.answers import Answer, Drafter, answer_question
from assistant.retrieval import LocalRetriever
from contracts.releases import UnknownReleaseError, latest_release

DEFAULT_PRODUCT = "Guidewire ClaimCenter"


def format_answer(answer: Answer) -> str:
    """The answer and its numbered sources as plain text."""
    lines = [answer.text]
    if answer.citations:
        lines += ["", f"Sources ({answer.product}, {answer.release}):"]
        for citation in answer.citations:
            lines.append(
                f"  [{citation.number}] {citation.title} - {citation.section} ({citation.doc_id})"
            )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    drafter: Drafter | None = None,
    store: InMemoryVectorStore | None = None,
    out: Callable[[str], None] = print,
) -> int:
    """Run one question. The drafter and store can be supplied, which is how the tests avoid OpenAI."""
    parser = argparse.ArgumentParser(
        prog="assistant.ask", description=__doc__.splitlines()[0]
    )
    parser.add_argument("question", help="the question to ask")
    parser.add_argument(
        "--release", default=latest_release(), help="the release to answer from"
    )
    parser.add_argument(
        "--product", default=DEFAULT_PRODUCT, help="the product to answer from"
    )
    args = parser.parse_args(argv)
    if drafter is None or store is None:
        # Imported here so that importing this module (and its tests) stays fast.
        from assistant.answers import LlmDrafter
        from assistant.embeddings import get_embeddings
        from assistant.llm import get_llm
        from assistant.rag import build_index

        store = store or build_index(get_embeddings())
        drafter = drafter or LlmDrafter(get_llm())
    try:
        answer = answer_question(
            drafter, LocalRetriever(store), args.question, args.product, args.release
        )
    except (UnknownReleaseError, ValueError) as error:
        out(f"Error: {error}")
        return 2
    out(format_answer(answer))
    return 0 if answer.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
