"""Search the trainer's documents in OpenAI's hosted vector store, behind the Retriever interface.

This is the main search backend (``RETRIEVAL_BACKEND=openai``). It returns exactly the same
provider-neutral ``RetrievalResult`` as the local search, so the citation check, the release rule (D22)
and the page keep working unchanged.

* Every search carries a filter on the product AND the release, so the store ranks only the selected
  release's documents. A release with no documents returns no hits and the same "no documentation
  available for this release" status as the local search.
* Each file in the store is one whole section of a trainer document (see ``assistant.openai_store``),
  so a hit on a table returns the whole table.
* A final guard refuses a result from another product or release, or one without its labels, so a
  mixed answer is impossible even if the filter were ever to fail.

The OpenAI client is passed in, so tests use a fake and never call OpenAI. Errors from OpenAI are turned
into a plain ``RetrievalBackendError`` that never repeats the provider's raw text.
"""

from typing import Any

from assistant.retriever import (
    CrossReleaseError,
    Hit,
    RetrievalBackendError,
    RetrievalResult,
)
from contracts.releases import resolve_release

DEFAULT_K = 4
REQUIRED_LABELS = ("product", "release", "doc_id", "title", "section")
EXPIRED_MESSAGE = (
    "The document store has expired or was deleted. Run this one command to set it up again, "
    "then restart the app: uv run python -m assistant.openai_store sync"
)
UNREACHABLE_MESSAGE = (
    "The OpenAI vector store could not be searched right now. Check the internet connection and "
    "the OpenAI key, then try again."
)


def _is_gone(error: Exception) -> bool:
    """Whether OpenAI said the store does not exist (it expired or was deleted)."""
    return type(error).__name__ == "NotFoundError"


def _filter(product: str, release: str) -> dict[str, Any]:
    """The search filter: this product AND this release."""
    return {
        "type": "and",
        "filters": [
            {"type": "eq", "key": "product", "value": product},
            {"type": "eq", "key": "release", "value": release},
        ],
    }


def _hit(result: Any, product: str, release: str) -> Hit:
    """One search result as a Hit, refusing anything out of scope or unlabelled."""
    labels = dict(result.attributes or {})
    missing = [name for name in REQUIRED_LABELS if not labels.get(name)]
    if missing:
        raise CrossReleaseError(
            "A search result had no labels, so no answer is given from it."
        )
    if labels["product"] != product or labels["release"] != release:
        raise CrossReleaseError(
            f"The search returned a piece from outside {product} {release}, so no answer is given."
        )
    text = "\n".join(
        part.text for part in result.content if getattr(part, "type", "text") == "text"
    )
    return Hit(
        text=text,
        product=labels["product"],
        release=labels["release"],
        doc_id=labels["doc_id"],
        title=labels["title"],
        section=labels["section"],
        score=float(result.score),
    )


class OpenAIRetriever:
    """The OpenAI hosted vector store, behind the Retriever interface the agent uses."""

    def __init__(self, client: Any, vector_store_id: str, k: int = DEFAULT_K) -> None:
        if not vector_store_id.strip():
            raise ValueError("A vector store ID is needed.")
        if k < 1:
            raise ValueError("k must be at least 1.")
        self._client = client
        self._store_id = vector_store_id.strip()
        self._k = k

    def check_store(self) -> None:
        """Confirm the store is there and has not expired, so a problem shows when the app starts.

        Raises ``RetrievalBackendError`` with a plain message. It reads one store (its own) and nothing else.
        """
        try:
            store = self._client.vector_stores.retrieve(self._store_id)
        except Exception as error:  # noqa: BLE001 - turned into a plain message below
            raise RetrievalBackendError(
                EXPIRED_MESSAGE if _is_gone(error) else UNREACHABLE_MESSAGE
            ) from error
        if getattr(store, "status", None) == "expired":
            raise RetrievalBackendError(EXPIRED_MESSAGE)

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        """Search this product and release only. Raises ``RetrievalBackendError`` if OpenAI fails."""
        if not question.strip():
            raise ValueError("The question must not be empty.")
        release = resolve_release(release)
        try:
            page = self._client.vector_stores.search(
                self._store_id,
                query=question,
                filters=_filter(product, release),
                max_num_results=self._k,
                rewrite_query=False,
            )
            results = list(page.data)
        except Exception as error:  # noqa: BLE001 - turned into a plain message below
            raise RetrievalBackendError(
                EXPIRED_MESSAGE if _is_gone(error) else UNREACHABLE_MESSAGE
            ) from error
        if not results:
            return RetrievalResult("no_documentation_for_release", product, release, [])
        return RetrievalResult(
            "ok", product, release, [_hit(r, product, release) for r in results]
        )
