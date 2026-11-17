"""Search only the documents of the selected product and release (requirement R1).

The release is chosen first and the search happens inside it: the vector store filters its pieces
**before** ranking them, so the best pieces of the selected release come back even when another
release's pieces would have ranked higher. A final guard refuses to return anything from another
product or release, so a mixed answer is impossible even if the filter were ever to fail.
"""

from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from assistant.retriever import Hit, RetrievalResult, Retriever, Status
from contracts.releases import resolve_release

DEFAULT_K = 4

__all__ = [
    "DEFAULT_K",
    "CrossReleaseError",
    "Hit",
    "LocalRetriever",
    "RetrievalResult",
    "Retriever",
    "Status",
    "indexed_products",
    "indexed_releases",
    "retrieve",
]


class CrossReleaseError(RuntimeError):
    """The search returned a piece from another product or release. This is a bug, so nothing is returned."""


def _hit(piece: Document, score: float) -> Hit:
    """Turn a stored piece into the provider-neutral Hit the rest of the assistant uses."""
    meta = piece.metadata
    return Hit(
        text=piece.page_content,
        product=meta["product"],
        release=meta["release"],
        doc_id=meta["doc_id"],
        title=meta["title"],
        section=meta["section"],
        score=score,
    )


def _metadata(store: InMemoryVectorStore) -> list[dict[str, Any]]:
    """The labels of every piece in the index."""
    return [entry["metadata"] for entry in store.store.values()]


def indexed_products(store: InMemoryVectorStore) -> list[str]:
    """The products that have documents in the index, sorted."""
    return sorted({meta["product"] for meta in _metadata(store)})


def indexed_releases(
    store: InMemoryVectorStore, product: str | None = None
) -> list[str]:
    """The releases that have documents in the index (for one product, if given), sorted."""
    return sorted(
        {
            meta["release"]
            for meta in _metadata(store)
            if product is None or meta["product"] == product
        }
    )


def retrieve(
    store: InMemoryVectorStore,
    question: str,
    product: str,
    release: str,
    k: int = DEFAULT_K,
) -> RetrievalResult:
    """Find the pieces that best match the question, searching only this product and release.

    Raises ``UnknownReleaseError`` for a release the trainer does not list. A product or release
    with no indexed documents returns the status ``no_documentation_for_release`` and no hits.
    """
    if not question.strip():
        raise ValueError("The question must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    release = resolve_release(release)
    if not any(
        meta["product"] == product and meta["release"] == release
        for meta in _metadata(store)
    ):
        return RetrievalResult("no_documentation_for_release", product, release, [])

    def in_scope(piece: Document) -> bool:
        return (
            piece.metadata["product"] == product
            and piece.metadata["release"] == release
        )

    results = store.similarity_search_with_score(question, k=k, filter=in_scope)
    if not all(in_scope(piece) for piece, _ in results):
        raise CrossReleaseError(
            f"The search returned a piece from outside {product} {release}, so no answer is given."
        )
    return RetrievalResult(
        "ok", product, release, [_hit(piece, score) for piece, score in results]
    )


class LocalRetriever:
    """The local in-memory search, behind the Retriever interface the agent uses."""

    def __init__(self, store: InMemoryVectorStore, k: int = DEFAULT_K) -> None:
        self._store = store
        self._k = k

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        """Search the local index for this product and release only."""
        return retrieve(self._store, question, product, release, k=self._k)
