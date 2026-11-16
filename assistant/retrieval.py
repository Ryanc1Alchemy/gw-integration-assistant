"""Search only the documents of the selected product and release (requirement R1).

The release is chosen first and the search happens inside it: the vector store filters its pieces
**before** ranking them, so the best pieces of the selected release come back even when another
release's pieces would have ranked higher. A final guard refuses to return anything from another
product or release, so a mixed answer is impossible even if the filter were ever to fail.
"""

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from contracts.releases import resolve_release

DEFAULT_K = 4
Status = Literal["ok", "no_documentation_for_release"]


class CrossReleaseError(RuntimeError):
    """The search returned a piece from another product or release. This is a bug, so nothing is returned."""


@dataclass(frozen=True)
class Hit:
    """One search result: the piece, how similar it is to the question, and where it came from."""

    piece: Document
    score: float

    @property
    def citation(self) -> dict[str, str]:
        """The facts needed to cite this piece."""
        meta = self.piece.metadata
        return {
            key: meta[key]
            for key in ("product", "release", "doc_id", "title", "section")
        }


@dataclass(frozen=True)
class RetrievalResult:
    """The outcome of a search: a status, the product and release searched, and the hits."""

    status: Status
    product: str
    release: str
    hits: list[Hit]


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
        "ok", product, release, [Hit(piece, score) for piece, score in results]
    )
