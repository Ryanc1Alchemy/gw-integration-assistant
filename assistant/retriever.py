"""The search interface the agent depends on, and the plain shapes it returns.

Nothing here imports a vector store, LangChain or the OpenAI library. The agent graph only knows
this interface, so the local in-memory search (``assistant.retrieval``) can later be swapped for
another backend, such as OpenAI's hosted vector store, without touching the graph. A backend must
return the same provider-neutral ``RetrievalResult``, so the citation checks keep working.
"""

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

Status = Literal["ok", "no_documentation_for_release"]


class CrossReleaseError(RuntimeError):
    """A piece from another product or release came back. This is a bug, so nothing is returned."""


class RetrievalBackendError(RuntimeError):
    """The search backend could not be reached or used (for example an expired or missing store).

    The message is plain English and never holds the provider's raw error text, which could hold a key.
    """


@dataclass(frozen=True)
class Hit:
    """One search result: the text of the piece, where it came from, and how similar it is."""

    text: str
    product: str
    release: str
    doc_id: str
    title: str
    section: str
    score: float

    @property
    def citation(self) -> dict[str, str]:
        """The facts needed to cite this piece."""
        return {
            "product": self.product,
            "release": self.release,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """The outcome of a search: a status, the product and release searched, and the hits."""

    status: Status
    product: str
    release: str
    hits: list[Hit]


@runtime_checkable
class Retriever(Protocol):
    """Anything that can find the documentation pieces for one product and release."""

    def retrieve(self, question: str, product: str, release: str) -> RetrievalResult:
        """Search only this product and release. Never return a piece from another one."""
