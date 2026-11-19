"""Choose the search backend: OpenAI's hosted vector store (the default) or the local search.

``RETRIEVAL_BACKEND`` in ``.env`` is ``openai`` (the default, the main document search) or ``local``
(the search on this computer, which the tests use). ``openai`` needs ``OPENAI_API_KEY`` and a vector
store: run the sync command once and it saves the store's ID (see ``assistant.openai_store``). If the key
or the store is missing, the app stops with one plain message: it never falls back to the local search
silently, because that would hide which search actually answered.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from assistant.openai_store import SYNC_COMMAND, resolve_store_id
from assistant.retriever import Retriever

BACKENDS = ("local", "openai")
DEFAULT_BACKEND = "openai"


class BackendSettingsError(ValueError):
    """A search setting is wrong or missing. ``message`` is plain English and names no secret value."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def read_backend(environ: Mapping[str, str]) -> str:
    """The chosen backend: ``openai`` if nothing is set. Anything else is refused with a plain message."""
    value = (environ.get("RETRIEVAL_BACKEND") or "").strip().lower() or DEFAULT_BACKEND
    if value not in BACKENDS:
        raise BackendSettingsError(
            f"RETRIEVAL_BACKEND must be local or openai, but it is {value!r}. "
            "Fix it in the .env file."
        )
    return value


def check_backend_settings(
    backend: str, environ: Mapping[str, str], id_file: Path | None = None
) -> None:
    """Refuse the openai backend with one plain message if it is not set up. Local needs nothing."""
    if backend != "openai":
        return
    if not (environ.get("OPENAI_API_KEY") or "").strip():
        raise BackendSettingsError(
            "Document search needs OPENAI_API_KEY, which is not filled in, in the .env file. "
            "Fill it in, or use the local search (RETRIEVAL_BACKEND=local)."
        )
    if resolve_store_id(environ, id_file) is None:
        raise BackendSettingsError(
            "The document search isn't set up yet. Run this one command, then start the app again: "
            f"{SYNC_COMMAND}"
        )


def make_retriever(
    backend: str,
    environ: Mapping[str, str],
    client_factory: Callable[[Mapping[str, str]], Any] | None = None,
    id_file: Path | None = None,
) -> Retriever:
    """Build the retriever for the chosen backend. Local loads the search model; openai only connects."""
    check_backend_settings(backend, environ, id_file)
    if backend == "openai":
        from assistant.openai_retriever import OpenAIRetriever
        from assistant.openai_store import make_client

        factory = client_factory or make_client
        store_id = resolve_store_id(environ, id_file)
        assert store_id is not None  # check_backend_settings has just confirmed it
        return OpenAIRetriever(factory(environ), store_id)
    # Imported here, not at the top: these libraries are heavy (PyTorch).
    from assistant.embeddings import get_embeddings
    from assistant.rag import build_index
    from assistant.retrieval import LocalRetriever

    return LocalRetriever(build_index(get_embeddings()))
