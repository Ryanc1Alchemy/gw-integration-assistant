"""Build the document search: OpenAI's hosted vector store, the only document search.

It needs ``OPENAI_API_KEY`` and a vector store: run the sync command once and it saves the store's ID
(see ``assistant.openai_store``). If the key or the store is missing, the app stops with one plain
message. There is no other search to fall back to, so nothing can answer from a different source
without saying so.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from assistant.openai_store import SYNC_COMMAND, resolve_store_id
from assistant.retriever import Retriever


class BackendSettingsError(ValueError):
    """A search setting is wrong or missing. ``message`` is plain English and names no secret value."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def check_backend_settings(
    environ: Mapping[str, str], id_file: Path | None = None
) -> None:
    """Refuse with one plain message if the document search is not set up."""
    if not (environ.get("OPENAI_API_KEY") or "").strip():
        raise BackendSettingsError(
            "Document search needs OPENAI_API_KEY, which is not filled in, in the .env file."
        )
    if resolve_store_id(environ, id_file) is None:
        raise BackendSettingsError(
            "The document search isn't set up yet. Run this one command, then start the app again: "
            f"{SYNC_COMMAND}"
        )


def make_retriever(
    environ: Mapping[str, str],
    client_factory: Callable[[Mapping[str, str]], Any] | None = None,
    id_file: Path | None = None,
) -> Retriever:
    """Build the OpenAI document search. It only connects: there is no model to load."""
    check_backend_settings(environ, id_file)
    from assistant.openai_retriever import OpenAIRetriever
    from assistant.openai_store import make_client

    factory = client_factory or make_client
    store_id = resolve_store_id(environ, id_file)
    assert store_id is not None  # check_backend_settings has just confirmed it
    return OpenAIRetriever(factory(environ), store_id)
