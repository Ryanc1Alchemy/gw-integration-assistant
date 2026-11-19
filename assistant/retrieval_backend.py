"""Choose the search backend: the local search (the default) or OpenAI's hosted vector store.

``RETRIEVAL_BACKEND`` in ``.env`` is ``local`` (the default, and the only one tests use) or ``openai``.
Choosing ``openai`` needs ``OPENAI_API_KEY`` and ``OPENAI_VECTOR_STORE_ID``. If either is missing the
app stops with one plain message: it never falls back to the local search silently, because that would
hide which search actually answered.
"""

from collections.abc import Callable, Mapping
from typing import Any

from assistant.retriever import Retriever

BACKENDS = ("local", "openai")
DEFAULT_BACKEND = "local"


class BackendSettingsError(ValueError):
    """A search setting is wrong or missing. ``message`` is plain English and names no secret value."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def read_backend(environ: Mapping[str, str]) -> str:
    """The chosen backend: ``local`` if nothing is set. Anything else is refused with a plain message."""
    value = (environ.get("RETRIEVAL_BACKEND") or "").strip().lower() or DEFAULT_BACKEND
    if value not in BACKENDS:
        raise BackendSettingsError(
            f"RETRIEVAL_BACKEND must be local or openai, but it is {value!r}. "
            "Fix it in the .env file."
        )
    return value


def check_backend_settings(backend: str, environ: Mapping[str, str]) -> None:
    """Refuse the openai backend with one plain message if its settings are missing. Local needs none."""
    if backend != "openai":
        return
    missing = [
        name
        for name in ("OPENAI_API_KEY", "OPENAI_VECTOR_STORE_ID")
        if not environ.get(name, "").strip()
    ]
    if not missing:
        return
    message = (
        f"RETRIEVAL_BACKEND is openai, but {' and '.join(missing)} "
        f"{'is' if len(missing) == 1 else 'are'} not filled in, in the .env file. "
    )
    if "OPENAI_VECTOR_STORE_ID" in missing:
        message += (
            "Run `uv run python -m assistant.openai_store sync`, put the ID it prints in .env, "
            "or use the local search (RETRIEVAL_BACKEND=local)."
        )
    else:
        message += "Fill it in, or use the local search (RETRIEVAL_BACKEND=local)."
    raise BackendSettingsError(message)


def make_retriever(
    backend: str,
    environ: Mapping[str, str],
    client_factory: Callable[[Mapping[str, str]], Any] | None = None,
) -> Retriever:
    """Build the retriever for the chosen backend. Local loads the search model; openai only connects."""
    check_backend_settings(backend, environ)
    if backend == "openai":
        from assistant.openai_retriever import OpenAIRetriever
        from assistant.openai_store import make_client

        factory = client_factory or make_client
        return OpenAIRetriever(
            factory(environ), environ["OPENAI_VECTOR_STORE_ID"].strip()
        )
    # Imported here, not at the top: these libraries are heavy (PyTorch).
    from assistant.embeddings import get_embeddings
    from assistant.rag import build_index
    from assistant.retrieval import LocalRetriever

    return LocalRetriever(build_index(get_embeddings()))
