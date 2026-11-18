"""The local embedding model (decision D8): ``all-MiniLM-L6-v2`` from sentence-transformers.

The model, and the heavy libraries behind it, are only loaded when ``get_embeddings`` is first
called, so importing the rest of the assistant stays fast. The model (about 90 MB) downloads once,
the first time it is used, and is then cached on this computer. Nothing is sent anywhere.
"""

from functools import cache

from langchain_core.embeddings import Embeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@cache
def get_embeddings() -> Embeddings:
    """Create the local embedding model once and reuse it."""
    # Imported here, not at the top, so that importing this module does not load PyTorch.
    from langchain_huggingface import HuggingFaceEmbeddings

    try:
        # Use the copy already on this computer: no network check, so it starts sooner and cannot stall.
        return HuggingFaceEmbeddings(
            model_name=MODEL_NAME, model_kwargs={"local_files_only": True}
        )
    except Exception:  # noqa: BLE001 - only the very first run: the model is not downloaded yet
        return HuggingFaceEmbeddings(model_name=MODEL_NAME)
