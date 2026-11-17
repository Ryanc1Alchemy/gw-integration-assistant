"""The chat model (decision D7): OpenAI ``gpt-4.1-mini`` at temperature 0, via ``init_chat_model``.

The model sits behind one function, so swapping the provider later (for example to Amazon Bedrock)
is a one-line change to ``MODEL``. The API key is read from ``OPENAI_API_KEY`` in ``.env`` or the
environment. It is never printed, logged or put into an error message.
"""

import os
from collections.abc import Mapping
from functools import cache

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

MODEL = "openai:gpt-4.1-mini"


def require_api_key(environ: Mapping[str, str]) -> None:
    """Raise a clear error that names the variable (never a value) if the API key is not set."""
    if not environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in .env (see .env.example).")


@cache
def get_llm() -> BaseChatModel:
    """Create the chat model once and reuse it. Temperature 0 keeps answers steady."""
    load_dotenv()
    require_api_key(os.environ)
    # Imported here so that importing the rest of the assistant stays fast.
    from langchain.chat_models import init_chat_model

    return init_chat_model(MODEL, temperature=0)
