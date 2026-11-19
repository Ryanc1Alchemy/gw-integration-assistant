"""An offline stand-in for the document search, so no test calls OpenAI.

It is the real ``OpenAIRetriever`` (the real filter, the real guard, the real hits) talking to the in-memory
fake OpenAI in ``tests/fake_openai.py``, after the real ``sync`` has uploaded the trainer's documents into it.
Only the network is faked: the fake ranks by shared words, which is good enough to find the right section.
"""

from collections.abc import Sequence

from assistant.openai_retriever import DEFAULT_K, OpenAIRetriever
from assistant.openai_store import sync
from data_pack.loaders import DocExcerpt, load_docs
from tests.fake_openai import FakeOpenAI


def offline_search(
    docs: Sequence[DocExcerpt] | None = None, k: int = DEFAULT_K
) -> tuple[FakeOpenAI, OpenAIRetriever]:
    """A fake OpenAI client holding the documents, and the real retriever searching it."""
    client = FakeOpenAI()
    store_id = sync(
        client, None, docs if docs is not None else load_docs(), lambda _: None
    )
    return client, OpenAIRetriever(client, store_id, k=k)


def offline_retriever(
    docs: Sequence[DocExcerpt] | None = None, k: int = DEFAULT_K
) -> OpenAIRetriever:
    """Just the retriever, for tests that do not need the fake client."""
    return offline_search(docs, k)[1]
