"""A tiny deterministic embedder for tests, so no model is downloaded and no network is used."""

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """Words hashed into 64 dimensions. Texts that share words are close; it needs nothing else."""

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z0-9_.]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % 64
            vector[slot] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
