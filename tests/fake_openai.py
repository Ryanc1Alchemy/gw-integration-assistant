"""A fake OpenAI client for tests: vector stores, files and search, all in memory.

Nothing here talks to a network or reads an API key. It records every call in ``calls`` so tests can
prove what was and was not touched, and it can hold a colleague's store and files so tests can prove
those are never changed. Deliberately, it has NO ``list`` methods: the real code must never list stores
or files, so using one would fail the test.
"""

import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


class NotFoundError(Exception):
    """Named like the real SDK's NotFoundError, which the code recognises by name."""


@dataclass
class FakeStoreData:
    id: str
    name: str
    metadata: dict[str, str]
    expires_after: dict[str, Any] | None = None
    files: dict[str, dict[str, str]] = field(
        default_factory=dict
    )  # file id -> attributes
    contents: dict[str, str] = field(default_factory=dict)  # file id -> text


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class _VectorStoreFiles:
    def __init__(self, world: "FakeOpenAI") -> None:
        self._w = world

    def create_and_poll(
        self,
        file_id: str,
        *,
        vector_store_id: str,
        attributes=None,
        chunking_strategy=None,
    ) -> Any:
        self._w.calls.append(
            (
                "vector_stores.files.create_and_poll",
                vector_store_id,
                file_id,
                dict(attributes or {}),
                chunking_strategy,
            )
        )
        store = self._w._store(vector_store_id)
        if self._w.fail_processing_after is not None:
            if len(store.files) >= self._w.fail_processing_after:
                return SimpleNamespace(status="failed", id=file_id)
        store.files[file_id] = dict(attributes or {})
        store.contents[file_id] = self._w.file_text[file_id]
        return SimpleNamespace(status="completed", id=file_id)

    def delete(self, file_id: str, *, vector_store_id: str) -> Any:
        self._w.calls.append(("vector_stores.files.delete", vector_store_id, file_id))
        store = self._w._store(vector_store_id)
        if file_id not in store.files:
            raise NotFoundError(file_id)
        del store.files[file_id]
        store.contents.pop(file_id, None)
        return SimpleNamespace(id=file_id, deleted=True)


class _VectorStores:
    def __init__(self, world: "FakeOpenAI") -> None:
        self._w = world
        self.files = _VectorStoreFiles(world)

    def create(
        self, *, name: str, expires_after=None, metadata=None, **extra: Any
    ) -> Any:
        self._w.counter += 1
        store_id = f"vs_fake{self._w.counter}"
        self._w.calls.append(
            (
                "vector_stores.create",
                store_id,
                name,
                expires_after,
                dict(metadata or {}),
            )
        )
        self._w.stores[store_id] = FakeStoreData(
            store_id, name, dict(metadata or {}), expires_after
        )
        return self._view(self._w.stores[store_id])

    def retrieve(self, store_id: str) -> Any:
        self._w.calls.append(("vector_stores.retrieve", store_id))
        return self._view(self._w._store(store_id))

    def update(self, store_id: str, *, metadata=None, **extra: Any) -> Any:
        self._w.calls.append(("vector_stores.update", store_id, dict(metadata or {})))
        store = self._w._store(store_id)
        store.metadata = dict(metadata or {})
        return self._view(store)

    def delete(self, store_id: str) -> Any:
        self._w.calls.append(("vector_stores.delete", store_id))
        self._w._store(store_id)
        del self._w.stores[store_id]
        return SimpleNamespace(id=store_id, deleted=True)

    def search(
        self,
        vector_store_id: str,
        *,
        query: str,
        filters=None,
        max_num_results=None,
        rewrite_query=None,
        **extra: Any,
    ) -> Any:
        self._w.calls.append(
            (
                "vector_stores.search",
                vector_store_id,
                query,
                filters,
                max_num_results,
                rewrite_query,
            )
        )
        if self._w.search_error is not None:
            raise self._w.search_error
        store = self._w._store(vector_store_id)
        scored = []
        for file_id, attributes in store.files.items():
            if not _matches(filters, attributes):
                continue
            text = store.contents[file_id]
            overlap = len(_words(query) & _words(text))
            scored.append((overlap, file_id, attributes, text))
        scored.sort(key=lambda row: -row[0])
        results = []
        for overlap, file_id, attributes, text in scored[: max_num_results or 10]:
            results.append(
                SimpleNamespace(
                    file_id=file_id,
                    filename=self._w.file_names[file_id],
                    score=overlap / (1 + len(_words(query))),
                    attributes=dict(attributes),
                    content=[SimpleNamespace(type="text", text=text)],
                )
            )
        results = self._w.tamper(results)
        return SimpleNamespace(data=results)

    @staticmethod
    def _view(store: FakeStoreData) -> Any:
        total = len(store.files)
        return SimpleNamespace(
            id=store.id,
            name=store.name,
            metadata=dict(store.metadata),
            expires_after=store.expires_after,
            file_counts=SimpleNamespace(total=total, completed=total),
            usage_bytes=sum(len(t.encode()) for t in store.contents.values()),
            status=getattr(store, "status", "completed"),  # a test can set "expired"
        )


class _Files:
    def __init__(self, world: "FakeOpenAI") -> None:
        self._w = world

    def create(self, *, file: tuple[str, bytes, str], purpose: str) -> Any:
        name, content, _mime = file
        self._w.counter += 1
        file_id = f"file-fake{self._w.counter}"
        self._w.calls.append(("files.create", file_id, name, purpose))
        self._w.file_names[file_id] = name
        self._w.file_text[file_id] = content.decode("utf-8")
        return SimpleNamespace(id=file_id, filename=name)

    def retrieve(self, file_id: str) -> Any:
        self._w.calls.append(("files.retrieve", file_id))
        if file_id not in self._w.file_names:
            raise NotFoundError(file_id)
        return SimpleNamespace(id=file_id, filename=self._w.file_names[file_id])

    def delete(self, file_id: str) -> Any:
        self._w.calls.append(("files.delete", file_id))
        if file_id not in self._w.file_names:
            raise NotFoundError(file_id)
        del self._w.file_names[file_id]
        del self._w.file_text[file_id]
        return SimpleNamespace(id=file_id, deleted=True)


def _matches(filters: dict[str, Any] | None, attributes: dict[str, str]) -> bool:
    """Whether a file's attributes satisfy the search filter (eq comparisons joined with and)."""
    if not filters:
        return True
    if filters["type"] == "and":
        return all(_matches(f, attributes) for f in filters["filters"])
    if filters["type"] == "eq":
        return attributes.get(filters["key"]) == filters["value"]
    raise AssertionError(f"the fake does not understand the filter {filters!r}")


class FakeOpenAI:
    """An in-memory stand-in for ``openai.OpenAI`` with just what this project uses."""

    def __init__(self) -> None:
        self.counter = 0
        self.stores: dict[str, FakeStoreData] = {}
        self.file_names: dict[str, str] = {}
        self.file_text: dict[str, str] = {}
        self.calls: list[tuple[Any, ...]] = []
        self.search_error: Exception | None = None
        self.fail_processing_after: int | None = (
            None  # a file past this many in a store fails
        )
        self.tamper = lambda results: results  # lets a test make the search misbehave
        self.vector_stores = _VectorStores(self)
        self.files = _Files(self)

    def _store(self, store_id: str) -> FakeStoreData:
        if store_id not in self.stores:
            raise NotFoundError(store_id)
        return self.stores[store_id]

    def add_colleague_store(
        self, name: str = "Colleague notes", n_files: int = 3
    ) -> str:
        """A store and files that belong to someone else; tests prove they are never touched."""
        self.counter += 1
        store_id = f"vs_colleague{self.counter}"
        store = FakeStoreData(store_id, name, {"owner": "someone-else"})
        for i in range(n_files):
            self.counter += 1
            file_id = f"file-colleague{self.counter}"
            # one of them is even named like ours, to prove the name alone is not enough
            filename = f"gwia_rc_not_ours_{i}.md" if i == 0 else f"colleague_{i}.md"
            self.file_names[file_id] = filename
            self.file_text[file_id] = f"colleague text {i}"
            store.files[file_id] = {"owner": "someone-else"}
            store.contents[file_id] = f"colleague text {i}"
        self.stores[store_id] = store
        return store_id

    def snapshot_of(self, store_id: str) -> tuple[Any, ...]:
        """Everything about one store, to compare before and after."""
        store = self.stores[store_id]
        return (
            store.name,
            dict(store.metadata),
            dict(store.files),
            {f: self.file_names.get(f) for f in store.files},
        )

    def touched_stores(self) -> set[str]:
        """Every vector store ID any call mentioned."""
        return {c[1] for c in self.calls if c[0].startswith("vector_stores.")}

    def called(self, name: str) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] == name]
