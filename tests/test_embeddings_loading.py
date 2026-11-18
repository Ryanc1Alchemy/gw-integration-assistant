"""Tests for how the embedding model is loaded: from this computer first, a download only if it is missing.

The real model is never loaded here; the class is replaced by a fake that records how it was asked.
"""

import sys
import types

import pytest

from assistant import embeddings as embeddings_module


class FakeHuggingFaceEmbeddings:
    calls: list[dict] = []
    fail_when_local_only = False

    def __init__(self, **kwargs) -> None:
        FakeHuggingFaceEmbeddings.calls.append(kwargs)
        local = kwargs.get("model_kwargs", {}).get("local_files_only")
        if local and FakeHuggingFaceEmbeddings.fail_when_local_only:
            raise OSError("the model is not on this computer")
        self.kwargs = kwargs


@pytest.fixture(autouse=True)
def fake_library(monkeypatch):
    FakeHuggingFaceEmbeddings.calls = []
    FakeHuggingFaceEmbeddings.fail_when_local_only = False
    module = types.ModuleType("langchain_huggingface")
    module.HuggingFaceEmbeddings = FakeHuggingFaceEmbeddings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_huggingface", module)
    embeddings_module.get_embeddings.cache_clear()
    yield
    embeddings_module.get_embeddings.cache_clear()


def test_the_copy_on_this_computer_is_used_first_with_no_download() -> None:
    model = embeddings_module.get_embeddings()
    assert len(FakeHuggingFaceEmbeddings.calls) == 1
    assert FakeHuggingFaceEmbeddings.calls[0] == {
        "model_name": embeddings_module.MODEL_NAME,
        "model_kwargs": {"local_files_only": True},
    }
    assert model.kwargs["model_name"] == embeddings_module.MODEL_NAME


def test_on_the_very_first_run_it_falls_back_to_a_normal_download() -> None:
    FakeHuggingFaceEmbeddings.fail_when_local_only = True
    embeddings_module.get_embeddings()
    assert [c.get("model_kwargs") for c in FakeHuggingFaceEmbeddings.calls] == [
        {"local_files_only": True},
        None,
    ]


def test_the_model_is_created_only_once() -> None:
    first = embeddings_module.get_embeddings()
    second = embeddings_module.get_embeddings()
    assert first is second and len(FakeHuggingFaceEmbeddings.calls) == 1


def test_the_model_is_still_the_trainers_chosen_local_one() -> None:
    assert embeddings_module.MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
