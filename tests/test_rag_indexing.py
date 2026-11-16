"""Tests for turning the trainer's documents into labelled, searchable pieces."""

import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings

from assistant import embeddings as embeddings_module
from assistant.rag import CHUNK_OVERLAP, CHUNK_SIZE, build_index, split_docs
from data_pack.loaders import DocExcerpt, DocSection, load_docs

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_docs()
LABELS = {
    "product",
    "release",
    "doc_id",
    "title",
    "section",
    "chunk_index",
    "chunk_count",
}


class FakeEmbeddings(Embeddings):
    """A tiny deterministic embedder for tests: words hashed into 64 dimensions. No download."""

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


def section_keys(pieces) -> list[tuple[str, str]]:
    """The (doc_id, section) of each piece, in order, without repeats."""
    seen: list[tuple[str, str]] = []
    for piece in pieces:
        key = (piece.metadata["doc_id"], piece.metadata["section"])
        if key not in seen:
            seen.append(key)
    return seen


def test_every_section_of_every_document_becomes_at_least_one_piece() -> None:
    """Nothing in the trainer's documents is left out of the index."""
    pieces = split_docs(DOCS)
    expected = [
        (doc.doc_id, section.heading) for doc in DOCS for section in doc.sections
    ]
    assert section_keys(pieces) == expected
    assert len(expected) == 18


def test_no_piece_is_empty_and_each_starts_with_its_title_and_heading() -> None:
    """A piece makes sense on its own: it names the document and section it comes from."""
    for piece in split_docs(DOCS):
        header = f"{piece.metadata['title']} - {piece.metadata['section']}"
        assert piece.page_content.startswith(header + "\n\n")
        assert piece.page_content.removeprefix(header).strip()


def test_every_piece_carries_the_full_set_of_labels_matching_its_document() -> None:
    """Product, release, doc ID, title and section are present and correct on every piece."""
    by_id = {doc.doc_id: doc for doc in DOCS}
    for piece in split_docs(DOCS):
        meta = piece.metadata
        assert set(meta) == LABELS
        doc = by_id[meta["doc_id"]]
        assert (meta["product"], meta["release"], meta["title"]) == (
            doc.product,
            doc.release,
            doc.title,
        )
        assert meta["section"] in [section.heading for section in doc.sections]
        assert meta["release"] == "Kufri 2024.1"


def test_prose_sections_are_split_only_when_longer_than_the_chunk_size() -> None:
    """A section with no table stays whole if short and is split if long; tables follow their own rule."""
    pieces = split_docs(DOCS)
    checked = 0
    for doc in DOCS:
        for section in doc.sections:
            if any(line.lstrip().startswith("|") for line in section.text.splitlines()):
                continue
            counts = {
                p.metadata["chunk_count"]
                for p in pieces
                if (p.metadata["doc_id"], p.metadata["section"])
                == (doc.doc_id, section.heading)
            }
            assert len(counts) == 1
            assert (counts.pop() > 1) == (
                len(section.text.replace("---", "").strip()) > CHUNK_SIZE
            )
            checked += 1
    assert checked >= 5
    assert (CHUNK_SIZE, CHUNK_OVERLAP) == (800, 100)


def test_labels_survive_splitting_when_a_section_is_cut_into_several_pieces() -> None:
    """Forcing tiny pieces makes sections split, and every piece keeps all its labels."""
    pieces = split_docs(DOCS, chunk_size=120, chunk_overlap=20)
    assert len(pieces) > 18
    by_id = {doc.doc_id: doc for doc in DOCS}
    for piece in pieces:
        meta = piece.metadata
        assert set(meta) == LABELS
        assert meta["release"] == by_id[meta["doc_id"]].release
        assert 0 <= meta["chunk_index"] < meta["chunk_count"]


def test_split_pieces_of_a_section_are_numbered_in_order_and_counted() -> None:
    """chunk_index runs 0..n-1 for each section and chunk_count says how many there are."""
    pieces = split_docs(DOCS, chunk_size=120, chunk_overlap=20)
    for key in section_keys(pieces):
        group = [
            p for p in pieces if (p.metadata["doc_id"], p.metadata["section"]) == key
        ]
        assert [p.metadata["chunk_index"] for p in group] == list(range(len(group)))
        assert {p.metadata["chunk_count"] for p in group} == {len(group)}


def test_no_text_is_lost_when_a_section_is_split() -> None:
    """Every word of every section (apart from the --- rules) still appears in one of its pieces."""
    pieces = split_docs(DOCS, chunk_size=120, chunk_overlap=20)
    for doc in DOCS:
        for section in doc.sections:
            joined = " ".join(
                p.page_content
                for p in pieces
                if (p.metadata["doc_id"], p.metadata["section"])
                == (doc.doc_id, section.heading)
            )
            for word in section.text.split():
                if word != "---":
                    assert word in joined, (doc.doc_id, section.heading, word)


def test_pieces_come_out_in_document_and_section_order() -> None:
    """Documents and their sections keep the order the trainer wrote them in."""
    order = [doc.doc_id for doc in DOCS]
    seen = [piece.metadata["doc_id"] for piece in split_docs(DOCS)]
    assert sorted(set(seen), key=seen.index) == order


def test_the_key_facts_are_findable_in_the_right_documents() -> None:
    """Spot checks that the content is really there, in the document it belongs to."""
    pieces = split_docs(DOCS)

    def has(doc_id: str, text: str) -> bool:
        return any(
            p.metadata["doc_id"] == doc_id and text in p.page_content for p in pieces
        )

    assert has("doc3_auth_and_versioning", "3600")
    assert has("doc3_auth_and_versioning", "3300")
    assert has("doc2_activity_creation", "document_request")
    assert has("doc1_claim_lifecycle", "reopenReason")


def test_the_index_holds_exactly_the_pieces_with_their_labels() -> None:
    """Every piece is stored once, and what comes back carries the same labels."""
    pieces = split_docs(DOCS)
    store = build_index(FakeEmbeddings(), pieces)
    stored = store.similarity_search("token", k=len(pieces) + 10)
    assert len(stored) == len(pieces)
    assert sorted(
        (d.metadata["doc_id"], d.metadata["section"]) for d in stored
    ) == sorted((p.metadata["doc_id"], p.metadata["section"]) for p in pieces)


def test_building_the_index_with_no_pieces_loads_the_trainers_documents() -> None:
    """The default is the trainer's three documents, split the same way as split_docs does."""
    store = build_index(FakeEmbeddings())
    assert len(store.similarity_search("anything", k=100)) == len(split_docs(DOCS))


def test_a_search_finds_the_piece_that_answers_the_question() -> None:
    """With the fake embedder the wording still has to match: a sanity check of the whole path."""
    store = build_index(FakeEmbeddings())
    top = store.similarity_search(
        "how long does an access token last 3600 seconds", k=1
    )[0]
    assert top.metadata["doc_id"] == "doc3_auth_and_versioning"


def test_pieces_from_a_second_release_stay_labelled_separately() -> None:
    """A test-only second release keeps its own label, ready for the release filter."""
    other = DocExcerpt(
        doc_id="test_only_doc",
        title="A test document",
        product="Guidewire ClaimCenter",
        release="Kufri 2023.2",
        sections=[
            DocSection(
                heading="1. Only section", text="Something about the older release."
            )
        ],
    )
    trainer_pieces = len(split_docs(DOCS))
    pieces = split_docs([*DOCS, other])
    releases = [p.metadata["release"] for p in pieces]
    assert releases.count("Kufri 2024.1") == trainer_pieces
    assert releases.count("Kufri 2023.2") == 1
    store = build_index(FakeEmbeddings(), pieces)
    everything = store.similarity_search("older release", k=100)
    assert {d.metadata["release"] for d in everything} == {
        "Kufri 2024.1",
        "Kufri 2023.2",
    }


def test_a_document_with_no_text_gives_no_pieces() -> None:
    """Empty or blank sections are skipped, not indexed as empty pieces."""
    blank = DocExcerpt(
        doc_id="blank",
        title="Blank",
        product="Guidewire ClaimCenter",
        release="Kufri 2024.1",
        sections=[DocSection(heading="1. Empty", text="   \n\n  ")],
    )
    assert split_docs([blank]) == []
    assert split_docs([]) == []


def test_importing_the_assistant_does_not_load_pytorch() -> None:
    """The heavy embedding library is only loaded when the model is first requested."""
    code = (
        "import sys, assistant.rag, assistant.embeddings;"
        "print('torch' in sys.modules, 'sentence_transformers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


def test_the_real_model_is_created_lazily_with_the_courses_model_name(
    monkeypatch,
) -> None:
    """get_embeddings asks for all-MiniLM-L6-v2, and only once however often it is called."""
    created: list[str] = []

    class FakeModel:
        def __init__(self, model_name: str) -> None:
            created.append(model_name)

    monkeypatch.setattr("langchain_huggingface.HuggingFaceEmbeddings", FakeModel)
    embeddings_module.get_embeddings.cache_clear()
    try:
        first = embeddings_module.get_embeddings()
        second = embeddings_module.get_embeddings()
    finally:
        embeddings_module.get_embeddings.cache_clear()
    assert created == ["sentence-transformers/all-MiniLM-L6-v2"]
    assert first is second
    assert embeddings_module.MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"


def test_horizontal_rules_between_sections_are_not_indexed_as_content() -> None:
    """The trainer's --- lines are separators, not content, so no piece contains one."""
    for piece in split_docs(DOCS):
        assert "---" not in [line.strip() for line in piece.page_content.splitlines()]
    for piece in split_docs(DOCS):
        body = piece.page_content.split(chr(10) * 2, 1)[1].strip()
        assert len(body) > 3


def test_every_table_row_is_its_own_piece_and_carries_the_table_header() -> None:
    """A row is never separated from its column names, so 'activityType' is understood in context."""
    doc2 = next(doc for doc in DOCS if doc.doc_id == "doc2_activity_creation")
    fields = next(s for s in doc2.sections if s.heading == "2. Activity Fields")
    table = [line for line in fields.text.splitlines() if line.startswith("|")]
    header, separator, rows = table[0], table[1], table[2:]
    pieces = [
        p
        for p in split_docs(DOCS)
        if p.metadata["doc_id"] == doc2.doc_id
        and p.metadata["section"] == fields.heading
    ]
    table_pieces = [p for p in pieces if header in p.page_content]
    assert len(table_pieces) == len(rows) == 7
    for row in rows:
        holders = [p for p in table_pieces if row in p.page_content]
        assert len(holders) == 1
        assert (
            header in holders[0].page_content and separator in holders[0].page_content
        )
        assert (
            sum(1 for line in holders[0].page_content.splitlines() if line in rows) == 1
        )


def test_the_allowed_activity_types_are_in_one_self_contained_piece() -> None:
    """The piece that answers 'what values can activityType have?' holds the column names and all three types."""
    pieces = split_docs(DOCS)
    matches = [
        p
        for p in pieces
        if p.metadata["doc_id"] == "doc2_activity_creation"
        and p.metadata["section"] == "2. Activity Fields"
        and "| activityType " in p.page_content
        and "inspection, followup, document_request" in p.page_content
    ]
    assert len(matches) == 1
    assert "| Field " in matches[0].page_content
    assert "Case-sensitive" in matches[0].page_content
    # The error table in section 5 repeats the allowed values, so a second piece can also answer.
    assert any(
        p.metadata["section"] == "5. Error Reference"
        and "inspection, followup, document_request" in p.page_content
        for p in pieces
    )


def test_a_table_with_no_rows_or_no_separator_falls_back_to_plain_splitting() -> None:
    """Anything that is not a normal header-plus-rows table is treated as prose, so nothing is lost."""
    odd = DocExcerpt(
        doc_id="odd",
        title="Odd",
        product="Guidewire ClaimCenter",
        release="Kufri 2024.1",
        sections=[
            DocSection(
                heading="1. No separator", text="\n".join(["| a | b |", "| 1 | 2 |"])
            ),
            DocSection(
                heading="2. Header only", text="\n".join(["| a | b |", "| --- | --- |"])
            ),
        ],
    )
    pieces = split_docs([odd])
    assert [p.metadata["section"] for p in pieces] == [
        "1. No separator",
        "2. Header only",
    ]
    assert "| 1 | 2 |" in pieces[0].page_content
    assert "| --- | --- |" in pieces[1].page_content
