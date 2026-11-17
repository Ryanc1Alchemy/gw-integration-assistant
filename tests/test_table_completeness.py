"""Tests that a table question sees the whole table (the fix for known gap G-01).

Tables are cut into one piece per row. A search for "which fields are required?" used to return only
some rows, so the answer was incomplete. Now a table-row hit brings in the other rows of the same
table, and nothing else. No model is called; the fake embedder is deterministic.
"""

import pytest
from langchain_core.vectorstores import InMemoryVectorStore

import assistant.retrieval as retrieval_module
from assistant.rag import build_index, split_docs
from assistant.retrieval import (
    MAX_HITS,
    CrossReleaseError,
    LocalRetriever,
    retrieve,
)
from data_pack.loaders import DocExcerpt, DocSection, load_docs
from tests.fake_embeddings import FakeEmbeddings

PRODUCT = "Guidewire ClaimCenter"
CURRENT = "Kufri 2024.1"
OLDER = "Kufri 2023.2"
DOCS = load_docs()
FIELDS = ("doc2_activity_creation", "2. Activity Fields")

TABLE_A = (
    "| Name | Needed |\n|------|--------|\n"
    "| alpha | Yes |\n| bravo | Yes |\n| charlie | No |\n| delta | No |"
)
TABLE_B = "| Code | Meaning |\n|------|---------|\n| E1 | first |\n| E2 | second |"


def doc(release: str, text: str, doc_id: str = "test_doc") -> DocExcerpt:
    """A test-only document with one section."""
    return DocExcerpt(
        doc_id=doc_id,
        title="Test doc",
        product=PRODUCT,
        release=release,
        sections=[DocSection(heading="1. Tables", text=text)],
    )


MIXED = f"Some intro prose about the tables.\n\n{TABLE_A}\n\nProse between the tables.\n\n{TABLE_B}"


@pytest.fixture(scope="module")
def real_store() -> InMemoryVectorStore:
    """The trainer's documents only, as the real application has them."""
    return build_index(FakeEmbeddings())


@pytest.fixture(scope="module")
def mixed_store() -> InMemoryVectorStore:
    """Two tables and prose in one section, plus the same document in an older release."""
    pieces = split_docs([doc(CURRENT, MIXED), doc(OLDER, MIXED)])
    return build_index(FakeEmbeddings(), pieces)


def piece_text(store: InMemoryVectorStore, needle: str, release: str = CURRENT) -> str:
    """The text of the one stored piece that contains the needle, for the release."""
    found = [
        entry["text"]
        for entry in store.store.values()
        if needle in entry["text"] and entry["metadata"]["release"] == release
    ]
    assert len(found) == 1, (needle, len(found))
    return found[0]


def rows_of(result) -> list[str]:
    """The first cell of each table row in a result, in order, to see which rows came back."""
    return [
        hit.text.splitlines()[-1].split("|")[1].strip()
        for hit in result.hits
        if hit.text.splitlines()[-1].startswith("|")
    ]


# ---- the labels on the pieces -----------------------------------------------------------------


def test_the_piece_count_is_unchanged_by_the_new_labels() -> None:
    assert len(split_docs(DOCS)) == 64


def test_all_rows_of_one_table_share_a_block_and_prose_is_marked_as_text() -> None:
    pieces = split_docs(DOCS)
    fields = [
        p
        for p in pieces
        if (p.metadata["doc_id"], p.metadata["section"]) == FIELDS
        and p.metadata["block"] == "table"
    ]
    assert len(fields) == 7 and len({p.metadata["block_id"] for p in fields}) == 1
    assert all(
        p.metadata["block"] in ("table", "text")
        and isinstance(p.metadata["block_id"], int)
        for p in pieces
    )
    overview = [p for p in pieces if p.metadata["section"] == "1. Overview"]
    assert overview and all(p.metadata["block"] == "text" for p in overview)


def test_two_tables_in_one_section_get_different_blocks() -> None:
    pieces = split_docs([doc(CURRENT, MIXED)])
    tables = [p for p in pieces if p.metadata["block"] == "table"]
    assert len({p.metadata["block_id"] for p in tables}) == 2
    assert len(tables) == 6  # four rows plus two rows


# ---- the gap itself: G-01 ---------------------------------------------------------------------


def test_one_row_of_the_activity_fields_table_brings_back_every_required_field(
    real_store,
) -> None:
    """Golden G01: whichever row ranks first, the answer sees claimId, subject, activityType, dueDate."""
    row = piece_text(real_store, "| activityType |")
    result = retrieve(real_store, row, PRODUCT, CURRENT, k=1)
    rows = rows_of(result)
    assert len(result.hits) == 7
    for field in ("claimId", "subject", "activityType", "dueDate"):
        assert field in rows
    required = [
        hit.text for hit in result.hits if "| Yes " in hit.text.splitlines()[-1]
    ]
    assert len(required) == 4


# ---- how the rows are added -------------------------------------------------------------------


def test_the_ranked_hit_comes_first_then_the_other_rows_in_table_order(
    mixed_store,
) -> None:
    result = retrieve(
        mixed_store, piece_text(mixed_store, "| charlie |"), PRODUCT, CURRENT, k=1
    )
    assert rows_of(result) == ["charlie", "alpha", "bravo", "delta"]


def test_a_row_is_never_returned_twice_when_several_rows_are_hit(mixed_store) -> None:
    query = piece_text(mixed_store, "| alpha |")
    result = retrieve(mixed_store, query, PRODUCT, CURRENT, k=3)
    texts = [hit.text for hit in result.hits]
    assert len(texts) == len(set(texts))
    assert {"alpha", "bravo", "charlie", "delta"} <= set(rows_of(result))


def test_an_added_row_takes_the_score_of_the_hit_that_brought_it(mixed_store) -> None:
    result = retrieve(
        mixed_store, piece_text(mixed_store, "| bravo |"), PRODUCT, CURRENT, k=1
    )
    assert len({hit.score for hit in result.hits}) == 1


def test_only_the_touched_table_is_completed_not_the_other_table_in_the_section(
    mixed_store,
) -> None:
    result = retrieve(
        mixed_store, piece_text(mixed_store, "| alpha |"), PRODUCT, CURRENT, k=1
    )
    assert set(rows_of(result)) == {"alpha", "bravo", "charlie", "delta"}
    assert "E1" not in rows_of(result)


def test_a_prose_hit_is_not_expanded(mixed_store) -> None:
    result = retrieve(
        mixed_store, piece_text(mixed_store, "Prose between"), PRODUCT, CURRENT, k=1
    )
    assert len(result.hits) == 1 and not rows_of(result)


# ---- the safety rules -------------------------------------------------------------------------


def test_rows_are_added_only_from_the_selected_release(mixed_store) -> None:
    """The same table exists in an older release; none of its rows may come back."""
    result = retrieve(
        mixed_store, piece_text(mixed_store, "| alpha |"), PRODUCT, CURRENT, k=1
    )
    assert {hit.release for hit in result.hits} == {CURRENT}
    older = retrieve(
        mixed_store, piece_text(mixed_store, "| alpha |", OLDER), PRODUCT, OLDER, k=1
    )
    assert {hit.release for hit in older.hits} == {OLDER} and len(older.hits) == 4


def test_the_total_is_capped(mixed_store) -> None:
    result = retrieve(
        mixed_store,
        piece_text(mixed_store, "| alpha |"),
        PRODUCT,
        CURRENT,
        k=1,
        max_hits=2,
    )
    assert len(result.hits) == 2
    assert MAX_HITS == 20
    assert len(retrieve(mixed_store, "alpha", PRODUCT, CURRENT, k=4).hits) <= MAX_HITS


def test_a_big_table_cannot_flood_the_answer() -> None:
    rows = "\n".join(f"| row{n} | Yes |" for n in range(40))
    table = f"| Name | Needed |\n|------|--------|\n{rows}"
    store = build_index(FakeEmbeddings(), split_docs([doc(CURRENT, table)]))
    result = retrieve(store, piece_text(store, "| row7 |"), PRODUCT, CURRENT, k=1)
    assert len(result.hits) == MAX_HITS


def test_the_cross_release_guard_still_covers_the_added_rows(
    mixed_store, monkeypatch
) -> None:
    """If a bad completion ever added another release's row, the guard refuses the whole answer."""
    older_piece = next(
        piece
        for piece in mixed_store.similarity_search("alpha", k=20)
        if piece.metadata["release"] == OLDER
    )
    monkeypatch.setattr(
        retrieval_module,
        "_complete_tables",
        lambda store, results, max_hits: [*results, (older_piece, 0.1)],
    )
    with pytest.raises(CrossReleaseError):
        retrieve(
            mixed_store, piece_text(mixed_store, "| alpha |"), PRODUCT, CURRENT, k=1
        )


def test_the_local_retriever_gives_the_same_completed_result(real_store) -> None:
    row = piece_text(real_store, "| activityType |")
    result = LocalRetriever(real_store, k=1).retrieve(row, PRODUCT, CURRENT)
    assert len(result.hits) == 7


def test_the_longest_trainer_table_fits_under_the_cap_with_room_for_ranked_hits() -> (
    None
):
    """The Key Claim Fields table has 12 rows; with the ranked hits it must still be returned whole."""
    store = build_index(FakeEmbeddings())
    row = piece_text(store, "| notes             | string | Yes ")
    result = retrieve(store, row, PRODUCT, CURRENT, k=10)
    fields = [
        "claimId",
        "claimNumber",
        "status",
        "assignedUser",
        "lossDate",
        "lossType",
        "insuredName",
        "insuredPolicy",
        "totalIncurredLoss",
        "currency",
        "reopenReason",
        "notes",
    ]
    assert set(fields) <= set(rows_of(result))
    assert len(result.hits) <= MAX_HITS
