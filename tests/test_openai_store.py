"""Tests for the OpenAI vector store setup script, using a fake OpenAI client only.

Nothing here calls OpenAI or reads an API key. The most important tests are about the shared project:
a colleague's store and files must never be listed, changed or deleted, whatever the script does.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from assistant import openai_store as store_script
from assistant.openai_store import (
    CHUNKING,
    EXPIRES_AFTER,
    STORE_NAME,
    NotOurStoreError,
    StoreError,
    decode_ids,
    delete,
    encode_ids,
    section_files,
    slug,
    status,
    sync,
)
from data_pack.loaders import DOCS_DIR, load_docs
from tests.fake_openai import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_docs()
EXACT_NAME = "gw-integration-assistant (Kufri 2024.1 trainer docs) RC"


def synced(client: FakeOpenAI, store_id: str | None = None) -> tuple[str, list[str]]:
    lines: list[str] = []
    new_id = sync(client, store_id, DOCS, lines.append)
    return new_id, lines


# ---- the files that are uploaded --------------------------------------------------------------


def test_the_store_name_is_exactly_the_agreed_one() -> None:
    assert STORE_NAME == EXACT_NAME


def test_there_is_one_file_per_section_of_every_trainer_document() -> None:
    files = section_files(DOCS)
    assert len(files) == sum(len(d.sections) for d in DOCS) == 18
    assert len({f.name for f in files}) == 18


def test_every_file_name_starts_with_the_prefix_and_names_the_doc_and_section() -> None:
    names = [f.name for f in section_files(DOCS)]
    assert all(n.startswith("gwia_rc_") and n.endswith(".md") for n in names)
    assert "gwia_rc_doc2_activity_creation__3_validation_rules.md" in names


def test_slug_makes_a_safe_lower_case_name() -> None:
    assert slug("3. Validation Rules") == "3_validation_rules"
    assert (
        slug("6. PATCH Request Example - Draft to Open")
        == "6_patch_request_example_draft_to_open"
    )


def test_each_file_carries_the_labels_used_to_filter_searches() -> None:
    by_name = {f.name: f for f in section_files(DOCS)}
    doc = next(d for d in DOCS if d.doc_id == "doc2_activity_creation")
    section = next(s for s in doc.sections if s.heading == "3. Validation Rules")
    item = by_name["gwia_rc_doc2_activity_creation__3_validation_rules.md"]
    assert item.attributes == {
        "product": "Guidewire ClaimCenter",
        "release": "Kufri 2024.1",
        "doc_id": "doc2_activity_creation",
        "section": "3. Validation Rules",
        "title": doc.title,
    }
    text = item.content.decode("utf-8")
    assert text.startswith(f"{doc.title} - 3. Validation Rules\n\n")
    assert section.text in text


# ---- creating the store ----------------------------------------------------------------------


def test_sync_creates_the_store_with_the_exact_name_expiry_and_marker() -> None:
    client = FakeOpenAI()
    store_id, lines = synced(client)
    (create,) = client.called("vector_stores.create")
    assert create[2] == EXACT_NAME
    assert create[3] == EXPIRES_AFTER == {"anchor": "last_active_at", "days": 30}
    assert client.stores[store_id].metadata["gwia_rc"] == "1"


def test_sync_uploads_every_file_with_the_prefix_attributes_and_one_chunk_per_section() -> (
    None
):
    client = FakeOpenAI()
    store_id, _ = synced(client)
    created = client.called("files.create")
    assert len(created) == 18 and all(c[2].startswith("gwia_rc_") for c in created)
    assert all(c[3] == "assistants" for c in created)
    attached = client.called("vector_stores.files.create_and_poll")
    assert len(attached) == 18
    for call in attached:
        assert set(call[3]) == {"product", "release", "doc_id", "section", "title"}
        assert (
            call[4] == CHUNKING
        )  # one whole section per chunk, so a table is never cut up
    assert len(client.stores[store_id].files) == 18


def test_sync_records_the_ids_of_the_files_it_uploaded() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    recorded = decode_ids(client.stores[store_id].metadata)
    assert set(recorded) == set(client.stores[store_id].files) and len(recorded) == 18


def test_sync_prints_the_new_id_and_where_to_put_it() -> None:
    client = FakeOpenAI()
    store_id, lines = synced(client)
    text = "\n".join(lines)
    assert f"OPENAI_VECTOR_STORE_ID={store_id}" in text
    assert "RETRIEVAL_BACKEND=openai" in text


def test_the_trainers_files_are_never_changed_or_copied() -> None:
    before = {p.name: p.read_bytes() for p in DOCS_DIR.iterdir()}
    synced(FakeOpenAI())
    after = {p.name: p.read_bytes() for p in DOCS_DIR.iterdir()}
    assert before == after


# ---- syncing again ---------------------------------------------------------------------------


def test_a_second_sync_reuses_the_store_and_leaves_no_duplicates() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    first_files = set(client.stores[store_id].files)
    again, lines = synced(client, store_id)
    assert again == store_id and len(client.called("vector_stores.create")) == 1
    now = set(client.stores[store_id].files)
    assert len(now) == 18 and not (now & first_files)  # replaced, not added to
    assert set(decode_ids(client.stores[store_id].metadata)) == now
    assert not (
        first_files & set(client.file_names)
    )  # the old file objects were removed too
    assert "Reused the vector store" in "\n".join(lines)
    assert "OPENAI_VECTOR_STORE_ID=" not in "\n".join(lines)


def test_a_failed_upload_removes_what_this_run_uploaded_and_the_store_it_created() -> (
    None
):
    client = FakeOpenAI()
    client.fail_processing_after = 5
    with pytest.raises(StoreError):
        synced(client)
    assert client.stores == {} and client.file_names == {}


def test_a_failed_resync_keeps_the_old_files_and_removes_only_the_new_upload() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    old_files = set(client.stores[store_id].files)
    old_metadata = dict(client.stores[store_id].metadata)
    client.fail_processing_after = 20  # two more files fit, then processing fails
    with pytest.raises(StoreError):
        synced(client, store_id)
    assert set(client.stores[store_id].files) == old_files
    assert client.stores[store_id].metadata == old_metadata
    assert set(client.file_names) == old_files


# ---- the shared project: other people's stores and files are never touched ---------------------


def test_a_colleagues_store_and_files_are_never_changed_by_sync_or_delete() -> None:
    client = FakeOpenAI()
    colleague = client.add_colleague_store()
    before = client.snapshot_of(colleague)
    store_id, _ = synced(client)
    synced(client, store_id)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert client.snapshot_of(colleague) == before
    assert client.touched_stores() == {store_id}
    colleague_files = set(client.stores[colleague].files)
    deleted = {c[1] for c in client.called("files.delete")}
    assert not (deleted & colleague_files)


def test_no_list_call_is_ever_made() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    synced(client, store_id)
    status(client, store_id, lambda _: None)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert not any("list" in c[0] for c in client.calls)


def test_a_file_in_our_store_that_this_script_did_not_upload_is_left_alone() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    client.counter += 1
    other = f"file-other{client.counter}"
    client.file_names[other] = "teammate_notes.md"
    client.file_text[other] = "not ours"
    client.stores[store_id].files[other] = {}
    client.stores[store_id].contents[other] = "not ours"
    synced(client, store_id)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert other in client.file_names  # never deleted, even though it sat in our store
    assert other not in {c[1] for c in client.called("files.delete")}


def test_a_recorded_id_whose_file_name_has_another_prefix_is_not_deleted() -> None:
    client = FakeOpenAI()
    colleague = client.add_colleague_store()
    foreign_id = [
        f
        for f in client.stores[colleague].files
        if client.file_names[f] == "colleague_1.md"
    ][0]
    store_id, _ = synced(client)
    meta = client.stores[store_id].metadata
    client.stores[store_id].metadata = encode_ids([*decode_ids(meta), foreign_id])
    synced(client, store_id)
    assert foreign_id in client.file_names
    assert foreign_id not in {c[1] for c in client.called("files.delete")}


def test_a_file_with_our_prefix_that_was_never_recorded_is_not_deleted() -> None:
    client = FakeOpenAI()
    colleague = client.add_colleague_store()
    lookalike = [
        f
        for f in client.stores[colleague].files
        if client.file_names[f].startswith("gwia_rc_")
    ][0]
    store_id, _ = synced(client)
    synced(client, store_id)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert lookalike in client.file_names


def test_the_script_refuses_to_touch_a_store_that_is_not_the_one_it_created() -> None:
    client = FakeOpenAI()
    colleague = client.add_colleague_store()
    before = client.snapshot_of(colleague)
    for action in (
        lambda: sync(client, colleague, DOCS, lambda _: None),
        lambda: delete(client, colleague, ask=lambda _: colleague, out=lambda _: None),
        lambda: status(client, colleague, lambda _: None),
    ):
        with pytest.raises(NotOurStoreError):
            action()
    assert client.snapshot_of(colleague) == before
    assert not client.called("files.create") and not client.called(
        "vector_stores.delete"
    )


def test_a_store_with_our_name_but_no_marker_is_also_refused() -> None:
    client = FakeOpenAI()
    impostor = client.add_colleague_store(name=STORE_NAME)
    with pytest.raises(NotOurStoreError):
        sync(client, impostor, DOCS, lambda _: None)
    assert not client.called("files.create")


# ---- status and delete -----------------------------------------------------------------------


def test_status_shows_the_name_file_count_and_size() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    lines: list[str] = []
    status(client, store_id, lines.append)
    text = "\n".join(lines)
    assert EXACT_NAME in text and "Files:  18" in text and "bytes" in text


def test_status_without_an_id_says_so() -> None:
    with pytest.raises(StoreError, match="OPENAI_VECTOR_STORE_ID"):
        status(FakeOpenAI(), None, lambda _: None)


def test_delete_removes_the_store_and_only_the_files_the_script_uploaded() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    uploaded = set(client.stores[store_id].files)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert store_id not in client.stores
    assert not (uploaded & set(client.file_names))


def test_delete_refuses_without_the_store_id_in_the_settings() -> None:
    client = FakeOpenAI()
    with pytest.raises(StoreError, match="OPENAI_VECTOR_STORE_ID"):
        delete(client, None, ask=lambda _: "anything", out=lambda _: None)
    assert client.calls == []


@pytest.mark.parametrize("typed", ["", "yes", "vs_wrong", "VS_FAKE1", "vs_fake1 extra"])
def test_delete_refuses_unless_the_exact_store_id_is_typed(typed: str) -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    with pytest.raises(StoreError, match="did not match"):
        delete(client, store_id, ask=lambda _: typed, out=lambda _: None)
    assert store_id in client.stores and len(client.stores[store_id].files) == 18
    assert not client.called("files.delete") and not client.called(
        "vector_stores.delete"
    )


def test_delete_asks_with_the_store_id_in_the_prompt() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    prompts: list[str] = []
    delete(
        client,
        store_id,
        ask=lambda p: (prompts.append(p), store_id)[1],
        out=lambda _: None,
    )
    assert store_id in prompts[0]


# ---- recording the file IDs -------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 11, 12, 13, 18, 100])
def test_recorded_ids_survive_a_round_trip_within_the_metadata_limits(
    count: int,
) -> None:
    ids = [f"file-{'x' * 24}{n:02d}" for n in range(count)]
    metadata = encode_ids(ids)
    assert decode_ids(metadata) == ids
    assert len(metadata) <= 16 and all(len(v) <= 512 for v in metadata.values())
    assert metadata["gwia_rc"] == "1"


def test_too_many_files_to_record_is_refused() -> None:
    with pytest.raises(StoreError):
        encode_ids([f"file-{n:06d}" for n in range(12 * 15 + 1)])


# ---- the command line ------------------------------------------------------------------------

KEY = "fake-api-key-for-tests-123456"


def command(
    argv: list[str], client: FakeOpenAI, environ: dict[str, str], **kwargs: Any
):
    out: list[str] = []
    code = store_script.main(
        argv,
        client_factory=lambda env: client,
        environ=environ,
        out=out.append,
        docs=DOCS,
        **kwargs,
    )
    return code, "\n".join(out)


def test_the_command_line_runs_sync_status_and_delete() -> None:
    client = FakeOpenAI()
    code, text = command(["sync"], client, {"OPENAI_API_KEY": KEY})
    assert code == 0
    store_id = next(
        line.split("=", 1)[1]
        for line in text.splitlines()
        if line.startswith("OPENAI_VECTOR_STORE_ID=")
    )
    env = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": store_id}
    code, text = command(["status"], client, env)
    assert code == 0 and EXACT_NAME in text
    code, text = command(["delete"], client, env, ask=lambda _: store_id)
    assert code == 0 and store_id not in client.stores


def test_a_missing_key_gives_a_plain_message_and_nothing_is_called(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out: list[str] = []
    code = store_script.main(["sync"], environ={}, out=out.append, docs=DOCS)
    err = capsys.readouterr().err
    assert code == 1 and "OPENAI_API_KEY" in err and out == []


def test_the_api_key_is_never_printed(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeOpenAI()
    code, text = command(["sync"], client, {"OPENAI_API_KEY": KEY})
    store_id = next(
        line.split("=", 1)[1]
        for line in text.splitlines()
        if line.startswith("OPENAI_VECTOR_STORE_ID=")
    )
    env = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": store_id}
    outputs = [text, command(["status"], client, env)[1]]
    # an error that carries a key-shaped string is shown with it hidden
    leaky = "sk-" + "abcdefghij1234"
    client.vector_stores.retrieve = lambda _id: (_ for _ in ()).throw(
        RuntimeError(f"bad {leaky}")
    )  # type: ignore[method-assign]
    code, _ = command(["status"], client, env)
    seen = capsys.readouterr().err + "".join(outputs)
    assert KEY not in seen and leaky not in seen


def test_a_store_id_that_cannot_be_read_gives_a_plain_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = command(
        ["status"],
        FakeOpenAI(),
        {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": "vs_missing"},
    )
    assert code == 1 and "could not be read" in capsys.readouterr().err


def test_importing_the_script_does_not_load_the_openai_library() -> None:
    code = "import sys, assistant.openai_store; sys.exit(1 if 'openai' in sys.modules else 0)"
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


def test_a_network_error_while_removing_an_old_file_never_makes_the_script_forget_it() -> (
    None
):
    client = FakeOpenAI()
    store_id, _ = synced(client)
    old = list(client.stores[store_id].files)
    flaky = old[0]
    real_retrieve = client.files.retrieve

    def retrieve(file_id: str) -> Any:
        if file_id == flaky:
            raise ConnectionError(
                "the network dropped"
            )  # not "not found": must not count as removed
        return real_retrieve(file_id)

    client.files.retrieve = retrieve  # type: ignore[method-assign]
    _, lines = synced(client, store_id)
    assert flaky in decode_ids(
        client.stores[store_id].metadata
    )  # still recorded for the next sync
    assert flaky in client.file_names  # and not deleted
    assert any("stays recorded" in line for line in lines)
    assert not any(
        f in client.file_names for f in old[1:]
    )  # the others were replaced as normal
