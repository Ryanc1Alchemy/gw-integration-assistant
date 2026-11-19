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
    read_saved_store_id,
    resolve_store_id,
    save_store_id,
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


def test_sync_no_longer_asks_anyone_to_copy_an_id_into_env() -> None:
    client = FakeOpenAI()
    store_id, lines = synced(client)
    text = "\n".join(lines)
    assert "Created the vector store and uploaded 18 files" in text
    assert "OPENAI_VECTOR_STORE_ID=" not in text and "Put this line" not in text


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
    with pytest.raises(StoreError, match="assistant.openai_store sync"):
        status(FakeOpenAI(), None, lambda _: None)


def test_delete_removes_the_store_and_only_the_files_the_script_uploaded() -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    uploaded = set(client.stores[store_id].files)
    delete(client, store_id, ask=lambda _: store_id, out=lambda _: None)
    assert store_id not in client.stores
    assert not (uploaded & set(client.file_names))


def test_delete_refuses_when_no_store_is_set_up() -> None:
    client = FakeOpenAI()
    with pytest.raises(StoreError, match="nothing to delete"):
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


def test_the_command_line_runs_sync_status_and_delete(tmp_path: Path) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {
        "OPENAI_API_KEY": KEY
    }  # no OPENAI_VECTOR_STORE_ID anywhere: the saved file is enough
    code, text = command(["sync"], client, env, id_file=id_file)
    assert code == 0 and "nothing to put in .env" in text
    store_id = read_saved_store_id(id_file)
    assert store_id in client.stores
    code, text = command(["status"], client, env, id_file=id_file)
    assert code == 0 and EXACT_NAME in text
    code, text = command(
        ["delete"], client, env, id_file=id_file, ask=lambda _: store_id
    )
    assert code == 0 and store_id not in client.stores
    assert not id_file.exists()  # nothing points at the deleted store any more


def test_a_missing_key_gives_a_plain_message_and_nothing_is_called(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out: list[str] = []
    code = store_script.main(["sync"], environ={}, out=out.append, docs=DOCS)
    err = capsys.readouterr().err
    assert code == 1 and "OPENAI_API_KEY" in err and out == []


def test_the_api_key_is_never_printed(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY}
    code, text = command(["sync"], client, env, id_file=id_file)
    outputs = [text, command(["status"], client, env, id_file=id_file)[1]]
    # an error that carries a key-shaped string is shown with it hidden
    leaky = "sk-" + "abcdefghij1234"
    client.vector_stores.retrieve = lambda _id: (_ for _ in ()).throw(
        RuntimeError(f"bad {leaky}")
    )  # type: ignore[method-assign]
    code, _ = command(["status"], client, env, id_file=id_file)
    seen = capsys.readouterr().err + "".join(outputs)
    assert KEY not in seen and leaky not in seen


def test_a_store_that_no_longer_exists_gives_a_plain_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, _ = command(
        ["status"],
        FakeOpenAI(),
        {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": "vs_missing"},
        id_file=tmp_path / "none",
    )
    err = capsys.readouterr().err
    assert code == 1 and "no longer exists" in err and "expired or was deleted" in err


def test_a_store_that_cannot_be_reached_gives_a_plain_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    client = FakeOpenAI()
    client.vector_stores.retrieve = lambda _id: (_ for _ in ()).throw(  # type: ignore[method-assign]
        ConnectionError("network down")
    )
    code, _ = command(
        ["status"],
        client,
        {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": "vs_any"},
        id_file=tmp_path / "none",
    )
    err = capsys.readouterr().err
    assert code == 1 and "could not be read" in err and "network down" not in err


# ---- the saved store ID (so nobody copies an ID into .env) ----------------------------------------


def test_the_saved_id_comes_first_then_the_setting_then_nothing(tmp_path: Path) -> None:
    saved = tmp_path / "saved-id"
    assert resolve_store_id({}, saved) is None
    assert resolve_store_id({"OPENAI_VECTOR_STORE_ID": " vs_env1 "}, saved) == "vs_env1"
    save_store_id("vs_saved1", saved)
    assert resolve_store_id({"OPENAI_VECTOR_STORE_ID": "vs_env1"}, saved) == "vs_saved1"
    assert resolve_store_id({}, saved) == "vs_saved1"


@pytest.mark.parametrize("text", ["", "   ", "not an id", "vs_ has space", "sk-secret"])
def test_a_saved_file_that_holds_anything_but_an_id_is_ignored(
    tmp_path: Path, text: str
) -> None:
    saved = tmp_path / "saved-id"
    saved.write_text(text, encoding="utf-8")
    assert read_saved_store_id(saved) is None
    assert resolve_store_id({"OPENAI_VECTOR_STORE_ID": "vs_env1"}, saved) == "vs_env1"


def test_tests_never_see_or_touch_the_real_saved_id_file() -> None:
    real = ROOT / ".env.vector-store"
    assert store_script.STORE_ID_FILE != real
    assert read_saved_store_id() is None  # a fresh clone: nothing saved


def test_the_saved_id_file_is_private_and_never_committed() -> None:
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env.*" in rules and ".env.vector-store".startswith(".env.")
    assert store_script.STORE_ID_FILE.name == ".env.vector-store"


def test_sync_from_the_command_line_saves_the_id_and_a_second_run_reuses_it(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY}
    command(["sync"], client, env, id_file=id_file)
    first = read_saved_store_id(id_file)
    command(["sync"], client, env, id_file=id_file)
    assert read_saved_store_id(id_file) == first and list(client.stores) == [first]


def test_an_id_that_is_only_in_the_settings_is_saved_after_a_sync(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": store_id}
    code, _ = command(["sync"], client, env, id_file=id_file)
    assert code == 0 and read_saved_store_id(id_file) == store_id
    assert list(client.stores) == [store_id]  # reused, no duplicate


@pytest.mark.parametrize("how", ["expired", "deleted"])
def test_sync_makes_a_new_store_when_the_old_one_expired_or_was_deleted(
    tmp_path: Path, how: str
) -> None:
    client = FakeOpenAI()
    old_id, _ = synced(client)
    id_file = tmp_path / "saved-id"
    save_store_id(old_id, id_file)
    if how == "expired":
        client.stores[old_id].status = "expired"  # type: ignore[attr-defined]
    else:
        del client.stores[old_id]
    code, text = command(["sync"], client, {"OPENAI_API_KEY": KEY}, id_file=id_file)
    new_id = read_saved_store_id(id_file)
    assert code == 0 and new_id != old_id and new_id in client.stores
    assert "expired or was deleted" in text and "NEW one" in text
    assert (
        "vector_stores.delete",
        old_id,
    ) not in client.calls  # the old one is never touched


def test_a_stale_id_left_in_env_cannot_send_the_app_back_to_the_dead_store(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": "vs_dead_long_ago"}
    code, _ = command(["sync"], client, env, id_file=id_file)
    new_id = read_saved_store_id(id_file)
    assert code == 0 and new_id in client.stores
    assert resolve_store_id(env, id_file) == new_id


def test_sync_does_not_make_a_second_store_just_because_the_network_failed(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    client = FakeOpenAI()
    old_id, _ = synced(client)
    client.vector_stores.retrieve = lambda _id: (_ for _ in ()).throw(  # type: ignore[method-assign]
        ConnectionError("network down")
    )
    id_file = tmp_path / "saved-id"
    save_store_id(old_id, id_file)
    code, _ = command(["sync"], client, {"OPENAI_API_KEY": KEY}, id_file=id_file)
    assert code == 1 and list(client.stores) == [old_id]
    assert (
        not client.called("vector_stores.create")
        or len(client.called("vector_stores.create")) == 1
    )


def test_delete_keeps_a_saved_id_that_points_at_a_different_store(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    store_id, _ = synced(client)
    id_file = tmp_path / "saved-id"
    save_store_id("vs_other_store", id_file)
    env = {"OPENAI_API_KEY": KEY, "OPENAI_VECTOR_STORE_ID": store_id}
    # the saved ID wins, so this asks about vs_other_store, which is not ours and is refused
    code, _ = command(["delete"], client, env, id_file=id_file, ask=lambda _: store_id)
    assert code == 1 and read_saved_store_id(id_file) == "vs_other_store"
    assert store_id in client.stores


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


# ---- files left behind when a store expires (G-41) --------------------------------------------


def test_sync_from_the_command_line_saves_the_uploaded_file_ids(tmp_path: Path) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    command(["sync"], client, {"OPENAI_API_KEY": KEY}, id_file=id_file)
    saved_store = read_saved_store_id(id_file)
    assert saved_store is not None
    assert set(store_script.read_saved_file_ids(id_file)) == set(
        client.stores[saved_store].files
    )
    assert len(store_script.read_saved_file_ids(id_file)) == 18


def test_the_saved_file_list_is_private_and_next_to_the_saved_id() -> None:
    assert store_script.STORE_ID_FILE.name == ".env.vector-store"
    assert store_script._files_path().name == ".env.vector-store-files"
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env.*" in rules  # so the list is ignored by Git like the saved ID


def test_a_saved_file_list_ignores_anything_that_is_not_a_file_id(
    tmp_path: Path,
) -> None:
    id_file = tmp_path / "saved-id"
    store_script._files_path(id_file).write_text(
        "file-abc123\n\nsk-secret\nnot a file\nfile-abc123\nfile-def_4-5\n",
        encoding="utf-8",
    )
    assert store_script.read_saved_file_ids(id_file) == ["file-abc123", "file-def_4-5"]
    assert store_script.read_saved_file_ids(tmp_path / "missing") == []


@pytest.mark.parametrize("how", ["expired", "deleted"])
def test_files_left_by_an_expired_store_are_removed_by_the_next_sync(
    tmp_path: Path, how: str
) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY}
    command(["sync"], client, env, id_file=id_file)
    old_store = read_saved_store_id(id_file)
    assert old_store is not None
    old_files = set(store_script.read_saved_file_ids(id_file))
    if how == "expired":
        client.stores[old_store].status = "expired"  # type: ignore[attr-defined]
    else:
        del client.stores[old_store]  # the store and its metadata are gone
    code, text = command(["sync"], client, env, id_file=id_file)
    new_store = read_saved_store_id(id_file)
    assert code == 0 and new_store != old_store and new_store is not None
    assert "Removed 18 leftover files" in text
    assert not old_files & set(client.file_names)  # no orphan stays in the project
    assert set(client.file_names) == set(client.stores[new_store].files)
    assert set(store_script.read_saved_file_ids(id_file)) == set(
        client.stores[new_store].files
    )
    assert ("vector_stores.delete", old_store) not in client.calls


def test_only_project_files_are_removed_and_a_colleagues_files_never_are(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    colleague_store = client.add_colleague_store()
    colleague_files = list(client.stores[colleague_store].files)
    before = client.snapshot_of(colleague_store)
    # a file that is not ours sneaks into the saved list: it is left alone because of its name
    client.file_names["file-foreign1"] = "colleague_report.pdf"
    client.file_text["file-foreign1"] = "theirs"
    id_file = tmp_path / "saved-id"
    store_script.save_file_ids(["file-foreign1", "file-gone-already"], id_file)
    code, _ = command(["sync"], client, {"OPENAI_API_KEY": KEY}, id_file=id_file)
    assert code == 0
    assert "file-foreign1" in client.file_names
    assert client.snapshot_of(colleague_store) == before
    assert all(f in client.file_names for f in colleague_files)
    assert colleague_store not in client.touched_stores()
    assert "file-foreign1" not in store_script.read_saved_file_ids(id_file)


def test_a_network_error_keeps_a_leftover_file_listed_for_the_next_sync() -> None:
    client = FakeOpenAI()
    first, _ = synced(client)
    leftover = next(iter(client.stores[first].files))
    del client.stores[first]  # the store is gone, the files are not
    real_retrieve = client.files.retrieve

    def retrieve(file_id: str) -> Any:
        if file_id == leftover:
            raise ConnectionError("the network dropped")
        return real_retrieve(file_id)

    client.files.retrieve = retrieve  # type: ignore[method-assign]
    kept: list[list[str]] = []
    lines: list[str] = []
    sync(
        client,
        first,
        DOCS,
        lines.append,
        known_file_ids=[leftover],
        on_files=kept.append,
    )
    assert leftover in client.file_names  # not deleted
    assert leftover in kept[-1]  # and still listed, so the next sync tries again


def test_delete_also_removes_the_saved_file_list(tmp_path: Path) -> None:
    client = FakeOpenAI()
    id_file = tmp_path / "saved-id"
    env = {"OPENAI_API_KEY": KEY}
    command(["sync"], client, env, id_file=id_file)
    store_id = read_saved_store_id(id_file)
    command(["delete"], client, env, id_file=id_file, ask=lambda _: store_id)
    assert not store_script._files_path(id_file).exists()
    assert not client.file_names  # nothing of ours is left in the project
