"""Set up, check and remove the project's OpenAI vector store (the main document search).

    uv run python -m assistant.openai_store sync     # create the store (or replace its files) and upload the docs
    uv run python -m assistant.openai_store status   # show the store's name, files and size
    uv run python -m assistant.openai_store delete   # remove the store and the files this script uploaded

The OpenAI project is shared with colleagues, so this script is deliberately narrow:

* It only ever acts on the one store whose ID it saved (in ``.env.vector-store``) or that is in
  ``OPENAI_VECTOR_STORE_ID``, or on the one it has just created. It never lists, changes or deletes any
  other vector store, and it never lists files.
* ``sync`` saves the ID of the store it made in ``.env.vector-store`` (a private file that Git ignores), so
  nobody has to copy an ID into ``.env``. The saved ID is used first, then ``OPENAI_VECTOR_STORE_ID``.
* If the store has expired or been deleted, ``sync`` makes a new one and saves its ID.
* Before it replaces files or deletes anything, it checks that the store has exactly the project's name
  and carries this script's marker. A wrong ID therefore cannot touch someone else's store.
* It deletes a file only if the file's ID was recorded by this script (in the store's metadata) AND the
  file's name starts with ``gwia_rc_``. Any other file is left alone.
* The API key is read from ``.env`` by the program, and is never printed or logged.

The trainer's documents are read with the existing loader and uploaded as one file per section, built in
memory: the files in ``data/docs/`` are never changed and no copies are saved. Each file is one whole
section, so a hit on a table returns the whole table.
"""

import argparse
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from data_pack.loaders import DocExcerpt, load_docs

ROOT = Path(__file__).resolve().parents[1]
# Where ``sync`` saves the ID of its store. It matches the ``.env.*`` rule in .gitignore, so it is never
# committed, and the secrets guard skips it like any other private .env file. Tests point this elsewhere.
STORE_ID_FILE = ROOT / ".env.vector-store"
SYNC_COMMAND = "uv run python -m assistant.openai_store sync"
STORE_NAME = "gw-integration-assistant (Kufri 2024.1 trainer docs) RC"
FILE_PREFIX = "gwia_rc_"
MARKER_KEY = "gwia_rc"  # in the store's metadata: this store was made by this script
FILE_KEY_PREFIX = "gwia_files_"  # the metadata keys that record the IDs of the files this script uploaded
IDS_PER_KEY = 12  # a metadata value holds at most 512 characters; a file ID is about 30
EXPIRES_AFTER = {"anchor": "last_active_at", "days": 30}
# Each section becomes one chunk (the sections are well under 4096 tokens), so a table is never cut up.
CHUNKING = {
    "type": "static",
    "static": {"max_chunk_size_tokens": 4096, "chunk_overlap_tokens": 0},
}
KEY_HELP = "Set OPENAI_API_KEY in .env (see .env.example)."


class StoreError(RuntimeError):
    """Something went wrong that the person running the script can fix. The message is plain English."""


class NotOurStoreError(StoreError):
    """The vector store ID does not belong to the store this script created."""


class StoreGoneError(StoreError):
    """The store no longer exists: it expired (30 days without use) or somebody deleted it."""


def read_saved_store_id(path: Path | None = None) -> str | None:
    """The store ID that ``sync`` saved, or None if there is no file or it holds anything but an ID."""
    try:
        text = (path or STORE_ID_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text if re.fullmatch(r"vs_[A-Za-z0-9_-]+", text) else None


def save_store_id(store_id: str, path: Path | None = None) -> None:
    """Remember the store's ID, so nobody has to copy it into .env."""
    (path or STORE_ID_FILE).write_text(store_id.strip() + "\n", encoding="utf-8")


def _files_path(path: Path | None = None) -> Path:
    """The private file next to the saved store ID that lists the uploaded files' IDs (also ignored by Git)."""
    base = path or STORE_ID_FILE
    return base.with_name(base.name + "-files")


def read_saved_file_ids(path: Path | None = None) -> list[str]:
    """The IDs of the files the last ``sync`` uploaded, kept so an expired store cannot orphan them.

    A store records these in its own metadata, but that vanishes when the store expires, so a copy is kept
    here. Anything in the file that is not shaped like a file ID is ignored.
    """
    try:
        text = _files_path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    ids = [line.strip() for line in text.splitlines()]
    return list(
        dict.fromkeys(i for i in ids if re.fullmatch(r"file-[A-Za-z0-9_-]+", i))
    )


def save_file_ids(file_ids: Sequence[str], path: Path | None = None) -> None:
    """Remember the uploaded files' IDs, one per line."""
    _files_path(path).write_text("".join(f"{i}\n" for i in file_ids), encoding="utf-8")


def resolve_store_id(
    environ: Mapping[str, str], path: Path | None = None
) -> str | None:
    """The store to use: the one ``sync`` saved, else ``OPENAI_VECTOR_STORE_ID``, else None.

    The saved one comes first, so after ``sync`` replaces an expired store, an old ID left in .env
    cannot send the app back to the dead one.
    """
    return (
        read_saved_store_id(path)
        or (environ.get("OPENAI_VECTOR_STORE_ID") or "").strip()
        or None
    )


@dataclass(frozen=True)
class SectionFile:
    """One file to upload: its name, its text, and the labels used to filter searches."""

    name: str
    content: bytes
    attributes: dict[str, str]


def slug(text: str) -> str:
    """Lower-case words joined by underscores: '3. Validation Rules' -> '3_validation_rules'."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def section_files(docs: Iterable[DocExcerpt]) -> list[SectionFile]:
    """One file per section of every document, built in memory, with the labels for filtering."""
    files = []
    for doc in docs:
        for section in doc.sections:
            name = f"{FILE_PREFIX}{doc.doc_id}__{slug(section.heading)}.md"
            text = f"{doc.title} - {section.heading}\n\n{section.text}\n"
            files.append(
                SectionFile(
                    name=name,
                    content=text.encode("utf-8"),
                    attributes={
                        "product": doc.product,
                        "release": doc.release,
                        "doc_id": doc.doc_id,
                        "section": section.heading,
                        "title": doc.title,
                    },
                )
            )
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise StoreError("Two sections would get the same file name.")
    return files


def encode_ids(ids: Sequence[str]) -> dict[str, str]:
    """The store metadata that marks it as ours and records the file IDs, spread over a few keys."""
    unique = list(dict.fromkeys(ids))
    metadata = {MARKER_KEY: "1"}
    for number, start in enumerate(range(0, len(unique), IDS_PER_KEY), 1):
        metadata[f"{FILE_KEY_PREFIX}{number}"] = ",".join(
            unique[start : start + IDS_PER_KEY]
        )
    if len(metadata) > 16:
        raise StoreError("Too many files to record in the store's metadata.")
    return metadata


def decode_ids(metadata: Mapping[str, str] | None) -> list[str]:
    """The file IDs recorded in a store's metadata, in order."""
    found: list[tuple[int, str]] = []
    for key, value in (metadata or {}).items():
        if key.startswith(FILE_KEY_PREFIX) and key[len(FILE_KEY_PREFIX) :].isdigit():
            found.append((int(key[len(FILE_KEY_PREFIX) :]), value))
    ids = [i for _, value in sorted(found) for i in value.split(",") if i]
    return list(dict.fromkeys(ids))


def _fetch_our_store(client: Any, store_id: str) -> Any:
    """Read the store with this ID, and refuse unless it is the one this script made."""
    try:
        store = client.vector_stores.retrieve(store_id)
    except Exception as error:  # noqa: BLE001 - the raw text is never shown
        if type(error).__name__ == "NotFoundError":
            raise StoreGoneError(
                "The vector store no longer exists (it expired or was deleted)."
            ) from error
        raise StoreError(
            "The vector store could not be read. Check the connection and the key, then try again."
        ) from error
    if store.name != STORE_NAME or (store.metadata or {}).get(MARKER_KEY) != "1":
        raise NotOurStoreError(
            "The vector store with this ID is not the one this script created, "
            "so nothing was changed."
        )
    if getattr(store, "status", None) == "expired":
        raise StoreGoneError("The vector store has expired.")
    return store


def _remove_our_file(
    client: Any, store_id: str, file_id: str, out: Callable[[str], None]
) -> bool:
    """Remove one file this script uploaded; True when it no longer needs to be recorded.

    A file is removed only if its name starts with the prefix. Any other file is left alone (and no
    longer recorded). Only "not found" counts as already removed: any other error is raised, so a
    network problem can never make the script forget a file it should still clean up.
    """
    try:
        info = client.files.retrieve(file_id)
    except Exception as error:
        if type(error).__name__ != "NotFoundError":
            raise
        out(f"  {file_id}: not found, so already removed.")
        return True
    if not str(info.filename).startswith(FILE_PREFIX):
        out(f"  {file_id}: left alone, because it is not a {FILE_PREFIX} file.")
        return True
    try:
        client.vector_stores.files.delete(file_id, vector_store_id=store_id)
    except Exception as error:
        if type(error).__name__ != "NotFoundError":  # already detached is fine
            raise
    client.files.delete(file_id)
    return True


def sync(
    client: Any,
    store_id: str | None,
    docs: Iterable[DocExcerpt],
    out: Callable[[str], None] = print,
    known_file_ids: Sequence[str] = (),
    on_files: Callable[[list[str]], None] | None = None,
) -> str:
    """Create the store (or reuse the one in ``store_id``) and replace its files with the current docs.

    ``known_file_ids`` are files an earlier run saved locally. If that run's store has since expired, its
    files are still in the OpenAI project, so they are removed now (each only if its name starts with the
    project's prefix). ``on_files`` is told which files are left at the end, so the caller can save them.
    """
    files = section_files(docs)
    store = None
    if store_id is not None:
        try:
            store = _fetch_our_store(client, store_id)
        except StoreGoneError:
            out(
                "The saved vector store has expired or was deleted, so a NEW one will be created."
            )
            store_id = None
    created = store_id is None
    if store_id is None:
        if store is None:
            out("No saved vector store was found, so a NEW one will be created.")
        store = client.vector_stores.create(
            name=STORE_NAME, expires_after=EXPIRES_AFTER, metadata=encode_ids([])
        )
        store_id, old_ids = store.id, []
    else:
        old_ids = decode_ids(store.metadata)
    # Files the store forgot (it expired) or never recorded are removed with the old ones.
    old_ids = list(dict.fromkeys([*old_ids, *known_file_ids]))
    uploaded: list[str] = []
    try:
        for item in files:
            file = client.files.create(
                file=(item.name, item.content, "text/markdown"), purpose="assistants"
            )
            uploaded.append(file.id)  # recorded at once, so a failure can remove it
            done = client.vector_stores.files.create_and_poll(
                file.id,
                vector_store_id=store_id,
                attributes=item.attributes,
                chunking_strategy=CHUNKING,
            )
            if done.status != "completed":
                raise StoreError(
                    f"{item.name} did not finish processing (status {done.status})."
                )
    except BaseException:
        out("The upload stopped, so the files uploaded in this run are being removed.")
        for file_id in uploaded:
            _remove_our_file(client, store_id, file_id, out)
        if created:
            client.vector_stores.delete(store_id)
            out("The new vector store was removed too.")
        raise
    # Record the old and new IDs together first, so a failure while removing the old files orphans nothing.
    client.vector_stores.update(store_id, metadata=encode_ids([*old_ids, *uploaded]))
    left: list[str] = []
    for old_id in old_ids:
        try:
            _remove_our_file(client, store_id, old_id, out)
        except Exception:  # noqa: BLE001 - it stays recorded, so the next sync tries again
            out(f"  {old_id}: could not be removed now, so it stays recorded.")
            left.append(old_id)
    client.vector_stores.update(store_id, metadata=encode_ids([*uploaded, *left]))
    if on_files is not None:
        on_files([*uploaded, *left])
    removed = len(old_ids) - len(
        left
    )  # includes any file left alone because it was not ours
    if created:
        out(f"Created the vector store and uploaded {len(uploaded)} files.")
        if old_ids:
            out(f"Removed {removed} leftover files from the earlier store.")
    else:
        out(
            f"Reused the vector store {store_id}: uploaded {len(uploaded)} files, removed {removed} old ones."
        )
    return store_id


def status(
    client: Any, store_id: str | None, out: Callable[[str], None] = print
) -> None:
    """Show the store's name, file count and size."""
    if not store_id:
        raise StoreError(f"No vector store is set up yet. Run: {SYNC_COMMAND}")
    store = _fetch_our_store(client, store_id)
    counts = getattr(store, "file_counts", None)
    out(f"Name:   {store.name}")
    out(f"ID:     {store_id}")
    out(f"Files:  {getattr(counts, 'total', '?')}")
    out(f"Size:   {getattr(store, 'usage_bytes', '?')} bytes")
    out(f"Status: {getattr(store, 'status', '?')}")


def delete(
    client: Any,
    store_id: str | None,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> None:
    """Remove the store and the files this script uploaded to it, after the ID is typed to confirm."""
    if not store_id:
        raise StoreError("No vector store is set up, so there is nothing to delete.")
    store = _fetch_our_store(client, store_id)
    typed = ask(
        f"This removes the vector store and the files this script uploaded to it.\n"
        f"Type the store ID ({store_id}) to confirm: "
    ).strip()
    if typed != store_id:
        raise StoreError("The ID you typed did not match, so nothing was deleted.")
    for file_id in decode_ids(store.metadata):
        _remove_our_file(client, store_id, file_id, out)
    client.vector_stores.delete(store_id)
    out("Deleted the vector store and the files this script uploaded.")


def make_client(environ: Mapping[str, str]) -> Any:
    """The official OpenAI client. The key is read from the settings and never printed."""
    key = environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise StoreError(KEY_HELP)
    from openai import OpenAI  # imported here so that importing this module stays fast

    return OpenAI(api_key=key)


def redact(text: str) -> str:
    """Hide anything shaped like an API key."""
    return re.sub(r"sk-[A-Za-z0-9_*.\-]{6,}", "sk-[hidden]", text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assistant.openai_store", description=__doc__.splitlines()[0]
    )
    parser.add_argument("command", choices=["sync", "status", "delete"])
    return parser


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[Mapping[str, str]], Any] = make_client,
    environ: Mapping[str, str] | None = None,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    docs: Sequence[DocExcerpt] | None = None,
    id_file: Path | None = None,
) -> int:
    """Run one command. The client, settings and prompt can be supplied, which is how tests avoid OpenAI.

    ``id_file`` is where the store's ID is saved; by default it is ``STORE_ID_FILE``.
    """
    args = build_parser().parse_args(argv)
    if environ is None:  # the real run: the program reads its own .env
        import os

        load_dotenv(ROOT / ".env")
        environ = os.environ
    store_id = resolve_store_id(environ, id_file)
    try:
        client = client_factory(environ)
        if args.command == "sync":
            new_id = sync(
                client,
                store_id,
                docs if docs is not None else load_docs(),
                out,
                known_file_ids=read_saved_file_ids(id_file),
                on_files=lambda ids: save_file_ids(ids, id_file),
            )
            save_store_id(new_id, id_file)
            out(
                "The store's ID is saved, so there is nothing to put in .env. Start the app."
            )
        elif args.command == "status":
            status(client, store_id, out)
        else:
            delete(client, store_id, ask, out)
            saved = read_saved_store_id(id_file)
            if saved is not None and saved == store_id:
                (id_file or STORE_ID_FILE).unlink(missing_ok=True)
                _files_path(id_file).unlink(missing_ok=True)
    except StoreError as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - only the class name and a redacted line are shown
        print(
            f"OpenAI could not complete the request ({type(error).__name__}): "
            f"{redact(str(error))[:200]}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
