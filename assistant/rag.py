"""Turn the trainer's documents into labelled, searchable pieces and build the in-memory index.

Each numbered section of a document is cut into pieces that carry labels (product, release,
doc_id, title, section), so an answer can cite "doc2, section 2". The release label is what the
next branch uses to search only the release the user selected.

How a section is cut matters for search quality, and was tuned against the real embedding model:

* Prose is split by size (``CHUNK_SIZE`` characters, a little overlap), so no piece is longer than
  the model can read. ``all-MiniLM-L6-v2`` reads about 256 tokens and ignores the rest.
* A markdown table is split **by row, repeating the header row with each row**. Cut by size
  instead, the rows lose their column names and many rows blur into one vector. With the real
  model this moved the answer to "what values can activityType have?" from rank 7 to rank 2.
* Every table row is labelled with the table it came from (``block`` and ``block_id``), so a
  search can bring back the rest of the table. A question such as "which fields are required?"
  needs every row, not just the few that rank best.
* Horizontal rules (``---``) between sections are dropped, because they are not content.

The trainer's files are never changed; only these derived pieces are.
"""

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from data_pack.loaders import DocExcerpt, load_docs

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _is_table_line(line: str) -> bool:
    """Whether a line belongs to a markdown table."""
    return line.lstrip().startswith("|")


def _is_separator_row(line: str) -> bool:
    """Whether a line is a table's separator row, such as ``| --- | :--- |``."""
    stripped = line.strip()
    return stripped.startswith("|") and "-" in stripped and set(stripped) <= set("|-: ")


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    """Split section text into runs of prose lines and table lines, dropping ``---`` rules."""
    blocks: list[tuple[str, list[str]]] = []
    current: list[str] = []
    kind = ""
    for line in text.splitlines():
        if line.strip() == "---":
            continue
        line_kind = "table" if _is_table_line(line) else "text"
        if current and line_kind != kind:
            blocks.append((kind, current))
            current = []
        kind = line_kind
        current.append(line)
    if current:
        blocks.append((kind, current))
    return blocks


def _section_parts(
    text: str, splitter: RecursiveCharacterTextSplitter
) -> list[tuple[str, str, int]]:
    """The pieces of one section's text, each as (text, kind, block number).

    Prose is split by size and tables by row with the header. The kind is "table" or "text", and
    the block number says which run of lines in the section the piece came from, so all the rows of
    one table share it.
    """
    parts: list[tuple[str, str, int]] = []
    for number, (kind, lines) in enumerate(_blocks(text)):
        if kind == "table" and len(lines) >= 3 and _is_separator_row(lines[1]):
            header = lines[:2]
            parts.extend(
                ("\n".join([*header, row]), "table", number) for row in lines[2:]
            )
        else:
            body = "\n".join(lines).strip()
            if body:
                parts.extend(
                    (piece, "text", number) for piece in splitter.split_text(body)
                )
    return parts


def split_docs(
    docs: Sequence[DocExcerpt],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Cut documents into labelled pieces, in document and section order.

    Every piece starts with its document title and section heading, so it makes sense on its own,
    and carries the labels product, release, doc_id, title, section, chunk_index, chunk_count,
    block ("table" or "text") and block_id (the run of lines in the section it came from).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    pieces: list[Document] = []
    for doc in docs:
        for section in doc.sections:
            parts = _section_parts(section.text, splitter)
            for index, (part, block, block_id) in enumerate(parts):
                pieces.append(
                    Document(
                        page_content=f"{doc.title} - {section.heading}\n\n{part}",
                        metadata={
                            "product": doc.product,
                            "release": doc.release,
                            "doc_id": doc.doc_id,
                            "title": doc.title,
                            "section": section.heading,
                            "chunk_index": index,
                            "chunk_count": len(parts),
                            "block": block,
                            "block_id": block_id,
                        },
                    )
                )
    return pieces


def build_index(
    embeddings: Embeddings, pieces: list[Document] | None = None
) -> InMemoryVectorStore:
    """Embed the pieces and store them in an in-memory vector store.

    With no pieces given, the trainer's documents are loaded and split. The index lives only in
    memory, so it is rebuilt from the documents each time the application starts.
    """
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(split_docs(load_docs()) if pieces is None else pieces)
    return store
