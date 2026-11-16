"""Load the trainer's claims, example, glossary, docs and OpenAPI schema.

The trainer's files are never modified. These loaders only read them.
"""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
OPENAPI_PATH = ROOT / "contracts" / "claimcenter_openapi.json"

_DOC_HEADER = re.compile(
    r"\*\*Product:\*\*\s*(?P<product>.+?)\s*\|\s*\*\*Release:\*\*\s*(?P<release>.+?)\s*(?:\||$)"
)


class Claim(BaseModel):
    """One claim exactly as supplied in the trainer's claims.json."""

    model_config = ConfigDict(extra="forbid")

    claimId: str
    claimNumber: str
    status: Literal["Draft", "Open", "Closed", "Reopened"]
    assignedUser: str
    lossDate: date
    lossType: Literal["Auto", "Property", "Liability", "WorkersComp", "Marine"]
    insuredName: str
    insuredPolicy: str
    lossDescription: str
    totalIncurredLoss: float
    currency: str
    reopenReason: str | None = None
    notes: str | None = None
    createdAt: AwareDatetime
    updatedAt: AwareDatetime


class GlossaryTerm(BaseModel):
    """One row of the trainer's glossary table."""

    term: str
    definition: str


class DocSection(BaseModel):
    """One numbered section of a documentation file."""

    heading: str
    text: str


class DocExcerpt(BaseModel):
    """One documentation file with the metadata used for release-scoped retrieval."""

    doc_id: str
    title: str
    product: str
    release: str
    sections: list[DocSection]


class SupportedRelease(BaseModel):
    """One row of the supported-release table in the auth and versioning doc."""

    release: str
    status: str
    notes: str


def load_json(path: Path) -> Any:
    """Read a JSON file as UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_claims(path: Path = DATA_DIR / "claims.json") -> list[Claim]:
    """Load the trainer's fictional claims."""
    return [Claim.model_validate(item) for item in load_json(path)]


def load_activity_example(
    path: Path = DATA_DIR / "activity_example.json",
) -> dict[str, Any]:
    """Load the trainer's example activity request, untouched."""
    return load_json(path)


def load_openapi(path: Path = OPENAPI_PATH) -> dict[str, Any]:
    """Load the trainer's OpenAPI document."""
    return load_json(path)


def _table_rows(markdown: str) -> list[list[str]]:
    """Return the cells of every data row of the first Markdown table in the text."""
    rows: list[list[str]] = []
    in_table = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            if in_table:
                break
            continue
        in_table = True
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue
        rows.append(cells)
    return rows[1:]  # drop the header row


def load_glossary(path: Path = DATA_DIR / "glossary.md") -> list[GlossaryTerm]:
    """Load the trainer's glossary table."""
    text = path.read_text(encoding="utf-8")
    return [
        GlossaryTerm(term=cells[0], definition=cells[1]) for cells in _table_rows(text)
    ]


def parse_doc(path: Path) -> DocExcerpt:
    """Parse one documentation file: header metadata, title and numbered sections."""
    text = path.read_text(encoding="utf-8")
    header = _DOC_HEADER.search(text)
    if header is None:
        raise ValueError(f"{path.name}: no Product/Release header line found")
    title = next(
        (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
        path.stem,
    )
    sections: list[DocSection] = []
    heading: str | None = None
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if heading is not None:
                sections.append(
                    DocSection(heading=heading, text="\n".join(body).strip())
                )
            heading, body = line[3:].strip(), []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        sections.append(DocSection(heading=heading, text="\n".join(body).strip()))
    return DocExcerpt(
        doc_id=path.stem,
        title=title,
        product=header["product"],
        release=header["release"],
        sections=sections,
    )


def load_docs(directory: Path = DOCS_DIR) -> list[DocExcerpt]:
    """Load every documentation file in the directory, sorted by file name."""
    return [parse_doc(path) for path in sorted(directory.glob("*.md"))]


def load_supported_releases(directory: Path = DOCS_DIR) -> list[SupportedRelease]:
    """Read the supported-release table from the auth and versioning doc."""
    text = (directory / "doc3_auth_and_versioning.md").read_text(encoding="utf-8")
    section = text.split("Supported release values", 1)[1]
    return [
        SupportedRelease(release=cells[0], status=cells[1], notes=cells[2])
        for cells in _table_rows(section)
    ]


def _to_json_schema(node: Any) -> Any:
    """Rewrite OpenAPI 3.0 `nullable` into plain JSON Schema, without touching the source file."""
    if isinstance(node, list):
        return [_to_json_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    result = {
        key: _to_json_schema(value) for key, value in node.items() if key != "nullable"
    }
    if node.get("nullable") and isinstance(node.get("type"), str):
        result["type"] = [node["type"], "null"]
    return result


def component_schema(
    name: str, openapi: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return one named schema from the trainer's OpenAPI as a JSON Schema dictionary."""
    document = openapi if openapi is not None else load_openapi()
    return _to_json_schema(document["components"]["schemas"][name])
