"""Checks on README.md: it exists, says what it must, and holds nothing private or out of date.

These tests read the README as text. They never call OpenAI and never read ``.env``.
"""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
A1_SENTENCE = (
    "The schemas are simplified training contracts, not production Guidewire contracts."
)


@pytest.fixture(scope="module")
def text() -> str:
    return README.read_text(encoding="utf-8")


def test_the_readme_exists_and_is_not_empty() -> None:
    assert README.is_file() and README.read_text(encoding="utf-8").strip()


def test_it_contains_the_exact_a1_sentence(text: str) -> None:
    assert A1_SENTENCE in text


def test_it_says_the_data_is_fictional_training_data(text: str) -> None:
    assert "fictional training data supplied for the course" in text


# ---- nothing private --------------------------------------------------------------------------


def test_it_has_no_api_key_shaped_text(text: str) -> None:
    assert not re.search(r"\bsk-[A-Za-z0-9_\-]{6,}", text)


def test_it_has_no_vector_store_or_file_ids(text: str) -> None:
    assert not re.search(r"\bvs_[A-Za-z0-9_\-]+", text)
    assert not re.search(r"\bfile-[A-Za-z0-9_\-]{6,}", text)


def test_it_has_no_email_addresses(text: str) -> None:
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)


def test_it_has_no_personal_paths_or_company_names(text: str) -> None:
    for forbidden in ("OneDrive", "C:\\Users", "C:/Users", "/Users/", "/home/"):
        assert forbidden not in text, forbidden


def test_it_links_to_no_github_repositories(text: str) -> None:
    """AGENTS.md: no reference repositories are mentioned or linked."""
    assert "github.com" not in text.lower()


# ---- nothing out of date ----------------------------------------------------------------------


def test_it_does_not_mention_the_removed_local_search(text: str) -> None:
    lowered = text.lower()
    for stale in ("retrieval_backend", "local search", "sentence-transformers"):
        assert stale not in lowered, stale


def test_every_command_names_a_module_that_exists(text: str) -> None:
    modules = re.findall(r"uv run python -m ([\w.]+)", text)
    assert modules  # the README does give commands
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module


def test_the_variables_explained_are_exactly_the_ones_in_the_example_env_file(
    text: str,
) -> None:
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    # optional settings are listed as commented-out lines ("# NAME="), which count as documented names
    in_example = set(re.findall(r"^#?\s?([A-Z][A-Z0-9_]*)=", example, flags=re.M))
    explained = set(re.findall(r"^\s*\| `([A-Z][A-Z0-9_]*)` \|", text, flags=re.M))
    assert in_example and explained == in_example


def test_it_gives_the_approval_secret_minimum_that_the_code_enforces(text: str) -> None:
    from mcp_server.approval import MIN_SECRET_LENGTH

    assert f"At least {MIN_SECRET_LENGTH} characters" in text


def test_it_names_the_python_version_the_project_requires(text: str) -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12,<3.13"' in pyproject
    assert "Python 3.12" in text


def test_it_lists_every_top_level_code_folder(text: str) -> None:
    folders = [
        "assistant",
        "contracts",
        "data",
        "data_pack",
        "evaluation",
        "mcp_server",
        "mock_api",
        "tests",
        "ui",
    ]
    for folder in folders:
        assert (ROOT / folder).is_dir(), folder
        assert f"`{folder}/`" in text, folder


def test_the_releases_table_matches_the_release_rules(text: str) -> None:
    """The fields a release lacks are read from the rules the app uses, so the README cannot drift."""
    from contracts.releases import FIELD_FEATURES, field_available

    lacks: dict[str, list[str]] = {}
    for release in ("Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"):
        lacks[release] = sorted(
            f"{record}.{field}"
            for record, fields in FIELD_FEATURES.items()
            for field in fields
            if not field_available(record, field, release)
        )
    assert lacks["Kufri 2024.1"] == []
    assert lacks["Kufri 2023.2"] == ["Claim.reopenReason"]
    assert "ActivityCreate.priority" in lacks["Kufri 2023.1"]
    assert {"Claim.totalIncurredLoss", "Claim.reopenReason"} <= set(
        lacks["Kufri 2023.1"]
    )
    assert "Reopen reason" in text and "Total incurred loss" in text
