"""A guard: no API key may ever be saved in the project's files.

It scans every text file in the project, except ``.env`` itself (which is git-ignored and never read
here), for anything shaped like an OpenAI key. It reports file names only, never the matching text.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".toml",
    ".lock",
    ".txt",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".example",
}
# The shapes OpenAI keys take (sk-..., sk-proj-..., and so on), and a variable set to a real-looking value.
KEY_SHAPE = re.compile(r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}")
ASSIGNED_KEY = re.compile(r"OPENAI_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{16,}")


def project_files(root: Path):
    """Every text file under the root, skipping tool folders and the private .env files."""
    for path in root.rglob("*"):
        if not path.is_file() or SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if path.name.startswith(".env") and path.name != ".env.example":
            continue
        if path.suffix in TEXT_SUFFIXES or path.name in {
            ".env.example",
            ".gitignore",
            ".gitattributes",
        }:
            yield path


def find_secrets(root: Path) -> list[str]:
    """The project-relative paths of files that contain something shaped like an API key."""
    flagged = []
    for path in project_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if KEY_SHAPE.search(text) or ASSIGNED_KEY.search(text):
            flagged.append(path.relative_to(root).as_posix())
    return sorted(flagged)


def test_no_project_file_contains_an_api_key() -> None:
    """The real guard: nothing in the project looks like a saved API key."""
    assert find_secrets(ROOT) == []


def test_the_detector_flags_a_key_shaped_string_and_names_only_the_file(
    tmp_path: Path,
) -> None:
    """The guard is not vacuous: a planted key-shaped value is caught, and only the path is reported."""
    fake = (
        "sk-" + "a1B2" * 8
    )  # built at run time, so this test file never holds a key-shaped literal
    (tmp_path / "notes.md").write_text(f"my key is {fake}", encoding="utf-8")
    (tmp_path / "clean.md").write_text("nothing secret here", encoding="utf-8")
    assert find_secrets(tmp_path) == ["notes.md"]


@pytest.mark.parametrize("prefix", ["sk-proj-", "sk-svcacct-", "sk-admin-", "sk-"])
def test_every_known_key_shape_is_detected(tmp_path: Path, prefix: str) -> None:
    """Each of OpenAI's key prefixes is caught."""
    (tmp_path / "a.py").write_text(f'KEY = "{prefix}{"x9Z_-" * 8}"', encoding="utf-8")
    assert find_secrets(tmp_path) == ["a.py"]


def test_a_variable_assigned_a_real_looking_value_is_detected(tmp_path: Path) -> None:
    """Writing OPENAI_API_KEY=<a long value> into a file is caught even without an sk- prefix."""
    (tmp_path / "README.md").write_text("OPENAI_API_KEY=" + "q" * 30, encoding="utf-8")
    assert find_secrets(tmp_path) == ["README.md"]


def test_the_private_env_files_are_never_read(tmp_path: Path) -> None:
    """A .env file is skipped entirely, so the guard cannot see (or leak) its contents."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=" + "q" * 30, encoding="utf-8")
    (tmp_path / ".env.local").write_text("OPENAI_API_KEY=" + "q" * 30, encoding="utf-8")
    assert find_secrets(tmp_path) == []


def test_the_example_env_file_is_scanned_and_must_hold_names_only(
    tmp_path: Path,
) -> None:
    """.env.example is committed, so a value there would be caught."""
    (tmp_path / ".env.example").write_text(
        "OPENAI_API_KEY=" + "q" * 30, encoding="utf-8"
    )
    assert find_secrets(tmp_path) == [".env.example"]


# The only settings that may show a value in .env.example: a choice between fixed words, not a secret.
NON_SECRET_SETTINGS = {"RETRIEVAL_BACKEND": {"", "local", "openai"}}


def test_the_real_env_example_has_names_only() -> None:
    """The committed template lists the variables with no values at all."""
    lines = [
        line
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines
    for line in lines:
        name, _, value = line.partition("=")
        allowed = NON_SECRET_SETTINGS.get(name, {""})
        assert name.isupper() and value in allowed, (
            f"{name} must have no value in .env.example"
        )


def test_gitignore_keeps_the_private_env_file_out_of_git() -> None:
    """.env is listed in .gitignore, so it cannot be staged by accident."""
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in rules
    assert "!.env.example" in rules
