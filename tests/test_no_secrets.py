"""A guard: no API key may ever be saved in the project's files.

It scans every text file in the project, except ``.env`` itself (which is git-ignored and never read
here), for anything shaped like an OpenAI key or a LangSmith key. It reports file names only, never the
matching text.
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
# The shapes OpenAI keys take (sk-..., sk-proj-..., and so on), the shapes LangSmith keys take
# (lsv2_pt_... personal tokens and lsv2_sk_... service keys), and a variable set to a real-looking value.
KEY_SHAPE = re.compile(
    r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}|lsv2_(?:pt|sk)_[A-Za-z0-9_]{16,}"
)
ASSIGNED_KEY = re.compile(
    r"(?:OPENAI_API_KEY|LANGSMITH_API_KEY|LANGCHAIN_API_KEY)[ \t]*=[ \t]*['\"]?[A-Za-z0-9_-]{16,}"
)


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


# The only settings that may show a value in .env.example: a name or a web address, not a secret.
NON_SECRET_SETTINGS = {
    "LANGSMITH_TRACING": {"", "true", "false"},
    "LANGSMITH_PROJECT": {"", "gw-integration-assistant"},
    "LANGSMITH_ENDPOINT": {
        "",
        "https://eu.api.smith.langchain.com",
        "https://api.smith.langchain.com",
    },
}


def example_settings() -> list[tuple[str, str, bool]]:
    """Every setting in .env.example as (name, value, commented out)."""
    found = []
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        commented = text.startswith("#")
        match = re.match(r"^#?\s?([A-Z][A-Z0-9_]*)=(.*)$", text)
        if match:
            found.append((match[1], match[2], commented))
    return found


def test_the_real_env_example_has_names_only() -> None:
    """The committed template lists the variables with no secret values at all."""
    settings = example_settings()
    assert settings
    for name, value, _ in settings:
        allowed = NON_SECRET_SETTINGS.get(name, {""})
        assert value in allowed, f"{name} must have no value in .env.example"


def test_the_four_langsmith_settings_are_documented_in_the_example() -> None:
    names = {name for name, _, _ in example_settings()}
    assert {
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
    } <= names


def test_tracing_is_off_by_default_so_copying_the_example_sends_nothing() -> None:
    """Every LangSmith line in the template is commented out, and the key has no value."""
    langsmith = [s for s in example_settings() if s[0].startswith("LANGSMITH_")]
    assert langsmith and all(commented for _, _, commented in langsmith)
    assert all(
        value == "" for name, value, _ in langsmith if name == "LANGSMITH_API_KEY"
    )


@pytest.mark.parametrize("kind", ["pt", "sk"])
def test_a_langsmith_key_is_detected(tmp_path: Path, kind: str) -> None:
    """Personal tokens (lsv2_pt_) and service keys (lsv2_sk_) are caught, and only the path is reported."""
    fake = (
        "lsv2_" + kind + "_" + "a1B2c3D4" * 5
    )  # built at run time: no key-shaped literal in this file
    (tmp_path / "notes.md").write_text(f"tracing key {fake}", encoding="utf-8")
    (tmp_path / "clean.md").write_text("lsv2_pt_ is only a prefix", encoding="utf-8")
    assert find_secrets(tmp_path) == ["notes.md"]


@pytest.mark.parametrize("name", ["LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"])
def test_a_langsmith_variable_assigned_a_real_looking_value_is_detected(
    tmp_path: Path, name: str
) -> None:
    (tmp_path / "README.md").write_text(f"{name}=" + "q" * 30, encoding="utf-8")
    assert find_secrets(tmp_path) == ["README.md"]


def test_an_empty_key_followed_by_a_long_setting_name_on_the_next_line_is_not_flagged(
    tmp_path: Path,
) -> None:
    """The check only looks along the same line, so the next line's name is never mistaken for a value."""
    (tmp_path / ".env.example").write_text(
        "OPENAI_API_KEY=\nMOCK_CLIENT_SECRET=\nLANGSMITH_API_KEY=\nLANGSMITH_PROJECT=\n",
        encoding="utf-8",
    )
    assert find_secrets(tmp_path) == []


def test_an_empty_langsmith_setting_in_the_example_is_not_flagged(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env.example").write_text(
        "# LANGSMITH_API_KEY=\nLANGSMITH_PROJECT=gw-integration-assistant\n",
        encoding="utf-8",
    )
    assert find_secrets(tmp_path) == []


def test_gitignore_keeps_the_private_env_file_out_of_git() -> None:
    """.env is listed in .gitignore, so it cannot be staged by accident."""
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in rules
    assert "!.env.example" in rules
