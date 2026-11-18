"""Tests that Streamlit never stops to ask for an email address or sends usage statistics.

On a first start Streamlit asks for an email address and waits, which would freeze the demo. The project
config turns that off for both the one-command launcher and a plain ``streamlit run``.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".streamlit" / "config.toml"


def test_the_project_config_turns_off_the_email_prompt_and_usage_statistics() -> None:
    settings = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    assert settings["server"]["showEmailPrompt"] is False
    assert settings["browser"]["gatherUsageStats"] is False


def test_the_project_config_keeps_the_app_reachable_only_from_this_computer() -> None:
    settings = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    assert settings["server"]["address"] == "localhost"
    assert settings["server"]["enableXsrfProtection"] is True


def test_streamlit_really_picks_the_settings_up_when_started_from_the_project_folder() -> (
    None
):
    result = subprocess.run(
        [sys.executable, "-m", "streamlit", "config", "show"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    lines = [line.strip() for line in result.stdout.splitlines()]
    assert any(line.startswith("showEmailPrompt = false") for line in lines)
    assert any(line.startswith("gatherUsageStats = false") for line in lines)
    assert any(line.startswith('address = "localhost"') for line in lines)
    assert any(line.startswith("enableXsrfProtection = true") for line in lines)


def test_the_config_holds_no_secret_or_personal_detail() -> None:
    text = CONFIG.read_text(encoding="utf-8").lower()
    for forbidden in ("email =", "password", "secret", "key", "token", "@"):
        assert forbidden not in text.replace("showemailprompt", "")
