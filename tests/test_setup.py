"""Smoke checks for the project environment."""

import sys


def test_python_version_is_312() -> None:
    """The project runs with the Python version pinned in .python-version."""
    assert sys.version_info[:2] == (3, 12)
