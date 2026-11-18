"""The golden-set runner: runs every golden case against the real app and prints a pass/fail table.

    uv run python -m evaluation.run            # all cases, with the real model
    uv run python -m evaluation.run --no-ai    # only the cases that need no model (free)
    uv run python -m evaluation.run --case G07 # one case

The package is called ``evaluation`` and not ``eval`` because ``eval`` is a Python built-in name.
"""
