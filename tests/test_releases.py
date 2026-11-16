"""Tests for the release list and how a requested release is resolved."""

import pytest

from contracts.releases import (
    UnknownReleaseError,
    latest_release,
    release_names,
    resolve_release,
)


def test_releases_come_from_the_trainers_versioning_doc() -> None:
    """The three releases doc3 lists, newest first."""
    assert release_names() == ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"]


def test_the_latest_release_is_the_one_marked_current() -> None:
    """With no release requested, the server behaves as the current release."""
    assert latest_release() == "Kufri 2024.1"
    assert resolve_release(None) == "Kufri 2024.1"


@pytest.mark.parametrize("name", ["Kufri 2024.1", "Kufri 2023.2", "Kufri 2023.1"])
def test_each_supported_release_resolves_to_itself(name: str) -> None:
    """A listed release is accepted as it is."""
    assert resolve_release(name) == name


def test_surrounding_spaces_are_ignored() -> None:
    """A header value with stray spaces still resolves."""
    assert resolve_release("  Kufri 2023.2 ") == "Kufri 2023.2"


@pytest.mark.parametrize(
    "name", ["Kufri 2099.9", "kufri 2024.1", "2024.1", "", "Palisades 2026.03"]
)
def test_an_unknown_release_is_rejected_and_the_message_lists_the_supported_ones(
    name: str,
) -> None:
    """Names must match exactly, and the error says what is allowed."""
    with pytest.raises(UnknownReleaseError) as error:
        resolve_release(name)
    assert "Kufri 2024.1, Kufri 2023.2, Kufri 2023.1" in str(error.value)
