"""Tests for the release list and how a requested release is resolved."""

import pytest

from contracts.releases import (
    UnknownReleaseError,
    latest_release,
    release_names,
    resolve_release,
    supports,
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


@pytest.mark.parametrize(
    ("release", "feature", "expected"),
    [
        ("Kufri 2024.1", "priority", True),
        ("Kufri 2023.2", "priority", True),
        ("Kufri 2023.1", "priority", False),
        ("Kufri 2023.1", "document_request", True),
        ("Kufri 2024.1", "reopenReason", True),
        ("Kufri 2023.2", "reopenReason", False),
        ("Kufri 2023.1", "reopenReason", False),
        ("Kufri 2024.1", "totalIncurredLoss", True),
        ("Kufri 2023.2", "totalIncurredLoss", True),
        ("Kufri 2023.1", "totalIncurredLoss", False),
    ],
)
def test_feature_support_follows_the_trainers_version_notes(
    release: str, feature: str, expected: bool
) -> None:
    """A release supports a feature only from the release that introduced it."""
    assert supports(release, feature) is expected


def test_an_unknown_feature_is_an_error_not_a_silent_yes() -> None:
    """Asking about a feature the notes do not cover must not guess."""
    with pytest.raises(KeyError):
        supports("Kufri 2024.1", "teleport")


def test_a_release_name_without_a_version_is_an_error() -> None:
    """The version is read from the name, so a name with none cannot be compared."""
    with pytest.raises(ValueError, match="version"):
        supports("Kufri", "priority")
