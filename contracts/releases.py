"""The releases the trainer lists in doc3, and how a requested release is resolved."""

import re
from functools import cache

from data_pack.loaders import SupportedRelease, load_supported_releases

# The first release that supports each feature, from the trainer's version notes:
# doc2 section 6 (priority, document_request) and doc1 section 7 (reopenReason,
# totalIncurredLoss). A release before that version does not support the feature.
FEATURE_INTRODUCED_IN: dict[str, tuple[int, int]] = {
    "priority": (2023, 2),
    "document_request": (2022, 1),
    "reopenReason": (2024, 1),
    "totalIncurredLoss": (2023, 2),
}


class UnknownReleaseError(ValueError):
    """The requested release is not one the trainer lists."""


@cache
def supported_releases() -> tuple[SupportedRelease, ...]:
    """The releases from the trainer's supported-release table."""
    return tuple(load_supported_releases())


def release_names() -> list[str]:
    """The names of the supported releases, in the trainer's order."""
    return [item.release for item in supported_releases()]


def latest_release() -> str:
    """The release used when none is requested: the one doc3 marks as Current."""
    return next(
        item.release for item in supported_releases() if item.status == "Current"
    )


def resolve_release(requested: str | None) -> str:
    """Return the release to use. No release means the latest; an unknown one is an error."""
    if requested is None:
        return latest_release()
    name = requested.strip()
    if name in release_names():
        return name
    raise UnknownReleaseError(
        f"Unknown release {requested!r}. Supported releases: {', '.join(release_names())}."
    )


def _version(release: str) -> tuple[int, int]:
    """Read the year and number from a release name such as 'Kufri 2023.2'."""
    match = re.search(r"(\d{4})\.(\d+)$", release)
    if match is None:
        raise ValueError(f"Cannot read a version from release {release!r}.")
    return int(match[1]), int(match[2])


def supports(release: str, feature: str) -> bool:
    """Whether the release supports the feature, according to the trainer's version notes."""
    return _version(release) >= FEATURE_INTRODUCED_IN[feature]
