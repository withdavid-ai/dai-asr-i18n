"""Normalizer versions: ``v2`` (this release) and ``v1`` (release 1.2.0, kept verbatim)."""

from __future__ import annotations

from typing import Literal, cast

NormalizerVersion = Literal["v1", "v2"]

NORMALIZER_VERSIONS: tuple[NormalizerVersion, ...] = ("v1", "v2")
DEFAULT_NORMALIZER_VERSION: NormalizerVersion = "v2"
V1_RELEASE = "1.2.0"


def canonical_version(version: str) -> NormalizerVersion:
    """Validate a normalizer version. Only ``v1`` and ``v2`` exist."""

    if isinstance(version, str) and version.strip().lower() in NORMALIZER_VERSIONS:
        return cast(NormalizerVersion, version.strip().lower())
    raise ValueError(f"unknown normalizer version: {version!r}; use 'v1' or 'v2'")


__all__ = ["DEFAULT_NORMALIZER_VERSION", "NORMALIZER_VERSIONS", "V1_RELEASE", "NormalizerVersion", "canonical_version"]
