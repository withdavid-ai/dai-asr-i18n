"""Normalizer versions: ``v2`` (this release) and ``v1`` (the normalizer of release 1.2.0).

v1 is not a copy of the 1.2.0 code. The 1.2.0 benchmark normalizer is the per-language cleanup that 2.x keeps as
:class:`~dai_asr_i18n.normalization.profiles.LanguageNormalizer` (``base_normalizer``): the same normalizer map,
the same language transforms, cleanup and CJK spacing. ``tests/fixtures/normalizer-v1-golden.json``, generated
with dai-asr-i18n 1.2.0 from PyPI, holds v1 to 1.2.0's output, so a change to that shared code that alters v1
fails the tests.
"""

from __future__ import annotations

from typing import Literal, cast

NormalizerVersion = Literal["v1", "v2"]

NORMALIZER_VERSIONS: tuple[NormalizerVersion, ...] = ("v1", "v2")
DEFAULT_NORMALIZER_VERSION: NormalizerVersion = "v2"
V1_RELEASE = "1.2.0"
V1_POLICY_ID = "dai-asr-i18n-normalization-v9"  # the normalization policy of release 1.2.0


def canonical_version(version: str) -> NormalizerVersion:
    """Validate a normalizer version. Only ``v1`` and ``v2`` exist."""

    if isinstance(version, str) and version.strip().lower() in NORMALIZER_VERSIONS:
        return cast(NormalizerVersion, version.strip().lower())
    raise ValueError(f"unknown normalizer version: {version!r}; use 'v1' or 'v2'")


__all__ = [
    "DEFAULT_NORMALIZER_VERSION",
    "NORMALIZER_VERSIONS",
    "V1_POLICY_ID",
    "V1_RELEASE",
    "NormalizerVersion",
    "canonical_version",
]
