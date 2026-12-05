"""The v1 normalizer: the normalization code of dai-asr-i18n 1.2.0 (commit b81d2db), kept verbatim.

Select it with ``version="v1"`` on the public normalization API (``normalize``, ``normalize_with_metadata``,
``normalize_pair``, ``normalizer_for_language``, ``normalizer_for_key``, ``base_normalizer``,
``normalization_manifest``) or ``--normalizer-version v1`` on the command line.

Every module here is the 1.2.0 file byte for byte, except import paths: ``dai_asr_i18n.normalization.*`` points
into this package, and ``dai_asr_i18n.languages`` / ``dai_asr_i18n.policies`` point to the 1.2.0 copies of those
modules (``package_languages``, ``policies``), so later changes to them cannot change v1 output.
``tests/test_normalizer_versions.py`` checks each file against its 1.2.0 sha256. Do not edit these files.
"""

from dai_asr_i18n.normalization.v1.profiles import (
    DAI_ASR_I18N_NORMALIZERS,
    POLICY_ID,
    WHISPER_BASELINE_NORMALIZERS,
    DaiAsrI18nNormalizer,
    NormalizationResult,
    NormalizedText,
    normalize,
    normalize_with_metadata,
    normalizer_for_language,
)
from dai_asr_i18n.normalization.v1.resolver import normalizer_for_key

__all__ = [
    "DAI_ASR_I18N_NORMALIZERS",
    "POLICY_ID",
    "WHISPER_BASELINE_NORMALIZERS",
    "DaiAsrI18nNormalizer",
    "NormalizationResult",
    "NormalizedText",
    "normalize",
    "normalize_with_metadata",
    "normalizer_for_key",
    "normalizer_for_language",
]
