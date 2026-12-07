"""A single sample's error rate when its reference is empty and its hypothesis is not.

Such a sample has no reference units to divide by: every hypothesis unit is an insertion and the
denominator is 0. Its rate instead divides the insertions by the number of units a reference of the
clip's length would be expected to hold: the language's reference speaking rate per speaker channel,
times the clip's length in minutes, times the number of speaker channels scored.

This changes only the sample's `value`. Its `numerator` and `denominator` stay as counted, so pooled
(corpus-level) rates, which sum numerators and denominators, are unchanged.

Where the rates come from: they were measured on the DAI-ASR-I18N public split, as units of reference text
per minute of reference speech, per speaker channel. The measured table is keyed `language|metric|segmenter`
(e.g. `ar|wer|asr.seg.word`); the comment on each entry below names the segmenter its units were counted
with. Only each language's headline metric is kept, as `metric_selection_for_language` chooses it: CER for
zh, ja, ko and th, SER for Vietnamese (its WER counts space-separated syllables), and WER for every other
language. The values are copied unrounded. Other metrics of an empty-reference sample keep their usual value.
"""

from __future__ import annotations

import math

from dai_asr_i18n.languages import metric_selection_for_language

# (language, headline metric) -> reference units per minute of reference speech, per speaker channel.
EMPTY_REFERENCE_UNITS_PER_MINUTE: dict[tuple[str, str], float] = {
    ("ar", "wer"): 92.92994745658466,  # asr.seg.word
    ("bn", "wer"): 94.08165817667712,  # asr.seg.word
    ("de", "wer"): 97.26789135149886,  # asr.seg.word
    ("en", "wer"): 100.94330967858804,  # asr.seg.word
    ("es", "wer"): 90.84293133506804,  # asr.seg.word
    ("fr", "wer"): 118.28877430084792,  # asr.seg.word
    ("hi", "wer"): 115.20111719494824,  # asr.seg.word
    ("id", "wer"): 88.65043003292448,  # asr.seg.word
    ("it", "wer"): 87.21148610836606,  # asr.seg.word
    ("ja", "cer"): 197.0426684110503,  # asr.seg.char
    ("ko", "cer"): 159.26056941511456,  # asr.seg.char
    ("mr", "wer"): 88.3174007704082,  # asr.seg.word
    ("pt", "wer"): 91.688866840498,  # asr.seg.word
    ("ru", "wer"): 91.59946335667448,  # asr.seg.word
    ("ta", "wer"): 76.14120779417418,  # asr.seg.word
    ("te", "wer"): 73.24045453054009,  # asr.seg.word
    ("th", "cer"): 399.22982006076785,  # asr.seg.char
    ("tl", "wer"): 85.81649618342549,  # asr.seg.word
    ("tr", "wer"): 82.33210953378457,  # asr.seg.word
    ("vi", "ser"): 132.40154855874178,  # asr.seg.syllable_vi
    ("zh", "cer"): 154.50796538349704,  # asr.seg.char
}


def expected_reference_units(language: str, metric: str, duration_s: float, *, speaker_channels: int) -> float:
    """Units a reference of `duration_s` seconds would hold across `speaker_channels` speaker channels."""
    rate = EMPTY_REFERENCE_UNITS_PER_MINUTE.get((language, metric))
    if rate is None:
        raise ValueError(f"no empty-reference rate for {language!r} {metric!r}")
    if isinstance(duration_s, bool) or not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("empty-reference rate requires a finite positive duration")
    return rate * duration_s / 60 * speaker_channels


def sample_metric(row: dict, language: str, metric: str, duration_s: float, *, speaker_channels: int) -> dict:
    """`row` (numerator, denominator, value), with the empty-reference rate applied when it applies.

    It applies to the language's headline metric when the reference is empty (denominator 0) and the
    hypothesis is not (numerator > 0).
    The row then also records `expected_reference_units`, the value's denominator.
    """
    selection = metric_selection_for_language(language)
    if row["denominator"] or not row["numerator"] or selection is None or metric != selection.source_metric:
        return row
    expected = expected_reference_units(language, metric, duration_s, speaker_channels=speaker_channels)
    return {**row, "expected_reference_units": expected, "value": row["numerator"] / expected}
