"""A single sample's error rate when its reference is empty and its hypothesis is not.

Such a sample has no reference units to divide by: every hypothesis unit is an insertion and the
denominator is 0. Its rate instead divides the insertions by the number of units a reference of the
clip's length would be expected to hold: the language's reference speaking rate per speaker channel,
times the clip's length in minutes, times the number of speaker channels scored.

This changes only the sample's `value`. Its `numerator` and `denominator` stay as counted, so pooled
(corpus-level) rates, which sum numerators and denominators, are unchanged.

Where the rates come from: they were measured on the ASRBench public set, as units of reference text
per minute of reference speech, per speaker channel. Each is keyed here by language and metric; the
comment on each language names the segmenter the measurement counted units with (the measured table is keyed
`language|metric|segmenter`, e.g. `ar|wer|asr.seg.word`). Only the rates for the metrics this package
scores are kept: CER for every language, WER where a word unit is scored (not zh, ja, th, vi), and SER
for Vietnamese, whose WER-equivalent counts syllables. The values are copied unrounded.
"""

from __future__ import annotations

import math

# (language, metric) -> reference units per minute of reference speech, per speaker channel.
EMPTY_REFERENCE_UNITS_PER_MINUTE: dict[tuple[str, str], float] = {
    # ar: cer asr.seg.char, wer asr.seg.word
    ("ar", "cer"): 351.6773410724319,
    ("ar", "wer"): 92.92994745658466,
    # bn: cer asr.seg.char, wer asr.seg.word
    ("bn", "cer"): 395.77329111253573,
    ("bn", "wer"): 94.08165817667712,
    # de: cer asr.seg.char, wer asr.seg.word
    ("de", "cer"): 413.8085318160593,
    ("de", "wer"): 97.26789135149886,
    # en: cer asr.seg.char, wer asr.seg.word
    ("en", "cer"): 390.0938465656923,
    ("en", "wer"): 100.94330967858804,
    # es: cer asr.seg.char, wer asr.seg.word
    ("es", "cer"): 356.33572982223353,
    ("es", "wer"): 90.84293133506804,
    # fr: cer asr.seg.char, wer asr.seg.word
    ("fr", "cer"): 470.3290309759397,
    ("fr", "wer"): 118.28877430084792,
    # hi: cer asr.seg.char, wer asr.seg.word
    ("hi", "cer"): 382.22741770160326,
    ("hi", "wer"): 115.20111719494824,
    # id: cer asr.seg.char, wer asr.seg.word
    ("id", "cer"): 399.4834037016201,
    ("id", "wer"): 88.65043003292448,
    # it: cer asr.seg.char, wer asr.seg.word
    ("it", "cer"): 374.8207071158191,
    ("it", "wer"): 87.21148610836606,
    # ja: cer asr.seg.char (no WER is scored)
    ("ja", "cer"): 197.0426684110503,
    # ko: cer asr.seg.char, wer asr.seg.word
    ("ko", "cer"): 159.26056941511456,
    ("ko", "wer"): 68.67841980445579,
    # mr: cer asr.seg.char, wer asr.seg.word
    ("mr", "cer"): 368.4154609291923,
    ("mr", "wer"): 88.3174007704082,
    # pt: cer asr.seg.char, wer asr.seg.word
    ("pt", "cer"): 364.23501152975405,
    ("pt", "wer"): 91.688866840498,
    # ru: cer asr.seg.char, wer asr.seg.word
    ("ru", "cer"): 373.73940738541825,
    ("ru", "wer"): 91.59946335667448,
    # ta: cer asr.seg.char, wer asr.seg.word
    ("ta", "cer"): 482.6025982459433,
    ("ta", "wer"): 76.14120779417418,
    # te: cer asr.seg.char, wer asr.seg.word
    ("te", "cer"): 423.1707595408169,
    ("te", "wer"): 73.24045453054009,
    # th: cer asr.seg.char (no WER is scored)
    ("th", "cer"): 399.22982006076785,
    # tl: cer asr.seg.char, wer asr.seg.word
    ("tl", "cer"): 353.48263011049033,
    ("tl", "wer"): 85.81649618342549,
    # tr: cer asr.seg.char, wer asr.seg.word
    ("tr", "cer"): 415.13753848070354,
    ("tr", "wer"): 82.33210953378457,
    # vi: cer asr.seg.char, ser asr.seg.syllable_vi
    ("vi", "cer"): 400.5599104433007,
    ("vi", "ser"): 132.40154855874178,
    # zh: cer asr.seg.char (no WER is scored)
    ("zh", "cer"): 154.50796538349704,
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

    It applies when the reference is empty (denominator 0) and the hypothesis is not (numerator > 0).
    The row then also records `expected_reference_units`, the value's denominator.
    """
    if row["denominator"] or not row["numerator"]:
        return row
    expected = expected_reference_units(language, metric, duration_s, speaker_channels=speaker_channels)
    return {**row, "expected_reference_units": expected, "value": row["numerator"] / expected}
