"""A single sample's rate when its reference is empty and its hypothesis is not."""

import json

import pytest

from dai_asr_i18n.evaluation.connector import write_run_scores
from dai_asr_i18n.evaluation.references import BenchmarkReference
from dai_asr_i18n.evaluation.scoring import score_sample
from dai_asr_i18n.languages import BENCHMARK_LANGUAGES
from dai_asr_i18n.scoring.empty_reference import EMPTY_REFERENCE_UNITS_PER_MINUTE, expected_reference_units

EN_WER = 100.94330967858804


def reference(language="en", text=("", ""), duration_s=60.0):
    return BenchmarkReference(
        language=language,
        text_by_speaker={"1": text[0], "2": text[1]},
        mixed_text=" ".join(t for t in text if t),
        speaker_count_timeline=(),
        forced_timeline=(),
        evaluation_duration_s=duration_s,
        pseudo_segments=0,
    )


def blob(text):
    return {"verbatim": {"segments": [{"text": text, "start_ms": 0.0, "end_ms": 1000.0}]}}


def test_every_scored_unit_has_a_rate():
    for language in BENCHMARK_LANGUAGES:
        units = ["cer"] + (["ser"] if language == "vi" else ["wer"] if language not in {"zh", "ja", "th"} else [])
        for unit in units:
            assert (language, unit) in EMPTY_REFERENCE_UNITS_PER_MINUTE


def test_expected_units_scale_with_rate_length_and_channels():
    assert expected_reference_units("en", "wer", 90.0, speaker_channels=2) == pytest.approx(EN_WER * 1.5 * 2)
    with pytest.raises(ValueError, match="no empty-reference rate"):
        expected_reference_units("ja", "wer", 60.0, speaker_channels=1)
    with pytest.raises(ValueError, match="positive duration"):
        expected_reference_units("en", "wer", 0.0, speaker_channels=1)


def test_empty_reference_sample_divides_by_expected_units():
    result = score_sample(
        reference(), {"ch1": blob("hello world"), "ch2": {}}, condition="dual", transcribes=True, diarizes=False
    )
    wer = result["metrics"]["wer"]
    # Two insertions over two speaker channels of one minute each.
    assert (wer["numerator"], wer["denominator"]) == (2, 0)
    assert wer["expected_reference_units"] == pytest.approx(EN_WER * 2)
    assert wer["value"] == pytest.approx(2 / (EN_WER * 2))


def test_rate_applies_only_to_an_empty_reference_with_output():
    silent = score_sample(reference(), {"ch1": {}, "ch2": {}}, condition="dual", transcribes=True, diarizes=False)
    assert silent["metrics"]["wer"]["value"] == 0.0
    assert "expected_reference_units" not in silent["metrics"]["wer"]
    one_spoken = score_sample(
        reference(text=("hello", "")),
        {"ch1": blob("hello"), "ch2": blob("extra")},
        condition="dual",
        transcribes=True,
        diarizes=False,
    )
    assert one_spoken["metrics"]["wer"]["value"] == 1.0
    assert "expected_reference_units" not in one_spoken["metrics"]["wer"]


def test_run_scores_apply_it_per_channel_and_to_the_pair(tmp_path):
    def record(channel, value, expected=None):
        row = {"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 2, "numerator": 2, "denominator": 0}
        if expected:
            row["expected_reference_units"] = expected
        row["value"] = value
        return {
            "sample_id": "clip-1",
            "model": "m",
            "dataset_revision": "r",
            "channel": channel,
            "scores": {"language": "en", "condition": channel, "metrics": {"wer": row}, "unavailable": {}},
        }

    write_run_scores([record("ch1", 2 / EN_WER, EN_WER), record("ch2", 2 / EN_WER, EN_WER)], tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    dual = next(r for r in rows if r["result"]["condition"] == "dual")["result"]["metrics"]["wer"]
    assert (dual["numerator"], dual["denominator"]) == (4, 0)
    assert dual["value"] == pytest.approx(4 / (2 * EN_WER))
