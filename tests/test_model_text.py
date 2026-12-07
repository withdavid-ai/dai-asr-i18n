"""The leaderboard's model-transcript cleaner (a line-for-line port) and its use in scoring."""

import json
from pathlib import Path

import pytest

from dai_asr_i18n import normalize
from dai_asr_i18n.evaluation.model_text import clean_model_segment, clean_model_segments
from dai_asr_i18n.evaluation.references import BenchmarkReference
from dai_asr_i18n.evaluation.scoring import score_sample

PARITY = json.loads((Path(__file__).parent / "fixtures/cleaner-parity.json").read_text())["cases"]


@pytest.mark.parametrize("case", PARITY, ids=[f"{c['language']}-{c['rule']}" for c in PARITY])
def test_port_matches_the_leaderboard_cleaner_exactly(case):
    """Expected outputs were produced by the leaderboard's TypeScript cleaner itself."""
    assert clean_model_segment(case["input"], case["language"]) == case["cleaned"]


@pytest.mark.parametrize(
    ("raw", "language", "normalized"),
    [
        ("... 99% of the time.", "en", ".99% of the time"),
        ("about .5%, so half", "en", "about 5% so half"),
        ("హ్మ్ ‌‌ ‌‌", "te", "హ్మ్"),
        ("the PRO: data set", "en", "the data set"),
        ("そう［笑］です", "ja", "そうです"),
        ("speaker_A|>", "en", ""),
    ],
)
def test_cleaning_changes_the_scored_tokens(raw, language, normalized):
    assert normalize(clean_model_segment(raw, language), language=language) == normalized


def test_segments_are_cleaned_separately_and_the_input_is_not_changed():
    blob = {"verbatim": {"segments": [{"text": "yes"}, {"text": "... 99%", "start_ms": 1.0}]}, "words": []}
    out = clean_model_segments(blob, "en")
    assert [s["text"] for s in out["verbatim"]["segments"]] == ["yes", "...99%"]
    assert out["verbatim"]["segments"][1]["start_ms"] == 1.0
    assert blob["verbatim"]["segments"][1]["text"] == "... 99%"


def test_score_sample_scores_the_cleaned_text():
    reference = BenchmarkReference(
        language="en",
        text_by_speaker={"1": "true .99% of the time", "2": "the data set"},
        mixed_text="true .99% of the time the data set",
        speaker_count_timeline=(),
        forced_timeline=(),
        evaluation_duration_s=60.0,
        pseudo_segments=0,
    )
    hypothesis = {
        "ch1": {"verbatim": {"segments": [{"text": "true"}, {"text": "... 99% of the time"}]}},
        "ch2": {"verbatim": {"segments": [{"text": "the PRO: data set"}]}},
    }
    result = score_sample(reference, hypothesis, condition="dual", transcribes=True, diarizes=False)
    assert result["metrics"]["wer"]["numerator"] == 0
