"""Muse speaker stitching (wespeaker-window-v1), with fake embeddings. Cases follow the internal harness's
tests/providers/test_speaker_stitching.py."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends import _muse_stitch as stitch
from dai_asr_i18n.inference.backends import meta
from dai_asr_i18n.inference.backends._muse_stitch import (
    StitchPolicy,
    extraction_plan,
    link_speakers,
    match_speakers,
    remap_transcript,
    speaker_centroids,
    window_groups,
)
from dai_asr_i18n.inference.backends.meta import MetaMuseBackend
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment
from dai_asr_i18n.inference.windowing import AudioWindow, stitch_transcripts


def _windows(local_turns=None) -> list[tuple[AudioWindow, Transcript]]:
    """Two 10 s windows, each with A at 1-5 s and B at 4-9 s (window time), as in the internal fixture."""

    local_turns = local_turns or [("A", 1.0, 5.0, "a"), ("B", 4.0, 9.0, "b")]
    return [
        (
            AudioWindow(Path("unused.wav"), start, start + 10.0, index),
            Transcript(
                text="a b",
                segments=tuple(
                    TranscriptSegment(text=text, start_s=a, end_s=b, speaker=speaker)
                    for speaker, a, b, text in local_turns
                ),
            ),
        )
        for index, start in enumerate((0.0, 10.0))
    ]


def _document(local_turns=None):
    windows = _windows(local_turns)
    return windows, stitch_transcripts(windows, language="en")


def _turns(transcript: Transcript):
    return stitch._turns(transcript)


def test_swapped_names_match_voices_not_label_spelling():
    groups = [["window0:A", "window0:B"], ["window1:A", "window1:B"]]
    vectors = {"window0:A": [1, 0], "window0:B": [0, 1], "window1:A": [0, 1], "window1:B": [1, 0]}
    result = match_speakers(groups, vectors, StitchPolicy())
    assert result["mapping"] == {
        "window0:A": "speaker0",
        "window0:B": "speaker1",
        "window1:A": "speaker1",
        "window1:B": "speaker0",
    }


def test_new_and_missing_speakers_not_forced_into_two_clusters():
    groups = [["0:a", "0:b"], ["1:a", "1:c", "1:d"]]
    vectors = {"0:a": [1, 0, 0], "0:b": [0, 1, 0], "1:a": [1, 0, 0], "1:c": [0, 0, 1]}
    result = match_speakers(groups, vectors, StitchPolicy())
    assert len(result["clusters"]) == 4
    assert result["mapping"]["0:a"] == result["mapping"]["1:a"]
    assert len({result["mapping"][s] for s in groups[1]}) == 3
    reasons = {d["local_speaker"]: d["reason"] for d in result["decisions"]}
    assert reasons == {
        "0:a": "no_prior_speaker",
        "0:b": "no_prior_speaker",
        "1:a": "matched",
        "1:c": "below_threshold",
        "1:d": "no_usable_embedding",
    }


def test_ambiguous_competing_speakers_abstain():
    result = match_speakers([["0:a"], ["1:a", "1:b"]], {"0:a": [1, 0], "1:a": [1, 0], "1:b": [1, 0]}, StitchPolicy())
    assert len(result["clusters"]) == 3
    assert any(d["reason"] == "ambiguous" for d in result["decisions"])


def test_returning_speaker_can_skip_a_window():
    groups = [["0:a", "0:b"], ["1:a"], ["2:b"]]
    vectors = {"0:a": [1, 0], "0:b": [0, 1], "1:a": [1, 0], "2:b": [0, 1]}
    result = match_speakers(groups, vectors, StitchPolicy())
    assert result["mapping"]["0:b"] == result["mapping"]["2:b"]


@pytest.mark.parametrize(
    ("cosine", "speaker", "reason"),
    [(0.45, "speaker1", "below_threshold"), (0.52, "speaker1", "ambiguous"), (0.56, "speaker0", "matched")],
)
def test_threshold_then_margin_decide_a_match(cosine, speaker, reason):
    # Joining needs cosine > 0.5 and a 0.05 lead over the threshold and every competitor.
    vector = [cosine, float(np.sqrt(1 - cosine**2))]
    result = match_speakers([["0:a"], ["1:a"]], {"0:a": [1, 0], "1:a": vector}, StitchPolicy())
    assert result["mapping"]["1:a"] == speaker
    assert result["decisions"][1]["reason"] == reason
    assert result["decisions"][1]["candidate_cosines"] == {"speaker0": pytest.approx(cosine)}
    # Below the threshold the assignment takes the new-speaker column, so no cosine is recorded for the choice.
    if reason == "below_threshold":
        assert result["decisions"][1]["cosine"] is None


def test_cluster_prototype_is_the_mean_of_its_members():
    # A cluster is compared through its prototype, the renormalized mean of its members.
    groups = [["0:a"], ["1:a"], ["2:a"]]
    vectors = {"0:a": [1, 0], "1:a": [0.6, 0.8], "2:a": [0.894427, 0.447214]}
    result = match_speakers(groups, vectors, StitchPolicy())
    assert result["mapping"] == {"0:a": "speaker0", "1:a": "speaker0", "2:a": "speaker0"}
    assert result["clusters"] == {"speaker0": ["0:a", "1:a", "2:a"]}


def test_only_labels_change_and_window_responses_keep_local_labels():
    windows, stitched = _document()
    mapping = {s: "speaker" + str(i % 2) for i, s in enumerate(sum(window_groups(windows, stitched), []))}
    result = remap_transcript(stitched, mapping)
    assert result.metadata == stitched.metadata
    assert [s.speaker for s in result.segments] == ["speaker0", "speaker1", "speaker0", "speaker1"]
    for before, after in zip(stitched.segments, result.segments, strict=True):
        assert replace(before, speaker=None) == replace(after, speaker=None)
    assert [s.speaker for _, t in windows for s in t.segments] == ["A", "B", "A", "B"]


def test_excerpts_exclude_predicted_overlap_and_trim_edges():
    windows, stitched = _document()
    plan = extraction_plan(_turns(stitched), window_groups(windows, stitched), 20, StitchPolicy())
    assert plan["window0:A"] == [(1.15, 3.85)]
    assert plan["window0:B"] == [(5.15, 8.85)]


def test_excerpts_are_capped_centred_and_limited_in_number():
    turns = [("window0:A", 0.0, 20_000.0, "a")] + [
        ("window0:B", 30_000.0 + 3000.0 * i, 32_000.0 + 3000.0 * i, "b") for i in range(10)
    ]
    plan = extraction_plan(turns, [["window0:A", "window0:B"]], 100, StitchPolicy())
    assert plan["window0:A"] == [pytest.approx((7.0, 13.0))]
    assert len(plan["window0:B"]) == 8
    assert plan["window0:B"][0] == pytest.approx((30.15, 31.85))


def test_no_usable_speech_is_explicit_not_padded():
    windows, stitched = _document([("A", 1.0, 1.2, "a"), ("B", 4.0, 4.2, "b")])
    assert all(
        not v for v in extraction_plan(_turns(stitched), window_groups(windows, stitched), 20, StitchPolicy()).values()
    )


def test_provenance_mismatch_fails_closed():
    windows, stitched = _document()
    moved = replace(stitched.segments[0], start_s=stitched.segments[0].start_s + 0.2)
    with pytest.raises(ValueError, match="provenance"):
        window_groups(windows, replace(stitched, segments=(moved, *stitched.segments[1:])))


def test_noncontiguous_windows_fail_closed():
    windows, stitched = _document()
    shifted = [windows[0], (replace(windows[1][0], start_s=10.5), windows[1][1])]
    with pytest.raises(ValueError, match="contiguous"):
        window_groups(shifted, stitched)


def test_turns_without_any_speaker_fail_closed():
    windows, stitched = _document([("A", 1.0, 5.0, ""), ("B", 4.0, 9.0, "")])
    unlabelled = [(w, replace(t, segments=tuple(replace(s, speaker=None) for s in t.segments))) for w, t in windows]
    with pytest.raises(ValueError, match="provenance"):
        window_groups(unlabelled, stitch_transcripts(unlabelled, language="en"))


@pytest.mark.parametrize("embedding", [[float("nan"), 1], [0, 0], [float("inf"), 2]])
def test_invalid_embeddings_rejected(embedding):
    with pytest.raises(ValueError):
        match_speakers([["a"]], {"a": embedding}, StitchPolicy())


def test_centroids_normalize_each_excerpt_before_averaging():
    result = speaker_centroids({"a": [{"embedding": [10, 0]}, {"embedding": [0, 1]}], "b": []})
    assert result["a"][0] == pytest.approx(result["a"][1])
    assert "b" not in result


def test_unlabelled_turns_are_preserved_without_inventing_identity():
    windows, _ = _document()
    first, transcript = windows[0]
    unlabelled = replace(transcript.segments[0], speaker=None)
    windows[0] = (first, replace(transcript, segments=(unlabelled, *transcript.segments[1:])))
    stitched = stitch_transcripts(windows, language="en")
    groups = window_groups(windows, stitched)
    assert groups[0] == ["window0:B"]
    result = remap_transcript(stitched, {s: f"speaker{i}" for i, s in enumerate(sum(groups, []))})
    assert result.segments[0] == stitched.segments[0]
    # Unlabelled speech also blocks a solo excerpt of the overlapping speaker.
    assert extraction_plan(_turns(stitched), groups, 20, StitchPolicy())["window0:B"] == [(5.15, 8.85)]


# --- the backend ---------------------------------------------------------------------------------------------

# Two voices told apart by loudness: the fake embedder maps an excerpt's level to a direction.
QUIET, LOUD = 0.1, 0.3


class FakeEmbedder:
    manifest = {"filename": "fake.onnx", "sha256": "0" * 64}
    runtime = {"gpu": "none"}

    def __init__(self):
        self.excerpts: list[tuple[int, int]] = []

    def __call__(self, samples, sample_rate):
        self.excerpts.append((len(samples), sample_rate))
        level = float(np.mean(np.abs(samples)))
        return [1.0, 0.0] if level < 0.2 else [0.0, 1.0]


def _voices(path: Path, spans: list[tuple[float, float, float]], duration_s: float = 10.0, channels: int = 1) -> Path:
    samples = np.zeros(int(16_000 * duration_s), dtype=np.float32)
    for start, end, level in spans:
        samples[int(start * 16_000) : int(end * 16_000)] = level
    data = samples if channels == 1 else np.stack([samples] * channels, axis=1)
    sf.write(path, data, 16_000, subtype="PCM_16")
    return path


def _backend(monkeypatch, responses, *, max_input_s: float = 6.0, windows=((0.0, 5.0), (5.0, 10.0)), **options):
    config = load_run_config("meta-muse-voice-transcribe").model
    config = replace(config, options={**config.options, "max_input_s": max_input_s, **options})
    queue = list(responses)
    sent: list[Path] = []

    def post(*args, **kwargs):
        return SimpleNamespace(status_code=200, headers={}, json=lambda: queue.pop(0))

    @contextmanager
    def planned(audio_path, *, max_input_s, target_factor):
        yield [AudioWindow(audio_path, a, b, i) for i, (a, b) in enumerate(windows)]

    monkeypatch.setattr(meta, "_wav24k", lambda path: sent.append(path) or b"wav")
    monkeypatch.setattr(meta, "require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    monkeypatch.setattr(meta, "planned_audio_windows", planned)
    backend = MetaMuseBackend(config, credentials={"MODEL_API_KEY": "x"})
    return backend, sent


def _response(*turns):
    return {
        "transcript": " ".join(t[3] for t in turns),
        "audioDurationMs": 5000,
        "turns": [
            {"transcript": text, "startMs": int(a * 1000), "endMs": int(b * 1000), "speaker": speaker}
            for speaker, a, b, text in turns
        ],
    }


# Window 0: A is quiet, B is loud. Window 1: Muse swaps the names (A is loud, B is quiet).
SWAPPED = [
    _response(("speaker_0", 0.5, 2.5, "one"), ("speaker_1", 2.5, 4.5, "two")),
    _response(("speaker_0", 0.5, 2.5, "three"), ("speaker_1", 2.5, 4.5, "four")),
]
SWAPPED_AUDIO = [(0.5, 2.5, QUIET), (2.5, 4.5, LOUD), (5.5, 7.5, LOUD), (7.5, 9.5, QUIET)]


def test_profile_names_the_stitching_version():
    config = load_run_config("meta-muse-voice-transcribe")
    assert config.name == "meta-muse-voice-transcribe-1.0-muse-stitched-v1"
    assert config.model.options["speaker_stitching"] == "wespeaker-window-v1"
    assert config.model.options["max_input_s"] == 600.0
    assert config.model.options["window_target_factor"] == 0.98


def test_long_mono_links_window_speakers_by_voice(tmp_path, monkeypatch):
    backend, sent = _backend(monkeypatch, SWAPPED)
    embedder = FakeEmbedder()
    backend._embedder = embedder
    audio = _voices(tmp_path / "mono.wav", SWAPPED_AUDIO)

    transcript = backend.transcribe_channel(audio, language="en", channel="mono")

    assert len(sent) == 2
    assert [(s.speaker, s.text) for s in transcript.segments] == [
        ("speaker0", "one"),
        ("speaker1", "two"),
        ("speaker1", "three"),
        ("speaker0", "four"),
    ]
    assert transcript.text_by_speaker() == {"speaker0": "one four", "speaker1": "two three"}
    evidence = transcript.metadata["speaker_stitching"]
    assert evidence["protocol"] == "wespeaker-window-v1"
    assert evidence["reference_used"] is False
    assert evidence["stitch"]["mapping"] == {
        "window0:speaker_0": "speaker0",
        "window0:speaker_1": "speaker1",
        "window1:speaker_0": "speaker1",
        "window1:speaker_1": "speaker0",
    }
    assert evidence["excerpts"]["window0:speaker_0"][0]["start_s"] == pytest.approx(0.65)
    assert evidence["model"] == FakeEmbedder.manifest
    assert len(evidence["runtime"]["core_sha256"]) == 64
    # One excerpt per speaker, cut from the mono file at its own rate: (2.35 - 0.65) s at 16 kHz.
    assert len(embedder.excerpts) == 4
    assert all(abs(length - 27_200) <= 1 and rate == 16_000 for length, rate in embedder.excerpts)
    assert transcript.metadata["speaker_identity_scope"] == "independent_windows"


def test_dual_channels_keep_window_local_labels(tmp_path, monkeypatch):
    backend, _ = _backend(monkeypatch, SWAPPED)
    backend._embedder = FakeEmbedder()
    transcript = backend.transcribe_channel(_voices(tmp_path / "ch1.wav", SWAPPED_AUDIO), language="en", channel="ch1")
    assert [s.speaker for s in transcript.segments] == [
        "window0:speaker_0",
        "window0:speaker_1",
        "window1:speaker_0",
        "window1:speaker_1",
    ]
    assert "speaker_stitching" not in transcript.metadata
    assert backend._embedder.excerpts == []


def test_clip_under_the_request_limit_is_one_request(tmp_path, monkeypatch):
    # 5.9 s is over max_input_s * 0.98 (5.88 s) but under the 6 s limit: sent whole, as the internal harness did.
    backend, sent = _backend(monkeypatch, [_response(("speaker_0", 0.5, 2.5, "one"))])
    audio = _voices(tmp_path / "mono.wav", [(0.5, 2.5, QUIET)], duration_s=5.9)
    transcript = backend.transcribe_channel(audio, language="en", channel="mono")
    assert sent == [audio]
    assert [s.speaker for s in transcript.segments] == ["speaker_0"]
    assert "speaker_stitching" not in transcript.metadata


def test_long_mono_cannot_silently_skip_speaker_linking(tmp_path, monkeypatch):
    config = load_run_config("meta-muse-voice-transcribe").model
    options = {key: value for key, value in config.options.items() if key != "speaker_stitching"}
    backend, sent = _backend(monkeypatch, SWAPPED)
    backend.config = replace(config, options={**options, "max_input_s": 6.0})
    with pytest.raises(ValueError, match="requires speaker_stitching"):
        backend.transcribe_channel(_voices(tmp_path / "mono.wav", SWAPPED_AUDIO), language="en", channel="mono")
    assert sent == []
    with pytest.raises(ValueError, match="speaker_stitching must be"):
        MetaMuseBackend(replace(config, options={**options, "speaker_stitching": "guess"}))


def test_missing_checkpoint_fails_before_any_request(tmp_path, monkeypatch):
    backend, sent = _backend(monkeypatch, SWAPPED)
    monkeypatch.delenv(meta.SPEAKER_MODEL_ENV, raising=False)
    with pytest.raises(ValueError, match=meta.SPEAKER_MODEL_ENV):
        backend.transcribe_channel(_voices(tmp_path / "mono.wav", SWAPPED_AUDIO), language="en", channel="mono")
    assert sent == []


def test_stitching_requires_the_mono_file(tmp_path):
    windows, stitched = _document()
    stereo = _voices(tmp_path / "stereo.wav", [], duration_s=20.0, channels=2)
    with pytest.raises(ValueError, match="exact mono audio"):
        link_speakers(windows, stitched, stereo, FakeEmbedder())
