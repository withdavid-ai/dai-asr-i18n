from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends.meta import MetaMuseBackend
from dai_asr_i18n.inference.backends.mistral import MistralVoxtralBackend
from dai_asr_i18n.inference.backends.qwen import Qwen3AsrBackend
from dai_asr_i18n.inference.backends.xai import XaiGrokBackend
from dai_asr_i18n.inference.windowing import WINDOW_SAMPLE_RATE, planned_audio_windows


class Response:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, value: dict):
        self.value = value

    def json(self) -> dict:
        return self.value


def _audio(path: Path, duration_s: float = 0.1) -> Path:
    sf.write(path, np.zeros(round(16_000 * duration_s), dtype=np.float32), 16_000, subtype="PCM_16")
    return path


def test_meta_muse_parses_turns_and_accepts_modal_secret_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        return Response(
            {
                "transcript": "hello world",
                "audioDurationMs": 1000,
                "turns": [
                    {"transcript": "hello", "startMs": 0, "endMs": 400, "speaker": "A"},
                    {"transcript": "world", "startMs": 500, "endMs": 1000, "speaker": "B"},
                ],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.meta._wav24k", lambda _: b"wav")
    monkeypatch.setattr("dai_asr_i18n.inference.backends.meta.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MetaMuseBackend(
        load_run_config("meta-muse-voice-transcribe").model,
        credentials={"MUSE_KEY": "MUSE_KEY_VALUE"},
    )
    assert backend.preflight()["ok"] is True
    result = backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    assert result.text_by_speaker() == {"A": "hello", "B": "world"}
    request = captured["files"]["request"][1]
    assert '"languageBias": ["English"]' in request
    assert "MUSE_KEY_VALUE" not in str(backend.identity)


def test_meta_muse_rejects_nonempty_turn_without_a_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def post(*args, **kwargs):
        return Response(
            {
                "transcript": "hello",
                "audioDurationMs": 500,
                "turns": [{"transcript": "hello", "startMs": 0, "endMs": 500}],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.meta._wav24k", lambda _: b"wav")
    monkeypatch.setattr("dai_asr_i18n.inference.backends.meta.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MetaMuseBackend(
        load_run_config("meta-muse-voice-transcribe").model,
        credentials={"MUSE_KEY": "x"},
    )

    with pytest.raises(ValueError, match="lacks a speaker label"):
        backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")


def test_mistral_voxtral_uploads_local_file_and_parses_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        return Response(
            {
                "model": "voxtral-mini-2602",
                "text": "Hello, world!",
                "language": "en",
                "segments": [
                    {"text": "hello ", "start": 0.0, "end": 0.4, "speaker_id": "0"},
                    {"text": "world", "start": 0.5, "end": 1.0, "speaker_id": "1"},
                ],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MistralVoxtralBackend(
        load_run_config("mistral-voxtral-mini-transcribe-2").model,
        credentials={"MISTRAL_API_KEY": "x"},
    )
    result = backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    assert result.text_by_speaker() == {"0": "hello", "1": "world"}
    assert result.metadata["segment_text_matches_top_level"] is False
    assert captured["files"][-1][0] == "file"
    assert not any(name == "language" for name, _ in captured["files"])


def test_mistral_voxtral_uploads_flac_as_the_same_samples_in_a_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        return Response({"model": model_id, "text": "hi", "segments": [{"text": "hi", "speaker_id": "0"}]})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    samples = (np.sin(np.arange(4410) / 7) * 12000).astype(np.int16)
    sf.write(tmp_path / "ch1.flac", samples, 44_100, format="FLAC", subtype="PCM_16")
    config = load_run_config("mistral-voxtral-mini-transcribe-3.0").model
    model_id = config.model_id
    backend = MistralVoxtralBackend(config, credentials={"MISTRAL_API_KEY": "x"})
    backend.transcribe(tmp_path / "ch1.flac", language="en")
    name, (filename, data, content_type) = captured["files"][-1]
    assert (name, filename, content_type) == ("file", "ch1.wav", "audio/wav")
    (tmp_path / "upload.wav").write_bytes(data)
    assert sf.info(tmp_path / "upload.wav").subtype == "PCM_16"
    uploaded, rate = sf.read(tmp_path / "upload.wav", dtype="int16")
    assert rate == 44_100 and np.array_equal(uploaded, samples)


def test_mistral_voxtral_text_keeps_the_space_between_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def post(*args, **kwargs):
        return Response(
            {
                "model": "voxtral-mini-2602",
                "text": "Oh.Oh, down.yes",
                "language": "en",
                "segments": [
                    {"text": "Oh.", "start": 0.0, "end": 0.4, "speaker_id": "0"},
                    {"text": "Oh, down.", "start": 0.5, "end": 1.0, "speaker_id": "1"},
                    {"text": "yes", "start": 1.1, "end": 1.4, "speaker_id": "0"},
                ],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MistralVoxtralBackend(
        load_run_config("mistral-voxtral-mini-transcribe-2").model,
        credentials={"MISTRAL_API_KEY": "x"},
    )
    result = backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    assert result.text == "Oh. Oh, down. yes"
    assert result.metadata["segment_text_matches_top_level"] is True


def test_mistral_voxtral_rejects_missing_lexical_segment_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def post(*args, **kwargs):
        return Response(
            {
                "model": "voxtral-mini-2602",
                "text": "hello world",
                "language": "en",
                "segments": [{"text": "hello", "start": 0.0, "end": 0.4, "speaker_id": "0"}],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MistralVoxtralBackend(
        load_run_config("mistral-voxtral-mini-transcribe-2").model,
        credentials={"MISTRAL_API_KEY": "x"},
    )

    with pytest.raises(ValueError, match="do not cover"):
        backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")


def test_xai_uses_current_grok_model_and_file_is_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        return Response(
            {
                "text": "hello world",
                "language": "en",
                "duration": 1.0,
                "words": [
                    {"text": "hello", "start": 0.0, "end": 0.4, "speaker": 0},
                    {"text": "world", "start": 0.5, "end": 1.0, "speaker": 1},
                ],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.xai.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = XaiGrokBackend(
        load_run_config("xai-grok-voice-transcribe-2").model,
        credentials={"XAI_API_KEY": "x"},
    )
    result = backend.transcribe(_audio(tmp_path / "audio.wav"), language="tl")
    fields = captured["files"]
    assert fields[-1][0] == "file"
    assert dict((name, value[1]) for name, value in fields[:-1])["model"] == "grok-voice-transcribe-2.0"
    assert dict((name, value[1]) for name, value in fields[:-1])["language"] == "fil"
    assert result.text_by_speaker() == {"0": "hello", "1": "world"}


@pytest.mark.parametrize("words", [pytest.param("omitted", id="omitted"), pytest.param(None, id="null")])
def test_xai_accepts_explicit_empty_transcript_without_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: str | None
):
    def post(*args, **kwargs):
        payload = {"text": "", "language": "it", "duration": 1.0}
        if words != "omitted":
            payload["words"] = words
        return Response(payload)

    monkeypatch.setattr("dai_asr_i18n.inference.backends.xai.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = XaiGrokBackend(
        load_run_config("xai-grok-voice-transcribe-2").model,
        credentials={"XAI_API_KEY": "x"},
    )

    result = backend.transcribe(_audio(tmp_path / "silence.wav"), language="it")

    assert result.text == ""
    assert result.segments == ()


def test_qwen_backend_loads_pinned_local_path_and_auto_detects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: dict = {}

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.update(path=path, **kwargs)
            return cls()

        def transcribe(self, **kwargs):
            calls["transcribe"] = kwargs
            return [SimpleNamespace(text="hello", language="English")]

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=Model))
    monkeypatch.setenv("DAI_ASR_I18N_QWEN_MODEL_PATH", "/models/pinned")
    monkeypatch.setattr("importlib.metadata.version", lambda _: "0.0.6")
    backend = Qwen3AsrBackend(load_run_config("qwen3-asr-1.7b").model)
    assert backend.preflight()["ok"] is True
    assert backend.identity["model_loading_policy"] == "pinned-snapshot-v1"
    assert calls == {}
    result = backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    assert calls["path"] == "/models/pinned"
    assert calls["transcribe"]["language"] is None
    assert result.text == "hello"


def test_qwen_backend_downloads_the_configured_revision_when_no_local_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls: dict = {}

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.update(path=path, **kwargs)
            return cls()

        def transcribe(self, **kwargs):
            return [SimpleNamespace(text="hello", language="English")]

    def snapshot_download(model_id, *, revision):
        calls["snapshot"] = (model_id, revision)
        return "/cache/qwen-pinned"

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=Model))
    monkeypatch.delenv("DAI_ASR_I18N_QWEN_MODEL_PATH", raising=False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    config = load_run_config("qwen3-asr-1.7b").model

    result = Qwen3AsrBackend(config).transcribe(_audio(tmp_path / "audio.wav"), language="en")

    assert calls["snapshot"] == (config.model_id, config.revision)
    assert calls["path"] == "/cache/qwen-pinned"
    assert result.text == "hello"


def test_qwen_backend_rejects_an_unpinned_model_config():
    config = replace(load_run_config("qwen3-asr-1.7b").model, revision=None)

    with pytest.raises(ValueError, match="must pin model.revision"):
        Qwen3AsrBackend(config)


def test_window_planner_falls_back_to_the_latest_pause_under_the_limit(tmp_path: Path):
    # 300 s of 0.7 s words every second, with one word left out at 10 s and at 150 s: pauses of 1.3 s centred on
    # 10.35 s and 150.35 s, and a 117.6 s window target.
    rate = 16_000
    rng = np.random.default_rng(0)
    samples = rng.uniform(-0.001, 0.001, 300 * rate).astype(np.float32)
    for second in range(300):
        if second not in (10, 150):
            samples[second * rate : second * rate + 11_200] = rng.uniform(-0.3, 0.3, 11_200)
    sf.write(tmp_path / "speech.wav", samples, rate, subtype="PCM_16")
    with planned_audio_windows(tmp_path / "speech.wav", max_input_s=120.0, target_factor=0.98) as windows:
        cuts = [window.end_s for window in windows]
    # No pause in [15 s, 117.6 s]: cut at the earlier pause rather than mid-speech at the limit. Continuous speech
    # then forces a cut at the limit, the pause at 150 s is in range, and the rest has no pause again.
    assert cuts == pytest.approx([10.35, 127.95, 150.35, 267.95, 300.0], abs=0.05)


def test_windows_are_cut_from_the_clip_resampled_to_16_khz_as_librosa_does(tmp_path: Path):
    librosa = pytest.importorskip("librosa")
    rate = 44_100
    t = np.arange(5 * rate) / rate
    stereo = np.stack([0.4 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 330 * t)], axis=1)
    stereo[int(2.5 * rate) : int(2.9 * rate)] = 0.0
    sf.write(tmp_path / "clip.flac", stereo, rate, format="FLAC", subtype="PCM_16")
    decoded, _ = sf.read(tmp_path / "clip.flac", dtype="float32", always_2d=True)
    expected = librosa.resample(decoded.mean(axis=1), orig_sr=rate, target_sr=WINDOW_SAMPLE_RATE)
    with planned_audio_windows(tmp_path / "clip.flac", max_input_s=4.0, target_factor=0.98) as windows:
        assert len(windows) == 2
        for window in windows:
            written, written_rate = sf.read(window.path, dtype="int16")
            assert written_rate == WINDOW_SAMPLE_RATE and sf.info(window.path).subtype == "PCM_16"
            start, end = int(window.start_s * WINDOW_SAMPLE_RATE), int(window.end_s * WINDOW_SAMPLE_RATE)
            reference_path = tmp_path / f"reference-{window.index}.wav"
            sf.write(reference_path, np.clip(expected[start:end], -1.0, 1.0), WINDOW_SAMPLE_RATE, subtype="PCM_16")
            assert np.array_equal(written, sf.read(reference_path, dtype="int16")[0])


def test_window_planner_keeps_every_slice_under_margin(tmp_path: Path):
    path = _audio(tmp_path / "long.wav", duration_s=2.2)
    with planned_audio_windows(path, max_input_s=1.0, target_factor=0.98) as windows:
        # The only pause is the whole silent clip (midpoint 1.1 s): one cut there, the others at the limit.
        assert [(window.start_s, window.end_s) for window in windows] == pytest.approx(
            [(0.0, 0.98), (0.98, 1.1), (1.1, 2.08), (2.08, 2.2)]
        )
        assert all(window.path.is_file() for window in windows)
        assert all(window.end_s - window.start_s <= 0.981 for window in windows)
