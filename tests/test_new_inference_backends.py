from __future__ import annotations

import importlib.metadata
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends import _qwen_runtime as qwen_runtime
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


def _fake_qwen(monkeypatch: pytest.MonkeyPatch, *, finish_reason: str = "stop", versions: dict | None = None) -> dict:
    """The author toolkit's vLLM wrapper, recording what the backend asks of it."""

    calls: dict = {"generate": 0}

    class Llm:
        def collective_rpc(self, name, timeout):
            calls["rpc"] = name
            return [{"encoder_backend": "FLASH_ATTN"}]

        def generate(self, *args, **kwargs):
            calls["generate"] += 1
            completion = SimpleNamespace(
                finish_reason=finish_reason, stop_reason=None, token_ids=[1, 2, 3], text="language English<asr_text>hi"
            )
            return [SimpleNamespace(finished=True, outputs=[completion])]

    class Model:
        sampling_params = "greedy"

        @classmethod
        def LLM(cls, **kwargs):  # noqa: N802 - the author's constructor name
            calls["llm"] = kwargs
            model = cls()
            model.model = Llm()
            return model

        def transcribe(self, audio, language):
            calls["transcribe"] = {"audio": audio, "language": language}
            self.model.generate([audio])
            return [SimpleNamespace(text="hi", language="English")]

    pinned = {**qwen_runtime.PACKAGES, **(versions or {})}
    real_version = importlib.metadata.version
    monkeypatch.setattr("importlib.metadata.version", lambda name: pinned.get(name) or real_version(name))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), version=SimpleNamespace(cuda="12.8")),
    )
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=Model))
    monkeypatch.setitem(
        sys.modules, "qwen_asr.inference.utils", SimpleNamespace(parse_asr_output=lambda raw: ("English", "partial"))
    )
    monkeypatch.setenv("DAI_ASR_I18N_QWEN_MODEL_PATH", "/models/pinned")
    return calls


def test_qwen_sends_the_whole_file_to_the_leaderboard_vllm_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = _fake_qwen(monkeypatch)
    backend = Qwen3AsrBackend(load_run_config("qwen3-asr-1.7b").model)
    assert backend.preflight()["ok"] is True
    assert "llm" not in calls
    # 300 s: windowed runs cut this; the leaderboard's runtime sends it in one request.
    audio = _audio(tmp_path / "long.wav", duration_s=300.0)

    result = backend.transcribe(audio, language="en")

    assert calls["llm"] == {
        "model": "/models/pinned",
        "dtype": "bfloat16",
        "max_new_tokens": None,
        "max_model_len": 65536,
        "max_num_batched_tokens": 65536,
        "max_inference_batch_size": 1,
        "gpu_memory_utilization": 0.8,
        "worker_extension_cls": "dai_asr_i18n.inference.backends._qwen_runtime.QwenWorkerExtension",
    }
    assert calls["rpc"] == "inspect_qwen_runtime"
    assert calls["transcribe"] == {"audio": str(audio), "language": None}
    assert calls["generate"] == 1
    assert result.text == "hi"
    assert result.metadata["detected_language"] == "English"
    assert result.metadata["generation"]["finish_reason"] == "stop"
    assert result.metadata["runtime"]["version"] == "qwen-vllm-whole-v1"


def test_qwen_limit_hit_fails_and_keeps_the_partial_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _fake_qwen(monkeypatch, finish_reason="length")
    backend = Qwen3AsrBackend(load_run_config("qwen3-asr-1.7b").model)

    with pytest.raises(qwen_runtime.QwenGenerationLimitError, match="finish_reason=length") as failure:
        backend.transcribe(_audio(tmp_path / "loop.wav"), language="en")

    assert failure.value.partial_text == "partial"
    assert failure.value.record["output_tokens"] == 3


def test_qwen_refuses_a_runtime_other_than_the_leaderboards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = _fake_qwen(monkeypatch, versions={"qwen-asr": "0.0.6"})
    backend = Qwen3AsrBackend(load_run_config("qwen3-asr-1.7b").model)

    assert backend.preflight()["ok"] is False
    with pytest.raises(RuntimeError, match="package drift"):
        backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    assert "llm" not in calls


def test_qwen_refuses_audio_over_the_toolkit_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = _fake_qwen(monkeypatch)
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(1_000 * 1_201, dtype=np.float32), 1_000, subtype="PCM_16")

    with pytest.raises(ValueError, match=r"\(0, 1200.0\] seconds"):
        Qwen3AsrBackend(load_run_config("qwen3-asr-1.7b").model).transcribe(path, language="en")
    assert "llm" not in calls


def test_qwen_downloads_the_configured_revision_when_no_local_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = _fake_qwen(monkeypatch)
    monkeypatch.delenv("DAI_ASR_I18N_QWEN_MODEL_PATH")

    def snapshot_download(model_id, *, revision):
        calls["snapshot"] = (model_id, revision)
        return "/cache/qwen-pinned"

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    config = load_run_config("qwen3-asr-1.7b").model

    Qwen3AsrBackend(config).transcribe(_audio(tmp_path / "audio.wav"), language="en")

    assert calls["snapshot"] == ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")
    assert calls["llm"]["model"] == "/cache/qwen-pinned"


def test_qwen_runtime_check_rejects_an_attention_fallback():
    with pytest.raises(RuntimeError, match="fell back"):
        qwen_runtime.validate_attention({"encoder_backend": "FLASH_ATTN", "layer_backends": ["FLASH_ATTN", "SDPA"]})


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
