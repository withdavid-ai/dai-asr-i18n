"""Request shapes for the Voxtral 3.0 and Scribe v3 profiles (mocked HTTP, no network)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends.elevenlabs import ElevenLabsBackend
from dai_asr_i18n.inference.backends.mistral import MistralVoxtralBackend


class Response:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, value: dict):
        self.value = value

    def json(self) -> dict:
        return self.value


def _audio(path: Path) -> Path:
    sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
    return path


def _voxtral_fields(profile: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        segments = [{"text": "hello", "start": 0.0, "end": 0.4, "speaker_id": "0"}]
        return Response({"model": model, "text": "hello", "language": "en", "segments": segments})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MistralVoxtralBackend(load_run_config(profile).model, credentials={"MISTRAL_API_KEY": "x"})
    backend.transcribe(_audio(tmp_path / "audio.wav"), language="en")
    return [(name, value[1]) for name, value in captured["files"] if name != "file"]


@pytest.mark.parametrize(
    ("profile", "model"),
    [
        ("mistral-voxtral-mini-transcribe-3.0", "voxtral-mini-transcribe-3-0"),
        ("mistral-voxtral-small-transcribe-3.0", "voxtral-small-transcribe-3-0"),
    ],
)
def test_voxtral_3_sends_only_model_diarize_and_bracketed_timestamps(
    profile: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fields = _voxtral_fields(profile, model, tmp_path, monkeypatch)
    assert fields == [("model", model), ("diarize", "true"), ("timestamp_granularities[]", "segment")]


def test_voxtral_mini_2_request_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fields = _voxtral_fields("mistral-voxtral-mini-transcribe-2", "voxtral-mini-2602", tmp_path, monkeypatch)
    assert fields == [
        ("model", "voxtral-mini-2602"),
        ("diarize", "true"),
        ("temperature", "0.0"),
        ("stream", "false"),
        ("timestamp_granularities", "segment"),
    ]


def test_voxtral_rejects_unknown_timestamp_field():
    config = load_run_config("mistral-voxtral-mini-transcribe-3.0").model
    options = {**config.options, "timestamp_field": "granularity"}
    with pytest.raises(ValueError, match="timestamp_field"):
        MistralVoxtralBackend(replace(config, options=options))


def _scribe_data(language: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        words = [{"type": "word", "text": "hello", "start": 0.0, "end": 0.4, "speaker_id": "A"}]
        return Response({"text": "hello", "language_code": "eng", "words": words})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.elevenlabs.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = ElevenLabsBackend(load_run_config("elevenlabs-scribe-v3").model, credentials={"ELEVENLABS_API_KEY": "x"})
    backend.transcribe(_audio(tmp_path / "audio.wav"), language=language)
    return captured["data"]


def test_scribe_v3_sends_the_full_leaderboard_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert _scribe_data("en-US", tmp_path, monkeypatch) == {
        "model_id": "scribe_v3",
        "language_code": "eng",
        "diarize": "true",
        "timestamps_granularity": "word",
        "tag_audio_events": "false",
        "no_verbatim": "false",
        "use_multi_channel": "false",
        "use_speaker_library": "false",
        "detect_speaker_roles": "false",
        "webhook": "false",
        "file_format": "other",
        "temperature": "0.0",
        "seed": "0",
    }


@pytest.mark.parametrize(("language", "code"), [("tl", "fil"), ("zh-CN", "zho"), ("hi", "hin")])
def test_scribe_v3_maps_to_three_letter_codes(language: str, code: str, tmp_path: Path, monkeypatch):
    assert _scribe_data(language, tmp_path, monkeypatch)["language_code"] == code


def test_scribe_v3_rejects_a_language_without_a_three_letter_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="ISO 639-3"):
        _scribe_data("xx", tmp_path, monkeypatch)
