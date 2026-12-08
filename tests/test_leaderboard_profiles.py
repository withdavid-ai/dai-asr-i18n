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


def _voxtral_call(
    profile: str,
    model: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    channel: str = "mono",
    language: str = "en",
    response: dict | None = None,
):
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        segments = [{"text": "hello", "start": 0.0, "end": 0.4, "speaker_id": "0"}]
        return Response(response or {"model": model, "text": "hello", "language": "en", "segments": segments})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mistral.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = MistralVoxtralBackend(load_run_config(profile).model, credentials={"MISTRAL_API_KEY": "x"})
    transcript = backend.transcribe_channel(_audio(tmp_path / "audio.wav"), language=language, channel=channel)
    return [(name, value[1]) for name, value in captured["files"] if name != "file"], transcript


def _voxtral_fields(profile: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs) -> list:
    return _voxtral_call(profile, model, tmp_path, monkeypatch, **kwargs)[0]


VOXTRAL_3 = [
    ("mistral-voxtral-mini-transcribe-3.0", "voxtral-mini-transcribe-3-0"),
    ("mistral-voxtral-small-transcribe-3.0", "voxtral-small-transcribe-3-0"),
]


@pytest.mark.parametrize(("profile", "model"), VOXTRAL_3)
def test_voxtral_3_mono_sends_model_diarize_bracketed_timestamps_and_language(
    profile: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The leaderboard's language-pinned mono request: no verbatim, which the API refuses with diarize.
    fields = _voxtral_fields(profile, model, tmp_path, monkeypatch, language="es-419")
    assert fields == [
        ("model", model),
        ("diarize", "true"),
        ("timestamp_granularities[]", "segment"),
        ("language", "es"),
    ]


@pytest.mark.parametrize(("profile", "model"), VOXTRAL_3)
@pytest.mark.parametrize("channel", ["ch1", "ch2"])
def test_voxtral_3_separated_channel_sends_model_language_and_verbatim_only(
    profile: str, model: str, channel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = {"model": model, "text": " Um, hello  there.", "language": "zh"}
    fields, transcript = _voxtral_call(
        profile, model, tmp_path, monkeypatch, channel=channel, language="zh-CN", response=raw
    )
    assert fields == [("model", model), ("language", "zh"), ("verbatim", "true")]
    # Scored on the top-level text exactly as returned, with no invented segments or timing.
    assert transcript.text == " Um, hello  there."
    assert transcript.segments == ()
    assert transcript.metadata["request"]["parameters"] == {"model": model, "language": "zh", "verbatim": "true"}


@pytest.mark.parametrize(("profile", "model"), VOXTRAL_3)
def test_voxtral_3_separated_channel_keeps_an_empty_transcript(
    profile: str, model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = {"model": model, "text": "", "language": "en"}
    _, transcript = _voxtral_call(profile, model, tmp_path, monkeypatch, channel="ch1", response=raw)
    assert transcript.text == ""


def test_voxtral_3_separated_channel_checks_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw = {"model": "voxtral-small-transcribe-3-0", "text": "hello"}
    with pytest.raises(ValueError, match="requested model"):
        _voxtral_call(
            "mistral-voxtral-mini-transcribe-3.0",
            "voxtral-mini-transcribe-3-0",
            tmp_path,
            monkeypatch,
            channel="ch1",
            response=raw,
        )


@pytest.mark.parametrize("channel", ["ch1", "mono"])
def test_voxtral_mini_2_channels_keep_one_request(channel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fields = _voxtral_fields(
        "mistral-voxtral-mini-transcribe-2", "voxtral-mini-2602", tmp_path, monkeypatch, channel=channel
    )
    assert ("verbatim", "true") not in fields and ("diarize", "true") in fields


def test_voxtral_rejects_a_non_boolean_separated_channels_verbatim():
    config = load_run_config("mistral-voxtral-mini-transcribe-3.0").model
    options = {**config.options, "separated_channels_verbatim": "yes"}
    with pytest.raises(ValueError, match="separated_channels_verbatim"):
        MistralVoxtralBackend(replace(config, options=options))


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


def _scribe_data(
    language: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    profile: str = "elevenlabs-scribe-v3",
    channel: str = "mono",
    speaker: str | None = "A",
) -> dict:
    captured: dict = {}

    def post(*args, **kwargs):
        captured.update(kwargs)
        words = [{"type": "word", "text": "hello", "start": 0.0, "end": 0.4, "speaker_id": speaker}]
        return Response({"text": "hello", "language_code": "eng", "words": words})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.elevenlabs.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = ElevenLabsBackend(load_run_config(profile).model, credentials={"ELEVENLABS_API_KEY": "x"})
    captured["transcript"] = backend.transcribe_channel(
        _audio(tmp_path / "audio.wav"), language=language, channel=channel
    )
    return captured["data"]


@pytest.mark.parametrize(
    ("profile", "model"), [("elevenlabs-scribe-v2", "scribe_v2"), ("elevenlabs-scribe-v3", "scribe_v3")]
)
@pytest.mark.parametrize("channel", ["ch1", "ch2"])
@pytest.mark.parametrize(("language", "code"), [("en-US", "en"), ("tl", "tl"), ("zh-CN", "zh")])
def test_scribe_channels_send_the_gateway_request(profile, model, channel, language, code, tmp_path, monkeypatch):
    # The ElevenLabs form LiteLLM built from the recorded gateway request: no diarize, the two-letter code as sent.
    data = _scribe_data(language, tmp_path, monkeypatch, profile=profile, channel=channel, speaker=None)
    assert data == {
        "model_id": model,
        "language_code": code,
        "temperature": "0",
        "seed": "0",
        "tag_audio_events": "false",
    }


@pytest.mark.parametrize(
    ("profile", "model"), [("elevenlabs-scribe-v2", "scribe_v2"), ("elevenlabs-scribe-v3", "scribe_v3")]
)
def test_scribe_mono_sends_the_full_leaderboard_request(
    profile, model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert _scribe_data("en-US", tmp_path, monkeypatch, profile=profile) == {
        "model_id": model,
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
