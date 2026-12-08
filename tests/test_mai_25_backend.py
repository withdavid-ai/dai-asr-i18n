from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dai_asr_i18n import model_config
from dai_asr_i18n.inference.backends.mai_25 import Mai25TranscribeBackend
from dai_asr_i18n.inference.config import load_run_config

CREDENTIALS = {"AZURE_SPEECH_KEY": "secret", "AZURE_SPEECH_ENDPOINT": "https://example.cognitiveservices.azure.com"}


class Response:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, value: dict[str, object]) -> None:
        self.value = value

    def json(self) -> dict[str, object]:
        return self.value


REPLY = {
    "durationMilliseconds": 2000,
    "combinedPhrases": [{"text": "hello world. yes"}],
    "phrases": [
        {
            "speaker": 1,
            "text": "hello world.",
            "offsetMilliseconds": 0,
            "durationMilliseconds": 1000,
            "words": [
                {"text": "hello", "offsetMilliseconds": 0, "durationMilliseconds": 400},
                {"text": "world.", "offsetMilliseconds": 500, "durationMilliseconds": 500},
            ],
        },
        {"speaker": 2, "text": "", "offsetMilliseconds": 1200, "durationMilliseconds": 100},
        {
            "speaker": 2,
            "text": "yes",
            "offsetMilliseconds": 1500,
            "durationMilliseconds": 500,
            "words": [{"text": "yes", "offsetMilliseconds": 1500, "durationMilliseconds": 500}],
        },
    ],
}


def _backend(monkeypatch: pytest.MonkeyPatch, reply: dict[str, object], calls: list[dict[str, object]]):
    def post(url: str, **kwargs: object) -> Response:
        calls.append({"url": url, **kwargs})
        return Response(reply)

    monkeypatch.setattr("dai_asr_i18n.inference.backends.mai_25.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    return Mai25TranscribeBackend(load_run_config("mai-transcribe-2.5").model, credentials=CREDENTIALS)


def _audio(tmp_path: Path) -> Path:
    path = tmp_path / "audio.flac"
    path.write_bytes(b"audio")
    return path


def test_sends_model_language_diarization_and_word_times_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    _backend(monkeypatch, REPLY, calls).transcribe(_audio(tmp_path), language="ko")

    (call,) = calls
    assert call["url"] == "https://example.cognitiveservices.azure.com/speechtotext/transcriptions:transcribe"
    assert call["params"] == {"api-version": "2025-10-15"}
    assert call["headers"] == {"Ocp-Apim-Subscription-Key": "secret"}
    assert json.loads(call["data"]["definition"]) == {
        "locales": ["ko"],
        "enhancedMode": {"enabled": True, "model": "MAI-Transcribe-2.5", "modelOptions": {"timestamps": "word"}},
        "diarization": {"enabled": True},
    }
    assert "transcribeStyle" not in call["data"]["definition"]
    assert "verbatim" not in call["data"]["definition"]


def test_tagalog_is_sent_as_fil(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    _backend(monkeypatch, REPLY, calls).transcribe(_audio(tmp_path), language="tl")
    assert json.loads(calls[0]["data"]["definition"])["locales"] == ["fil"]


def test_parses_speaker_phrases_and_skips_empty_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcript = _backend(monkeypatch, REPLY, []).transcribe(_audio(tmp_path), language="en")

    assert transcript.text == "hello world. yes"
    assert transcript.duration_s == 2.0
    assert [(s.speaker, s.text) for s in transcript.segments] == [("1", "hello world."), ("2", "yes")]
    assert [(w.text, w.start_s, w.end_s) for w in transcript.segments[0].words] == [
        ("hello", 0.0, 0.4),
        ("world.", 0.5, 1.0),
    ]
    assert "word_alignment_complete" not in transcript.metadata


def test_missing_speaker_label_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reply = {
        "combinedPhrases": [],
        "phrases": [{"text": "hi", "offsetMilliseconds": 0, "durationMilliseconds": 100}],
    }
    with pytest.raises(ValueError, match="speaker labels"):
        _backend(monkeypatch, reply, []).transcribe(_audio(tmp_path), language="en")


def test_incomplete_word_alignment_is_flagged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reply = {
        "combinedPhrases": [],
        "phrases": [
            {
                "speaker": 1,
                "text": "hello world",
                "offsetMilliseconds": 0,
                "durationMilliseconds": 1000,
                "words": [{"text": "hello", "offsetMilliseconds": 0, "durationMilliseconds": 400}],
            }
        ],
    }
    transcript = _backend(monkeypatch, reply, []).transcribe(_audio(tmp_path), language="en")
    assert transcript.metadata["word_alignment_complete"] is False


def test_rejects_a_non_azure_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    backend = _backend(monkeypatch, REPLY, [])
    backend._credentials["AZURE_SPEECH_ENDPOINT"] = "https://example.com"
    with pytest.raises(ValueError, match="Azure Speech resource"):
        backend.transcribe(_audio(tmp_path), language="en")


def test_profile_and_catalog_agree():
    profile = load_run_config("mai-transcribe-2.5")
    config = model_config("mai_transcribe_25")
    assert profile.model.model_id == config.model_id == "MAI-Transcribe-2.5"
    assert profile.channels == config.channels
    assert profile.model.options == {"api_version": "2025-10-15", "timestamps": "word"}
    assert "transcribe_style" not in config.parameters


def test_rejects_a_transcribe_style_option():
    model = load_run_config("mai-transcribe-2.5").model
    with pytest.raises(ValueError, match="unsupported"):
        Mai25TranscribeBackend(
            type(model)(**{**model.__dict__, "options": {**model.options, "transcribe_style": "verbatim"}})
        )
