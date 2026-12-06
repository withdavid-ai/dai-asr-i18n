from __future__ import annotations

import tomllib
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest

from dai_asr_i18n.inference.backends import assemblyai as assemblyai_module
from dai_asr_i18n.inference.backends.assemblyai import (
    TRANSCRIPT_ENDPOINT,
    UPLOAD_ENDPOINT,
    AssemblyAIBackend,
)
from dai_asr_i18n.inference.backends.reson8 import ENDPOINT as RESON8_ENDPOINT
from dai_asr_i18n.inference.backends.reson8 import LANGUAGE_CODES as RESON8_LANGUAGES
from dai_asr_i18n.inference.backends.reson8 import Reson8Backend
from dai_asr_i18n.inference.config import load_run_config
from dai_asr_i18n.model_configs.loader import _parse_model

ASSEMBLYAI_KEY = "ASSEMBLYAI_TEST_KEY_VALUE"
RESON8_KEY = "RESON8_TEST_KEY_VALUE"
UPLOAD_URL = "https://cdn.assemblyai.com/upload/abc123"


class Response:
    headers: dict[str, str] = {}

    def __init__(self, value: object, status_code: int = 200) -> None:
        self.value = value
        self.status_code = status_code

    def json(self) -> object:
        return self.value


def _audio(tmp_path: Path) -> Path:
    path = tmp_path / "audio.wav"
    path.write_bytes(b"RIFFaudio")
    return path


def _completed(**overrides: object) -> dict[str, object]:
    return {
        "id": "tr-123",
        "status": "completed",
        "speech_model_used": "assemblyai-stt-3-7",
        "text": "Hello there. Hi.",
        "audio_duration": 2,
        "words": [
            {"text": "Hello", "start": 0, "end": 400, "confidence": 0.9, "speaker": "A"},
            {"text": "there.", "start": 450, "end": 900, "confidence": 0.8, "speaker": "A"},
            {"text": "Hi.", "start": 1200, "end": 1500, "confidence": 0.95, "speaker": "B"},
        ],
        **overrides,
    }


def _mock_assemblyai(monkeypatch: pytest.MonkeyPatch, polls: list[dict[str, object]]) -> dict[str, list]:
    calls: dict[str, list] = {"post": [], "get": [], "sleep": []}

    def post(url: str, **kwargs: object) -> Response:
        calls["post"].append((url, kwargs))
        if url == UPLOAD_ENDPOINT:
            return Response({"upload_url": UPLOAD_URL})
        assert url == TRANSCRIPT_ENDPOINT
        return Response({"id": "tr-123", "status": "queued"})

    def get(url: str, **kwargs: object) -> Response:
        calls["get"].append((url, kwargs))
        return Response(polls.pop(0))

    monkeypatch.setattr(
        "dai_asr_i18n.inference.backends.assemblyai.require_httpx", lambda: SimpleNamespace(post=post, get=get)
    )
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    monkeypatch.setattr("dai_asr_i18n.inference.backends.assemblyai.time.sleep", calls["sleep"].append)
    return calls


def _assemblyai_backend() -> AssemblyAIBackend:
    return AssemblyAIBackend(
        load_run_config("assemblyai-stt-3.7").model, credentials={"ASSEMBLYAI_API_KEY": ASSEMBLYAI_KEY}
    )


def _reson8_backend() -> Reson8Backend:
    return Reson8Backend(load_run_config("reson8-rumble-2").model, credentials={"RESON8_API_KEY": RESON8_KEY})


def test_assemblyai_uploads_submits_polls_and_parses_speaker_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = _mock_assemblyai(monkeypatch, [{"id": "tr-123", "status": "processing"}, _completed()])
    backend = _assemblyai_backend()
    assert backend.preflight()["ok"] is True

    transcript = backend.transcribe(_audio(tmp_path), language="en")

    upload_url, upload = calls["post"][0]
    assert upload_url == "https://api.assemblyai.com/v2/upload"
    assert upload["content"] == b"RIFFaudio"
    assert upload["headers"] == {"Authorization": ASSEMBLYAI_KEY, "Content-Type": "application/octet-stream"}
    submit_url, submit = calls["post"][1]
    assert submit_url == "https://api.assemblyai.com/v2/transcript"
    assert submit["headers"] == {"Authorization": ASSEMBLYAI_KEY}
    assert submit["json"] == {
        "audio_url": UPLOAD_URL,
        "speech_models": ["assemblyai-stt-3-7"],
        "language_code": "en",
        "speaker_labels": True,
    }
    assert [url for url, _ in calls["get"]] == ["https://api.assemblyai.com/v2/transcript/tr-123"] * 2
    assert calls["sleep"] == [5.0]

    assert transcript.text == "Hello there. Hi."
    assert transcript.language == "en"
    assert transcript.duration_s == 2.0
    assert transcript.text_by_speaker() == {"A": "Hello there.", "B": "Hi."}
    assert transcript.timed_speaker_segments() == [
        {"speaker": "A", "start_s": 0.0, "end_s": 0.9, "text": "Hello there."},
        {"speaker": "B", "start_s": 1.2, "end_s": 1.5, "text": "Hi."},
    ]
    assert transcript.segments[0].words[0].confidence == 0.9
    assert transcript.metadata["request"] == {
        "endpoint": "https://api.assemblyai.com/v2/transcript",
        "parameters": {"speech_models": ["assemblyai-stt-3-7"], "language_code": "en", "speaker_labels": True},
        "input": "upload",
    }
    rendered = str(transcript.to_dict()) + str(backend.identity)
    assert ASSEMBLYAI_KEY not in rendered
    assert UPLOAD_URL not in rendered


def test_assemblyai_refuses_languages_outside_the_model_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls = _mock_assemblyai(monkeypatch, [])
    for language in ("te", "th", "tl", "id", "bn", "ta", None):
        with pytest.raises(ValueError, match="does not support language"):
            _assemblyai_backend().transcribe(_audio(tmp_path), language=language)
    assert calls["post"] == []


def test_assemblyai_rejects_a_fallback_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _mock_assemblyai(monkeypatch, [_completed(speech_model_used="universal-2")])
    with pytest.raises(ValueError, match="not assemblyai-stt-3-7"):
        _assemblyai_backend().transcribe(_audio(tmp_path), language="fr")


def test_assemblyai_rejects_words_without_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    words = [{"text": "Hello", "start": 0, "end": 400, "confidence": 0.9}]
    _mock_assemblyai(monkeypatch, [_completed(text="Hello", words=words)])
    with pytest.raises(ValueError, match="lacks a speaker"):
        _assemblyai_backend().transcribe(_audio(tmp_path), language="en")


def test_assemblyai_rejects_text_without_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _mock_assemblyai(monkeypatch, [_completed(words=[])])
    with pytest.raises(ValueError, match="without words"):
        _assemblyai_backend().transcribe(_audio(tmp_path), language="en")


def test_assemblyai_job_error_does_not_repeat_provider_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _mock_assemblyai(monkeypatch, [{"id": "tr-123", "status": "error", "error": f"cannot download {UPLOAD_URL}"}])
    with pytest.raises(RuntimeError) as error:
        _assemblyai_backend().transcribe(_audio(tmp_path), language="en")
    assert UPLOAD_URL not in str(error.value)
    assert "tr-123" in str(error.value)


def test_assemblyai_wait_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _mock_assemblyai(monkeypatch, [{"id": "tr-123", "status": "processing"}])
    monkeypatch.setattr(assemblyai_module, "_MAX_WAIT_S", 0.0)
    with pytest.raises(TimeoutError, match="tr-123"):
        _assemblyai_backend().transcribe(_audio(tmp_path), language="en")


def test_assemblyai_rejects_an_unsafe_upload_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def post(url: str, **kwargs: object) -> Response:
        return Response({"upload_url": "http://cdn.example/upload"})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.assemblyai.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="upload_url"):
        _assemblyai_backend().transcribe(_audio(tmp_path), language="en")


def test_assemblyai_option_validation():
    config = load_run_config("assemblyai-stt-3.7").model
    with pytest.raises(ValueError, match="unsupported AssemblyAI options: punctuate"):
        AssemblyAIBackend(replace(config, options={**config.options, "punctuate": True}))
    with pytest.raises(ValueError, match="true or false"):
        AssemblyAIBackend(replace(config, options={"speaker_labels": "yes"}))
    with pytest.raises(ValueError, match="speaker_labels = true"):
        AssemblyAIBackend(replace(config, options={}))
    with pytest.raises(ValueError, match="ASSEMBLYAI_API_KEY"):
        AssemblyAIBackend(replace(config, environment=()))
    with pytest.raises(ValueError, match="only assemblyai-stt-3-7"):
        AssemblyAIBackend(replace(config, model_id="universal-2"))
    with pytest.raises(ValueError, match="cannot load backend"):
        AssemblyAIBackend(replace(config, backend="deepgram"))


def test_reson8_sends_the_raw_file_and_parses_speaker_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: list[tuple[str, dict]] = []

    def post(url: str, **kwargs: object) -> Response:
        captured.append((url, kwargs))
        return Response(
            {
                "text": "Hello there. Hi.",
                "segments": [
                    {"text": "Hello there.", "speaker_id": 0, "start_ms": 0, "duration_ms": 900},
                    {"text": " Hi.", "speaker_id": 1, "start_ms": 1200, "duration_ms": 300},
                ],
            }
        )

    monkeypatch.setattr("dai_asr_i18n.inference.backends.reson8.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = _reson8_backend()
    assert backend.preflight()["ok"] is True

    transcript = backend.transcribe(_audio(tmp_path), language="en")

    url, request = captured[0]
    assert url == "https://api.reson8.dev/v1/speech-to-text/prerecorded"
    assert request["params"] == {
        "model": "rumble-2",
        "language": "en",
        "diarize": "true",
        "include_timestamps": "true",
    }
    assert request["headers"] == {
        "Authorization": f"ApiKey {RESON8_KEY}",
        "Content-Type": "application/octet-stream",
    }
    assert request["content"] == b"RIFFaudio"
    assert transcript.text_by_speaker() == {"0": "Hello there.", "1": "Hi."}
    assert transcript.timed_speaker_segments() == [
        {"speaker": "0", "start_s": 0.0, "end_s": 0.9, "text": "Hello there."},
        {"speaker": "1", "start_s": 1.2, "end_s": 1.5, "text": " Hi."},
    ]
    assert transcript.metadata["request"] == {
        "endpoint": RESON8_ENDPOINT,
        "parameters": request["params"],
        "input": "file",
    }
    assert RESON8_KEY not in str(transcript.to_dict()) + str(backend.identity)


def test_reson8_maps_tagalog_and_refuses_telugu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: list[dict] = []

    def post(url: str, **kwargs: object) -> Response:
        captured.append(kwargs)
        return Response({"text": "", "segments": []})

    monkeypatch.setattr("dai_asr_i18n.inference.backends.reson8.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    transcript = _reson8_backend().transcribe(_audio(tmp_path), language="tl")
    assert captured[0]["params"]["language"] == "fil"
    assert transcript.text == "" and transcript.segments == ()
    with pytest.raises(ValueError, match="does not support language"):
        _reson8_backend().transcribe(_audio(tmp_path), language="te")
    assert len(captured) == 1


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"segments": []}, "lacks a transcript"),
        ({"text": "hi", "segments": [{"text": "hi", "start_ms": 0, "duration_ms": 5}]}, "speaker_id"),
        (
            {"text": "hi", "segments": [{"text": "hi", "speaker_id": True, "start_ms": 0, "duration_ms": 5}]},
            "speaker_id",
        ),
        ({"text": "hi", "segments": [{"text": "hi", "speaker_id": 0, "start_ms": -1, "duration_ms": 5}]}, "start_ms"),
        (
            {"text": "hello world", "segments": [{"text": "hello", "speaker_id": 0, "start_ms": 0, "duration_ms": 5}]},
            "cover",
        ),
    ],
)
def test_reson8_rejects_invalid_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: dict, message: str):
    monkeypatch.setattr(
        "dai_asr_i18n.inference.backends.reson8.require_httpx",
        lambda: SimpleNamespace(post=lambda *_, **__: Response(body)),
    )
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match=message):
        _reson8_backend().transcribe(_audio(tmp_path), language="en")


def test_reson8_option_validation():
    config = load_run_config("reson8-rumble-2").model
    with pytest.raises(ValueError, match="unsupported Reson8 options: filler_mode"):
        Reson8Backend(replace(config, options={**config.options, "filler_mode": "verbatim"}))
    with pytest.raises(ValueError, match="true or false"):
        Reson8Backend(replace(config, options={"diarize": "true", "include_timestamps": True}))
    with pytest.raises(ValueError, match="include_timestamps = true"):
        Reson8Backend(replace(config, options={"diarize": True}))
    with pytest.raises(ValueError, match="RESON8_API_KEY"):
        Reson8Backend(replace(config, environment=()))
    with pytest.raises(ValueError, match="cannot load backend"):
        Reson8Backend(replace(config, backend="deepgram"))


@pytest.mark.parametrize(
    ("profile", "backend_class", "variable"),
    [
        ("assemblyai-stt-3.7", AssemblyAIBackend, "ASSEMBLYAI_API_KEY"),
        ("reson8-rumble-2", Reson8Backend, "RESON8_API_KEY"),
    ],
)
def test_preflight_reports_missing_credentials(
    monkeypatch: pytest.MonkeyPatch, profile: str, backend_class: type, variable: str
):
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    report = backend_class(load_run_config(profile).model).preflight()
    assert report["ok"] is False
    assert report["error"] == f"missing required environment variables: {variable}"


@pytest.mark.parametrize(
    ("key", "profile", "languages"),
    [
        ("assemblyai_stt37", "assemblyai-stt-3.7", assemblyai_module.SUPPORTED_LANGUAGES),
        ("reson8_rumble_2", "reson8-rumble-2", frozenset(RESON8_LANGUAGES)),
    ],
)
def test_model_config_entries_parse_and_match_run_profiles(key: str, profile: str, languages: frozenset[str]):
    root = resources.files("dai_asr_i18n.model_configs")
    entry = _parse_model(tomllib.loads(root.joinpath(f"{key}.toml").read_text()), filename=f"{key}.toml")
    run = load_run_config(profile)
    assert entry.key == key
    assert entry.model_id == run.model.model_id
    assert entry.channels == run.channels == ("ch1", "ch2", "mono")
    assert (entry.transcribes, entry.diarizes) == (run.model.transcribes, run.model.diarizes) == (True, True)
    assert entry.credentials == run.model.environment
    assert set(entry.languages) == languages
