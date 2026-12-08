"""pyannoteAI Precision-3 + Parakeet: the job request, the parsing of a job response, no network."""

from __future__ import annotations

import tomllib
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest

from dai_asr_i18n.evaluation import connector
from dai_asr_i18n.inference.backends.pyannote import (
    DIARIZE_ENDPOINT,
    JOBS_ENDPOINT,
    MEDIA_ENDPOINT,
    TRANSCRIPTION_LANGUAGES,
    PyannoteApiBackend,
)
from dai_asr_i18n.inference.config import load_run_config
from dai_asr_i18n.inference.runner import _backend_for
from dai_asr_i18n.model_configs.loader import _parse_model

PROFILE = "pyannote-precision-3-parakeet"


class Response:
    headers: dict[str, str] = {}

    def __init__(self, value: dict[str, object], status_code: int = 200) -> None:
        self.value = value
        self.status_code = status_code

    def json(self) -> dict[str, object]:
        return self.value


# The shape of a succeeded job: Precision-3 turns, and Parakeet words and turns labelled with its speakers.
# The two speakers overlap at 1.2-1.4 s, so the turns list "yes" after "how are you" while the words do not.
JOB = {
    "jobId": "job-123",
    "status": "succeeded",
    "output": {
        "diarization": [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.4},
            {"speaker": "SPEAKER_01", "start": 1.2, "end": 2.0},
            {"speaker": "SPEAKER_00", "start": 2.5, "end": 3.0},
        ],
        "wordLevelTranscription": [
            {"start": 0.1, "end": 0.4, "text": "hello", "speaker": "SPEAKER_00"},
            {"start": 0.5, "end": 0.7, "text": "how", "speaker": "SPEAKER_00"},
            {"start": 1.2, "end": 1.3, "text": "yes", "speaker": "SPEAKER_01"},
            {"start": 1.3, "end": 1.4, "text": "are", "speaker": "SPEAKER_00"},
            {"start": 1.4, "end": 1.6, "text": "you", "speaker": "SPEAKER_00"},
            {"start": 2.6, "end": 2.9, "text": "fine", "speaker": "SPEAKER_00"},
        ],
        "turnLevelTranscription": [
            {"start": 0.1, "end": 1.6, "text": "hello how are you", "speaker": "SPEAKER_00"},
            {"start": 1.2, "end": 1.3, "text": "yes", "speaker": "SPEAKER_01"},
            {"start": 2.6, "end": 2.9, "text": "fine", "speaker": "SPEAKER_00"},
        ],
    },
}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: dict, language: str | None = "es"):
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"audio")
    requests: list[tuple[str, str, dict[str, object]]] = []
    statuses = [{"jobId": "job-123", "status": "running"}, job]

    def request(method: str, url: str, **kwargs: object) -> Response:
        requests.append((method, url, kwargs))
        if url == MEDIA_ENDPOINT:
            return Response({"url": "https://uploads.example/audio?signature=redacted"}, status_code=201)
        if url == DIARIZE_ENDPOINT:
            return Response({"jobId": "job-123", "status": "created"})
        assert (method, url) == ("GET", f"{JOBS_ENDPOINT}/job-123")
        return Response(statuses.pop(0))

    httpx = SimpleNamespace(request=request, put=lambda *_, **__: Response({}))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.pyannote.require_httpx", lambda: httpx)
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    monkeypatch.setattr("dai_asr_i18n.inference.backends.pyannote.uuid.uuid4", lambda: SimpleNamespace(hex="obj"))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.pyannote.time.sleep", lambda _: None)
    backend = PyannoteApiBackend(load_run_config(PROFILE).model, credentials={"PYANNOTE_API_KEY": "secret"})
    return backend.transcribe(audio, language=language), requests


def test_profile_sends_the_leaderboard_job_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcript, requests = _run(tmp_path, monkeypatch, JOB)

    submitted = [kwargs["json"] for method, url, kwargs in requests if url == DIARIZE_ENDPOINT]
    # Exactly these fields: no language, speaker count, sensitivities, `exclusive` or confidence flags.
    assert submitted == [
        {
            "url": "media://dai-asr-i18n/obj",
            "model": "precision-3",
            "transcription": True,
            "transcriptionConfig": {"model": "parakeet-tdt-0.6b-v3"},
        }
    ]
    assert transcript.metadata["request"] == {
        "endpoint": DIARIZE_ENDPOINT,
        "model": "precision-3",
        "parameters": {"transcription": True, "transcriptionConfig": {"model": "parakeet-tdt-0.6b-v3"}},
        "input": "temporary-media",
    }
    assert "secret" not in str(transcript.metadata)


def test_job_words_become_the_transcript_and_speaker_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcript, _ = _run(tmp_path, monkeypatch, JOB)

    # Word order, not turn order: the leaderboard scored the words.
    assert transcript.text == "hello how yes are you fine"
    assert transcript.language == "es"
    assert [(s.speaker, s.text, s.start_s, s.end_s) for s in transcript.segments] == [
        ("SPEAKER_00", "hello how", 0.1, 0.7),
        ("SPEAKER_01", "yes", 1.2, 1.3),
        ("SPEAKER_00", "are you fine", 1.3, 2.9),
    ]
    assert all(word.speaker == segment.speaker for segment in transcript.segments for word in segment.words)
    assert transcript.text_by_speaker() == {"SPEAKER_00": "hello how are you fine", "SPEAKER_01": "yes"}
    assert transcript.metadata["job_id"] == "job-123"
    assert [(d["speaker"], d["start_s"], d["end_s"]) for d in transcript.metadata["diarization"]] == [
        ("SPEAKER_00", 0.0, 1.4),
        ("SPEAKER_01", 1.2, 2.0),
        ("SPEAKER_00", 2.5, 3.0),
    ]
    assert transcript.duration_s == 3.0


def test_mixed_audio_diarization_reads_the_speaker_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    transcript, _ = _run(tmp_path, monkeypatch, JOB)
    model = load_run_config(PROFILE).model
    seen = {}
    real_blob = connector._blob

    def blob(transcript, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(connector, "_blob", blob)
    monkeypatch.setattr(connector, "score_sample", lambda *_, **__: {})
    monkeypatch.setattr(connector, "reference_from_clip", lambda _: None)
    connector.score_connector_output(None, transcript, "mono", model)
    assert seen["word_activity"] is True

    scored = real_blob(transcript, diarizes=True, word_activity=True)
    assert scored["activity_source"] == "speaker_words"
    assert len(scored["words"]) == 6
    assert "provider_meta" not in scored

    diarize_only = load_run_config("pyannote-precision-3").model
    connector.score_connector_output(None, transcript, "mono", diarize_only)
    assert seen["word_activity"] is False


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda out: out.update(turnLevelTranscription=out["turnLevelTranscription"][:2]), "tokens differ"),
        (lambda out: out["wordLevelTranscription"][0].pop("speaker"), "word 0 lacks a speaker"),
        (lambda out: out["wordLevelTranscription"][1].update(start=1.0, end=0.9), "word 1 has invalid timing"),
        (lambda out: out.pop("wordLevelTranscription"), "lacks wordLevelTranscription"),
        (lambda out: out.pop("diarization"), "lacks diarization output"),
    ],
)
def test_malformed_job_output_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change, message):
    job = {**JOB, "output": {key: [dict(item) for item in value] for key, value in JOB["output"].items()}}
    change(job["output"])
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, monkeypatch, job)


def test_language_outside_parakeet_is_refused_before_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="does not cover 'ja'"):
        _run(tmp_path, monkeypatch, JOB, language="ja")


def test_profile_and_catalog_entry_agree():
    run = load_run_config(PROFILE)
    root = resources.files("dai_asr_i18n.model_configs")
    key = "pyannote_precision3_parakeet"
    entry = _parse_model(tomllib.loads(root.joinpath(f"{key}.toml").read_text()), filename=f"{key}.toml")

    assert isinstance(_backend_for(run), PyannoteApiBackend)
    assert entry.model_id == run.model.model_id == "precision-3"
    assert entry.channels == run.channels == ("ch1", "ch2", "mono")
    assert (entry.transcribes, entry.diarizes) == (run.model.transcribes, run.model.diarizes) == (True, True)
    assert entry.credentials == run.model.environment == ("PYANNOTE_API_KEY",)
    assert set(entry.languages) == TRANSCRIPTION_LANGUAGES
    assert entry.parameters["transcription_model"] == run.model.options["transcriptionConfig"]["model"]


def test_transcription_options_are_validated():
    config = load_run_config(PROFILE).model
    with pytest.raises(ValueError, match="transcription = true"):
        PyannoteApiBackend(replace(config, options={**config.options, "transcription": False}))
    with pytest.raises(ValueError, match="transcriptionConfig must name only a model"):
        PyannoteApiBackend(replace(config, options={**config.options, "transcriptionConfig": {"model": "other"}}))
    with pytest.raises(ValueError, match="transcriptionConfig must name only a model"):
        PyannoteApiBackend(
            replace(
                config,
                options={**config.options, "transcriptionConfig": {"model": "parakeet-tdt-0.6b-v3", "x": 1}},
            )
        )
    diarize_only = load_run_config("pyannote-precision-3").model
    with pytest.raises(ValueError, match="take no transcriptionConfig"):
        PyannoteApiBackend(
            replace(diarize_only, options={**diarize_only.options, "transcriptionConfig": {"model": "x"}})
        )
