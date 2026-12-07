"""Amazon Transcribe request shapes (stubbed boto3 and transcript download, no network)."""

from __future__ import annotations

import io
import sys
import tomllib
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference.backends import aws_transcribe
from dai_asr_i18n.inference.backends.aws_transcribe import AwsTranscribeBackend
from dai_asr_i18n.inference.config import load_run_config
from dai_asr_i18n.inference.runner import _backend_for
from dai_asr_i18n.languages import BENCHMARK_LANGUAGES
from dai_asr_i18n.model_configs.loader import _parse_model

BUCKET = "my-transcribe-bucket"
TRANSCRIPT_URI = "https://s3.us-east-2.amazonaws.com/aws-transcribe-us-east-2-prod/job.json"


def _item(content: str, start: float, end: float, speaker: str | None = None) -> dict:
    item = {
        "type": "pronunciation",
        "start_time": str(start),
        "end_time": str(end),
        "alternatives": [{"content": content, "confidence": "0.9"}],
    }
    if speaker is not None:
        item["speaker_label"] = speaker
    return item


def _punctuation(content: str) -> dict:
    return {"type": "punctuation", "alternatives": [{"content": content, "confidence": "0.0"}]}


def _result(items: list[dict], text: str = "Hello there. Hi.", language_code: str = "en-US") -> dict:
    return {"results": {"language_code": language_code, "transcripts": [{"transcript": text}], "items": items}}


SPEAKER_ITEMS = [
    _item("Hello", 0.0, 0.4, "spk_0"),
    _item("there", 0.45, 0.9, "spk_0"),
    _punctuation("."),
    _item("Hi", 1.2, 1.5, "spk_1"),
    _punctuation("."),
]


class FakeAws:
    """Records every boto3 call; jobs complete after one IN_PROGRESS poll."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, result: dict, *, status: str = "COMPLETED") -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.regions: list[str | None] = []
        self.result = result
        self.status = status
        self.polls = 0
        self.uploaded: bytes | None = None
        boto3 = ModuleType("boto3")
        boto3.Session = self._session  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "boto3", boto3)
        monkeypatch.setattr(aws_transcribe.time, "sleep", lambda _: None)
        monkeypatch.setattr(aws_transcribe, "_download", self._download)

    def _session(self, region_name: str | None = None) -> SimpleNamespace:
        self.regions.append(region_name)
        return SimpleNamespace(client=self._client, get_credentials=lambda: object())

    def _client(self, service: str) -> SimpleNamespace:
        def record(operation: str, response: object = None):
            def call(**kwargs):
                self.calls.append((service, operation, kwargs))
                if operation == "put_object":
                    self.uploaded = kwargs["Body"]
                return response() if callable(response) else response

            return call

        if service == "s3":
            return SimpleNamespace(put_object=record("put_object"), delete_object=record("delete_object"))
        return SimpleNamespace(
            start_transcription_job=record("start_transcription_job", {}),
            get_transcription_job=record("get_transcription_job", self._job),
            delete_transcription_job=record("delete_transcription_job", {}),
        )

    def _job(self) -> dict:
        self.polls += 1
        if self.polls == 1:
            return {"TranscriptionJob": {"TranscriptionJobStatus": "IN_PROGRESS"}}
        job = {"TranscriptionJobStatus": self.status, "FailureReason": "bad audio"}
        job["Transcript"] = {"TranscriptFileUri": TRANSCRIPT_URI}
        return {"TranscriptionJob": job}

    def _download(self, uri: str) -> dict:
        assert uri == TRANSCRIPT_URI
        return self.result

    def operations(self) -> list[tuple[str, str]]:
        return [(service, operation) for service, operation, _ in self.calls]

    def start_request(self) -> dict:
        [request] = [kwargs for _, operation, kwargs in self.calls if operation == "start_transcription_job"]
        return request


def _backend() -> AwsTranscribeBackend:
    return AwsTranscribeBackend(load_run_config("aws-transcribe").model, credentials={"AWS_TRANSCRIBE_BUCKET": BUCKET})


def _flac(tmp_path: Path) -> Path:
    path = tmp_path / "ch1.flac"
    sf.write(path, (np.arange(1600) % 100).astype(np.int16), 16000, subtype="PCM_16")
    return path


def test_mono_request_asks_for_speaker_labels_and_returns_speaker_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    aws = FakeAws(monkeypatch, _result(SPEAKER_ITEMS))
    transcript = _backend().transcribe_channel(_flac(tmp_path), language="en", channel="mono")

    request = aws.start_request()
    job_name = request["TranscriptionJobName"]
    assert job_name.startswith("dai-asr-i18n-")
    assert request == {
        "TranscriptionJobName": job_name,
        "LanguageCode": "en-US",
        "Media": {"MediaFileUri": f"s3://{BUCKET}/dai-asr-i18n/transcribe-input/{job_name}.wav"},
        "MediaFormat": "wav",
        "Settings": {"ShowSpeakerLabels": True, "MaxSpeakerLabels": 10},
    }
    assert aws.regions == ["us-east-2"]
    assert aws.operations() == [
        ("s3", "put_object"),
        ("transcribe", "start_transcription_job"),
        ("transcribe", "get_transcription_job"),
        ("transcribe", "get_transcription_job"),
        ("transcribe", "delete_transcription_job"),
        ("s3", "delete_object"),
    ]
    put = aws.calls[0][2]
    assert (put["Bucket"], put["Key"], put["ContentType"]) == (
        BUCKET,
        f"dai-asr-i18n/transcribe-input/{job_name}.wav",
        "audio/wav",
    )
    assert sf.info(io.BytesIO(aws.uploaded)).format == "WAV"
    assert sf.info(io.BytesIO(aws.uploaded)).subtype == "PCM_16"

    assert transcript.text == "Hello there. Hi."
    assert [(s.speaker, s.text, s.start_s, s.end_s) for s in transcript.segments] == [
        ("spk_0", "Hello there.", 0.0, 0.9),
        ("spk_1", "Hi.", 1.2, 1.5),
    ]
    assert transcript.metadata["request"] == {
        "region": "us-east-2",
        "LanguageCode": "en-US",
        "MediaFormat": "wav",
        "Settings": {"ShowSpeakerLabels": True, "MaxSpeakerLabels": 10},
    }
    assert BUCKET not in str(transcript.metadata)


@pytest.mark.parametrize("channel", ["ch1", "ch2"])
def test_physical_channel_request_has_no_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, channel: str):
    items = [_item("Bonjour", 0.0, 0.5), _punctuation(".")]
    aws = FakeAws(monkeypatch, _result(items, text="Bonjour.", language_code="fr-FR"))
    transcript = _backend().transcribe_channel(_flac(tmp_path), language="fr", channel=channel)

    request = aws.start_request()
    assert set(request) == {"TranscriptionJobName", "LanguageCode", "Media", "MediaFormat"}
    assert (request["LanguageCode"], request["MediaFormat"]) == ("fr-FR", "wav")
    assert transcript.text == "Bonjour."
    assert transcript.text_by_speaker() == {}
    assert transcript.metadata["request"]["Settings"] == {}


def test_every_benchmark_language_is_pinned_to_the_leaderboard_code():
    assert set(aws_transcribe.LANGUAGE_CODES) == set(BENCHMARK_LANGUAGES)
    assert aws_transcribe.LANGUAGE_CODES == {
        "en": "en-US", "es": "es-US", "fr": "fr-FR", "de": "de-DE", "it": "it-IT", "pt": "pt-BR",
        "ja": "ja-JP", "ko": "ko-KR", "zh": "zh-CN", "hi": "hi-IN", "ar": "ar-SA", "ru": "ru-RU",
        "tl": "tl-PH", "vi": "vi-VN", "id": "id-ID", "tr": "tr-TR", "ta": "ta-IN", "te": "te-IN",
        "th": "th-TH", "bn": "bn-IN", "mr": "mr-IN",
    }  # fmt: skip


def test_unsupported_language_is_refused_before_any_aws_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    aws = FakeAws(monkeypatch, _result([]))
    with pytest.raises(ValueError, match="no language code"):
        _backend().transcribe_channel(_flac(tmp_path), language="sw", channel="mono")
    assert aws.calls == []


def test_mono_word_without_speaker_label_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    FakeAws(monkeypatch, _result([_item("Hello", 0.0, 0.4)], text="Hello"))
    with pytest.raises(ValueError, match="speaker_label"):
        _backend().transcribe_channel(_flac(tmp_path), language="en", channel="mono")


def test_failed_job_is_deleted_with_its_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    aws = FakeAws(monkeypatch, _result([]), status="FAILED")
    with pytest.raises(RuntimeError, match="bad audio"):
        _backend().transcribe_channel(_flac(tmp_path), language="en", channel="ch1")
    assert aws.operations()[-2:] == [("transcribe", "delete_transcription_job"), ("s3", "delete_object")]


def test_speaker_turns_join_no_space_scripts_without_spaces():
    words = aws_transcribe.parse_transcript(
        _result([_item("你好", 0.0, 0.4, "spk_0"), _item("世界", 0.4, 0.8, "spk_0"), _item("OK", 0.9, 1.0, "spk_0")]),
        speaker_labels=True,
    )[1]
    assert [segment.text for segment in aws_transcribe.speaker_turns(words)] == ["你好世界 OK"]


def test_runner_selects_backend_and_option_validation():
    config = load_run_config("aws-transcribe")
    assert isinstance(_backend_for(config), AwsTranscribeBackend)
    model = config.model
    for change, message in (
        ({"options": {**model.options, "language_identification": True}}, "unsupported"),
        ({"options": {**model.options, "region": "east"}}, "region"),
        ({"options": {**model.options, "max_speaker_labels": 4}}, "max_speaker_labels"),
        ({"environment": ()}, "AWS_TRANSCRIBE_BUCKET"),
        ({"model_id": "transcribe"}, "model_id"),
        ({"backend": "deepgram"}, "cannot load backend"),
    ):
        with pytest.raises(ValueError, match=message):
            AwsTranscribeBackend(replace(model, **change))


def test_preflight_reports_missing_sdk_credentials_and_bucket(monkeypatch: pytest.MonkeyPatch):
    model = load_run_config("aws-transcribe").model
    monkeypatch.delenv("AWS_TRANSCRIBE_BUCKET", raising=False)
    monkeypatch.setitem(sys.modules, "boto3", None)
    report = AwsTranscribeBackend(model).preflight()
    assert report["ok"] is False and 'pip install "dai-asr-i18n[aws]"' in report["error"]

    boto3 = ModuleType("boto3")
    boto3.Session = lambda: SimpleNamespace(get_credentials=lambda: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    report = AwsTranscribeBackend(model).preflight()
    assert report["ok"] is False and "AWS credentials" in report["error"]

    boto3.Session = lambda: SimpleNamespace(get_credentials=lambda: object())  # type: ignore[attr-defined]
    report = AwsTranscribeBackend(model).preflight()
    assert report["error"] == "missing required environment variables: AWS_TRANSCRIBE_BUCKET"
    monkeypatch.setenv("AWS_TRANSCRIBE_BUCKET", BUCKET)
    assert AwsTranscribeBackend(model).preflight()["ok"] is True


def test_model_config_entry_matches_run_profile():
    root = resources.files("dai_asr_i18n.model_configs")
    entry = _parse_model(
        tomllib.loads(root.joinpath("aws_transcribe.toml").read_text()), filename="aws_transcribe.toml"
    )
    run = load_run_config("aws-transcribe")
    assert entry.key == "aws_transcribe"
    assert entry.model_id == run.model.model_id
    assert entry.channels == run.channels == ("ch1", "ch2", "mono")
    assert (entry.transcribes, entry.diarizes) == (run.model.transcribes, run.model.diarizes) == (True, True)
    assert entry.credentials == run.model.environment
    assert set(entry.languages) == aws_transcribe.SUPPORTED_LANGUAGES
    assert entry.parameters["region"] == run.model.options["region"]
