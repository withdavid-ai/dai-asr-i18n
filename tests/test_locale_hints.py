"""Locale hints as the leaderboard sent them (approved-locales-v1): on ASR bench v1 (redo) clips, which carried a
benchmark locale, and not on v2 clips, which did not."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_hosted_inference import Response
from test_inference import FakeBackend, _dataset

from dai_asr_i18n.datasets.models import SELECTION_FILENAME
from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends.gemini import GeminiTranscribeBackend
from dai_asr_i18n.inference.runner import run_inference


def _set_row(dataset: Path, language: str, metadata: dict) -> None:
    path = dataset / SELECTION_FILENAME
    row = json.loads(path.read_text())
    row["language"] = language
    row["metadata"].update(metadata)
    path.write_text(json.dumps(row) + "\n")


def _gpt_transcribe():
    base = load_run_config("openai-gpt-4o-transcribe-diarize")
    return replace(base, channels=("ch1",), model=replace(base.model, model_id="gpt-transcribe", diarizes=False))


def _gemini():
    return replace(load_run_config("gemini-transcribe-3.5"), channels=("ch1",))


@pytest.mark.parametrize("config", [_gpt_transcribe, _gemini])
@pytest.mark.parametrize(("version", "expected"), [("v1", "zh-cn"), (None, "zh-cn"), ("v2", "zh")])
def test_locale_hint_follows_the_clip_version(config, version, expected, tmp_path: Path):
    dataset = _dataset(tmp_path / "data")
    _set_row(dataset, "zh", {"locale": "zh-CN", **({"version": version} if version else {})})
    backend = FakeBackend()
    run_inference(dataset, config(), tmp_path / "run", backend=backend)
    assert backend.calls == [("ch1.wav", expected)]


def test_other_models_get_the_bare_language(tmp_path: Path):
    dataset = _dataset(tmp_path / "data")
    _set_row(dataset, "zh", {"locale": "zh-CN", "version": "v1"})
    backend = FakeBackend()
    config = replace(load_run_config("mai-transcribe-2"), channels=("ch1",))
    run_inference(dataset, config, tmp_path / "run", backend=backend)
    assert backend.calls == [("ch1.wav", "zh")]


def _gemini_language_codes(language: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"audio")
    sent: dict = {}

    class Files:
        def upload(self, **_: object):
            return SimpleNamespace(name="files/1", uri="gemini://files/1", state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str):
            return None

    class Client:
        files = Files()

        def close(self):
            return None

    def post(*_: object, **kwargs: object) -> Response:
        sent.update(kwargs)
        return Response({"status": "completed", "output_text": "", "steps": []})

    monkeypatch.setattr(
        "dai_asr_i18n.inference.backends.gemini._google_genai", lambda: SimpleNamespace(Client=lambda **_: Client())
    )
    monkeypatch.setattr("dai_asr_i18n.inference.backends.gemini.require_httpx", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = GeminiTranscribeBackend(
        load_run_config("gemini-transcribe-3.5").model, credentials={"GEMINI_API_KEY": "x"}
    )
    try:
        backend.transcribe(audio, language=language)
    except ValueError:
        if not sent:
            raise
    found: list = []

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "language_codes":
                    found.append(item)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(sent)
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize(
    ("language", "codes"),
    [
        # v1 (redo) requests: the approved locale in Gemini's spelling (recorded: en-US, cmn-Hans-CN).
        ("en-us", ["en-US"]),
        ("zh-cn", ["cmn-Hans-CN"]),
        ("tl-ph", ["fil-PH"]),
        ("es-419", ["es-419"]),
        ("pt-br", ["pt-BR"]),
        # v2 requests: the bare code (recorded: en, ko).
        ("en", ["en"]),
        ("ko", ["ko"]),
        ("zh", ["cmn"]),
        ("tl", ["fil"]),
    ],
)
def test_gemini_sends_the_recorded_language_codes(language, codes, tmp_path, monkeypatch):
    assert _gemini_language_codes(language, tmp_path, monkeypatch) == codes


def test_gemini_rejects_an_unapproved_locale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="approved benchmark locale"):
        _gemini_language_codes("es-es", tmp_path, monkeypatch)
