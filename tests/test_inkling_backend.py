from __future__ import annotations

import base64
import io
import shutil
import tomllib
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference.backends import inkling
from dai_asr_i18n.inference.backends.inkling import InklingOpenRouterBackend
from dai_asr_i18n.inference.config import load_run_config
from dai_asr_i18n.inference.runner import _backend_for
from dai_asr_i18n.model_configs.loader import _parse_model

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")

KEY = "test-openrouter-key"
PROMPT_EN = (
    "Transcribe this audio verbatim. The speech is in English. "
    "Output only the transcript, with no translation, summary or commentary."
)


class Response:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, value: object) -> None:
        self.value = value

    def json(self) -> object:
        return self.value


def _reply(text: str, finish_reason: str = "stop") -> dict[str, object]:
    return {
        "provider": "Together",
        "choices": [{"finish_reason": finish_reason, "message": {"role": "assistant", "content": text}}],
    }


def _stub(monkeypatch: pytest.MonkeyPatch, replies: list[dict[str, object]]) -> list[dict]:
    calls: list[dict] = []

    def post(url: str, **kwargs: object) -> Response:
        calls.append({"url": url, **kwargs})
        return Response(replies[len(calls) - 1])

    httpx = SimpleNamespace(post=post, Timeout=lambda timeout, connect: ("timeout", timeout, connect))
    monkeypatch.setattr(inkling, "require_httpx", lambda: httpx)
    return calls


def _backend() -> InklingOpenRouterBackend:
    return InklingOpenRouterBackend(
        load_run_config("inkling-openrouter").model, credentials={"OPENROUTER_API_KEY": KEY}
    )


def _noise(path: Path, seconds: float, sample_rate: int = 16000, channels: int = 1) -> np.ndarray:
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal((int(seconds * sample_rate), channels)) * 1000).astype(np.int16)
    sf.write(path, samples, sample_rate, format="FLAC", subtype="PCM_16")
    return samples


def _decoded(call: dict) -> tuple[bytes, np.ndarray, int]:
    audio = call["json"]["messages"][0]["content"][1]["input_audio"]["data"]
    wav = base64.b64decode(audio)
    samples, rate = sf.read(io.BytesIO(wav), dtype="int16")
    return wav, samples, rate


def test_inkling_sends_the_leaderboard_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch1.flac"
    samples = _noise(audio, 0.5)
    calls = _stub(monkeypatch, [_reply("  hello there \n")])

    transcript = _backend().transcribe(audio, language="en")

    [call] = calls
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"] == {"Authorization": f"Bearer {KEY}"}
    assert call["timeout"] == ("timeout", 900, 30)
    body = call["json"]
    audio_b64 = body["messages"][0]["content"][1]["input_audio"]["data"]
    assert body == {
        "model": "thinkingmachines/inkling",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_EN},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 4096,
        "reasoning": {"effort": "none"},
        "provider": {"zdr": True},
    }
    wav, uploaded, rate = _decoded(call)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert sf.info(io.BytesIO(wav)).subtype == "PCM_16"
    assert rate == 16000 and np.array_equal(uploaded, samples[:, 0])
    assert transcript.text == "hello there"
    assert transcript.language == "en"
    assert transcript.segments == ()
    assert transcript.metadata["output_capped"] is False
    assert transcript.metadata["served_by"] == "Together"
    stored = transcript.metadata["request"]["parameters"]
    assert stored["messages"] == [{"role": "user", "content": [{"type": "text", "text": PROMPT_EN}]}]
    assert KEY not in str(transcript.metadata) and audio_b64 not in str(transcript.metadata)


def test_inkling_names_the_clip_language_and_resamples_to_16k_mono(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "mono.wav"
    sf.write(audio, np.zeros((4800, 2), dtype=np.int16), 48000, subtype="PCM_16")
    calls = _stub(monkeypatch, [_reply("你好")])

    _backend().transcribe(audio, language="zh-CN")

    text = calls[0]["json"]["messages"][0]["content"][0]["text"]
    assert text == PROMPT_EN.replace("English", "Mandarin Chinese")
    _, uploaded, rate = _decoded(calls[0])
    assert rate == 16000 and uploaded.ndim == 1 and len(uploaded) == 1600


def test_inkling_keeps_a_capped_reply_and_flags_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch2.flac"
    _noise(audio, 0.2)
    _stub(monkeypatch, [_reply("la la la", finish_reason="length")])

    transcript = _backend().transcribe(audio, language="es")

    assert transcript.text == "la la la"
    assert transcript.metadata["output_capped"] is True


def test_inkling_windows_long_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch1.flac"
    _noise(audio, 10.0)
    calls = _stub(monkeypatch, [_reply(f"part{index}") for index in range(1, 5)])
    config = load_run_config("inkling-openrouter").model
    backend = InklingOpenRouterBackend(
        replace(config, options={**config.options, "max_input_s": 4.0}), credentials={"OPENROUTER_API_KEY": KEY}
    )

    transcript = backend.transcribe(audio, language="en")

    seconds = [len(_decoded(call)[1]) / 16000 for call in calls]
    assert len(seconds) == 4 and all(value <= 4.0 * 0.98 for value in seconds)
    assert sum(seconds) == pytest.approx(10.0)
    assert all(call["json"]["messages"][0]["content"][0]["text"] == PROMPT_EN for call in calls)
    assert transcript.text == "part1 part2 part3 part4"
    assert transcript.metadata["windowing"] == "audio_energy_v2"
    assert len(transcript.metadata["windows"]) == 4
    assert transcript.metadata["output_capped"] is False


def test_inkling_sends_a_clip_at_the_limit_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch1.flac"
    _noise(audio, 4.0)
    calls = _stub(monkeypatch, [_reply("whole")])
    config = load_run_config("inkling-openrouter").model
    backend = InklingOpenRouterBackend(
        replace(config, options={**config.options, "max_input_s": 4.0}), credentials={"OPENROUTER_API_KEY": KEY}
    )

    assert backend.transcribe(audio, language="en").text == "whole"
    assert len(calls) == 1


def test_inkling_rejects_bad_replies_and_languages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch1.flac"
    _noise(audio, 0.1)
    _stub(monkeypatch, [{"choices": []}, {"choices": [{"message": {"content": None}}]}])
    backend = _backend()
    with pytest.raises(ValueError, match="no choices"):
        backend.transcribe(audio, language="en")
    with pytest.raises(ValueError, match="no text content"):
        backend.transcribe(audio, language="en")
    for language in ("xx", None):
        with pytest.raises(ValueError, match="unsupported Inkling language"):
            backend.transcribe(audio, language=language)


def test_inkling_profile_validation():
    config = load_run_config("inkling-openrouter").model
    for options, message in (
        ({**config.options, "top_p": 1.0}, "unsupported"),
        ({key: value for key, value in config.options.items() if key != "max_output_length"}, "must set"),
        ({**config.options, "prompt": "Transcribe this audio."}, "language"),
        ({**config.options, "audio_format": "mp3"}, "audio_format"),
        ({**config.options, "max_output_length": 0}, "max_output_length"),
        ({**config.options, "provider_zdr": "true"}, "provider_zdr"),
        ({**config.options, "window_target_factor": 1.5}, "window_target_factor"),
    ):
        with pytest.raises(ValueError, match=message):
            InklingOpenRouterBackend(replace(config, options=options))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        InklingOpenRouterBackend(replace(config, environment=()))
    with pytest.raises(ValueError, match="model_id"):
        InklingOpenRouterBackend(replace(config, model_id="thinkingmachines/inkling:free"))
    with pytest.raises(ValueError, match="diarize"):
        InklingOpenRouterBackend(replace(config, diarizes=True))
    with pytest.raises(ValueError, match="cannot load"):
        InklingOpenRouterBackend(replace(config, backend="openai-transcription"))


def test_inkling_preflight_reports_missing_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    report = InklingOpenRouterBackend(load_run_config("inkling-openrouter").model).preflight()
    assert report["ok"] is False
    assert report["error"] == "missing required environment variables: OPENROUTER_API_KEY"


def test_inkling_runner_and_catalog_entry_match_the_profile():
    run = load_run_config("inkling-openrouter")
    assert isinstance(_backend_for(run), InklingOpenRouterBackend)
    root = resources.files("dai_asr_i18n.model_configs")
    entry = _parse_model(tomllib.loads(root.joinpath("inkling.toml").read_text()), filename="inkling.toml")
    assert entry.model_id == run.model.model_id
    assert entry.channels == run.channels == ("ch1", "ch2", "mono")
    assert (entry.transcribes, entry.diarizes) == (run.model.transcribes, run.model.diarizes) == (True, False)
    assert entry.credentials == run.model.environment
    assert set(entry.languages) == inkling.SUPPORTED_LANGUAGES
    for name in ("prompt", "temperature", "reasoning_effort", "provider_zdr", "max_input_s"):
        assert entry.parameters[name] == run.model.options[name]
    assert entry.parameters["max_tokens"] == run.model.options["max_output_length"]
