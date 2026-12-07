from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference.backends import nova_sonic
from dai_asr_i18n.inference.backends.azure_speech import VERBATIM_PROMPT, AzureLlmSpeechBackend
from dai_asr_i18n.inference.backends.nova_sonic import NovaSonicBackend, transcript_text
from dai_asr_i18n.inference.config import load_run_config

AZURE_CREDENTIALS = {
    "AZURE_SPEECH_KEY": "secret",
    "AZURE_SPEECH_ENDPOINT": "https://example.cognitiveservices.azure.com",
}


class Response:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, value: dict[str, object]) -> None:
        self.value = value

    def json(self) -> dict[str, object]:
        return self.value


def _flac(path: Path, seconds: float, sample_rate: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(int(seconds * sample_rate)) * 1000).astype(np.int16)
    sf.write(path, samples, sample_rate, format="FLAC", subtype="PCM_16")
    return samples


def _azure(monkeypatch: pytest.MonkeyPatch, response: dict[str, object]) -> tuple[AzureLlmSpeechBackend, list[dict]]:
    calls: list[dict] = []

    def post(url: str, **kwargs: object) -> Response:
        calls.append({"url": url, **kwargs})
        return Response(response)

    monkeypatch.setattr(
        "dai_asr_i18n.inference.backends.azure_speech.require_httpx", lambda: SimpleNamespace(post=post)
    )
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    backend = AzureLlmSpeechBackend(
        load_run_config("azure-llm-speech-verbatim-prompt").model, credentials=AZURE_CREDENTIALS
    )
    return backend, calls


AZURE_RESPONSE = {
    "durationMilliseconds": 2000,
    "combinedPhrases": [{"text": "hello there. hi"}],
    "phrases": [
        {
            "speaker": 1,
            "text": "hello there.",
            "offsetMilliseconds": 0,
            "durationMilliseconds": 900,
            "confidence": 0.8,
            "words": [
                {"text": "hello", "offsetMilliseconds": 0, "durationMilliseconds": 400},
                {"text": "there", "offsetMilliseconds": 450, "durationMilliseconds": 450},
            ],
        },
        {"speaker": 2, "text": "", "offsetMilliseconds": 900, "durationMilliseconds": 100, "words": []},
        {
            "speaker": 2,
            "text": "hi",
            "offsetMilliseconds": 1000,
            "durationMilliseconds": 500,
            "words": [{"text": "hi", "offsetMilliseconds": 1000, "durationMilliseconds": 500}],
        },
    ],
}


def test_azure_sends_the_leaderboard_request_as_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "ch1.flac"
    samples = _flac(audio, 0.5)
    backend, calls = _azure(monkeypatch, AZURE_RESPONSE)

    transcript = backend.transcribe(audio, language="en")

    [call] = calls
    assert call["url"] == "https://example.cognitiveservices.azure.com/speechtotext/transcriptions:transcribe"
    assert call["params"] == {"api-version": "2025-10-15"}
    assert call["headers"] == {"Ocp-Apim-Subscription-Key": "secret"}
    assert call["timeout"] == 300
    assert json.loads(call["data"]["definition"]) == {
        "locales": ["en-US"],
        "enhancedMode": {
            "enabled": True,
            "task": "transcribe",
            "prompt": ["Transcribe verbatim, including all filler words and disfluencies"],
        },
        "diarization": {"enabled": True},
    }
    name, payload, media_type = call["files"]["audio"]
    assert (name, media_type) == ("audio.wav", "audio/wav")
    uploaded, rate = sf.read(io.BytesIO(payload), dtype="int16")
    assert rate == 16000 and np.array_equal(uploaded, samples)
    assert transcript.metadata["request"]["parameters"]["enhancedMode"]["prompt"] == [VERBATIM_PROMPT]
    assert "secret" not in str(transcript.metadata)
    assert "example.cognitiveservices.azure.com" not in str(transcript.metadata)


def test_azure_parses_speaker_phrases_and_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "mono.wav"
    sf.write(audio, np.zeros(1600, dtype=np.int16), 16000, subtype="PCM_16")
    backend, calls = _azure(monkeypatch, AZURE_RESPONSE)

    transcript = backend.transcribe(audio, language="en")

    assert calls[0]["files"]["audio"][1] == audio.read_bytes()
    assert transcript.text == "hello there. hi"
    assert transcript.text_by_speaker() == {"1": "hello there.", "2": "hi"}
    assert [(s.speaker, s.start_s, s.end_s) for s in transcript.segments] == [("1", 0.0, 0.9), ("2", 1.0, 1.5)]
    assert [(w.text, w.start_s, w.end_s, w.speaker) for w in transcript.segments[0].words] == [
        ("hello", 0.0, 0.4, "1"),
        ("there", 0.45, 0.9, "1"),
    ]
    assert transcript.segments[0].words[0].confidence == 0.8
    assert transcript.duration_s == 2.0
    assert "word_alignment_complete" not in transcript.metadata


def test_azure_rejects_phrases_without_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "mono.wav"
    sf.write(audio, np.zeros(160, dtype=np.int16), 16000, subtype="PCM_16")
    response = {
        "combinedPhrases": [{"text": "hi"}],
        "phrases": [{"text": "hi", "offsetMilliseconds": 0, "durationMilliseconds": 10}],
    }
    backend, _ = _azure(monkeypatch, response)
    with pytest.raises(ValueError, match="speaker labels"):
        backend.transcribe(audio, language="en")


def test_azure_locale_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    audio = tmp_path / "mono.wav"
    sf.write(audio, np.zeros(160, dtype=np.int16), 16000, subtype="PCM_16")
    backend, calls = _azure(monkeypatch, {"combinedPhrases": [], "phrases": []})

    backend.transcribe(audio, language="es")
    backend.transcribe(audio, language="tl")
    assert json.loads(calls[0]["data"]["definition"])["locales"] == ["es-MX"]
    assert "locales" not in json.loads(calls[1]["data"]["definition"])
    with pytest.raises(ValueError, match="unsupported Azure LLM Speech language"):
        backend.transcribe(audio, language="bn")
    assert len(calls) == 2


def test_azure_option_and_endpoint_validation(tmp_path: Path):
    config = load_run_config("azure-llm-speech-verbatim-prompt").model
    for options, message in (
        ({**config.options, "api_version": "2024-11-15"}, "api_version"),
        ({**config.options, "temperature": 0}, "unsupported"),
        ({**config.options, "task": "translate"}, "task"),
        ({**config.options, "prompt": " "}, "prompt"),
    ):
        with pytest.raises(ValueError, match=message):
            AzureLlmSpeechBackend(replace(config, options=options))
    with pytest.raises(ValueError, match="AZURE_SPEECH_KEY"):
        AzureLlmSpeechBackend(replace(config, environment=()))
    with pytest.raises(ValueError, match="diarizes"):
        AzureLlmSpeechBackend(replace(config, diarizes=False))
    with pytest.raises(ValueError, match="cannot load"):
        AzureLlmSpeechBackend(replace(config, backend="mai-transcribe"))
    backend = AzureLlmSpeechBackend(
        config, credentials={**AZURE_CREDENTIALS, "AZURE_SPEECH_ENDPOINT": "https://attacker.example.com"}
    )
    with pytest.raises(ValueError, match="AZURE_SPEECH_ENDPOINT"):
        backend._endpoint()


def test_azure_preflight_reports_missing_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_ENDPOINT", raising=False)
    monkeypatch.setattr("dai_asr_i18n.inference.backends.hosted.require_httpx", lambda: SimpleNamespace())
    report = AzureLlmSpeechBackend(load_run_config("azure-llm-speech-verbatim-prompt").model).preflight()
    assert report["ok"] is False
    assert report["error"] == "missing required environment variables: AZURE_SPEECH_KEY, AZURE_SPEECH_ENDPOINT"


# --- Nova 2 Sonic ---------------------------------------------------------------------------------


def _stub_aws(monkeypatch: pytest.MonkeyPatch, credentials: object | None) -> list[object]:
    """Stub boto3 and the Bedrock SDK modules; returns the list that records sent input chunks."""

    sent: list[object] = []
    boto3 = ModuleType("boto3")
    boto3.Session = lambda: SimpleNamespace(get_credentials=lambda: credentials)  # type: ignore[attr-defined]
    client = ModuleType("aws_sdk_bedrock_runtime.client")
    client.InvokeModelWithBidirectionalStreamOperationInput = (  # type: ignore[attr-defined]
        lambda model_id: SimpleNamespace(model_id=model_id)
    )
    models = ModuleType("aws_sdk_bedrock_runtime.models")
    models.BidirectionalInputPayloadPart = lambda bytes_: SimpleNamespace(bytes_=bytes_)  # type: ignore[attr-defined]
    models.InvokeModelWithBidirectionalStreamInputChunk = (  # type: ignore[attr-defined]
        lambda value: SimpleNamespace(value=value)
    )

    class OutputChunk:
        def __init__(self, event: dict) -> None:
            self.value = SimpleNamespace(bytes_=json.dumps({"event": event}).encode())

    models.InvokeModelWithBidirectionalStreamOutputChunk = OutputChunk  # type: ignore[attr-defined]
    for name, module in {
        "boto3": boto3,
        "aws_sdk_bedrock_runtime": ModuleType("aws_sdk_bedrock_runtime"),
        "aws_sdk_bedrock_runtime.client": client,
        "aws_sdk_bedrock_runtime.models": models,
        "smithy_aws_core": ModuleType("smithy_aws_core"),
        "smithy_http": ModuleType("smithy_http"),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return sent


CREDENTIALS = SimpleNamespace(
    get_frozen_credentials=lambda: SimpleNamespace(access_key="AK", secret_key="SK", token=None)
)


def _final_user_events(content_id: str, *parts: str) -> list[dict]:
    return [
        {
            "contentStart": {
                "contentId": content_id,
                "role": "USER",
                "type": "TEXT",
                "additionalModelFields": '{"generationStage":"FINAL"}',
            }
        },
        *({"textOutput": {"contentId": content_id, "content": part}} for part in parts),
        {"contentEnd": {"contentId": content_id}},
    ]


def test_nova_session_sends_the_leaderboard_event_sequence(monkeypatch: pytest.MonkeyPatch):
    _stub_aws(monkeypatch, CREDENTIALS)
    monkeypatch.setattr(nova_sonic, "IDLE_TIMEOUT_S", 0.0)
    sent: list[dict] = []
    closed = asyncio.Event()
    replies = [
        {"contentStart": {"contentId": "a", "role": "ASSISTANT", "type": "TEXT"}},
        {"audioOutput": {"content": "AAAA"}},
        *_final_user_events("u1", "hello", " there"),
    ]

    class Output:
        async def receive(self):
            if replies:
                return sys.modules["aws_sdk_bedrock_runtime.models"].InvokeModelWithBidirectionalStreamOutputChunk(
                    replies.pop(0)
                )
            await closed.wait()
            return None

    class InputStream:
        async def send(self, chunk) -> None:
            sent.append(json.loads(chunk.value.bytes_))

        async def close(self) -> None:
            closed.set()

    class Stream:
        input_stream = InputStream()

        async def await_output(self):
            return None, Output()

    opened: list[str] = []

    class Client:
        async def invoke_model_with_bidirectional_stream(self, request):
            opened.append(request.model_id)
            return Stream()

    pcm = bytes(range(256)) * 9  # 2304 bytes: four full 1024-byte frames and one partial
    session = nova_sonic._TranscriptionSession(Client(), stream_speed=1000.0, timeout_s=30.0)
    events = asyncio.run(session.run(pcm))

    assert opened == ["amazon.nova-2-sonic-v1:0"]
    names = [next(iter(event["event"])) for event in sent]
    assert names == [
        "sessionStart",
        "promptStart",
        "contentStart",
        "textInput",
        "contentEnd",
        "contentStart",
        "audioInput",
        "audioInput",
        "audioInput",
        "contentEnd",
        "promptEnd",
        "sessionEnd",
    ]
    assert sent[0]["event"]["sessionStart"] == {
        "inferenceConfiguration": {"maxTokens": 1024, "topP": 0.9, "temperature": 0.0},
        "turnDetectionConfiguration": {"endpointingSensitivity": "MEDIUM"},
    }
    assert sent[1]["event"]["promptStart"]["audioOutputConfiguration"]["voiceId"] == "matthew"
    system = sent[2]["event"]["contentStart"]
    assert (system["role"], system["type"], system["interactive"]) == ("SYSTEM", "TEXT", False)
    assert sent[3]["event"]["textInput"]["content"] == ""
    audio = sent[5]["event"]["contentStart"]
    assert (audio["role"], audio["type"], audio["interactive"]) == ("USER", "AUDIO", True)
    assert audio["audioInputConfiguration"] == {
        "mediaType": "audio/lpcm",
        "sampleRateHertz": 16000,
        "sampleSizeBits": 16,
        "channelCount": 1,
        "audioType": "SPEECH",
        "encoding": "base64",
    }
    frames = [base64.b64decode(event["event"]["audioInput"]["content"]) for event in sent[6:9]]
    assert [len(frame) for frame in frames] == [1024, 1024, 256]
    assert b"".join(frames) == pcm
    assert {event["event"]["audioInput"]["contentName"] for event in sent[6:9]} == {audio["contentName"]}
    assert sent[9]["event"]["contentEnd"]["contentName"] == audio["contentName"]
    assert not any("audioOutput" in event for event in events)
    assert transcript_text(events) == "hello there"


def test_nova_transcript_keeps_only_final_user_text():
    events = [
        *_final_user_events("u1", "un", " deux"),
        {
            "contentStart": {
                "contentId": "s1",
                "role": "USER",
                "type": "TEXT",
                "additionalModelFields": '{"generationStage":"SPECULATIVE"}',
            }
        },
        {"textOutput": {"contentId": "s1", "content": "ignored"}},
        {"contentEnd": {"contentId": "s1"}},
        {"contentStart": {"contentId": "a1", "role": "ASSISTANT", "type": "TEXT"}},
        {"textOutput": {"contentId": "a1", "content": "reply"}},
        *_final_user_events("u2", " trois "),
    ]
    assert transcript_text(events) == "un deux\n trois "
    with pytest.raises(ValueError, match="incomplete"):
        transcript_text(_final_user_events("u3", "x")[:-1])


def test_nova_backend_streams_whole_clip_in_us_west_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stub_aws(monkeypatch, CREDENTIALS)
    monkeypatch.setenv("AWS_REGION", "us-east-2")  # never decides the endpoint
    audio = tmp_path / "ch1.flac"
    samples = _flac(audio, 2.0)
    sessions: list[dict] = []

    async def run_session(credentials, region, pcm, *, stream_speed, timeout_s):
        sessions.append({"region": region, "pcm": pcm, "speed": stream_speed, "timeout": timeout_s})
        return _final_user_events("u1", "bonjour")

    monkeypatch.setattr(nova_sonic, "_run_session", run_session)
    backend = NovaSonicBackend(load_run_config("amazon-nova-2-sonic").model)

    transcript = backend.transcribe(audio, language="fr")

    [session] = sessions
    assert (session["region"], session["speed"], session["timeout"]) == ("us-west-2", 1.0, 470.0)
    assert session["pcm"] == samples.astype("<i2").tobytes()
    assert transcript.text == "bonjour"
    assert transcript.segments == ()
    assert transcript.duration_s == 2.0
    request = transcript.metadata["request"]
    assert request["model_id"] == "amazon.nova-2-sonic-v1:0"
    assert request["language_hint"] is None and request["system_prompt"] == ""
    assert backend.identity["region"] == "us-west-2"


def test_nova_backend_resamples_to_16k_mono(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stub_aws(monkeypatch, CREDENTIALS)
    audio = tmp_path / "ch1.wav"
    sf.write(audio, np.zeros((8000, 2), dtype=np.float32), 8000, subtype="FLOAT")
    lengths: list[int] = []

    async def run_session(credentials, region, pcm, *, stream_speed, timeout_s):
        lengths.append(len(pcm))
        return []

    monkeypatch.setattr(nova_sonic, "_run_session", run_session)
    NovaSonicBackend(load_run_config("amazon-nova-2-sonic").model).transcribe(audio, language="en")
    assert lengths == [16000 * 2]


def test_nova_backend_windows_long_clips_into_separate_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stub_aws(monkeypatch, CREDENTIALS)
    audio = tmp_path / "ch1.flac"
    _flac(audio, 10.0)
    seconds: list[float] = []

    async def run_session(credentials, region, pcm, *, stream_speed, timeout_s):
        seconds.append(len(pcm) / nova_sonic.BYTES_PER_SECOND)
        return _final_user_events("u", f"part{len(seconds)}")

    monkeypatch.setattr(nova_sonic, "_run_session", run_session)
    config = load_run_config("amazon-nova-2-sonic").model
    backend = NovaSonicBackend(replace(config, options={**config.options, "max_input_s": 4.0}))

    transcript = backend.transcribe(audio, language="en")

    assert len(seconds) == 4 and all(value <= 4.0 for value in seconds)
    assert sum(seconds) == pytest.approx(10.0)
    assert transcript.text == "part1 part2 part3 part4"
    assert transcript.metadata["windowing"] == "audio_energy_v2"
    assert transcript.metadata["request"]["max_input_s"] == 4.0


def test_nova_rejects_unsupported_language_before_any_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _stub_aws(monkeypatch, CREDENTIALS)
    audio = tmp_path / "ch1.flac"
    _flac(audio, 0.1)

    async def run_session(*_: object, **__: object):
        raise AssertionError("no session for an unsupported language")

    monkeypatch.setattr(nova_sonic, "_run_session", run_session)
    with pytest.raises(ValueError, match="unsupported Nova Sonic language"):
        NovaSonicBackend(load_run_config("amazon-nova-2-sonic").model).transcribe(audio, language="ja")


def test_nova_option_validation():
    config = load_run_config("amazon-nova-2-sonic").model
    for change, message in (
        ({"options": {**config.options, "region": "us-east-1"}}, "region must be us-west-2"),
        ({"options": {**config.options, "voice": "x"}}, "unsupported"),
        ({"options": {**config.options, "stream_speed": 0}}, "stream_speed"),
        ({"options": {**config.options, "max_input_s": 480.0}}, "within 480 seconds"),
        ({"options": {**config.options, "window_target_factor": 1.5}}, "window_target_factor"),
        ({"diarizes": True}, "does not diarize"),
        ({"model_id": "amazon.nova-sonic-v1:0"}, "model_id"),
    ):
        with pytest.raises(ValueError, match=message):
            NovaSonicBackend(replace(config, **change))


def test_nova_preflight_reports_missing_credentials_and_sdk(monkeypatch: pytest.MonkeyPatch):
    config = load_run_config("amazon-nova-2-sonic").model
    _stub_aws(monkeypatch, None)
    report = NovaSonicBackend(config).preflight()
    assert report["ok"] is False and "AWS credentials" in report["error"]

    monkeypatch.setitem(sys.modules, "aws_sdk_bedrock_runtime", None)
    report = NovaSonicBackend(config).preflight()
    assert report["ok"] is False and 'pip install "dai-asr-i18n[aws]"' in report["error"]

    _stub_aws(monkeypatch, CREDENTIALS)
    assert NovaSonicBackend(config).preflight()["ok"] is True
