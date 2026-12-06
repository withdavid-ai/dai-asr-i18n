"""Amazon Nova 2 Sonic user-speech transcription over Bedrock's bidirectional stream.

Nova Sonic is a speech-to-speech model; this backend keeps only its FINAL transcript of the user's
speech and discards the spoken reply. Each session gets an empty system prompt and one clip's audio,
streamed as 16 kHz mono PCM16 at real-time pace. ``amazon.nova-2-sonic-v1:0`` does not pin weights,
and the regions serve different models: the leaderboard run used us-west-2, so that is the only
region this backend accepts. A real-time session must fit Nova's 8-minute connection limit with setup
and drain, so audio longer than ``max_input_s`` is split on silence and each window is its own session.

Credentials come from the standard AWS chain (environment variables, shared profile, SSO or role).

https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-sonic.html
https://docs.aws.amazon.com/nova/latest/nova2-userguide/sonic-input-events.html
https://docs.aws.amazon.com/nova/latest/nova2-userguide/sonic-output-events.html
"""

from __future__ import annotations

import asyncio
import base64
import importlib.metadata
import json
import logging
import math
import time
import uuid
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

import soundfile as sf

from dai_asr_i18n.inference.backends.hosted import HostedBackend
from dai_asr_i18n.inference.base import Transcript
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.windowing import planned_audio_windows, stitch_transcripts

MODEL_ID = "amazon.nova-2-sonic-v1:0"
REGION = "us-west-2"
SUPPORTED_LANGUAGES = frozenset({"en", "fr", "it", "de", "es", "pt", "hi"})
# Bedrock's default quota is 20 concurrent sessions per account and region.
MAX_CONCURRENCY = 20
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
BYTES_PER_SECOND = SAMPLE_RATE * 2
DRAIN_TIMEOUT_S = 30.0
IDLE_TIMEOUT_S = 4.0
CLOSE_TIMEOUT_S = 10.0
INFERENCE_CONFIGURATION = {"maxTokens": 1024, "topP": 0.9, "temperature": 0.0}
TURN_DETECTION_CONFIGURATION = {"endpointingSensitivity": "MEDIUM"}
SYSTEM_PROMPT = ""
_OPTIONS = {"region", "stream_speed", "max_input_s", "window_target_factor", "session_timeout_s"}
_INSTALL = 'Nova Sonic inference requires: pip install "dai-asr-i18n[aws]" (Python 3.12 or later)'
_SESSION_SLOTS = BoundedSemaphore(MAX_CONCURRENCY)
logger = logging.getLogger(__name__)


def _require_aws():
    try:
        import aws_sdk_bedrock_runtime  # noqa: F401
        import boto3
        import smithy_aws_core  # noqa: F401
        import smithy_http  # noqa: F401
    except ImportError as error:
        raise ValueError(_INSTALL) from error
    return boto3


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _pcm16k(audio_path: Path) -> bytes:
    """Only convert the format the API requires: 16 kHz mono signed PCM16 little-endian."""

    try:
        import numpy as np
        import soxr
    except ImportError as error:
        raise ValueError(_INSTALL) from error
    with sf.SoundFile(audio_path) as audio:
        if audio.samplerate == SAMPLE_RATE and audio.channels == 1 and audio.subtype == "PCM_16":
            # Keep already compatible samples exactly, including digital silence.
            return audio.read(dtype="int16").astype("<i2").tobytes()
        samples = audio.read(dtype="float32", always_2d=True).mean(axis=1)
        if audio.samplerate != SAMPLE_RATE:
            samples = soxr.resample(samples, audio.samplerate, SAMPLE_RATE, quality="HQ")
    if not np.isfinite(samples).all():
        raise ValueError("Nova Sonic audio contains non-finite samples")
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


def _event(name: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"event": {name: body}}


def start_events(prompt: str, system: str) -> list[dict[str, Any]]:
    return [
        _event(
            "sessionStart",
            {
                "inferenceConfiguration": dict(INFERENCE_CONFIGURATION),
                "turnDetectionConfiguration": dict(TURN_DETECTION_CONFIGURATION),
            },
        ),
        _event(
            "promptStart",
            {
                "promptName": prompt,
                "textOutputConfiguration": {"mediaType": "text/plain"},
                # The protocol requires audio output even though this backend discards it.
                "audioOutputConfiguration": {
                    "mediaType": "audio/lpcm",
                    "sampleRateHertz": SAMPLE_RATE,
                    "sampleSizeBits": 16,
                    "channelCount": 1,
                    "voiceId": "matthew",
                    "encoding": "base64",
                    "audioType": "SPEECH",
                },
            },
        ),
        _event(
            "contentStart",
            {
                "promptName": prompt,
                "contentName": system,
                "type": "TEXT",
                "interactive": False,
                "role": "SYSTEM",
                "textInputConfiguration": {"mediaType": "text/plain"},
            },
        ),
        _event("textInput", {"promptName": prompt, "contentName": system, "content": SYSTEM_PROMPT}),
        _event("contentEnd", {"promptName": prompt, "contentName": system}),
    ]


def audio_start_event(prompt: str, content: str) -> dict[str, Any]:
    return _event(
        "contentStart",
        {
            "promptName": prompt,
            "contentName": content,
            "type": "AUDIO",
            "interactive": True,
            "role": "USER",
            "audioInputConfiguration": {
                "mediaType": "audio/lpcm",
                "sampleRateHertz": SAMPLE_RATE,
                "sampleSizeBits": 16,
                "channelCount": 1,
                "audioType": "SPEECH",
                "encoding": "base64",
            },
        },
    )


def transcript_text(events: list[dict[str, Any]]) -> str:
    """Keep only FINAL USER text, preserving every fragment's characters.

    Text events within a content block are deltas, so they are concatenated directly. Separate
    content blocks are joined with a newline, without stripping, normalizing or deduplicating.
    The API supplies neither word timing nor speaker labels.
    """

    contents: dict[str, list[str]] = {}
    unfinished: set[str] = set()
    for event in events:
        if "contentStart" in event:
            content = event["contentStart"]
            stage = json.loads(content.get("additionalModelFields") or "{}").get("generationStage")
            if content.get("role") == "USER" and content.get("type") == "TEXT" and stage == "FINAL":
                contents[content["contentId"]] = []
                unfinished.add(content["contentId"])
        elif "textOutput" in event:
            content = event["textOutput"]
            if content.get("contentId") in contents:
                contents[content["contentId"]].append(content["content"])
        elif "contentEnd" in event:
            unfinished.discard(event["contentEnd"].get("contentId"))
    if unfinished:
        raise ValueError("Nova Sonic ended with incomplete USER transcript content")
    return "\n".join("".join(parts) for parts in contents.values())


class _TranscriptionSession:
    def __init__(self, client: Any, *, stream_speed: float, timeout_s: float) -> None:
        self.client = client
        self.stream_speed = stream_speed
        self.timeout_s = timeout_s
        self.prompt = str(uuid.uuid4())
        self.audio_name = str(uuid.uuid4())
        self.stream: Any = None
        self.events: list[dict[str, Any]] = []
        self.last_event = time.monotonic()

    async def _open(self) -> None:
        from aws_sdk_bedrock_runtime.client import InvokeModelWithBidirectionalStreamOperationInput

        self.stream = await self.client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=MODEL_ID),
        )

    async def _send(self, event: dict[str, Any]) -> None:
        from aws_sdk_bedrock_runtime.models import (
            BidirectionalInputPayloadPart,
            InvokeModelWithBidirectionalStreamInputChunk,
        )

        await self.stream.input_stream.send(
            InvokeModelWithBidirectionalStreamInputChunk(
                value=BidirectionalInputPayloadPart(bytes_=json.dumps(event).encode("utf-8")),
            )
        )

    async def _receive(self) -> None:
        from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamOutputChunk

        _, output = await self.stream.await_output()
        while (chunk := await output.receive()) is not None:
            if not isinstance(chunk, InvokeModelWithBidirectionalStreamOutputChunk):
                raise RuntimeError(f"Nova Sonic stream error: {type(chunk).__name__}")
            event = json.loads(chunk.value.bytes_.decode("utf-8"))["event"]
            self.last_event = time.monotonic()
            if "audioOutput" not in event:
                self.events.append(event)

    @staticmethod
    def _check_receiver(receiver: asyncio.Task) -> None:
        if receiver.done():
            receiver.result()  # Raise a service error before reporting a premature end of stream.
            raise RuntimeError("Nova Sonic closed the output stream before all audio was sent")

    async def _stream_audio(self, pcm: bytes, receiver: asyncio.Task) -> None:
        start = time.monotonic()
        frame_bytes = FRAME_SAMPLES * 2
        for offset in range(0, len(pcm), frame_bytes):
            self._check_receiver(receiver)
            frame = pcm[offset : offset + frame_bytes]
            await self._send(
                _event(
                    "audioInput",
                    {
                        "promptName": self.prompt,
                        "contentName": self.audio_name,
                        "content": base64.b64encode(frame).decode("ascii"),
                    },
                )
            )
            delay = start + (offset + len(frame)) / BYTES_PER_SECOND / self.stream_speed - time.monotonic()
            await asyncio.sleep(max(0, delay))
        self._check_receiver(receiver)

    async def _drain(self, receiver: asyncio.Task) -> None:
        # Start the idle clock after contentEnd, even if the audio ended in silence.
        start = time.monotonic()
        while time.monotonic() - start < DRAIN_TIMEOUT_S:
            if receiver.done():
                receiver.result()
                return
            if time.monotonic() - max(start, self.last_event) >= IDLE_TIMEOUT_S:
                return
            await asyncio.sleep(0.1)

    async def run(self, pcm: bytes) -> list[dict[str, Any]]:
        async with asyncio.timeout(self.timeout_s):
            await self._open()
            receiver = asyncio.create_task(self._receive())
            input_closed = False
            try:
                for event in start_events(self.prompt, str(uuid.uuid4())):
                    await self._send(event)
                await self._send(audio_start_event(self.prompt, self.audio_name))
                await self._stream_audio(pcm, receiver)
                # End the original audio explicitly instead of appending synthetic silence.
                await self._send(_event("contentEnd", {"promptName": self.prompt, "contentName": self.audio_name}))
                await self._drain(receiver)
                await self._send(_event("promptEnd", {"promptName": self.prompt}))
                await self._send(_event("sessionEnd", {}))
                await self.stream.input_stream.close()
                input_closed = True
                # A timeout is an error, never a successful partial transcript.
                await asyncio.wait_for(asyncio.shield(receiver), timeout=CLOSE_TIMEOUT_S)
                return self.events
            finally:
                if not input_closed:
                    try:
                        await asyncio.wait_for(self.stream.input_stream.close(), timeout=CLOSE_TIMEOUT_S)
                    except Exception:  # noqa: BLE001 - keep the original stream failure
                        logger.debug("Nova Sonic input cleanup failed", exc_info=True)
                if not receiver.done():
                    receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)


async def _run_session(
    credentials: Any, region: str, pcm: bytes, *, stream_speed: float, timeout_s: float
) -> list[dict[str, Any]]:
    from aws_sdk_bedrock_runtime.client import AsyncBedrockRuntimeClient
    from aws_sdk_bedrock_runtime.config import AsyncBedrockRuntimeConfig
    from smithy_aws_core.identity import AWSCredentialsIdentity
    from smithy_aws_core.identity.static import StaticCredentialsResolver
    from smithy_http.aio.crt import AWSCRTHTTPClient

    # Freeze per session so role/SSO credentials refresh between windows of a long recording.
    frozen = credentials.get_frozen_credentials()
    transport = AWSCRTHTTPClient()
    try:
        config = await AsyncBedrockRuntimeConfig.resolve(
            region=region,
            endpoint_uri=f"https://bedrock-runtime.{region}.amazonaws.com",
            aws_credentials_identity_resolver=StaticCredentialsResolver(
                AWSCredentialsIdentity(
                    access_key_id=frozen.access_key,
                    secret_access_key=frozen.secret_key,
                    session_token=frozen.token,
                )
            ),
            transport=transport,
        )
        client = AsyncBedrockRuntimeClient(config=config)
        return await _TranscriptionSession(client, stream_speed=stream_speed, timeout_s=timeout_s).run(pcm)
    finally:
        await transport.close()


def _positive(options: dict[str, Any], name: str, default: float) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Nova Sonic {name} must be a positive number")
    return float(value)


class NovaSonicBackend(HostedBackend):
    provider = "Amazon"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "nova-sonic":
            raise ValueError(f"NovaSonicBackend cannot load backend {config.backend!r}")
        if config.model_id != MODEL_ID:
            raise ValueError(f"Nova Sonic model_id must be {MODEL_ID}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Nova Sonic options: {', '.join(sorted(unknown))}")
        if config.diarizes:
            raise ValueError("Nova Sonic does not diarize; set diarizes = false")
        if config.options.get("region") != REGION:
            raise ValueError(f"Nova Sonic region must be {REGION}, the region of the leaderboard run")
        self.stream_speed = _positive(config.options, "stream_speed", 1.0)
        self.max_input_s = _positive(config.options, "max_input_s", 400.0)
        self.window_target_factor = _positive(config.options, "window_target_factor", 0.98)
        self.session_timeout_s = _positive(config.options, "session_timeout_s", 470.0)
        if self.window_target_factor > 1:
            raise ValueError("Nova Sonic window_target_factor must be at most 1")
        # Nova closes a connection after 8 minutes; real-time audio plus setup and drain must fit.
        if self.max_input_s / self.stream_speed >= self.session_timeout_s or self.session_timeout_s > 480:
            raise ValueError("Nova Sonic sessions must fit max_input_s, at stream_speed, within 480 seconds")

    @property
    def identity(self) -> dict[str, object]:
        return {
            **super().identity,
            "backend_version": _version("aws-sdk-bedrock-runtime"),
            "region": self.config.options["region"],
        }

    def _credentials_chain(self):
        boto3 = _require_aws()
        session = boto3.Session()
        credentials = session.get_credentials()
        if credentials is None:
            raise ValueError("missing AWS credentials; configure the standard AWS credential chain")
        return credentials

    def preflight(self) -> dict[str, object]:
        try:
            self._credentials_chain()
        except ValueError as error:
            return {"ok": False, "error": str(error), "identity": self.identity}
        return {"ok": True, "error": None, "identity": self.identity}

    def _transcribe_one(self, audio_path: Path, credentials: Any) -> tuple[str, float]:
        pcm = _pcm16k(audio_path)
        if not pcm:
            raise ValueError("Nova Sonic requires nonempty audio")
        duration_s = len(pcm) / BYTES_PER_SECOND
        if duration_s > self.max_input_s:
            raise ValueError(f"{duration_s:.1f} s of audio is over Nova Sonic's {self.max_input_s:.0f} s session input")
        with _SESSION_SLOTS:
            events = asyncio.run(
                _run_session(
                    credentials,
                    self.config.options["region"],
                    pcm,
                    stream_speed=self.stream_speed,
                    timeout_s=self.session_timeout_s,
                )
            )
        return transcript_text(events), duration_s

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        code = language.split("-")[0].lower() if language else None
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported Nova Sonic language: {code!r}")
        credentials = self._credentials_chain()
        request = {
            "model_id": MODEL_ID,
            "region": self.config.options["region"],
            "system_prompt": SYSTEM_PROMPT,
            "language_hint": None,
            "stream_speed": self.stream_speed,
            "sample_rate_hz": SAMPLE_RATE,
            "frame_samples": FRAME_SAMPLES,
            "session_start": start_events("", "")[0]["event"]["sessionStart"],
            "max_input_s": self.max_input_s,
        }
        # The language is checked, never sent: Nova Sonic takes no language parameter.
        if sf.info(audio_path).duration <= self.max_input_s:
            text, duration_s = self._transcribe_one(audio_path, credentials)
            return Transcript(
                text=text,
                language=code,
                duration_s=duration_s,
                metadata={"request": request},
            )
        with planned_audio_windows(
            audio_path, max_input_s=self.max_input_s, target_factor=self.window_target_factor
        ) as windows:
            results = []
            for window in windows:
                text, duration_s = self._transcribe_one(window.path, credentials)
                results.append((window, Transcript(text=text, language=code, duration_s=duration_s)))
        stitched = stitch_transcripts(results, language=code)
        return Transcript(
            text=stitched.text,
            language=code,
            duration_s=stitched.duration_s,
            metadata={**stitched.metadata, "request": request},
        )


__all__ = ["NovaSonicBackend"]
