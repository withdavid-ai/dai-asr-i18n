"""Inkling (Thinking Machines Lab) through OpenRouter chat completions, as plain ASR.

Inkling is an open-weights multimodal model (https://huggingface.co/thinkingmachines/inkling). Its model card
asks for WAV audio sampled at 16 kHz and publishes no transcription prompt or sampling guidance. OpenRouter
serves it only through chat completions, with audio as a base64 ``input_audio`` part.

Each request is one user message: a prompt that names the clip's language (a hint, not a translation
instruction), then the clip as 16 kHz mono 16-bit WAV. The run profile sets the prompt and the sampling and
routing fields; ``max_output_length`` is sent as ``max_tokens``. The leaderboard run used ``temperature = 0``,
reasoning off, ``max_tokens = 4096`` and ``provider = {"zdr": true}``, so only zero-data-retention endpoints
may serve it; OpenRouter refuses the request rather than route elsewhere if none can.

The only zero-data-retention endpoint refuses audio over about 175 s, so clips longer than ``max_input_s``
(165 s) are split on silence and the window transcripts joined. At temperature 0 Inkling sometimes repeats
one token until the output limit; ``max_tokens`` caps that, and a capped reply is kept as the model's
transcript with ``output_capped`` set, so the loop is scored rather than dropped.

The reply text is the transcript, with no word timing or speakers.

https://openrouter.ai/docs/api/reference/overview
https://openrouter.ai/docs/guides/features/multimodal/audio
"""

from __future__ import annotations

import base64
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx
from dai_asr_i18n.inference.base import Transcript
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.windowing import planned_audio_windows, stitch_transcripts

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODEL_ID = "thinkingmachines/inkling"
API_KEY = "OPENROUTER_API_KEY"
SAMPLE_RATE = 16000
# The benchmark languages, named in English in the prompt.
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mr": "Marathi",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Mandarin Chinese",
}
SUPPORTED_LANGUAGES = frozenset(LANGUAGE_NAMES)
_OPTIONS = {
    "prompt",
    "audio_format",
    "temperature",
    "max_output_length",
    "reasoning_effort",
    "provider_zdr",
    "max_input_s",
    "window_target_factor",
}
_REQUIRED = _OPTIONS - {"window_target_factor"}
_CONNECT_TIMEOUT_S = 30
_TIMEOUT_S = 900


def _wav16k(audio_path: Path) -> bytes:
    """Transcode to mono 16-bit 16 kHz WAV, as the leaderboard run did.

    ffmpeg writes to a real file, not a pipe: on a pipe it cannot seek back to fill in the RIFF and data
    chunk sizes, and the serving endpoint rejects that header.
    """

    with tempfile.TemporaryDirectory(prefix="dai-asr-i18n-inkling-") as directory:
        output = Path(directory) / "audio.wav"
        try:
            process = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-c:a",
                    "pcm_s16le",
                    "-map_metadata",
                    "-1",
                    "-f",
                    "wav",
                    str(output),
                ],
                capture_output=True,
                timeout=600,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f"ffmpeg could not prepare the Inkling audio: {error}") from error
        if process.returncode or not output.exists():
            raise ValueError(f"ffmpeg failed to prepare the Inkling audio (exit {process.returncode})")
        wav = output.read_bytes()
    _check_wav_header(wav)
    return wav


def _check_wav_header(wav: bytes) -> None:
    """The RIFF size and the data chunk size must match the bytes actually present."""

    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise ValueError("prepared Inkling audio is not RIFF/WAVE")
    if struct.unpack("<I", wav[4:8])[0] != len(wav) - 8:
        raise ValueError("prepared Inkling WAV has a wrong RIFF size")
    position = 12
    while position + 8 <= len(wav):
        chunk, size = wav[position : position + 4], struct.unpack("<I", wav[position + 4 : position + 8])[0]
        if chunk == b"data":
            if size != len(wav) - position - 8 or size % 2:
                raise ValueError("prepared Inkling WAV has a wrong data chunk size")
            return
        position += 8 + size + (size % 2)
    raise ValueError("prepared Inkling WAV has no data chunk")


def _number(options: dict[str, Any], name: str, default: float | None = None) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Inkling {name} must be a number")
    return float(value)


def parse_response(data: object) -> tuple[str, bool, str | None]:
    """The reply text, whether it hit ``max_tokens``, and the endpoint OpenRouter reports serving it."""

    if not isinstance(data, dict):
        raise ValueError("OpenRouter response must be an object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("OpenRouter response has no choices")
    message = choices[0].get("message") or {}
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str):
        raise ValueError("Inkling reply has no text content")
    served_by = data.get("provider")
    return text.strip(), choices[0].get("finish_reason") == "length", served_by if isinstance(served_by, str) else None


class InklingOpenRouterBackend(HostedBackend):
    provider = "Thinking Machines Lab"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "inkling-openrouter":
            raise ValueError(f"InklingOpenRouterBackend cannot load backend {config.backend!r}")
        if config.model_id != MODEL_ID:
            raise ValueError(f"Inkling model_id must be {MODEL_ID}")
        if API_KEY not in config.environment:
            raise ValueError(f"Inkling profiles must declare {API_KEY}")
        if config.diarizes:
            raise ValueError("Inkling does not diarize; set diarizes = false")
        options = config.options
        unknown = set(options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Inkling options: {', '.join(sorted(unknown))}")
        missing = _REQUIRED - set(options)
        if missing:
            raise ValueError(f"Inkling profiles must set: {', '.join(sorted(missing))}")
        prompt = options["prompt"]
        if not isinstance(prompt, str) or "{language}" not in prompt:
            raise ValueError("Inkling prompt must be a string containing {language}")
        if options["audio_format"] != "wav":
            raise ValueError("Inkling audio_format must be wav, the 16 kHz WAV the model card asks for")
        if not isinstance(options["reasoning_effort"], str) or not options["reasoning_effort"]:
            raise ValueError("Inkling reasoning_effort must be a string")
        if not isinstance(options["provider_zdr"], bool):
            raise ValueError("Inkling provider_zdr must be true or false")
        max_tokens = options["max_output_length"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("Inkling max_output_length must be a positive integer")
        self.temperature = _number(options, "temperature")
        self.max_input_s = _number(options, "max_input_s")
        self.window_target_factor = _number(options, "window_target_factor", 0.98)
        if self.temperature < 0 or self.max_input_s <= 0 or not 0 < self.window_target_factor <= 1:
            raise ValueError("Inkling needs temperature >= 0, max_input_s > 0 and window_target_factor in (0, 1]")

    def request_body(self, audio_b64: str, language: str) -> dict[str, Any]:
        options = self.config.options
        return {
            "model": self.config.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": options["prompt"].format(language=LANGUAGE_NAMES[language])},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": options["audio_format"]}},
                    ],
                }
            ],
            "temperature": options["temperature"],
            "max_tokens": options["max_output_length"],
            "reasoning": {"effort": options["reasoning_effort"]},
            "provider": {"zdr": options["provider_zdr"]},
        }

    def _transcribe_one(self, audio_path: Path, code: str) -> Transcript:
        httpx = require_httpx()
        body = self.request_body(base64.b64encode(_wav16k(audio_path)).decode("ascii"), code)
        api_key = self.credential(API_KEY)
        response = checked_request(
            lambda: httpx.post(
                ENDPOINT,
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=httpx.Timeout(_TIMEOUT_S, connect=_CONNECT_TIMEOUT_S),
            )
        )
        try:
            data = response.json()
        except (TypeError, ValueError) as error:
            raise ValueError("OpenRouter response is not valid JSON") from error
        text, capped, served_by = parse_response(data)
        # Everything but the audio itself.
        request = {**body, "messages": [{"role": "user", "content": [body["messages"][0]["content"][0]]}]}
        return Transcript(
            text=text,
            language=code,
            metadata={
                "request": {
                    "endpoint": ENDPOINT,
                    "parameters": request,
                    "input": {"codec": "wav", "sample_rate_hz": SAMPLE_RATE},
                },
                "output_capped": capped,
                "served_by": served_by,
            },
        )

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        code = language.split("-")[0].lower() if language else None
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported Inkling language: {code!r}")
        self.credential(API_KEY)
        # As in the leaderboard run: a clip up to max_input_s is one request; a longer one is cut on silence
        # into windows of at most max_input_s * window_target_factor.
        if sf.info(audio_path).duration <= self.max_input_s:
            return self._transcribe_one(audio_path, code)
        with planned_audio_windows(
            audio_path, max_input_s=self.max_input_s, target_factor=self.window_target_factor
        ) as windows:
            results = [(window, self._transcribe_one(window.path, code)) for window in windows]
        stitched = stitch_transcripts(results, language=code)
        return Transcript(
            text=stitched.text,
            language=code,
            duration_s=stitched.duration_s,
            metadata={
                **stitched.metadata,
                "output_capped": any(transcript.metadata["output_capped"] for _, transcript in results),
            },
        )


__all__ = ["InklingOpenRouterBackend"]
