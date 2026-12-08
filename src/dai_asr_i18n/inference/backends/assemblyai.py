"""AssemblyAI-STT-3.7 pre-recorded transcription with speaker labels.

The local file is uploaded to AssemblyAI, a transcript job is submitted for it, and the job is
polled until it completes. The request names a single speech model with no fallback, so only the
languages that model supports are sent, and a response produced by any other model is rejected.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx, segments_from_words
from dai_asr_i18n.inference.base import Transcript, TranscriptWord
from dai_asr_i18n.inference.config import ModelConfig

UPLOAD_ENDPOINT = "https://api.assemblyai.com/v2/upload"
TRANSCRIPT_ENDPOINT = "https://api.assemblyai.com/v2/transcript"
MODEL_ID = "assemblyai-stt-3-7"
# Benchmark languages AssemblyAI-STT-3.7 supports. Any other language would be routed to a
# different model, so it is refused before a request is made.
SUPPORTED_LANGUAGES = frozenset("ar de en es fr hi it ja ko mr pt ru tr vi zh".split())

_OPTIONS = {"speaker_labels"}
_API_TIMEOUT_S = 60
_UPLOAD_TIMEOUT_S = 300
_POLL_INTERVAL_S = 5.0
_MAX_WAIT_S = 3600.0
_TRANSCRIPT_ID = re.compile(r"[A-Za-z0-9-]{1,128}")
_ACTIVE_STATUSES = {"queued", "processing"}


def _object(response: object, description: str) -> dict:
    try:
        value = response.json()  # type: ignore[attr-defined]
    except (TypeError, ValueError) as error:
        raise ValueError(f"AssemblyAI {description} response is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"AssemblyAI {description} response must be an object")
    return value


def _milliseconds(word: dict, key: str) -> float:
    value = word.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"AssemblyAI word {key} must be a nonnegative number")
    return float(value) / 1000.0


def _words(data: dict) -> tuple[TranscriptWord, ...]:
    raw_words = data.get("words") or []
    if not isinstance(raw_words, list):
        raise ValueError("AssemblyAI words must be a list")
    words = []
    for word in raw_words:
        if not isinstance(word, dict) or not isinstance(word.get("text"), str):
            raise ValueError("AssemblyAI response contains an invalid word")
        speaker = word.get("speaker")
        if not isinstance(speaker, str) or not speaker:
            raise ValueError("AssemblyAI word lacks a speaker although speaker_labels was requested")
        confidence = word.get("confidence")
        words.append(
            TranscriptWord(
                text=word["text"],
                start_s=_milliseconds(word, "start"),
                end_s=_milliseconds(word, "end"),
                confidence=float(confidence) if confidence is not None else None,
                speaker=speaker,
            )
        )
    return tuple(words)


class AssemblyAIBackend(HostedBackend):
    provider = "AssemblyAI"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "assemblyai":
            raise ValueError(f"AssemblyAIBackend cannot load backend {config.backend!r}")
        if config.model_id != MODEL_ID:
            raise ValueError(f"assemblyai currently supports only {MODEL_ID}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported AssemblyAI options: {', '.join(sorted(unknown))}")
        if "ASSEMBLYAI_API_KEY" not in config.environment:
            raise ValueError("AssemblyAI configs must declare ASSEMBLYAI_API_KEY")
        if "speaker_labels" in config.options and not isinstance(config.options["speaker_labels"], bool):
            raise ValueError("AssemblyAI speaker_labels must be true or false")
        if config.diarizes and config.options.get("speaker_labels") is not True:
            raise ValueError("AssemblyAI diarization configs must set speaker_labels = true")

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        httpx = require_httpx()
        code = language.split("-")[0].lower() if language else None
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{MODEL_ID} does not support language {language!r}")
        headers = {"Authorization": self.credential("ASSEMBLYAI_API_KEY")}
        parameters = {"speech_models": [self.config.model_id], "language_code": code, **self.config.options}

        audio = audio_path.read_bytes()
        uploaded = _object(
            checked_request(
                lambda: httpx.post(
                    UPLOAD_ENDPOINT,
                    headers={**headers, "Content-Type": "application/octet-stream"},
                    content=audio,
                    timeout=_UPLOAD_TIMEOUT_S,
                )
            ),
            "upload",
        )
        upload_url = uploaded.get("upload_url")
        parsed = urlsplit(upload_url) if isinstance(upload_url, str) else None
        if parsed is None or parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("AssemblyAI upload response lacks a valid upload_url")

        submitted = _object(
            checked_request(
                lambda: httpx.post(
                    TRANSCRIPT_ENDPOINT,
                    headers=headers,
                    json={"audio_url": upload_url, **parameters},
                    timeout=_API_TIMEOUT_S,
                )
            ),
            "submission",
        )
        transcript_id = submitted.get("id")
        if not isinstance(transcript_id, str) or not _TRANSCRIPT_ID.fullmatch(transcript_id):
            raise ValueError("AssemblyAI submission response lacks a valid transcript id")
        data = self._wait(httpx, transcript_id, headers)

        if data.get("speech_model_used") != self.config.model_id:
            raise ValueError(f"AssemblyAI ran {data.get('speech_model_used')!r}, not {self.config.model_id}")
        text = data.get("text")
        if not isinstance(text, str):
            raise ValueError("AssemblyAI response lacks a transcript")
        words = _words(data)
        if text.strip() and not words:
            raise ValueError("AssemblyAI returned a non-empty transcript without words")
        duration = data.get("audio_duration")
        return Transcript(
            text=text,
            language=code,
            duration_s=float(duration)
            if isinstance(duration, (int, float)) and not isinstance(duration, bool)
            else None,
            segments=segments_from_words(words, require_speakers=self.config.diarizes),
            metadata={
                "transcript_id": transcript_id,
                "speech_model_used": data.get("speech_model_used"),
                # The upload URL is omitted: it grants access to the uploaded audio.
                "request": {"endpoint": TRANSCRIPT_ENDPOINT, "parameters": parameters, "input": "upload"},
            },
        )

    def _wait(self, httpx, transcript_id: str, headers: dict[str, str]) -> dict:
        deadline = time.monotonic() + _MAX_WAIT_S
        while True:
            data = _object(
                checked_request(
                    lambda: httpx.get(f"{TRANSCRIPT_ENDPOINT}/{transcript_id}", headers=headers, timeout=_API_TIMEOUT_S)
                ),
                "transcript",
            )
            status = data.get("status")
            if status == "completed":
                return data
            if status == "error":
                # The provider's error text can quote the upload URL, so it is not repeated here.
                raise RuntimeError(f"AssemblyAI transcript {transcript_id} failed")
            if status not in _ACTIVE_STATUSES:
                raise ValueError("AssemblyAI transcript response has an invalid status")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"AssemblyAI transcript {transcript_id} not done after {_MAX_WAIT_S:.0f} s")
            time.sleep(min(_POLL_INTERVAL_S, remaining))


__all__ = ["AssemblyAIBackend"]
