"""Reson8 Rumble-2 pre-recorded transcription with diarized speaker turns.

The whole local file is sent as the raw request body. With ``diarize`` and
``include_timestamps`` the response carries one segment per speaker turn, which becomes one
transcript segment; word-level detail is not requested.
"""

from __future__ import annotations

import math
from pathlib import Path

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment
from dai_asr_i18n.inference.config import ModelConfig

ENDPOINT = "https://api.reson8.dev/v1/speech-to-text/prerecorded"
# Benchmark languages Rumble-2 supports, with Reson8's code where it differs. Telugu is not supported.
LANGUAGE_CODES = {
    **{code: code for code in "ar bn zh en fr de hi id it ja ko mr pt ru es ta th tr vi".split()},
    "tl": "fil",
}

_OPTIONS = {"diarize", "include_timestamps"}
_TIMEOUT_S = 1800


def _milliseconds(segment: dict, key: str) -> float:
    value = segment.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Reson8 segment {key} must be a nonnegative number")
    return float(value)


def _segments(data: dict) -> tuple[TranscriptSegment, ...]:
    raw_segments = data.get("segments", [])
    if not isinstance(raw_segments, list):
        raise ValueError("Reson8 segments must be a list")
    segments = []
    for segment in raw_segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise ValueError("Reson8 segment requires text")
        speaker = segment.get("speaker_id")
        # A turn without a label is never treated as speaker 0.
        if isinstance(speaker, bool) or not isinstance(speaker, int) or speaker < 0:
            raise ValueError("Reson8 segment requires an integer speaker_id")
        start_ms = _milliseconds(segment, "start_ms")
        end_ms = start_ms + _milliseconds(segment, "duration_ms")
        segments.append(
            TranscriptSegment(
                text=segment["text"],
                start_s=start_ms / 1000.0,
                end_s=end_ms / 1000.0,
                speaker=str(speaker),
            )
        )
    return tuple(segments)


class Reson8Backend(HostedBackend):
    provider = "Reson8"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "reson8":
            raise ValueError(f"Reson8Backend cannot load backend {config.backend!r}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Reson8 options: {', '.join(sorted(unknown))}")
        if "RESON8_API_KEY" not in config.environment:
            raise ValueError("Reson8 configs must declare RESON8_API_KEY")
        if any(not isinstance(value, bool) for value in config.options.values()):
            raise ValueError("Reson8 options must be true or false")
        if config.diarizes and not (
            config.options.get("diarize") is True and config.options.get("include_timestamps") is True
        ):
            raise ValueError("Reson8 diarization configs must set diarize = true and include_timestamps = true")

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        httpx = require_httpx()
        code = language.split("-")[0].lower() if language else None
        if code not in LANGUAGE_CODES:
            raise ValueError(f"Reson8 {self.config.model_id} does not support language {language!r}")
        parameters = {
            "model": self.config.model_id,
            "language": LANGUAGE_CODES[code],
            **{key: str(value).lower() for key, value in self.config.options.items()},
        }
        audio = audio_path.read_bytes()
        response = checked_request(
            lambda: httpx.post(
                ENDPOINT,
                params=parameters,
                headers={
                    "Authorization": f"ApiKey {self.credential('RESON8_API_KEY')}",
                    "Content-Type": "application/octet-stream",
                },
                content=audio,
                timeout=_TIMEOUT_S,
            )
        )
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise ValueError("Reson8 response lacks a transcript")
        segments = _segments(data)
        # The turns are the speaker-attributed transcript, so together they must carry all of it.
        if "".join("".join(segment.text for segment in segments).split()) != "".join(data["text"].split()):
            raise ValueError("Reson8 segment text does not cover the transcript")
        return Transcript(
            text=data["text"],
            language=code,
            segments=segments,
            metadata={"request": {"endpoint": ENDPOINT, "parameters": parameters, "input": "file"}},
        )


__all__ = ["Reson8Backend"]
