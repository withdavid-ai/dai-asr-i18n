"""Mistral Voxtral file-transcription backend with native diarization."""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, pcm16_wav_bytes, require_httpx
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment
from dai_asr_i18n.inference.config import ModelConfig

ENDPOINT = "https://api.mistral.ai/v1/audio/transcriptions"
_OPTIONS = {"diarize", "timestamp_granularities", "timestamp_field", "temperature", "stream", "language_hint"}
# Form field names the endpoint accepts for the timestamp granularity list.
_TIMESTAMP_FIELDS = {"timestamp_granularities", "timestamp_granularities[]"}


def _lexical_coverage_key(text: str) -> str:
    """Ignore presentation-only differences while preserving lexical Unicode content."""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if unicodedata.category(character)[0] in "LMN")


class MistralVoxtralBackend(HostedBackend):
    provider = "Mistral"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "mistral-voxtral":
            raise ValueError(f"MistralVoxtralBackend cannot load backend {config.backend!r}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Voxtral options: {', '.join(sorted(unknown))}")
        if "MISTRAL_API_KEY" not in config.environment:
            raise ValueError("Voxtral configs must declare MISTRAL_API_KEY")
        if config.options.get("timestamp_field", "timestamp_granularities") not in _TIMESTAMP_FIELDS:
            raise ValueError("Voxtral timestamp_field must be timestamp_granularities or timestamp_granularities[]")

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        httpx = require_httpx()
        options = self.config.options
        parameters = {"model": self.config.model_id, "diarize": bool(options.get("diarize", True))}
        # Sent only when the profile sets them, so a profile can match a request that leaves them to the API.
        if "temperature" in options:
            parameters["temperature"] = float(options["temperature"])
        if "stream" in options:
            parameters["stream"] = bool(options["stream"])
        granularities = list(options.get("timestamp_granularities", ["segment"]))
        timestamp_field = options.get("timestamp_field", "timestamp_granularities")
        fields = [
            (name, (None, json.dumps(value) if not isinstance(value, str) else value))
            for name, value in parameters.items()
        ]
        fields.extend((timestamp_field, (None, str(value))) for value in granularities)
        if self.config.options.get("language_hint") and language:
            fields.append(("language", (None, language.split("-")[0].lower())))
        # A 16-bit PCM WAV, as its content type says and as the leaderboard runs uploaded.
        fields.append(("file", (f"{audio_path.stem}.wav", pcm16_wav_bytes(audio_path), "audio/wav")))
        response = checked_request(
            lambda: httpx.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {self.credential('MISTRAL_API_KEY')}"},
                files=fields,
                timeout=1800,
            )
        )
        data = response.json()
        if not isinstance(data.get("text"), str) or not isinstance(data.get("segments"), list):
            raise ValueError("Voxtral response lacks transcript/segments")
        if data.get("model") != self.config.model_id:
            raise ValueError("Voxtral response does not identify the requested model")
        segments: list[TranscriptSegment] = []
        for item in data["segments"]:
            text = item.get("text")
            speaker = item.get("speaker_id")
            if not isinstance(text, str) or (text.strip() and speaker is None):
                raise ValueError("Voxtral diarization segment lacks text or speaker")
            if not text.strip():
                continue
            start, end = item.get("start"), item.get("end")
            if any(
                value is not None
                and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value))
                for value in (start, end)
            ):
                raise ValueError("Voxtral returned an invalid timestamp")
            segments.append(TranscriptSegment(text=text, start_s=start, end_s=end, speaker=str(speaker)))
        segment_text = "".join(segment.text for segment in segments)
        exact_coverage = "".join(data["text"].split()) == "".join(segment_text.split())
        if _lexical_coverage_key(data["text"]) != _lexical_coverage_key(segment_text):
            raise ValueError("Voxtral speaker segments do not cover the returned transcript")
        return Transcript(
            text=" ".join(segment.text.strip() for segment in segments),
            language=data.get("language") or (language.split("-")[0] if language else None),
            segments=tuple(segments),
            metadata={
                "request": {
                    "endpoint": ENDPOINT,
                    "parameters": {**parameters, timestamp_field: granularities},
                },
                "segment_text_matches_top_level": exact_coverage,
            },
        )


__all__ = ["MistralVoxtralBackend"]
