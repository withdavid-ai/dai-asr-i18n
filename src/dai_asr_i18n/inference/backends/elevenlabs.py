"""ElevenLabs Scribe batch transcription from a local audio file.

With ``separated_channels_request = "litellm-gateway-v1"``, a physical channel (ch1, ch2) gets the request the
leaderboard's channel runs sent. Those went through a LiteLLM gateway as an OpenAI-style transcription (model,
two-letter language, verbose_json, word timestamps, temperature 0, seed 0, tag_audio_events false). LiteLLM's
ElevenLabs adapter forwards `model_id`, `language` as `language_code`, `temperature`, and the extra fields as sent;
it drops the OpenAI-only response_format and timestamp_granularities. So ElevenLabs received no `diarize` (its
default, off) and the two-letter code (``tl``, not ``fil``). The mixed mono track keeps the direct request.
"""

from __future__ import annotations

import math
import mimetypes
from pathlib import Path

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx, segments_from_words
from dai_asr_i18n.inference.base import Transcript, TranscriptWord
from dai_asr_i18n.inference.config import ModelConfig

ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
_LANGUAGE_ALIASES = {"tl": "fil"}
_BOOL_OPTIONS = {
    "diarize",
    "tag_audio_events",
    "no_verbatim",
    "use_multi_channel",
    "use_speaker_library",
    "detect_speaker_roles",
    "webhook",
}
_OPTIONS = _BOOL_OPTIONS | {
    "timestamps_granularity",
    "temperature",
    "seed",
    "file_format",
    "language_code_format",
    "separated_channels_request",
}
GATEWAY_CHANNEL_REQUEST = "litellm-gateway-v1"
# ISO 639-3 codes for the benchmark languages, sent when language_code_format = "iso639-3".
_ISO639_3 = {
    "ar": "ara", "bn": "ben", "de": "deu", "en": "eng", "es": "spa", "fil": "fil", "fr": "fra", "hi": "hin",
    "id": "ind", "it": "ita", "ja": "jpn", "ko": "kor", "mr": "mar", "pt": "por", "ru": "rus", "ta": "tam",
    "te": "tel", "th": "tha", "tr": "tur", "vi": "vie", "zh": "zho",
}  # fmt: skip


class ElevenLabsBackend(HostedBackend):
    provider = "ElevenLabs"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "elevenlabs":
            raise ValueError(f"ElevenLabsBackend cannot load backend {config.backend!r}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported ElevenLabs options: {', '.join(sorted(unknown))}")
        if "ELEVENLABS_API_KEY" not in config.environment:
            raise ValueError("ElevenLabs configs must declare ELEVENLABS_API_KEY")
        for option in sorted(_BOOL_OPTIONS):
            if option in config.options and not isinstance(config.options[option], bool):
                raise ValueError(f"ElevenLabs {option} must be true or false")
        if config.diarizes and config.options.get("diarize") is not True:
            raise ValueError("ElevenLabs diarization configs must set diarize = true")
        if config.options.get("timestamps_granularity") not in {None, "word", "character"}:
            raise ValueError("ElevenLabs timestamps_granularity must be word or character")
        if config.options.get("file_format") not in {None, "other", "pcm_s16le_16"}:
            raise ValueError("ElevenLabs file_format must be other or pcm_s16le_16")
        if config.options.get("language_code_format", "iso639-1") not in {"iso639-1", "iso639-3"}:
            raise ValueError("ElevenLabs language_code_format must be iso639-1 or iso639-3")
        if "seed" in config.options and (
            isinstance(config.options["seed"], bool) or not isinstance(config.options["seed"], int)
        ):
            raise ValueError("ElevenLabs seed must be an integer")
        if config.options.get("separated_channels_request", GATEWAY_CHANNEL_REQUEST) != GATEWAY_CHANNEL_REQUEST:
            raise ValueError(f"ElevenLabs separated_channels_request must be {GATEWAY_CHANNEL_REQUEST!r}")
        if "temperature" in config.options and (
            isinstance(config.options["temperature"], bool)
            or not isinstance(config.options["temperature"], (int, float))
            or not math.isfinite(config.options["temperature"])
        ):
            raise ValueError("ElevenLabs temperature must be finite")

    def transcribe_channel(self, audio_path: Path, *, language: str | None, channel: str) -> Transcript:
        if channel != "mono" and "separated_channels_request" in self.config.options:
            return self._post_and_parse(audio_path, self._gateway_parameters(language), require_speakers=False)
        return self.transcribe(audio_path, language=language)

    def _gateway_parameters(self, language: str | None) -> dict[str, object]:
        """The form LiteLLM's ElevenLabs adapter built from the gateway request, in its order and spelling."""

        parameters: dict[str, object] = {"model_id": self.config.model_id}
        if language:
            parameters["language_code"] = language.split("-")[0].lower()
        parameters.update({"temperature": "0", "seed": "0", "tag_audio_events": "false"})
        return parameters

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        code = language.split("-")[0].lower() if language else None
        code = _LANGUAGE_ALIASES.get(code, code)
        options = dict(self.config.options)
        options.pop("separated_channels_request", None)
        if options.pop("language_code_format", "iso639-1") == "iso639-3" and code:
            if code not in _ISO639_3:
                raise ValueError(f"no ISO 639-3 code configured for language {code!r}")
            code = _ISO639_3[code]
        parameters = {"model_id": self.config.model_id, **options}
        if code:
            parameters["language_code"] = code
        return self._post_and_parse(audio_path, parameters, require_speakers=self.config.diarizes)

    def _post_and_parse(self, audio_path: Path, parameters: dict[str, object], *, require_speakers: bool) -> Transcript:
        httpx = require_httpx()
        code = parameters.get("language_code")
        media_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"

        def request():
            # Open the upload for every attempt so a retry never reuses an exhausted stream.
            with audio_path.open("rb") as audio:
                return httpx.post(
                    ENDPOINT,
                    headers={"xi-api-key": self.credential("ELEVENLABS_API_KEY")},
                    data={
                        key: str(value).lower() if isinstance(value, bool) else str(value)
                        for key, value in parameters.items()
                    },
                    files={"file": (audio_path.name, audio, media_type)},
                    timeout=300,
                )

        response = checked_request(request)
        data = response.json()
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("text"), str)
            or not isinstance(data.get("words"), list)
        ):
            raise ValueError("ElevenLabs response lacks transcript/word fields")
        if any(not isinstance(word, dict) for word in data["words"]):
            raise ValueError("ElevenLabs response contains an invalid word")
        words = tuple(
            TranscriptWord(
                text=str(word.get("text") or ""),
                start_s=float(word["start"]) if word.get("start") is not None else None,
                end_s=float(word["end"]) if word.get("end") is not None else None,
                confidence=(
                    math.exp(float(word["logprob"]))
                    if word.get("logprob") is not None
                    else float(data.get("language_probability", 1.0))
                ),
                speaker=str(word["speaker_id"]) if word.get("speaker_id") is not None else None,
            )
            for word in data["words"]
            if word.get("type") == "word"
        )
        if data["text"].strip() and require_speakers and not words:
            raise ValueError("ElevenLabs returned a non-empty transcript without diarized words")
        return Transcript(
            text=data["text"],
            language=data.get("language_code") or (str(code) if code else None),
            segments=segments_from_words(words, require_speakers=require_speakers),
            metadata={
                "language_probability": data.get("language_probability"),
                "request": {"endpoint": ENDPOINT, "parameters": parameters, "input": "file"},
            },
        )


__all__ = ["ElevenLabsBackend"]
