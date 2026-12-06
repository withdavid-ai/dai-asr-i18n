"""Azure LLM Speech (fast transcription in enhanced mode) from a local audio file.

Same Speech resource, endpoint, key and response shape as MAI-Transcribe-2; only the request
``definition`` differs. The leaderboard run sends the verbatim prompt that the LLM Speech page
documents, a locale where Azure lists the benchmark's locale, and diarization.

https://learn.microsoft.com/en-us/azure/ai-services/speech-service/llm-speech
https://learn.microsoft.com/en-us/azure/ai-services/speech-service/fast-transcription-create
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import soundfile as sf

from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment, TranscriptWord
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.word_coverage import word_text_coverage_complete

API_VERSION = "2025-10-15"
# The only verbatim prompt the LLM Speech page documents ("To enforce verbatim transcription, include").
VERBATIM_PROMPT = "Transcribe verbatim, including all filler words and disfluencies"
RESPONSE_TIMEOUT_S = 300
_OPTIONS = {"api_version", "task", "prompt"}
_PUBLIC_ENDPOINT = "https://<azure-speech-resource>/speechtotext/transcriptions:transcribe"

# Benchmark language -> Azure locale, from the "Azure Fast transcription" table on the language
# support page. A language whose benchmark locale Azure does not list is sent without a locale, so
# Azure detects it: Tagalog/Filipino (LLM Speech lists no fil-PH). es-MX is inside the benchmark's
# es-419 set. Bengali is unsupported: Azure lists bn-IN only, and the benchmark's Bengali is bn-BD.
LOCALES = {
    "ar": "ar-EG",
    "de": "de-DE",
    "en": "en-US",
    "es": "es-MX",
    "fr": "fr-FR",
    "hi": "hi-IN",
    "id": "id-ID",
    "it": "it-IT",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "mr": "mr-IN",
    "pt": "pt-BR",
    "ru": "ru-RU",
    "ta": "ta-IN",
    "te": "te-IN",
    "th": "th-TH",
    "tr": "tr-TR",
    "vi": "vi-VN",
    "zh": "zh-CN",
}
SUPPORTED_LANGUAGES = frozenset({*LOCALES, "tl"})


def _interval(value: dict[str, object]) -> tuple[float, float]:
    start = float(value["offsetMilliseconds"]) / 1000
    end = start + float(value["durationMilliseconds"]) / 1000
    if not 0 <= start <= end < float("inf"):
        raise ValueError("Azure LLM Speech returned an invalid time interval")
    return start, end


def _wav_bytes(audio_path: Path) -> bytes:
    """The audio as 16-bit PCM WAV, the container the leaderboard run uploaded; samples are unchanged."""

    if sf.info(audio_path).format == "WAV":
        return audio_path.read_bytes()
    samples, sample_rate = sf.read(audio_path, dtype="int16", always_2d=True)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def request_definition(language: str, *, task: str, prompt: str | None) -> dict[str, Any]:
    definition: dict[str, Any] = {}
    locale = LOCALES.get(language)
    if locale is not None:
        definition["locales"] = [locale]
    enhanced: dict[str, Any] = {"enabled": True, "task": task}
    if prompt is not None:
        enhanced["prompt"] = [prompt]
    definition["enhancedMode"] = enhanced
    definition["diarization"] = {"enabled": True}
    return definition


def parse_phrases(raw: dict[str, Any]) -> tuple[str, tuple[TranscriptSegment, ...], bool]:
    """Speaker phrases with word times, joined text, and whether every phrase's words cover its text."""

    if not isinstance(raw.get("phrases"), list) or not isinstance(raw.get("combinedPhrases"), list):
        raise ValueError("Azure LLM Speech response lacks phrase fields")
    segments: list[TranscriptSegment] = []
    for phrase in raw["phrases"]:
        if not isinstance(phrase, dict) or phrase.get("speaker") is None:
            raise ValueError("Azure LLM Speech diarization response lacks speaker labels")
        start, end = _interval(phrase)
        speaker = str(phrase["speaker"])
        phrase_text = "" if phrase.get("text") is None else phrase["text"]
        phrase_words = phrase.get("words")
        if not isinstance(phrase_text, str) or (phrase_words is not None and not isinstance(phrase_words, list)):
            raise ValueError("Azure LLM Speech phrase requires text and a word list")
        if not phrase_text.strip() and not phrase_words:
            continue
        words = []
        for word in phrase_words or []:
            if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                raise ValueError("Azure LLM Speech word requires an object with string text")
            word_start, word_end = _interval(word)
            words.append(
                TranscriptWord(
                    text=word["text"],
                    start_s=word_start,
                    end_s=word_end,
                    confidence=float(phrase["confidence"]) if phrase.get("confidence") is not None else None,
                    speaker=speaker,
                )
            )
        segments.append(
            TranscriptSegment(
                text=phrase_text.strip() or " ".join(w.text for w in words),
                start_s=start,
                end_s=end,
                words=tuple(words),
                speaker=speaker,
            )
        )
    if any(
        not isinstance(phrase, dict) or (phrase.get("text") is not None and not isinstance(phrase["text"], str))
        for phrase in raw["combinedPhrases"]
    ):
        raise ValueError("Azure LLM Speech combined phrase requires an object with string text")
    combined_text = " ".join(
        phrase["text"].strip() for phrase in raw["combinedPhrases"] if (phrase.get("text") or "").strip()
    )
    text = combined_text or " ".join(segment.text for segment in segments if segment.text)
    complete = word_text_coverage_complete(
        ((s.speaker, s.text) for s in segments),
        ((w.speaker, w.text) for s in segments for w in s.words),
    )
    return text, tuple(segments), complete


class AzureLlmSpeechBackend(HostedBackend):
    provider = "Microsoft"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "azure-llm-speech":
            raise ValueError(f"AzureLlmSpeechBackend cannot load backend {config.backend!r}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Azure LLM Speech options: {', '.join(sorted(unknown))}")
        if not {"AZURE_SPEECH_KEY", "AZURE_SPEECH_ENDPOINT"}.issubset(config.environment):
            raise ValueError("Azure LLM Speech configs must declare AZURE_SPEECH_KEY and AZURE_SPEECH_ENDPOINT")
        if config.options.get("api_version") != API_VERSION:
            raise ValueError(f"Azure LLM Speech api_version must be {API_VERSION}")
        if config.options.get("task") != "transcribe":
            raise ValueError("Azure LLM Speech task must be transcribe")
        prompt = config.options.get("prompt")
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError("Azure LLM Speech prompt must be a non-empty string when set")
        if not config.diarizes:
            raise ValueError("Azure LLM Speech configs must set diarizes = true; the request enables diarization")

    def _endpoint(self) -> str:
        endpoint = self.credential("AZURE_SPEECH_ENDPOINT").rstrip("/")
        parsed = urlparse(endpoint)
        if (
            parsed.scheme != "https"
            or parsed.path not in {"", "/"}
            or not parsed.hostname
            or not parsed.hostname.endswith((".cognitiveservices.azure.com", ".api.cognitive.microsoft.com"))
        ):
            raise ValueError("AZURE_SPEECH_ENDPOINT must be an HTTPS Azure Speech resource endpoint")
        return f"{endpoint}/speechtotext/transcriptions:transcribe"

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        if not language:
            raise ValueError("Azure LLM Speech requires the clip language")
        code = language.split("-")[0].lower()
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported Azure LLM Speech language: {code!r}")
        definition = request_definition(
            code, task=self.config.options["task"], prompt=self.config.options.get("prompt")
        )
        endpoint = self._endpoint()
        audio = _wav_bytes(audio_path)
        httpx = require_httpx()

        def request():
            return httpx.post(
                endpoint,
                params={"api-version": self.config.options["api_version"]},
                headers={"Ocp-Apim-Subscription-Key": self.credential("AZURE_SPEECH_KEY")},
                data={"definition": json.dumps(definition)},
                files={"audio": ("audio.wav", audio, "audio/wav")},
                timeout=RESPONSE_TIMEOUT_S,
            )

        raw = checked_request(request).json()
        if not isinstance(raw, dict):
            raise ValueError("Azure LLM Speech response must be a JSON object")
        text, segments, complete = parse_phrases(raw)
        return Transcript(
            text=text,
            language=code,
            duration_s=(float(raw["durationMilliseconds"]) / 1000 if raw.get("durationMilliseconds") else None),
            segments=segments,
            metadata={
                "response": raw,
                **({} if complete else {"word_alignment_complete": False}),
                "request": {
                    "endpoint": _PUBLIC_ENDPOINT,
                    "parameters": definition,
                    "api_version": self.config.options["api_version"],
                    "input": {"codec": "wav"},
                },
            },
        )


__all__ = ["AzureLlmSpeechBackend"]
