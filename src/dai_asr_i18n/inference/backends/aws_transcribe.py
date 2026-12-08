"""Amazon Transcribe batch transcription, with speaker labels on the mixed (mono) audio.

Amazon Transcribe reads batch audio only from S3, from a bucket in the job's own region. This backend
uploads each channel as 16-bit PCM WAV to the bucket named by ``AWS_TRANSCRIBE_BUCKET`` (your own),
starts a transcription job on it, polls until the job ends, downloads the transcript JSON from the
presigned URL the job returns, then deletes the job and the uploaded audio.

The request is the leaderboard run's: the clip's language pinned to one Transcribe language code
(never language identification), ``MediaFormat = "wav"``, and no model or version field (Transcribe
has none). On the mono mix of a diarizing profile the job also asks for speaker partitioning
(``ShowSpeakerLabels``, ``MaxSpeakerLabels = 10``, a fixed cap Transcribe requires, not taken from the
references) and every word must carry its speaker label. A physical channel (ch1, ch2) is one speaker,
so its request has no ``Settings``.

Credentials come from the standard AWS chain (environment variables, shared profile, SSO or role).
They need ``transcribe:StartTranscriptionJob``, ``GetTranscriptionJob`` and ``DeleteTranscriptionJob``,
and ``s3:PutObject``, ``GetObject`` and ``DeleteObject`` on the bucket; Transcribe reads the audio
with the caller's permissions.

https://docs.aws.amazon.com/transcribe/latest/APIReference/API_StartTranscriptionJob.html
https://docs.aws.amazon.com/transcribe/latest/dg/diarization.html
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import regex

from dai_asr_i18n.inference.backends.hosted import HostedBackend, pcm16_wav_bytes
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment, TranscriptWord
from dai_asr_i18n.inference.config import ModelConfig

MODEL_ID = "aws-transcribe"
BUCKET_VARIABLE = "AWS_TRANSCRIBE_BUCKET"
MEDIA_FORMAT = "wav"
MAX_SPEAKER_LABELS = 10
# The Transcribe language code each benchmark language is pinned to. Any other language is refused.
LANGUAGE_CODES = {
    "en": "en-US",
    "es": "es-US",
    "fr": "fr-FR",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-BR",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh": "zh-CN",
    "hi": "hi-IN",
    "ar": "ar-SA",
    "ru": "ru-RU",
    "tl": "tl-PH",
    "vi": "vi-VN",
    "id": "id-ID",
    "tr": "tr-TR",
    "ta": "ta-IN",
    "te": "te-IN",
    "th": "th-TH",
    "bn": "bn-IN",
    "mr": "mr-IN",
}
SUPPORTED_LANGUAGES = frozenset(LANGUAGE_CODES)
KEY_PREFIX = "dai-asr-i18n/transcribe-input/"

_OPTIONS = {"region", "max_speaker_labels"}
_INSTALL = 'Amazon Transcribe inference requires: pip install "dai-asr-i18n[aws]"'
_POLL_INTERVAL_S = 15.0
_MAX_POLLS = 160  # 40 minutes: a 15-minute clip can queue and run for longer than 15 minutes.
_DOWNLOAD_TIMEOUT_S = 60
# Scripts written without spaces between words; speaker turns join their words as the leaderboard did.
_NO_SPACE_SCRIPT = regex.compile(
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}]"
    r"|[　-〿゠-ヿㇰ-ㇿ＀-￯]"
)
logger = logging.getLogger(__name__)


def _require_boto3():
    try:
        import boto3
    except ImportError as error:
        raise ValueError(_INSTALL) from error
    return boto3


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def start_job_request(job_name: str, media_uri: str, language_code: str, *, speaker_labels: bool) -> dict[str, Any]:
    """The keyword arguments of StartTranscriptionJob."""

    request: dict[str, Any] = {
        "TranscriptionJobName": job_name,
        "LanguageCode": language_code,
        "Media": {"MediaFileUri": media_uri},
        "MediaFormat": MEDIA_FORMAT,
    }
    if speaker_labels:
        request["Settings"] = {"ShowSpeakerLabels": True, "MaxSpeakerLabels": MAX_SPEAKER_LABELS}
    return request


def join_tokens(tokens: list[str]) -> str:
    """Join words with spaces, except between two characters of a script written without them."""

    out = ""
    for token in tokens:
        if not token:
            continue
        if out and not (_NO_SPACE_SCRIPT.match(out[-1]) and _NO_SPACE_SCRIPT.match(token[0])):
            out += " "
        out += token
    return out.strip()


def parse_transcript(result: dict[str, Any], *, speaker_labels: bool) -> tuple[str, tuple[TranscriptWord, ...]]:
    """The transcript text and its words, each with its trailing punctuation attached."""

    results = result.get("results")
    if not isinstance(results, dict):
        raise ValueError("Amazon Transcribe result lacks results")
    transcripts = results.get("transcripts") or [{}]
    text = transcripts[0].get("transcript", "") if isinstance(transcripts[0], dict) else None
    if not isinstance(text, str):
        raise ValueError("Amazon Transcribe result lacks a transcript")
    items = results.get("items") or []
    if not isinstance(items, list):
        raise ValueError("Amazon Transcribe items must be a list")
    words = []
    for index, item in enumerate(items):
        if item.get("type") != "pronunciation":
            continue
        alternative = item["alternatives"][0]
        token = alternative["content"]
        # Transcribe emits punctuation as its own item; it is attached to the word before it.
        if index + 1 < len(items) and items[index + 1].get("type") == "punctuation":
            token += items[index + 1]["alternatives"][0]["content"]
        speaker = None
        if speaker_labels:
            speaker = item.get("speaker_label")
            if not isinstance(speaker, str) or not speaker:
                raise ValueError("Amazon Transcribe word lacks a speaker_label although speaker labels were requested")
        words.append(
            TranscriptWord(
                text=token,
                start_s=float(item.get("start_time", 0.0)),
                end_s=float(item.get("end_time", 0.0)),
                confidence=float(alternative.get("confidence", 1.0)),
                speaker=speaker,
            )
        )
    return text, tuple(words)


def speaker_turns(words: tuple[TranscriptWord, ...]) -> tuple[TranscriptSegment, ...]:
    """Consecutive words of one speaker form a turn spanning the envelope of their times."""

    groups: list[list[TranscriptWord]] = []
    for word in words:
        if groups and groups[-1][-1].speaker == word.speaker:
            groups[-1].append(word)
        else:
            groups.append([word])
    return tuple(
        TranscriptSegment(
            text=join_tokens([word.text for word in group]),
            start_s=min(word.start_s or 0.0 for word in group),
            end_s=max(word.end_s or 0.0 for word in group),
            words=tuple(group),
            speaker=group[0].speaker,
        )
        for group in groups
    )


def _download(uri: str) -> dict[str, Any]:
    parsed = urlsplit(uri)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Amazon Transcribe returned a transcript URI that is not HTTPS")
    with urllib.request.urlopen(uri, timeout=_DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310 - checked HTTPS
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Amazon Transcribe transcript must be a JSON object")
    return value


class AwsTranscribeBackend(HostedBackend):
    provider = "Amazon"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "aws-transcribe":
            raise ValueError(f"AwsTranscribeBackend cannot load backend {config.backend!r}")
        if config.model_id != MODEL_ID:
            raise ValueError(f"Amazon Transcribe model_id must be {MODEL_ID}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Amazon Transcribe options: {', '.join(sorted(unknown))}")
        if BUCKET_VARIABLE not in config.environment:
            raise ValueError(f"Amazon Transcribe configs must declare {BUCKET_VARIABLE}")
        region = config.options.get("region")
        if not isinstance(region, str) or not regex.fullmatch(r"[a-z]{2}(-[a-z]+)+-\d", region):
            raise ValueError("Amazon Transcribe region must be an AWS region name, such as us-east-2")
        if config.options.get("max_speaker_labels", MAX_SPEAKER_LABELS) != MAX_SPEAKER_LABELS:
            raise ValueError(f"Amazon Transcribe max_speaker_labels must be {MAX_SPEAKER_LABELS}, the leaderboard's")

    @property
    def identity(self) -> dict[str, object]:
        return {**super().identity, "backend_version": _version("boto3"), "region": self.config.options["region"]}

    def preflight(self) -> dict[str, object]:
        try:
            boto3 = _require_boto3()
        except ValueError as error:
            return {"ok": False, "error": str(error), "identity": self.identity}
        if boto3.Session().get_credentials() is None:
            error = "missing AWS credentials; configure the standard AWS credential chain"
            return {"ok": False, "error": error, "identity": self.identity}
        missing = [name for name in self.config.environment if not self._has(name)]
        return {
            "ok": not missing,
            "error": f"missing required environment variables: {', '.join(missing)}" if missing else None,
            "identity": self.identity,
        }

    def _has(self, name: str) -> bool:
        try:
            self.credential(name)
        except ValueError:
            return False
        return True

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        """The mixed-audio request: speaker labels when the profile diarizes."""

        return self._transcribe(audio_path, language=language, speaker_labels=self.config.diarizes)

    def transcribe_channel(self, audio_path: Path, *, language: str | None, channel: str) -> Transcript:
        # Speaker labels only on the mixed request; a physical channel is one speaker.
        return self._transcribe(
            audio_path, language=language, speaker_labels=self.config.diarizes and channel == "mono"
        )

    def _transcribe(self, audio_path: Path, *, language: str | None, speaker_labels: bool) -> Transcript:
        code = language.split("-")[0].lower() if language else None
        if code not in LANGUAGE_CODES:
            raise ValueError(f"Amazon Transcribe has no language code for {language!r}")
        language_code = LANGUAGE_CODES[code]
        bucket = self.credential(BUCKET_VARIABLE)
        boto3 = _require_boto3()
        region = self.config.options["region"]
        session = boto3.Session(region_name=region)
        s3 = session.client("s3")
        transcribe = session.client("transcribe")

        job_name = f"dai-asr-i18n-{uuid.uuid4().hex[:12]}"
        key = f"{KEY_PREFIX}{job_name}.wav"
        request = start_job_request(job_name, f"s3://{bucket}/{key}", language_code, speaker_labels=speaker_labels)
        s3.put_object(Bucket=bucket, Key=key, Body=pcm16_wav_bytes(audio_path), ContentType="audio/wav")
        try:
            transcribe.start_transcription_job(**request)
            try:
                result = _download(self._wait(transcribe, job_name))
            finally:
                try:
                    transcribe.delete_transcription_job(TranscriptionJobName=job_name)
                except Exception:  # noqa: BLE001 - cleanup is best effort; keep the original outcome
                    logger.debug("Amazon Transcribe job cleanup failed", exc_info=True)
        finally:
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except Exception:  # noqa: BLE001 - cleanup is best effort; keep the original outcome
                logger.debug("Amazon Transcribe audio cleanup failed", exc_info=True)

        text, words = parse_transcript(result, speaker_labels=speaker_labels)
        returned = result.get("results", {}).get("language_code")
        return Transcript(
            text=text,
            language=code,
            segments=speaker_turns(words),
            metadata={
                "language_code": returned if isinstance(returned, str) else language_code,
                # The bucket and key are omitted: they name the caller's storage.
                "request": {
                    "region": region,
                    "LanguageCode": language_code,
                    "MediaFormat": MEDIA_FORMAT,
                    "Settings": request.get("Settings", {}),
                },
            },
        )

    def _wait(self, client: Any, job_name: str) -> str:
        for _ in range(_MAX_POLLS):
            job = client.get_transcription_job(TranscriptionJobName=job_name)["TranscriptionJob"]
            status = job["TranscriptionJobStatus"]
            if status == "COMPLETED":
                return job["Transcript"]["TranscriptFileUri"]
            if status == "FAILED":
                raise RuntimeError(f"Amazon Transcribe job failed: {job.get('FailureReason', 'unknown')}")
            time.sleep(_POLL_INTERVAL_S)
        raise TimeoutError(f"Amazon Transcribe job {job_name} did not finish in {_MAX_POLLS * _POLL_INTERVAL_S:.0f} s")


__all__ = ["AwsTranscribeBackend"]
