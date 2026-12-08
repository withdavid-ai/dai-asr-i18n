"""Meta Muse Voice Transcribe one-shot file backend.

Muse refuses a request over 600 s, so a longer clip is windowed on silence (each window at most 588 s, the 2%
margin) and sent as independent requests. With ``speaker_stitching = "wespeaker-window-v1"`` the windows of a
mono clip get one set of speaker labels by voice, as in the leaderboard runs (see ``_muse_stitch.py``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import uuid
from pathlib import Path

import soundfile as sf

from dai_asr_i18n.inference.backends._muse_stitch import POLICY as STITCHING_POLICY
from dai_asr_i18n.inference.backends._muse_stitch import link_speakers
from dai_asr_i18n.inference.backends.hosted import HostedBackend, checked_request, require_httpx
from dai_asr_i18n.inference.base import Transcript, TranscriptSegment
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.windowing import planned_audio_windows, stitch_transcripts

ENDPOINT = "https://api.meta.ai/v1/asr/transcribe"
_REQUEST_LIMIT_BYTES = 32_000_000
_OPTIONS = {"mode", "audio_encoding", "language_bias", "max_input_s", "window_target_factor", "speaker_stitching"}
# Path to the WeSpeaker ONNX checkpoint that stitching needs (the Modal stack muse-stitch sets it).
SPEAKER_MODEL_ENV = "DAI_ASR_I18N_MUSE_SPEAKER_MODEL"
_LANGUAGE_NAMES = {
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
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Mandarin Chinese",
}


def _wav24k(audio_path: Path) -> bytes:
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
            "24000",
            "-c:a",
            "pcm_s16le",
            "-map_metadata",
            "-1",
            "-f",
            "wav",
            "pipe:1",
        ],
        capture_output=True,
        timeout=600,
        check=False,
    )
    if process.returncode or not process.stdout:
        raise ValueError(f"ffmpeg failed to prepare the Meta upload (exit {process.returncode})")
    if len(process.stdout) > _REQUEST_LIMIT_BYTES:
        raise ValueError("prepared Meta upload exceeds the 32 MB request limit")
    return process.stdout


def _turn_interval(turn: dict[str, object]) -> tuple[float, float]:
    start = turn.get("startMs")
    end = turn.get("endMs")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (start, end)):
        raise ValueError("Meta Muse turn lacks numeric timestamps")
    start_s, end_s = float(start) / 1000.0, float(end) / 1000.0
    if not 0 <= start_s <= end_s < math.inf:
        raise ValueError("Meta Muse turn has invalid timestamps")
    return start_s, end_s


class MetaMuseBackend(HostedBackend):
    provider = "Meta"

    def __init__(self, config: ModelConfig, *, credentials: dict[str, str] | None = None) -> None:
        super().__init__(config, credentials=credentials)
        if config.backend != "meta-muse":
            raise ValueError(f"MetaMuseBackend cannot load backend {config.backend!r}")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Meta Muse options: {', '.join(sorted(unknown))}")
        stitching = config.options.get("speaker_stitching")
        if stitching is not None and stitching != STITCHING_POLICY:
            raise ValueError(f"speaker_stitching must be {STITCHING_POLICY}")
        self._embedder = None

    def _api_key(self) -> str:
        for name in ("MODEL_API_KEY", "META_API_KEY", "MUSE_KEY"):
            value = self._credentials.get(name) or os.environ.get(name)
            if value:
                return value
        raise ValueError("missing Meta Model API key (MODEL_API_KEY, META_API_KEY, or MUSE_KEY)")

    def preflight(self) -> dict[str, object]:
        try:
            require_httpx()
            self._api_key()
        except ValueError as error:
            return {"ok": False, "error": str(error), "identity": self.identity}
        return {"ok": True, "error": None, "identity": self.identity}

    def _transcribe_one(self, audio_path: Path, language: str | None) -> Transcript:
        httpx = require_httpx()
        code = language.split("-")[0].lower() if language else None
        request = {
            "model": self.config.model_id,
            "mode": str(self.config.options.get("mode", "DIARIZATION")),
            "audioEncoding": str(self.config.options.get("audio_encoding", "WAV")),
        }
        if self.config.options.get("language_bias", True) and code in _LANGUAGE_NAMES:
            request["languageBias"] = [_LANGUAGE_NAMES[code]]
        response = checked_request(
            lambda: httpx.post(
                ENDPOINT,
                params={"sessionId": str(uuid.uuid4())},
                headers={"Authorization": f"Bearer {self._api_key()}", "Accept": "application/json"},
                files={
                    "request": (None, json.dumps(request), "application/json"),
                    "audio": ("audio.wav", _wav24k(audio_path), "audio/wav"),
                },
                timeout=900,
            )
        )
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("turns"), list):
            raise ValueError("Meta Muse response lacks diarization turns")
        if data.get("transcript") is not None and not isinstance(data["transcript"], str):
            raise ValueError("Meta Muse response has an invalid transcript")
        segments: list[TranscriptSegment] = []
        for turn in data["turns"]:
            if not isinstance(turn, dict) or not isinstance(turn.get("transcript"), str):
                raise ValueError("Meta Muse response contains an invalid turn")
            text = turn["transcript"].strip()
            if text and turn.get("speaker") is None:
                raise ValueError("Meta Muse diarization turn lacks a speaker label")
            start_s, end_s = _turn_interval(turn)
            segments.append(
                TranscriptSegment(
                    text=text,
                    start_s=start_s,
                    end_s=end_s,
                    speaker=str(turn["speaker"]) if turn.get("speaker") is not None else None,
                )
            )
        transcript_text = data.get("transcript") or " ".join(segment.text for segment in segments)
        if transcript_text.strip() and not any(segment.text for segment in segments):
            raise ValueError("Meta Muse returned a non-empty transcript without diarization turns")
        duration_ms = data.get("audioDurationMs")
        if duration_ms is not None and (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not 0 <= float(duration_ms) < math.inf
        ):
            raise ValueError("Meta Muse returned an invalid audio duration")
        return Transcript(
            text=transcript_text.strip(),
            language=code,
            duration_s=(float(duration_ms) / 1000.0 if duration_ms is not None else None),
            segments=tuple(segments),
            metadata={
                "request": {
                    "endpoint": ENDPOINT,
                    "parameters": request,
                    "input": {"codec": "wav", "sample_rate_hz": 24000},
                }
            },
        )

    def _speaker_embedder(self):
        if self._embedder is None:
            checkpoint = os.environ.get(SPEAKER_MODEL_ENV)
            if not checkpoint or not Path(checkpoint).is_file():
                raise ValueError(
                    f"speaker_stitching needs the WeSpeaker checkpoint: set {SPEAKER_MODEL_ENV} "
                    "(deploy/modal_run.py stack muse-stitch bakes it in)"
                )
            from dai_asr_i18n.inference.backends._muse_wespeaker import WeSpeakerEmbedder

            self._embedder = WeSpeakerEmbedder(Path(checkpoint))
        return self._embedder

    def _transcribe(self, audio_path: Path, language: str | None, *, channel: str | None) -> Transcript:
        maximum = float(self.config.options.get("max_input_s", 600.0))
        factor = float(self.config.options.get("window_target_factor", 0.98))
        stitching = self.config.options.get("speaker_stitching")
        info = sf.info(str(audio_path))
        duration_s = info.frames / float(info.samplerate)
        if channel == "mono" and duration_s > maximum and not stitching:
            # Without linking, each window's speaker labels would count as different speakers.
            raise ValueError(f"Long Muse mono inference requires speaker_stitching={STITCHING_POLICY}")
        # Windowing starts only over the request limit; the windows then target max_input_s * factor.
        if duration_s <= maximum:
            return self._transcribe_one(audio_path, language)
        # Load the speaker model before paying for any window, so a missing checkpoint costs nothing.
        embedder = self._speaker_embedder() if channel == "mono" and stitching else None
        with planned_audio_windows(audio_path, max_input_s=maximum, target_factor=factor) as windows:
            results = [(window, self._transcribe_one(window.path, language)) for window in windows]
        if len(results) == 1:
            return results[0][1]
        stitched = stitch_transcripts(results, language=language)
        if embedder is not None:
            stitched = link_speakers(results, stitched, audio_path, embedder)
        return stitched

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        return self._transcribe(audio_path, language, channel=None)

    def transcribe_channel(self, audio_path: Path, *, language: str | None, channel: str) -> Transcript:
        # Speakers are linked across windows only on the mixed recording; on ch1/ch2 the channel is the speaker.
        return self._transcribe(audio_path, language, channel=channel)


__all__ = ["MetaMuseBackend"]
