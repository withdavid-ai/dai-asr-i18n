"""Validate prepared connector predictions without changing their text or timestamps."""

from __future__ import annotations

from collections.abc import Mapping

from dai_asr_i18n.evaluation._hypothesis_timing import (
    MIXED_AUDIO_PROTOCOL,
    PROTOCOL,
    _hyp_by_speaker,
    _hyp_timeline,
    gemini_timeline,
    nemotron_diarization_timeline,
)
from dai_asr_i18n.evaluation.activity import speaker_word_activity
from dai_asr_i18n.scoring.diarization import DiarizationSegment

GEMINI_TIMING_POLICY = PROTOCOL
MIXED_AUDIO_TIMING_POLICY = MIXED_AUDIO_PROTOCOL
# Providers whose speaker activity is the model's own diarization timeline, not its words or segments.
DIARIZATION_TIMELINE_PROVIDERS = frozenset({"nemotron_transcribe35", "nemotron_transcribe35_speakers"})


def validate_hypothesis_blob(blob: Mapping) -> None:
    """Reject an unknown schema instead of treating it as successful empty output."""
    if not isinstance(blob, Mapping):
        raise ValueError("hypothesis must be a prepared prediction artifact, or {} for a successful empty output")
    if not blob:
        return
    verbatim = blob.get("verbatim")
    if not isinstance(verbatim, Mapping) or not isinstance(verbatim.get("segments"), list):
        raise ValueError(
            "expected verbatim.segments; convert local inference records with hypothesis_from_local_record"
        )
    for segment in verbatim["segments"]:
        if not isinstance(segment, Mapping) or not isinstance(segment.get("text", ""), str):
            raise ValueError("hypothesis segments must be objects with string text")


def hypothesis_from_local_record(record: Mapping) -> dict:
    """Adapt an ASR-only `run` JSONL record for lexical scoring, without inventing timing.

    The local ASR interface has no speaker attribution. Its complete text is kept
    at the physical channel; this adapter must not be used to claim diarization.
    """
    channel = record.get("channel")
    transcript = record.get("transcript")
    if channel not in {"ch1", "ch2", "mono"} or not isinstance(transcript, Mapping):
        raise ValueError("expected a successful local inference record with channel and transcript")
    if not isinstance(transcript.get("text"), str):
        raise ValueError("local transcript.text must be a string")
    return {
        "verbatim": {
            "segments": [
                {
                    "channel_index": 2 if channel == "ch2" else 1,
                    "text": transcript["text"],
                    "start_ms": 0.0,
                    "end_ms": 0.0,
                }
            ]
        }
    }


def hypothesis_timeline(
    blob: Mapping, *, provider: str | None = None, missing_invalid: bool = False
) -> tuple[DiarizationSegment, ...]:
    """Convert prediction intervals from milliseconds to seconds.

    The result is a speaker-activity timeline for diarization scoring. By default all
    timing is validated strictly, except that explicit ``provider='gemini_transcribe'``
    enables the reversed-word omission policy for mixed audio; it requires the original
    provider response to match the prepared prediction.

    ``missing_invalid=True`` is the leaderboard's mixed-audio policy for every provider
    (``MIXED_AUDIO_TIMING_POLICY``, used by ``score_sample``): speech whose timing is unusable
    counts as missed and the rest is scored. Reversed words and segments are omitted, and when
    a provider reports incomplete word alignment its timed words are used. Other invalid timing
    (negative or non-finite times, missing speaker labels) still raises.

    Nemotron 3.5 Transcribe (``provider`` in ``DIARIZATION_TIMELINE_PROVIDERS``) uses the
    model's own diarization timeline instead of its words or segments, as the leaderboard does.
    """
    validate_hypothesis_blob(blob)
    if provider in DIARIZATION_TIMELINE_PROVIDERS:
        timeline = nemotron_diarization_timeline(blob)
        return tuple(DiarizationSegment(speaker, start, end) for speaker, start, end in timeline)
    if missing_invalid and blob.get("physical_channel_blobs"):
        raise ValueError("the mixed-audio timing policy applies only to mixed audio")
    source = blob.get("activity_source", "native_segments")
    if source == "speaker_words":
        if blob.get("physical_channel_blobs"):
            raise ValueError("speaker-word activity requires a mixed-audio response")
        return speaker_word_activity(
            blob,
            omit_reversed_words=missing_invalid or provider == "gemini_transcribe",
            allow_incomplete_alignment=missing_invalid,
        )
    if source != "native_segments":
        raise ValueError(f"unknown activity_source {source!r}")
    if provider == "gemini_transcribe":
        if blob.get("physical_channel_blobs"):
            raise ValueError("Gemini omission policy applies only to mixed audio")
        timeline = gemini_timeline(blob, allow_incomplete_alignment=missing_invalid)
    else:
        timeline = _hyp_timeline(blob, missing_invalid=missing_invalid)
    return tuple(DiarizationSegment(speaker, start / 1000, end / 1000) for speaker, start, end in timeline)


def hypothesis_text_by_speaker(blob: Mapping) -> dict[str, str]:
    """Join prepared transcript segments in their original order, independent of timing validity."""
    validate_hypothesis_blob(blob)
    return _hyp_by_speaker(blob)
