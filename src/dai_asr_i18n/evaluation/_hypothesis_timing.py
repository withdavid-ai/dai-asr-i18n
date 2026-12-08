"""Timing validation for speaker-attributed connector predictions.

This is not a model client. The Gemini exception requires the original response
and validates it against the stored timing/speaker boundaries before omission.
All internal timing tuples are milliseconds; public APIs return seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

PROTOCOL = "gemini-invalid-words-missing-v1"
# Every provider on mixed audio, from 2026-12-07: unusable timing counts as missed speech (see hypothesis_timeline).
MIXED_AUDIO_PROTOCOL = "invalid-timing-missing-v2"
MODEL = "gemini_transcribe"


@dataclass
class TimedText:
    speaker: str
    start_s: float
    end_s: float
    text: str

    def __post_init__(self):
        if (
            any(
                isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
                for t in (self.start_s, self.end_s)
            )
            or not 0 <= self.start_s <= self.end_s
        ):
            raise ValueError("timed text requires finite, nonnegative, ordered timestamps")


def _speaker_segments_from_words(words, ch_idx):
    segments = []
    for word in words:
        speaker = f"{ch_idx}:{word.get('speaker')}"
        start, end = word.get("start", 0.0) or 0.0, word.get("end", 0.0) or 0.0
        if segments and segments[-1].speaker_external_id == speaker:
            segments[-1].start_ms = min(segments[-1].start_ms, start * 1000.0)
            segments[-1].end_ms = max(segments[-1].end_ms, end * 1000.0)
        else:
            segments.append(SimpleNamespace(speaker_external_id=speaker, start_ms=start * 1000.0, end_ms=end * 1000.0))
    return segments


def _speaker_label(segment: dict) -> str:
    for key in ("speaker_external_id", "channel_index"):
        if segment.get(key) is not None:
            return str(segment[key])
    return "1"


def _hyp_by_speaker(blob: dict) -> dict[str, str]:
    """Group segments by speaker labels for permutation scoring of diarized mono output."""
    segs = ((blob or {}).get("verbatim") or {}).get("segments") or []
    out: dict[str, str] = {}
    for s in segs:
        spk = _speaker_label(s)
        out[spk] = (out.get(spk, "") + " " + (s.get("text") or "")).strip()
    return out


def is_reversed(item: dict) -> bool:
    """A finite, nonnegative interval whose end precedes its start."""
    start, end = item.get("start_ms"), item.get("end_ms")
    numeric = all(
        not isinstance(t, bool) and isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in (start, end)
    )
    return numeric and end < start


def _validate_hypothesis_word_timing(blob: dict, *, missing_invalid: bool = False) -> None:
    """Do not let grouping hide an invalid provider word inside a valid speaker turn.

    With ``missing_invalid``, reversed words and a report of incomplete word alignment are accepted.
    """

    for channel_blob in blob.get("physical_channel_blobs", []):
        _validate_hypothesis_word_timing(channel_blob, missing_invalid=missing_invalid)
    for metadata in (blob.get("provider_meta") or {}).values():
        if isinstance(metadata, dict) and metadata.get("word_alignment_complete") is False and not missing_invalid:
            raise ValueError("provider word alignment incomplete; lexical transcript retained")
    for word in blob.get("words") or []:
        if missing_invalid and is_reversed(word):
            continue
        TimedText(str(word.get("channel_index", "")), word.get("start_ms"), word.get("end_ms"), "")

    # Legacy text-only responses were represented as a transcript at [0, 0].
    # That is a storage fallback, not evidence that every word occurred at time zero.
    # Check each physical channel so a valid partner cannot hide missing timing in dual.
    if not blob.get("words"):
        by_channel: dict[str, list[dict]] = {}
        for segment in (blob.get("verbatim") or {}).get("segments", []):
            by_channel.setdefault(str(segment.get("channel_index", "")), []).append(segment)
        for segments in by_channel.values():
            if any(s.get("text", "").strip() for s in segments) and all(
                s.get("start_ms") == 0 and s.get("end_ms") == 0 for s in segments
            ):
                raise ValueError("text-only hypothesis has no usable timestamp interval")


def _hyp_timeline(blob: dict, *, missing_invalid: bool = False) -> list[tuple[str, float, float]]:
    """Native segments as activity; with ``missing_invalid``, reversed segments are omitted (missed speech)."""
    _validate_hypothesis_word_timing(blob, missing_invalid=missing_invalid)
    segs = ((blob or {}).get("verbatim") or {}).get("segments") or []
    intervals = [
        TimedText(_speaker_label(s), s.get("start_ms"), s.get("end_ms"), "")
        for s in segs
        if not (missing_invalid and is_reversed(s))
    ]
    return [(i.speaker, i.start_s, i.end_s) for i in intervals]


def nemotron_diarization_timeline(blob: dict) -> list[tuple[str, float, float]]:
    """Nemotron 3.5 Transcribe's own speaker timeline, stored at `provider_meta[*].ctc_timestamps.diarization`.

    The model card recommends this timeline, from the model's diarization head, for evaluating
    diarization. It does not depend on NeMo's word aligner, so it exists for clips whose word
    alignment failed. Segments without positive duration are dropped. Returns seconds.
    """
    if not blob:
        return []
    for metadata in (blob.get("provider_meta") or {}).values():
        segments = ((metadata.get("ctc_timestamps") or {}).get("diarization")) if isinstance(metadata, dict) else None
        if segments:
            intervals = [
                TimedText(str(s["speaker"]), s["start"], s["end"], "") for s in segments if s["end"] > s["start"]
            ]
            return [(i.speaker, i.start_s, i.end_s) for i in intervals]
    raise ValueError("diarization timeline missing from the stored output")


def seconds(value: str | float) -> float:
    result = float(value.removesuffix("s") if isinstance(value, str) else value)
    if not 0 <= result < float("inf"):
        raise ValueError("Gemini returned invalid time offset")
    return result


def parse_response(raw: dict, language: str, *, require_speakers: bool = True) -> dict:
    if raw.get("status") != "completed":
        raise ValueError(f"Gemini transcription not completed: {raw.get('status')}")
    texts, words = [], []
    missing_speakers = missing_times = 0
    for step in raw.get("steps", []):
        if step.get("type") != "model_output":
            continue
        for content in step.get("content", []):
            if content.get("type") != "text":
                continue
            texts.append(content.get("text", ""))
            for word in content.get("annotations", []):
                if word.get("type") != "word_info":
                    continue
                if word.get("start_offset") is None or word.get("end_offset") is None:
                    missing_times += 1
                    if require_speakers:
                        raise ValueError("Gemini word lacks requested time offsets")
                    # Preserve lexical text on a physical channel. A zero span is an explicit
                    # invalid-timing placeholder; temporal validation will reject this word.
                    a = b = 0.0
                else:
                    a, b = seconds(word["start_offset"]), seconds(word["end_offset"])
                if word.get("speaker") is None or not str(word["speaker"]).strip():
                    missing_speakers += 1
                    if require_speakers:
                        raise ValueError("Gemini word lacks speaker attribution")
                # Preserve reversed provider intervals. Text/speaker scoring remains valid;
                # the scoring input validator makes temporal metrics unavailable for them.
                words.append(
                    {
                        "text": word["text"],
                        "start": a,
                        "end": b,
                        "speaker": str(word["speaker"]) if word.get("speaker") is not None else None,
                    }
                )
    text = raw.get("output_text") or "".join(texts)
    if require_speakers and text.strip() and not words:
        raise ValueError("Gemini returned text without requested word/speaker annotations")
    # Speaker labels are not required for physical-channel ASR. If the API omitted
    # any, retain its complete text instead of inventing an unknown/adjacent speaker.
    if missing_speakers:
        words = [{**word, "speaker": None} for word in words]
    return {
        "text": text,
        "words": words,
        "model": MODEL,
        "language": language,
        "annotation_quality": {
            "missing_speaker_words": missing_speakers,
            "missing_timing_words": missing_times,
            "speaker_attribution_required": require_speakers,
        },
    }


def gemini_timeline(blob, *, allow_incomplete_alignment: bool = False):
    """Validate a legacy connector artifact and derive bounded native-word activity.

    Original speaker-turn boundaries verify identity only; they do not define
    speech activity. The fresh and direct scoring paths use the same 200 ms rule.
    """
    from dai_asr_i18n.evaluation.activity import speaker_word_activity

    if not blob:
        return []
    metadata = blob.get("provider_meta") or {}
    if len(metadata) != 1 or blob.get("physical_channel_blobs"):
        raise ValueError("Gemini timing policy requires one mixed-audio response")
    channel, value = next(iter(metadata.items()))
    if not isinstance(value, dict) or not isinstance(value.get("response"), dict):
        raise ValueError("Gemini timing policy requires the original provider response")
    if value.get("word_alignment_complete") is False and not allow_incomplete_alignment:
        raise ValueError("Incomplete Gemini word timing is outside the reversed-word policy")
    try:
        words = parse_response(value["response"], "", require_speakers=True)["words"]
    except KeyError as error:
        raise ValueError("Gemini raw response is missing required word annotations") from error
    stored = [(w.get("start_ms"), w.get("end_ms")) for w in blob.get("words", [])]
    if stored != [(w["start"] * 1000, w["end"] * 1000) for w in words]:
        raise ValueError("Gemini raw/stored word timing mismatch")
    original = _speaker_segments_from_words(words, int(channel))
    expected = [(s.speaker_external_id, s.start_ms, s.end_ms) for s in original]
    actual = [(_speaker_label(s), s.get("start_ms"), s.get("end_ms")) for s in blob["verbatim"]["segments"]]
    if expected != actual:
        raise ValueError("Gemini raw/stored speaker timeline mismatch")
    activity = speaker_word_activity(
        {
            "verbatim": blob["verbatim"],
            "words": [
                {
                    "speaker_external_id": f"{channel}:{word['speaker']}",
                    "start_ms": word["start"] * 1000,
                    "end_ms": word["end"] * 1000,
                }
                for word in words
            ],
        },
        omit_reversed_words=True,
    )
    return [(s.speaker, s.start_s * 1000, s.end_s * 1000) for s in activity]
