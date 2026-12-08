"""Score fresh connector responses against the dataset's references."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from dai_asr_i18n.datasets.models import BenchmarkClip
from dai_asr_i18n.evaluation._reference_validation import merge_speech_intervals
from dai_asr_i18n.evaluation.model_text import clean_model_segment
from dai_asr_i18n.evaluation.references import BenchmarkReference
from dai_asr_i18n.evaluation.scoring import TEXT_METRICS, _cap_text_metrics, score_sample
from dai_asr_i18n.inference.base import Transcript
from dai_asr_i18n.inference.word_coverage import word_text_coverage_complete
from dai_asr_i18n.scoring import score_pair
from dai_asr_i18n.scoring.diarization import DiarizationSegment
from dai_asr_i18n.scoring.empty_reference import sample_metric

# Backends whose mono speaker activity follows a leaderboard provider policy (see `hypothesis_timeline`).
TIMELINE_PROVIDERS = {"gemini-transcribe": "gemini_transcribe", "nemotron35-transcribe-vllm": "nemotron_transcribe35"}


def reference_from_clip(clip: BenchmarkClip) -> BenchmarkReference:
    """Take text from the supplied transcript when present, else the aligned words; timing always from aligned words."""
    if set(clip.word_alignments) != set(clip.audio):
        raise ValueError("scoring requires aligned references for every source channel")
    texts, timeline, counts, ordered = {}, [], [], []
    for channel, segments in sorted(clip.word_alignments.items()):
        speaker = channel.removeprefix("ch")
        words = [word for segment in segments for word in segment.words]
        texts[speaker] = clip.reference_text(channel) if clip.transcript else " ".join(word.text for word in words)
        for word in words:
            if word.end_s > clip.audio[channel].duration_s + 0.05:
                raise ValueError("reference word exceeds channel duration")
            ordered.append((word.start_s, speaker, len(ordered), word.text))
        timeline.extend(
            DiarizationSegment(speaker, start, end)
            for start, end in merge_speech_intervals([(w.start_s, w.end_s) for w in words])
        )
        counts.extend(DiarizationSegment(speaker, s.start_s, s.end_s) for s in segments)
    return BenchmarkReference(
        language=clip.language.split("-")[0],
        text_by_speaker=texts,
        mixed_text=clip.reference_text("mono") if clip.transcript else " ".join(item[3] for item in sorted(ordered)),
        speaker_count_timeline=tuple(counts),
        forced_timeline=tuple(timeline),
        evaluation_duration_s=max(a.duration_s for a in clip.audio.values()),
        pseudo_segments=sum(s.timing_source == "pseudo" for ss in clip.word_alignments.values() for s in ss),
    )


def _blob(
    transcript: Transcript, *, diarizes: bool, word_activity: bool = False, check_word_coverage: bool = False
) -> dict:
    if not diarizes:
        return {"verbatim": {"segments": [{"text": transcript.text}]}}
    segments = list(transcript.segments)
    if transcript.text.strip() and not segments:
        raise ValueError("nonempty diarized transcript has no speaker segments")
    if any(s.speaker is None for s in segments):
        raise ValueError("diarized output contains a segment without a speaker label")
    incomplete_words = transcript.metadata.get("word_alignment_complete") is False
    # Nemotron 3.5 Transcribe's speaker timeline, where DER reads its speaker activity.
    timeline = (transcript.metadata.get("ctc_timestamps") or {}).get("diarization")
    if word_activity:
        if check_word_coverage:
            incomplete_words |= not word_text_coverage_complete(
                ((s.speaker, s.text) for s in segments),
                ((w.speaker, w.text) for s in segments for w in s.words),
            )
        else:
            incomplete_words |= any(s.text.strip() and not s.words for s in segments)
    meta = {
        **({"word_alignment_complete": False} if incomplete_words else {}),
        **({"ctc_timestamps": {"diarization": timeline}} if timeline else {}),
    }
    return {
        "activity_source": "speaker_words" if word_activity else "native_segments",
        **({"provider_meta": {"1": meta}} if meta else {}),
        "verbatim": {
            "segments": [
                {
                    "text": s.text,
                    "speaker_external_id": s.speaker,
                    "start_ms": None if s.start_s is None else s.start_s * 1000,
                    "end_ms": None if s.end_s is None else s.end_s * 1000,
                }
                for s in segments
            ]
        },
        "words": [
            {
                "text": w.text,
                "speaker_external_id": w.speaker,
                "start_ms": None if w.start_s is None else w.start_s * 1000,
                "end_ms": None if w.end_s is None else w.end_s * 1000,
            }
            for s in segments
            for w in s.words
        ],
    }


def score_connector_output(clip: BenchmarkClip, transcript: Transcript, channel: str, model) -> dict:
    """Called immediately after inference; scoring failure never retries inference."""
    reference = reference_from_clip(clip)
    if channel != "mono":
        metrics = {}
        if model.transcribes:
            language = reference.language
            units = ["cer"] + (["ser"] if language == "vi" else ["wer"] if language not in {"zh", "ja", "th"} else [])
            for unit in units:
                counts = score_pair(
                    reference.text_by_speaker[channel[2:]],
                    clean_model_segment(transcript.text, language),
                    language=language,
                    metric=unit,
                ).counts
                # One physical channel is one speaker channel, scored over the clip's length.
                metrics[unit] = sample_metric(
                    {
                        **asdict(counts),
                        "numerator": counts.numerator,
                        "denominator": counts.denominator,
                        "value": counts.error_rate,
                    },
                    language,
                    unit,
                    reference.evaluation_duration_s,
                    speaker_channels=1,
                )
        return _cap_text_metrics(
            {"language": reference.language, "condition": channel, "metrics": metrics, "unavailable": {}}
        )
    # pyannoteAI transcription jobs label every word with a Precision-3 speaker; the leaderboard read their words.
    word_activity = model.backend in {
        "aws-transcribe",
        "elevenlabs",
        "mai-transcribe",
        "gemini-transcribe",
        "xai-grok",
    } or (model.backend == "pyannote-api" and model.transcribes)
    blob = _blob(
        transcript,
        diarizes=model.diarizes,
        word_activity=word_activity,
        check_word_coverage=model.backend == "mai-transcribe",
    )
    return score_sample(
        reference,
        blob,
        condition="mono",
        transcribes=model.transcribes,
        diarizes=model.diarizes,
        provider=TIMELINE_PROVIDERS.get(model.backend),
    )


def score_failed_task(clip: BenchmarkClip, channel: str, model) -> dict:
    """Score a failed request as a prediction of no speech, as the leaderboard does.

    Text is 100% error (every reference unit deleted). On mixed audio a diarizing model also gets
    DER and JER of 100% (all speech missed, no false alarm or confusion), speaker count accuracy 0
    and a speaker count error equal to the number of reference speakers.
    """
    return score_connector_output(clip, Transcript(text=""), channel, model)


def write_run_scores(records: list[dict], destination: Path, failures: Sequence[dict] = ()) -> None:
    """Consolidate this run's scored responses, including pairs split across workers.

    A task whose latest outcome is a failure is scored from its failure row's 100% scores.
    """
    succeeded = {(record["sample_id"], record["channel"]) for record in records}
    failed = {
        (failure["sample_id"], failure["channel"]): failure
        for failure in failures
        if failure.get("scores") is not None and (failure["sample_id"], failure["channel"]) not in succeeded
    }
    output, pairs = [], {}
    for record in [*records, *failed.values()]:
        result = record.get("scores")
        if result is None:
            continue
        row = {
            "sample_id": record["sample_id"],
            "model": record["model"],
            "run_id": record.get("scoring_run_id", record.get("dataset_revision")),
            "run_config_sha256": record.get("run_config_sha256"),
            "dataset_source_id": record.get("dataset_source_id"),
            "result": result,
        }
        if (record["sample_id"], record["channel"]) in failed:
            row["track_status"] = "failure_100"
        output.append(row)
        if record["channel"] in {"ch1", "ch2"}:
            key = (record["sample_id"], record["model"])
            channels = pairs.setdefault(key, {})
            if record["channel"] in channels:
                raise ValueError("duplicate physical channel in scored run")
            channels[record["channel"]] = row
    for channels in pairs.values():
        if set(channels) != {"ch1", "ch2"}:
            continue
        left, right = (channels[ch] for ch in ("ch1", "ch2"))
        metrics = {}
        for name in left["result"]["metrics"].keys() & right["result"]["metrics"].keys():
            a, b = left["result"]["metrics"][name], right["result"]["metrics"][name]
            # Each channel is one response, already capped at its own reference length; the pair sums the two.
            combined = {k: a.get(k, 0) + b.get(k, 0) for k in a.keys() | b.keys() if k != "value"}
            expected = combined.pop("expected_reference_units", 0)
            if combined["denominator"]:
                combined["value"] = combined["numerator"] / combined["denominator"]
                if name in TEXT_METRICS:
                    # Insertions on an empty-reference channel are not capped, so the pair's rate is capped here.
                    combined["value"] = min(combined["value"], 1.0)
            elif combined["numerator"] and expected:
                # Both references empty: both channels' expected units, as score_sample does for the clip,
                # capped at 100% like every text score.
                combined["expected_reference_units"] = expected
                combined["value"] = min(combined["numerator"] / expected, 1.0)
            else:
                combined["value"] = None
            metrics[name] = combined
        unavailable = {ch: row["result"]["unavailable"] for ch, row in channels.items() if row["result"]["unavailable"]}
        output.append(
            {
                **{key: value for key, value in left.items() if key != "track_status"},
                "result": {
                    "language": left["result"]["language"],
                    "condition": "dual",
                    "metrics": metrics,
                    "unavailable": unavailable,
                },
            }
        )
    path = destination / "scores.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in output))
    temporary.replace(path)
