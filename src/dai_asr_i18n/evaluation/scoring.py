"""Evaluate benchmark references against prepared model outputs."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict

from dai_asr_i18n.evaluation.hypotheses import hypothesis_text_by_speaker, hypothesis_timeline, validate_hypothesis_blob
from dai_asr_i18n.evaluation.metric_registry import score_registered
from dai_asr_i18n.evaluation.model_text import clean_model_segments
from dai_asr_i18n.evaluation.references import BenchmarkReference
from dai_asr_i18n.scoring import score_pair, score_speakers
from dai_asr_i18n.scoring.diarization import der, jer, speaker_count
from dai_asr_i18n.scoring.empty_reference import sample_metric
from dai_asr_i18n.scoring.models import EditCounts, capped_error_rate, capped_errors

TEXT_METRICS = frozenset({"wer", "cer", "ser", "cpwer", "cpcer", "cpser"})


def _cap_text_metrics(result: dict, channel_capped: Mapping[str, int] | None = None) -> dict:
    """Cap each track's text error at its reference length (100%), as the leaderboard does.

    A track is one model response. A dual sample holds two, so ``channel_capped`` gives its errors with each
    physical channel capped at its own reference length before the two are summed.

    A row with an empty reference that already carries the empty-reference rate (``expected_reference_units``,
    from ``sample_metric``) keeps that rate, capped at 100%, instead of the 100% an empty reference would get.
    """
    for name, value in result["metrics"].items():
        if name in TEXT_METRICS:
            counts = EditCounts(value["substitutions"], value["deletions"], value["insertions"], value["hits"])
            value["numerator_uncapped"] = value["numerator"]
            value["numerator"] = (channel_capped or {}).get(name, capped_errors(counts))
            if "expected_reference_units" in value:
                value["value"] = min(value["value"], 1.0)
            elif counts.denominator:
                # Insertions on an empty-reference channel are not capped, so a dual rate is capped here.
                value["value"] = min(value["numerator"] / counts.denominator, 1.0)
            else:
                value["value"] = capped_error_rate(counts)
    return result


def score_sample(
    reference: BenchmarkReference,
    hypothesis: Mapping,
    *,
    condition: str,
    transcribes: bool,
    diarizes: bool,
    provider: str | None = None,
    extra_metrics: Sequence[str] = (),
) -> dict:
    """Return per-clip primitives, with timing failures separate from lexical scores.

    ``extra_metrics`` names metrics registered by other installed packages (see `metric_registry`). Each is
    scored after the built-in metrics, which it cannot change, and the result then records which package and
    version made its rows under ``metric_packages``. With none named the result is exactly as before.

    For dual, hypothesis is {ch1: prediction, ch2: prediction}; each physical
    channel is scored and capped independently. For mono it is one prediction. Empty
    successful output is {}, not a failed request. Missing requests must be
    recorded separately; they must not be silently converted to empty output.
    """
    if condition not in {"dual", "mono"}:
        raise ValueError("condition must be dual or mono")
    if not (transcribes or diarizes) or (condition == "dual" and not transcribes):
        raise ValueError(
            "no applicable metrics: dual requires transcription; mono requires transcription or diarization"
        )
    if condition == "dual" and set(hypothesis) != {"ch1", "ch2"}:
        raise ValueError("dual scoring requires both ch1 and ch2 artifacts")
    for blob in hypothesis.values() if condition == "dual" else (hypothesis,):
        validate_hypothesis_blob(blob)
    metrics, unavailable, channel_capped = {}, {}, {}
    lang = reference.language
    units = ["cer"] + (["ser"] if lang == "vi" else ["wer"] if lang not in {"zh", "ja", "th"} else [])

    def add_counts(key, counts):
        metrics[key] = {
            **asdict(counts),
            "numerator": counts.numerator,
            "denominator": counts.denominator,
            "value": counts.error_rate,
        }
        if key in units:
            # Both reference speakers are scored, over the clip's length.
            metrics[key] = sample_metric(
                metrics[key],
                lang,
                key,
                reference.evaluation_duration_s,
                speaker_channels=len(reference.text_by_speaker),
            )

    if transcribes:
        # Text metrics read each segment after the leaderboard's score-changing cleaning steps; timing reads the input.
        text_hypothesis = (
            {ch: clean_model_segments(blob, lang) for ch, blob in hypothesis.items()}
            if condition == "dual"
            else clean_model_segments(hypothesis, lang)
        )
        if condition == "dual":
            texts = {
                ch[2:]: " ".join(s.get("text") or "" for s in (blob.get("verbatim") or {}).get("segments", []))
                for ch, blob in text_hypothesis.items()
            }
            for unit in units:
                counts, channel_capped[unit] = EditCounts(), 0
                for speaker in ("1", "2"):
                    channel = score_pair(
                        reference.text_by_speaker[speaker], texts[speaker], language=lang, metric=unit
                    ).counts
                    counts += channel
                    channel_capped[unit] += capped_errors(channel)
                add_counts(unit, counts)
        else:
            texts = hypothesis_text_by_speaker(text_hypothesis)
            for unit in units:
                if diarizes:
                    counts = score_speakers(reference.text_by_speaker, texts, language=lang, metric=unit).counts
                else:
                    counts = score_pair(
                        reference.mixed_text,
                        " ".join(
                            s.get("text") or "" for s in (text_hypothesis.get("verbatim") or {}).get("segments", [])
                        ),
                        language=lang,
                        metric=unit,
                    ).counts
                add_counts(unit, counts)
        if condition == "dual" or diarizes:
            primary_unit = "cer" if lang in {"zh", "ja", "ko", "th"} else "ser" if lang == "vi" else "wer"
            for unit in [primary_unit] if sum(bool(t) for t in reference.text_by_speaker.values()) >= 2 else []:
                add_counts(
                    "cp" + unit, score_speakers(reference.text_by_speaker, texts, language=lang, metric=unit).counts
                )

    if condition == "mono" and diarizes:
        try:
            timeline = hypothesis_timeline(hypothesis, provider=provider, missing_invalid=True)
        except (ValueError, TypeError) as error:
            unavailable["diarization"] = str(error)
        else:
            kwargs = {"evaluation_duration_s": reference.evaluation_duration_s}
            for suffix, ref in (("_forced", reference.forced_timeline),):
                for collar, collar_suffix in ((0.0, ""), (0.25, "_c25")):
                    result = der(ref, timeline, collar_s=collar, **kwargs)
                    for component, numerator in (
                        ("", result.numerator),
                        ("_miss", result.missed_s),
                        ("_fa", result.false_alarm_s),
                        ("_conf", result.confusion_s),
                    ):
                        # Metric rows store DER speaker-time in milliseconds.
                        metrics["der" + suffix + collar_suffix + component] = {
                            "numerator": numerator * 1000,
                            "denominator": result.denominator * 1000,
                            "value": numerator / result.denominator if result.denominator else None,
                        }
                result = jer(ref, timeline, **kwargs)
                metrics["jer" + suffix] = {
                    "numerator": result.numerator,
                    "denominator": result.denominator,
                    "value": result.value,
                }
            count = speaker_count(reference.speaker_count_timeline, timeline, **kwargs)
            for key, value in (("sca", count.accuracy), ("spk_count_mae", count.absolute_error)):
                metrics[key] = {"numerator": value, "denominator": 1, "value": value}
    # Text errors are capped at the reference length (100%) per track, as in `run` and on the leaderboard.
    result = _cap_text_metrics(
        {"language": lang, "condition": condition, "metrics": metrics, "unavailable": unavailable}, channel_capped
    )
    if extra_metrics:
        rows, packages = score_registered(
            list(extra_metrics),
            result["metrics"],
            reference=reference,
            hypothesis=hypothesis,
            condition=condition,
            transcribes=transcribes,
            diarizes=diarizes,
        )
        result["metrics"].update(rows)
        result["metric_packages"] = packages
    return result
