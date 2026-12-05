"""Serializable result and sufficient-statistic models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

Metric = Literal["wer", "cer", "ser"]


@dataclass(frozen=True, slots=True)
class EditCounts:
    """Levenshtein substitution/deletion/insertion/hit counts."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def numerator(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def denominator(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def error_rate(self) -> float:
        if self.denominator == 0:
            return 0.0 if self.numerator == 0 else 1.0
        return self.numerator / self.denominator

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
            hits=self.hits + other.hits,
        )


def capped_errors(counts: EditCounts) -> int:
    """One track's errors capped at its reference length (100%), as the leaderboard scores each track."""
    return min(counts.numerator, counts.denominator) if counts.denominator else counts.numerator


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0 if numerator == 0 else 1.0
    return numerator / denominator


def capped_error_rate(counts: EditCounts) -> float:
    return _rate(capped_errors(counts), counts.denominator)


@dataclass(frozen=True, slots=True)
class Score:
    """One normalized reference/hypothesis score and its lineage."""

    language: str | None
    profile: str
    metric: Metric
    source_metric: Metric
    unit: str
    normalizer: str
    normalization_policy: str
    metric_policy: str
    scoring_policy: str
    reference_normalized: str
    hypothesis_normalized: str
    counts: EditCounts

    @property
    def value(self) -> float:
        return capped_error_rate(self.counts)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("counts")
        value.update(asdict(self.counts))
        value["numerator"] = capped_errors(self.counts)
        value["numerator_uncapped"] = self.counts.numerator
        value["denominator"] = self.counts.denominator
        value["value"] = self.value
        return value


@dataclass(frozen=True, slots=True)
class AggregateScore:
    """Micro-average of scores sharing language, profile, metric, and normalizer lineage."""

    language: str | None
    profile: str
    metric: Metric
    source_metric: Metric
    unit: str
    normalizer: str
    normalization_policy: str
    metric_policy: str
    scoring_policy: str
    items: int
    counts: EditCounts
    capped_numerator: int | None = None

    @property
    def numerator(self) -> int:
        """Sum of each item's capped errors; the raw sum when items were not capped one by one."""
        return self.counts.numerator if self.capped_numerator is None else self.capped_numerator

    @property
    def value(self) -> float:
        return _rate(self.numerator, self.counts.denominator)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("counts")
        value.pop("capped_numerator")
        value.update(asdict(self.counts))
        value["numerator"] = self.numerator
        value["numerator_uncapped"] = self.counts.numerator
        value["denominator"] = self.counts.denominator
        value["value"] = self.value
        return value


@dataclass(frozen=True, slots=True)
class RecordAggregate:
    """Micro-average with caller-selected dataset dimensions such as model and channel."""

    dimensions: dict[str, Any]
    score: AggregateScore

    @property
    def value(self) -> float:
        return self.score.value

    def to_dict(self) -> dict[str, Any]:
        return {"dimensions": dict(self.dimensions), **self.score.to_dict()}


__all__ = ["AggregateScore", "EditCounts", "Metric", "RecordAggregate", "Score", "capped_error_rate", "capped_errors"]
