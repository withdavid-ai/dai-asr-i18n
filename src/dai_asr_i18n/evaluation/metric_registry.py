"""Metrics from other installed packages, scored beside the built-in ones when a caller names them.

The built-in metrics (WER, CER, SER, cpWER, DER, JER, speaker count and their variants) are computed by
`score_sample` and are always the same. Another package adds a metric through the `dai_asr_i18n.metrics`
entry-point group: the entry point's name is the metric's name, and its value is a callable

    score(reference, hypothesis, *, condition, transcribes, diarizes) -> {row_name: {numerator, denominator, value}}

called with the same arguments `score_sample` validated. Each row name must be the metric's name or start
with it and an underscore, so a metric cannot overwrite a built-in row or another metric's. For example, in
that package's `pyproject.toml`:

    [project.entry-points."dai_asr_i18n.metrics"]
    my_metric = "my_package.metrics:score"

A registered metric runs only when a caller names it, so results without one are unchanged. A metric name
can be registered by one package only, and never one of `BUILT_IN_METRICS`.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Mapping
from typing import Any

ENTRY_POINT_GROUP = "dai_asr_i18n.metrics"

BUILT_IN_METRICS = frozenset({"wer", "cer", "ser", "cpwer", "cpcer", "cpser", "der", "jer", "sca", "spk_count_mae"})

MetricFunction = Callable[..., Mapping[str, Mapping[str, Any]]]


def _registered() -> dict[str, list[importlib.metadata.EntryPoint]]:
    found: dict[str, list[importlib.metadata.EntryPoint]] = {}
    for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        found.setdefault(entry_point.name, []).append(entry_point)
    return found


def _describe(entry_point: importlib.metadata.EntryPoint) -> str:
    distribution = entry_point.dist.name if entry_point.dist is not None else "an unknown package"
    return f"{entry_point.value} from {distribution}"


def metric_names() -> tuple[str, ...]:
    """The names of every registered metric. Built-in metrics are not listed: they always run."""

    return tuple(sorted(_registered()))


def _entry_point(name: str) -> importlib.metadata.EntryPoint:
    registered = _registered().get(name, [])
    if name in BUILT_IN_METRICS:
        raise ValueError(
            f"metric {name!r} is built in"
            + (" and also registered by " + ", ".join(_describe(e) for e in registered) if registered else "")
        )
    if len(registered) > 1:
        raise ValueError(
            f"metric {name!r} is registered more than once: " + ", ".join(_describe(e) for e in registered)
        )
    if not registered:
        raise ValueError(f"unknown metric {name!r}; registered: {', '.join(metric_names()) or 'none'}")
    return registered[0]


def metric_function(name: str) -> MetricFunction:
    """The callable that scores `name`. Only the matching entry point is imported."""

    entry_point = _entry_point(name)
    function = entry_point.load()
    if not callable(function):
        raise TypeError(f"entry point {_describe(entry_point)} for metric {name!r} is not callable")
    return function


def metric_package(name: str) -> dict[str, str | None]:
    """The installed package that registers `name`, with its version, so a scored row records which code made it."""

    entry_point = _entry_point(name)
    distribution = entry_point.dist
    return {
        "entry_point": entry_point.value,
        "name": distribution.name if distribution is not None else None,
        "version": distribution.version if distribution is not None else None,
    }


def score_registered(
    names: tuple[str, ...] | list[str],
    existing: Mapping[str, Any],
    **arguments: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str | None]]]:
    """Score each named metric. Returns the new metric rows and, per metric, the package that made them."""

    if len(set(names)) != len(names):
        raise ValueError(f"metric named more than once: {list(names)}")
    rows: dict[str, dict[str, Any]] = {}
    packages: dict[str, dict[str, str | None]] = {}
    for name in names:
        result = metric_function(name)(**arguments)
        for row, value in result.items():
            if row != name and not row.startswith(name + "_"):
                raise ValueError(f"metric {name!r} returned row {row!r}; its rows must be {name!r} or {name}_*")
            if row in existing or row in rows:
                raise ValueError(f"metric {name!r} returned row {row!r}, which another metric already wrote")
            missing = {"numerator", "denominator", "value"} - set(value)
            if missing:
                raise ValueError(f"metric {name!r} row {row!r} lacks {sorted(missing)}")
            rows[row] = dict(value)
        packages[name] = metric_package(name)
    return rows, packages
