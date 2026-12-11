from __future__ import annotations

import importlib.metadata

import pytest
from test_evaluation_workflow import blob, reference

from dai_asr_i18n import score_sample
from dai_asr_i18n.evaluation import metric_registry

HYPOTHESIS = blob("hello there")


class FakeDistribution:
    def __init__(self, name: str, version: str = "0.3.1"):
        self.name = name
        self.version = version


class FakeEntryPoint:
    def __init__(self, name: str, target: object, distribution: str = "private-metrics"):
        self.name = name
        self.value = f"private_metrics:{name}"
        self.dist = FakeDistribution(distribution)
        self.loaded = False
        self._target = target

    def load(self) -> object:
        self.loaded = True
        return self._target


def _register(monkeypatch: pytest.MonkeyPatch, *entry_points: FakeEntryPoint) -> None:
    def fake_entry_points(*, group: str):
        assert group == metric_registry.ENTRY_POINT_GROUP
        return list(entry_points)

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)


def semantic(reference, hypothesis, *, condition, transcribes, diarizes):
    return {"swer": {"numerator": 1, "denominator": 4, "value": 0.25}}


def _score(**kwargs):
    return score_sample(reference(), HYPOTHESIS, condition="mono", transcribes=True, diarizes=False, **kwargs)


def test_no_extra_metric_leaves_the_result_unchanged(monkeypatch):
    before = _score()
    _register(monkeypatch, FakeEntryPoint("swer", semantic))
    assert _score() == before
    assert "metric_packages" not in before


def test_a_named_metric_adds_its_rows_and_records_its_package(monkeypatch):
    before = _score()
    _register(monkeypatch, FakeEntryPoint("swer", semantic))
    result = _score(extra_metrics=["swer"])
    assert result["metrics"] == {**before["metrics"], "swer": {"numerator": 1, "denominator": 4, "value": 0.25}}
    assert result["metric_packages"] == {
        "swer": {"entry_point": "private_metrics:swer", "name": "private-metrics", "version": "0.3.1"}
    }


def test_only_the_named_entry_point_is_loaded(monkeypatch):
    other = FakeEntryPoint("other", semantic)
    _register(monkeypatch, FakeEntryPoint("swer", semantic), other)
    _score(extra_metrics=["swer"])
    assert not other.loaded


def test_a_metric_cannot_write_a_built_in_row(monkeypatch):
    def overwrite(reference, hypothesis, **_):
        return {"wer": {"numerator": 0, "denominator": 1, "value": 0.0}}

    _register(monkeypatch, FakeEntryPoint("wer2", overwrite))
    with pytest.raises(ValueError, match="rows must be"):
        _score(extra_metrics=["wer2"])


def test_a_metric_row_must_carry_numerator_denominator_and_value(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("swer", lambda reference, hypothesis, **_: {"swer": {"value": 0.1}}))
    with pytest.raises(ValueError, match="lacks"):
        _score(extra_metrics=["swer"])


def test_a_built_in_name_cannot_be_registered(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("wer", semantic))
    with pytest.raises(ValueError, match="built in"):
        _score(extra_metrics=["wer"])


def test_a_name_registered_twice_fails(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("swer", semantic, "a"), FakeEntryPoint("swer", semantic, "b"))
    with pytest.raises(ValueError, match="more than once"):
        _score(extra_metrics=["swer"])


def test_an_unknown_metric_fails_and_lists_the_registered_ones(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("swer", semantic))
    with pytest.raises(ValueError, match="registered: swer"):
        _score(extra_metrics=["nope"])


def test_a_metric_named_twice_fails(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("swer", semantic))
    with pytest.raises(ValueError, match="more than once"):
        _score(extra_metrics=["swer", "swer"])


def test_metric_names_lists_registered_metrics(monkeypatch):
    _register(monkeypatch, FakeEntryPoint("swer", semantic), FakeEntryPoint("bleu", semantic))
    assert metric_registry.metric_names() == ("bleu", "swer")
