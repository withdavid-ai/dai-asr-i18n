from __future__ import annotations

import dataclasses
import importlib.metadata
from pathlib import Path

import pytest

from dai_asr_i18n.inference import load_run_config, registry
from dai_asr_i18n.inference.base import InferenceBackend, Transcript
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.runner import _implementation_identity


class PluginBackend(InferenceBackend):
    def __init__(self, model: ModelConfig):
        self.model = model

    @property
    def identity(self) -> dict[str, object]:
        return {"backend": self.model.backend}

    def preflight(self) -> dict[str, object]:
        return {"ok": True}

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        raise NotImplementedError


class FakeDistribution:
    def __init__(self, name: str):
        self.name = name


class FakeEntryPoint:
    def __init__(self, name: str, target: object, distribution: str = "private-backends"):
        self.name = name
        self.value = f"private_backends:{name}"
        self.dist = FakeDistribution(distribution)
        self.loaded = False
        self._target = target

    def load(self) -> object:
        self.loaded = True
        return self._target


def _register(monkeypatch: pytest.MonkeyPatch, *entry_points: FakeEntryPoint) -> None:
    registered = list(entry_points)

    def fake_entry_points(*, group: str):
        assert group == registry.ENTRY_POINT_GROUP
        return registered

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)


def _config(backend: str):
    config = load_run_config("whisper-tiny-cpu-smoke")
    return dataclasses.replace(config, model=dataclasses.replace(config.model, backend=backend))


def test_every_built_in_backend_name_resolves_without_entry_points(monkeypatch: pytest.MonkeyPatch):
    _register(monkeypatch)

    for name, factory in registry.BUILT_IN_BACKENDS.items():
        assert registry.backend_factory(name) is factory
    assert registry.backend_names() == tuple(sorted(registry.BUILT_IN_BACKENDS))


def test_a_registered_backend_is_constructed_from_its_entry_point(monkeypatch: pytest.MonkeyPatch):
    entry_point = FakeEntryPoint("private-model", PluginBackend)
    _register(monkeypatch, entry_point)

    backend = registry.backend_for(_config("private-model"))

    assert isinstance(backend, PluginBackend)
    assert backend.model.backend == "private-model"
    assert "private-model" in registry.backend_names()


def test_only_the_named_entry_point_is_imported(monkeypatch: pytest.MonkeyPatch):
    wanted = FakeEntryPoint("private-model", PluginBackend)
    other = FakeEntryPoint("other-model", PluginBackend)
    _register(monkeypatch, wanted, other)

    registry.backend_factory("private-model")

    assert wanted.loaded
    assert not other.loaded


def test_a_package_cannot_take_over_a_built_in_name(monkeypatch: pytest.MonkeyPatch):
    _register(monkeypatch, FakeEntryPoint("deepgram", PluginBackend))

    with pytest.raises(ValueError, match="'deepgram' is built in and also registered by private_backends:deepgram"):
        registry.backend_factory("deepgram")


def test_two_packages_cannot_register_the_same_name(monkeypatch: pytest.MonkeyPatch):
    _register(
        monkeypatch,
        FakeEntryPoint("private-model", PluginBackend, "first-package"),
        FakeEntryPoint("private-model", PluginBackend, "second-package"),
    )

    with pytest.raises(ValueError, match="registered more than once.*first-package.*second-package"):
        registry.backend_factory("private-model")


def test_an_unknown_name_is_refused(monkeypatch: pytest.MonkeyPatch):
    _register(monkeypatch)

    with pytest.raises(ValueError, match="unsupported inference backend 'no-such-model'"):
        registry.backend_for(_config("no-such-model"))


def test_an_entry_point_must_build_an_inference_backend(monkeypatch: pytest.MonkeyPatch):
    _register(monkeypatch, FakeEntryPoint("private-model", lambda model: object()))

    with pytest.raises(TypeError, match="did not return an InferenceBackend"):
        registry.backend_for(_config("private-model"))


def test_a_built_in_backend_keeps_its_implementation_identity(monkeypatch: pytest.MonkeyPatch):
    _register(monkeypatch)
    backend = registry.backend_for(load_run_config("whisper-tiny-cpu-smoke"))

    assert set(_implementation_identity(backend)) == {"package_version", "source_sha256"}


def test_a_registered_backend_adds_its_package_version(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(PluginBackend, "__module__", "private_backends.models")
    distributions = {"private_backends": ["private-backends"]}
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: distributions)
    monkeypatch.setenv("DAI_ASR_I18N_PACKAGE_VERSION", "9.9.9")
    monkeypatch.setattr(importlib.metadata, "version", {"private-backends": "3.1.0"}.__getitem__)
    backend = PluginBackend(_config("private-model").model)

    identity = _implementation_identity(backend)

    assert identity["backend_package"] == {"module": "private_backends", "name": "private-backends", "version": "3.1.0"}


def test_a_backend_from_an_installed_distribution_runs_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    site = tmp_path / "site"
    package = site / "private_backends_demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from dai_asr_i18n.inference.base import InferenceBackend\n"
        "\n"
        "class DemoBackend(InferenceBackend):\n"
        "    def __init__(self, model):\n"
        "        self.model = model\n"
        "\n"
        "    @property\n"
        "    def identity(self):\n"
        "        return {'backend': self.model.backend}\n"
        "\n"
        "    def preflight(self):\n"
        "        return {'ok': True}\n"
        "\n"
        "    def transcribe(self, audio_path, *, language):\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    info = site / "private_backends_demo-1.4.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: private-backends-demo\nVersion: 1.4.0\n", encoding="utf-8"
    )
    (info / "top_level.txt").write_text("private_backends_demo\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(
        "[dai_asr_i18n.backends]\ndemo-model = private_backends_demo:DemoBackend\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(site))

    backend = registry.backend_for(_config("demo-model"))

    assert type(backend).__name__ == "DemoBackend"
    assert "demo-model" in registry.backend_names()
    assert _implementation_identity(backend)["backend_package"] == {
        "module": "private_backends_demo",
        "name": "private-backends-demo",
        "version": "1.4.0",
    }
