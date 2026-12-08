"""Nemotron 3 Diarization reproduces the leaderboard run: pinned settings, bypassed postprocessing, 0.5 threshold.

The expected values are the ones the internal leaderboard run recorded in every output's provider_meta
(subject nemotron3_ga_diarize, versions rosetta-s3-20261118-v1redo-fresh-v1 and rosetta-s3-20261113-minsr-fresh-v1).
NeMo, torch and the model are fakes; nothing here downloads or runs a model.
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends import nemo_asr
from dai_asr_i18n.inference.backends.nemo_asr import (
    NEMOTRON3_DIARIZATION_OPTIONS,
    NemotronDiarizationBackend,
    nemotron_diarization_segments,
)
from dai_asr_i18n.model_configs import model_config

# provider_meta of the leaderboard rows (identical in every sampled v1 redo and v2 row).
RECORDED = {
    "checkpoint": "nvidia/Nemotron-3-Diarization",
    "checkpoint_revision": "f667ed73aee57d40cc39428eb768b4fd87a0a29e",
    "checkpoint_sha256": "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d",
    "nemo_commit": "cf724ac337d1ebc7d0dda1e23fb80916f52927a5",
    "streaming_config": {
        "spkcache_len": 264,
        "fifo_len": 40,
        "chunk_len": 340,
        "chunk_right_context": 40,
        "spkcache_update_period": 300,
        "chunk_left_context": 0,
    },
    "precision": "torch.bfloat16",
    "batch_size": 1,
    "gpu": "A100",
    "compile_encoder": False,
    "bypass_postprocessing": True,
    "threshold": 0.5,
    "output_subsampling_factor": 1,
    "output_frame_stride_ms": 10.0,
}
COMMIT = RECORDED["nemo_commit"]
SPEAKERS = 8


def _config():
    return load_run_config("nemotron-3-diarization").model


def _audio(path: Path, duration_s: float = 1.0, rate: int = 16_000, channels: int = 1) -> Path:
    shape = (round(rate * duration_s),) if channels == 1 else (round(rate * duration_s), channels)
    sf.write(path, np.zeros(shape, dtype=np.float32), rate, subtype="PCM_16")
    return path


class _Tensor:
    """Just enough of a torch tensor: float(), cpu(), numpy()."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def _probabilities(frames: int, active: dict[int, list[tuple[int, int, float]]]) -> np.ndarray:
    """[1, frames, 8] probabilities: 0.1 everywhere, `value` on [first, last) frames of the given speakers."""
    values = np.full((1, frames, SPEAKERS), 0.1, dtype=np.float32)
    for speaker, spans in active.items():
        for first, last, value in spans:
            values[0, first:last, speaker] = value
    return values


def _binarize_bypass(column: np.ndarray, frame_s: float) -> list[list[float]]:
    """NeMo cf724ac3 binarization_vectorized with the bypass parameters: onset = offset = 0.5, no padding.

    Above 0.5 switches on, below 0.5 switches off, exactly 0.5 keeps the previous state.
    """
    state, above = False, []
    for value in column:
        if value > 0.5:
            state = True
        elif value < 0.5:
            state = False
        above.append(state)
    padded = np.concatenate([[0.0], np.asarray(above, dtype=float), [0.0]])
    diff = padded[1:] - padded[:-1]
    starts, ends = np.where(diff > 0.5)[0], np.where(diff < -0.5)[0]
    return [[round(s * frame_s, 2), round(e * frame_s, 2)] for s, e in zip(starts, ends, strict=True)]


class _Modules(SimpleNamespace):
    pass


class _FakeModel:
    def __init__(self, probabilities, *, chunk_left_context=0, output_subsampling_factor=1, extra_tensors=0):
        self.probabilities = probabilities
        self.extra_tensors = extra_tensors
        self.output_subsampling_factor = output_subsampling_factor
        self.dtype = "torch.float32"
        self.events: list = []
        self.sortformer_modules = _Modules(
            spkcache_len=188,
            fifo_len=188,
            chunk_len=188,
            chunk_right_context=1,
            spkcache_update_period=188,
            chunk_left_context=chunk_left_context,
        )

    def to(self, dtype):
        self.events.append(("to", dtype))
        self.dtype = f"torch.{dtype}"
        return self

    def eval(self):
        self.events.append(("eval",))
        return self

    def _check_streaming_parameters(self):
        self.events.append(("check", dict(vars(self.sortformer_modules))))

    def diarize(self, **kwargs):
        self.events.append(("diarize", kwargs))
        tensors = [_Tensor(self.probabilities)] * (1 + self.extra_tensors)
        return [["ignored postprocessed turn"]], tensors


def _install_nemo(monkeypatch: pytest.MonkeyPatch, model: _FakeModel, *, bf16: bool = True) -> dict:
    """Stub torch, pytorch_lightning and the NeMo entry points the backend uses; record every call."""
    calls: dict = {"order": []}

    @contextlib.contextmanager
    def autocast(device_type, dtype):
        calls["autocast"] = (device_type, dtype)
        yield

    torch = SimpleNamespace(
        bfloat16="bfloat16",
        inference_mode=contextlib.nullcontext,
        autocast=autocast,
        cuda=SimpleNamespace(is_bf16_supported=lambda: bf16),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False)),
        set_float32_matmul_precision=lambda value: calls["order"].append(("matmul", value)),
    )

    def seed_everything(seed):
        calls["order"].append(("seed", seed, torch.backends.cudnn.deterministic))

    class SortformerEncLabelModel:
        @staticmethod
        def restore_from(path, map_location=None):
            calls["order"].append(("restore", path, map_location, torch.backends.cudnn.deterministic))
            return model

    def load_postprocessing_from_yaml(path=None):
        calls["postprocessing_yaml"] = path
        return {"nemo": "default postprocessing parameters"}

    def predlist_to_timestamps(**kwargs):
        calls["predlist"] = kwargs
        if kwargs["bypass_postprocessing"] is not True:
            raise AssertionError("postprocessing must be bypassed")
        frame_s = 0.01 * kwargs["unit_10ms_frame_count"]
        matrix = kwargs["batch_preds_list"][0].numpy()[0]
        return [[_binarize_bypass(matrix[:, speaker], frame_s) for speaker in range(matrix.shape[1])]]

    def generate_diarization_output_lines(speaker_timestamps, model_spk_num):
        calls["model_spk_num"] = model_spk_num
        return [
            f"{start:.3f} {end:.3f} speaker_{speaker}"
            for speaker in range(model_spk_num)
            for start, end in speaker_timestamps[speaker]
        ]

    modules = {
        "torch": torch,
        "pytorch_lightning": SimpleNamespace(seed_everything=seed_everything),
        "nemo": ModuleType("nemo"),
        "nemo.collections": ModuleType("nemo.collections"),
        "nemo.collections.asr": ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.models": SimpleNamespace(SortformerEncLabelModel=SortformerEncLabelModel),
        "nemo.collections.asr.parts": ModuleType("nemo.collections.asr.parts"),
        "nemo.collections.asr.parts.utils": ModuleType("nemo.collections.asr.parts.utils"),
        "nemo.collections.asr.parts.utils.speaker_utils": SimpleNamespace(
            generate_diarization_output_lines=generate_diarization_output_lines
        ),
        "nemo.collections.asr.parts.utils.vad_utils": SimpleNamespace(
            load_postprocessing_from_yaml=load_postprocessing_from_yaml,
            predlist_to_timestamps=predlist_to_timestamps,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    calls["torch"] = torch
    return calls


@pytest.fixture
def checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake .nemo file that hashes to the pinned checksum, installed NeMo at the pinned commit."""
    path = tmp_path / "Nemotron-3-Diarization.nemo"
    path.write_bytes(b"released checkpoint")
    real = nemo_asr._sha256_file
    monkeypatch.setattr(
        nemo_asr,
        "_sha256_file",
        lambda p: RECORDED["checkpoint_sha256"] if Path(p) == path else real(p),
    )
    monkeypatch.setenv("DAI_ASR_I18N_NEMOTRON_DIARIZATION_CHECKPOINT", str(path))
    monkeypatch.delenv("DAI_ASR_I18N_NEMOTRON_DIARIZATION_PIP_FREEZE", raising=False)
    monkeypatch.setattr(nemo_asr, "_installed_nemo_commit", lambda: COMMIT)
    return path


def test_run_profile_matches_the_recorded_leaderboard_run():
    config = load_run_config("nemotron-3-diarization")
    assert config.channels == ("mono",)
    assert config.sample_rate_hz == 16_000
    model = config.model
    assert model.backend == "nemo-sortformer"
    assert model.model_id == RECORDED["checkpoint"]
    assert model.revision == RECORDED["checkpoint_revision"]
    assert (model.device, model.compute_type) == ("cuda", "bfloat16")
    assert model.transcribes is False and model.diarizes is True
    options = model.options
    assert options["checkpoint_sha256"] == RECORDED["checkpoint_sha256"]
    assert options["nemo_commit"] == RECORDED["nemo_commit"]
    assert dict(options["streaming"]) == RECORDED["streaming_config"]
    assert options["batch_size"] == RECORDED["batch_size"]
    assert options["postprocessing"] == "bypass"
    assert options["threshold"] == RECORDED["threshold"]
    assert options["max_speakers"] == SPEAKERS
    assert (options["seed"], options["float32_matmul_precision"], options["cudnn_deterministic"]) == (
        42,
        "highest",
        True,
    )


def test_model_card_states_the_same_operating_point():
    parameters = model_config("nemotron3_diarize").parameters
    assert parameters["runtime"] == f"NVIDIA-NeMo/Speech@{COMMIT}"
    assert parameters["checkpoint_sha256"] == RECORDED["checkpoint_sha256"]
    assert parameters["gpu"] == RECORDED["gpu"]
    assert parameters["precision"] == "bfloat16"
    assert parameters["postprocessing"] == "bypass"
    assert parameters["threshold"] == RECORDED["threshold"]
    assert parameters["batch_size"] == RECORDED["batch_size"]
    assert dict(parameters["streaming"]) == RECORDED["streaming_config"]


@pytest.mark.parametrize(
    ("change", "value"),
    [
        ("compute_type", "float32"),
        ("device", "cpu"),
        ("revision", "0" * 40),
        ("postprocessing", "nemo_default"),
        ("threshold", 0.4),
        ("nemo_commit", "00278b0bd95bb2b8174b88012aa21b003c59d2e9"),
        ("batch_size", 32),
        ("max_speakers", 4),
        ("chunk_left_context", 1),
        ("checkpoint_sha256", "0" * 64),
        ("extra", True),
    ],
)
def test_backend_refuses_any_setting_other_than_the_leaderboard_run(change, value):
    config = _config()
    if change in {"compute_type", "device", "revision"}:
        config = replace(config, **{change: value})
    elif change == "chunk_left_context":
        config = replace(
            config, options={**config.options, "streaming": {**config.options["streaming"], change: value}}
        )
    else:
        config = replace(config, options={**config.options, change: value})
    with pytest.raises(ValueError):
        NemotronDiarizationBackend(config)


def test_identity_names_the_pinned_runtime_and_checkpoint():
    identity = NemotronDiarizationBackend(_config()).identity
    assert identity["backend_version"] == f"NVIDIA-NeMo/Speech@{COMMIT}"
    assert identity["checkpoint_sha256"] == RECORDED["checkpoint_sha256"]
    assert identity["compute_type"] == "bfloat16"
    assert dict(identity["options"]["streaming"]) == RECORDED["streaming_config"]


def test_load_applies_the_leaderboard_settings_in_order(monkeypatch, checkpoint):
    model = _FakeModel(_probabilities(100, {}))
    calls = _install_nemo(monkeypatch, model)
    backend = NemotronDiarizationBackend(_config())
    assert backend.load() is model
    # Seed and deterministic cuDNN before the restore; matmul precision "highest"; restore straight onto CUDA.
    assert calls["order"] == [
        ("seed", 42, False),
        ("matmul", "highest"),
        ("restore", str(checkpoint), "cuda", True),
    ]
    assert calls["torch"].backends.cudnn.deterministic is True
    assert model.events[0] == ("to", "bfloat16")
    assert model.events[1] == ("eval",)
    # Every streaming setting is applied before NeMo checks them; nothing else is changed.
    assert model.events[2] == ("check", RECORDED["streaming_config"])
    assert backend.applied_streaming == RECORDED["streaming_config"]
    assert backend.load() is model  # loaded once


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("nemo_commit", "NeMo"),
        ("bf16", "BF16"),
        ("checkpoint", "checkpoint_sha256"),
        ("left_context", "chunk_left_context"),
        ("frames", "10 ms"),
    ],
)
def test_load_fails_closed(monkeypatch, checkpoint, setup, message):
    model = _FakeModel(
        _probabilities(100, {}),
        chunk_left_context=1 if setup == "left_context" else 0,
        output_subsampling_factor=8 if setup == "frames" else 1,
    )
    _install_nemo(monkeypatch, model, bf16=setup != "bf16")
    if setup == "nemo_commit":
        monkeypatch.setattr(nemo_asr, "_installed_nemo_commit", lambda: "00278b0bd95bb2b8174b88012aa21b003c59d2e9")
    if setup == "checkpoint":
        checkpoint.write_bytes(b"other")
        monkeypatch.setattr(nemo_asr, "_sha256_file", lambda p: "0" * 64)
    with pytest.raises((RuntimeError, ValueError), match=message):
        NemotronDiarizationBackend(_config()).load()


def test_preflight_requires_the_pinned_nemo_commit(monkeypatch):
    monkeypatch.setattr(nemo_asr, "_installed_nemo_commit", lambda: COMMIT)
    assert NemotronDiarizationBackend(_config()).preflight()["ok"] is True
    monkeypatch.setattr(nemo_asr, "_installed_nemo_commit", lambda: None)
    result = NemotronDiarizationBackend(_config()).preflight()
    assert result["ok"] is False
    assert COMMIT in result["error"]


def test_transcribe_bypasses_postprocessing_and_binarizes_at_one_half(monkeypatch, checkpoint, tmp_path):
    # 1 s of audio = 100 frames of 10 ms. Speaker 0: 0.51 on frames 10-29, then exactly 0.5 on 30-39 (keeps "on"),
    # then 0.49. Speaker 3: 0.9 on 50-79. Speaker 5: exactly 0.5 from off, which stays off.
    probabilities = _probabilities(
        100,
        {0: [(10, 30, 0.51), (30, 40, 0.5)], 3: [(50, 80, 0.9)], 5: [(85, 95, 0.5)]},
    )
    probabilities[0, 40:50, 0] = 0.49
    model = _FakeModel(probabilities)
    calls = _install_nemo(monkeypatch, model)
    audio = _audio(tmp_path / "mono.wav")

    transcript = NemotronDiarizationBackend(_config()).transcribe(audio, language="en")

    assert model.events[-1] == ("diarize", {"audio": [str(audio)], "batch_size": 1, "include_tensor_outputs": True})
    assert calls["autocast"] == ("cuda", "bfloat16")
    predlist = calls["predlist"]
    assert predlist["bypass_postprocessing"] is True
    assert predlist["unit_10ms_frame_count"] == 1
    assert predlist["cfg_vad_params"] == {"nemo": "default postprocessing parameters"}
    assert calls["postprocessing_yaml"] is None
    assert predlist["audio_rttm_map_dict"] == {
        "clip": {"audio_filepath": str(audio), "offset": 0, "duration": pytest.approx(1.0)}
    }
    np.testing.assert_array_equal(predlist["batch_preds_list"][0].numpy(), probabilities)
    assert calls["model_spk_num"] == SPEAKERS

    # The API's own postprocessed turns are ignored; the turns come from the 0.5 binarization.
    assert [(s.speaker, s.start_s, s.end_s, s.text) for s in transcript.segments] == [
        ("speaker_0", 0.1, 0.4, ""),
        ("speaker_3", 0.5, 0.8, ""),
    ]
    assert transcript.text == ""
    assert transcript.language == "en"
    assert transcript.duration_s == pytest.approx(1.0)
    metadata = transcript.metadata
    for key in (
        "checkpoint_sha256",
        "nemo_commit",
        "streaming_config",
        "precision",
        "batch_size",
        "compile_encoder",
        "bypass_postprocessing",
        "threshold",
        "output_subsampling_factor",
        "output_frame_stride_ms",
    ):
        assert metadata[key] == RECORDED[key], key
    assert metadata["probs_shape"] == [100, SPEAKERS]
    assert (metadata["n_speakers"], metadata["n_segments"]) == (2, 2)


@pytest.mark.parametrize(
    ("probabilities", "extra", "message"),
    [
        (np.full((1, 100, 4), 0.1), 0, "shape"),
        (np.full((2, 100, SPEAKERS), 0.1), 0, "shape"),
        (np.full((1, 100, SPEAKERS), np.nan), 0, "probabilities"),
        (np.full((1, 100, SPEAKERS), 1.5), 0, "probabilities"),
        (np.full((1, 100, SPEAKERS), -0.1), 0, "probabilities"),
        (np.full((1, 120, SPEAKERS), 0.1), 0, "timeline"),
        (np.full((1, 100, SPEAKERS), 0.1), 1, "exactly one"),
    ],
)
def test_malformed_model_output_fails(monkeypatch, checkpoint, tmp_path, probabilities, extra, message):
    _install_nemo(monkeypatch, _FakeModel(probabilities, extra_tensors=extra))
    with pytest.raises(ValueError, match=message):
        NemotronDiarizationBackend(_config()).transcribe(_audio(tmp_path / "mono.wav"), language=None)


@pytest.mark.parametrize(("rate", "channels"), [(8_000, 1), (16_000, 2)])
def test_only_the_prepared_16_khz_mono_mix_is_accepted(monkeypatch, checkpoint, tmp_path, rate, channels):
    _install_nemo(monkeypatch, _FakeModel(_probabilities(100, {})))
    audio = _audio(tmp_path / "input.wav", rate=rate, channels=channels)
    with pytest.raises(ValueError, match="16 kHz mono"):
        NemotronDiarizationBackend(_config()).transcribe(audio, language=None)


def test_turn_parsing_never_drops_clamps_or_invents_a_turn():
    assert [(s.start_s, s.end_s, s.speaker) for s in nemotron_diarization_segments(["0.000 1.020 speaker_7"], 1.0)] == [
        (0.0, 1.02, "speaker_7")
    ]
    for line in ("0.500 0.500 speaker_0", "0.600 0.500 speaker_0", "-0.010 0.500 speaker_0", "0.0 1.03 speaker_0"):
        with pytest.raises(ValueError, match="interval"):
            nemotron_diarization_segments([line], 1.0)
    with pytest.raises(ValueError):
        nemotron_diarization_segments(["0.0 nan speaker_0"], 1.0)


def test_options_constant_is_the_profile():
    options = dict(_config().options)
    options["streaming"] = dict(options["streaming"])
    assert options == NEMOTRON3_DIARIZATION_OPTIONS
