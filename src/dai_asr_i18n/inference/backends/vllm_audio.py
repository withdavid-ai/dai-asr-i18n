"""Shared helpers for the open-weight vLLM transcription backends."""

from __future__ import annotations

import importlib.metadata
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dai_asr_i18n.inference.base import Transcript
from dai_asr_i18n.inference.config import ModelConfig
from dai_asr_i18n.inference.windowing import planned_audio_windows, stitch_transcripts

SAMPLE_RATE = 16_000
# vLLM's in-process engine core: one process per worker, as in the leaderboard runtime.
VLLM_ENVIRONMENT = {"TOKENIZERS_PARALLELISM": "false", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}


def check_config(config: ModelConfig, *, backend: str, label: str, options: set[str]) -> None:
    if config.backend != backend:
        raise ValueError(f"{label} backend cannot load backend {config.backend!r}")
    if config.revision is None:
        raise ValueError(f"{label} configs must pin model.revision to a full commit SHA")
    unknown = set(config.options) - options
    if unknown:
        raise ValueError(f"unsupported {label} options: {', '.join(sorted(unknown))}")


def base_language(language: str | None) -> str | None:
    return None if language is None else language.replace("_", "-").split("-")[0].lower()


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def vllm_preflight(config: ModelConfig, *, label: str, modules: tuple[str, ...]) -> tuple[bool, str | None]:
    """Check that the GPU runtime imports and, for CUDA configs, sees a device. Loads no weights."""
    try:
        for module in modules:
            __import__(module)
        import torch
    except ImportError:
        return False, f"{label} inference requires {', '.join(modules)} and torch"
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        return False, "the configuration requires CUDA but torch found no CUDA device"
    return True, None


def model_path(config: ModelConfig, *, environment_variable: str, allow_patterns: list[str] | None) -> str:
    """Use a prebuilt pinned snapshot when given one; otherwise fetch exactly the pinned revision."""
    path = os.environ.get(environment_variable)
    if path is not None:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(config.model_id, revision=config.revision, allow_patterns=allow_patterns)


def decode_audio(path: Path) -> tuple[Any, float]:
    """Decode to 16 kHz mono float32: the channel mean, then polyphase resampling if needed."""
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate <= 0 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("audio must be non-empty and finite, with a positive sample rate")
    duration = len(audio) / rate
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return np.ascontiguousarray(audio, dtype=np.float32), duration


def audio_duration_s(path: Path) -> float:
    import soundfile as sf

    info = sf.info(path)
    if info.samplerate <= 0 or info.frames <= 0:
        raise ValueError("audio must be non-empty with a positive sample rate")
    return info.frames / info.samplerate


def transcribe_long(
    audio_path: Path,
    language: str | None,
    transcribe_one: Callable[[Path, str | None], Transcript],
    *,
    max_input_s: float,
    target_factor: float,
) -> Transcript:
    """Send the whole file when it fits the model's limit; otherwise cut on silence and stitch.

    Windowing starts only above `max_input_s` itself, and the cuts then aim at
    `max_input_s * target_factor`, as in the leaderboard run.
    """
    if audio_duration_s(audio_path) <= max_input_s:
        return transcribe_one(audio_path, language)
    with planned_audio_windows(audio_path, max_input_s=max_input_s, target_factor=target_factor) as windows:
        results = [(window, transcribe_one(window.path, language)) for window in windows]
    return results[0][1] if len(results) == 1 else stitch_transcripts(results, language=language)


__all__ = [
    "SAMPLE_RATE",
    "transcribe_long",
    "VLLM_ENVIRONMENT",
    "audio_duration_s",
    "base_language",
    "check_config",
    "decode_audio",
    "model_path",
    "package_versions",
    "vllm_preflight",
]
