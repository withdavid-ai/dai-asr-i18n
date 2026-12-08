"""Qwen3-ASR as the leaderboard ran it: the author's vLLM runtime, one request per whole file (`qwen-vllm-whole-v1`).

See `_qwen_runtime` for the pinned runtime. The file goes to the author toolkit as stored (it loads and resamples it);
nothing is windowed. The language is detected, as in the author's evaluation; the benchmark language only labels the
result. A generation that stops at the context limit fails the request (scored as a failure, as on the leaderboard);
its author-parsed partial text is kept on the error as evidence.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
import platform
from pathlib import Path

from dai_asr_i18n.inference.backends import _qwen_runtime as runtime
from dai_asr_i18n.inference.base import InferenceBackend, Transcript
from dai_asr_i18n.inference.config import ModelConfig

_OPTIONS = {"runtime_version", "max_input_s", "max_model_len"}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class Qwen3AsrBackend(InferenceBackend):
    def __init__(self, config: ModelConfig) -> None:
        if config.backend != "qwen3-asr":
            raise ValueError(f"Qwen3AsrBackend cannot load backend {config.backend!r}")
        if config.revision is None:
            raise ValueError("Qwen3-ASR configs must pin model.revision to a full commit SHA")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Qwen3-ASR options: {', '.join(sorted(unknown))}")
        expected = {
            "runtime_version": runtime.RUNTIME_VERSION,
            "max_input_s": runtime.MAX_INPUT_S,
            "max_model_len": runtime.MAX_MODEL_LEN,
        }
        for key, value in expected.items():
            if key in config.options and config.options[key] != value:
                raise ValueError(f"Qwen3-ASR option {key} must be {value!r}, the leaderboard runtime's")
        if (config.model_id, config.revision) != (runtime.MODEL_ID, runtime.MODEL_REVISION):
            raise ValueError(f"Qwen3-ASR runs {runtime.MODEL_ID}@{runtime.MODEL_REVISION}, the leaderboard checkpoint")
        self.config = config
        self._model = None
        self._generator: runtime.CheckedGenerator | None = None
        self._runtime: dict[str, object] | None = None

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": _package_version("qwen-asr"),
            "runtime_version": runtime.RUNTIME_VERSION,
            "runtime_image": runtime.IMAGE,
            "provider": "Qwen",
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "model_loading_policy": "pinned-snapshot-v1",
            "provider_managed": False,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "environment": list(self.config.environment),
            "transcribes": self.config.transcribes,
            "diarizes": self.config.diarizes,
            "options": self.config.options,
        }

    def preflight(self) -> dict[str, object]:
        packages = {name: _package_version(name) for name in runtime.PACKAGES}
        try:
            runtime.validate_packages(packages)
            import torch
        except (ImportError, RuntimeError) as error:
            return {
                "ok": False,
                "error": f"Qwen3-ASR needs the leaderboard runtime: {error}",
                "identity": self.identity,
            }
        device_ok = not self.config.device.startswith("cuda") or torch.cuda.is_available()
        return {
            "ok": device_ok,
            "error": None if device_ok else "the configuration requires CUDA but torch found no CUDA device",
            "identity": self.identity,
        }

    def _load(self):
        if self._model is None:
            try:
                import torch
                from huggingface_hub import snapshot_download
                from qwen_asr import Qwen3ASRModel
            except ImportError as error:
                raise ValueError("Qwen3-ASR inference requires the leaderboard runtime (qwen-asr on vLLM)") from error
            packages = {name: _package_version(name) for name in runtime.PACKAGES}
            runtime.validate_packages(packages)
            model_path = os.environ.get("DAI_ASR_I18N_QWEN_MODEL_PATH")
            if model_path is None:
                model_path = snapshot_download(self.config.model_id, revision=self.config.revision)
            model = Qwen3ASRModel.LLM(model=model_path, **runtime.llm_settings())
            workers = model.model.collective_rpc("inspect_qwen_runtime", timeout=60)
            if len(workers) != 1:
                raise RuntimeError(f"Expected one Qwen GPU worker, got {len(workers)}")
            self._generator = runtime.CheckedGenerator(model.model)
            model.model = self._generator
            self._runtime = {
                "version": runtime.RUNTIME_VERSION,
                "base_image": runtime.IMAGE,
                "model_id": runtime.MODEL_ID,
                "model_revision": runtime.MODEL_REVISION,
                "packages": packages,
                "python": platform.python_version(),
                "cuda": torch.version.cuda,
                "workers": workers,
                "sampling_params": str(getattr(model, "sampling_params", None)),
                **{key: value for key, value in runtime.llm_settings().items() if key != "worker_extension_cls"},
            }
            self._model = model
        return self._model

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        import soundfile

        duration = float(soundfile.info(str(audio_path)).duration)
        if not math.isfinite(duration) or duration <= 0 or duration > runtime.MAX_INPUT_S + 0.01:
            raise ValueError(f"Qwen requires audio in (0, {runtime.MAX_INPUT_S}] seconds; got {duration}")
        model = self._load()
        generator = self._generator
        if generator is None:
            raise RuntimeError("Qwen model loaded without its generation check")
        generator.records = []
        try:
            results = model.transcribe(audio=str(audio_path), language=None)
        except runtime.QwenGenerationLimitError as failure:
            from qwen_asr.inference.utils import parse_asr_output

            # The author's parser, as applied to complete output: the text a finished generation would have given.
            failure.partial_text = parse_asr_output(failure.record["raw_text"])[1]
            raise
        if len(results) != 1 or len(generator.records) != 1:
            raise RuntimeError("Expected exactly one Qwen transcription and generation per file")
        result = results[0]
        return Transcript(
            text=str(result.text),
            language=language,
            metadata={
                "detected_language": getattr(result, "language", None),
                "duration_s": duration,
                "generation": generator.records[0],
                "runtime": self._runtime,
                "audio_sha256": hashlib.sha256(Path(audio_path).read_bytes()).hexdigest(),
            },
        )


__all__ = ["Qwen3AsrBackend"]
