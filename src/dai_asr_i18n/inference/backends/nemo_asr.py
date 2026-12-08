"""Local NVIDIA NeMo ASR backends: Parakeet-TDT-0.6B-v3 and Nemotron 3.5 ASR Streaming 0.6B.

Both load one pinned `.nemo` checkpoint, verify its SHA-256, and transcribe each prepared channel whole
(no windowing), one file per call. They differ in how the checkpoint is configured:

* Parakeet-TDT-0.6B-v3 (`nemo-parakeet-tdt`): NVIDIA's long-form recipe, local attention
  `rel_pos_local_attn` with context [256, 256], greedy batch TDT decoding, native word and segment
  timestamps, and no language prompt (the model detects the language). Runs on `nemo_toolkit[asr]==2.5.3`.
* Nemotron 3.5 ASR Streaming 0.6B (`nemo-nemotron-asr`): a cache-aware streaming model run offline at
  NVIDIA's 1120 ms operating point (attention context [56, 13]), prompted with the clip's language, with
  the CUDA-graph RNNT decoder turned off. Runs on `nemo_toolkit[asr]==3.0.0`.

`NemotronDiarizationBackend` (Nemotron 3 Diarization, `nemo-sortformer`) is separate: a speaker diarizer pinned
to the leaderboard run, served from its own NeMo image by deploy/modal_diarization.py.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
import re
from pathlib import Path
from typing import Any

from dai_asr_i18n.inference.base import InferenceBackend, Transcript, TranscriptSegment, TranscriptWord
from dai_asr_i18n.inference.config import ModelConfig

# NVIDIA's documented operating points, in 80 ms frames: [left_context, right_context].
NEMOTRON_ATT_CONTEXT_SIZES = {
    "80ms": [56, 0],
    "160ms": [56, 1],
    "320ms": [56, 3],
    "560ms": [56, 6],
    "1120ms": [56, 13],
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Timestamps may end slightly past the decoded duration (one encoder frame).
_TIMESTAMP_TOLERANCE_S = 0.08


def _text_content(text: str) -> list[str]:
    """Lexical runs and single symbols: ignores punctuation-boundary spacing, keeps word boundaries."""
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_language(language: str | None) -> str | None:
    return None if language is None else language.replace("_", "-").split("-")[0].lower()


class _NemoCheckpointBackend(InferenceBackend):
    """Shared loading: one pinned `.nemo` file, checksum-verified, restored onto the configured device."""

    backend_name: str
    label: str
    checkpoint_environment: str
    supported_options: frozenset[str]

    def __init__(self, config: ModelConfig) -> None:
        if config.backend != self.backend_name:
            raise ValueError(f"{type(self).__name__} cannot load backend {config.backend!r}")
        if config.revision is None:
            raise ValueError(f"{self.label} configs must pin model.revision to a full commit SHA")
        unknown = set(config.options) - self.supported_options
        if unknown:
            raise ValueError(f"unsupported {self.label} options: {', '.join(sorted(unknown))}")
        filename = config.options.get("checkpoint_filename")
        if not isinstance(filename, str) or not filename.endswith(".nemo") or "/" in filename:
            raise ValueError(f"{self.label} checkpoint_filename must be a bare .nemo filename")
        checksum = config.options.get("checkpoint_sha256")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise ValueError(f"{self.label} checkpoint_sha256 must be a lowercase SHA-256 hex digest")
        if config.options.get("batch_size", 1) != 1:
            raise ValueError(f"{self.label} batch_size must be 1, as in the leaderboard run")
        self.config = config
        self._model: Any | None = None

    @staticmethod
    def _version() -> str | None:
        try:
            return importlib.metadata.version("nemo_toolkit")
        except importlib.metadata.PackageNotFoundError:
            return None

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": self._version(),
            "provider": "NVIDIA",
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "checkpoint_sha256": self.config.options["checkpoint_sha256"],
            "model_loading_policy": "pinned-checkpoint-sha256-v1",
            "provider_managed": False,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "environment": list(self.config.environment),
            "transcribes": self.config.transcribes,
            "diarizes": self.config.diarizes,
            "options": self.config.options,
        }

    def preflight(self) -> dict[str, object]:
        try:
            import nemo.collections.asr  # noqa: F401
            import torch
        except ImportError:
            return {
                "ok": False,
                "error": f"{self.label} inference requires nemo_toolkit[asr] and torch",
                "identity": self.identity,
            }
        device_ok = not self.config.device.startswith("cuda") or torch.cuda.is_available()
        return {
            "ok": device_ok,
            "error": None if device_ok else "the configuration requires CUDA but torch found no CUDA device",
            "identity": self.identity,
        }

    def _checkpoint_path(self) -> str:
        """A prebuilt checkpoint when the environment names one; otherwise exactly the pinned revision's file."""
        path = os.environ.get(self.checkpoint_environment)
        if path is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                self.config.model_id,
                self.config.options["checkpoint_filename"],
                revision=self.config.revision,
            )
        if _sha256_file(path) != self.config.options["checkpoint_sha256"]:
            raise ValueError(f"{self.label} checkpoint does not match the pinned checkpoint_sha256")
        return path

    def _load(self) -> Any:
        if self._model is None:
            try:
                from nemo.collections.asr.models import ASRModel
            except ImportError as error:
                raise ValueError(f"{self.label} inference requires nemo_toolkit[asr] and torch") from error
            model = ASRModel.restore_from(self._checkpoint_path(), map_location=self.config.device)
            model.eval()
            self._configure(model)
            self._model = model
        return self._model

    def _configure(self, model: Any) -> None:
        raise NotImplementedError


def _duration_s(audio_path: Path) -> tuple[float, int]:
    import soundfile as sf

    info = sf.info(str(audio_path))
    if info.channels != 1:
        raise ValueError("NeMo ASR backends require one prepared channel")
    duration = float(info.duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("audio duration must be positive and finite")
    return duration, int(info.samplerate)


class ParakeetTdtBackend(_NemoCheckpointBackend):
    """Parakeet-TDT-0.6B-v3 with local attention, greedy batch decoding and native timestamps."""

    backend_name = "nemo-parakeet-tdt"
    label = "Parakeet-TDT"
    checkpoint_environment = "DAI_ASR_I18N_PARAKEET_CHECKPOINT"
    supported_options = frozenset(
        {
            "checkpoint_filename",
            "checkpoint_sha256",
            "attention_model",
            "attention_context",
            "decoding_strategy",
            "batch_size",
            "timestamps",
            "float32_matmul_precision",
            "language_hint",
        }
    )

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        context = config.options.get("attention_context")
        if (
            not isinstance(context, list)
            or len(context) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in context)
        ):
            raise ValueError("Parakeet-TDT attention_context must be two non-negative integers")
        if not isinstance(config.options.get("attention_model"), str):
            raise ValueError("Parakeet-TDT attention_model must be a string")
        if not isinstance(config.options.get("decoding_strategy"), str):
            raise ValueError("Parakeet-TDT decoding_strategy must be a string")
        if config.options.get("timestamps") is not True:
            raise ValueError("Parakeet-TDT timestamps must be true, as in the leaderboard run")
        if config.options.get("language_hint", False) is not False:
            raise ValueError("Parakeet-TDT takes no language prompt; language_hint must be false")

    def _configure(self, model: Any) -> None:
        import torch
        from omegaconf import open_dict

        context = list(self.config.options["attention_context"])
        model.change_attention_model(
            self_attention_model=self.config.options["attention_model"],
            att_context_size=context,
        )
        if list(model.encoder.att_context_size) != context:
            raise ValueError("Parakeet-TDT attention context does not match the configuration")
        if model.cfg.preprocessor.sample_rate != 16_000:
            raise ValueError("unexpected Parakeet-TDT input sample rate")
        decoding = model.cfg.decoding
        with open_dict(decoding):
            decoding.strategy = self.config.options["decoding_strategy"]
        model.change_decoding_strategy(decoding)
        torch.set_float32_matmul_precision(self.config.options.get("float32_matmul_precision", "highest"))

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        import torch

        duration, sample_rate = _duration_s(audio_path)
        model = self._load()
        # No language, source_lang or target_lang: Parakeet detects the language itself.
        with torch.inference_mode():
            outputs = model.transcribe([str(audio_path)], batch_size=1, timestamps=True, verbose=False)
        if len(outputs) != 1:
            raise ValueError("expected one Parakeet-TDT hypothesis for the input file")
        return parakeet_transcript(outputs[0], duration=duration, language=language, sample_rate=sample_rate)


def _stamps(hypothesis: Any, level: str, text_key: str, duration: float) -> list[tuple[str, float, float]]:
    stamps = getattr(hypothesis, "timestamp", None) or {}
    result = []
    for stamp in stamps.get(level, []):
        start, end = float(stamp["start"]), float(stamp["end"])
        if (
            not all(math.isfinite(v) for v in (start, end))
            or not 0 <= start <= end <= duration + _TIMESTAMP_TOLERANCE_S
        ):
            raise ValueError(f"invalid Parakeet-TDT {level} timestamp")
        if not isinstance(stamp[text_key], str):
            raise ValueError(f"invalid Parakeet-TDT {level} text")
        result.append((stamp[text_key], start, end))
    return result


def parakeet_transcript(hypothesis: Any, *, duration: float, language: str | None, sample_rate: int) -> Transcript:
    """Keep the model's text and native timing; reject timestamps that lose transcript content."""
    text = hypothesis.text
    if not isinstance(text, str):
        raise ValueError("invalid Parakeet-TDT text")
    words = _stamps(hypothesis, "word", "word", duration)
    segments = _stamps(hypothesis, "segment", "segment", duration)
    for level, items in (("word", words), ("segment", segments)):
        if _text_content(" ".join(item[0] for item in items)) != _text_content(text):
            raise ValueError(f"Parakeet-TDT {level} timestamps do not cover the full transcript")
    # Segments are consecutive runs of words: attach each word to the segment it falls in, in order.
    remaining = list(words)
    built = []
    for segment_text, start, end in segments:
        expected = len(_text_content(segment_text))
        attached: list[TranscriptWord] = []
        while remaining and len(_text_content(" ".join(word.text for word in attached))) < expected:
            word_text, word_start, word_end = remaining.pop(0)
            attached.append(TranscriptWord(text=word_text, start_s=word_start, end_s=word_end))
        built.append(TranscriptSegment(text=segment_text, start_s=start, end_s=end, words=tuple(attached)))
    return Transcript(
        text=text.strip(),
        language=language,
        duration_s=duration,
        segments=tuple(built),
        metadata={
            "language_conditioning": "automatic; no language prompt",
            "input_sample_rate": sample_rate,
            "word_count": len(words),
            "segment_count": len(segments),
        },
    )


class NemotronStreamingAsrBackend(_NemoCheckpointBackend):
    """Nemotron 3.5 ASR Streaming 0.6B, run offline at a fixed latency point with a language prompt."""

    backend_name = "nemo-nemotron-asr"
    label = "Nemotron 3.5 ASR"
    checkpoint_environment = "DAI_ASR_I18N_NEMOTRON_ASR_CHECKPOINT"
    supported_options = frozenset(
        {
            "checkpoint_filename",
            "checkpoint_sha256",
            "latency",
            "attention_context",
            "language_prompt",
            "timestamps",
            "cuda_graph_decoder",
            "batch_size",
        }
    )

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        latency = config.options.get("latency")
        if latency not in NEMOTRON_ATT_CONTEXT_SIZES:
            raise ValueError(f"Nemotron 3.5 ASR latency must be one of {sorted(NEMOTRON_ATT_CONTEXT_SIZES)}")
        if config.options.get("attention_context") != NEMOTRON_ATT_CONTEXT_SIZES[latency]:
            raise ValueError(f"Nemotron 3.5 ASR attention_context must be {NEMOTRON_ATT_CONTEXT_SIZES[latency]}")
        if config.options.get("language_prompt") is not True:
            raise ValueError("Nemotron 3.5 ASR language_prompt must be true, as in the leaderboard run")
        if not isinstance(config.options.get("timestamps"), bool):
            raise ValueError("Nemotron 3.5 ASR timestamps must be true or false")
        if config.options.get("cuda_graph_decoder") is not False:
            raise ValueError("Nemotron 3.5 ASR cuda_graph_decoder must be false, as in the leaderboard run")

    def _configure(self, model: Any) -> None:
        from omegaconf import open_dict

        setter = getattr(getattr(model, "encoder", None), "set_default_att_context_size", None)
        if setter is None:
            raise RuntimeError("the checkpoint has no encoder.set_default_att_context_size; cannot pin the latency")
        setter(list(self.config.options["attention_context"]))
        decoding = model.cfg.decoding
        with open_dict(decoding):
            decoding.greedy.use_cuda_graph_decoder = False
        model.change_decoding_strategy(decoding)

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        lang = _base_language(language)
        if lang is None:
            raise ValueError("Nemotron 3.5 ASR needs the clip's language for its prompt")
        duration, sample_rate = _duration_s(audio_path)
        model = self._load()
        from nemo.collections.asr.models.rnnt_bpe_models_prompt import RNNTPromptTranscribeConfig

        # The prompt is honoured only through override_config; transcribe(target_lang=...) is ignored.
        # Every other option moves into the same config for the same reason. An unknown language raises.
        override = RNNTPromptTranscribeConfig(
            target_lang=lang, timestamps=bool(self.config.options["timestamps"]), verbose=False
        )
        hypothesis = model.transcribe([str(audio_path)], override_config=override)[0]
        return nemotron_asr_transcript(hypothesis, duration=duration, language=lang, sample_rate=sample_rate)


def nemotron_asr_transcript(hypothesis: Any, *, duration: float, language: str, sample_rate: int) -> Transcript:
    """The model's text; native timestamps when the checkpoint returns them (it returned none on the leaderboard)."""
    text = hypothesis.text
    if not isinstance(text, str):
        raise ValueError("invalid Nemotron 3.5 ASR text")
    stamps = getattr(hypothesis, "timestamp", None) or {}
    words = tuple(
        TranscriptWord(text=w["word"], start_s=float(w["start"]), end_s=float(w["end"])) for w in stamps.get("word", [])
    )
    segments = tuple(
        TranscriptSegment(text=s["segment"], start_s=float(s["start"]), end_s=float(s["end"]))
        for s in stamps.get("segment", [])
    )
    if words and not segments:
        segments = (TranscriptSegment(text=text, start_s=0.0, end_s=duration, words=words),)
    return Transcript(
        text=text.strip(),
        language=language,
        duration_s=duration,
        segments=segments,
        metadata={
            "language_conditioning": "target_lang prompt",
            "input_sample_rate": sample_rate,
            "word_count": len(words),
            "segment_count": len(stamps.get("segment", [])),
        },
    )


# Nemotron 3 Diarization (released), `nemo-sortformer` on its own image: the leaderboard run's operating point,
# field for field, as the internal run recorded it (v1 redo 2026-11-18, v2 2026-11-17..2026-12-02).
NEMOTRON3_DIARIZATION_MODEL_ID = "nvidia/Nemotron-3-Diarization"
NEMOTRON3_DIARIZATION_REVISION = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
NEMOTRON3_DIARIZATION_CHECKPOINT_FILENAME = "Nemotron-3-Diarization.nemo"
NEMOTRON3_DIARIZATION_CHECKPOINT_SHA256 = "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
NEMOTRON3_DIARIZATION_NEMO_COMMIT = "cf724ac337d1ebc7d0dda1e23fb80916f52927a5"
# Offline context in 80 ms frames. chunk_left_context is the released checkpoint's own value, as recorded.
NEMOTRON3_DIARIZATION_STREAMING = {
    "spkcache_len": 264,
    "fifo_len": 40,
    "chunk_len": 340,
    "chunk_right_context": 40,
    "spkcache_update_period": 300,
    "chunk_left_context": 0,
}
NEMOTRON3_DIARIZATION_OPTIONS = {
    "checkpoint_filename": NEMOTRON3_DIARIZATION_CHECKPOINT_FILENAME,
    "checkpoint_sha256": NEMOTRON3_DIARIZATION_CHECKPOINT_SHA256,
    "nemo_commit": NEMOTRON3_DIARIZATION_NEMO_COMMIT,
    "profile": "offline",
    "max_speakers": 8,
    "batch_size": 1,
    "postprocessing": "bypass",
    "threshold": 0.5,
    "seed": 42,
    "float32_matmul_precision": "highest",
    "cudnn_deterministic": True,
    "streaming": NEMOTRON3_DIARIZATION_STREAMING,
}
_DIARIZATION_SAMPLE_RATE = 16_000
_DIARIZATION_FRAME_S = 0.01
# The probability timeline may differ from the audio duration by this much; a turn may end this far past it.
_DIARIZATION_TIMELINE_TOLERANCE_S = 0.1
_DIARIZATION_END_TOLERANCE_S = 0.02


def _installed_nemo_commit() -> str | None:
    """The NeMo git commit pip recorded when nemo_toolkit was installed from the repository, if any."""
    import json

    try:
        direct_url = importlib.metadata.distribution("nemo_toolkit").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not direct_url:
        return None
    return json.loads(direct_url).get("vcs_info", {}).get("commit_id")


def nemotron_diarization_probabilities(tensors: Any, duration: float) -> Any:
    """The one [1, frames, 8] speaker-probability tensor, as float32 on the CPU; malformed output fails."""
    import numpy as np

    if len(tensors) != 1:
        raise ValueError("expected exactly one Nemotron 3 Diarization probability tensor")
    probs = tensors[0].float().cpu()
    values = np.asarray(probs.numpy())
    if values.ndim != 3 or values.shape[0] != 1 or values.shape[2] != NEMOTRON3_DIARIZATION_OPTIONS["max_speakers"]:
        raise ValueError(f"unexpected Nemotron 3 Diarization probability shape {values.shape}")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("invalid Nemotron 3 Diarization speaker probabilities")
    if abs(values.shape[1] * _DIARIZATION_FRAME_S - duration) > _DIARIZATION_TIMELINE_TOLERANCE_S:
        raise ValueError("the Nemotron 3 Diarization probability timeline differs from the audio duration")
    return probs


def nemotron_diarization_segments(lines: list[str], duration: float) -> tuple[TranscriptSegment, ...]:
    """Parse NeMo's "start end speaker_N" lines; never drop, clamp or invent a malformed turn."""
    segments = []
    for line in lines:
        start_text, end_text, speaker = line.split()
        start, end = float(start_text), float(end_text)
        if (
            not all(math.isfinite(t) for t in (start, end))
            or not 0 <= start < end <= duration + _DIARIZATION_END_TOLERANCE_S
        ):
            raise ValueError(f"invalid Nemotron 3 Diarization interval {line!r} for {duration} s of audio")
        segments.append(TranscriptSegment(text="", start_s=start, end_s=end, speaker=speaker))
    return tuple(segments)


class NemotronDiarizationBackend(InferenceBackend):
    """Nemotron 3 Diarization (released) at the leaderboard's offline operating point.

    BF16 weights and autocast, batch 1, seed 42, deterministic cuDNN, float32 matmul precision "highest". The
    speaker probabilities become turns through NeMo's `predlist_to_timestamps(bypass_postprocessing=True)`, which
    binarizes at onset = offset = 0.5 with no padding or duration filtering (NVIDIA's evaluation-script default),
    not the convenience API's postprocessed turns. Every setting is pinned; any other value is refused.
    """

    backend_name = "nemo-sortformer"
    label = "Nemotron 3 Diarization"
    checkpoint_environment = "DAI_ASR_I18N_NEMOTRON_DIARIZATION_CHECKPOINT"

    def __init__(self, config: ModelConfig) -> None:
        if config.backend != self.backend_name:
            raise ValueError(f"{type(self).__name__} cannot load backend {config.backend!r}")
        if config.model_id != NEMOTRON3_DIARIZATION_MODEL_ID or config.revision != NEMOTRON3_DIARIZATION_REVISION:
            raise ValueError(f"{self.label} must pin {NEMOTRON3_DIARIZATION_MODEL_ID}@{NEMOTRON3_DIARIZATION_REVISION}")
        if config.device != "cuda" or config.compute_type != "bfloat16":
            raise ValueError(f"{self.label} runs on cuda in bfloat16, as in the leaderboard run")
        if config.transcribes or not config.diarizes:
            raise ValueError(f"{self.label} diarizes and does not transcribe")
        options = {key: dict(value) if key == "streaming" else value for key, value in config.options.items()}
        if options != NEMOTRON3_DIARIZATION_OPTIONS:
            raise ValueError(f"{self.label} options must match the leaderboard run: {NEMOTRON3_DIARIZATION_OPTIONS}")
        self.config = config
        self._model: Any | None = None
        self.applied_streaming: dict[str, int] | None = None
        # The image's `pip freeze`, written at build time as in the leaderboard image; hashed into the identity.
        freeze = os.environ.get("DAI_ASR_I18N_NEMOTRON_DIARIZATION_PIP_FREEZE")
        self.runtime_packages_sha256 = None if freeze is None else _sha256_file(freeze)

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": f"NVIDIA-NeMo/Speech@{NEMOTRON3_DIARIZATION_NEMO_COMMIT}",
            "provider": "NVIDIA",
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "checkpoint_sha256": NEMOTRON3_DIARIZATION_CHECKPOINT_SHA256,
            "model_loading_policy": "pinned-checkpoint-sha256-v1",
            "provider_managed": False,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "environment": list(self.config.environment),
            "transcribes": False,
            "diarizes": True,
            "options": self.config.options,
            "runtime_packages_sha256": self.runtime_packages_sha256,
        }

    def preflight(self) -> dict[str, object]:
        ok = _installed_nemo_commit() == NEMOTRON3_DIARIZATION_NEMO_COMMIT
        error = (
            None
            if ok
            else f"{self.label} needs nemo_toolkit from NVIDIA-NeMo/Speech@{NEMOTRON3_DIARIZATION_NEMO_COMMIT}"
        )
        return {"ok": ok, "error": error, "identity": self.identity}

    def _checkpoint_path(self) -> str:
        path = os.environ.get(self.checkpoint_environment)
        if path is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                NEMOTRON3_DIARIZATION_MODEL_ID,
                NEMOTRON3_DIARIZATION_CHECKPOINT_FILENAME,
                revision=NEMOTRON3_DIARIZATION_REVISION,
            )
        if _sha256_file(path) != NEMOTRON3_DIARIZATION_CHECKPOINT_SHA256:
            raise ValueError(f"{self.label} checkpoint does not match the pinned checkpoint_sha256")
        return path

    def load(self) -> Any:
        """Load and configure the model once, in the leaderboard run's order."""
        if self._model is not None:
            return self._model
        commit = _installed_nemo_commit()
        if commit != NEMOTRON3_DIARIZATION_NEMO_COMMIT:
            raise RuntimeError(
                f"{self.label} needs NVIDIA-NeMo/Speech@{NEMOTRON3_DIARIZATION_NEMO_COMMIT}; found {commit}"
            )
        import torch
        from nemo.collections.asr.models import SortformerEncLabelModel
        from pytorch_lightning import seed_everything

        checkpoint = self._checkpoint_path()
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"{self.label} requires BF16 support, as in the leaderboard run")
        seed_everything(42)
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        model = SortformerEncLabelModel.restore_from(checkpoint, map_location="cuda")
        model = model.to(dtype=torch.bfloat16).eval()
        modules = model.sortformer_modules
        # The run left chunk_left_context at the checkpoint's value and recorded 0; refuse a checkpoint without it.
        if getattr(modules, "chunk_left_context", None) != NEMOTRON3_DIARIZATION_STREAMING["chunk_left_context"]:
            raise ValueError(f"{self.label} checkpoint chunk_left_context differs from the leaderboard run")
        for key, value in NEMOTRON3_DIARIZATION_STREAMING.items():
            if not hasattr(modules, key):
                raise ValueError(f"{self.label} sortformer_modules has no streaming setting {key!r}")
            setattr(modules, key, value)
        model._check_streaming_parameters()
        applied = {key: getattr(modules, key) for key in NEMOTRON3_DIARIZATION_STREAMING}
        if applied != NEMOTRON3_DIARIZATION_STREAMING:
            raise ValueError(f"{self.label} streaming settings were not applied: {applied}")
        if model.output_subsampling_factor != 1:
            raise ValueError(f"{self.label} must return native 10 ms frames")
        self.applied_streaming = applied
        self._model = model
        return model

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        import numpy as np
        import soundfile as sf
        import torch
        from nemo.collections.asr.parts.utils.speaker_utils import generate_diarization_output_lines
        from nemo.collections.asr.parts.utils.vad_utils import load_postprocessing_from_yaml, predlist_to_timestamps

        info = sf.info(str(audio_path))
        if info.samplerate != _DIARIZATION_SAMPLE_RATE or info.channels != 1:
            raise ValueError(f"{self.label} expects the prepared 16 kHz mono mix")
        duration = float(info.duration)
        model = self.load()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, tensors = model.diarize(audio=[str(audio_path)], batch_size=1, include_tensor_outputs=True)
        probs = nemotron_diarization_probabilities(tensors, duration)
        # Bypass: binarize these probabilities at 0.5, as NVIDIA's evaluation script does by default.
        timestamps = predlist_to_timestamps(
            batch_preds_list=[probs],
            audio_rttm_map_dict={"clip": {"audio_filepath": str(audio_path), "offset": 0, "duration": duration}},
            cfg_vad_params=load_postprocessing_from_yaml(None),
            unit_10ms_frame_count=model.output_subsampling_factor,
            bypass_postprocessing=True,
        )
        lines = generate_diarization_output_lines(
            timestamps[0], model_spk_num=NEMOTRON3_DIARIZATION_OPTIONS["max_speakers"]
        )
        segments = nemotron_diarization_segments(lines, duration)
        frames = np.ascontiguousarray(np.asarray(probs.numpy())[0], dtype=np.float32)
        return Transcript(
            text="",
            language=language,
            duration_s=duration,
            segments=segments,
            metadata={
                "checkpoint_sha256": NEMOTRON3_DIARIZATION_CHECKPOINT_SHA256,
                "nemo_commit": NEMOTRON3_DIARIZATION_NEMO_COMMIT,
                "streaming_config": dict(self.applied_streaming or {}),
                "precision": str(model.dtype),
                "batch_size": 1,
                "compile_encoder": False,
                "bypass_postprocessing": True,
                "threshold": NEMOTRON3_DIARIZATION_OPTIONS["threshold"],
                "output_subsampling_factor": model.output_subsampling_factor,
                "output_frame_stride_ms": 10.0,
                "probs_shape": list(frames.shape),
                "probs_float32_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
                "n_speakers": len({segment.speaker for segment in segments}),
                "n_segments": len(segments),
            },
        )


__all__ = [
    "NEMOTRON3_DIARIZATION_OPTIONS",
    "NEMOTRON_ATT_CONTEXT_SIZES",
    "NemotronDiarizationBackend",
    "NemotronStreamingAsrBackend",
    "ParakeetTdtBackend",
]
