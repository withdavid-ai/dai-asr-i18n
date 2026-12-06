"""Local Salesforce SOV-Transcribe-1 backend on vLLM with the model card's plugin."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from dai_asr_i18n.inference.backends.vllm_audio import (
    VLLM_ENVIRONMENT,
    audio_duration_s,
    base_language,
    check_config,
    model_path,
    package_versions,
    transcribe_long,
    vllm_preflight,
)
from dai_asr_i18n.inference.base import InferenceBackend, Transcript
from dai_asr_i18n.inference.config import ModelConfig

BACKEND = "sov-transcribe-vllm"
# The card's languages, named as in the plugin's ISO639_1_SUPPORTED_LANGS.
LANGUAGE_NAMES = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
}
# The card's "Language hint" prompt; {language} is the English language name.
PROMPT_TEMPLATE = "Transcribe the {language} audio into text, ensuring all punctuation marks are included."
# The card's "Best Practices": greedy decoding with thinking disabled.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
WINDOW_S = 30.0
SAMPLE_RATE = 16_000
_OPTIONS = {
    "max_model_len",
    "max_output_length",
    "max_input_s",
    "window_target_factor",
    "gpu_memory_utilization",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "seed",
}
_PACKAGES = ("vllm", "sov-transcribe-vllm", "torch", "transformers", "huggingface_hub")
_ALLOW_PATTERNS = ["*.json", "*.jinja", "*.safetensors", "vllm_plugin/*"]


def prompt_for(language: str) -> str:
    return PROMPT_TEMPLATE.format(language=LANGUAGE_NAMES[language])


def audio_limits(max_input_s: float) -> dict[str, str]:
    """Raise vLLM's audio-loader guards (600 s, 25 MB, 256 MiB PCM by default) to the card's tested length.

    The card: "VLLM_MAX_AUDIO_DECODE_DURATION_S ... (1800 for 30 minutes)". The size guards cover that
    length of 48 kHz stereo float32. They decide which files load; the model input is unchanged.
    """
    longest_pcm_bytes = int(max_input_s) * 48_000 * 2 * 4
    return {
        "VLLM_MAX_AUDIO_DECODE_DURATION_S": str(int(max_input_s)),
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": str(-(-longest_pcm_bytes // 1_000_000)),
        "VLLM_MAX_AUDIO_DECODE_BYTES": str(longest_pcm_bytes),
    }


def check_audio_tokens(prompt_token_ids: list[int], audio_token_id: int, tokens_per_window: int, duration_s: float):
    """Every 30 s window of the recording reached the prompt: nothing truncated, nothing dropped."""
    count = sum(1 for token in prompt_token_ids if token == audio_token_id)
    windows, remainder = divmod(count, tokens_per_window)
    slack = 0.05
    if (
        remainder
        or windows < 1
        or windows * WINDOW_S < duration_s - slack
        or (windows - 1) * WINDOW_S > duration_s + slack
    ):
        raise RuntimeError(
            f"SOV-Transcribe-1 prompt carries {count} audio tokens ({tokens_per_window} per window) "
            f"for {duration_s:.3f}s of audio; refusing a partially ingested recording"
        )
    return count


class SovTranscribeBackend(InferenceBackend):
    """Whole recordings up to the card's tested 30 minutes, one request at a time, greedy."""

    def __init__(self, config: ModelConfig) -> None:
        check_config(config, backend=BACKEND, label="SOV-Transcribe-1", options=_OPTIONS)
        self.config = config
        self._engine: Any = None
        self._staging: str | None = None
        self._audio_token_id: int | None = None
        self._tokens_per_window: int | None = None

    def _option(self, name: str, default: Any) -> Any:
        return self.config.options.get(name, default)

    def _max_input_s(self) -> float:
        return float(self._option("max_input_s", 1800.0))

    def _sampling(self) -> dict[str, Any]:
        return {
            "temperature": float(self._option("temperature", 0.0)),
            "top_p": float(self._option("top_p", 1.0)),
            "top_k": int(self._option("top_k", 0)),
            "repetition_penalty": float(self._option("repetition_penalty", 1.0)),
            "max_tokens": int(self._option("max_output_length", 8192)),
            "seed": int(self._option("seed", 0)),
        }

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": package_versions(_PACKAGES),
            "provider": "Salesforce",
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
        ok, error = vllm_preflight(self.config, label="SOV-Transcribe-1", modules=("vllm", "sov_transcribe_vllm"))
        return {"ok": ok, "error": error, "identity": self.identity}

    def _load(self) -> Any:
        if self._engine is None:
            for name, value in VLLM_ENVIRONMENT.items():
                os.environ.setdefault(name, value)
            # vLLM reads these when it is imported.
            os.environ.update(audio_limits(self._max_input_s()))
            from vllm import LLM

            path = model_path(
                self.config, environment_variable="DAI_ASR_I18N_SOV_MODEL_PATH", allow_patterns=_ALLOW_PATTERNS
            )
            config = json.loads(Path(path, "config.json").read_text())
            features = json.loads(Path(path, "preprocessor_config.json").read_text())
            if features["sampling_rate"] != SAMPLE_RATE or features["chunk_length"] != WINDOW_S:
                raise RuntimeError(f"SOV-Transcribe-1 preprocessor differs from the card's audio contract: {features}")
            self._audio_token_id = config["audio_token_id"]
            self._tokens_per_window = features["nb_max_frames"] // 2 // config["downsample_factor"]
            # vLLM opens local audio only below this directory; each request is staged into it.
            self._staging = tempfile.mkdtemp(prefix="dai-asr-i18n-sov-")
            self._engine = LLM(
                model=path,
                dtype=self.config.compute_type,
                max_model_len=int(self._option("max_model_len", 32_768)),
                max_num_seqs=1,
                limit_mm_per_prompt={"audio": 1},
                allowed_local_media_path=self._staging,
                gpu_memory_utilization=float(self._option("gpu_memory_utilization", 0.90)),
                seed=int(self._option("seed", 0)),
            )
        return self._engine

    def _transcribe_one(self, audio_path: Path, language: str | None) -> Transcript:
        from vllm import SamplingParams

        engine = self._load()
        code = base_language(language)
        duration = audio_duration_s(audio_path)
        if duration > self._max_input_s():
            raise ValueError(f"{duration:.1f}s exceeds the card's tested {self._max_input_s():.0f}s limit")
        with tempfile.TemporaryDirectory(dir=self._staging) as directory:
            staged = Path(directory) / f"audio{audio_path.suffix or '.wav'}"
            shutil.copyfile(audio_path, staged)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_for(code)},
                        {"type": "audio_url", "audio_url": {"url": f"file://{staged}"}},
                    ],
                }
            ]
            outputs = engine.chat(
                [messages],
                SamplingParams(**self._sampling()),
                chat_template_kwargs=CHAT_TEMPLATE_KWARGS,
                use_tqdm=False,
            )
        if len(outputs) != 1:
            raise RuntimeError(f"vLLM returned {len(outputs)} results for one SOV-Transcribe-1 request")
        output = outputs[0]
        if not output.finished or len(output.outputs) != 1:
            raise RuntimeError("SOV-Transcribe-1 returned an unfinished or ambiguous generation")
        completion = output.outputs[0]
        # A length finish is a generation limit, never a transcript.
        if completion.finish_reason != "stop":
            raise RuntimeError(
                f"SOV-Transcribe-1 incomplete generation: finish_reason={completion.finish_reason}, "
                f"output_tokens={len(completion.token_ids)}"
            )
        audio_tokens = check_audio_tokens(
            output.prompt_token_ids, self._audio_token_id, self._tokens_per_window, duration
        )
        return Transcript(
            text=completion.text.strip(),
            language=language,
            duration_s=duration,
            metadata={"audio_tokens": audio_tokens, "output_tokens": len(completion.token_ids)},
        )

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        if base_language(language) not in LANGUAGE_NAMES:
            raise ValueError(f"SOV-Transcribe-1 supports {sorted(LANGUAGE_NAMES)}; got {language!r}")
        return transcribe_long(
            audio_path,
            language,
            self._transcribe_one,
            max_input_s=self._max_input_s(),
            target_factor=float(self._option("window_target_factor", 0.98)),
        )


__all__ = ["SovTranscribeBackend"]
