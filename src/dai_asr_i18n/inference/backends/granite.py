"""Local IBM Granite Speech 5.0 2B backend on vLLM."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dai_asr_i18n.inference.backends.vllm_audio import (
    SAMPLE_RATE,
    VLLM_ENVIRONMENT,
    base_language,
    check_config,
    decode_audio,
    model_path,
    package_versions,
    transcribe_long,
    vllm_preflight,
)
from dai_asr_i18n.inference.base import InferenceBackend, Transcript
from dai_asr_i18n.inference.config import ModelConfig

BACKEND = "granite-speech-vllm"
# The model card's ASR languages, named as its language-ID prompt names them.
LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "ja": "Japanese",
}
# The model card's "ASR (with language ID)" prompt, verbatim.
PROMPT = (
    "The speech is in {language}. Transcribe it exactly; do not translate. "
    "can you transcribe the speech into a written format?"
)
_OPTIONS = {"max_model_len", "max_input_s", "window_target_factor", "gpu_memory_utilization", "temperature"}
_PACKAGES = ("vllm", "torch", "transformers", "huggingface_hub")
# Only model.safetensors: out_llm.safetensors is a separate CTC head that vLLM would try to load.
_ALLOW_PATTERNS = ["*.json", "*.jinja", "*.txt", "model.safetensors"]


def prompt_for(language: str) -> str:
    return PROMPT.format(language=LANGUAGE_NAMES[language])


class GraniteSpeechBackend(InferenceBackend):
    """One sequence at a time, greedy, with clips over the card's ~2 minutes windowed on silence."""

    def __init__(self, config: ModelConfig) -> None:
        check_config(config, backend=BACKEND, label="Granite Speech", options=_OPTIONS)
        self.config = config
        self._engine: Any = None
        self._tokenizer: Any = None

    def _option(self, name: str, default: Any) -> Any:
        return self.config.options.get(name, default)

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": package_versions(_PACKAGES),
            "provider": "IBM",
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
        ok, error = vllm_preflight(self.config, label="Granite Speech", modules=("vllm", "transformers"))
        return {"ok": ok, "error": error, "identity": self.identity}

    def _load(self) -> tuple[Any, Any]:
        if self._engine is None:
            for name, value in VLLM_ENVIRONMENT.items():
                os.environ.setdefault(name, value)
            from transformers import AutoTokenizer
            from vllm import LLM

            path = model_path(
                self.config, environment_variable="DAI_ASR_I18N_GRANITE_MODEL_PATH", allow_patterns=_ALLOW_PATTERNS
            )
            self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            # One sequence at a time: vLLM is not batch-invariant, so batching could change greedy outputs.
            self._engine = LLM(
                model=path,
                dtype=self.config.compute_type,
                max_model_len=int(self._option("max_model_len", 16_384)),
                max_num_seqs=1,
                limit_mm_per_prompt={"audio": 1},
                gpu_memory_utilization=float(self._option("gpu_memory_utilization", 0.90)),
            )
        return self._engine, self._tokenizer

    def _transcribe_one(self, audio_path: Path, language: str | None) -> Transcript:
        from vllm import SamplingParams

        engine, tokenizer = self._load()
        code = base_language(language)
        audio, duration = decode_audio(audio_path)
        chat = [{"role": "user", "content": f"<|audio|>{prompt_for(code)}"}]
        prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        request = {"prompt": prompt, "multi_modal_data": {"audio": (audio, SAMPLE_RATE)}}
        # max_tokens=None: the context left after the prompt, whose length includes the audio tokens.
        sampling = SamplingParams(temperature=float(self._option("temperature", 0.0)), max_tokens=None)
        outputs = engine.generate([request], sampling, use_tqdm=False)
        if len(outputs) != 1 or len(outputs[0].outputs) != 1:
            raise RuntimeError("Granite vLLM did not return exactly one completion for one request")
        completion = outputs[0].outputs[0]
        if completion.finish_reason != "stop":
            raise RuntimeError(f"Granite incomplete generation: finish_reason={completion.finish_reason}")
        return Transcript(text=completion.text.strip(), language=language, duration_s=duration)

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        if base_language(language) not in LANGUAGE_NAMES:
            raise ValueError(f"Granite Speech 5.0 supports {sorted(LANGUAGE_NAMES)}; got {language!r}")
        return transcribe_long(
            audio_path,
            language,
            self._transcribe_one,
            max_input_s=float(self._option("max_input_s", 120.0)),
            target_factor=float(self._option("window_target_factor", 0.98)),
        )


__all__ = ["GraniteSpeechBackend"]
