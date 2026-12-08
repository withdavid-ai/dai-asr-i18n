"""Local Cohere Transcribe (03-2026) backend on vLLM."""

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
    vllm_preflight,
)
from dai_asr_i18n.inference.base import InferenceBackend, Transcript
from dai_asr_i18n.inference.config import ModelConfig

BACKEND = "cohere-transcribe-vllm"
# The model card's fourteen languages; the language is required and sent as decoder control tokens.
SUPPORTED_LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())
_OPTIONS = {"max_batch_size", "max_output_length", "gpu_memory_utilization", "temperature", "seed"}
_PACKAGES = ("vllm", "torch", "transformers", "huggingface_hub")
# Configs, tokenizer, remote code and weights at the pinned revision.
_ALLOW_PATTERNS = ["*.json", "*.py", "*.model", "*.txt", "*.safetensors"]


class CohereTranscribeBackend(InferenceBackend):
    """Whole recordings; vLLM splits long audio with the checkpoint's own energy-based chunking."""

    def __init__(self, config: ModelConfig) -> None:
        check_config(config, backend=BACKEND, label="Cohere Transcribe", options=_OPTIONS)
        self.config = config
        self._engine: Any = None

    def _option(self, name: str, default: Any) -> Any:
        return self.config.options.get(name, default)

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": package_versions(_PACKAGES),
            "provider": "Cohere",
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
        ok, error = vllm_preflight(self.config, label="Cohere Transcribe", modules=("vllm",))
        return {"ok": ok, "error": error, "identity": self.identity}

    def _load(self) -> Any:
        if self._engine is None:
            for name, value in VLLM_ENVIRONMENT.items():
                os.environ.setdefault(name, value)
            from vllm import LLM

            path = model_path(
                self.config, environment_variable="DAI_ASR_I18N_COHERE_MODEL_PATH", allow_patterns=_ALLOW_PATTERNS
            )
            self._engine = LLM(
                model=path,
                trust_remote_code=True,
                dtype=self.config.compute_type,
                max_num_seqs=int(self._option("max_batch_size", 8)),
                limit_mm_per_prompt={"audio": 1},
                gpu_memory_utilization=float(self._option("gpu_memory_utilization", 0.90)),
                generation_config="vllm",
                seed=int(self._option("seed", 0)),
            )
        return self._engine

    def _chunks(self, audio: Any, stt_config: Any) -> list[Any]:
        """vLLM's transcription-API chunking: the checkpoint limit applies to chunks, not recordings."""
        from vllm.multimodal.audio import split_audio

        limit = stt_config.max_audio_clip_s
        if limit is None or len(audio) / SAMPLE_RATE <= limit:
            return [audio]
        if not stt_config.allow_audio_chunking:
            raise RuntimeError("Cohere checkpoint requires chunking but does not enable it")
        chunks = split_audio(
            audio_data=audio,
            sample_rate=SAMPLE_RATE,
            max_clip_duration_s=limit,
            overlap_duration_s=stt_config.overlap_chunk_second,
            min_energy_window_size=stt_config.min_energy_split_window_size,
        )
        if not chunks or sum(len(chunk) for chunk in chunks) != len(audio):
            raise RuntimeError("vLLM audio splitting did not preserve the full recording")
        return chunks

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        code = base_language(language)
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Cohere Transcribe requires a language in {sorted(SUPPORTED_LANGUAGES)}; got {language!r}"
            )
        from vllm import SamplingParams
        from vllm.config.speech_to_text import SpeechToTextParams
        from vllm.model_executor.models.cohere_asr import CohereAsrForConditionalGeneration as CohereASR

        engine = self._load()
        model_config = engine.model_config
        stt_config = CohereASR.get_speech_to_text_config(model_config, "transcribe")
        if stt_config.sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"Cohere checkpoint does not use {SAMPLE_RATE} Hz audio: {stt_config}")
        audio, duration = decode_audio(audio_path)
        chunks = self._chunks(audio, stt_config)
        cap = int(self._option("max_output_length", 512))
        requests = []
        for chunk in chunks:
            # The language is applied to every chunk separately, as in vLLM's transcription API.
            prompt = CohereASR.get_generation_prompt(
                SpeechToTextParams(audio=chunk, stt_config=stt_config, model_config=model_config, language=code)
            )
            budget = min(cap, model_config.max_model_len - len(prompt["prompt_token_ids"]))
            if budget <= 0:
                raise RuntimeError("Cohere decoder prefix leaves no output-token budget")
            sampling = SamplingParams(
                temperature=float(self._option("temperature", 0.0)),
                max_tokens=budget,
                seed=int(self._option("seed", 0)),
            )
            requests.append((prompt, sampling))

        texts: list[str] = []
        capped = 0
        batch_size = int(self._option("max_batch_size", 8))
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset : offset + batch_size]
            outputs = engine.generate(
                [prompt for prompt, _ in batch], sampling_params=[sampling for _, sampling in batch], use_tqdm=False
            )
            if len(outputs) != len(batch):
                raise RuntimeError(f"vLLM returned {len(outputs)} rows for {len(batch)} Cohere chunks")
            for output in outputs:
                if not output.finished or len(output.outputs) != 1:
                    raise RuntimeError("Cohere vLLM returned an unfinished or ambiguous generation")
                completion = output.outputs[0]
                if completion.finish_reason not in {"stop", "length"}:
                    raise RuntimeError(f"unknown Cohere finish reason: {completion.finish_reason!r}")
                # A chunk that reaches the output cap is kept and flagged, as on the leaderboard.
                capped += completion.finish_reason == "length"
                texts.append(CohereASR.post_process_output(completion.text).strip())
        separator = "" if code in CohereASR.no_space_languages else " "
        return Transcript(
            text=separator.join(text for text in texts if text),
            language=language,
            duration_s=duration,
            metadata={"chunk_count": len(chunks), "capped_chunks": capped},
        )


__all__ = ["CohereTranscribeBackend"]
