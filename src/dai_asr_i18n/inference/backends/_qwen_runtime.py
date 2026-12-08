"""The leaderboard's Qwen3-ASR runtime (`qwen-vllm-whole-v1`) and its fail-closed checks. No GPU imports here.

The ASR bench v1 (redo) and v2 runs of Qwen3-ASR-1.7B used this runtime: the author's vLLM image, pinned by digest,
with its own package versions; one request per file up to the toolkit's 1,200 s limit; no output cap, so generation
runs to the checkpoint's 65,536-token context; greedy, bf16, batch one, automatic language detection. Every loaded
worker checks that its audio encoder uses FlashAttention in every layer and keeps audio attention windows apart.
"""

from __future__ import annotations

RUNTIME_VERSION = "qwen-vllm-whole-v1"
IMAGE = "qwenllm/qwen3-asr@sha256:fb75b775f089e06e5a1aaebffd421e37505cc630d50c86d889d95ffa45a7e16a"
MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MODEL_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
PACKAGES = {"torch": "2.9.1", "vllm": "0.14.0", "qwen-asr": "0.0.4", "transformers": "4.57.6"}
# The author toolkit's per-call limit (qwen-asr MAX_ASR_INPUT_SECONDS); every benchmark clip is shorter.
MAX_INPUT_S = 1200.0
# The checkpoint's text max_position_embeddings at MODEL_REVISION. No output cap: generation may use it all.
MAX_MODEL_LEN = 65536
GPU_MEMORY_UTILIZATION = 0.8


def llm_settings() -> dict[str, object]:
    """Qwen3ASRModel.LLM arguments of the leaderboard run."""

    return {
        "dtype": "bfloat16",
        "max_new_tokens": None,
        "max_model_len": MAX_MODEL_LEN,
        # vLLM's default step budget is smaller than a long clip's audio tokens (~13/s, ~11.7k at 900 s); such a
        # request is never scheduled and hangs.
        "max_num_batched_tokens": MAX_MODEL_LEN,
        "max_inference_batch_size": 1,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "worker_extension_cls": f"{__name__}.QwenWorkerExtension",
    }


def validate_packages(actual: dict[str, str | None]) -> None:
    if any(actual.get(name) != version for name, version in PACKAGES.items()):
        raise RuntimeError(f"Qwen runtime package drift: {actual}; expected {PACKAGES}")


def validate_attention(report: dict) -> None:
    if report.get("encoder_backend") != "FLASH_ATTN" or not report.get("layer_backends"):
        raise RuntimeError(f"Qwen requires FlashAttention in its audio encoder: {report}")
    if any(name != "FLASH_ATTN" for name in report["layer_backends"]):
        raise RuntimeError(f"Qwen audio attention layer fell back: {report}")


def inspect_audio_worker(model) -> dict:
    """Runs inside the vLLM worker: effective attention modules and audio window isolation."""

    import torch

    encoder = model.audio_tower
    report = {
        "model_class": type(model).__module__ + "." + type(model).__name__,
        "encoder_backend": encoder.attn_backend.name,
        "layer_backends": [layer.self_attn.attn.attn_backend.name for layer in encoder.layers],
    }
    validate_attention(report)
    # Perturb only window 2; window 1 must stay identical. Merging the windows is the positive control: the same
    # perturbation must then reach window 1.
    attention = encoder.layers[0].self_attn
    generator = torch.Generator(device=encoder.device).manual_seed(1729)
    x = torch.randn(32, attention.embed_dim, device=encoder.device, dtype=encoder.dtype, generator=generator)
    y = x.clone()
    y[16:] += 2
    with torch.inference_mode():
        differences = {}
        for name, boundaries in (("separate", [0, 16, 32]), ("merged", [0, 32])):
            cu = torch.tensor(boundaries, device=encoder.device, dtype=torch.int32)
            max_length = (cu[1:] - cu[:-1]).max()
            a = attention(x, cu, max_length)
            b = attention(y, cu, max_length)
            differences[name] = float((a[:16] - b[:16]).abs().max())
    if differences["separate"] != 0 or not differences["merged"] > 0:
        raise RuntimeError(f"Qwen audio-window isolation failed: {differences}")
    report["window_isolation_max_delta"] = differences
    return report


class QwenWorkerExtension:
    """Named RPC, so no executable function goes through vLLM's serializer."""

    def inspect_qwen_runtime(self):
        return inspect_audio_worker(self.model_runner.model)


class QwenGenerationLimitError(RuntimeError):
    """Generation stopped at the context limit. The request fails; the author-parsed partial text is kept as
    evidence only."""

    def __init__(self, message: str, record: dict) -> None:
        super().__init__(message)
        self.record = record
        self.partial_text: str | None = None


class CheckedGenerator:
    """Observes the author's unchanged generate call before its wrapper drops finish reasons."""

    def __init__(self, llm) -> None:
        self.llm = llm
        self.records: list[dict] = []

    def generate(self, *args, **kwargs):
        outputs = self.llm.generate(*args, **kwargs)
        if not outputs:
            raise RuntimeError("Qwen returned no generation results")
        for output in outputs:
            if not output.finished or len(output.outputs) != 1:
                raise RuntimeError("Qwen returned unfinished or ambiguous generation results")
            completion = output.outputs[0]
            record = {
                "finish_reason": completion.finish_reason,
                "stop_reason": completion.stop_reason,
                "output_tokens": len(completion.token_ids),
                "raw_text": completion.text,
            }
            self.records.append(record)
            if completion.finish_reason != "stop":
                raise QwenGenerationLimitError(
                    f"Qwen incomplete generation: finish_reason={completion.finish_reason}, "
                    f"output_tokens={len(completion.token_ids)}; refusing a truncated transcript",
                    record,
                )
        return outputs
