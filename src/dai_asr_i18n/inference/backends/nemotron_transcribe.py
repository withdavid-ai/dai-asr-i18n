"""NVIDIA Nemotron 3.5 Transcribe 30B-A4B, plain mode, through NVIDIA's reference vLLM server.

The model card serves the model with vLLM and the NeMo Speech plugin (`nemo_speechlm`), installed from a
pinned NVIDIA-NeMo/Speech commit into its own virtual environment. This backend talks to that server over its
OpenAI-compatible chat-completions endpoint. It starts the server itself with the leaderboard's exact command
unless `DAI_ASR_I18N_NEMOTRON35_SERVER_URL` names one that is already running with that command.

Each prepared channel goes in whole (the model accepts up to one hour) with the model card's verbatim
transcription prompt naming the clip's language, greedy decoding and seed 0. The scored text has the model's
speaker, event and style tags removed and then the model card's generation-loop guardrail applied. A reply that
stopped at the token limit is kept as its guarded partial text and marked in the metadata, as the leaderboard
scored it.

Only the separated channels (ch1, ch2) are scored from this mode. The model's mono speaker-attributed cells come
from a different prompt and server-side alignment, which this backend does not run.
"""

from __future__ import annotations

import atexit
import base64
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dai_asr_i18n.inference.base import InferenceBackend, Transcript, TranscriptSegment
from dai_asr_i18n.inference.config import ModelConfig

BACKEND = "nemotron35-transcribe-vllm"
# Benchmark language -> the language name used in the prompt.
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mr": "Marathi",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Chinese Mandarin",
}
# The model card's verbatim transcription prompt. The card says "Language: as spoken"; the benchmark names the
# clip's language, as it does for other models that accept one.
PROMPTS = {
    "plain": (
        "Audio transcription. Language: {language}. Wording: verbatim, including fillers and repetitions. "
        "Formatting: punctuation and capitalization. Output: transcript only."
    ),
}
# Speaker, event and style tags the model can emit; special tokens are kept in the reply so they can be removed.
TAG = re.compile(r"<(?:spk|ev|sty):[^>]*>")
# The model card's generation-loop guardrail: a character repeated >= 21 times, or an exact 1-4096 character
# block repeated >= 20 times, collapses to one copy.
CHAR_RUN = re.compile(r"(.)\1{20,}", re.DOTALL)
BLOCK_RUN = re.compile(r"(.{1,4096}?)\1{19,}", re.DOTALL)
MIME_TYPES = {"WAV": "audio/wav", "FLAC": "audio/flac", "OGG": "audio/ogg", "MP3": "audio/mpeg"}
# Server flags of the leaderboard run (BF16 on one 80 GB H100). The model card uses a 0.94 memory share and 192
# sequences; the run used 0.85 (long timestamped clips ran the audio encoder out of memory at 0.94) and 32.
SERVER_FLAGS = (
    "--trust-remote-code",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "65536",
    "--max-num-batched-tokens",
    "4096",
    "--enable-chunked-prefill",
    "--no-enable-prefix-caching",
    "--use-replayssm",
    "--mamba-backend",
    "flashinfer",
    "--mamba-cache-mode",
    "none",
    "--mm-processor-cache-gb",
    "0",
    "--no-async-scheduling",
    "--limit-mm-per-prompt",
    '{"audio":{"count":6,"length":120000000}}',
    "--speculative-config",
    '{"method":"mtp","num_speculative_tokens":8}',
    "--reasoning-parser",
    "nemotron_v3",
    "--trust-request-mm-kwargs",
    "--middleware",
    "nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware",
)
_OPTIONS = {
    "mode",
    "max_new_tokens",
    "max_audio_s",
    "loop_guardrail",
    "score_partial_on_limit",
    "gpu_memory_utilization",
    "max_num_seqs",
    "weights_sha256",
    "nemo_speech_commit",
    "server_startup_timeout_s",
    "request_timeout_s",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def cleanup_generation_loops(text: str) -> str:
    """The model card's loop guardrail: collapse long character runs and repeated blocks to one copy."""
    text = CHAR_RUN.sub(lambda match: match.group(1), text)
    return BLOCK_RUN.sub(lambda match: match.group(1), text)


def prompt_for(mode: str, language: str) -> str:
    return PROMPTS[mode].format(language=LANGUAGE_NAMES[language])


def build_request(model_id: str, mode: str, language: str, audio_b64: str, mime_type: str, max_tokens: int) -> dict:
    """The chat-completions request: model card prompt, the whole clip as a data URL, greedy decoding."""
    return {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_for(mode, language)},
                    {"type": "audio_url", "audio_url": {"url": f"data:{mime_type};base64,{audio_b64}"}},
                ],
            }
        ],
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "seed": 0,
    }


def scored_text(content: str, *, guardrail: bool, limit_hit: bool = False) -> str:
    """The scored text, cleaned in the leaderboard's order.

    A complete output: tags removed and whitespace collapsed, then the loop guardrail. A partial output kept at the
    token limit: the guardrail on the raw output (once when the partial was kept, once more on every output), then
    tags removed.
    """
    if not guardrail:
        return " ".join(TAG.sub(" ", content).split())
    if limit_hit:
        content = cleanup_generation_loops(cleanup_generation_loops(content))
        return " ".join(TAG.sub(" ", content).split())
    return cleanup_generation_loops(" ".join(TAG.sub(" ", content).split()))


class Nemotron35TranscribeBackend(InferenceBackend):
    def __init__(self, config: ModelConfig) -> None:
        if config.backend != BACKEND:
            raise ValueError(f"Nemotron35TranscribeBackend cannot load backend {config.backend!r}")
        if config.revision is None:
            raise ValueError("Nemotron 3.5 Transcribe configs must pin model.revision to a full commit SHA")
        unknown = set(config.options) - _OPTIONS
        if unknown:
            raise ValueError(f"unsupported Nemotron 3.5 Transcribe options: {', '.join(sorted(unknown))}")
        if config.options.get("mode", "plain") not in PROMPTS:
            raise ValueError(f"Nemotron 3.5 Transcribe mode must be one of {sorted(PROMPTS)}")
        for name in ("loop_guardrail", "score_partial_on_limit"):
            if not isinstance(config.options.get(name, True), bool):
                raise ValueError(f"Nemotron 3.5 Transcribe {name} must be true or false")
        weights = config.options.get("weights_sha256")
        if weights is not None and (not isinstance(weights, str) or not _SHA256.fullmatch(weights)):
            raise ValueError("Nemotron 3.5 Transcribe weights_sha256 must be a lowercase SHA-256 hex digest")
        commit = config.options.get("nemo_speech_commit")
        if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            raise ValueError("Nemotron 3.5 Transcribe nemo_speech_commit must be a full commit SHA")
        self.config = config
        self.mode = str(config.options.get("mode", "plain"))
        self.max_tokens = int(config.options.get("max_new_tokens", 16384))
        self.max_audio_s = float(config.options.get("max_audio_s", 3600.0))
        self._server: subprocess.Popen | None = None
        self._url: str | None = None

    @property
    def identity(self) -> dict[str, object]:
        return {
            "backend": self.config.backend,
            "backend_version": self.config.options["nemo_speech_commit"],
            "provider": "NVIDIA",
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "model_loading_policy": "pinned-snapshot-v1",
            "provider_managed": False,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "environment": list(self.config.environment),
            "transcribes": self.config.transcribes,
            "diarizes": self.config.diarizes,
            "server_command": self.server_command("<model-path>"),
            "options": self.config.options,
        }

    @staticmethod
    def _vllm_executable() -> str:
        return os.environ.get("DAI_ASR_I18N_NEMOTRON35_VLLM", "vllm")

    def preflight(self) -> dict[str, object]:
        if os.environ.get("DAI_ASR_I18N_NEMOTRON35_SERVER_URL"):
            return {"ok": True, "error": None, "identity": self.identity}
        found = shutil.which(self._vllm_executable()) is not None
        return {
            "ok": found,
            "error": None
            if found
            else "Nemotron 3.5 Transcribe needs vLLM with the NeMo Speech plugin: set DAI_ASR_I18N_NEMOTRON35_VLLM "
            "to its vllm executable or DAI_ASR_I18N_NEMOTRON35_SERVER_URL to a running server",
            "identity": self.identity,
        }

    def server_command(self, model_path: str, port: int = 8000) -> list[str]:
        command = [self._vllm_executable(), "serve", model_path, "--served-model-name", self.config.model_id]
        command += list(SERVER_FLAGS)
        command += ["--gpu-memory-utilization", str(self.config.options.get("gpu_memory_utilization", 0.85))]
        command += ["--max-num-seqs", str(int(self.config.options.get("max_num_seqs", 32)))]
        command += ["--host", "127.0.0.1", "--port", str(port)]
        return command

    @staticmethod
    def server_environment() -> dict[str, str]:
        return {
            "VLLM_PLUGINS": "nemo_speechlm",
            "VLLM_MAX_AUDIO_DECODE_DURATION_S": "3600",
            # A 15-minute channel at 44.1 kHz is about 105 MB as base64.
            "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "180",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
        }

    def _model_path(self) -> str:
        path = os.environ.get("DAI_ASR_I18N_NEMOTRON35_MODEL_PATH")
        if path is not None:
            return path
        from huggingface_hub import snapshot_download

        return snapshot_download(self.config.model_id, revision=self.config.revision)

    def _endpoint(self) -> str:
        if self._url is not None:
            if self._server is not None and self._server.poll() is not None:
                raise RuntimeError(f"the Nemotron vLLM server exited with code {self._server.returncode}")
            return self._url
        configured = os.environ.get("DAI_ASR_I18N_NEMOTRON35_SERVER_URL")
        if configured:
            self._url = configured.rstrip("/")
            return self._url
        command = self.server_command(self._model_path())
        self._server = subprocess.Popen(command, env={**os.environ, **self.server_environment()})
        atexit.register(self._server.terminate)
        url = "http://127.0.0.1:8000"
        deadline = time.monotonic() + float(self.config.options.get("server_startup_timeout_s", 1800))
        while time.monotonic() < deadline:
            if self._server.poll() is not None:
                raise RuntimeError("the Nemotron vLLM server exited during startup")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
                    if response.status == 200:
                        self._url = url
                        return url
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)
        raise TimeoutError("the Nemotron vLLM server did not become ready")

    def _post(self, request: dict) -> dict:
        timeout = float(self.config.options.get("request_timeout_s", 3000))
        payload = json.dumps(request).encode()
        http_request = urllib.request.Request(
            f"{self._endpoint()}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ValueError(f"Nemotron HTTP {error.code}: {error.read()[:4000].decode(errors='replace')}") from error

    def transcribe(self, audio_path: Path, *, language: str | None) -> Transcript:
        import soundfile as sf

        lang = None if language is None else language.replace("_", "-").split("-")[0].lower()
        if lang not in LANGUAGE_NAMES:
            raise ValueError(f"Nemotron 3.5 Transcribe is benchmarked on 21 languages, not {language!r}")
        info = sf.info(str(audio_path))
        if info.channels != 1 or not 0 < info.duration <= self.max_audio_s:
            raise ValueError(f"Nemotron 3.5 Transcribe requires mono audio of at most {self.max_audio_s:g} s")
        if info.format not in MIME_TYPES:
            raise ValueError(f"Nemotron 3.5 Transcribe has no data URL type for {info.format!r} audio")
        audio = base64.b64encode(Path(audio_path).read_bytes()).decode()
        request = build_request(self.config.model_id, self.mode, lang, audio, MIME_TYPES[info.format], self.max_tokens)
        return self.to_transcript(self._post(request), language=lang, duration=float(info.duration))

    def to_transcript(self, body: dict[str, Any], *, language: str, duration: float) -> Transcript:
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason")
        limit_hit = finish_reason != "stop"
        if limit_hit and not (finish_reason == "length" and self.config.options.get("score_partial_on_limit", True)):
            raise ValueError(f"incomplete Nemotron transcription: finish_reason={finish_reason}")
        text = scored_text(
            content, guardrail=bool(self.config.options.get("loop_guardrail", True)), limit_hit=limit_hit
        )
        if not math.isfinite(duration):
            raise ValueError("audio duration must be finite")
        return Transcript(
            text=text,
            language=language,
            duration_s=duration,
            segments=(TranscriptSegment(text=text, start_s=0.0, end_s=duration),) if text else (),
            metadata={
                "mode": self.mode,
                "prompt": prompt_for(self.mode, language),
                "finish_reason": finish_reason,
                "generation_limit_hit": limit_hit,
                "raw_text": content,
                "usage": body.get("usage"),
                "timing_granularity": "whole_clip_envelope",
            },
        )


__all__ = ["Nemotron35TranscribeBackend", "cleanup_generation_loops", "scored_text"]
