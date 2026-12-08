from __future__ import annotations

import json
import os
import sys
import tomllib
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends.cohere import CohereTranscribeBackend
from dai_asr_i18n.inference.backends.granite import GraniteSpeechBackend
from dai_asr_i18n.inference.backends.sov import SovTranscribeBackend, audio_limits
from dai_asr_i18n.model_configs.loader import _parse_model

COHERE = "cohere-transcribe-03-2026"
GRANITE = "granite-speech-5.0-2b"
SOV = "sov-transcribe-1"


def _audio(path: Path, duration_s: float = 0.1, rate: int = 16_000) -> Path:
    rng = np.random.default_rng(0)
    sf.write(path, 0.1 * rng.standard_normal(round(rate * duration_s)).astype(np.float32), rate, subtype="PCM_16")
    return path


def _completion(text: str, finish_reason: str = "stop", tokens: int = 3):
    return SimpleNamespace(text=text, finish_reason=finish_reason, stop_reason=None, token_ids=[0] * tokens)


def _output(text: str, finish_reason: str = "stop", prompt_token_ids: list[int] | None = None):
    return SimpleNamespace(
        finished=True, outputs=[_completion(text, finish_reason)], prompt_token_ids=prompt_token_ids or [1, 2]
    )


class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _install(monkeypatch: pytest.MonkeyPatch, modules: dict[str, dict]) -> None:
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)


def _install_vllm(monkeypatch: pytest.MonkeyPatch, llm: type, **extra: dict) -> None:
    _install(
        monkeypatch,
        {
            "vllm": {"LLM": llm, "SamplingParams": SamplingParams},
            "torch": {"cuda": SimpleNamespace(is_available=lambda: True), "Tensor": type("Tensor", (), {})},
            **extra,
        },
    )


# Run profiles and catalog entries


@pytest.mark.parametrize(
    ("name", "backend", "model_id", "revision", "channels"),
    [
        (COHERE, "cohere-transcribe-vllm", "CohereLabs/cohere-transcribe-03-2026", "d552dadc29", ("ch1", "ch2")),
        (GRANITE, "granite-speech-vllm", "ibm-granite/granite-speech-5.0-2b", "9816016981", ("ch1", "ch2", "mono")),
        (
            SOV,
            "sov-transcribe-vllm",
            "salesforce-sovereign-intelligence/SOV-Transcribe-1",
            "505d8fae24",
            ("ch1", "ch2", "mono"),
        ),
    ],
)
def test_run_profiles_pin_the_leaderboard_checkpoints(name, backend, model_id, revision, channels):
    config = load_run_config(name)
    assert config.channels == channels
    assert config.sample_rate_hz == 16_000
    assert config.model.backend == backend
    assert config.model.model_id == model_id
    assert config.model.revision.startswith(revision)
    assert config.model.compute_type == "bfloat16"


@pytest.mark.parametrize(
    ("key", "run_config", "languages"),
    [
        ("cohere_transcribe", COHERE, {"ar", "de", "en", "es", "fr", "it", "ja", "ko", "pt", "vi", "zh"}),
        ("granite_speech_5_2b", GRANITE, {"en", "fr", "de", "es", "pt", "ja"}),
        ("sov_transcribe_1", SOV, {"de", "en", "es", "fr", "it", "pt"}),
    ],
)
def test_catalog_entries_validate_and_match_the_run_profiles(key, run_config, languages):
    resource = resources.files("dai_asr_i18n.model_configs").joinpath(f"{key}.toml")
    model = _parse_model(tomllib.loads(resource.read_text(encoding="utf-8")), filename=f"{key}.toml")
    config = load_run_config(run_config)
    assert model.reproducibility == "pinned"
    assert model.model_id == config.model.model_id
    assert model.model_revision == config.model.revision
    assert set(model.languages) == languages
    assert model.channels == config.channels


@pytest.mark.parametrize(
    ("backend_class", "name"),
    [(CohereTranscribeBackend, COHERE), (GraniteSpeechBackend, GRANITE), (SovTranscribeBackend, SOV)],
)
def test_backends_require_a_pinned_revision_and_known_options(backend_class, name):
    config = load_run_config(name).model
    with pytest.raises(ValueError, match="must pin model.revision"):
        backend_class(replace(config, revision=None))
    with pytest.raises(ValueError, match="unsupported .* options: beam_size"):
        backend_class(replace(config, options={**config.options, "beam_size": 4}))
    with pytest.raises(ValueError, match="cannot load backend"):
        backend_class(replace(config, backend="qwen3-asr"))


@pytest.mark.parametrize(
    ("backend_class", "name"),
    [(CohereTranscribeBackend, COHERE), (GraniteSpeechBackend, GRANITE), (SovTranscribeBackend, SOV)],
)
def test_preflight_reports_a_missing_gpu_runtime_without_loading(backend_class, name, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    result = backend_class(load_run_config(name).model).preflight()
    assert result["ok"] is False
    assert "requires" in result["error"]
    assert result["identity"]["model_loading_policy"] == "pinned-snapshot-v1"


@pytest.mark.parametrize(
    ("backend_class", "name", "language"),
    [(CohereTranscribeBackend, COHERE, "hi"), (GraniteSpeechBackend, GRANITE, "it"), (SovTranscribeBackend, SOV, "ja")],
)
def test_backends_refuse_unsupported_languages_before_loading(backend_class, name, language, tmp_path):
    with pytest.raises(ValueError, match="got 'hi'|got 'it'|got 'ja'"):
        backend_class(load_run_config(name).model).transcribe(_audio(tmp_path / "a.wav"), language=language)


# Cohere Transcribe


def _cohere_modules(monkeypatch, calls: dict, *, finish_reasons=("stop",), max_audio_clip_s=35.0):
    stt_config = SimpleNamespace(
        sample_rate=16_000,
        max_audio_clip_s=max_audio_clip_s,
        allow_audio_chunking=True,
        overlap_chunk_second=1,
        min_energy_split_window_size=1600,
    )

    class LLM:
        def __init__(self, **kwargs):
            calls["llm"] = kwargs
            self.model_config = SimpleNamespace(max_model_len=520)

        def generate(self, prompts, *, sampling_params, use_tqdm):
            calls.setdefault("batches", []).append((prompts, sampling_params))
            reasons = iter(finish_reasons * len(prompts))
            return [_output(f" {prompt['text']} ", next(reasons)) for prompt in prompts]

    class CohereASR:
        no_space_languages = {"ja", "zh"}

        @staticmethod
        def get_speech_to_text_config(model_config, task):
            calls["task"] = task
            return stt_config

        @staticmethod
        def get_generation_prompt(params):
            calls.setdefault("languages", []).append(params.language)
            index = len(calls["languages"])
            return {"prompt_token_ids": [0] * 10, "text": f"chunk{index}"}

        @staticmethod
        def post_process_output(text):
            return text

    def split_audio(*, audio_data, sample_rate, max_clip_duration_s, overlap_duration_s, min_energy_window_size):
        calls["split"] = (sample_rate, max_clip_duration_s, overlap_duration_s, min_energy_window_size)
        half = len(audio_data) // 2
        return [audio_data[:half], audio_data[half:]]

    _install_vllm(
        monkeypatch,
        LLM,
        **{
            "vllm.config": {},
            "vllm.config.speech_to_text": {"SpeechToTextParams": SimpleNamespace},
            "vllm.model_executor": {},
            "vllm.model_executor.models": {},
            "vllm.model_executor.models.cohere_asr": {"CohereAsrForConditionalGeneration": CohereASR},
            "vllm.multimodal": {},
            "vllm.multimodal.audio": {"split_audio": split_audio},
        },
    )
    monkeypatch.setenv("DAI_ASR_I18N_COHERE_MODEL_PATH", "/models/cohere")


def test_cohere_sends_the_language_and_the_leaderboard_engine_settings(tmp_path, monkeypatch):
    calls: dict = {}
    _cohere_modules(monkeypatch, calls)
    backend = CohereTranscribeBackend(load_run_config(COHERE).model)
    assert backend.preflight()["ok"] is True
    assert "llm" not in calls

    result = backend.transcribe(_audio(tmp_path / "a.wav", rate=8_000), language="pt-BR")

    assert calls["llm"] == {
        "model": "/models/cohere",
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "limit_mm_per_prompt": {"audio": 1},
        "gpu_memory_utilization": 0.90,
        "generation_config": "vllm",
        "seed": 0,
    }
    assert calls["task"] == "transcribe"
    assert calls["languages"] == ["pt"]
    assert "split" not in calls
    [(_, [sampling])] = calls["batches"]
    # The budget is min(512, max_model_len - prompt tokens).
    assert sampling.kwargs == {"temperature": 0.0, "max_tokens": 510, "seed": 0}
    assert result.text == "chunk1"
    assert result.language == "pt-BR"


def test_cohere_splits_long_audio_and_keeps_capped_chunks(tmp_path, monkeypatch):
    calls: dict = {}
    _cohere_modules(monkeypatch, calls, finish_reasons=("stop", "length"), max_audio_clip_s=0.5)
    backend = CohereTranscribeBackend(load_run_config(COHERE).model)

    english = backend.transcribe(_audio(tmp_path / "a.wav", duration_s=1.0), language="en")
    japanese = backend.transcribe(_audio(tmp_path / "b.wav", duration_s=1.0), language="ja")

    assert calls["split"] == (16_000, 0.5, 1, 1600)
    assert english.text == "chunk1 chunk2"
    assert english.metadata == {"chunk_count": 2, "capped_chunks": 1}
    assert japanese.text == "chunk3chunk4"


def test_cohere_rejects_an_unknown_finish_reason(tmp_path, monkeypatch):
    calls: dict = {}
    _cohere_modules(monkeypatch, calls, finish_reasons=("abort",))
    with pytest.raises(RuntimeError, match="unknown Cohere finish reason"):
        CohereTranscribeBackend(load_run_config(COHERE).model).transcribe(_audio(tmp_path / "a.wav"), language="en")


# Granite Speech 5.0 2B


def _granite_modules(monkeypatch, calls: dict, *, finish_reason="stop"):
    class Tokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["tokenizer"] = (path, kwargs)
            return cls()

        def apply_chat_template(self, chat, **kwargs):
            calls.setdefault("chats", []).append((chat, kwargs))
            return f"<chat>{chat[0]['content']}"

    class LLM:
        def __init__(self, **kwargs):
            calls["llm"] = kwargs

        def generate(self, requests, sampling, *, use_tqdm):
            calls.setdefault("requests", []).append((requests, sampling))
            return [_output(f" part{len(calls['requests'])} ", finish_reason)]

    _install_vllm(monkeypatch, LLM, transformers={"AutoTokenizer": Tokenizer})


def test_granite_uses_the_card_prompt_and_greedy_single_sequence(tmp_path, monkeypatch):
    calls: dict = {}
    _granite_modules(monkeypatch, calls)
    monkeypatch.delenv("DAI_ASR_I18N_GRANITE_MODEL_PATH", raising=False)

    def snapshot_download(model_id, *, revision, allow_patterns):
        calls["snapshot"] = (model_id, revision, allow_patterns)
        return "/cache/granite"

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    config = load_run_config(GRANITE).model

    result = GraniteSpeechBackend(config).transcribe(_audio(tmp_path / "a.wav"), language="de")

    assert calls["snapshot"] == (
        config.model_id,
        config.revision,
        ["*.json", "*.jinja", "*.txt", "model.safetensors"],
    )
    assert calls["tokenizer"] == ("/cache/granite", {"local_files_only": True})
    assert calls["llm"] == {
        "model": "/cache/granite",
        "dtype": "bfloat16",
        "max_model_len": 16_384,
        "max_num_seqs": 1,
        "limit_mm_per_prompt": {"audio": 1},
        "gpu_memory_utilization": 0.90,
    }
    [(chat, kwargs)] = calls["chats"]
    assert chat == [
        {
            "role": "user",
            "content": "<|audio|>The speech is in German. Transcribe it exactly; do not translate. "
            "can you transcribe the speech into a written format?",
        }
    ]
    assert kwargs == {"tokenize": False, "add_generation_prompt": True}
    [([request], sampling)] = calls["requests"]
    audio, rate = request["multi_modal_data"]["audio"]
    assert rate == 16_000 and audio.dtype == np.float32
    assert sampling.kwargs == {"temperature": 0.0, "max_tokens": None}
    assert result.text == "part1"


def test_granite_windows_only_clips_over_the_limit(tmp_path, monkeypatch):
    calls: dict = {}
    _granite_modules(monkeypatch, calls)
    monkeypatch.setenv("DAI_ASR_I18N_GRANITE_MODEL_PATH", "/models/granite")
    config = load_run_config(GRANITE).model
    backend = GraniteSpeechBackend(replace(config, options={**config.options, "max_input_s": 1.0}))

    backend.transcribe(_audio(tmp_path / "fits.wav", duration_s=0.99), language="en")
    assert len(calls["requests"]) == 1
    result = backend.transcribe(_audio(tmp_path / "long.wav", duration_s=2.2), language="en")

    assert len(calls["requests"]) == 5
    assert result.text == "part2 part3 part4 part5"


def test_granite_fails_an_incomplete_generation(tmp_path, monkeypatch):
    calls: dict = {}
    _granite_modules(monkeypatch, calls, finish_reason="length")
    monkeypatch.setenv("DAI_ASR_I18N_GRANITE_MODEL_PATH", "/models/granite")
    with pytest.raises(RuntimeError, match="finish_reason=length"):
        GraniteSpeechBackend(load_run_config(GRANITE).model).transcribe(_audio(tmp_path / "a.wav"), language="en")


# SOV-Transcribe-1


def _sov_model(tmp_path: Path) -> Path:
    path = tmp_path / "sov"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"audio_token_id": 7, "downsample_factor": 4}))
    (path / "preprocessor_config.json").write_text(
        json.dumps({"sampling_rate": 16_000, "chunk_length": 30.0, "nb_max_frames": 3000})
    )
    return path


def _sov_modules(monkeypatch, calls: dict, *, audio_tokens=375, finish_reason="stop"):
    class LLM:
        def __init__(self, **kwargs):
            calls["llm"] = kwargs
            calls["env"] = {name: os.environ.get(name) for name in audio_limits(1800.0)}

        def chat(self, conversations, sampling, *, chat_template_kwargs, use_tqdm):
            [messages] = conversations
            url = messages[0]["content"][1]["audio_url"]["url"]
            staged = Path(url.removeprefix("file://"))
            calls["chat"] = {
                "messages": messages,
                "sampling": sampling.kwargs,
                "chat_template_kwargs": chat_template_kwargs,
                "staged_exists": staged.is_file(),
                "staged_under_allowed": staged.is_relative_to(calls["llm"]["allowed_local_media_path"]),
            }
            return [_output(" Olá mundo. ", finish_reason, [1] + [7] * audio_tokens + [2])]

    _install_vllm(monkeypatch, LLM)


def test_sov_sends_the_language_hint_prompt_and_card_sampling(tmp_path, monkeypatch):
    calls: dict = {}
    _sov_modules(monkeypatch, calls)
    for name in audio_limits(1800.0):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DAI_ASR_I18N_SOV_MODEL_PATH", str(_sov_model(tmp_path)))

    result = SovTranscribeBackend(load_run_config(SOV).model).transcribe(_audio(tmp_path / "a.wav"), language="pt")

    assert calls["env"] == {
        "VLLM_MAX_AUDIO_DECODE_DURATION_S": "1800",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "692",
        "VLLM_MAX_AUDIO_DECODE_BYTES": "691200000",
    }
    llm = dict(calls["llm"])
    llm.pop("allowed_local_media_path")
    assert llm == {
        "model": str(tmp_path / "sov"),
        "dtype": "bfloat16",
        "max_model_len": 32_768,
        "max_num_seqs": 1,
        "limit_mm_per_prompt": {"audio": 1},
        "gpu_memory_utilization": 0.90,
        "seed": 0,
    }
    chat = calls["chat"]
    assert chat["messages"][0]["content"][0] == {
        "type": "text",
        "text": "Transcribe the Portuguese audio into text, ensuring all punctuation marks are included.",
    }
    assert chat["sampling"] == {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "max_tokens": 8192,
        "seed": 0,
    }
    assert chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert chat["staged_exists"] and chat["staged_under_allowed"]
    assert result.text == "Olá mundo."
    assert result.metadata["audio_tokens"] == 375


def test_sov_refuses_a_partially_ingested_recording(tmp_path, monkeypatch):
    calls: dict = {}
    _sov_modules(monkeypatch, calls, audio_tokens=374)
    monkeypatch.setenv("DAI_ASR_I18N_SOV_MODEL_PATH", str(_sov_model(tmp_path)))
    with pytest.raises(RuntimeError, match="partially ingested"):
        SovTranscribeBackend(load_run_config(SOV).model).transcribe(_audio(tmp_path / "a.wav"), language="en")


def test_sov_fails_a_length_finish(tmp_path, monkeypatch):
    calls: dict = {}
    _sov_modules(monkeypatch, calls, finish_reason="length")
    monkeypatch.setenv("DAI_ASR_I18N_SOV_MODEL_PATH", str(_sov_model(tmp_path)))
    with pytest.raises(RuntimeError, match="incomplete generation"):
        SovTranscribeBackend(load_run_config(SOV).model).transcribe(_audio(tmp_path / "a.wav"), language="en")
