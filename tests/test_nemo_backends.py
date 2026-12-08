from __future__ import annotations

import contextlib
import hashlib
import sys
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from dai_asr_i18n.inference import load_run_config
from dai_asr_i18n.inference.backends.nemo_asr import NemotronStreamingAsrBackend, ParakeetTdtBackend
from dai_asr_i18n.inference.backends.nemotron_transcribe import (
    Nemotron35TranscribeBackend,
    cleanup_generation_loops,
    scored_text,
    tagged_turns,
)
from dai_asr_i18n.model_configs.loader import _load_toml, _parse_model


def _audio(path: Path, duration_s: float = 0.5) -> Path:
    sf.write(path, np.zeros(round(16_000 * duration_s), dtype=np.float32), 16_000, subtype="PCM_16")
    return path


def _checkpoint(tmp_path: Path, config, environment: str, monkeypatch: pytest.MonkeyPatch):
    """A fake .nemo file named by the environment, with the config's checksum pointed at it."""
    path = tmp_path / config.options["checkpoint_filename"]
    path.write_bytes(b"pinned checkpoint")
    monkeypatch.setenv(environment, str(path))
    options = {**config.options, "checkpoint_sha256": hashlib.sha256(b"pinned checkpoint").hexdigest()}
    return replace(config, options=options), path


class _Config(SimpleNamespace):
    pass


def _install_nemo(monkeypatch: pytest.MonkeyPatch, model) -> dict:
    """Stub torch, omegaconf and the NeMo modules the backends import; record restore_from calls."""
    calls: dict = {}

    class ASRModel:
        @staticmethod
        def restore_from(path, map_location=None):
            calls["restore_from"] = (path, map_location)
            return model

    class RNNTPromptTranscribeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    modules = {
        "nemo": ModuleType("nemo"),
        "nemo.collections": ModuleType("nemo.collections"),
        "nemo.collections.asr": ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.models": SimpleNamespace(ASRModel=ASRModel),
        "nemo.collections.asr.models.rnnt_bpe_models_prompt": SimpleNamespace(
            RNNTPromptTranscribeConfig=RNNTPromptTranscribeConfig
        ),
        "omegaconf": SimpleNamespace(open_dict=lambda _: contextlib.nullcontext()),
        "torch": SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            set_float32_matmul_precision=lambda value: calls.__setitem__("matmul_precision", value),
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


class _ParakeetModel:
    def __init__(self, hypothesis):
        self.hypothesis = hypothesis
        self.encoder = SimpleNamespace(att_context_size=[-1, -1])
        self.cfg = SimpleNamespace(
            preprocessor=SimpleNamespace(sample_rate=16_000), decoding=_Config(strategy="greedy")
        )
        self.calls: dict = {}

    def eval(self):
        self.calls["eval"] = True
        return self

    def change_attention_model(self, self_attention_model, att_context_size):
        self.calls["attention"] = (self_attention_model, att_context_size)
        self.encoder.att_context_size = list(att_context_size)

    def change_decoding_strategy(self, decoding):
        self.calls["strategy"] = decoding.strategy

    def transcribe(self, paths, **kwargs):
        self.calls["transcribe"] = (paths, kwargs)
        return [self.hypothesis]


def _parakeet_hypothesis():
    return SimpleNamespace(
        text="Hola, ¿qué tal? Bien.",
        timestamp={
            "word": [
                {"word": "Hola,", "start": 0.0, "end": 0.1},
                {"word": "¿qué", "start": 0.1, "end": 0.2},
                {"word": "tal?", "start": 0.2, "end": 0.3},
                {"word": "Bien.", "start": 0.35, "end": 0.45},
            ],
            "segment": [
                {"segment": "Hola, ¿qué tal?", "start": 0.0, "end": 0.3},
                {"segment": "Bien.", "start": 0.35, "end": 0.45},
            ],
        },
    )


def test_run_profiles_pin_revisions_and_separated_channels():
    # The leaderboard ran Parakeet and Nemotron 3.5 ASR on the mixed mono track too; the plain Nemotron 3.5
    # Transcribe profile is only the source of the live row's ch1/ch2.
    expected = {
        "parakeet-tdt-0.6b-v3": (
            "nemo-parakeet-tdt",
            "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
            ("ch1", "ch2", "mono"),
        ),
        "nemotron-3.5-asr-streaming-0.6b": (
            "nemo-nemotron-asr",
            "ea30d66debe3740a08b573244286791d423d6b3e",
            ("ch1", "ch2", "mono"),
        ),
        "nemotron-3.5-transcribe-30b-a4b": (
            "nemotron35-transcribe-vllm",
            "c17667641642c4265ff2b7037dd101b7d4567634",
            ("ch1", "ch2"),
        ),
    }
    for name, (backend, revision, channels) in expected.items():
        config = load_run_config(name)
        assert config.channels == channels
        assert config.sample_rate_hz == 16_000
        assert (config.model.backend, config.model.revision) == (backend, revision)
    ParakeetTdtBackend(load_run_config("parakeet-tdt-0.6b-v3").model)
    NemotronStreamingAsrBackend(load_run_config("nemotron-3.5-asr-streaming-0.6b").model)
    Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)


@pytest.mark.parametrize(
    ("backend", "name"),
    [
        (ParakeetTdtBackend, "parakeet-tdt-0.6b-v3"),
        (NemotronStreamingAsrBackend, "nemotron-3.5-asr-streaming-0.6b"),
        (Nemotron35TranscribeBackend, "nemotron-3.5-transcribe-30b-a4b"),
    ],
)
def test_backends_reject_unpinned_configs_and_unknown_options(backend, name):
    config = load_run_config(name).model
    with pytest.raises(ValueError, match="must pin model.revision"):
        backend(replace(config, revision=None))
    with pytest.raises(ValueError, match="unsupported"):
        backend(replace(config, options={**config.options, "beam_size": 4}))


def test_nemotron_asr_rejects_an_attention_context_off_the_latency_point():
    config = load_run_config("nemotron-3.5-asr-streaming-0.6b").model
    with pytest.raises(ValueError, match=r"attention_context must be \[56, 13\]"):
        NemotronStreamingAsrBackend(replace(config, options={**config.options, "attention_context": [56, 6]}))


def test_parakeet_applies_local_attention_and_keeps_native_timestamps(tmp_path: Path, monkeypatch):
    model = _ParakeetModel(_parakeet_hypothesis())
    calls = _install_nemo(monkeypatch, model)
    config, checkpoint = _checkpoint(
        tmp_path, load_run_config("parakeet-tdt-0.6b-v3").model, "DAI_ASR_I18N_PARAKEET_CHECKPOINT", monkeypatch
    )
    backend = ParakeetTdtBackend(config)
    assert backend.preflight()["ok"] is True
    assert "restore_from" not in calls

    result = backend.transcribe(_audio(tmp_path / "a.wav"), language="es")

    assert calls["restore_from"] == (str(checkpoint), "cuda")
    assert model.calls["attention"] == ("rel_pos_local_attn", [256, 256])
    assert model.calls["strategy"] == "greedy_batch"
    assert calls["matmul_precision"] == "highest"
    paths, kwargs = model.calls["transcribe"]
    assert kwargs == {"batch_size": 1, "timestamps": True, "verbose": False}
    assert result.text == "Hola, ¿qué tal? Bien."
    assert [segment.text for segment in result.segments] == ["Hola, ¿qué tal?", "Bien."]
    assert [len(segment.words) for segment in result.segments] == [3, 1]
    assert result.metadata["language_conditioning"] == "automatic; no language prompt"


def test_parakeet_rejects_timestamps_that_lose_transcript_content(tmp_path: Path, monkeypatch):
    hypothesis = _parakeet_hypothesis()
    hypothesis.timestamp["word"].pop()
    _install_nemo(monkeypatch, _ParakeetModel(hypothesis))
    config, _ = _checkpoint(
        tmp_path, load_run_config("parakeet-tdt-0.6b-v3").model, "DAI_ASR_I18N_PARAKEET_CHECKPOINT", monkeypatch
    )
    with pytest.raises(ValueError, match="word timestamps do not cover"):
        ParakeetTdtBackend(config).transcribe(_audio(tmp_path / "a.wav"), language="es")


def test_nemo_checkpoint_must_match_the_pinned_checksum(tmp_path: Path, monkeypatch):
    _install_nemo(monkeypatch, _ParakeetModel(_parakeet_hypothesis()))
    config, _ = _checkpoint(
        tmp_path, load_run_config("parakeet-tdt-0.6b-v3").model, "DAI_ASR_I18N_PARAKEET_CHECKPOINT", monkeypatch
    )
    config = replace(config, options={**config.options, "checkpoint_sha256": "0" * 64})
    with pytest.raises(ValueError, match="does not match the pinned checkpoint_sha256"):
        ParakeetTdtBackend(config).transcribe(_audio(tmp_path / "a.wav"), language="es")


def test_parakeet_downloads_the_pinned_revision_file(tmp_path: Path, monkeypatch):
    calls = _install_nemo(monkeypatch, _ParakeetModel(_parakeet_hypothesis()))
    config, checkpoint = _checkpoint(
        tmp_path, load_run_config("parakeet-tdt-0.6b-v3").model, "DAI_ASR_I18N_PARAKEET_CHECKPOINT", monkeypatch
    )
    monkeypatch.delenv("DAI_ASR_I18N_PARAKEET_CHECKPOINT")

    def hf_hub_download(repo_id, filename, *, revision):
        calls["download"] = (repo_id, filename, revision)
        return str(checkpoint)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
    ParakeetTdtBackend(config).transcribe(_audio(tmp_path / "a.wav"), language="es")
    assert calls["download"] == (
        "nvidia/parakeet-tdt-0.6b-v3",
        "parakeet-tdt-0.6b-v3.nemo",
        "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
    )


def test_nemotron_asr_pins_latency_disables_cuda_graphs_and_prompts_the_language(tmp_path: Path, monkeypatch):
    calls: dict = {}

    class Model:
        def __init__(self):
            self.encoder = SimpleNamespace(set_default_att_context_size=lambda value: calls.__setitem__("ctx", value))
            self.cfg = SimpleNamespace(decoding=_Config(greedy=_Config(use_cuda_graph_decoder=True)))

        def eval(self):
            return self

        def change_decoding_strategy(self, decoding):
            calls["cuda_graph"] = decoding.greedy.use_cuda_graph_decoder

        def transcribe(self, paths, override_config):
            calls["override"] = override_config.kwargs
            return [SimpleNamespace(text="你好 世界", timestamp={})]

    _install_nemo(monkeypatch, Model())
    config, _ = _checkpoint(
        tmp_path,
        load_run_config("nemotron-3.5-asr-streaming-0.6b").model,
        "DAI_ASR_I18N_NEMOTRON_ASR_CHECKPOINT",
        monkeypatch,
    )
    result = NemotronStreamingAsrBackend(config).transcribe(_audio(tmp_path / "a.wav"), language="zh")

    assert calls["ctx"] == [56, 13]
    assert calls["cuda_graph"] is False
    assert calls["override"] == {"target_lang": "zh", "timestamps": True, "verbose": False}
    assert result.text == "你好 世界"
    assert result.segments == ()


def test_nemotron_transcribe_server_command_matches_the_leaderboard_run(monkeypatch):
    monkeypatch.delenv("DAI_ASR_I18N_NEMOTRON35_VLLM", raising=False)
    backend = Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)
    command = backend.server_command("/models/nemotron")
    assert command[:5] == ["vllm", "serve", "/models/nemotron", "--served-model-name", backend.config.model_id]
    joined = " ".join(command)
    for flag in (
        "--dtype bfloat16",
        "--gpu-memory-utilization 0.85",
        "--max-num-seqs 32",
        "--max-model-len 65536",
        '--speculative-config {"method":"mtp","num_speculative_tokens":8}',
        "--reasoning-parser nemotron_v3",
    ):
        assert flag in joined
    assert backend.server_environment()["VLLM_PLUGINS"] == "nemo_speechlm"


def test_nemotron_transcribe_sends_the_plain_prompt_and_guards_loops(tmp_path: Path, monkeypatch):
    backend = Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)
    sent: dict = {}

    def post(request):
        sent.update(request)
        return {"choices": [{"message": {"content": "<spk:0> hola " + "sí " * 25}, "finish_reason": "stop"}]}

    monkeypatch.setattr(backend, "_post", post)
    result = backend.transcribe(_audio(tmp_path / "a.wav"), language="es")

    prompt, audio = sent["messages"][0]["content"]
    assert prompt["text"].startswith("Audio transcription. Language: Spanish. Wording: verbatim")
    assert audio["audio_url"]["url"].startswith("data:audio/wav;base64,")
    assert (sent["temperature"], sent["top_p"], sent["seed"], sent["max_tokens"]) == (0, 1.0, 0, 16384)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "mm_processor_kwargs" not in sent
    assert result.text == "hola sí"
    assert result.segments[0].start_s == 0.0 and result.segments[0].end_s == pytest.approx(0.5)


def test_nemotron_transcribe_keeps_guarded_partial_text_at_the_token_limit(monkeypatch):
    backend = Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)
    body = {"choices": [{"message": {"content": "ok " + "la" * 40}, "finish_reason": "length"}]}
    result = backend.to_transcript(body, language="fr", duration=2.0)
    assert result.text == "ok la"
    assert result.metadata["generation_limit_hit"] is True

    strict = replace(backend.config, options={**backend.config.options, "score_partial_on_limit": False})
    with pytest.raises(ValueError, match="finish_reason=length"):
        Nemotron35TranscribeBackend(strict).to_transcript(body, language="fr", duration=2.0)


def test_nemotron_transcribe_rejects_languages_outside_the_card(tmp_path: Path):
    backend = Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)
    with pytest.raises(ValueError, match="21 languages"):
        backend.transcribe(_audio(tmp_path / "a.wav"), language="nl")


def test_nemotron_transcribe_preflight_accepts_a_running_server(monkeypatch):
    monkeypatch.setenv("DAI_ASR_I18N_NEMOTRON35_SERVER_URL", "http://127.0.0.1:9000/")
    backend = Nemotron35TranscribeBackend(load_run_config("nemotron-3.5-transcribe-30b-a4b").model)
    assert backend.preflight()["ok"] is True
    assert backend._endpoint() == "http://127.0.0.1:9000"


def test_loop_guardrail_matches_the_model_card():
    assert cleanup_generation_loops("a" * 21) == "a"
    assert cleanup_generation_loops("a" * 20) == "a"
    assert cleanup_generation_loops("a" * 19) == "a" * 19
    assert cleanup_generation_loops("ab " * 20) == "ab "
    assert scored_text("<spk:1> uno <ev:laugh> dos", guardrail=True) == "uno dos"


def test_loop_guardrail_order_follows_the_leaderboard():
    looping = "so <spk:1> yes " * 25
    # A complete output: tags first (the run's own cleaning), then the guardrail (added to every output later).
    assert scored_text(looping, guardrail=True) == "so yes so yes"
    # A partial kept at the token limit: the guardrail on the raw output, then tags.
    assert scored_text(looping, guardrail=True, limit_hit=True) == "so yes"


def test_nemotron35_transcribe_catalog_entry_is_valid():
    resource = resources.files("dai_asr_i18n.model_configs").joinpath("nemotron35_transcribe.toml")
    model = _parse_model(_load_toml(resource), filename="nemotron35_transcribe.toml")
    assert model.model_revision == load_run_config("nemotron-3.5-transcribe-30b-a4b").model.revision
    assert model.channels == ("ch1", "ch2", "mono")
    assert (model.task, model.diarizes) == ("asr_diarization", True)
    assert (
        model.parameters["mono_mode"]
        == load_run_config("nemotron-3.5-transcribe-30b-a4b-live").model.options["mono_mode"]
    )
    assert len(model.languages) == 21


LIVE = "nemotron-3.5-transcribe-30b-a4b-live"
TIMELINE = [{"speaker": 0, "start": 0.0, "end": 0.2}, {"speaker": 1, "start": 0.25, "end": 0.5}]


def _speaker_reply(content: str, alignment: dict | None, finish_reason: str = "stop") -> dict:
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}], "usage": {"x": 1}}
    return body if alignment is None else {**body, "ctc_timestamps": alignment}


def test_live_profile_composes_plain_channels_with_the_speaker_prompt_on_mono():
    config = load_run_config(LIVE)
    plain = load_run_config("nemotron-3.5-transcribe-30b-a4b")
    assert config.channels == ("ch1", "ch2", "mono")
    assert config.model.diarizes is True
    assert (config.model.options["mode"], config.model.options["mono_mode"]) == ("plain", "speakers_nvidia")
    shared = {k: v for k, v in config.model.options.items() if k != "mono_mode"}
    assert shared == plain.model.options
    backend = Nemotron35TranscribeBackend(config.model)
    assert backend.server_command("/m") == Nemotron35TranscribeBackend(plain.model).server_command("/m")
    assert "--trust-request-mm-kwargs" in backend.server_command("/m")
    with pytest.raises(ValueError, match="mono_mode must be one of"):
        Nemotron35TranscribeBackend(replace(config.model, options={**config.model.options, "mono_mode": "x"}))


def test_live_mono_sends_nvidia_prompt_with_ctc_timestamps_and_channels_send_plain(tmp_path: Path, monkeypatch):
    backend = Nemotron35TranscribeBackend(load_run_config(LIVE).model)
    sent: list[dict] = []

    def post(request):
        sent.append(request)
        if "mm_processor_kwargs" in request:
            return _speaker_reply("<spk:0> hola <spk:1> sí", {"words": [], "diarization": TIMELINE})
        return {"choices": [{"message": {"content": "hola"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(backend, "_post", post)
    audio = _audio(tmp_path / "a.wav")
    channel = backend.transcribe_channel(audio, language="es", channel="ch1")
    mono = backend.transcribe_channel(audio, language="es", channel="mono")

    assert "mm_processor_kwargs" not in sent[0]
    assert sent[0]["messages"][0]["content"][0]["text"].startswith("Audio transcription. Language: Spanish.")
    assert channel.text == "hola" and channel.segments[0].speaker is None
    request = sent[1]
    assert request["mm_processor_kwargs"] == {"capture_ctc_timestamps": True}
    assert request["messages"][0]["content"][0]["text"] == (
        "Transcribe verbatim, including fillers. Write numbers as spoken, without punctuation or capitalization. "
        "Start every speaker turn with <spk:0>, <spk:1>, etc. Keep one stable tag per speaker. "
        "Output only the speaker-tagged transcript."
    )
    assert (request["temperature"], request["seed"], request["max_tokens"]) == (0, 0, 16384)
    assert (request["skip_special_tokens"], request["chat_template_kwargs"]) == (False, {"enable_thinking": False})
    assert [(s.speaker, s.text, s.start_s) for s in mono.segments] == [("0", "hola", 0.0), ("1", "sí", 0.0)]
    assert mono.segments[0].end_s == pytest.approx(0.5)
    assert mono.metadata["ctc_timestamps"]["diarization"] == TIMELINE
    assert mono.metadata["alignment_failed"] is False


def test_live_mono_turns_come_from_the_guarded_tagged_transcript():
    backend = Nemotron35TranscribeBackend(load_run_config(LIVE).model)
    words = {"words": [{"word": "a", "start": 0.0, "end": 0.1, "speaker": 0}], "diarization": TIMELINE}
    content = "intro <spk:1> yes <ev:laugh> " + "no " * 25 + "<spk:0> <sty:whisper> ok"
    result = backend.to_transcript(_speaker_reply(content, words), language="en", duration=3.0, mode="speakers_nvidia")
    assert [(s.speaker, s.text) for s in result.segments] == [("0", "intro"), ("1", "yes no"), ("0", "ok")]
    assert result.text == "intro yes no ok"
    assert result.metadata["raw_text"] == content
    assert tagged_turns("<spk:2> <spk:1> uno") == [("1", "uno")]


def test_live_mono_keeps_transcript_and_timeline_when_word_alignment_fails():
    backend = Nemotron35TranscribeBackend(load_run_config(LIVE).model)
    failed = {"error": "token outside the CTC vocabulary", "diarization": TIMELINE}
    result = backend.to_transcript(
        _speaker_reply("<spk:0> 你好", failed), language="zh", duration=1.0, mode="speakers_nvidia"
    )
    assert [(s.speaker, s.text) for s in result.segments] == [("0", "你好")]
    assert result.metadata["alignment_failed"] is True
    assert result.metadata["alignment_error"] == "token outside the CTC vocabulary"
    for alignment in (None, {"error": "aligner failed"}, {"error": "x", "diarization": [{"start": 0, "end": 1}]}):
        with pytest.raises(ValueError, match="alignment failed"):
            backend.to_transcript(
                _speaker_reply("<spk:0> hi", alignment), language="en", duration=1.0, mode="speakers_nvidia"
            )


def test_live_mono_fails_at_the_token_limit():
    backend = Nemotron35TranscribeBackend(load_run_config(LIVE).model)
    body = _speaker_reply("<spk:0> hi", {"words": [], "diarization": TIMELINE}, finish_reason="length")
    with pytest.raises(ValueError, match="finish_reason=length"):
        backend.to_transcript(body, language="en", duration=1.0, mode="speakers_nvidia")
    # The separated channels keep their guarded partial text, as the plain profile does.
    assert backend.to_transcript(body, language="en", duration=1.0).text == "hi"
