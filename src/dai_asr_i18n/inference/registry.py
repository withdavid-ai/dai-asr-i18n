"""Which backend class serves each `model.backend` name in a run config.

The backends that ship with this package are listed in `BUILT_IN_BACKENDS`. Another installed
package adds its own through the `dai_asr_i18n.backends` entry-point group: the entry point's
name is the backend name a run config uses, and its value is the backend class, which is called
with the run's `ModelConfig`. For example, in that package's `pyproject.toml`:

    [project.entry-points."dai_asr_i18n.backends"]
    my-model = "my_package.backend:MyModelBackend"

A name can be served by one backend only: a package that reuses a built-in name, or two packages
that register the same name, make the lookup fail instead of picking one.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable

from dai_asr_i18n.inference.backends import (
    AssemblyAIBackend,
    AwsTranscribeBackend,
    AzureLlmSpeechBackend,
    CohereTranscribeBackend,
    DeepgramBackend,
    ElevenLabsBackend,
    FasterWhisperBackend,
    GeminiTranscribeBackend,
    GraniteSpeechBackend,
    InklingOpenRouterBackend,
    Mai25TranscribeBackend,
    MaiTranscribeBackend,
    MetaMuseBackend,
    MistralVoxtralBackend,
    Nemotron35TranscribeBackend,
    NemotronStreamingAsrBackend,
    NovaSonicBackend,
    OpenAITranscriptionBackend,
    ParakeetTdtBackend,
    PyannoteApiBackend,
    Qwen3AsrBackend,
    Reson8Backend,
    SovTranscribeBackend,
    XaiGrokBackend,
)
from dai_asr_i18n.inference.base import InferenceBackend
from dai_asr_i18n.inference.config import ModelConfig, RunConfig

ENTRY_POINT_GROUP = "dai_asr_i18n.backends"
PACKAGE_NAME = "dai_asr_i18n"

BackendFactory = Callable[[ModelConfig], InferenceBackend]

BUILT_IN_BACKENDS: dict[str, BackendFactory] = {
    "assemblyai": AssemblyAIBackend,
    "aws-transcribe": AwsTranscribeBackend,
    "azure-llm-speech": AzureLlmSpeechBackend,
    "cohere-transcribe-vllm": CohereTranscribeBackend,
    "deepgram": DeepgramBackend,
    "elevenlabs": ElevenLabsBackend,
    "faster-whisper": FasterWhisperBackend,
    "gemini-transcribe": GeminiTranscribeBackend,
    "granite-speech-vllm": GraniteSpeechBackend,
    "inkling-openrouter": InklingOpenRouterBackend,
    "mai-transcribe": MaiTranscribeBackend,
    "mai-transcribe-2.5": Mai25TranscribeBackend,
    "meta-muse": MetaMuseBackend,
    "mistral-voxtral": MistralVoxtralBackend,
    "nemo-nemotron-asr": NemotronStreamingAsrBackend,
    "nemo-parakeet-tdt": ParakeetTdtBackend,
    "nemotron35-transcribe-vllm": Nemotron35TranscribeBackend,
    "nova-sonic": NovaSonicBackend,
    "openai-transcription": OpenAITranscriptionBackend,
    "pyannote-api": PyannoteApiBackend,
    "qwen3-asr": Qwen3AsrBackend,
    "reson8": Reson8Backend,
    "sov-transcribe-vllm": SovTranscribeBackend,
    "xai-grok": XaiGrokBackend,
}


def _registered() -> dict[str, list[importlib.metadata.EntryPoint]]:
    found: dict[str, list[importlib.metadata.EntryPoint]] = {}
    for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        found.setdefault(entry_point.name, []).append(entry_point)
    return found


def _describe(entry_point: importlib.metadata.EntryPoint) -> str:
    distribution = entry_point.dist.name if entry_point.dist is not None else "an unknown package"
    return f"{entry_point.value} from {distribution}"


def backend_names() -> tuple[str, ...]:
    """Every backend name a run config can use: the built-in ones and the registered ones."""

    return tuple(sorted(set(BUILT_IN_BACKENDS) | set(_registered())))


def backend_factory(name: str) -> BackendFactory:
    """The class that serves `name`. Only the matching entry point is imported."""

    registered = _registered().get(name, [])
    if name in BUILT_IN_BACKENDS:
        if registered:
            raise ValueError(
                f"inference backend {name!r} is built in and also registered by "
                + ", ".join(_describe(entry_point) for entry_point in registered)
            )
        return BUILT_IN_BACKENDS[name]
    if len(registered) > 1:
        raise ValueError(
            f"inference backend {name!r} is registered more than once: "
            + ", ".join(_describe(entry_point) for entry_point in registered)
        )
    if not registered:
        raise ValueError(f"unsupported inference backend {name!r}")
    factory = registered[0].load()
    if not callable(factory):
        raise TypeError(f"entry point {_describe(registered[0])} for backend {name!r} is not callable")
    return factory


def backend_for(config: RunConfig) -> InferenceBackend:
    """Construct the backend a run config names."""

    backend = backend_factory(config.model.backend)(config.model)
    if not isinstance(backend, InferenceBackend):
        raise TypeError(f"backend {config.model.backend!r} did not return an InferenceBackend")
    return backend


def backend_package(backend: InferenceBackend) -> dict[str, str | None] | None:
    """The installed package whose code serves `backend`, when that code is outside this package.

    Returns None for this package's own backends, so their request identities stay as they are.
    For any other backend it returns the top-level module and, when an installed distribution
    provides that module, its name and version. A request identity that includes it changes when
    that package's version does.
    """

    module = type(backend).__module__.split(".", 1)[0]
    if module == PACKAGE_NAME:
        return None
    distributions = importlib.metadata.packages_distributions().get(module, [])
    name = distributions[0] if len(distributions) == 1 else None
    version = importlib.metadata.version(name) if name is not None else None
    return {"module": module, "name": name, "version": version}
