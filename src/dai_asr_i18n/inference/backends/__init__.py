"""Built-in local and hosted inference backends."""

from dai_asr_i18n.inference.backends.assemblyai import AssemblyAIBackend
from dai_asr_i18n.inference.backends.aws_transcribe import AwsTranscribeBackend
from dai_asr_i18n.inference.backends.azure_speech import AzureLlmSpeechBackend
from dai_asr_i18n.inference.backends.cohere import CohereTranscribeBackend
from dai_asr_i18n.inference.backends.deepgram import DeepgramBackend
from dai_asr_i18n.inference.backends.elevenlabs import ElevenLabsBackend
from dai_asr_i18n.inference.backends.faster_whisper import FasterWhisperBackend
from dai_asr_i18n.inference.backends.gemini import GeminiTranscribeBackend
from dai_asr_i18n.inference.backends.granite import GraniteSpeechBackend
from dai_asr_i18n.inference.backends.inkling import InklingOpenRouterBackend
from dai_asr_i18n.inference.backends.mai import MaiTranscribeBackend
from dai_asr_i18n.inference.backends.mai_25 import Mai25TranscribeBackend
from dai_asr_i18n.inference.backends.meta import MetaMuseBackend
from dai_asr_i18n.inference.backends.mistral import MistralVoxtralBackend
from dai_asr_i18n.inference.backends.nemo_asr import NemotronStreamingAsrBackend, ParakeetTdtBackend
from dai_asr_i18n.inference.backends.nemotron_transcribe import Nemotron35TranscribeBackend
from dai_asr_i18n.inference.backends.nova_sonic import NovaSonicBackend
from dai_asr_i18n.inference.backends.openai import OpenAITranscriptionBackend
from dai_asr_i18n.inference.backends.pyannote import PyannoteApiBackend
from dai_asr_i18n.inference.backends.qwen import Qwen3AsrBackend
from dai_asr_i18n.inference.backends.reson8 import Reson8Backend
from dai_asr_i18n.inference.backends.sov import SovTranscribeBackend
from dai_asr_i18n.inference.backends.xai import XaiGrokBackend

__all__ = [
    "AssemblyAIBackend",
    "AwsTranscribeBackend",
    "AzureLlmSpeechBackend",
    "CohereTranscribeBackend",
    "DeepgramBackend",
    "ElevenLabsBackend",
    "FasterWhisperBackend",
    "GeminiTranscribeBackend",
    "GraniteSpeechBackend",
    "InklingOpenRouterBackend",
    "Mai25TranscribeBackend",
    "MaiTranscribeBackend",
    "MetaMuseBackend",
    "MistralVoxtralBackend",
    "Nemotron35TranscribeBackend",
    "NemotronStreamingAsrBackend",
    "NovaSonicBackend",
    "OpenAITranscriptionBackend",
    "ParakeetTdtBackend",
    "PyannoteApiBackend",
    "Qwen3AsrBackend",
    "Reson8Backend",
    "SovTranscribeBackend",
    "XaiGrokBackend",
]
