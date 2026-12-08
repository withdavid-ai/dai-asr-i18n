"""Optional Modal dispatcher for the canonical DAI-ASR-I18N inference runner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from pathlib import Path

import modal

APP_NAME = "dai-asr-i18n-inference"
SECRET_NAMES = tuple(
    dict.fromkeys(
        value.strip()
        for value in os.environ.get("DAI_ASR_I18N_MODAL_SECRETS", "dai-asr-i18n-inference").split(",")
        if value.strip()
    )
)
VOLUME_NAME = os.environ.get("DAI_ASR_I18N_MODAL_VOLUME", "dai-asr-i18n-runs")
MOUNT = "/dai-asr-i18n"
DATASET_CACHE_VERSION = "hf-release-word-alignments-v1"


def _source_sha256() -> str:
    repository = Path(__file__).resolve().parents[1]
    root = repository / "src" / "dai_asr_i18n"
    digest = hashlib.sha256()
    package_files = (
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file() and (candidate.suffix in {".py", ".toml"} or candidate.name == "py.typed")
    )
    for path in sorted([Path(__file__).resolve(), *package_files]):
        digest.update(path.relative_to(repository).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _package_version() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    return str(tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"])


# The repository is only on the machine that launches the run; containers read the values the image sets.
SOURCE_ENV = (
    {"DAI_ASR_I18N_PACKAGE_VERSION": _package_version(), "DAI_ASR_I18N_SOURCE_SHA256": _source_sha256()}
    if modal.is_local()
    else {key: os.environ.get(key, "") for key in ("DAI_ASR_I18N_PACKAGE_VERSION", "DAI_ASR_I18N_SOURCE_SHA256")}
)
HOSTED_BACKENDS = frozenset(
    {
        "assemblyai",
        "aws-transcribe",
        "azure-llm-speech",
        "deepgram",
        "elevenlabs",
        "gemini-transcribe",
        "inkling-openrouter",
        "mai-transcribe",
        "mai-transcribe-2.5",
        "mistral-voxtral",
        "nova-sonic",
        "openai-transcription",
        "reson8",
        "xai-grok",
    }
)
# Hosted backends that also serve diarization-only configs; only their transcribing configs run here.
HOSTED_TRANSCRIPTION_BACKENDS = frozenset({"pyannote-api"})

app = modal.App(APP_NAME)
secrets = [modal.Secret.from_name(name) for name in SECRET_NAMES]
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

base_dependencies = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("ffmpeg", "libsndfile1")
    .uv_sync(extras=["audio", "aws", "hosted", "speaker"], frozen=True)
    .env(
        {
            "DAI_ASR_I18N_MODAL_SECRETS": ",".join(SECRET_NAMES),
            **SOURCE_ENV,
        }
    )
)
base_image = base_dependencies.add_local_dir("src/dai_asr_i18n", remote_path="/root/dai_asr_i18n")
whisper_image = base_dependencies.uv_pip_install(
    "av==18.1.0",
    "ctranslate2==4.8.2",
    "faster-whisper==1.2.1",
    "tokenizers==0.23.2",
).add_local_dir("src/dai_asr_i18n", remote_path="/root/dai_asr_i18n")


# Open-weight GPU stacks. Each builds a large image, so a deploy builds at most one:
#   DAI_ASR_I18N_MODAL_STACK=<stack> modal run deploy/modal_run.py --config <profile> ...
# Pins (checkpoint revisions, runtimes, GPU types) are the ones the published leaderboard runs used.
STACK = os.environ.get("DAI_ASR_I18N_MODAL_STACK", "")
# The package's own pure-Python dependencies; each stack pins numpy, soundfile and huggingface_hub itself.
PACKAGE_DEPS = (
    "indic-nlp-library==0.92",
    "jiwer==4.0.0",
    "more-itertools==11.1.0",
    "opencc==1.4.2",
    "pyarrow>=18,<24",
    "pythainlp==5.3.4",
    "rapidfuzz==3.14.6",
    "regex==2026.6.28",
    "tqdm==4.70.1",
    "whisper-normalizer==0.1.12",
)
VLLM_023 = (
    "vllm==0.23.0",
    "torch==2.11.0",
    "torchaudio==2.11.0",
    "transformers==5.19.0",
    "huggingface_hub==1.31.0",
    "soundfile==0.13.1",
    "scipy==1.18.0",
    "numpy==2.3.5",
    "librosa==0.11.0",
)
PARAKEET = ("nvidia/parakeet-tdt-0.6b-v3", "541d1f99c6b0c3cd0b11a95167540bb8edefd82b")
NEMOTRON_ASR = ("nvidia/nemotron-3.5-asr-streaming-0.6b", "ea30d66debe3740a08b573244286791d423d6b3e")
NEMOTRON35 = ("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", "c17667641642c4265ff2b7037dd101b7d4567634")
NEMOTRON35_SPEECH_COMMIT = "e5d79d5a49cbec49d79440b0070aac0c32a8dbb8"
COHERE = ("CohereLabs/cohere-transcribe-03-2026", "d552dadc2922ba6f6c1f994f8db904d52dcaf942")
GRANITE = ("ibm-granite/granite-speech-5.0-2b", "981601698173ac1a71fe6838b127d8e54f8cf682")
SOV = ("salesforce-sovereign-intelligence/SOV-Transcribe-1", "505d8fae243924c0d8acdc622f7f0abab344eba3")
NEMO_VENV = "/opt/nemo-speech/.venv"
# Qwen3-ASR: the leaderboard's runtime qwen-vllm-whole-v1 (src/dai_asr_i18n/inference/backends/_qwen_runtime.py).
QWEN = ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")
QWEN_IMAGE = "qwenllm/qwen3-asr@sha256:fb75b775f089e06e5a1aaebffd421e37505cc630d50c86d889d95ffa45a7e16a"
# Meta Muse speaker stitching (wespeaker-window-v1): the WeSpeaker checkpoint (filename, sha256) and the embedding
# runtime of the leaderboard runs' worker (internal modal/muse_speaker_embeddings.py), on the same CUDA base and GPU.
MUSE_SPEAKER_MODEL = (
    "voxblink2_samresnet100_ft.onnx",
    "c745571610ae105494a122e0597e5806e3f2e5de5a77e9ba91c915572e41861a",
)
MUSE_SPEAKER_INDEX = "https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree"
MUSE_STITCH_RUNTIME = ("torch==2.8.0", "torchaudio==2.8.0", "onnxruntime-gpu==1.22.0", "numpy==2.2.6", "scipy==1.16.1")
# stack -> (backend, GPU, memory MiB)
GPU_STACKS = {
    "parakeet": ("nemo-parakeet-tdt", "A100-80GB", 32768),
    "nemotron-asr": ("nemo-nemotron-asr", "A100", 32768),
    "nemotron35-transcribe": ("nemotron35-transcribe-vllm", "H100", 131072),
    "cohere": ("cohere-transcribe-vllm", "L4", 32768),
    "granite": ("granite-speech-vllm", "L4", 32768),
    "sov": ("sov-transcribe-vllm", "H100!", 65536),
    "qwen": ("qwen3-asr", "A100-80GB", 49152),
    "muse-stitch": ("meta-muse", "L4", 16384),
}
if STACK and STACK not in GPU_STACKS:
    raise ValueError(f"DAI_ASR_I18N_MODAL_STACK must be one of {', '.join(sorted(GPU_STACKS))}")


def _download_file(model: tuple[str, str], filename: str, target: str) -> None:
    import shutil

    from huggingface_hub import hf_hub_download

    Path(target).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(model[0], filename, revision=model[1]), target)


def _download_snapshot(model: tuple[str, str], target: str, patterns: list[str] | None = None) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(model[0], revision=model[1], local_dir=target, allow_patterns=patterns)


def _download_muse_speaker_model(target: str) -> None:
    """The official WeSpeaker ONNX file, kept only when its bytes match the pinned checksum."""

    import hashlib
    import shutil
    from urllib.request import urlopen

    filename, sha256 = MUSE_SPEAKER_MODEL
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(MUSE_SPEAKER_INDEX, timeout=60) as response:
        listing = json.load(response)
    entry = next(item for item in listing["Data"] if item["Key"] == filename)
    temporary = path.with_suffix(".download")
    with urlopen(entry["Url"], timeout=300) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != sha256:
        temporary.unlink()
        raise ValueError("Official download differs from the frozen WeSpeaker checkpoint")
    temporary.replace(path)


def _nemo_image(*packages: str) -> modal.Image:
    return (
        modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
        .apt_install("ffmpeg", "libsndfile1", "sox", "build-essential", "g++", "cmake", "pkg-config")
        .env({"CC": "gcc", "CXX": "g++", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        .pip_install(*packages, "soundfile==0.14.0", "huggingface-hub==0.36.0")
        # A second layer: NeMo declares jiwer<4 for its training metrics, and scoring needs the package's jiwer 4.
        .pip_install(*PACKAGE_DEPS)
    )


def _vllm_image(cuda: str, *packages: str) -> modal.Image:
    return (
        modal.Image.from_registry(f"nvidia/cuda:{cuda}-devel-ubuntu22.04", add_python="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .uv_pip_install(*packages, *PACKAGE_DEPS)
        .env({"TOKENIZERS_PARALLELISM": "false", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    )


def _stack_image(stack: str) -> tuple[modal.Image, dict[str, str]]:
    """The image for one stack and the environment that points its backend at the baked-in weights."""

    if stack == "parakeet":
        path = "/models/parakeet-tdt-0.6b-v3.nemo"
        image = _nemo_image(
            "nemo_toolkit[asr]==2.5.3", "torch==2.8.0", "torchaudio==2.8.0", "transformers==4.53.3", "numpy==1.26.4"
        ).run_function(
            _download_file, kwargs={"model": PARAKEET, "filename": "parakeet-tdt-0.6b-v3.nemo", "target": path}
        )
        return image, {"DAI_ASR_I18N_PARAKEET_CHECKPOINT": path}
    if stack == "nemotron-asr":
        path = "/models/nemotron-3.5-asr.nemo"
        image = _nemo_image("nemo_toolkit[asr]==3.0.0").run_function(
            _download_file,
            kwargs={"model": NEMOTRON_ASR, "filename": "nemotron-3.5-asr-streaming-0.6b.nemo", "target": path},
        )
        return image, {"DAI_ASR_I18N_NEMOTRON_ASR_CHECKPOINT": path}
    if stack == "nemotron35-transcribe":
        path = "/models/nemotron35-transcribe"
        image = (
            modal.Image.from_registry("nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04", add_python="3.13")
            .apt_install("git", "ffmpeg", "libsndfile1", "build-essential", "ninja-build")
            .pip_install("uv==0.9.7", "soundfile==0.14.0", "huggingface-hub==0.36.0", *PACKAGE_DEPS)
            .env({"UV_PYTHON_PREFERENCE": "only-managed"})
            .run_commands(
                "uv python install 3.13.9",
                "git clone https://github.com/NVIDIA-NeMo/Speech.git /opt/nemo-speech",
                f"cd /opt/nemo-speech && git checkout {NEMOTRON35_SPEECH_COMMIT}",
                "cd /opt/nemo-speech && uv venv --python 3.13.9 .venv",
                f"cd /opt/nemo-speech && UV_PROJECT_ENVIRONMENT={NEMO_VENV} "
                "uv sync --extra asr --extra vllm --locked --no-install-project",
                f"cd /opt/nemo-speech && uv pip install --python {NEMO_VENV}/bin/python --no-deps -e .",
                f"uv pip install --python {NEMO_VENV}/bin/python --no-deps av==19.0.2 opencv-python-headless==5.0.0.93",
            )
            # NeMo's CTC aligner (speaker mode's word timestamps) needs pythainlp for Thai but does not declare it.
            .run_commands(f"uv pip install --python {NEMO_VENV}/bin/python pythainlp==5.3.4")
            .run_function(_download_snapshot, kwargs={"model": NEMOTRON35, "target": path}, timeout=7200)
        )
        return image, {
            "DAI_ASR_I18N_NEMOTRON35_VLLM": f"{NEMO_VENV}/bin/vllm",
            "DAI_ASR_I18N_NEMOTRON35_MODEL_PATH": path,
        }
    if stack == "cohere":
        path = "/models/cohere-transcribe-03-2026"
        # The checkpoint is gated (terms auto-accepted on the Hub): the download needs HF_TOKEN in a Modal secret.
        image = _vllm_image("12.8.1", *VLLM_023, "sentencepiece==0.2.1").run_function(
            _download_snapshot,
            kwargs={
                "model": COHERE,
                "target": path,
                "patterns": ["*.json", "*.py", "*.model", "*.txt", "*.safetensors"],
            },
            secrets=secrets,
        )
        return image, {"DAI_ASR_I18N_COHERE_MODEL_PATH": path}
    if stack == "granite":
        path = "/models/granite-speech-5.0-2b"
        # model.safetensors only: out_llm.safetensors is a separate CTC head that vLLM would try to load.
        image = _vllm_image("12.8.1", *VLLM_023).run_function(
            _download_snapshot,
            kwargs={"model": GRANITE, "target": path, "patterns": ["*.json", "*.jinja", "*.txt", "model.safetensors"]},
        )
        return image, {"DAI_ASR_I18N_GRANITE_MODEL_PATH": path}
    if stack == "muse-stitch":
        # Muse itself is a hosted API; the GPU serves the speaker-embedding model that links mono windows.
        path = f"/models/{MUSE_SPEAKER_MODEL[0]}"
        image = (
            modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
            .apt_install("ffmpeg", "libsndfile1")
            .pip_install(
                *MUSE_STITCH_RUNTIME,
                "soundfile==0.14.0",
                "soxr==1.1.0",
                "librosa==0.11.0",
                "httpx==0.28.1",
                "huggingface-hub==1.33.0",
                *PACKAGE_DEPS,
            )
            .run_function(_download_muse_speaker_model, kwargs={"target": path})
        )
        return image, {"DAI_ASR_I18N_MUSE_SPEAKER_MODEL": path}
    if stack == "qwen":
        path = "/models/qwen3-asr-1.7b"
        image = (
            # The author's vLLM image, as the leaderboard ran it. The package's own dependencies go in constrained to
            # the image's versions, so torch, vLLM, qwen-asr and transformers stay as pinned (the backend checks).
            modal.Image.from_registry(QWEN_IMAGE)
            .run_commands(
                "python -m pip list --format=freeze > /tmp/qwen-runtime-constraints.txt",
                "python -m pip install -c /tmp/qwen-runtime-constraints.txt "
                + " ".join(f"'{package}'" for package in PACKAGE_DEPS),
            )
            .run_function(_download_snapshot, kwargs={"model": QWEN, "target": path})
        )
        # PYTHONPATH: vLLM's worker imports the runtime checks (QwenWorkerExtension) from the package.
        return image, {"DAI_ASR_I18N_QWEN_MODEL_PATH": path, "PYTHONPATH": "/root"}
    path = "/models/sov-transcribe-1"
    image = _vllm_image(
        "13.0.3",
        "vllm==0.32.0",
        "torch==2.13.0",
        "transformers==5.19.0",
        "huggingface_hub==1.31.0",
        "librosa==0.11.0",
        "soundfile==0.13.1",
        "numpy==2.3.5",
    ).run_commands(
        # One pattern per --include.
        f"hf download {SOV[0]} --revision {SOV[1]} --local-dir {path} "
        "--include '*.json' --include '*.jinja' --include '*.safetensors' --include 'vllm_plugin/*'",
        f"test $(ls {path}/*.safetensors | wc -l) -eq 16",
        f"python -m pip install --no-deps {path}/vllm_plugin",
    )
    return image, {"DAI_ASR_I18N_SOV_MODEL_PATH": path}


if STACK:
    _image, _stack_env = _stack_image(STACK)
    stack_image = _image.env(
        {
            "DAI_ASR_I18N_MODAL_SECRETS": ",".join(SECRET_NAMES),
            # Containers import this module again; without the stack, run_stack_shard would not exist there.
            "DAI_ASR_I18N_MODAL_STACK": STACK,
            **_stack_env,
            **SOURCE_ENV,
        }
    ).add_local_dir("src/dai_asr_i18n", remote_path="/root/dai_asr_i18n")


def _safe_name(value: str, field: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError(f"{field} must be a safe portable name")
    return value


def _filter_key(languages: tuple[str, ...], sample_ids: tuple[str, ...]) -> str:
    value = json.dumps(
        {"languages": sorted(languages), "sample_ids": sorted(sample_ids)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def _dataset_root(repo_id: str, revision: str, languages: tuple[str, ...], sample_ids: tuple[str, ...]) -> Path:
    repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "--", repo_id).strip("-.")
    return Path(MOUNT) / "datasets" / repo_slug / revision / DATASET_CACHE_VERSION / _filter_key(languages, sample_ids)


@app.function(
    image=base_image,
    secrets=secrets,
    volumes={MOUNT: volume},
    timeout=24 * 60 * 60,
    max_containers=1,
)
def prepare_dataset(
    repo_id: str,
    revision: str,
    languages: tuple[str, ...],
    sample_ids: tuple[str, ...],
) -> str:
    """Materialize one immutable HF selection once before fan-out."""

    from dai_asr_i18n.datasets import pull_huggingface_dataset

    destination = _dataset_root(repo_id, revision, languages, sample_ids)
    complete_destination = _dataset_root(repo_id, revision, (), ())
    for existing in (destination, complete_destination):
        if (existing / "selection.jsonl").is_file() and (existing / "dataset-receipt.json").is_file():
            return str(existing)
    pull_huggingface_dataset(
        repo_id=repo_id,
        revision=revision,
        output=destination,
        languages=languages,
        clip_ids=sample_ids,
        authenticated=True,
        dataset_format="release",
        workers=4,
    )
    volume.commit()
    return str(destination)


@app.function(image=base_image, volumes={MOUNT: volume}, timeout=24 * 60 * 60, max_containers=3)
def wait_for_complete_dataset(repo_id: str, revision: str) -> str:
    """Wait for a separately launched full-dataset preparation to commit."""

    import time

    destination = _dataset_root(repo_id, revision, (), ())
    while True:
        volume.reload()
        if (destination / "selection.jsonl").is_file() and (destination / "dataset-receipt.json").is_file():
            return str(destination)
        time.sleep(30)


def _run_shard(
    dataset_root: str,
    config_name: str,
    run_name: str,
    languages: tuple[str, ...],
    sample_ids: tuple[str, ...],
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    from dai_asr_i18n.inference import load_run_config, run_inference

    output = Path(MOUNT) / "runs" / _safe_name(run_name, "run_name") / "shards" / f"{shard_index:05d}"
    report = run_inference(
        dataset_root,
        load_run_config(config_name),
        output,
        languages=languages,
        sample_ids=sample_ids,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    volume.commit()
    return report.to_dict()


@app.function(
    image=base_image,
    secrets=secrets,
    volumes={MOUNT: volume},
    timeout=24 * 60 * 60,
    max_containers=100,
)
def run_hosted_shard(
    dataset_root: str,
    config_name: str,
    run_name: str,
    languages: tuple[str, ...],
    sample_ids: tuple[str, ...],
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    return _run_shard(dataset_root, config_name, run_name, languages, sample_ids, shard_index, shard_count)


@app.function(
    image=whisper_image,
    gpu="A10G",
    secrets=secrets,
    volumes={MOUNT: volume},
    timeout=24 * 60 * 60,
    max_containers=32,
)
def run_gpu_shard(
    dataset_root: str,
    config_name: str,
    run_name: str,
    languages: tuple[str, ...],
    sample_ids: tuple[str, ...],
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    return _run_shard(dataset_root, config_name, run_name, languages, sample_ids, shard_index, shard_count)


if STACK:
    _stack_backend, _stack_gpu, _stack_memory = GPU_STACKS[STACK]

    @app.function(
        image=stack_image,
        gpu=_stack_gpu,
        memory=_stack_memory,
        secrets=secrets,
        volumes={MOUNT: volume},
        timeout=24 * 60 * 60,
        max_containers=32,
    )
    def run_stack_shard(
        dataset_root: str,
        config_name: str,
        run_name: str,
        languages: tuple[str, ...],
        sample_ids: tuple[str, ...],
        shard_index: int,
        shard_count: int,
    ) -> dict[str, object]:
        return _run_shard(dataset_root, config_name, run_name, languages, sample_ids, shard_index, shard_count)


@app.function(image=base_image, volumes={MOUNT: volume}, timeout=60 * 60)
def finalize_run(run_name: str, shard_count: int) -> str:
    from dai_asr_i18n.inference import merge_run_shards

    root = Path(MOUNT) / "runs" / _safe_name(run_name, "run_name")
    shards = [root / "shards" / f"{index:05d}" for index in range(shard_count)]
    destination = root / "combined"
    destination = merge_run_shards(shards, destination, replace=True)
    volume.commit()
    return str(destination)


@app.local_entrypoint()
def main(
    repo_id: str,
    revision: str,
    config: str,
    run_name: str = "",
    languages: str = "",
    sample_ids: str = "",
    shards: int = 8,
    prepare_all: bool = False,
    prepare_only: bool = False,
    wait_for_complete: bool = False,
) -> None:
    """Prepare, fan out, and consolidate a pinned public benchmark run."""

    from dai_asr_i18n.inference import load_run_config

    if shards < 1:
        raise ValueError("shards must be positive")
    selected_languages = tuple(value.strip() for value in languages.split(",") if value.strip())
    selected_samples = tuple(value.strip() for value in sample_ids.split(",") if value.strip())
    selected_config = load_run_config(config)
    if not selected_config.source.startswith("builtin:"):
        raise ValueError("Modal runs require a packaged built-in config name")
    if not run_name:
        run_name = f"{selected_config.name}-{revision[:12]}"
    run_name = _safe_name(run_name, "run_name")
    if wait_for_complete:
        dataset_root = wait_for_complete_dataset.remote(repo_id, revision)
    else:
        dataset_root = prepare_dataset.remote(
            repo_id,
            revision,
            () if prepare_all else selected_languages,
            () if prepare_all else selected_samples,
        )
    if prepare_only:
        print(json.dumps({"dataset_root": dataset_root, "prepared_all": prepare_all}, indent=2))
        return
    backend = selected_config.model.backend
    if backend == "faster-whisper":
        function = run_gpu_shard
    elif backend in {stack_backend for stack_backend, _gpu, _memory in GPU_STACKS.values()}:
        stack = next(name for name, (stack_backend, _gpu, _memory) in GPU_STACKS.items() if stack_backend == backend)
        if STACK != stack:
            raise ValueError(f"{backend} runs require DAI_ASR_I18N_MODAL_STACK={stack}")
        function = run_stack_shard
    elif backend in HOSTED_BACKENDS or (backend in HOSTED_TRANSCRIPTION_BACKENDS and selected_config.model.transcribes):
        function = run_hosted_shard
    else:
        raise ValueError(
            f"unsupported general Modal backend {backend!r}; "
            "speaker-diarization configs use deploy/modal_diarization.py"
        )
    calls = [
        function.spawn(
            dataset_root,
            config,
            run_name,
            selected_languages,
            selected_samples,
            shard_index,
            shards,
        )
        for shard_index in range(shards)
    ]
    reports = modal.FunctionCall.gather(*calls)
    combined = finalize_run.remote(run_name, shards)
    print(json.dumps({"run_name": run_name, "combined_output": combined, "shards": reports}, indent=2))
