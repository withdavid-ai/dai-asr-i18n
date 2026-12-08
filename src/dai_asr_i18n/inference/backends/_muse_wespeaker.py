"""The WeSpeaker speaker-embedding model behind Muse's ``wespeaker-window-v1`` stitching.

Needs torch 2.8.0, torchaudio 2.8.0 and onnxruntime-gpu 1.22.0 on a CUDA GPU, as in the leaderboard runs
(internal ``modal/muse_speaker_embeddings.py``: L4, CUDA 12.4 cuDNN runtime image). The Modal stack
``muse-stitch`` in ``deploy/modal_run.py`` builds that image and bakes in the checksum-verified checkpoint.
Import this module only when stitching runs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

from dai_asr_i18n.inference.backends._muse_stitch import (
    MODEL_FILENAME,
    MODEL_NAME,
    MODEL_SHA256,
    MODEL_SOURCE_URL,
)

EXECUTION_PROVIDER = "CUDAExecutionProvider"


class WeSpeakerEmbedder:
    """One ONNX session on the GPU; call it with one excerpt to get its embedding."""

    def __init__(self, checkpoint: Path) -> None:
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("WeSpeaker checkpoint checksum mismatch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(checkpoint), sess_options=options, providers=[EXECUTION_PROVIDER])
        if self.session.get_providers()[0] != EXECUTION_PROVIDER:
            raise RuntimeError("CUDA execution provider required")
        self.manifest = {
            "filename": MODEL_FILENAME,
            "sha256": MODEL_SHA256,
            "model": MODEL_NAME,
            "source_url": MODEL_SOURCE_URL,
        }
        self.runtime = {
            "torch": str(torch.__version__),
            "torchaudio": str(torchaudio.__version__),
            "onnxruntime": str(ort.__version__),
            "gpu": torch.cuda.get_device_name(0),
        }

    def __call__(self, samples: np.ndarray, sample_rate: int) -> list[float]:
        audio = torch.from_numpy(np.asarray(samples, dtype=np.float32).copy()).unsqueeze(0)
        if sample_rate != 16000:
            audio = torchaudio.functional.resample(audio, sample_rate, 16000)
        # The official WeSpeaker ONNX frontend: PCM scaling, 80 fbank bins, Hamming window, mean normalization.
        features = kaldi.fbank(
            audio * (1 << 15),
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=16000,
            window_type="hamming",
            use_energy=False,
        )
        features -= features.mean(dim=0)
        vector = self.session.run(["embs"], {"feats": features.unsqueeze(0).numpy()})[0].reshape(-1)
        if not np.isfinite(vector).all():
            raise ValueError("Invalid speaker embedding")
        return vector.astype(float).tolist()


__all__ = ["WeSpeakerEmbedder"]
