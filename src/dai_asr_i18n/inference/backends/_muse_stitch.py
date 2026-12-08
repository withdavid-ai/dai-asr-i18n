"""Cross-window speaker stitching for Meta Muse, protocol ``wespeaker-window-v1``.

Muse caps a request at 600 s, so a longer clip is sent as independent windows and each window names its
speakers on its own: window 1's ``speaker_0`` need not be window 0's. On the mono condition the leaderboard
runs linked those request-local speakers by voice. This module is that linking, ported from the internal
harness (``carrara/asr/speaker_stitching.py`` and ``providers/_muse_stitch.py``; unchanged from 2026-09-30
through every leaderboard Muse run).

The transform only renames speakers. Text, order, timestamps and the per-window responses stay as they
were. Embeddings come from the same mono audio sent to Muse; no reference transcript or speaker channel
is read. The speaker-embedding model runs in ``_muse_wespeaker.py``, imported only when stitching runs.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dai_asr_i18n.inference.base import Transcript
from dai_asr_i18n.inference.windowing import AudioWindow

POLICY = "wespeaker-window-v1"
# WeSpeaker VoxBlink2 SimAM-ResNet100 (fine-tuned on VoxCeleb2), ONNX export, pinned by checksum.
MODEL_FILENAME = "voxblink2_samresnet100_ft.onnx"
MODEL_SHA256 = "c745571610ae105494a122e0597e5806e3f2e5de5a77e9ba91c915572e41861a"
MODEL_NAME = "WeSpeaker VoxBlink2 SimAM-ResNet100 fine-tuned on VoxCeleb2"
MODEL_SOURCE_URL = "https://wenet.org.cn/downloads?models=wespeaker&version=" + MODEL_FILENAME


@dataclass(frozen=True)
class StitchPolicy:
    version: str = "speaker-stitch-v1"
    sample_rate: int = 16000
    edge_trim_s: float = 0.15
    min_excerpt_s: float = 1.5
    max_excerpt_s: float = 6.0
    max_excerpts: int = 8
    min_cosine: float = 0.5
    ambiguity_margin: float = 0.05

    def __post_init__(self) -> None:
        if not -1 <= self.min_cosine <= 1 or not 0 <= self.ambiguity_margin <= 2:
            raise ValueError("invalid cosine policy")
        if not 0 < self.min_excerpt_s <= self.max_excerpt_s or self.max_excerpts < 1:
            raise ValueError("invalid excerpt policy")
        if self.edge_trim_s < 0 or self.sample_rate != 16000:
            raise ValueError("invalid audio policy")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# One stitched turn as the internal hypothesis stored it: speaker label ("None" when Muse gave none),
# start and end in milliseconds on the whole clip, and text.
Turn = tuple[str, float, float, str]


def window_groups(windows: Sequence[tuple[AudioWindow, Transcript]], stitched: Transcript) -> list[list[str]]:
    """Check the stitched turns against the window responses and list each window's speaker labels.

    Labels are ``window{i}:{speaker}``, sorted within a window. Unlabelled turns stay unlabelled and
    belong to no group.
    """

    if not windows:
        return []
    previous = 0.0
    groups: list[list[str]] = []
    expected: list[Turn] = []
    for i, (window, transcript) in enumerate(windows):
        start, end = float(window.start_s), float(window.end_s)
        if window.index != i or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("invalid window index or interval")
        if abs(start - previous) > 1e-4:
            raise ValueError("this policy requires contiguous nonoverlapping windows")
        previous = end
        speakers = set()
        for segment in transcript.segments:
            label = "None" if segment.speaker is None else f"window{i}:{segment.speaker}"
            if segment.speaker is not None:
                speakers.add(label)
            expected.append(
                (
                    label,
                    ((segment.start_s or 0.0) + start) * 1000,
                    ((segment.end_s or 0.0) + start) * 1000,
                    segment.text,
                )
            )
        groups.append(sorted(speakers))
    actual = _turns(stitched)
    if len(actual) != len(expected):
        raise ValueError("provider turns and hypothesis do not match")
    for (speaker, start, end, text), (want_speaker, want_start, want_end, want_text) in zip(
        actual, expected, strict=True
    ):
        if speaker != want_speaker or text != want_text or abs(start - want_start) > 1e-4 or abs(end - want_end) > 1e-4:
            raise ValueError("provider turn provenance mismatch")
    return groups


def _turns(stitched: Transcript) -> list[Turn]:
    labelled = any(segment.speaker is not None for segment in stitched.segments)
    if stitched.segments and not labelled:
        # The internal hypothesis labels a mono response with no speaker at all as channel "1", which
        # the provenance check above rejects. Kept: such a clip fails rather than being linked.
        raise ValueError("provider turn provenance mismatch: no turn carries a speaker label")
    return [
        (
            "None" if segment.speaker is None else str(segment.speaker),
            (segment.start_s or 0.0) * 1000.0,
            (segment.end_s or 0.0) * 1000.0,
            segment.text,
        )
        for segment in stitched.segments
    ]


def _subtract(interval: tuple[float, float], cuts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pieces = [interval]
    for low, high in sorted(cuts):
        remaining = []
        for start, end in pieces:
            if high <= start or low >= end:
                remaining.append((start, end))
            else:
                if low > start:
                    remaining.append((start, low))
                if high < end:
                    remaining.append((high, end))
        pieces = remaining
    return pieces


def extraction_plan(
    turns: list[Turn], groups: list[list[str]], duration_s: float, policy: StitchPolicy
) -> dict[str, list[tuple[float, float]]]:
    """Choose bounded, nonoverlapping excerpts where only one predicted speaker talks."""

    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("invalid audio duration")
    timeline = []
    for speaker, start_ms, end_ms, _text in turns:
        start, end = start_ms / 1000, end_ms / 1000
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("invalid provider timeline")
        timeline.append((speaker, max(0.0, start), min(duration_s, end)))
    result: dict[str, list[tuple[float, float]]] = {}
    for group in groups:
        for label in group:
            occupied = [(a, b) for speaker, a, b in timeline if speaker != label]
            candidates = []
            for speaker, start, end in timeline:
                if speaker != label:
                    continue
                for a, b in _subtract((start, end), occupied):
                    a += policy.edge_trim_s
                    b -= policy.edge_trim_s
                    # A centred excerpt of bounded length, so long turns do not dominate.
                    if b - a >= policy.min_excerpt_s:
                        length = min(b - a, policy.max_excerpt_s)
                        middle = (a + b) / 2
                        candidates.append((middle - length / 2, middle + length / 2))
            selected: list[tuple[float, float]] = []
            for candidate in sorted(candidates, key=lambda p: (-(p[1] - p[0]), p[0])):
                if all(candidate[1] <= a or candidate[0] >= b for a, b in selected):
                    selected.append(candidate)
                if len(selected) == policy.max_excerpts:
                    break
            result[label] = sorted(selected)
    return result


def unit_vector(vector: Any) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("embedding must be a finite vector")
    norm = np.linalg.norm(array)
    if norm <= 1e-12:
        raise ValueError("zero embedding")
    return array / norm


def speaker_centroids(extracted: dict[str, list[dict[str, Any]]]) -> dict[str, list[float]]:
    """Mean of the unit excerpt embeddings, renormalized. A speaker with no excerpt has no centroid."""

    result = {}
    for speaker, entries in extracted.items():
        vectors = [unit_vector(entry["embedding"]) for entry in entries]
        if vectors:
            result[speaker] = unit_vector(np.mean(vectors, axis=0)).tolist()
    return result


def match_speakers(groups: list[list[str]], embeddings: dict[str, Any], policy: StitchPolicy) -> dict[str, Any]:
    """Link each window's speakers to earlier clusters by one-to-one assignment on cosine similarity.

    Speakers of one window never merge. A speaker joins an earlier cluster only when its cosine to that
    cluster's prototype is above ``min_cosine`` and beats every competing option by ``ambiguity_margin``;
    otherwise it starts a new cluster. Clusters are named ``speaker0``, ``speaker1``, ... in order of birth.
    """

    from scipy.optimize import linear_sum_assignment

    labels = [speaker for group in groups for speaker in group]
    if len(labels) != len(set(labels)) or set(embeddings) - set(labels):
        raise ValueError("duplicate or unexpected speaker labels")
    vectors = {key: unit_vector(value) for key, value in embeddings.items()}
    if len({len(value) for value in vectors.values()}) > 1:
        raise ValueError("inconsistent embedding dimensions")
    clusters: dict[str, list[str]] = {}
    mapping: dict[str, str] = {}
    decisions = []
    for window, group in enumerate(groups):
        prior = sorted(clusters)
        prototypes = {
            cluster: unit_vector(np.mean([vectors[s] for s in members if s in vectors], axis=0))
            for cluster, members in clusters.items()
            if any(s in vectors for s in members)
        }
        similarities = np.full((len(group), len(prior)), -2.0)
        for i, speaker in enumerate(group):
            for j, cluster in enumerate(prior):
                if speaker in vectors and cluster in prototypes:
                    similarities[i, j] = float(vectors[speaker] @ prototypes[cluster])
        if group:
            # One dummy column per speaker allows a new cluster without forcing a false merge.
            rewards = np.concatenate([similarities - policy.min_cosine, np.zeros((len(group), len(group)))], axis=1)
            rows, columns = linear_sum_assignment(-rewards)
            assigned = dict(zip(rows.tolist(), columns.tolist(), strict=True))
        else:
            assigned = {}
        additions = []
        for i, speaker in enumerate(group):
            j = assigned[i]
            match = None
            similarity = float(similarities[i, j]) if j < len(prior) else None
            margin = None
            reason = (
                "no_prior_speaker"
                if not prior
                else "no_usable_embedding"
                if speaker not in vectors
                else "below_threshold"
            )
            if j < len(prior) and similarity > policy.min_cosine:
                alternatives = [policy.min_cosine]
                alternatives.extend(similarities[i, k] for k in range(len(prior)) if k != j)
                alternatives.extend(similarities[k, j] for k in range(len(group)) if k != i)
                margin = similarity - max(alternatives)
                if margin >= policy.ambiguity_margin:
                    match = prior[j]
                    reason = "matched"
                else:
                    reason = "ambiguous"
            if match is None:
                match = f"speaker{len(clusters) + len(additions)}"
                additions.append((match, speaker))
            else:
                clusters[match].append(speaker)
            mapping[speaker] = match
            decisions.append(
                {
                    "window": window,
                    "local_speaker": speaker,
                    "global_speaker": match,
                    "reason": reason,
                    "cosine": similarity,
                    "margin": None if margin is None else float(margin),
                    "candidate_cosines": {c: float(similarities[i, k]) for k, c in enumerate(prior)},
                }
            )
        for cluster, speaker in additions:
            clusters[cluster] = [speaker]
    return {"mapping": mapping, "decisions": decisions, "clusters": clusters, "policy": policy.to_dict()}


def remap_transcript(stitched: Transcript, mapping: dict[str, str]) -> Transcript:
    """Rename the labelled turns. Unlabelled turns, words, text, times and metadata are unchanged."""

    emitted = {str(segment.speaker) for segment in stitched.segments if segment.speaker not in (None, "None")}
    if set(mapping) != emitted or any(not isinstance(value, str) or not value for value in mapping.values()):
        raise ValueError("mapping must cover every emitted speaker exactly")
    segments = tuple(
        segment if segment.speaker in (None, "None") else replace(segment, speaker=mapping[str(segment.speaker)])
        for segment in stitched.segments
    )
    return replace(stitched, segments=segments)


# An embedder takes one excerpt (mono float32 samples, sample rate) and returns its speaker embedding. It also
# carries ``manifest`` (the checkpoint) and ``runtime`` (package versions, device) for the record.
Embedder = Callable[[np.ndarray, int], Sequence[float]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def link_speakers(
    windows: Sequence[tuple[AudioWindow, Transcript]],
    stitched: Transcript,
    audio_path: Path,
    embedder: Embedder,
    policy: StitchPolicy | None = None,
) -> Transcript:
    """Apply ``wespeaker-window-v1`` to a windowed mono transcript; one window is returned unchanged."""

    policy = policy or StitchPolicy()
    groups = window_groups(windows, stitched)
    if len(groups) < 2:
        return stitched
    started = time.perf_counter()
    wave, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if wave.shape[1] != 1:
        raise ValueError("Use the exact mono audio supplied to Muse")
    plan = extraction_plan(_turns(stitched), groups, len(wave) / sample_rate, policy)
    extracted: dict[str, list[dict[str, Any]]] = {}
    for speaker, intervals in plan.items():
        extracted[speaker] = []
        for low, high in intervals:
            excerpt = wave[int(low * sample_rate) : int(high * sample_rate), 0].copy()
            vector = np.asarray(embedder(excerpt, sample_rate), dtype=np.float64).reshape(-1)
            if not np.isfinite(vector).all():
                raise ValueError("Invalid speaker embedding")
            extracted[speaker].append({"start_s": low, "end_s": high, "embedding": vector.tolist()})
    centroids = speaker_centroids(extracted)
    decision = match_speakers(groups, centroids, policy)
    linked = remap_transcript(stitched, decision["mapping"])
    evidence = {
        "protocol": POLICY,
        "audio_sha256": _sha256(audio_path),
        "reference_used": False,
        "model": dict(getattr(embedder, "manifest", {})),
        "runtime": {**dict(getattr(embedder, "runtime", {})), "core_sha256": _sha256(Path(__file__))},
        "excerpts": extracted,
        "centroids": centroids,
        "stitch": decision,
        "elapsed_ms": (time.perf_counter() - started) * 1000,
    }
    # The per-window responses under metadata["windows"] keep Muse's own request-local labels.
    return replace(linked, metadata={**linked.metadata, "speaker_stitching": evidence})


__all__ = [
    "MODEL_FILENAME",
    "MODEL_SHA256",
    "POLICY",
    "StitchPolicy",
    "extraction_plan",
    "link_speakers",
    "match_speakers",
    "remap_transcript",
    "speaker_centroids",
    "unit_vector",
    "window_groups",
]
