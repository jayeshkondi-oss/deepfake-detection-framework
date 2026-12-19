"""
feature_utils.py
Torch-free helpers for the cached-feature training pipeline: leakage-safe
splitting, honest metrics, probability calibration and threshold choice.
Kept separate from the training script so it can be unit-tested anywhere.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Naming / grouping
# --------------------------------------------------------------------------

def source_of(name: str, label: int) -> str:
    """Coarse data source, for per-source reporting."""
    if label == 0:
        return "real"
    return "thb_fake" if name.startswith("thb_") else "other_fake"


def build_groups(names: Sequence[str], metadata_paths: Sequence[str] = ()) -> List[str]:
    """
    Group id per video so that a real video and every fake made from it
    land in the same split (otherwise the same person/scene appears in
    both train and validation and inflates the scores).

    Uses DFDC metadata.json files ({"x.mp4": {"label":..., "original": "y.mp4"}})
    and the current cache's dfdc_004_982 naming convention, including
    byte-identical ff_ aliases. Other videos
    without metadata get their own group.
    """
    parent: Dict[str, str] = {}

    def root(name: str) -> str:
        parent.setdefault(name, name)
        current = name
        while parent[current] != current:
            current = parent[current]
        while name != current:
            next_name = parent[name]
            parent[name] = current
            name = next_name
        return current

    def join(name: str, original: str) -> None:
        parent[root(name)] = root(original)

    for mp in metadata_paths:
        with Path(mp).open("r", encoding="utf-8") as f:
            meta = json.load(f)
        for fname, info in meta.items():
            stem = Path(fname).stem
            orig = info.get("original") if isinstance(info, dict) else None
            if orig:
                join(stem, Path(orig).stem)
    for name in names:
        match = re.fullmatch(r"(?:dfdc|ff)_(\d+)(?:_(\d+))?", name)
        if match:
            first = f"dfdc_{match[1]}"
            join(name, first)
            if match[2]:
                join(f"dfdc_{match[2]}", first)
    return [root(name) for name in names]


def group_split(
    labels: Sequence[int],
    groups: Sequence[str],
    fractions: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Split sample indices into len(fractions) parts without ever separating
    members of one group, keeping the real/fake ratio close in every part.
    """
    labels = np.asarray(labels)
    n_parts = len(fractions)
    rng = np.random.default_rng(seed)

    members: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)

    group_ids = list(members.keys())
    group_ids = [group_ids[i] for i in rng.permutation(len(group_ids))]
    group_ids.sort(key=lambda g: -len(members[g]))  # big groups first (stable)

    classes = (0, 1)
    totals = {c: int((labels == c).sum()) for c in classes}
    target = [{c: fractions[s] * totals[c] for c in classes} for s in range(n_parts)]
    current = [{c: 0 for c in classes} for _ in range(n_parts)]
    parts: List[List[int]] = [[] for _ in range(n_parts)]

    for g in group_ids:
        idx = members[g]
        gc = {c: int((labels[idx] == c).sum()) for c in classes}
        best_key, best_part = None, 0
        for s in range(n_parts):
            gaps = {c: max(0.0, target[s][c] - current[s][c]) for c in classes}
            key = (sum(min(gc[c], gaps[c]) for c in classes), sum(gaps.values()))
            if best_key is None or key > best_key:
                best_key, best_part = key, s
        parts[best_part].extend(idx)
        for c in classes:
            current[best_part][c] += gc[c]

    result = [np.array(sorted(p), dtype=np.int64) for p in parts]
    for s, p in enumerate(result):
        if len(p) == 0 or len(set(labels[p].tolist())) < 2:
            raise ValueError(
                f"Split {s} is empty or contains only one class. "
                "Use more videos or fewer/larger groups."
            )
    return result


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based ROC-AUC with proper handling of ties. NaN if one class missing."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_metrics(probs: Sequence[float], labels: Sequence[int], threshold: float = 0.5) -> Dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    pred_fake = probs >= threshold
    real, fake = labels == 0, labels == 1

    recall_real = float((~pred_fake[real]).mean()) if real.any() else float("nan")
    recall_fake = float(pred_fake[fake].mean()) if fake.any() else float("nan")
    parts = [v for v in (recall_real, recall_fake) if not math.isnan(v)]
    return {
        "accuracy": float((pred_fake == fake).mean()),
        "balanced_accuracy": float(sum(parts) / len(parts)) if parts else float("nan"),
        "recall_real": recall_real,
        "recall_fake": recall_fake,
        "auc": roc_auc(probs, labels),
        "n": int(len(labels)),
    }


# --------------------------------------------------------------------------
# Calibration and threshold
# --------------------------------------------------------------------------

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def nll(probs: Sequence[float], labels: Sequence[int]) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(
    probs: Sequence[float], labels: Sequence[int],
    t_min: float = 0.3, t_max: float = 8.0, steps: int = 120,
) -> float:
    """Temperature T minimising log-loss of sigmoid(logit(p)/T) on held-out data."""
    logit = _logit(np.asarray(probs, dtype=np.float64))
    y = np.asarray(labels, dtype=np.float64)
    best_t, best_loss = 1.0, float("inf")
    for t in np.exp(np.linspace(math.log(t_min), math.log(t_max), steps)):
        q = 1.0 / (1.0 + np.exp(-logit / t))
        loss = nll(q, y)
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


def apply_temperature_array(probs: Sequence[float], temperature: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(np.asarray(probs, dtype=np.float64)) / max(temperature, 1e-6)))


def best_threshold(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Threshold maximising balanced accuracy; ties resolved toward 0.5."""
    best_thr, best_key = 0.5, (-1.0, 0.0)
    for thr in np.arange(0.05, 0.951, 0.01):
        bal = binary_metrics(probs, labels, float(thr))["balanced_accuracy"]
        key = (bal, -abs(float(thr) - 0.5))
        if key > best_key:
            best_key, best_thr = key, float(thr)
    return round(best_thr, 2)

