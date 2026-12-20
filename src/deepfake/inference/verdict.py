"""
verdict.py
Decision and evidence logic for the predictor, kept free of torch so it
can be unit-tested anywhere.

Design rules (why this file exists):
  * The FAKE/REAL verdict comes from the trained model's probability only.
    Image-quality measurements (blur, noise) are reported as *supporting
    information and caveats*; they never overwrite the model's score.
    Soft, low-light, or heavily compressed REAL videos (phones, WhatsApp,
    YouTube at 360p) look "smooth" too, so a sharpness rule cannot tell
    them apart from AI-generated video.
  * Probabilities are shown as the model produced them (optionally
    temperature-calibrated on held-out data), not rescaled to look
    confident.
  * When the evidence is borderline, or no face could be found, the
    result is flagged UNCERTAIN instead of pretending to be sure.
  * Per-frame explanations are built only from values measured on that
    frame.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

# ponytail: use the existing small-crop warning as a conservative quality
# check. Calibrate the minimum on labeled phone footage before relaxing it.
MIN_FACE_CROP_SIDE = 96
MIN_FACE_FOUND_RATIO = 0.5


def face_coverage_warning(boxes: Sequence[dict | None]) -> str | None:
    """Count only observed face crops at their original resolution."""
    total = len(boxes)
    detected = sum(box is not None for box in boxes)
    usable = sum(box["usable"] for box in boxes if box is not None)
    required = max(1, math.ceil(total * MIN_FACE_FOUND_RATIO))
    if usable >= required:
        return None
    if detected == 0:
        detail = f"No face was detected in the {total} sampled frames."
    elif detected == usable:
        detail = f"A face was visible in only {usable} of {total} sampled frames."
    else:
        detail = (
            f"A face was detected in {detected} of {total} sampled frames. "
            f"Only {usable} met the minimum crop size of {MIN_FACE_CROP_SIDE} pixels per side."
        )
    return (
        f"{detail} This check needs at least {required} usable frames. "
        "Try a closer clip with one face clearly visible and well lit."
    )


# --------------------------------------------------------------------------
# Probability calibration and the decision itself
# --------------------------------------------------------------------------

def apply_temperature(prob: float, temperature: float = 1.0) -> float:
    """
    Temperature-scale a probability: sigmoid(logit(p) / T).
    T > 1 softens over-confident models, T < 1 sharpens. Fit T on a
    held-out validation set (see calibration step in the training script);
    T = 1.0 leaves the probability unchanged.
    """
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    logit = math.log(p / (1.0 - p))
    return 1.0 / (1.0 + math.exp(-logit / max(float(temperature), 1e-6)))


def decide(
    fake_probability: float,
    threshold: float = 0.5,
    uncertain_margin: float = 0.15,
    face_found_ratio: float = 1.0,
    min_face_found_ratio: float = MIN_FACE_FOUND_RATIO,
    face_warning: str | None = None,
) -> Dict:
    """
    Turn a probability into a verdict.

    Returns {"prediction": "REAL"|"FAKE", "uncertain": bool, "warnings": [str]}.
    `prediction` is always the plain threshold comparison; `uncertain`
    tells the user how much weight to give it.
    """
    warnings: List[str] = []
    uncertain = False

    if abs(fake_probability - threshold) < uncertain_margin:
        uncertain = True
        warnings.append(
            f"The fake score ({fake_probability:.0%}) is close to the decision "
            f"threshold ({threshold:.0%}), so this result is not reliable. "
            "Treat it as inconclusive."
        )

    if face_warning:
        uncertain = True
        warnings.append(face_warning)
    elif face_found_ratio < min_face_found_ratio:
        uncertain = True
        warnings.append(
            f"A face was found in only {face_found_ratio:.0%} of the sampled "
            "frames. This detector analyses faces, so the result may be "
            "unreliable for this video (no face, face too small, or "
            "extreme angle/lighting)."
        )

    return {
        "prediction": "FAKE" if fake_probability >= threshold else "REAL",
        "uncertain": uncertain,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# Measurements on face crops (information only, never changes the verdict)
# --------------------------------------------------------------------------

def per_frame_metrics(face_crops: Sequence[np.ndarray]) -> Dict[str, List[float]]:
    """
    Measure each face crop separately.

    Returns lists aligned with `face_crops`:
      lap_var   - Laplacian variance (higher = more fine detail)
      change    - mean absolute pixel change vs the previous sampled frame
                  (0 for the first). Frames are sampled far apart in time,
                  so this reflects scene/pose change, not true flicker.
    """
    lap_vars: List[float] = []
    change: List[float] = []
    prev_small: Optional[np.ndarray] = None

    for crop in face_crops:
        if crop is None or getattr(crop, "size", 0) == 0:
            lap_vars.append(0.0)
            change.append(0.0)
            prev_small = None
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        std = cv2.resize(gray, (224, 224))
        lap_vars.append(float(cv2.Laplacian(std, cv2.CV_64F).var()))

        small = cv2.resize(gray, (64, 64)).astype(np.float32)
        change.append(
            0.0 if prev_small is None else float(np.abs(small - prev_small).mean())
        )
        prev_small = small

    return {"lap_var": lap_vars, "change": change}


def quality_warnings(
    laplacian_variance: float,
    high_freq_ratio: float,
    face_crops: Sequence[np.ndarray],
) -> List[str]:
    """Caveats about the footage itself that affect how much to trust any detector."""
    warnings: List[str] = []

    sizes = [
        min(c.shape[:2])
        for c in face_crops
        if c is not None and getattr(c, "size", 0) > 0
    ]
    if sizes and float(np.median(sizes)) < MIN_FACE_CROP_SIDE:
        warnings.append(
            "The face is small in the frame (under ~96 px). Detection accuracy "
            "drops a lot on small or low-resolution faces."
        )

    if laplacian_variance < 75.0 and high_freq_ratio < 0.20:
        warnings.append(
            "The face region is very soft (little fine detail). AI generation can "
            "cause this, but so can low resolution, heavy compression, low light, "
            "or beauty filters on genuine video, so it is shown as supporting "
            "information only and does not change the verdict."
        )
    return warnings


# --------------------------------------------------------------------------
# Per-frame and per-segment explanations
# --------------------------------------------------------------------------

def frame_reason(
    fake_probability: float,
    threshold: float,
    lap_var: float,
    median_lap_var: float,
    change: float,
    median_change: float,
    attention_region: Optional[str] = None,
) -> str:
    """One plain-English sentence built only from this frame's measurements."""
    is_fake = fake_probability >= threshold
    parts: List[str] = []

    if is_fake:
        parts.append(
            f"The model scored this frame {fake_probability:.0%} fake "
            f"(above the {threshold:.0%} threshold)."
        )
        if attention_region:
            parts.append(
                f"Its attention was mostly on the {attention_region.lower()}."
            )
    else:
        parts.append(
            f"The model scored this frame {fake_probability:.0%} fake "
            f"(below the {threshold:.0%} threshold)."
        )

    if median_lap_var > 0 and lap_var < 0.5 * median_lap_var:
        parts.append(
            "This frame is much softer than the rest of the video "
            "(possible motion blur or focus change)."
        )
    if change > max(2.0 * median_change, 12.0):
        parts.append(
            "It differs strongly from the previous sampled frame "
            "(movement, cut, or lighting change)."
        )
    return " ".join(parts)


def suspicious_segments(
    per_frame_probs: Sequence[float],
    times_seconds: Optional[Sequence[float]],
    threshold: float,
) -> List[Dict]:
    """
    Group consecutive above-threshold frames into time segments, so the
    report can say "between 4.2s and 7.5s the model scored this as fake".
    """
    segments: List[Dict] = []
    n = len(per_frame_probs)
    if n == 0:
        return segments

    if times_seconds is not None and len(times_seconds) == n:
        times = [float(t) for t in times_seconds]
    else:
        times = [float(i) for i in range(n)]
    step = (times[-1] - times[0]) / (n - 1) if n > 1 else 0.0

    i = 0
    while i < n:
        if per_frame_probs[i] >= threshold:
            j = i
            while j + 1 < n and per_frame_probs[j + 1] >= threshold:
                j += 1
            peak = max(per_frame_probs[i : j + 1])
            segments.append(
                {
                    "start_seconds": round(times[i], 2),
                    "end_seconds": round(times[j] + step, 2),
                    "frame_start": i + 1,
                    "frame_end": j + 1,
                    "peak_probability": round(float(peak), 4),
                }
            )
            i = j + 1
        else:
            i += 1
    return segments
