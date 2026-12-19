"""
degradations.py
Realistic quality degradations used to make the detector robust to the
footage people actually upload: phone videos, low light, WhatsApp/YouTube
re-compression, low resolution, motion blur.

Training only on clean datasets teaches a detector to rely on fragile
pixel-level artifacts that compression destroys. Showing it the same
videos after degradation (for BOTH real and fake) forces it to use more
robust cues and removes "sharp = real / compressed = fake" shortcuts.

Everything here is numpy + OpenCV (no torch) so it is easy to test.
Frames are uint8 arrays shaped [T, H, W, 3]; the same degradation chain
is applied to every frame of one video (like a real re-encode), with
noise drawn independently per frame.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

Chain = List[Tuple[str, Dict[str, float]]]

# --------------------------------------------------------------------------
# Single-frame operations
# --------------------------------------------------------------------------


def jpeg(frame: np.ndarray, quality: float) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return frame
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out if out is not None else frame


def blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(frame, (0, 0), float(sigma))


def motion_blur(frame: np.ndarray, ksize: int, angle: float) -> np.ndarray:
    ksize = int(ksize) | 1  # odd
    kernel = np.zeros((ksize, ksize), np.float32)
    kernel[ksize // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), float(angle), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    total = kernel.sum()
    if total <= 0:
        return frame
    return cv2.filter2D(frame, -1, kernel / total)


def downscale(frame: np.ndarray, factor: float) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(
        frame,
        (max(8, int(w * factor)), max(8, int(h * factor))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def brightness_contrast(frame: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return cv2.convertScaleAbs(frame, alpha=float(alpha), beta=float(beta))


def sensor_noise(frame: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, float(sigma), frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def low_light(
    frame: np.ndarray, gain: float, gamma: float, noise_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dark scene: lower exposure, lifted-shadow gamma, strong sensor noise."""
    f = np.clip(frame.astype(np.float32) / 255.0 * float(gain), 0.0, 1.0) ** float(gamma)
    f = f + rng.normal(0.0, float(noise_sigma), f.shape).astype(np.float32)
    return (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)


def color_cast(frame: np.ndarray, gains: Sequence[float]) -> np.ndarray:
    f = frame.astype(np.float32) * np.asarray(gains, np.float32).reshape(1, 1, 3)
    return np.clip(f, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Random chains (one chain per video)
# --------------------------------------------------------------------------

_OPS = (
    "jpeg", "downscale", "blur", "motion_blur",
    "low_light", "brightness", "noise", "color_cast",
)


def sample_chain(rng: np.random.Generator, max_ops: int = 3) -> Chain:
    """Pick 1..max_ops distinct operations with random strengths."""
    k = int(rng.integers(1, max_ops + 1))
    names = list(rng.choice(_OPS, size=k, replace=False))
    # Compression happens last on a real device/platform.
    if "jpeg" in names:
        names.remove("jpeg")
        names.append("jpeg")

    chain: Chain = []
    for name in names:
        if name == "jpeg":
            params = {"quality": float(rng.uniform(15, 70))}
        elif name == "downscale":
            params = {"factor": float(rng.uniform(0.25, 0.7))}
        elif name == "blur":
            params = {"sigma": float(rng.uniform(0.5, 2.5))}
        elif name == "motion_blur":
            params = {"ksize": float(rng.choice([5, 9, 13])), "angle": float(rng.uniform(0, 180))}
        elif name == "low_light":
            params = {
                "gain": float(rng.uniform(0.25, 0.7)),
                "gamma": float(rng.uniform(1.0, 1.6)),
                "noise_sigma": float(rng.uniform(0.01, 0.06)),
            }
        elif name == "brightness":
            params = {"alpha": float(rng.uniform(0.7, 1.4)), "beta": float(rng.uniform(-30, 30))}
        elif name == "noise":
            params = {"sigma": float(rng.uniform(2, 14))}
        else:  # color_cast
            params = {
                "r": float(rng.uniform(0.85, 1.15)),
                "g": float(rng.uniform(0.85, 1.15)),
                "b": float(rng.uniform(0.85, 1.15)),
            }
        chain.append((name, params))
    return chain


def describe_chain(chain: Chain) -> str:
    return "+".join(name for name, _ in chain) if chain else "clean"


def _apply_op(frame: np.ndarray, name: str, p: Dict[str, float], rng: np.random.Generator) -> np.ndarray:
    if name == "jpeg":
        return jpeg(frame, p["quality"])
    if name == "downscale":
        return downscale(frame, p["factor"])
    if name == "blur":
        return blur(frame, p["sigma"])
    if name == "motion_blur":
        return motion_blur(frame, int(p["ksize"]), p["angle"])
    if name == "low_light":
        return low_light(frame, p["gain"], p["gamma"], p["noise_sigma"], rng)
    if name == "brightness":
        return brightness_contrast(frame, p["alpha"], p["beta"])
    if name == "noise":
        return sensor_noise(frame, p["sigma"], rng)
    if name == "color_cast":
        return color_cast(frame, (p["r"], p["g"], p["b"]))
    raise ValueError(f"Unknown degradation: {name}")


def degrade_frames(frames: np.ndarray, chain: Chain, rng: np.random.Generator) -> np.ndarray:
    """Apply one chain to every frame. frames: uint8 [T, H, W, 3]."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape [T, H, W, 3].")
    out = np.empty_like(frames)
    for i in range(frames.shape[0]):
        f = frames[i]
        for name, params in chain:
            f = _apply_op(f, name, params, rng)
        out[i] = f
    return out


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------


def degrade_audio(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random gain, background noise (SNR 8-35 dB) and optional band-limiting."""
    x = np.asarray(wave, dtype=np.float32).copy()
    if x.size == 0:
        return x

    x *= float(rng.uniform(0.3, 1.5))

    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-8:
        snr_db = float(rng.uniform(8, 35))
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        x += rng.normal(0.0, noise_std, x.shape).astype(np.float32)

    if rng.random() < 0.5:  # phone / messaging apps band-limit speech
        cutoff = float(rng.uniform(3000, 7000))
        spectrum = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / 16000.0)
        spectrum[freqs > cutoff] = 0
        x = np.fft.irfft(spectrum, n=x.size).astype(np.float32)
    return x
