import numpy as np
import pytest

from deepfake.data.degradations import (
    degrade_audio,
    degrade_frames,
    describe_chain,
    jpeg,
    low_light,
    sample_chain,
)


def _frames(t=4, h=96, w=96, seed=0):
    rng = np.random.default_rng(seed)
    # smooth-ish image with edges so blur / jpeg change it measurably
    base = rng.integers(0, 255, (t, h, w, 3), dtype=np.uint8)
    return base


def test_shape_and_dtype_preserved_for_many_random_chains():
    frames = _frames()
    rng = np.random.default_rng(1)
    for _ in range(40):
        chain = sample_chain(rng)
        out = degrade_frames(frames, chain, rng)
        assert out.shape == frames.shape and out.dtype == np.uint8
        assert 1 <= len(chain) <= 3


def test_jpeg_is_always_last_in_chain():
    rng = np.random.default_rng(2)
    for _ in range(100):
        names = [n for n, _ in sample_chain(rng)]
        if "jpeg" in names:
            assert names[-1] == "jpeg"


def test_degradation_actually_changes_pixels():
    frames = _frames()
    rng = np.random.default_rng(3)
    changed = 0
    for _ in range(20):
        out = degrade_frames(frames, sample_chain(rng), rng)
        if np.abs(out.astype(int) - frames.astype(int)).mean() > 1.0:
            changed += 1
    assert changed >= 18


def test_low_light_darkens():
    frames = np.full((1, 64, 64, 3), 200, dtype=np.uint8)
    out = low_light(frames[0], gain=0.3, gamma=1.3, noise_sigma=0.0, rng=np.random.default_rng(0))
    assert out.mean() < frames.mean() * 0.6


def test_jpeg_reduces_detail():
    rng = np.random.default_rng(4)
    noisy = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    import cv2
    lap = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert lap(jpeg(noisy, 20)) < lap(noisy)


def test_same_seed_is_reproducible():
    frames = _frames()
    a = degrade_frames(frames, sample_chain(np.random.default_rng(7)), np.random.default_rng(8))
    b = degrade_frames(frames, sample_chain(np.random.default_rng(7)), np.random.default_rng(8))
    assert np.array_equal(a, b)


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        degrade_frames(np.zeros((10, 10, 3), np.uint8), [], np.random.default_rng(0))
    assert describe_chain([]) == "clean"


def test_audio_degradation_keeps_length_and_is_finite():
    rng = np.random.default_rng(5)
    wave = np.sin(np.linspace(0, 200, 64000)).astype(np.float32) * 0.3
    for _ in range(10):
        out = degrade_audio(wave, rng)
        assert out.shape == wave.shape and np.isfinite(out).all()
    assert degrade_audio(np.zeros(0, np.float32), rng).size == 0
    silent = degrade_audio(np.zeros(1000, np.float32), rng)
    assert np.isfinite(silent).all()
