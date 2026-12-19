import numpy as np
import pytest

from deepfake.inference.verdict import (
    apply_temperature,
    decide,
    frame_reason,
    per_frame_metrics,
    quality_warnings,
    suspicious_segments,
)


def test_temperature_identity_and_softening():
    assert apply_temperature(0.8, 1.0) == pytest.approx(0.8, abs=1e-6)
    assert 0.5 < apply_temperature(0.9, 2.0) < 0.9      # softened toward 0.5
    assert apply_temperature(0.9, 0.5) > 0.9            # sharpened
    assert apply_temperature(0.5, 3.0) == pytest.approx(0.5)


def test_decide_confident_and_uncertain():
    far = decide(0.95, threshold=0.5)
    assert far["prediction"] == "FAKE" and not far["uncertain"]

    low = decide(0.05, threshold=0.5)
    assert low["prediction"] == "REAL" and not low["uncertain"]

    border = decide(0.55, threshold=0.5)
    assert border["prediction"] == "FAKE" and border["uncertain"]
    assert border["warnings"]


def test_decide_flags_missing_faces():
    r = decide(0.05, threshold=0.5, face_found_ratio=0.1)
    assert r["prediction"] == "REAL" and r["uncertain"]


def test_blurry_video_is_not_forced_to_fake():
    """Regression: the old predictor turned any soft video into FAKE 90%+."""
    # decide() only looks at the model probability; blur cannot change it.
    assert decide(0.10, threshold=0.5)["prediction"] == "REAL"
    warns = quality_warnings(30.0, 0.1, [np.zeros((200, 200, 3), np.uint8)])
    assert any("soft" in w for w in warns)


def test_quality_warning_small_face():
    warns = quality_warnings(200.0, 0.4, [np.zeros((60, 60, 3), np.uint8)])
    assert any("small" in w for w in warns)


def test_per_frame_metrics_sharp_vs_flat():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (120, 120, 3), dtype=np.uint8)
    flat = np.full((120, 120, 3), 128, dtype=np.uint8)
    m = per_frame_metrics([sharp, flat, flat])
    assert m["lap_var"][0] > 100 and m["lap_var"][1] == pytest.approx(0.0)
    assert m["change"][0] == 0.0 and m["change"][1] > 10 and m["change"][2] == 0.0


def test_per_frame_metrics_handles_empty_crop():
    m = per_frame_metrics([np.zeros((0, 0, 3), np.uint8), np.zeros((50, 50, 3), np.uint8)])
    assert len(m["lap_var"]) == 2


def test_segments_group_consecutive_frames():
    probs = [0.1, 0.8, 0.9, 0.2, 0.7, 0.1]
    times = [0, 1, 2, 3, 4, 5]
    segs = suspicious_segments(probs, times, 0.5)
    assert len(segs) == 2
    assert segs[0]["start_seconds"] == 1 and segs[0]["end_seconds"] == 3
    assert segs[0]["peak_probability"] == 0.9
    assert segs[1]["frame_start"] == 5 == segs[1]["frame_end"]
    assert suspicious_segments([0.1, 0.2], None, 0.5) == []
    assert suspicious_segments([], None, 0.5) == []


def test_frame_reason_uses_only_measured_values():
    fake = frame_reason(0.9, 0.5, 100, 100, 5, 5, "Perioral Region (Mouth & Lips)")
    assert "90%" in fake and "mouth" in fake.lower()
    assert "airbrush" not in fake.lower() and "diffusion" not in fake.lower()

    real = frame_reason(0.1, 0.5, 100, 100, 5, 5)
    assert "below" in real

    soft = frame_reason(0.1, 0.5, 20, 100, 5, 5)
    assert "softer" in soft
    jump = frame_reason(0.1, 0.5, 100, 100, 40, 5)
    assert "previous sampled frame" in jump
