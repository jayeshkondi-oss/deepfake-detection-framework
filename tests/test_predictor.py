import subprocess
from pathlib import Path

import pytest

from deepfake.explainability.report import DeepfakeReport
from deepfake.inference.predictor import DeepfakePredictor


@pytest.fixture(scope="module")
def predictor():
    predictor = DeepfakePredictor(pretrained=False, num_frames=4)
    yield predictor
    predictor.close()


def test_predict_returns_report(predictor, sample_video):
    report = predictor.predict(sample_video)

    assert isinstance(report, DeepfakeReport)
    assert report.prediction in ("REAL", "FAKE")
    assert 0.0 <= report.fake_probability <= 1.0
    assert len(report.fake_probability_per_frame) == 4
    assert report.visual_saliency_available
    assert report.audio_importance_available


def test_predict_without_explanations(predictor, sample_video):
    report = predictor.predict(sample_video, compute_explanations=False)

    assert not report.visual_saliency_available
    assert not report.audio_importance_available
    # Classification and localization still run either way.
    assert len(report.fake_probability_per_frame) == 4


def test_summary_is_readable(predictor, sample_video):
    report = predictor.predict(sample_video)
    summary = report.summary()

    assert report.prediction in summary
    assert isinstance(summary, str)
    assert len(summary) > 0


def test_predict_saves_visualization_images(predictor, sample_video, tmp_path):
    report = predictor.predict(
        sample_video, save_visualizations_dir=tmp_path
    )

    assert report.visualization_paths is not None
    for name in ("visual_attention", "audio_attention", "temporal_timeline"):
        path = Path(report.visualization_paths[name])
        assert path.exists()
        assert path.stat().st_size > 0

    assert "SAVED EXPLAINABILITY VISUALIZATIONS" in report.summary()


def test_no_visualizations_saved_by_default(predictor, sample_video):
    report = predictor.predict(sample_video)

    assert report.visualization_paths is None


def test_insufficient_faces_skip_scoring_and_hide_scores(predictor, sample_video, tmp_path):
    # The test pattern has no face. A guessed box or a change in cutoff should
    # never turn this into a scored result.
    report = predictor.predict(sample_video, threshold=0.05, require_usable_faces=True)
    assert report.face_boxes == [None] * 4
    assert report.uncertain and report.prediction == "INCONCLUSIVE"
    assert report.fake_probability is None and not report.fake_probability_per_frame
    assert "No face was detected" in report.summary()
    path = tmp_path / "report.html"
    report.generate_html_report(path)
    html = path.read_text(encoding="utf-8")
    assert "INCONCLUSIVE" in html and "No face was detected" in html
    assert "FAKE" not in html and "REAL" not in html
