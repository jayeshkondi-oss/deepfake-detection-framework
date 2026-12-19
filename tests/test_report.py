from deepfake.explainability.forensic_analyzer import ForensicAnalyzer
from deepfake.explainability.report import build_report


def test_fake_prediction():
    report = build_report(
        video_path="test.mp4",
        fake_probability=0.87,
        fake_probability_per_frame=[0.6, 0.9, 0.95, 0.7],
    )

    assert report.prediction == "FAKE"
    assert report.most_suspicious_frame_index == 2


def test_real_prediction():
    report = build_report(
        video_path="test.mp4",
        fake_probability=0.12,
        fake_probability_per_frame=[0.1, 0.15, 0.1],
    )

    assert report.prediction == "REAL"


def test_summary_includes_prediction_and_video_path():
    report = build_report(
        video_path="my_video.mp4",
        fake_probability=0.9,
        fake_probability_per_frame=[0.9],
    )

    summary = report.summary()

    assert "my_video.mp4" in summary
    assert "FAKE" in summary


def test_summary_with_frame_times():
    report = build_report(
        video_path="test.mp4",
        fake_probability=0.8,
        fake_probability_per_frame=[0.2, 0.9, 0.3],
        frame_times_seconds=[0.0, 0.5, 1.0],
    )

    summary = report.summary()

    assert "0.5s" in summary


def test_empty_per_frame_list_has_no_suspicious_frame():
    report = build_report(
        video_path="test.mp4",
        fake_probability=0.5,
        fake_probability_per_frame=[],
    )

    assert report.most_suspicious_frame_index is None


def test_uncertain_html_report_shows_caution_instead_of_verdict(tmp_path):
    forensic_data = ForensicAnalyzer().generate_report_data(
        prediction="FAKE",
        fake_probability=0.5506,
        frame_probabilities=[0.53, 0.57],
        frame_times=[0.0, 1.0],
        saliency_tensor=None,
        face_crops=[],
        threshold=0.5,
        uncertain=True,
    )
    assert "The result is inconclusive" in forensic_data.human_understandable_summary
    assert "so the result is FAKE" not in forensic_data.human_understandable_summary
    assert forensic_data.simple_reasons[0]["status"] == "INFO"
    report = build_report(
        video_path="test.mp4",
        fake_probability=0.5506,
        fake_probability_per_frame=[0.53, 0.57],
        forensic_data=forensic_data,
        uncertain=True,
        warnings=["A face was found in only 1 of 16 sampled frames."],
    )

    html = (tmp_path / "report.html")
    report.generate_html_report(html)
    content = html.read_text(encoding="utf-8")

    assert "RESULT: INCONCLUSIVE" in content
    assert "A face was found in only 1 of 16 sampled frames." in content
    assert "anatomical attention zones may be unreliable" in content
    assert "Model-estimated REAL score" in content
    assert "Model-estimated FAKE score" in content
    assert "VERDICT: FAKE" not in content
    assert "Authentic (Real) Confidence" not in content
    assert "so the result is FAKE" not in content
    assert "Face Blending Boundary" not in content
    summary = report.summary()
    assert "Final Result  : [INCONCLUSIVE]" in summary
    assert "WHY THIS VIDEO IS FAKE" not in summary
