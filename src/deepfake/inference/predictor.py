"""
predictor.py
End-to-end inference: load a trained checkpoint, run a video through
preprocessing -> model -> classification -> temporal localization ->
visual/audio explanations -> human-readable report. This is the
"INFERENCE" + "XAI MODULE" + "HUMAN-READABLE REPORT" boxes from the
original architecture diagram, wired together into one call.
"""

import base64
from pathlib import Path

import cv2
import numpy as np
import torch

from deepfake.data.audio_window import AudioWindowExtractor
from deepfake.data.face_detector import FaceDetector
from deepfake.data.preprocessing import FramePreprocessor
from deepfake.data.video_loader import VideoLoader
from deepfake.explainability.audio_explainer import AudioExplainer
from deepfake.explainability.forensic_analyzer import ForensicAnalyzer
from deepfake.explainability.report import DeepfakeReport, build_report
from deepfake.explainability.temporal_explainer import TemporalExplainer
from deepfake.explainability.visual_explainer import VisualExplainer
from deepfake.explainability.visualize import (
    save_audio_importance_plot,
    save_temporal_timeline_plot,
    save_visual_saliency,
)
from deepfake.inference.verdict import (
    apply_temperature,
    decide,
    frame_reason,
    per_frame_metrics,
    quality_warnings,
    suspicious_segments,
)
from deepfake.models.deepfake_detector import DeepfakeDetector
from deepfake.training.checkpoint import CheckpointManager


class DeepfakePredictor:
    """
    Loads a trained DeepfakeDetector and runs the complete pipeline on a single video file.
    Includes temporal face-tracking interpolation, test-time augmentation (TTA),
    and comprehensive multi-modal forensic diagnostics.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        num_frames: int = 16,
        image_size: int = 224,
        face_margin: float = 0.2,
        audio_sample_rate: int = 16000,
        audio_duration_seconds: float = 4.0,
        pretrained: bool = True,
        fake_threshold: float = 0.50,
        calibration_temperature: float | None = None,
        uncertain_margin: float = 0.15,
    ):
        # None = use the temperature stored in the checkpoint (1.0 if absent).
        self.calibration_temperature = (
            1.0 if calibration_temperature is None else float(calibration_temperature)
        )
        self.uncertain_margin = uncertain_margin
        self.device = device
        self.num_frames = num_frames
        self.audio_sample_rate = audio_sample_rate
        self.audio_duration_seconds = audio_duration_seconds
        self.fake_threshold = fake_threshold

        self.model = DeepfakeDetector(pretrained=pretrained).to(device)

        if checkpoint_path is not None:
            checkpoint_manager = CheckpointManager(
                checkpoint_dir=str(Path(checkpoint_path).parent)
            )
            loaded = checkpoint_manager.load(
                path=str(checkpoint_path),
                model=self.model,
                device=device,
            )
            if calibration_temperature is None:
                self.calibration_temperature = float(
                    loaded.get("calibration_temperature", 1.0)
                )
                if self.calibration_temperature != 1.0:
                    print(
                        "[*] Using calibration temperature from checkpoint: "
                        f"{self.calibration_temperature:.3f}"
                    )

        self.model.eval()

        self.face_detector = FaceDetector(min_confidence=0.5)
        self.frame_preprocessor = FramePreprocessor(image_size=image_size)
        self.face_margin = face_margin
        self.audio_extractor = AudioWindowExtractor(
            sample_rate=audio_sample_rate,
            duration_seconds=audio_duration_seconds,
        )

        self.visual_explainer = VisualExplainer(self.model.visual_encoder)
        self.audio_explainer = AudioExplainer(self.model.audio_encoder)
        self.temporal_explainer = TemporalExplainer(self.model)
        self.forensic_analyzer = ForensicAnalyzer(grid_size=14)

    def _load_frames_and_audio(self, video_path: Path):
        with VideoLoader(video_path) as loader:
            raw_frames = loader.sample_frames(self.num_frames)
            metadata = loader.get_metadata()

        # Collect detections across all frames
        indexed_dets = []
        for i, frame in enumerate(raw_frames):
            rgb_frame = frame[:, :, ::-1]
            detections = self.face_detector.detect(rgb_frame)
            if detections:
                best = max(detections, key=lambda d: d.confidence)
                indexed_dets.append((i, best.bbox))

        face_crops = []
        h, w = raw_frames[0].shape[:2]

        # Robust Temporal Bounding Box Interpolation & Tracking (np.interp handles clamping & linear interp)
        if indexed_dets:
            known_indices = [d[0] for d in indexed_dets]
            known_boxes = np.array([d[1] for d in indexed_dets], dtype=float)
            all_boxes = np.array([np.interp(range(len(raw_frames)), known_indices, known_boxes[:, k]) for k in range(4)]).T.astype(int)


            for i, frame in enumerate(raw_frames):
                x1, y1, x2, y2 = all_boxes[i]
                bw = x2 - x1
                bh = y2 - y1
                bx1 = max(0, int(x1 - bw * self.face_margin))
                by1 = max(0, int(y1 - bh * self.face_margin))
                bx2 = min(w, int(x2 + bw * self.face_margin))
                by2 = min(h, int(y2 + bh * self.face_margin))
                crop = frame[by1:by2, bx1:bx2]
                if crop.size == 0:
                    crop = frame
                face_crops.append(crop)
        else:
            # Fallback: portrait center crop prior (upper 65% height, center 70% width)
            for frame in raw_frames:
                cy1 = int(h * 0.10)
                cy2 = int(h * 0.75)
                cx1 = int(w * 0.15)
                cx2 = int(w * 0.85)
                face_crops.append(frame[cy1:cy2, cx1:cx2])

        frames_tensor = self.frame_preprocessor.process_frames(face_crops)

        try:
            audio_tensor = self.audio_extractor.extract(video_path)
        except Exception:
            num_samples = int(
                self.audio_sample_rate * self.audio_duration_seconds
            )
            audio_tensor = torch.zeros(num_samples, dtype=torch.float32)

        sampled_fps = None
        if metadata.get("fps", 0) > 0 and metadata.get("frame_count", 0) > 0:
            video_duration = metadata["frame_count"] / metadata["fps"]
            if video_duration > 0:
                sampled_fps = self.num_frames / video_duration

        norm_boxes = []
        if indexed_dets:
            for i in range(len(raw_frames)):
                x1, y1, x2, y2 = all_boxes[i]
                norm_boxes.append({
                    "left": round(max(0.0, float(x1) / w) * 100, 1),
                    "top": round(max(0.0, float(y1) / h) * 100, 1),
                    "width": round(min(100.0, float(x2 - x1) / w) * 100, 1),
                    "height": round(min(100.0, float(y2 - y1) / h) * 100, 1),
                })
        else:
            norm_boxes = [{"left": 25.0, "top": 15.0, "width": 50.0, "height": 60.0} for _ in raw_frames]

        face_found_ratio = len(indexed_dets) / max(len(raw_frames), 1)
        return (
            frames_tensor, audio_tensor, sampled_fps, face_crops, norm_boxes,
            face_found_ratio,
        )


    @torch.no_grad()
    def predict(
        self,
        video_path: str | Path,
        compute_explanations: bool = True,
        save_visualizations_dir: str | Path | None = None,
        threshold: float | None = None,
    ) -> DeepfakeReport:
        """
        Run the full pipeline on one video.

        The verdict is the trained model's probability (flip-averaged,
        optionally temperature-calibrated) compared with `threshold`.
        Blur/noise measurements are reported as caveats and never change it.
        Borderline scores, or videos where no face was found, are marked
        `report.uncertain`.
        """
        thr = self.fake_threshold if threshold is None else float(threshold)
        video_path = Path(video_path)

        (frames_tensor, audio_tensor, sampled_fps, face_crops, norm_boxes,
         face_found_ratio) = self._load_frames_and_audio(video_path)

        frames_tensor = frames_tensor.to(self.device)
        audio_tensor = audio_tensor.to(self.device)

        # Test-time augmentation (horizontal flip) and an audio-robust blend:
        # audio+visual and visual-only predictions are averaged so that the
        # mere presence of speech cannot push a video to FAKE by itself.
        flipped = torch.flip(frames_tensor, dims=[-1])
        audio_b = audio_tensor.unsqueeze(0)
        zero_audio = torch.zeros_like(audio_b)
        p_av = 0.5 * (
            self.model.predict_proba(frames_tensor.unsqueeze(0), audio_b)[0, 1].item()
            + self.model.predict_proba(flipped.unsqueeze(0), audio_b)[0, 1].item()
        )
        p_visual = 0.5 * (
            self.model.predict_proba(frames_tensor.unsqueeze(0), zero_audio)[0, 1].item()
            + self.model.predict_proba(flipped.unsqueeze(0), zero_audio)[0, 1].item()
        )
        raw_probability = 0.5 * (p_av + p_visual)
        fake_probability = apply_temperature(
            raw_probability, self.calibration_temperature
        )

        # Measurements on the footage (information only).
        texture_data = self.forensic_analyzer.analyze_frequency_texture(face_crops)
        frame_metrics = per_frame_metrics(face_crops)

        decision = decide(
            fake_probability,
            threshold=thr,
            uncertain_margin=self.uncertain_margin,
            face_found_ratio=face_found_ratio,
        )
        is_fake = decision["prediction"] == "FAKE"
        warnings = decision["warnings"] + quality_warnings(
            texture_data["laplacian_variance"],
            texture_data["high_freq_ratio"],
            face_crops,
        )
        print(
            f"Fake probability: {fake_probability:.4f} (raw {raw_probability:.4f}) | "
            f"Threshold: {thr:.2f} | Verdict: "
            f"{'FAKE' if is_fake else 'REAL'}"
            f"{' (UNCERTAIN)' if decision['uncertain'] else ''}"
        )

        # Per-frame probabilities exactly as the model produced them.
        temporal_result = self.temporal_explainer.explain(
            frames_tensor, audio_tensor, fps=sampled_fps
        )
        per_frame_probs = temporal_result["fake_probability_per_frame"]
        frame_times = temporal_result.get("times_seconds")

        visual_saliency_available = False
        audio_importance_available = False
        visualization_paths = None
        visual_saliency = None

        if compute_explanations:
            visual_saliency = self.visual_explainer.explain(frames_tensor)
            visual_saliency_available = True

            audio_result = self.audio_explainer.explain(
                audio_tensor, duration_seconds=self.audio_duration_seconds
            )
            audio_importance_available = True

            if save_visualizations_dir is not None:
                save_dir = Path(save_visualizations_dir)
                most_suspicious_idx = int(per_frame_probs.argmax().item())
                visualization_paths = {
                    "visual_attention": str(
                        save_visual_saliency(
                            frames_tensor[most_suspicious_idx],
                            visual_saliency[most_suspicious_idx],
                            save_dir / "visual_attention.png",
                        )
                    ),
                    "audio_attention": str(
                        save_audio_importance_plot(
                            audio_result["importance"],
                            audio_result["times_seconds"],
                            save_dir / "audio_attention.png",
                        )
                    ),
                    "temporal_timeline": str(
                        save_temporal_timeline_plot(
                            per_frame_probs.tolist(),
                            temporal_result.get("times_seconds"),
                            save_dir / "temporal_timeline.png",
                            threshold=thr,
                        )
                    ),
                }

        frame_times_list = frame_times.tolist() if frame_times is not None else None
        probs_list = per_frame_probs.tolist()

        forensic_data = self.forensic_analyzer.generate_report_data(
            prediction="FAKE" if is_fake else "REAL",
            fake_probability=fake_probability,
            frame_probabilities=probs_list,
            frame_times=frame_times_list,
            saliency_tensor=visual_saliency if visual_saliency_available else None,
            face_crops=face_crops,
            threshold=thr,
            uncertain=decision["uncertain"],
        )

        segments = suspicious_segments(probs_list, frame_times_list, thr)

        # Per-frame rows for the UI: every sentence comes from this frame's
        # own measurements.
        lap_vars = frame_metrics["lap_var"]
        changes = frame_metrics["change"]
        median_lap = float(np.median(lap_vars)) if lap_vars else 0.0
        median_change = float(np.median(changes[1:])) if len(changes) > 1 else 0.0

        extracted_frames = []
        for i, crop in enumerate(face_crops):
            t_sec = (
                frame_times_list[i]
                if frame_times_list and i < len(frame_times_list)
                else round(i * 0.25, 2)
            )
            prob_i = probs_list[i] if i < len(probs_list) else fake_probability
            is_frame_fake = prob_i >= thr

            region = None
            if visual_saliency_available and visual_saliency is not None:
                try:
                    region = self.forensic_analyzer.analyze_saliency(
                        visual_saliency[i]
                    )["primary_region"]
                except Exception:
                    region = None

            thumb_b64 = ""
            if crop is not None and getattr(crop, "size", 0) > 0:
                try:
                    h_c, w_c = crop.shape[:2]
                    target_w = 140
                    target_h = max(30, int(h_c * (target_w / max(w_c, 1))))
                    thumb = cv2.resize(crop, (target_w, target_h))
                    ok, enc = cv2.imencode(
                        ".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                    )
                    if ok:
                        thumb_b64 = base64.b64encode(enc).decode("ascii")
                except Exception as exc:  # thumbnails are cosmetic
                    print(f"[!] Thumbnail failed for frame {i + 1}: {exc}")

            extracted_frames.append({
                "frame_index": i + 1,
                "timestamp_seconds": round(float(t_sec), 2),
                "fake_probability": round(float(prob_i), 4),
                "fake_pct": round(float(prob_i) * 100, 1),
                "real_pct": round((1.0 - float(prob_i)) * 100, 1),
                "is_fake": is_frame_fake,
                "verdict": "FAKE" if is_frame_fake else "REAL",
                "reason": frame_reason(
                    prob_i, thr, lap_vars[i], median_lap, changes[i],
                    median_change, region,
                ),
                "box": norm_boxes[i] if i < len(norm_boxes) else None,
                "thumbnail_b64": thumb_b64,
            })

        report = build_report(
            video_path=video_path,
            fake_probability=fake_probability,
            fake_probability_per_frame=probs_list,
            frame_times_seconds=frame_times_list,
            visual_saliency_available=visual_saliency_available,
            audio_importance_available=audio_importance_available,
            threshold=thr,
            forensic_data=forensic_data,
            face_boxes=norm_boxes,
            extracted_frames=extracted_frames,
            uncertain=decision["uncertain"],
            warnings=warnings,
            suspicious_segments=segments,
            raw_model_probability=raw_probability,
        )
        report.visualization_paths = visualization_paths
        return report

    def close(self):
        self.face_detector.close()
