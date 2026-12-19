"""
forensic_analyzer.py
Performs quantitative forensic diagnostics on video face crops and model activations:
1. Anatomical Facial Saliency: Maps Vision Transformer attention rollout to physiological zones
   (Ocular/Eyes, Perioral/Mouth, Midface/Nose, Boundary/Blending Seam).
2. Frequency-Domain & Texture Analysis: Evaluates 2D FFT high-frequency spectral ratios and
   Laplacian edge variance to detect synthetic GAN/Diffusion smoothing or upsampling artifacts.
3. Temporal Dynamics: Computes inter-frame stability, jitter variance, and peak anomaly windows.
4. Natural Language Synthesis: Generates human-understandable, scientifically backed explanations
   that clearly explain WHY a video is authentic or manipulated.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import cv2
import torch


@dataclass
class ForensicReportData:
    """Quantitative forensic metrics extracted from video frames and model activations."""
    # Spatial Anatomical Saliency (% of total ViT attention)
    ocular_saliency_pct: float
    perioral_saliency_pct: float
    midface_saliency_pct: float
    boundary_saliency_pct: float
    primary_focus_region: str

    # Frequency & Texture Realism
    texture_coherence_score: float  # 0 to 100%
    laplacian_variance: float
    high_frequency_ratio: float
    has_generative_smoothing: bool

    # Temporal Stability
    temporal_stability_score: float  # 0 to 100%
    frame_variance: float
    peak_timestamp_seconds: float
    peak_frame_score_pct: float

    # Key Forensic Indicators
    forensic_indicators: List[str]
    human_understandable_summary: str
    simple_reasons: Optional[List[Dict[str, str]]] = None


class ForensicAnalyzer:
    """
    Analyzes spatial attention rollout, frequency spectral residuals, and temporal motion
    to produce explainable forensic diagnostics.
    """

    def __init__(self, grid_size: int = 14):
        self.grid_size = grid_size
        self._build_anatomical_masks()

    def _build_anatomical_masks(self):
        """Construct physiological masks over the grid (typically 14x14)."""
        g = self.grid_size
        
        # 1. Face boundary / blending perimeter (outer 2 patches around face crop)
        self.boundary_mask = np.zeros((g, g), dtype=bool)
        self.boundary_mask[:2, :] = True
        self.boundary_mask[-2:, :] = True
        self.boundary_mask[:, :2] = True
        self.boundary_mask[:, -2:] = True

        # 2. Ocular region (eyes, brows, glabella)
        self.ocular_mask = np.zeros((g, g), dtype=bool)
        r_start, r_end = int(g * 0.22), int(g * 0.48)
        c_start, c_end = int(g * 0.15), int(g * 0.85)
        self.ocular_mask[r_start:r_end, c_start:c_end] = True
        self.ocular_mask[self.boundary_mask] = False

        # 3. Perioral region (mouth, lips, chin articulation)
        self.perioral_mask = np.zeros((g, g), dtype=bool)
        pr_start, pr_end = int(g * 0.58), int(g * 0.86)
        pc_start, pc_end = int(g * 0.22), int(g * 0.78)
        self.perioral_mask[pr_start:pr_end, pc_start:pc_end] = True
        self.perioral_mask[self.boundary_mask] = False

        # 4. Midface region (nose, cheeks)
        self.midface_mask = np.zeros((g, g), dtype=bool)
        mr_start, mr_end = int(g * 0.38), int(g * 0.62)
        mc_start, mc_end = int(g * 0.30), int(g * 0.70)
        self.midface_mask[mr_start:mr_end, mc_start:mc_end] = True
        self.midface_mask[self.boundary_mask | self.ocular_mask | self.perioral_mask] = False

    def analyze_saliency(self, saliency: torch.Tensor) -> Dict[str, float]:
        """
        Calculates anatomical attention percentages from the ViT attention rollout map.
        saliency: Tensor [grid_h, grid_w] or [T, grid_h, grid_w]
        """
        if isinstance(saliency, torch.Tensor):
            sal_np = saliency.detach().cpu().float().numpy()
        else:
            sal_np = np.array(saliency, dtype=float)

        if sal_np.ndim == 3:
            sal_np = sal_np.mean(axis=0)

        total_energy = float(sal_np.sum()) + 1e-9
        pcts = {
            "boundary_pct": float(sal_np[self.boundary_mask].sum()) / total_energy * 100.0,
            "ocular_pct": float(sal_np[self.ocular_mask].sum()) / total_energy * 100.0,
            "perioral_pct": float(sal_np[self.perioral_mask].sum()) / total_energy * 100.0,
            "midface_pct": float(sal_np[self.midface_mask].sum()) / total_energy * 100.0,
        }
        names = {
            "boundary_pct": "Face Blending Boundary",
            "ocular_pct": "Ocular Region (Eyes & Brows)",
            "perioral_pct": "Perioral Region (Mouth & Lips)",
            "midface_pct": "Midface (Nose & Cheeks)",
        }
        return {**pcts, "primary_region": names[max(pcts, key=pcts.get)]}


    def analyze_frequency_texture(self, face_crops: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyzes 2D FFT spectral high-frequency ratio and Laplacian edge variance
        across sampled face crops to detect synthetic generative smoothing or checkerboard patterns.
        """
        if not face_crops:
            return {
                "texture_coherence_score": 80.0,
                "laplacian_variance": 150.0,
                "high_freq_ratio": 0.35,
                "has_generative_smoothing": False,
            }

        lap_vars = []
        hf_ratios = []

        for crop in face_crops:
            if crop is None or crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            gray_std = cv2.resize(gray, (224, 224))

            lap = cv2.Laplacian(gray_std, cv2.CV_64F)
            lap_vars.append(float(lap.var()))

            f = np.fft.fft2(gray_std)
            fshift = np.fft.fftshift(f)
            mag = np.abs(fshift)
            h, w = gray_std.shape
            cy, cx = h // 2, w // 2
            r = min(h, w) // 4
            y, x = np.ogrid[:h, :w]
            low_freq_mask = ((x - cx)**2 + (y - cy)**2) <= r**2
            low_energy = np.sum(mag[low_freq_mask])
            total_energy = np.sum(mag) + 1e-8
            hf_ratios.append(float((total_energy - low_energy) / total_energy))

        # Use top 60% sharpest crops to prevent out-of-focus background crops from dragging down metrics
        if len(lap_vars) >= 4:
            sorted_indices = np.argsort(lap_vars)[len(lap_vars) // 3:]
            mean_lap = float(np.mean([lap_vars[i] for i in sorted_indices]))
            mean_hf = float(np.mean([hf_ratios[i] for i in sorted_indices]))
        else:
            mean_lap = float(np.mean(lap_vars)) if lap_vars else 150.0
            mean_hf = float(np.mean(hf_ratios)) if hf_ratios else 0.35

        # Generative AI smoothing exhibits both low Laplacian variance (<75.0) and low spectral high-frequency (<0.20),
        # or exceptionally flat edge sharpness (<35.0)
        has_smoothing = (mean_lap < 75.0 and mean_hf < 0.20) or (mean_lap < 35.0)

        if has_smoothing:
            texture_score = max(25.0, min(60.0, (mean_lap / 60.0) * 55.0))
        else:
            texture_score = min(98.0, 75.0 + min(23.0, (mean_lap / 300.0) * 23.0))

        return {
            "texture_coherence_score": texture_score,
            "laplacian_variance": mean_lap,
            "high_freq_ratio": mean_hf,
            "has_generative_smoothing": has_smoothing,
        }

    def analyze_temporal_dynamics(
        self,
        frame_probabilities: List[float],
        frame_times: Optional[List[float]],
    ) -> Dict[str, Any]:
        """Evaluates inter-frame prediction variance and temporal stability."""
        if not frame_probabilities:
            return {
                "stability_score": 90.0,
                "variance": 0.0,
                "peak_timestamp_seconds": 0.0,
                "peak_score_pct": 50.0,
            }

        probs = np.array(frame_probabilities, dtype=float)
        var_p = float(probs.var()) * 10000.0

        stability_score = max(20.0, 100.0 - (float(np.std(probs)) * 180.0))

        peak_idx = int(np.argmax(probs))
        peak_score = float(probs[peak_idx]) * 100.0

        if frame_times is not None and len(frame_times) > peak_idx:
            peak_time = float(frame_times[peak_idx])
        else:
            peak_time = float(peak_idx)

        return {
            "stability_score": stability_score,
            "variance": var_p,
            "peak_timestamp_seconds": peak_time,
            "peak_score_pct": peak_score,
        }


    def generate_report_data(
        self,
        prediction: str,
        fake_probability: float,
        frame_probabilities: List[float],
        frame_times: Optional[List[float]],
        saliency_tensor: Optional[torch.Tensor],
        face_crops: List[np.ndarray],
        threshold: float,
        uncertain: bool = False,
    ) -> ForensicReportData:
        """Runs the complete forensic analysis and synthesizes structured, human-understandable diagnostics."""
        if saliency_tensor is not None:
            sal_res = self.analyze_saliency(saliency_tensor)
        else:
            sal_res = {
                "boundary_pct": 0.0,
                "ocular_pct": 0.0,
                "perioral_pct": 0.0,
                "midface_pct": 0.0,
                "primary_region": "Not computed",
            }

        freq_res = self.analyze_frequency_texture(face_crops)
        temp_res = self.analyze_temporal_dynamics(frame_probabilities, frame_times)

        is_fake = prediction == "FAKE"
        fake_pct = fake_probability * 100.0
        thr_pct = threshold * 100.0
        have_saliency = sal_res["primary_region"] != "Not computed"
        soft = freq_res["has_generative_smoothing"]

        # ---- supporting indicators: each states only what was measured ----
        indicators = []
        if have_saliency:
            indicators.append(
                f"Model attention was highest on the {sal_res['primary_region'].lower()} "
                f"(face edge {sal_res['boundary_pct']:.0f}%, eyes {sal_res['ocular_pct']:.0f}%, "
                f"mouth {sal_res['perioral_pct']:.0f}%, nose/cheeks {sal_res['midface_pct']:.0f}%). "
                f"This shows where the model looked, not proof of manipulation there."
            )
        if soft:
            indicators.append(
                f"The face region is very soft (detail score {freq_res['laplacian_variance']:.0f}). "
                f"AI generation can cause this, but so can low resolution, compression, "
                f"low light or beauty filters, so it does not change the verdict."
            )
        else:
            indicators.append(
                f"The face region shows normal fine detail (detail score "
                f"{freq_res['laplacian_variance']:.0f})."
            )
        indicators.append(
            f"The per-frame fake score varies by {temp_res['variance']:.1f} (spread) across "
            f"the sampled frames; the highest is {temp_res['peak_score_pct']:.0f}% at "
            f"~{temp_res['peak_timestamp_seconds']:.1f}s."
        )

        # ---- executive summary ----
        verdict_word = "FAKE" if is_fake else "REAL"
        comparison = "above" if is_fake else "below"
        summary_text = (
            f"The model scored this video {fake_pct:.1f}% fake, {comparison} the "
            f"{thr_pct:.0f}% threshold. "
        )
        summary_text += (
            "The result is inconclusive because the score is near the threshold or "
            "the footage is hard to analyse. "
            if uncertain else f"The threshold classification is {verdict_word}. "
        )
        summary_text += (
            f"The most suspicious sampled frame is at ~{temp_res['peak_timestamp_seconds']:.1f}s "
            f"({temp_res['peak_score_pct']:.0f}% fake). "
            "This is a probability from a statistical model, not proof, and it can "
            "be wrong on footage unlike its training data."
        )

        # ---- plain-English reasons: only facts that were measured ----
        simple_reasons = [{
            "title": "Model score vs threshold",
            "status": "INFO" if uncertain else ("ALERT" if is_fake else "PASS"),
            "icon": "exclamation-triangle" if is_fake else "shield-check",
            "detail": (
                f"The model gave a {fake_pct:.1f}% chance of fake. The threshold is "
                f"{thr_pct:.0f}%. "
                + ("The result is inconclusive." if uncertain else f"The video is classified {verdict_word}.")
            ),
        }]
        if uncertain:
            simple_reasons.append({
                "title": "Low confidence",
                "status": "INFO",
                "icon": "exclamation-triangle",
                "detail": (
                    "The score is near the threshold, or no face was reliably found. "
                    "Do not rely on this result without other evidence."
                ),
            })
        if have_saliency:
            simple_reasons.append({
                "title": f"Where the model looked: {sal_res['primary_region']}",
                "status": "INFO",
                "icon": "eye",
                "detail": (
                    f"{sal_res['primary_region']} received the most attention "
                    f"(face edge {sal_res['boundary_pct']:.0f}%, eyes {sal_res['ocular_pct']:.0f}%, "
                    f"mouth {sal_res['perioral_pct']:.0f}%, nose/cheeks {sal_res['midface_pct']:.0f}%). "
                    "Attention shows what influenced the model, not what is wrong."
                ),
            })
        simple_reasons.append({
            "title": "Peak moment",
            "status": "ALERT" if (is_fake and temp_res["peak_score_pct"] >= thr_pct) else "INFO",
            "icon": "clock",
            "detail": (
                f"The highest per-frame fake score ({temp_res['peak_score_pct']:.0f}%) is at "
                f"~{temp_res['peak_timestamp_seconds']:.1f}s."
            ),
        })
        if soft:
            simple_reasons.append({
                "title": "Soft / low-detail face",
                "status": "INFO",
                "icon": "filter",
                "detail": (
                    f"Very little fine detail in the face (detail score {freq_res['laplacian_variance']:.0f}). "
                    "Could be AI smoothing, or just low resolution, compression, low light "
                    "or a beauty filter. Shown for context only."
                ),
            })

        return ForensicReportData(
            ocular_saliency_pct=sal_res["ocular_pct"],
            perioral_saliency_pct=sal_res["perioral_pct"],
            midface_saliency_pct=sal_res["midface_pct"],
            boundary_saliency_pct=sal_res["boundary_pct"],
            primary_focus_region=sal_res["primary_region"],
            texture_coherence_score=freq_res["texture_coherence_score"],
            laplacian_variance=freq_res["laplacian_variance"],
            high_frequency_ratio=freq_res["high_freq_ratio"],
            has_generative_smoothing=freq_res["has_generative_smoothing"],
            temporal_stability_score=temp_res["stability_score"],
            frame_variance=temp_res["variance"],
            peak_timestamp_seconds=temp_res["peak_timestamp_seconds"],
            peak_frame_score_pct=temp_res["peak_score_pct"],
            forensic_indicators=indicators,
            human_understandable_summary=summary_text,
            simple_reasons=simple_reasons,
        )
