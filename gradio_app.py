"""
app.py - Hugging Face Spaces Gradio Demo for Multimodal Deepfake Detection & Explainability
ZeroGPU-ready PyTorch application integrating ViT-Base, Wav2Vec 2.0, and Cross-Modal Attention.
"""

import os
import sys
import uuid
from dataclasses import asdict
from html import escape
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

# Enable expandable segments to avoid memory fragmentation on ZeroGPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ZeroGPU decorator support
try:
    import spaces
except ImportError:
    class _SpacesMock:
        @staticmethod
        def GPU(duration=60):
            def decorator(fn):
                return fn
            return decorator
    spaces = _SpacesMock()

import torch
import gradio as gr

# Add src to python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deepfake.inference.predictor import DeepfakePredictor

# Directories for temporary visualizations
TMP_OUTPUT_DIR = Path("outputs/hf_reports")
TMP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Device configuration
device_name = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = Path("models/checkpoints/best_model.pt")
if not checkpoint_path.is_file():
    raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")

print(f"[*] Initializing DeepForensics Predictor on {device_name} (Checkpoint: {checkpoint_path})...")
predictor = DeepfakePredictor(
    checkpoint_path=checkpoint_path,
    device=device_name,
    num_frames=16,
    face_margin=0.2,
    pretrained=False,
    fake_threshold=0.50,
)
print("[+] Model loaded and ready for ZeroGPU inference!")


@spaces.GPU(duration=60)
def analyze_video(
    video_path: Optional[str],
    threshold: float = 0.50
) -> Tuple[str, Dict[str, float], Optional[str], Optional[str], Optional[str], str, Dict[str, Any]]:
    """
    Analyze a video using ViT, Wav2Vec 2.0, and cross-modal fusion.

    Args:
        video_path: Path to the uploaded video file (.mp4, .avi, .mov, .webm)
        threshold: Decision threshold for fake classification (default: 0.50)

    Returns:
        verdict_html: HTML banner highlighting REAL or FAKE verdict
        confidence_dict: Dictionary with Real and Fake probability distributions
        vis_heatmap_path: Path to the 14x14 ViT patch attention rollout heatmap
        timeline_path: Path to the temporal frame manipulation chart
        spectrogram_path: Path to the audio-attention plot
        forensic_summary_md: Markdown summary of forensic indicators
        full_json: Complete forensic report dictionary
    """
    if not video_path or not Path(video_path).exists():
        empty_html = """
        <div style="padding: 16px; border-radius: 8px; background: #374151; color: #f3f4f6; text-align: center;">
            <p style="margin: 0; font-size: 16px;">⚠️ Please upload or select a video to begin analysis.</p>
        </div>
        """
        return empty_html, {}, None, None, None, "No video provided.", {}

    req_id = str(uuid.uuid4())[:8]
    vis_dir = TMP_OUTPUT_DIR / req_id
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Perform prediction with full XAI visualizations
    report = predictor.predict(
        video_path=video_path,
        require_usable_faces=True,
        compute_explanations=True,
        save_visualizations_dir=vis_dir,
        threshold=float(threshold),
    )

    if report.fake_probability is None:
        detail = " ".join(report.warnings or [])
        banner = f"<h2>INCONCLUSIVE</h2><p>{escape(detail)}</p>"
        return banner, {}, None, None, None, detail, asdict(report)

    is_fake = report.prediction == "FAKE"
    fake_prob = float(report.fake_probability)
    real_prob = float(1.0 - fake_prob)
    fake_pct = round(fake_prob * 100, 1)

    # An uncertain model score is not a verified verdict.
    status = "INCONCLUSIVE" if report.uncertain else report.prediction
    accent = "#f59e0b" if report.uncertain else ("#ef4444" if is_fake else "#10b981")
    warnings_html = "".join(f"<li>{escape(w)}</li>" for w in (report.warnings or []))
    verdict_html = f"""
    <div style="padding: 20px; border-radius: 12px; background: #1e293b; border: 2px solid {accent}; color: #f3f4f6; margin-bottom: 12px;">
        <h2 style="color: {accent}; margin: 0 0 8px 0; font-size: 26px; text-align: center;">Result: {status}</h2>
        <p style="text-align: center; margin: 0;">Model fake score: {fake_pct}% (cutoff: {report.threshold * 100:.1f}%).</p>
        {f'<ul style="margin: 12px 0 0; padding-left: 20px;">{warnings_html}</ul>' if warnings_html else ''}
    </div>
    """

    confidence_dict = {
        "Model score: Real": real_prob,
        "Model score: Fake": fake_prob
    }

    # Extract visualization paths
    vp = report.visualization_paths or {}
    heatmap_path = vp.get("visual_attention")
    timeline_path = vp.get("temporal_timeline")
    spectrogram_path = vp.get("audio_attention")

    # Format forensic summary markdown
    fd = report.forensic_data
    summary_md_parts = [
        f"### 📋 Forensic Findings Summary",
        f"- **Result**: **`{status}`** (model fake score: **{fake_pct}%**)",
        f"- **Frames Sampled**: {len(report.fake_probability_per_frame)}",
    ]

    for warning in report.warnings or []:
        summary_md_parts.append(f"- **Caution**: {warning}")

    if fd and fd.human_understandable_summary:
        summary_md_parts.append(f"\n**Executive Assessment**:\n> {fd.human_understandable_summary}")

    if fd and fd.simple_reasons and not report.uncertain:
        summary_md_parts.append("\n**Key Diagnostic Indicators**:")
        for r in fd.simple_reasons:
            summary_md_parts.append(f"- **{r['title']}**: {r['detail']}")

    forensic_summary_md = "\n".join(summary_md_parts)
    full_json = asdict(report)

    return (
        verdict_html,
        confidence_dict,
        str(heatmap_path) if heatmap_path and Path(heatmap_path).exists() else None,
        str(timeline_path) if timeline_path and Path(timeline_path).exists() else None,
        str(spectrogram_path) if spectrogram_path and Path(spectrogram_path).exists() else None,
        forensic_summary_md,
        full_json
    )


# Custom CSS for modern styling
CUSTOM_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.header-card {
    text-align: center;
    padding: 24px 16px;
    background: linear-gradient(135deg, #1e1e38 0%, #0f172a 100%);
    border-radius: 16px;
    border: 1px solid #334155;
    margin-bottom: 24px;
}
.header-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    background: #3b82f6;
    color: white;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 8px;
    letter-spacing: 0.05em;
}
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), css=CUSTOM_CSS, title="DeepForensics AI - Deepfake Detector") as demo:
    gr.HTML("""
    <div class="header-card">
        <span class="header-badge">🔬 MULTI-MODAL XAI PLATFORM</span>
        <h1 style="color: #ffffff; margin: 4px 0 8px 0; font-size: 30px; font-weight: 800;">
            DeepForensics AI — Deepfake Detection Framework
        </h1>
        <p style="color: #94a3b8; max-width: 800px; margin: auto; font-size: 15px; line-height: 1.5;">
            Neural architecture combining <strong>Vision Transformer (ViT-Base/16)</strong> visual features and <strong>Wav2Vec 2.0</strong> audio features. The model does not verify lip and voice synchronization.
        </p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5):
            video_input = gr.Video(
                label="📁 Upload Video for Forensic Analysis",
                sources=["upload"]
            )
            threshold_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.50,
                step=0.05,
                label="⚙️ Fake Classification Threshold",
                info="Videos with a fake probability above this value are marked FAKE."
            )
            analyze_btn = gr.Button("🔍 Run Deepfake & Forensic Analysis", variant="primary", size="lg")

            # Sample test video
            sample_video_path = "sample_videos/demo_sample_1.mp4"
            if Path(sample_video_path).exists():
                gr.Examples(
                    examples=[[sample_video_path, 0.50]],
                    inputs=[video_input, threshold_slider],
                    label="💡 Click to load a test example video"
                )

        with gr.Column(scale=7):
            verdict_output = gr.HTML(
                value="""
                <div style="padding: 24px; border-radius: 12px; background: #1e293b; border: 1px dashed #475569; text-align: center;">
                    <p style="margin: 0; color: #94a3b8; font-size: 15px;">
                        Upload a video and click <strong>'Run Deepfake & Forensic Analysis'</strong> to see instant results.
                    </p>
                </div>
                """
            )
            confidence_output = gr.Label(label="📊 Probability Breakdown", num_top_classes=2)

    with gr.Tabs():
        with gr.TabItem("🔬 Explainable AI (XAI) Diagnostics"):
            gr.Markdown("Inspect visual attention, sampled frame scores, and audio attention.")
            with gr.Row():
                heatmap_img = gr.Image(label="1. Spatial ViT Attention Rollout Heatmap", type="filepath")
                timeline_img = gr.Image(label="2. Temporal Frame Manipulation Timeline", type="filepath")
                spectrogram_img = gr.Image(label="3. Audio Attention", type="filepath")

        with gr.TabItem("📋 Forensic Indicators & Evidence"):
            forensic_summary_output = gr.Markdown("No analysis executed yet.")

        with gr.TabItem("💾 Full Forensic Data (JSON)"):
            raw_json_output = gr.JSON(label="Detailed Multi-Modal Output")

    analyze_btn.click(
        fn=analyze_video,
        inputs=[video_input, threshold_slider],
        outputs=[
            verdict_output,
            confidence_output,
            heatmap_img,
            timeline_img,
            spectrogram_img,
            forensic_summary_output,
            raw_json_output
        ]
    )

if __name__ == "__main__":
    demo.launch(mcp_server=True)
