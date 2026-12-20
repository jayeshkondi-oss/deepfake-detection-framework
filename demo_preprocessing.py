"""
demo_preprocessing.py
Interactive Preprocessing Visualizer for Academic/Faculty Demonstrations.

Demonstrates:
1. Video Uniform Temporal Frame Sampling (OpenCV)
2. Face Detection & 20% Margin Expansion (MediaPipe and YuNet)
3. 224x224 Tensor Resizing & Normalization (OpenCV + PyTorch)
4. Audio Track Demuxing & 16kHz Waveform Windowing (FFmpeg + PyTorch)
5. Generates an interactive visual HTML dashboard with side-by-side comparisons
   and live per-frame real/fake localization.
"""

import os
import sys
import argparse
from html import escape
from pathlib import Path
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from deepfake.data.video_loader import VideoLoader
from deepfake.data.face_detector import FaceDetector
from deepfake.data.preprocessing import FramePreprocessor
from deepfake.data.audio_window import AudioWindowExtractor


def run_preprocessing_demo(video_path: str, output_dir: str = "outputs/preprocessing_demo", report=None):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    video_path = str(video_path)

    print("=" * 65)
    print("      DEEPFAKE DETECTION FRAMEWORK: PREPROCESSING DEMO       ")
    print("=" * 65)
    print(f"[*] Input Video: {video_path}")

    # -------------------------------------------------------------
    # 1. Video Loading & Uniform Sampling
    # -------------------------------------------------------------
    print("\n[Step 1] Loading video and uniformly sampling 16 frames via OpenCV...")
    with VideoLoader(video_path) as loader:
        fps = loader.fps
        total_frames = loader.frame_count
        duration = total_frames / fps if fps > 0 else 0.0
        raw_frames = loader.sample_frames(16)

    print(f"    -> Original Resolution: {raw_frames[0].shape[1]}x{raw_frames[0].shape[0]}")
    print(f"    -> Native Video FPS:    {fps:.2f}")
    print(f"    -> Total Video Frames:  {total_frames}")
    print(f"    -> Duration:            {duration:.2f} seconds")
    print(f"    -> Sampled Frames:      16 uniformly spaced across 0% to 100%")

    # -------------------------------------------------------------
    # 2. Face Detection with 20% Margin Expansion
    # -------------------------------------------------------------
    print("\n[Step 2] Detecting faces and applying a 20% margin...")
    with FaceDetector() as face_detector:
        face_crops, detections = face_detector.crop_sequence(raw_frames)
    annotated_frames = []

    for frame, best_det in zip(raw_frames, detections):
        annotated = frame.copy()

        if best_det:
            box = best_det.bbox  # (x1, y1, x2, y2)

            # Draw original tight bounding box (Blue)
            cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (255, 100, 0), 2)
            cv2.putText(annotated, f"Tight BBox ({best_det.confidence*100:.0f}%)", 
                        (box[0], max(20, box[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

            # Calculate and draw 20% margin box (Green)
            h, w = frame.shape[:2]
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            x1_m = max(0, int(box[0] - 0.2 * bw))
            y1_m = max(0, int(box[1] - 0.2 * bh))
            x2_m = min(w, int(box[2] + 0.2 * bw))
            y2_m = min(h, int(box[3] + 0.2 * bh))
            cv2.rectangle(annotated, (x1_m, y1_m), (x2_m, y2_m), (0, 255, 0), 3)
            cv2.putText(annotated, "Crop (+20% Margin: Hairline & Jaw)", 
                        (x1_m, min(h - 10, y2_m + 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(annotated, "No Face Detected (Fallback: Full Frame)", 
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        annotated_frames.append(annotated)

    # Save a comparison image of Frame 0
    sample_annotated_path = out_path / "step2_face_detection_comparison.jpg"
    cv2.imwrite(str(sample_annotated_path), annotated_frames[0])
    print(f"    -> Saved Bounding Box Comparison to: {sample_annotated_path}")

    # -------------------------------------------------------------
    # 3. Resizing & Normalization into PyTorch Tensor [16, 3, 224, 224]
    # -------------------------------------------------------------
    print("\n[Step 3] Bilinear resizing to 224x224 and ImageNet normalization...")
    preprocessor = FramePreprocessor(image_size=224)
    frames_tensor = preprocessor.process_frames(face_crops)

    print(f"    -> Output Tensor Shape: {list(frames_tensor.shape)}")
    print(f"       [Batch Frames=16, RGB Channels=3, Height=224, Width=224]")
    print(f"    -> Tensor Data Type:    {frames_tensor.dtype}")
    print(f"    -> Tensor Value Range:  Min={frames_tensor.min():.2f}, Max={frames_tensor.max():.2f}")

    # Save 16-crop montage grid with colored localization borders
    extracted_frames = (report.extracted_frames or []) if report and not report.uncertain else []

    fig, axes = plt.subplots(2, 8, figsize=(18, 5.5))
    fig.suptitle("Step 3: 16 Uniform Temporal Face Crops (Resized to 224x224 px for ViT-Base)", fontsize=14, fontweight='bold')
    for i in range(16):
        ax = axes[i // 8, i % 8]
        crop_rgb = cv2.cvtColor(face_crops[i], cv2.COLOR_BGR2RGB)
        crop_res = cv2.resize(crop_rgb, (224, 224))

        f_info = extracted_frames[i] if i < len(extracted_frames) else None
        if f_info:
            is_fake = f_info.get("is_fake", False)
            fake_pct = f_info.get("fake_pct", 0.0)
            verdict = f_info.get("verdict", "REAL")
            border_color = [239, 68, 68] if is_fake else [34, 197, 94]
            # Draw 6px colored boundary: Red (Fake) / Green (Real)
            crop_res[:6, :] = border_color
            crop_res[-6:, :] = border_color
            crop_res[:, :6] = border_color
            crop_res[:, -6:] = border_color
            title_text = f"T={i+1} [{verdict} {fake_pct:.0f}%]"
            title_color = "#ef4444" if is_fake else "#22c55e"
        else:
            title_text = f"T={i+1}/16"
            title_color = "#38bdf8"

        ax.imshow(crop_res)
        ax.set_title(title_text, fontsize=9, fontweight='bold', color=title_color)
        ax.axis("off")
    plt.tight_layout()
    montage_path = out_path / "step3_16_crops_montage.png"
    plt.savefig(str(montage_path), dpi=150)
    plt.close()
    print(f"    -> Saved 16-Frame Face Grid to: {montage_path}")

    # -------------------------------------------------------------
    # 4. Audio Extraction & Standardization [64000 samples @ 16kHz]
    # -------------------------------------------------------------
    print("\n[Step 4] Demuxing audio track & windowing to 4.0s @ 16kHz...")
    audio_extractor = AudioWindowExtractor(sample_rate=16000, duration_seconds=4.0)
    has_audio_track = True
    try:
        audio_tensor = audio_extractor.extract(video_path)
    except Exception as ae:
        print(f"    -> [!] Notice: No audio stream or extraction error: {ae}")
        has_audio_track = False
        audio_tensor = torch.zeros(64000, dtype=torch.float32)

    print(f"    -> Output Audio Shape:  {list(audio_tensor.shape)}")
    print(f"       [64,000 samples = 4.0 seconds @ 16,000 Hz Mono]")
    print(f"    -> Audio Max Amplitude: {audio_tensor.abs().max():.4f}")

    # Plot Audio Waveform & Spectrogram
    audio_np = audio_tensor.numpy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle("Step 4: Standardized Audio Track (16,000 Hz, 4.0s for Wav2Vec 2.0)", fontsize=14, fontweight='bold')

    time_axis = np.linspace(0, 4.0, len(audio_np))
    ax1.plot(time_axis, audio_np, color="#2563eb", lw=1)
    if has_audio_track:
        ax1.set_title("Time-Domain Waveform (64,000 Float Samples)")
    else:
        ax1.set_title("Time-Domain Waveform (No Audio Stream: 64,000 Silent Zero Samples)")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim([-1.05, 1.05])
    ax1.grid(True, alpha=0.3)

    # Spectrogram (add eps to silent data to prevent log10(0) warning)
    spec_data = audio_np if np.any(audio_np != 0) else (audio_np + 1e-7)
    ax2.specgram(spec_data, Fs=16000, NFFT=512, noverlap=256, cmap="viridis")
    if has_audio_track:
        ax2.set_title("Acoustic Frequency Spectrogram (0 to 8,000 Hz)")
    else:
        ax2.set_title("Acoustic Frequency Spectrogram (Silent Video / Standardized Zero Floor)")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Frequency (Hz)")

    plt.tight_layout()
    audio_plot_path = out_path / "step4_audio_waveform.png"
    plt.savefig(str(audio_plot_path), dpi=150)
    plt.close()
    print(f"    -> Saved Audio Waveform & Spectrogram to: {audio_plot_path}")

    # -------------------------------------------------------------
    # 5. Build Academic HTML Presentation Dashboard with Step 3.5
    # -------------------------------------------------------------
    if not report:
        verdict_border = "#38bdf8"
        alert_title = "Preprocessing preview"
        alert_desc = "Run analysis to inspect the model scores for this video."
    elif report.uncertain:
        verdict_border = "#f59e0b"
        alert_title = "INCONCLUSIVE"
        alert_desc = escape(" ".join(report.warnings or []))
    else:
        verdict_border = "#ef4444" if report.prediction == "FAKE" else "#22c55e"
        alert_title = f"Model classification: {report.prediction}"
        alert_desc = (
            f"The model scored this video {report.fake_probability:.1%} fake "
            f"at a {report.threshold:.1%} cutoff. Frame scores are estimates."
        )

    rows_html = ""
    if extracted_frames:
        for f in extracted_frames:
            is_f = f.get("is_fake", False)
            f_idx = f.get("frame_index", 0)
            t_sec = f.get("timestamp_seconds", 0.0)
            verd = f.get("verdict", "REAL")
            risk = f.get("fake_pct", 0.0)
            reason = f.get("reason", "")
            box = f.get("box", {})
            box_str = f"L:{box.get('left',0)}% T:{box.get('top',0)}% W:{box.get('width',0)}% H:{box.get('height',0)}%" if box else "N/A"

            pill_bg = "rgba(239, 68, 68, 0.2)" if is_f else "rgba(34, 197, 94, 0.2)"
            pill_col = "#ef4444" if is_f else "#22c55e"
            pill_bd = "#ef4444" if is_f else "#22c55e"

            rows_html += f"""
            <tr>
                <td style="font-family: monospace; font-weight: bold; color: #f8fafc;">#{f_idx}</td>
                <td style="font-family: monospace; color: #94a3b8;">{t_sec:.2f}s</td>
                <td><span class="pill" style="background:{pill_bg}; color:{pill_col}; border:1px solid {pill_bd}; font-weight:bold;">{verd}</span></td>
                <td style="font-family: monospace; font-weight: bold; color:{pill_col};">{risk:.1f}%</td>
                <td style="color: #cbd5e1; font-size: 13px;">{reason} <br/><span style="font-size:11px; color:#64748b; font-family: monospace;">Detected BBox: {box_str}</span></td>
            </tr>
            """
    else:
        rows_html = '<tr><td colspan="5" style="text-align: center; color: #94a3b8; padding: 20px;">No frame classifications available.</td></tr>'

    verdict_badge_html = f'<strong style="color:{verdict_border}">{alert_title}</strong>' if report else ""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Deepfake Preprocessing Pipeline - Faculty Demo</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0b0f19; color: #f1f5f9; margin: 0; padding: 30px; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ background: linear-gradient(135deg, #1e293b, #0f172a); border-radius: 14px; padding: 28px; border-left: 6px solid {verdict_border}; box-shadow: 0 10px 25px rgba(0,0,0,0.5); margin-bottom: 25px; }}
        h1 {{ margin: 0 0 10px 0; font-size: 26px; color: #38bdf8; }}
        .step-card {{ background: #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 25px; border: 1px solid #334155; }}
        h2 {{ font-size: 20px; color: #f8fafc; margin-top: 0; display: flex; align-items: center; gap: 10px; }}
        .badge {{ background: #0284c7; color: white; padding: 4px 10px; border-radius: 6px; font-size: 13px; font-weight: bold; }}
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .code-box {{ background: #0f172a; border-radius: 8px; padding: 15px; font-family: Consolas, monospace; font-size: 13px; color: #38bdf8; border: 1px solid #1e293b; }}
        img {{ max-width: 100%; border-radius: 8px; border: 1px solid #475569; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 10px 14px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
        th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
        .pill {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <a href="/" style="float: right; background: #2563eb; color: #ffffff; padding: 8px 16px; border-radius: 8px; text-decoration: none; font-size: 13px; font-weight: 600; box-shadow: 0 4px 10px rgba(37,99,235,0.3); transition: all 0.2s;">⬅ Back to Forensic Dashboard</a>
        <h1>🔬 Deepfake Detection Preprocessing Architecture</h1>
        <p style="color: #94a3b8; margin: 0;">Interactive demonstration of data calibration, facial tracking, and acoustic demuxing before neural tensor ingestion.</p>
        <p style="margin: 8px 0 0 0; font-size: 13px; color: #cbd5e1;"><b>Video Analyzed:</b> {Path(video_path).name} &nbsp;|&nbsp; <b>Resolution:</b> {raw_frames[0].shape[1]}x{raw_frames[0].shape[0]} &nbsp;|&nbsp; <b>Duration:</b> {duration:.2f}s ({total_frames} frames)</p>
        {verdict_badge_html}
    </div>

    <!-- Step 1 & 2 -->
    <div class="step-card">
        <h2><span class="badge">STEP 1 & 2</span> Video Decoding & Face Tracking with 20% Margin</h2>
        <div class="grid-2">
            <div>
                <img src="step2_face_detection_comparison.jpg" alt="Face Detection with Margin">
                <p style="font-size: 13px; color: #94a3b8; margin-top: 8px;">
                    <b style="color: #38bdf8;">Blue Box:</b> Tight landmark bbox (cuts off jaw & hairline).<br/>
                    <b style="color: #4ade80;">Green Box:</b> 20% expanded margin crop (captures cut-lines & blending seams).
                </p>
            </div>
            <div>
                <p><b>How face crops are selected</b></p>
                <ul style="color: #cbd5e1; font-size: 14px; line-height: 1.6;">
                    <li>When MediaPipe finds a face in fewer than half the samples, YuNet checks the full sequence for smaller faces.</li>
                    <li>A 20% margin includes the area around the forehead and chin.</li>
                    <li>Frames without a detection use the full image and do not count toward face coverage.</li>
                </ul>
                <div class="code-box">
                    Frames Sampled: 16 uniformly spaced<br/>
                    Sampling Interval: ~{total_frames/16:.1f} frames apart<br/>
                    Samples with a face: {sum(d is not None for d in detections)} of {len(detections)}<br/>
                    Expansion Margin: 0.2 (20% on each side)
                </div>
            </div>
        </div>
    </div>

    <!-- Step 3 -->
    <div class="step-card">
        <h2><span class="badge">STEP 3</span> 16 Uniform Temporal Face Crops (Resized to 224x224 px)</h2>
        <p style="font-size: 13px; color: #94a3b8; margin-bottom: 12px;">Face crops extracted across the video timeline. Each crop is bounded with a forensic indicator: <span style="color:#22c55e; font-weight:bold;">Green = Authentic (Real)</span>, <span style="color:#ef4444; font-weight:bold;">Red = Manipulated (Fake)</span>.</p>
        <img src="step3_16_crops_montage.png" alt="16 Face Crops Montage">
        <table style="margin-top: 20px;">
            <tr><th>Parameter</th><th>Value</th><th>Technical Rationale for Faculty</th></tr>
            <tr><td><b>NUM_FRAMES</b></td><td><span class="pill" style="background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid #38bdf8;">16 Frames</span></td><td>Captures complete blink cycles (100–400ms) and head turns across full video span while staying within GPU VRAM limits.</td></tr>
            <tr><td><b>IMAGE_SIZE</b></td><td><span class="pill" style="background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid #38bdf8;">224 x 224 px</span></td><td>Matches pretrained Vision Transformer (ViT-Base) patch grid: 224 / 16 = 14 patches &rarr; 196 spatial tokens.</td></tr>
            <tr><td><b>Tensor Shape</b></td><td><span class="pill" style="background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid #38bdf8;">[16, 3, 224, 224]</span></td><td>Normalized with ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).</td></tr>
        </table>
    </div>

    <!-- Step 3.5: Per-Frame Forensic Face Tracking & Localization -->
    <div class="step-card">
        <h2><span class="badge" style="background: {verdict_border};">STEP 3.5</span> Per-Frame Deepfake Localization & Tracking</h2>
        <div style="background: {verdict_border}1f; border: 1px solid {verdict_border}; border-radius: 8px; padding: 16px; margin-bottom: 20px;">
            <h3 style="margin: 0 0 6px 0; font-size: 15px; color: {verdict_border}; font-weight: bold;">{alert_title}</h3>
            <p style="margin: 0; font-size: 13px; color: #cbd5e1; line-height: 1.5;">{alert_desc}</p>
        </div>
        <table>
            <thead>
                <tr>
                    <th style="width: 70px;">Frame #</th>
                    <th style="width: 90px;">Timestamp</th>
                    <th style="width: 100px;">Verdict</th>
                    <th style="width: 80px;">Risk %</th>
                    <th>Plain-English Forensic Explanation & Tracking Details</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>

    <!-- Step 4 -->
    <div class="step-card">
        <h2><span class="badge">STEP 4</span> Audio Standardization (16,000 Hz, 4.0 Seconds)</h2>
        <div class="grid-2">
            <div>
                <img src="step4_audio_waveform.png" alt="Audio Waveform & Spectrogram">
            </div>
            <div>
                <p><b>Why 16kHz & 4.0-Second Window?</b></p>
                <ul style="color: #cbd5e1; font-size: 14px; line-height: 1.6;">
                    <li><b>Wav2Vec 2.0 Compatibility:</b> Modern speech foundation models are strictly pretrained on 16 kHz audio. Feeding 44.1k/48k directly causes severe frequency distortion ($3\times$ speedup).</li>
                    <li><b>Nyquist Theorem:</b> 16 kHz sampling captures frequencies up to 8,000 Hz ($16000 / 2$), which covers 100% of human voice formants (F1–F4) while cutting file size by 66%.</li>
                    <li><b>Token Alignment:</b> 4.0 seconds @ 16 kHz = 64,000 samples &rarr; 200 Wav2Vec tokens, cleanly balancing the 16 visual tokens in Cross-Attention.</li>
                </ul>
                <div class="code-box">
                    Audio Sample Rate: 16,000 Hz (Mono PCM)<br/>
                    Audio Duration: 4.0 seconds (Center-cropped or Zero-padded)<br/>
                    Audio Tensor Shape: torch.Size([64000])<br/>
                    Acoustic Bandwidth: 0 to 8,000 Hz
                </div>
            </div>
        </div>
    </div>
</div>
</body>
</html>
"""

    html_path = out_path / "preprocessing_demo.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print("\n" + "=" * 65)
    print("           PREPROCESSING DEMO GENERATION COMPLETE!           ")
    print("=" * 65)
    print(f"[+] Output Directory: {out_path.resolve()}")
    print(f"[+] Interactive HTML: {html_path.resolve()}")
    print("=" * 65)
    return str(html_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Preprocessing Demonstration on any video.")
    parser.add_argument("--video", type=str, default="outputs/web_uploads/upload_9dbd9ae9.mp4",
                        help="Path to video file to demonstrate preprocessing on.")
    parser.add_argument("--output_dir", type=str, default="outputs/preprocessing_demo",
                        help="Folder to save visual demonstration artifacts.")
    args = parser.parse_args()
    run_preprocessing_demo(args.video, args.output_dir)
