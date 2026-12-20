"""
app.py - Production Web Server for Multimodal Deepfake Detection & Forensic Explainability (XAI)
Runs FastAPI with an integrated responsive forensic dashboard.
"""

import os
import sys
import uuid
import base64
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add src to python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
from deepfake.inference.predictor import DeepfakePredictor

app = FastAPI(
    title="DeepForensics AI",
    description="Multi-Modal Deepfake Detection & Explainability Web Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("outputs/web_uploads")
REPORTS_DIR = Path("outputs/web_reports")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Global predictor instance
predictor: Optional[DeepfakePredictor] = None
device_name = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = Path("models/checkpoints/best_model.pt")

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
KEEP_FILES_SECONDS = int(os.environ.get("KEEP_FILES_SECONDS", "3600"))
# Leave unset to use the temperature stored inside the checkpoint.
_ct = os.environ.get("CALIBRATION_TEMPERATURE")
CALIBRATION_TEMPERATURE = float(_ct) if _ct else None
# An untrained classifier head gives meaningless answers. Refuse to serve it
# unless explicitly allowed (e.g. for UI development).
ALLOW_UNTRAINED = os.environ.get("ALLOW_UNTRAINED", "0") == "1"
# The extra "preprocessing demo" export re-processes every upload; off by default.
ENABLE_PREPROCESSING_DEMO = os.environ.get("ENABLE_PREPROCESSING_DEMO", "0") == "1"

# The model, explainers and hooks are shared state: one inference at a time.
_predict_lock = threading.Lock()


def _cleanup_old_files():
    """Delete uploads/reports older than KEEP_FILES_SECONDS (privacy + disk)."""
    cutoff = time.time() - KEEP_FILES_SECONDS
    for base in (UPLOAD_DIR, REPORTS_DIR):
        for item in base.iterdir():
            try:
                if item.stat().st_mtime < cutoff:
                    shutil.rmtree(item) if item.is_dir() else item.unlink()
            except OSError:
                pass


@app.on_event("startup")
def load_model():
    global predictor
    print(f"[*] Initializing DeepForensics predictor on {device_name}...")

    # Cloud PaaS automatic model download if checkpoint doesn't exist locally
    if not checkpoint_path.exists():
        model_url = os.environ.get("MODEL_URL")
        if model_url:
            print(f"[*] Downloading model checkpoint from MODEL_URL: {model_url}...")
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            import urllib.request
            urllib.request.urlretrieve(model_url, str(checkpoint_path))
            print(f"[+] Download complete: {checkpoint_path.stat().st_size / (1024*1024):.1f} MB")
        else:
            print(f"[!] Notice: No checkpoint found at {checkpoint_path}. Falling back to pretrained foundation backbones.")

    ckpt = checkpoint_path if checkpoint_path.exists() else None
    predictor = DeepfakePredictor(
        checkpoint_path=ckpt,
        device=device_name,
        num_frames=16,
        face_margin=0.2,
        pretrained=False if ckpt else True,
        fake_threshold=0.50,
        calibration_temperature=CALIBRATION_TEMPERATURE,
    )
    print("[+] Model loaded successfully and ready for inference!")


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "device": device_name,
        "checkpoint_present": checkpoint_path.exists(),
        "serving_allowed": checkpoint_path.exists() or ALLOW_UNTRAINED,
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
def serve_index():
    with open("src/deepfake/web/templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/predict")
def predict_video(
    video: UploadFile = File(...),
    threshold: float = Form(0.50)
):
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is still loading...")
    if not checkpoint_path.exists() and not ALLOW_UNTRAINED:
        raise HTTPException(
            status_code=503,
            detail="No trained model checkpoint is installed, so results would be "
                   "meaningless. Set MODEL_URL to your trained best_model.pt.",
        )
    if not 0.05 <= float(threshold) <= 0.95:
        raise HTTPException(status_code=400, detail="threshold must be between 0.05 and 0.95")

    _cleanup_old_files()
    req_id = str(uuid.uuid4())[:8]
    ext = Path(video.filename).suffix.lower()
    ext = ext if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"} else ".mp4"
    
    saved_video_path = UPLOAD_DIR / f"upload_{req_id}{ext}"
    vis_dir = REPORTS_DIR / req_id
    vis_dir.mkdir(parents=True, exist_ok=True)

    try:
        written = 0
        with open(saved_video_path, "wb") as buffer:
            while chunk := video.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video is larger than the {MAX_UPLOAD_MB} MB limit.",
                    )
                buffer.write(chunk)

        # Run inference and explanations (threshold is per request, not global)
        with _predict_lock:
            report = predictor.predict(
                video_path=saved_video_path,
                require_usable_faces=True,
                compute_explanations=True,
                save_visualizations_dir=vis_dir,
                threshold=float(threshold),
            )

        # Generate HTML report
        html_report_path = vis_dir / "report.html"
        report.generate_html_report(str(html_report_path))

        result = {
            "request_id": req_id,
            "filename": video.filename,
            "prediction": "INCONCLUSIVE" if report.uncertain else report.prediction,
            "is_fake": None if report.uncertain else report.prediction == "FAKE",
            "uncertain": bool(report.uncertain),
            "warnings": report.warnings or [],
            "fake_probability": report.fake_probability,
            "threshold": float(threshold),
            "threshold_pct": round(float(threshold) * 100, 1),
            "report_download_url": f"/api/report/{req_id}",
        }
        if report.fake_probability is None:
            return JSONResponse(content={
                **result,
                "real_probability": None, "fake_pct": None, "real_pct": None,
                "temporal_dynamics": {"face_boxes": report.face_boxes},
            })

        # Automatically update preprocessing artifacts for live analysis & faculty demonstration
        try:
            if not ENABLE_PREPROCESSING_DEMO:
                raise ImportError("preprocessing demo disabled")
            from demo_preprocessing import run_preprocessing_demo
            try:
                run_preprocessing_demo(str(saved_video_path), str(vis_dir / "preprocessing"), report=report)
            except Exception as pe:
                print(f"[!] Warning: Preprocessing report export failed: {pe}")

            try:
                run_preprocessing_demo(str(saved_video_path), "outputs/preprocessing_demo", report=report)
            except Exception as pe:
                print(f"[!] Warning: Global preprocessing demo export failed: {pe}")
        except Exception as pe:
            if ENABLE_PREPROCESSING_DEMO:
                print(f"[!] Warning: Preprocessing import failed: {pe}")

        # Encode visualizations as base64 for direct browser rendering
        vp = report.visualization_paths or {}
        b64 = {
            k: base64.b64encode(Path(vp[k]).read_bytes()).decode()
            if vp.get(k) and Path(vp[k]).exists() else ""
            for k in ["visual_attention", "audio_attention", "temporal_timeline"]
        }

        fd = report.forensic_data


        response_data = {
            **result,
            "real_probability": 1.0 - report.fake_probability,
            "fake_pct": round(report.fake_probability * 100, 2),
            "real_pct": round((1.0 - report.fake_probability) * 100, 2),
            "suspicious_segments": report.suspicious_segments or [],
            "raw_model_probability": report.raw_model_probability,
            "verdict_comparison": (
                f"Fake Score {round(report.fake_probability * 100, 1)}% > Threshold {round(float(threshold) * 100, 1)}%"
                if report.prediction == "FAKE" else
                f"Fake Score {round(report.fake_probability * 100, 1)}% < Threshold {round(float(threshold) * 100, 1)}%"
            ),
            "simple_reasons": fd.simple_reasons if (fd and fd.simple_reasons) else [],
            "executive_summary": fd.human_understandable_summary if fd else "",
            "forensic_indicators": fd.forensic_indicators if fd else [],
            "anatomical_saliency": {
                "boundary_pct": round(fd.boundary_saliency_pct, 1) if fd else 0,
                "ocular_pct": round(fd.ocular_saliency_pct, 1) if fd else 0,
                "perioral_pct": round(fd.perioral_saliency_pct, 1) if fd else 0,
                "midface_pct": round(fd.midface_saliency_pct, 1) if fd else 0,
                "primary_region": fd.primary_focus_region if fd else "N/A",
            },
            "texture_and_frequency": {
                "texture_coherence_score": round(fd.texture_coherence_score, 1) if fd else 0,
                "laplacian_variance": round(fd.laplacian_variance, 1) if fd else 0,
                "high_frequency_ratio": round(fd.high_frequency_ratio, 3) if fd else 0,
                "has_generative_smoothing": bool(fd.has_generative_smoothing) if fd else False,
            },
            "video_url": f"/api/video/{req_id}",
            "temporal_dynamics": {
                "stability_score": round(fd.temporal_stability_score, 1) if fd else 0,
                "frame_variance": round(fd.frame_variance, 2) if fd else 0,
                "peak_timestamp_seconds": round(fd.peak_timestamp_seconds, 2) if fd else 0,
                "peak_frame_score_pct": round(fd.peak_frame_score_pct, 1) if fd else 0,
                "frame_probabilities": [round(p * 100, 1) for p in report.fake_probability_per_frame],
                "frame_times_seconds": [round(t, 2) for t in (report.frame_times_seconds or [])],
                "face_boxes": report.face_boxes if report.face_boxes else [],
            },
            "visualizations": {
                "visual_attention_b64": b64["visual_attention"],
                "audio_attention_b64": b64["audio_attention"],
                "temporal_timeline_b64": b64["temporal_timeline"],
            },
            "extracted_frames": getattr(report, "extracted_frames", None) or [],
            "fake_frame_indices": [f["frame_index"] for f in (getattr(report, "extracted_frames", None) or []) if f.get("is_fake")],
            "fake_frames_summary": (
                "Time ranges scored as fake by the model: " + "; ".join(
                    f"{g['start_seconds']:.1f}s-{g['end_seconds']:.1f}s "
                    f"(peak {g['peak_probability'] * 100:.0f}%)"
                    for g in (report.suspicious_segments or [])
                ) + "."
                if report.suspicious_segments
                else "No sampled frame scored above the threshold."
            ),
        }

        return JSONResponse(content=response_data)

    except HTTPException:
        saved_video_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        saved_video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/video/{req_id}")
def stream_uploaded_video(req_id: str):
    matches = list(UPLOAD_DIR.glob(f"upload_{req_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video not found.")
    video_path = matches[0]
    return FileResponse(path=video_path, media_type="video/mp4")


@app.get("/api/report/{req_id}")
def download_html_report(req_id: str):
    report_file = REPORTS_DIR / req_id / "report.html"
    if not report_file.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(
        path=report_file,
        filename=f"deepfake_forensic_report_{req_id}.html",
        media_type="text/html"
    )


# Faculty Demonstration Route
Path("outputs/preprocessing_demo").mkdir(parents=True, exist_ok=True)
app.mount(
    "/preprocessing-demo-files",
    StaticFiles(directory="outputs/preprocessing_demo"),
    name="preprocessing_demo_files"
)

@app.get("/preprocessing-demo", response_class=HTMLResponse)
def serve_preprocessing_demo():
    demo_file = Path("outputs/preprocessing_demo/preprocessing_demo.html")
    if not demo_file.exists():
        raise HTTPException(status_code=404, detail="Preprocessing demo not generated. Run demo_preprocessing.py first.")
    with open(demo_file, "r", encoding="utf-8") as f:
        # replace relative img paths with mounted static path
        content = f.read()
        content = content.replace('src="step', 'src="/preprocessing-demo-files/step')
        return content


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"[+] Starting DeepForensics Web Server on http://0.0.0.0:{port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
