---
title: X Deepvision
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
app_file: gradio_app.py
short_description: Multi-modal ViT + Wav2Vec2 Deepfake Detector & XAI
models:
  - google/vit-base-patch16-224
  - facebook/wav2vec2-base
pinned: false
license: mit
---

# Multi-Modal Deepfake Detection Framework (X Deepvision)

The detector estimates manipulation from video frames and audio. For the web app, Gradio and CLI, at least 8 of 16 samples must contain a face crop measuring at least 96 pixels on each side before resizing. This is a provisional quality check. With insufficient face detail, the result is **INCONCLUSIVE** and the classifier skips scoring.

## Core Architecture
- **Vision Backbone**: Pretrained Vision Transformer (ViT-Base/16) for spatial patch attention.
- **Audio Backbone**: Meta Wav2Vec 2.0 for phoneme-level acoustic frequency modeling.
- **Cross-Modal Attention Fusion**: Bidirectional cross-attention aligning visual facial speech movements with voice spectrograms.
- **Temporal Transformer**: Sequence aggregation across 16 uniformly sampled video frames.
- **Explainability (XAI)**:
  - 14×14 patch attention rollout heatmap.
  - Per-frame manipulation timeline localization.
  - Acoustic cross-modal synchronization spectrogram.
  - MediaPipe face detection with 20% crop margins. If fewer than half the samples have detections, the full sequence is checked with [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) ([MIT license](models/yunet/LICENSE)).
