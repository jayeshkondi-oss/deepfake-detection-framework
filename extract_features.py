"""
extract_features.py  --  Stage 1 of fast training

Runs the FROZEN ViT and Wav2Vec2 once over every cached video and stores
the resulting feature vectors. Besides the clean video it also stores
several randomly DEGRADED copies (JPEG compression, blur, low light,
noise, low resolution, colour cast, horizontal flip, noisy audio), which
teaches the detector to cope with phone / WhatsApp / YouTube footage.

Because the backbones are frozen (same as train_balanced.py), training
the small head on these cached features is mathematically the same as
training the full model -- but takes minutes instead of hours.

Needs the cache produced by preprocess_cache.py (data/combined_cache).

Usage (GPU, ~4 GB VRAM is enough):
    python extract_features.py --cache_dir data/combined_cache --out_dir data/features
    python extract_features.py --max_videos 10          # quick smoke test
    python extract_features.py --resume                 # continue after an interruption

Then:
    python train_features.py --features data/features/features.pt
"""

import argparse
import contextlib
import time
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))

from deepfake.data.degradations import (
    degrade_audio,
    degrade_frames,
    describe_chain,
    sample_chain,
)
from deepfake.models.deepfake_detector import DeepfakeDetector

LABELS = {"real": 0, "fake": 1}


def select_files(cache_dir, max_videos):
    files = []
    for label_name, label in LABELS.items():
        found = sorted((cache_dir / label_name).glob("*.pt"))
        # ponytail: ff_ copies are identical in this cache; compare content if future datasets reuse these names.
        # Manual user uploads have no verified label provenance.
        found = [f for f in found if not (
            f.name.startswith("user_ai_upload_") or
            (f.name.startswith("ff_") and f.with_name("dfdc_" + f.name[3:]).exists())
        )]
        if max_videos:
            found = found[:max_videos]
        files += [(f, label_name, label) for f in found]
    return files


def frames_to_uint8(frames: torch.Tensor) -> np.ndarray:
    """Normalised [T,3,H,W] (mean .5 / std .5) -> uint8 [T,H,W,3]."""
    x = (frames.float() * 0.5 + 0.5).clamp(0, 1)
    return (x.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)


def uint8_to_frames(arr: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0
    return (x.permute(0, 3, 1, 2) - 0.5) / 0.5


@torch.no_grad()
def encode(model, frames, audio, device, fp16):
    """frames [T,3,H,W], audio [S] -> (vis [T,768] fp16, aud [768] fp16) on CPU."""
    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if (fp16 and device == "cuda")
        else contextlib.nullcontext()
    )
    with ctx:
        vis = model.visual_encoder(frames.to(device))
        aud = model.audio_encoder(audio.to(device).unsqueeze(0))
    return vis.float().cpu().half(), aud.float().cpu().reshape(-1).half()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="data/combined_cache")
    p.add_argument("--out_dir", default="data/features")
    p.add_argument("--variants", type=int, default=6,
                   help="Total variants per video: 1 clean + (N-1) degraded.")
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_videos", type=int, default=None, help="Per class (smoke test).")
    p.add_argument("--fp16", action="store_true",
                   help="Faster, but features differ very slightly from fp32 inference.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir, out_dir = Path(args.cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / "features_partial.pt"
    if args.variants < 1:
        raise SystemExit("--variants must be >= 1")

    files = select_files(cache_dir, args.max_videos)
    if not files:
        raise SystemExit(f"No .pt files found under {cache_dir}/real and /fake.")
    print(f"Device: {device} | videos: {len(files)} | variants per video: {args.variants}")

    print("Loading frozen ViT + Wav2Vec2 ...")
    model = DeepfakeDetector(
        pretrained=True, freeze_visual_backbone=True, freeze_audio_backbone=True
    ).to(device).eval()

    results = {}
    if args.resume and partial_path.exists():
        results = torch.load(partial_path, map_location="cpu", weights_only=False)
        print(f"Resuming: {len(results)} videos already done.")

    rng = np.random.default_rng(args.seed)
    audio_samples = None
    errors, start, done_now = 0, time.time(), 0

    for n, (path, label_name, label) in enumerate(files, 1):
        key = f"{label_name}/{path.stem}"
        if key in results:
            continue
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
            frames = data["frames"].float()
            audio = data["audio"].float().reshape(-1)
            if frames.shape[0] != args.num_frames:
                idx = np.linspace(0, frames.shape[0] - 1, args.num_frames).round().astype(int)
                frames = frames[idx]
            audio_samples = audio.numel()

            vis_list, aud_list, descs = [], [], []
            for v in range(args.variants):
                if v == 0:
                    f, a, desc = frames, audio, "clean"
                else:
                    chain = sample_chain(rng)
                    u8 = degrade_frames(frames_to_uint8(frames), chain, rng)
                    flipped = rng.random() < 0.5
                    if flipped:
                        u8 = u8[:, :, ::-1, :]
                    f = uint8_to_frames(u8)
                    if rng.random() < 0.7:
                        a = torch.from_numpy(degrade_audio(audio.numpy(), rng))
                        desc = describe_chain(chain) + "+audio_noise"
                    else:
                        a, desc = audio, describe_chain(chain)
                    if flipped:
                        desc += "+flip"
                vis, aud = encode(model, f, a, device, args.fp16)
                vis_list.append(vis)
                aud_list.append(aud)
                descs.append(desc)

            results[key] = {
                "vis": torch.stack(vis_list),   # [V, T, 768]
                "aud": torch.stack(aud_list),   # [V, 768]
                "label": label,
                "name": path.stem,
                "chains": descs,
            }
            done_now += 1
        except Exception as exc:  # keep going; report at the end
            errors += 1
            print(f"[!] Skipped {key}: {exc}")

        if done_now and done_now % 25 == 0:
            rate = (time.time() - start) / done_now
            print(f"  {n}/{len(files)} videos | {rate:.2f}s/video | "
                  f"ETA {rate * (len(files) - n) / 60:.1f} min")
        if done_now and done_now % 100 == 0:
            torch.save(results, partial_path)

    if not results:
        raise SystemExit("No features were extracted.")

    keys = sorted(results.keys())
    with torch.no_grad():
        silent = torch.zeros(1, audio_samples or 64000, device=device)
        zero_audio = model.audio_encoder(silent).float().cpu().reshape(-1).half()

    out = {
        "vis": torch.stack([results[k]["vis"] for k in keys], dim=1),   # [V, N, T, 768]
        "aud": torch.stack([results[k]["aud"] for k in keys], dim=1),   # [V, N, 768]
        "labels": [results[k]["label"] for k in keys],
        "names": [results[k]["name"] for k in keys],
        "chains": [results[k]["chains"] for k in keys],
        "zero_audio": zero_audio,
        "num_variants": args.variants,
        "audio_samples": audio_samples,
        "fp16": bool(args.fp16),
    }
    final_path = out_dir / "features.pt"
    torch.save(out, final_path)
    if partial_path.exists():
        partial_path.unlink()

    n_fake = sum(out["labels"])
    print(f"\nSaved {final_path}")
    print(f"Videos: {len(keys)} (real {len(keys) - n_fake}, fake {n_fake}) | "
          f"variants: {args.variants} | errors: {errors}")


if __name__ == "__main__":
    main()

