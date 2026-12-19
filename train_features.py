"""
train_features.py  --  Stage 2 of fast training

Trains the detector's small head (temporal transformer + cross-attention
fusion + classifier) on the cached features from extract_features.py.
The ViT and Wav2Vec2 backbones stay frozen, exactly as in train_balanced.py.

What this does differently from the old training:
  * Leakage-safe split: a real video and all fakes made from it stay in the
    same split (pass the DFDC metadata.json files with --metadata).
  * Every epoch each video is shown in a random variant: clean, or degraded
    (compression / blur / low light / noise / flip), so the model must work
    on phone and YouTube-style footage.
  * Audio dropout: the model also learns to decide WITHOUT audio, so speech
    (or its absence) cannot become a shortcut.
  * Three-way split (train / validation / test). The test set is touched
    once, at the end.
  * Probabilities are calibrated (temperature scaling) on the validation set,
    and the temperature is stored inside the checkpoint.
  * Honest report: accuracy / AUC on clean AND degraded test videos, plus
    recall per data source.

Usage:
    python train_features.py --features data/features/features.pt \
        --metadata path/to/dfdc_train_part_0/metadata.json
    (repeat --metadata for each DFDC part; it is optional but recommended)

Output: models/checkpoints/best_model_v2.pt (does NOT overwrite best_model.pt)
"""

import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "src"))

from deepfake.models.deepfake_detector import DeepfakeDetector
from deepfake.training.feature_utils import (
    apply_temperature_array,
    best_threshold,
    binary_metrics,
    build_groups,
    fit_temperature,
    group_split,
    nll,
    roc_auc,
    source_of,
)


def head_forward(model, vis, aud):
    """Same computation as DeepfakeDetector.forward, starting from cached features."""
    temporal = model.temporal_transformer(vis)                      # [B, 768]
    fused = model.fusion(temporal.unsqueeze(1), aud.unsqueeze(1))   # [B, 1, 768]
    return model.classifier(fused)                                  # [B, 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="data/features/features.pt")
    p.add_argument("--metadata", action="append", default=[],
                   help="DFDC metadata.json (repeatable) used to group fakes with their original.")
    p.add_argument("--out", default="models/checkpoints/best_model_v2.pt")
    p.add_argument("--report", default="outputs/train_report.json")
    p.add_argument("--init_from", default=None, help="Optional checkpoint to start the head from.")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--audio_dropout", type=float, default=0.3)
    p.add_argument("--p_clean", type=float, default=0.3,
                   help="Chance that a training sample uses the clean variant.")
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify_cache_dir", default="data/combined_cache",
                   help="Used for a one-video check that cached features == real model.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ------------------------------------------------------------------ data
    data = torch.load(args.features, map_location="cpu", weights_only=False)
    labels = np.array(data["labels"])
    names = data["names"]
    V, N = data["vis"].shape[0], data["vis"].shape[1]
    print(f"Loaded {N} videos x {V} variants "
          f"(real {int((labels == 0).sum())}, fake {int((labels == 1).sum())})")

    vis_all = data["vis"].to(device)                 # fp16 [V, N, T, 768]
    aud_all = data["aud"].to(device)                 # fp16 [V, N, 768]
    zero_aud = data["zero_audio"].to(device).float()
    labels_t = torch.as_tensor(labels, device=device)

    groups = build_groups(names, args.metadata)
    if not args.metadata:
        print("[!] No --metadata given: related DFDC videos may be split across "
              "train/val/test, which inflates scores. Pass the metadata.json files.")
    n_groups = len(set(groups))
    print(f"Groups: {n_groups} (videos per group avg {N / n_groups:.2f})")

    train_idx, val_idx, test_idx = group_split(labels, groups, seed=args.seed)
    sources = np.array([source_of(n, int(l)) for n, l in zip(names, labels)])
    for split_name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        counts = {s: int((sources[idx] == s).sum()) for s in sorted(set(sources))}
        print(f"  {split_name:5s}: {len(idx):4d} videos  {counts}")

    train_t = torch.as_tensor(train_idx, device=device)
    val_t = torch.as_tensor(val_idx, device=device)
    test_t = torch.as_tensor(test_idx, device=device)

    # ----------------------------------------------------------------- model
    model = DeepfakeDetector(
        pretrained=True, freeze_visual_backbone=True, freeze_audio_backbone=True
    )
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Initialised from {args.init_from}")
    head_modules = {
        "temporal_transformer": model.temporal_transformer,
        "fusion": model.fusion,
        "classifier": model.classifier,
    }
    for m in head_modules.values():
        m.to(device)
    params = [q for m in head_modules.values() for q in m.parameters()]
    print(f"Trainable head parameters: {sum(q.numel() for q in params):,}")

    def set_mode(train: bool):
        for m in head_modules.values():
            m.train(train)

    n_train_real = int((labels[train_idx] == 0).sum())
    n_train_fake = len(train_idx) - n_train_real
    class_w = torch.tensor(
        [len(train_idx) / (2 * n_train_real), len(train_idx) / (2 * n_train_fake)],
        device=device, dtype=torch.float32,
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def predict_blend(idx_t, variant):
        """Fake probability = mean of (audio+video) and (video-only), as in the app."""
        set_mode(False)
        out = []
        for s in range(0, len(idx_t), 256):
            b = idx_t[s : s + 256]
            vis = vis_all[variant, b].float()
            aud = aud_all[variant, b].float()
            p_av = F.softmax(head_forward(model, vis, aud), dim=1)[:, 1]
            p_v = F.softmax(
                head_forward(model, vis, zero_aud.unsqueeze(0).expand(len(b), -1)), dim=1
            )[:, 1]
            out.append(0.5 * (p_av + p_v))
        return torch.cat(out).cpu().numpy()

    def pooled(idx_t, idx_np, variants):
        probs = np.concatenate([predict_blend(idx_t, v) for v in variants])
        labs = np.concatenate([labels[idx_np] for _ in variants])
        return probs, labs

    # -------------------------------------------------------------- training
    history = {"train_loss": [], "val_auc": [], "val_nll": []}
    best = {"auc": -1.0, "nll": float("inf"), "epoch": 0, "state": None}
    bad_epochs = 0
    all_variants = list(range(V))
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        set_mode(True)
        perm = torch.randperm(len(train_t), device=device)
        running, batches = 0.0, 0
        for s in range(0, len(train_t), args.batch_size):
            b = train_t[perm[s : s + args.batch_size]]
            if V > 1:
                v = torch.randint(1, V, (len(b),), device=device)
                v = torch.where(torch.rand(len(b), device=device) < args.p_clean,
                                torch.zeros_like(v), v)
            else:
                v = torch.zeros(len(b), dtype=torch.long, device=device)
            vis = vis_all[v, b].float()
            aud = aud_all[v, b].float()
            drop = torch.rand(len(b), device=device) < args.audio_dropout
            aud = torch.where(drop.unsqueeze(1), zero_aud.unsqueeze(0).expand_as(aud), aud)

            logits = head_forward(model, vis, aud)
            loss = F.cross_entropy(
                logits, labels_t[b], weight=class_w, label_smoothing=args.label_smoothing
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            running += float(loss.item())
            batches += 1
        scheduler.step()

        probs, labs = pooled(val_t, val_idx, all_variants)
        v_auc, v_nll = roc_auc(probs, labs), nll(probs, labs)
        history["train_loss"].append(running / max(batches, 1))
        history["val_auc"].append(v_auc)
        history["val_nll"].append(v_nll)

        improved = v_auc > best["auc"] + 1e-4
        if improved:
            best.update(
                auc=v_auc, nll=v_nll, epoch=epoch,
                state={k: {n: t.detach().cpu().clone() for n, t in m.state_dict().items()}
                       for k, m in head_modules.items()},
            )
            bad_epochs = 0
        else:
            bad_epochs += 1
        print(f"Epoch {epoch:3d}/{args.epochs} | train loss {history['train_loss'][-1]:.4f} | "
              f"val AUC {v_auc:.4f} | val NLL {v_nll:.4f}{'  *best*' if improved else ''}")
        if bad_epochs >= args.patience:
            print(f"Early stopping (no improvement for {args.patience} epochs).")
            break

    print(f"Training took {time.time() - t0:.0f}s. Best epoch {best['epoch']} "
          f"(val AUC {best['auc']:.4f}).")
    for k, m in head_modules.items():
        m.load_state_dict(best["state"][k])

    # ------------------------------------------- calibration on validation
    val_probs, val_labs = pooled(val_t, val_idx, all_variants)
    temperature = fit_temperature(val_probs, val_labs)
    val_cal = apply_temperature_array(val_probs, temperature)
    threshold = best_threshold(val_cal, val_labs)
    print(f"\nCalibration: temperature {temperature:.3f} "
          f"(val NLL {nll(val_probs, val_labs):.4f} -> {nll(val_cal, val_labs):.4f}); "
          f"balanced-accuracy-optimal threshold on validation: {threshold:.2f}")

    # -------------------------------------------------- final test evaluation
    report = {"temperature": temperature, "suggested_threshold": threshold,
              "best_epoch": best["epoch"], "n_videos": int(N), "variants": int(V),
              "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
              "grouped_by_metadata": bool(args.metadata), "test": {}}

    def evaluate(tag, variants):
        probs, labs = pooled(test_t, test_idx, variants)
        cal = apply_temperature_array(probs, temperature)
        res = {"at_0.5": binary_metrics(cal, labs, 0.5),
               f"at_{threshold:.2f}": binary_metrics(cal, labs, threshold)}
        report["test"][tag] = res
        m = res["at_0.5"]
        print(f"  {tag:18s} AUC {m['auc']:.3f} | acc {m['accuracy']:.3f} | "
              f"real recall {m['recall_real']:.3f} | fake recall {m['recall_fake']:.3f}  (n={m['n']})")

    print("\nTEST SET (never used for training, early stopping or calibration):")
    evaluate("clean videos", [0])
    if V > 1:
        evaluate("degraded videos", list(range(1, V)))
    evaluate("all variants", all_variants)

    print("\n  Recall per source on clean test videos (threshold 0.5):")
    probs0 = apply_temperature_array(predict_blend(test_t, 0), temperature)
    report["test"]["per_source"] = {}
    for src in sorted(set(sources)):
        sel = sources[test_idx] == src
        if not sel.any():
            continue
        correct = (probs0[sel] < 0.5) if src == "real" else (probs0[sel] >= 0.5)
        report["test"]["per_source"][src] = {"n": int(sel.sum()), "recall": float(correct.mean())}
        print(f"    {src:11s} n={int(sel.sum()):3d}  recall {correct.mean():.3f}")
    print("  NOTE: all real videos come from DFDC while 'thb_fake' videos come from another "
          "source. High 'thb_fake' recall with weak 'other_fake' recall can mean the model "
          "learned the source, not forgery. Add real videos from other sources to fix this.")

    # --------- check: cached-feature path == real end-to-end model (1 video)
    try:
        i = int(test_idx[0])
        path = Path(args.verify_cache_dir) / ("fake" if labels[i] else "real") / f"{names[i]}.pt"
        if path.exists():
            d = torch.load(path, map_location="cpu", weights_only=False)
            frames = d["frames"].float()
            if frames.shape[0] != vis_all.shape[2]:
                sel = np.linspace(0, frames.shape[0] - 1, vis_all.shape[2]).round().astype(int)
                frames = frames[sel]
            model.to(device).eval()
            with torch.no_grad():
                p_full = F.softmax(
                    model(frames.unsqueeze(0).to(device),
                          d["audio"].float().reshape(1, -1).to(device)), dim=1)[0, 1].item()
                p_cached = F.softmax(
                    head_forward(model, vis_all[0, i].float().unsqueeze(0),
                                 aud_all[0, i].float().unsqueeze(0)), dim=1)[0, 1].item()
            diff = abs(p_full - p_cached)
            print(f"\nEquivalence check on '{names[i]}': full model {p_full:.4f} vs "
                  f"cached features {p_cached:.4f} (diff {diff:.4f})")
            if diff > 0.05:
                print("[!] Large difference: do not trust this checkpoint until this is explained.")
        else:
            print(f"\n[i] Skipped equivalence check ({path} not found).")
    except Exception as exc:
        print(f"[!] Equivalence check failed to run: {exc}")

    # ------------------------------------------------------------------ save
    model.cpu()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": best["epoch"],
            "model_state_dict": model.state_dict(),
            "best_val_loss": best["nll"],
            "history": history,
            "calibration_temperature": temperature,
            "suggested_threshold": threshold,
            "test_metrics": report["test"],
            "trained_with": "cached-features (train_features.py)",
        },
        out_path,
    )
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint: {out_path}")
    print(f"Saved report    : {args.report}")
    print("To use it: back up models/checkpoints/best_model.pt, then copy best_model_v2.pt "
          "over it (or point the app at the new file).")


if __name__ == "__main__":
    main()
