# Fast training guide (Windows, RTX 3050A 4 GB)

Run all commands in PowerShell from the project folder, with the venv python.

## 0. One-time
- Back up the project / commit.
- Copy the files from the zip over the project (same as last time).
- Move the project OUT of OneDrive if you can (e.g. `C:\dev\deepfake-detection-framework`).
  OneDrive syncing 12 GB of cache files slows everything and can offload files.

## 1. (Strongly recommended) add real videos from other sources
Put 50-300 genuine clips (phone indoor/outdoor/low light, YouTube interviews,
WhatsApp-compressed) into `data\combined\real\`. Then build their cache
(existing files are skipped):

    .venv\Scripts\python.exe preprocess_cache.py --data_dir data\combined

Only use clips you have the right to use, with a visible face and speech.

## 2. Smoke test (~5 minutes) - do this first
    .venv\Scripts\python.exe extract_features.py --max_videos 30 --out_dir data\features_smoke
    .venv\Scripts\python.exe train_features.py --features data\features_smoke\features.pt --epochs 3 --out models\checkpoints\smoke.pt --report outputs\smoke_report.json

If this errors, send me the full error text.

## 3. Full feature extraction (the only slow step, run once)
    .venv\Scripts\python.exe extract_features.py --cache_dir data\combined_cache --out_dir data\features

Can be interrupted; continue with the same command plus `--resume`.
If you hit "CUDA out of memory", close other apps (browser, games) and retry.

## 4. DFDC metadata (prevents train/validation leakage)
Find `metadata.json` inside each downloaded `dfdc_train_part_*` folder
(or download just that small file from the Kaggle DFDC page).

## 5. Train (minutes)
    .venv\Scripts\python.exe train_features.py --features data\features\features.pt --metadata path\to\part_0\metadata.json --metadata path\to\part_1\metadata.json

Output: `models\checkpoints\best_model_v2.pt` (your old best_model.pt is NOT touched)
and `outputs\train_report.json`.

## 6. Read the result honestly
- "TEST SET" numbers come from videos never used for training or tuning.
- Compare "clean" vs "degraded" AUC: a big gap = fragile on compressed footage.
- Check "Recall per source": high `thb_fake` but low `other_fake` means the model
  may be recognising the data SOURCE, not forgery. Add more real sources (step 1).
- Equivalence check must show diff below 0.05.
- AUC around 0.5 = no skill. These numbers are still on YOUR data; test on videos
  you filmed yourself before trusting it.

## 7. Use the new model
    copy models\checkpoints\best_model.pt models\checkpoints\best_model_old.pt
    copy models\checkpoints\best_model_v2.pt models\checkpoints\best_model.pt

The app/predictor read the calibration temperature from the checkpoint automatically.
