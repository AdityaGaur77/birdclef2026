"""Inference: run trained SED folds over 60 s soundscapes -> 5 s window probs.

Used both for the test submission and (by pseudo_label.py) for the unlabeled
train_soundscapes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from data import SR, WINDOW_SAMPLES
from models import SEDModel
from utils import find_competition_dir, get_labels

N_WINDOWS = 12  # 60 s / 5 s


def _read_60s(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    n = N_WINDOWS * WINDOW_SAMPLES
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n].astype(np.float32)


def load_models(weight_paths, device):
    models, cfg, labels = [], None, None
    for wp in weight_paths:
        ckpt = torch.load(wp, map_location="cpu")
        cfg, labels = ckpt["cfg"], ckpt["labels"]
        m = SEDModel(
            backbone=cfg["backbone"], n_classes=len(labels), pretrained=False,
            n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], n_mels=cfg["n_mels"],
            f_min=cfg["f_min"], f_max=cfg["f_max"], spec_aug=False,
        )
        m.load_state_dict(ckpt["model"])
        m.to(device).eval()
        models.append(m)
    return models, cfg, labels


@torch.no_grad()
def predict_files(models, file_paths, device, batch_files: int = 8):
    """Returns (row_ids list, probs array [n_files*12, n_classes])."""
    row_ids, all_probs = [], []
    for start in range(0, len(file_paths), batch_files):
        batch = file_paths[start:start + batch_files]
        waves = np.stack([_read_60s(Path(p)) for p in batch])  # (b, 60s)
        b = len(batch)
        x = waves.reshape(b * N_WINDOWS, WINDOW_SAMPLES)
        xt = torch.from_numpy(x).to(device)
        probs = None
        for m in models:
            with torch.amp.autocast("cuda"):
                p = m(xt).float().cpu().numpy()
            probs = p if probs is None else probs + p
        probs /= len(models)
        all_probs.append(probs)
        for p in batch:
            stem = Path(p).stem
            row_ids.extend([f"{stem}_{t}" for t in range(5, 65, 5)])
    return row_ids, np.concatenate(all_probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", default="subm_sed_cnn.csv")
    ap.add_argument("--batch_files", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = find_competition_dir()
    labels = get_labels(base)

    test_dir = base / "test_soundscapes"
    files = sorted(test_dir.glob("*.ogg"))
    if not files:  # dry-run / commit without hidden test mounted
        files = sorted((base / "train_soundscapes").glob("*.ogg"))[:20]
        print(f"No hidden test mounted; dry-run on {len(files)} train soundscapes.")

    models, _, _ = load_models(args.weights, device)
    row_ids, probs = predict_files(models, files, device, args.batch_files)

    sub = pd.DataFrame(probs.astype(np.float32), columns=labels)
    sub.insert(0, "row_id", row_ids)
    sub.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {sub.shape}, range [{probs.min():.4f}, {probs.max():.4f}]")


if __name__ == "__main__":
    main()
