"""Generate in-domain pseudo-labels for the UNLABELED train_soundscapes.

Run round-1 fold weights over every 5 s window of the unlabeled soundscapes
(those without a row in train_soundscapes_labels.csv). Optionally average with
an existing strong submission CSV (e.g. your 0.950 ensemble restricted to the
train_soundscapes rows it covers) to sharpen the labels. Keep windows whose top
class clears `--pos_thr`; emit a CSV consumable by train.py round 2.

This is the single biggest lever: train_soundscapes share recording sites with
the hidden test, so confident pseudo-labels teach the model the exact domain.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import build_soundscape_windows
from infer import load_models, predict_files
from utils import find_competition_dir, get_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", default="pseudo_windows.csv")
    ap.add_argument("--pos_thr", type=float, default=0.5, help="keep a class if prob >= thr")
    ap.add_argument("--min_top", type=float, default=0.6,
                    help="drop windows whose max prob < this (likely empty/uncertain)")
    ap.add_argument("--max_per_window", type=int, default=3)
    ap.add_argument("--blend_csv", default=None,
                    help="optional strong submission to average in (row_id-aligned)")
    ap.add_argument("--blend_w", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = find_competition_dir()
    labels = get_labels(base)

    labeled = set(build_soundscape_windows(base)["filename"].unique())
    all_files = sorted((base / "train_soundscapes").glob("*.ogg"))
    unlabeled = [f for f in all_files if f.name not in labeled]
    print(f"Unlabeled soundscapes: {len(unlabeled)} / {len(all_files)}")
    if not unlabeled:
        print("Nothing to pseudo-label.")
        return

    models, _, _ = load_models(args.weights, device)
    row_ids, probs = predict_files(models, unlabeled, device)

    if args.blend_csv and Path(args.blend_csv).exists():
        ext = pd.read_csv(args.blend_csv).set_index("row_id")
        ext = ext.reindex(row_ids)[labels]
        if ext.notna().all(axis=1).any():
            mask = ext.notna().all(axis=1).to_numpy()
            ext_arr = np.nan_to_num(ext.to_numpy(np.float32))
            probs[mask] = (1 - args.blend_w) * probs[mask] + args.blend_w * ext_arr[mask]
            print(f"Blended external submission on {int(mask.sum())} rows")

    rows = []
    top = probs.max(axis=1)
    for i, rid in enumerate(row_ids):
        if top[i] < args.min_top:
            continue
        order = np.argsort(-probs[i])[: args.max_per_window]
        keep = [labels[j] for j in order if probs[i, j] >= args.pos_thr]
        if not keep:
            continue
        fname = "_".join(rid.split("_")[:-1]) + ".ogg"
        end_sec = int(rid.split("_")[-1])
        rows.append({"filename": fname, "start_sec": end_sec - 5, "label_list": ";".join(keep)})

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(out)} confident windows "
          f"({len(out) / max(len(row_ids),1):.1%} of {len(row_ids)})")


if __name__ == "__main__":
    main()
