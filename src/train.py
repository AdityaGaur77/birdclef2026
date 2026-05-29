"""Train the SED CNN with soundscape-grouped CV.

train_audio is used in full every fold; the labeled train_soundscapes are split
5-way with GroupKFold and used as the in-domain validation set (scored with the
competition metric). Optionally mixes in a pseudo-label CSV for round 2.

Example (Kaggle, 2xT4):
    python src/train.py --config configs/sed_b0.yaml --fold 0
    # ... folds 1-4, then collect weights into a Kaggle dataset.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import GroupKFold
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from data import (
    SoundscapeWindowDataset,
    TrainAudioDataset,
    build_soundscape_windows,
    build_train_audio_df,
)
from models import SEDModel, bce_loss
from utils import (
    find_competition_dir,
    get_labels,
    labels_to_multihot,
    macro_auc_skip_empty,
    seed_everything,
)


def mixup(wave, target, alpha: float):
    if alpha <= 0:
        return wave, target
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(wave.size(0), device=wave.device)
    wave = lam * wave + (1 - lam) * wave[idx]
    target = torch.clamp(lam * target + (1 - lam) * target[idx], 0.0, 1.0)
    return wave, target


def make_loaders(cfg, base, label_to_idx, n_classes, fold, pseudo_df=None):
    audio_df = build_train_audio_df(base, cfg["min_rating"])
    ss = build_soundscape_windows(base)

    files = ss["filename"].unique()
    gkf = GroupKFold(n_splits=cfg["n_folds"])
    # split on soundscape files so windows from one file stay together
    folds = list(gkf.split(files, groups=files))
    tr_files = files[folds[fold][0]]
    va_files = files[folds[fold][1]]
    ss_tr = ss[ss["filename"].isin(tr_files)].reset_index(drop=True)
    ss_va = ss[ss["filename"].isin(va_files)].reset_index(drop=True)

    ds_audio = TrainAudioDataset(
        audio_df, base / "train_audio", label_to_idx, n_classes,
        train=True, secondary_weight=cfg["secondary_weight"],
    )
    ds_ss = SoundscapeWindowDataset(
        ss_tr, base / "train_soundscapes", label_to_idx, n_classes, train=True
    )
    datasets = [ds_audio, ds_ss]
    weights = [np.ones(len(ds_audio)), np.full(len(ds_ss), cfg["soundscape_oversample"])]

    if pseudo_df is not None and len(pseudo_df):
        ds_ps = SoundscapeWindowDataset(
            pseudo_df, base / "train_soundscapes", label_to_idx, n_classes, train=True
        )
        datasets.append(ds_ps)
        weights.append(np.full(len(ds_ps), cfg["pseudo_oversample"]))

    train_ds = ConcatDataset(datasets)
    sample_w = np.concatenate(weights)
    n_samples = int(cfg["steps_per_epoch"] * cfg["batch_size"])
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_w, dtype=torch.double), num_samples=n_samples, replacement=True
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], sampler=sampler,
        num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
    )

    val_ds = SoundscapeWindowDataset(
        ss_va, base / "train_soundscapes", label_to_idx, n_classes, train=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
    )
    val_y = labels_to_multihot(ss_va["label_list"].tolist(), label_to_idx, n_classes)
    return train_loader, val_loader, val_y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds = []
    for wave, _ in loader:
        wave = wave.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            p = model(wave)
        preds.append(p.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pseudo_csv", default=None, help="pseudo-label windows for round 2")
    ap.add_argument("--out_dir", default="weights")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed_everything(cfg["seed"] + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = find_competition_dir()
    labels = get_labels(base)
    label_to_idx = {c: i for i, c in enumerate(labels)}
    n_classes = len(labels)

    pseudo_df = None
    if args.pseudo_csv and Path(args.pseudo_csv).exists():
        pseudo_df = pd.read_csv(args.pseudo_csv)
        pseudo_df["label_list"] = pseudo_df["label_list"].apply(
            lambda s: [t for t in str(s).split(";") if t]
        )
        print(f"Loaded {len(pseudo_df)} pseudo-label windows")

    train_loader, val_loader, val_y = make_loaders(
        cfg, base, label_to_idx, n_classes, args.fold, pseudo_df
    )

    model = SEDModel(
        backbone=cfg["backbone"], n_classes=n_classes, pretrained=True,
        n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], n_mels=cfg["n_mels"],
        f_min=cfg["f_min"], f_max=cfg["f_max"], spec_aug=cfg["spec_aug"],
    ).to(device)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = torch.nn.DataParallel(model)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.02)
    scaler = torch.amp.GradScaler("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_auc, best_path = -1.0, out_dir / f"sed_fold{args.fold}.pt"

    for epoch in range(cfg["epochs"]):
        model.train()
        t0, running = time.time(), 0.0
        for wave, target in train_loader:
            wave = wave.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            wave, target = mixup(wave, target, cfg["mixup_alpha"])
            with torch.amp.autocast("cuda"):
                pred = model(wave)
            # BCE on probabilities is unsafe under autocast -> compute in fp32
            loss = bce_loss(pred.float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
        sched.step()

        val_pred = evaluate(model, val_loader, device)
        auc = macro_auc_skip_empty(val_y, val_pred)
        print(
            f"fold {args.fold} epoch {epoch+1}/{cfg['epochs']} "
            f"loss={running/len(train_loader):.4f} val_auc={auc:.5f} "
            f"({time.time()-t0:.0f}s)"
        )
        if auc > best_auc:
            best_auc = auc
            state = (model.module if hasattr(model, "module") else model).state_dict()
            torch.save({"model": state, "cfg": cfg, "labels": labels, "auc": auc}, best_path)

    print(f"fold {args.fold} best val_auc={best_auc:.5f} -> {best_path}")


if __name__ == "__main__":
    main()
