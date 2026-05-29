"""Shared utilities: seeding, metric, label handling, IO helpers."""
from __future__ import annotations

import ast
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def find_competition_dir() -> Path:
    """Locate the BirdCLEF 2026 data dir on Kaggle (or a local copy)."""
    candidates = [
        Path("/kaggle/input/competitions/birdclef-2026"),
        Path("/kaggle/input/birdclef-2026"),
        Path("data/birdclef-2026"),
        Path("."),
    ]
    for p in candidates:
        if (p / "sample_submission.csv").exists() and (p / "taxonomy.csv").exists():
            return p
    for p in Path("/kaggle/input").rglob("sample_submission.csv"):
        if (p.parent / "taxonomy.csv").exists():
            return p.parent
    raise FileNotFoundError("BirdCLEF 2026 data directory not found.")


def get_labels(base: Path) -> list[str]:
    """The canonical 234 class columns, in submission order."""
    sample = pd.read_csv(base / "sample_submission.csv", nrows=1)
    return sample.columns[1:].tolist()


def parse_secondary(x) -> list[str]:
    """secondary_labels is stored as a stringified python list."""
    if isinstance(x, list):
        return x
    if pd.isna(x) or x in ("", "[]"):
        return []
    try:
        v = ast.literal_eval(x)
        return list(v) if isinstance(v, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return [t.strip() for t in str(x).split(";") if t.strip()]


def parse_soundscape_list(x) -> list[str]:
    """train_soundscapes_labels primary_label is a ';'-separated list."""
    if pd.isna(x):
        return []
    return [t.strip() for t in str(x).split(";") if t.strip()]


_FNAME_RE = re.compile(r"BC2026_(?:Train|Test)_(\d+)_(S\d+)_(\d{8})_(\d{6})\.ogg")


def parse_soundscape_filename(name: str) -> dict:
    m = _FNAME_RE.match(name)
    if not m:
        return {"file_id": None, "site": None, "hour_utc": -1, "month": -1}
    file_id, site, ymd, hms = m.groups()
    return {
        "file_id": file_id,
        "site": site,
        "hour_utc": int(hms[:2]),
        "month": int(ymd[4:6]),
    }


def macro_auc_skip_empty(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Competition metric: macro ROC-AUC over classes that have a positive."""
    from sklearn.metrics import roc_auc_score

    keep = y_true.sum(axis=0) > 0
    if keep.sum() == 0:
        return float("nan")
    return float(roc_auc_score(y_true[:, keep], y_score[:, keep], average="macro"))


def labels_to_multihot(label_lists, label_to_idx: dict[str, int], n_classes: int) -> np.ndarray:
    Y = np.zeros((len(label_lists), n_classes), dtype=np.float32)
    for i, labels in enumerate(label_lists):
        for lbl in labels:
            j = label_to_idx.get(str(lbl))
            if j is not None:
                Y[i, j] = 1.0
    return Y
