"""Datasets and waveform augmentation.

The model computes the mel-spectrogram on the GPU, so datasets only serve raw
32 kHz waveforms (a fixed-length 5 s window = 160000 samples) plus a 234-dim
multi-hot label vector.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from utils import (
    labels_to_multihot,
    parse_secondary,
    parse_soundscape_filename,
    parse_soundscape_list,
)

SR = 32_000
WINDOW_SEC = 5
WINDOW_SAMPLES = SR * WINDOW_SEC  # 160000


def _read_window(path: Path, start_sample: int | None, n: int = WINDOW_SAMPLES) -> np.ndarray:
    """Read `n` samples starting at `start_sample` (random if None) without
    loading the whole file. Pads short reads with zeros."""
    try:
        with sf.SoundFile(str(path)) as f:
            total = len(f)
            if start_sample is None:
                start_sample = 0 if total <= n else np.random.randint(0, total - n)
            f.seek(min(start_sample, max(total - 1, 0)))
            y = f.read(n, dtype="float32", always_2d=False)
    except Exception:
        return np.zeros(n, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y.astype(np.float32, copy=False)


def _augment_wave(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # random gain
    if rng.random() < 0.5:
        y = y * rng.uniform(0.7, 1.3)
    # gaussian noise
    if rng.random() < 0.3:
        y = y + rng.normal(0, 0.004, size=y.shape).astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


class TrainAudioDataset(Dataset):
    """Random 5 s crops from train_audio (xeno-canto / iNat short recordings).

    Label = primary_label (1.0) + secondary_labels (`secondary_weight`).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        audio_dir: Path,
        label_to_idx: dict[str, int],
        n_classes: int,
        train: bool = True,
        secondary_weight: float = 0.3,
    ):
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.label_to_idx = label_to_idx
        self.n_classes = n_classes
        self.train = train
        self.secondary_weight = secondary_weight

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        path = self.audio_dir / str(row["filename"])
        start = None if self.train else 0
        y = _read_window(path, start)
        if self.train:
            y = _augment_wave(y, np.random.default_rng())

        target = np.zeros(self.n_classes, dtype=np.float32)
        pj = self.label_to_idx.get(str(row["primary_label"]))
        if pj is not None:
            target[pj] = 1.0
        for s in parse_secondary(row.get("secondary_labels")):
            sj = self.label_to_idx.get(str(s))
            if sj is not None:
                target[sj] = max(target[sj], self.secondary_weight)
        return torch.from_numpy(y), torch.from_numpy(target)


class SoundscapeWindowDataset(Dataset):
    """Specific labeled 5 s windows from train_soundscapes (in-domain)."""

    def __init__(
        self,
        windows: pd.DataFrame,
        audio_dir: Path,
        label_to_idx: dict[str, int],
        n_classes: int,
        train: bool = True,
    ):
        # windows: columns [filename, start_sec, label_list]
        self.w = windows.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.label_to_idx = label_to_idx
        self.n_classes = n_classes
        self.train = train
        self.Y = labels_to_multihot(self.w["label_list"].tolist(), label_to_idx, n_classes)

    def __len__(self) -> int:
        return len(self.w)

    def __getitem__(self, i: int):
        row = self.w.iloc[i]
        path = self.audio_dir / str(row["filename"])
        y = _read_window(path, int(row["start_sec"]) * SR)
        if self.train:
            y = _augment_wave(y, np.random.default_rng())
        return torch.from_numpy(y), torch.from_numpy(self.Y[i].copy())


def build_train_audio_df(base: Path, min_rating: float = 0.0) -> pd.DataFrame:
    df = pd.read_csv(base / "train.csv")
    df["filename"] = df["filename"].astype(str)
    if "rating" in df.columns and min_rating > 0:
        df = df[(df["rating"] >= min_rating) | (df["rating"] == 0)].reset_index(drop=True)
    return df


def build_soundscape_windows(base: Path) -> pd.DataFrame:
    """One row per labeled 5 s window with a parsed label list + site/hour."""
    lab = pd.read_csv(base / "train_soundscapes_labels.csv")
    lab["primary_label"] = lab["primary_label"].astype(str)
    g = (
        lab.groupby(["filename", "start", "end"])["primary_label"]
        .apply(lambda s: sorted({t for x in s for t in parse_soundscape_list(x)}))
        .reset_index(name="label_list")
    )
    g["start_sec"] = pd.to_timedelta(g["start"]).dt.total_seconds().astype(int)
    meta = g["filename"].apply(parse_soundscape_filename).apply(pd.Series)
    return pd.concat([g, meta], axis=1)
