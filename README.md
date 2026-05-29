# BirdCLEF 2026 — adding a trained melspec SED model + in-domain pseudo-labels

A new, diverse ensemble member to push your existing 0.950 ensemble higher.
Everything here is free (Kaggle GPU + open `timm` weights) and runs offline at
submission time.

## Why this and not more post-processing

Your current 0.950 pipeline rides entirely on **frozen Perch embeddings** +
blended public submission CSVs + a long post-processing stack. Those knobs are
in heavy diminishing returns. The largest historical lever in BirdCLEF
soundscape tasks is **a base model trained end-to-end on the raw competition
audio**, plus **pseudo-labeling the unlabeled `train_soundscapes`** (same
recording sites as the hidden test). This model is architecturally orthogonal to
your Perch stack, so blending it adds real signal rather than averaging
correlated predictions.

> Honest expectation: a single well-trained, in-domain SED model typically adds
> **~+0.003 to +0.010** when rank-blended at ~0.2–0.35 weight. Hitting exactly
> 0.960 is not guaranteed — validate every step on the labeled soundscapes and
> only keep what moves that number.

## What's here

| file | role |
|---|---|
| `src/models.py` | melspec SED CNN: log-mel (GPU) → `timm` backbone → attention-pooling head |
| `src/data.py` | datasets for `train_audio` random crops + labeled `train_soundscapes` windows |
| `src/train.py` | 5-fold training; **CV grouped on soundscape files**, scored with macro-AUC-skip-empty |
| `src/pseudo_label.py` | round-1 folds → confident labels for the unlabeled soundscapes |
| `src/infer.py` | run folds over test soundscapes → `subm_sed_cnn.csv` (234-col format) |
| `src/blend.py` | rank-blend `subm_sed_cnn.csv` into your existing ensemble |
| `configs/sed_b0.yaml` | hyperparameters (B0; swap backbone for a 2nd diverse model) |

The validation set is the **labeled `train_soundscapes`** (59 files / 708
windows), not `train_audio`. `train_audio` CV does *not* track soundscape LB.

## Kaggle workflow

Training has internet (so `timm` pretrained weights download fine); only the
final submission notebook is offline.

**1. Round-1 training** (GPU notebook, internet on, 2×T4). For each fold:
```bash
python src/train.py --config configs/sed_b0.yaml --fold 0 --out_dir weights
# repeat --fold 1 ... 4  (each ~2-3h; split across sessions to fit the time limit)
```
Save `weights/sed_fold*.pt` as a Kaggle dataset, e.g. `sed-cnn-r1`.

**2. Pseudo-label the unlabeled soundscapes:**
```bash
python src/pseudo_label.py --weights weights/sed_fold*.pt \
    --out pseudo_windows.csv --pos_thr 0.5 --min_top 0.6
# optional: sharpen with your existing strong submission (restricted to its
# train_soundscapes rows) via --blend_csv subm_existing_0950.csv --blend_w 0.5
```

**3. Round-2 training** (same command + `--pseudo_csv`):
```bash
python src/train.py --config configs/sed_b0.yaml --fold 0 \
    --pseudo_csv pseudo_windows.csv --out_dir weights_r2
# repeat folds; save as dataset `sed-cnn-r2`. Keep round 2 only if mean fold
# val_auc improves over round 1.
```

**4. Inference** (submission notebook, offline; attach `sed-cnn-r2`):
```bash
python src/infer.py --weights /kaggle/input/sed-cnn-r2/sed_fold*.pt \
    --out subm_sed_cnn.csv
```

**5. Blend into your ensemble.** Save your current 0.950 output as a CSV
(`subm_existing_0950.csv`) and rank-blend:
```bash
python src/blend.py --inputs subm_existing_0950.csv subm_sed_cnn.csv \
    --weights 0.72 0.28 --mode rank --out submission.csv
```
Sweep the SED weight (0.15 → 0.40) and pick the value that maximizes macro-AUC
on a held-out set of labeled soundscape windows before trusting the LB.

## Squeezing more (in priority order)

1. **A second backbone** for diversity: rerun steps 1–4 with `backbone:
   eca_nfnet_l0` in the config, then add it as a third blend input. Two
   uncorrelated CNNs beat one bigger CNN.
2. **Longer context**: train/infer on 10 s windows (mean/max-pool to 5 s) — often
   helps sparse non-bird taxa.
3. **Iterate pseudo-labels** once more (round 3) using the round-2 model.
4. **Per-class blend weights**: classes Perch maps weakly (amphibians, insects,
   sonotypes) usually want a higher SED weight than well-mapped Aves.

## Sanity notes

- Mel is computed on-GPU; datasets serve raw 32 kHz waveforms (5 s = 160000).
- `secondary_labels` are soft positives (0.3) and excluded from the negative set.
- `infer.py` falls back to a 20-file dry-run when the hidden test isn't mounted,
  so committing the notebook won't error.
