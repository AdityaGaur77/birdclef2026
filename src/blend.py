"""Rank-blend the new SED submission into your existing ensemble.

Per-class percentile-rank averaging is robust to the different score scales of
your Perch/ProtoSSM/SED stack vs this melspec CNN, and matches the rank-blend
style already used in your notebooks.

    python src/blend.py --inputs subm_existing_0950.csv subm_sed_cnn.csv \
        --weights 0.7 0.3 --out submission.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def read_sub(path):
    df = pd.read_csv(path)
    assert "row_id" in df.columns, f"row_id missing in {path}"
    df["row_id"] = df["row_id"].astype(str)
    return df.set_index("row_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--mode", choices=["rank", "direct"], default="rank")
    args = ap.parse_args()

    dfs = [read_sub(p) for p in args.inputs]
    base_idx, base_cols = dfs[0].index, dfs[0].columns
    for p, df in zip(args.inputs, dfs):
        assert df.columns.equals(base_cols), f"column mismatch in {p}"
        assert df.index.equals(base_idx), f"row_id mismatch in {p}"

    w = args.weights or [1.0] * len(dfs)
    assert len(w) == len(dfs), "need one weight per input"
    w = np.array(w, dtype=np.float64)
    w /= w.sum()

    out = np.zeros((len(base_idx), len(base_cols)), dtype=np.float64)
    for wi, df in zip(w, dfs):
        arr = df.loc[base_idx, base_cols].to_numpy(np.float64)
        if args.mode == "rank":
            arr = pd.DataFrame(arr).rank(axis=0, pct=True).to_numpy()
        out += wi * arr

    res = pd.DataFrame(out.astype(np.float32), index=base_idx, columns=base_cols)
    res.index.name = "row_id"
    res = res.clip(0.0, 1.0).reset_index()
    res.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {res.shape}, weights={w.round(3).tolist()}, mode={args.mode}")


if __name__ == "__main__":
    main()
