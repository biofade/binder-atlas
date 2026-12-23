#!/usr/bin/env python3
"""Fixed hotspot BH-FDR recomputation (fixes inverted denominator bug C3).

Uses relative paths from this script's location (02_原始数据/code/) to
02_原始数据/atlas_derived/ and 03_表格/T4_epitope_hotspots.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment (ranks 1..n ascending)."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan, dtype=float)
    mask = np.isfinite(p)
    pv = p[mask]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    q_ord = ranked * n / np.arange(1, n + 1, dtype=float)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    tmp = np.empty(n, dtype=float)
    tmp[order] = np.minimum(q_ord, 1.0)
    q[mask] = tmp
    return q


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute exact BH-FDR q-values for residue hotspots.")
    default_data = Path(__file__).resolve().parents[1] / "atlas_derived"
    default_tables = Path(__file__).resolve().parents[2] / "03_表格"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--tables-dir", type=Path, default=default_tables)
    args = parser.parse_args()

    for prefix in ["anthropic", "combined"]:
        p = args.data_dir / f"{prefix}_residue_hotspots.csv"
        d = pd.read_csv(p, low_memory=False)
        d["q"] = np.nan
        for _, g in d.groupby("target_group"):
            d.loc[g.index, "q"] = bh_adjust(g["p"].values)
        d["designable_hotspot"] = (d["n_contact"] >= 3) & (d["q"] < 0.1) & (d["odds_ratio"] > 1)
        d["cold_region"] = (d["n_contact"] >= 3) & (d["q"] < 0.1) & (d["odds_ratio"] < 1)
        d.to_csv(p, index=False)
        if prefix == "combined" and args.tables_dir.exists():
            d.to_csv(args.tables_dir / "T4_epitope_hotspots.csv", index=False)
        print(
            f"{prefix}: rows={len(d)}, designable={int(d['designable_hotspot'].sum())}, "
            f"cold={int(d['cold_region'].sum())}, q_nonnull={int(d['q'].notna().sum())}"
        )


if __name__ == "__main__":
    main()
