#!/usr/bin/env python3
"""Canonical 17-group sparse-bin-valid epitope-cluster heterogeneity test (C2 fix).

Excludes the 5 untested Latent GDF-8 records (leaving n = 55 designs in 31 bins
for Latent GDF-8; 3,746 total tested designs across 330 bins in 17 eligible groups)
and runs 100,000 Monte Carlo label permutations per group using the exact same
deterministic per-group CRC32 seeding and Benjamini-Hochberg adjustment as
p1_het_analysis.py (without requiring statsmodels).

Uses relative paths from 02_原始数据/code/ to 02_原始数据/core/combined_designs.csv.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path
import numpy as np
import pandas as pd

N_PERM = 100_000
SEED = 20261219
UNTESTED_LATENT_GDF8 = [
    "mythos_preview_single_target_latent_gdf8_rank20",
    "mythos_preview_single_target_latent_gdf8_rank25",
    "mythos_preview_single_target_latent_gdf8_rank30",
    "opus_4_8_single_target_latent_gdf8_rank09",
    "opus_4_8_single_target_latent_gdf8_rank26",
]


def stable_seed(key: str) -> int:
    return SEED + (zlib.crc32(str(key).encode("utf-8")) % 1_000_000)


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    q = np.full(n, np.nan)
    prev = 1.0
    for rank in range(n, 0, -1):
        idx = order[rank - 1]
        val = p[idx] * n / rank
        prev = min(prev, val)
        q[idx] = min(prev, 1.0)
    return q


def perm_chi2(bin_sizes: np.ndarray, n_pos: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    k = len(bin_sizes)
    n_tot = int(np.sum(bin_sizes))
    out = np.empty(n_perm, dtype=float)
    chunk = 25_000
    pos = np.empty((min(n_perm, chunk), k), dtype=np.int32)
    epos = bin_sizes * (n_pos / n_tot)
    eneg = bin_sizes - epos
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        p = pos[:m, :]
        rem_n = n_tot
        rem_k = np.full(m, n_pos, dtype=np.int32)
        for j in range(k - 1):
            p[:, j] = rng.hypergeometric(rem_k, rem_n - rem_k, int(bin_sizes[j]))
            rem_n -= int(bin_sizes[j])
            rem_k = rem_k - p[:, j]
        p[:, k - 1] = rem_k
        s = (((p - epos) ** 2) / epos).sum(axis=1) + (((bin_sizes - p) - eneg) ** 2 / eneg).sum(axis=1)
        out[done : done + m] = s
        done += m
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical 17-group permutation heterogeneity test (n=55 Latent GDF-8).")
    data_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--designs", type=Path, default=data_root / "core/combined_designs.csv")
    parser.add_argument("--out", type=Path, default=data_root / "atlas_derived/epitope_cluster_heterogeneity_permutation.csv")
    parser.add_argument("--tables-out", type=Path, default=data_root.parent / "03_表格/T20_paper1_epitope_heterogeneity_permutation.csv")
    parser.add_argument("--verify-only", action="store_true", help="Print results without overwriting canonical files")
    args = parser.parse_args()

    d = pd.read_csv(args.designs, low_memory=False)
    d = d[d["label"].notna()].copy()
    d = d[~d["design_id"].isin(UNTESTED_LATENT_GDF8)].copy()
    d["label_bool"] = d["label"].astype(bool)

    grp = d.groupby("target_group").agg(
        n=("design_id", "size"),
        pos=("label_bool", "sum"),
        bins=("epitope_cluster", "nunique"),
    )
    grp["neg"] = grp["n"] - grp["pos"]
    elig = grp[(grp["bins"] >= 2) & (grp["pos"] > 0) & (grp["neg"] > 0)].sort_values("n", ascending=False)
    assert len(elig) == 17, f"Expected 17 eligible groups, got {len(elig)}"
    assert int(elig["n"].sum()) == 3746 and int(elig["bins"].sum()) == 330

    rows = []
    for tg in elig.index:
        sub = d[d["target_group"] == tg]
        ct = pd.crosstab(sub["epitope_cluster"], sub["label_bool"]).rename(columns={False: "neg", True: "pos"})
        for col in ("neg", "pos"):
            if col not in ct.columns:
                ct[col] = 0
        ct = ct[["neg", "pos"]].sort_index(key=lambda idx: pd.to_numeric(idx, errors="coerce"))
        bin_sizes = (ct["neg"] + ct["pos"]).values.astype(int)
        x = ct["pos"].values.astype(int)
        n_tot = int(bin_sizes.sum())
        n_pos = int(x.sum())
        k = len(bin_sizes)
        p_hat = n_pos / n_tot
        e_pos = bin_sizes * p_hat
        e_min = np.minimum(e_pos, bin_sizes - e_pos)
        chi_obs = float(((x - e_pos) ** 2 / (bin_sizes * p_hat * (1.0 - p_hat))).sum())

        rng = np.random.default_rng(stable_seed(tg))
        chi_perm = perm_chi2(bin_sizes, n_pos, N_PERM, rng)
        b = int(np.sum(chi_perm >= chi_obs - 1e-9))
        p_perm = float((b + 1) / (N_PERM + 1))

        rows.append({
            "target_group": tg,
            "target": sub["target"].iloc[0],
            "source_dataset": sub["source_dataset"].iloc[0],
            "n_designs": n_tot,
            "n_clusters": k,
            "positives": n_pos,
            "negatives": n_tot - n_pos,
            "chi2": chi_obs,
            "dof": k - 1,
            "p_perm": p_perm,
            "fraction_expected_lt5": float(np.mean(e_min < 5)),
        })

    res = pd.DataFrame(rows)
    res["q_bh"] = bh_adjust(res["p_perm"].values)
    # Sensitivity excluding 15-PGDH (16 groups)
    m16 = res["target_group"] != "Anthropic::15-PGDH"
    res["q_bh_excl_15pgdh"] = np.nan
    res.loc[m16, "q_bh_excl_15pgdh"] = bh_adjust(res.loc[m16, "p_perm"].values)
    res = res.sort_values(["q_bh", "p_perm", "target_group"]).reset_index(drop=True)

    print(f"Verified 17 eligible groups ({int(res['n_designs'].sum()):,} designs, {int(res['n_clusters'].sum())} bins; {N_PERM:,} perms):")
    print(res[["target_group", "n_designs", "n_clusters", "positives", "p_perm", "q_bh", "q_bh_excl_15pgdh"]].head(6).to_string(index=False))

    if not args.verify_only:
        res.to_csv(args.out, index=False)
        if args.tables_out.parent.exists():
            res.to_csv(args.tables_out, index=False)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
