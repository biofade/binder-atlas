#!/usr/bin/env python3
"""Legacy Anthropic-only epitope clustering and residue hotspot prototype.

This script predates the combined structure-linked layer and does not
reproduce the publication's final 421-cluster / 52-hotspot / 20-cold-region
tables (the released legacy run gave 411 clusters, 17 hotspots and 43 cold
regions on the current inputs).  It is retained for provenance.  Use
``reproduce_final_stage.py`` for the final combined layer.

Uses relative paths from this script's location (02_原始数据/code/) to
02_原始数据/atlas_derived/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import fisher_exact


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


def jaccard_sets(a: set, b: set) -> float:
    if len(a) == 0 and len(b) == 0:
        return 1.0
    u = len(a | b)
    return 1.0 - (len(a & b) / u if u else 1.0)


def analyze(
    design_df: pd.DataFrame,
    features_df: pd.DataFrame,
    design_id_col: str,
    target_group_col: str,
    feature_key_col: str,
    out_dir: Path,
    out_prefix: str,
):
    features_df = features_df.copy()
    features_df["_fk"] = features_df[target_group_col].astype(str) + "|" + features_df[feature_key_col].astype(str)
    fdict = features_df.set_index("_fk").to_dict("index")
    numcols = [
        c
        for c in [
            "kd", "charge", "aromatic", "hydrophobic", "rel_sasa",
            "curvature_mean", "hull_depth", "ca_neighbors_10A",
            "plddt", "dist_to_sequon_N", "exposed_25",
        ]
        if c in features_df.columns
    ]
    dl = []
    for _, r in design_df.iterrows():
        try:
            cts = json.loads(r["target_residues"])
        except Exception:
            cts = []
        vals = {}
        fs = [fdict[str(r[target_group_col]) + "|" + c] for c in cts if (str(r[target_group_col]) + "|" + c) in fdict]
        for c in numcols:
            arr = [x[c] for x in fs if pd.notna(x.get(c, np.nan))]
            vals["mean_" + c] = float(np.mean(arr)) if arr else np.nan
        vals["n_epitope_features"] = len(fs)
        vals["n_epitope_contact"] = len(cts)
        dl.append(vals)
    design = pd.concat([design_df, pd.DataFrame(dl, index=design_df.index)], axis=1)

    cluster_rows = []
    design["epitope_cluster"] = np.nan
    for tg, g in design.groupby(target_group_col):
        g = g.reset_index()
        sets = [set(json.loads(x)) if isinstance(x, (str, bytes)) else set(x) for x in g["target_residues"]]
        n = len(g)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = jaccard_sets(sets[i], sets[j])
                D[i, j] = D[j, i] = d
        Z = linkage(squareform(D, checks=False), method="average")
        cl = fcluster(Z, t=0.5, criterion="distance")
        design.loc[g["index"].astype(int), "epitope_cluster"] = cl
        for c in sorted(set(cl)):
            idx = np.where(cl == c)[0]
            gg = g.iloc[idx]
            n_ = len(gg)
            npos = int((gg["label"] == True).sum())
            nneg = int((gg["label"] == False).sum())
            nlab = npos + nneg
            rate = npos / nlab if nlab else np.nan
            if n_ > 1:
                sims = [np.mean([1 - jaccard_sets(sets[i], sets[j]) for j in idx if j != i]) for i in idx]
                rep_pos = idx[int(np.argmax(sims))]
            else:
                rep_pos = idx[0]
            row_rep = g.iloc[rep_pos]
            d = {
                "target_group": tg,
                "target": gg["target"].iloc[0],
                "cluster": int(c),
                "n_designs": n_,
                "n_pos": npos,
                "n_neg": nneg,
                "success_rate": rate,
                "rep_design_id": row_rep[design_id_col] if design_id_col in g.columns else row_rep.get("design_id", ""),
                "rep_epitope": row_rep["target_residues"],
            }
            for col in [c_ for c_ in gg.columns if c_.startswith("mean_") or c_ in ["n_epitope_features", "n_epitope_contact"]]:
                d["cluster_" + col.replace("mean_", "")] = gg[col].mean()
            cluster_rows.append(d)
    clusters = pd.DataFrame(cluster_rows)

    ty = []
    for tg, g in design.groupby(target_group_col):
        npos = int((g["label"] == True).sum())
        nneg = int((g["label"] == False).sum())
        n = npos + nneg
        rate = npos / n if n else np.nan
        if n:
            z = 1.96
            ph = rate
            den = 1 + z * z / n
            center = (ph + z * z / (2 * n)) / den
            half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
            lo, hi = center - half, center + half
        else:
            lo = hi = np.nan
        d = {"target_group": tg, "target": g["target"].iloc[0], "n_total": n, "n_pos": npos, "n_neg": nneg, "success_rate": rate, "wilson_lo": lo, "wilson_hi": hi}
        for col in [c_ for c_ in g.columns if c_.startswith("mean_")]:
            d["epi_" + col.replace("mean_", "")] = g[col].mean()
        ty.append(d)
    target_yield = pd.DataFrame(ty)

    hot = []
    for tg, g in design.groupby(target_group_col):
        sets = [set(json.loads(r["target_residues"])) for _, r in g.iterrows()]
        labels = list(g["label"])
        residues = sorted(set().union(*sets)) if sets else []
        for rk in residues:
            inmask = np.array([rk in s for s in sets])
            n_in = int(inmask.sum())
            if n_in < 2:
                continue
            lab = np.array([1 if x is True else (0 if x is False else -1) for x in labels])
            valid = lab >= 0
            n_in_valid = int(inmask[valid].sum())
            npos_in = int(lab[valid & inmask].sum())
            nneg_in = n_in_valid - npos_in
            nout_valid = int((~inmask[valid]).sum())
            npos_out = int(lab[valid & ~inmask].sum())
            nneg_out = nout_valid - npos_out
            if n_in_valid > 0 and nout_valid > 0:
                orr, p = fisher_exact([[npos_in, nneg_in], [npos_out, nneg_out]])
            else:
                orr, p = np.nan, np.nan
            f = fdict.get(str(tg) + "|" + rk, {})
            d = {
                "target_group": tg,
                "target": g["target"].iloc[0],
                "reskey": rk,
                "n_contact": n_in,
                "n_pos_contact": npos_in,
                "n_neg_contact": nneg_in,
                "contact_success_rate": npos_in / n_in_valid if n_in_valid else np.nan,
                "n_contact_nonbind": nneg_in,
                "noncontact_success_rate": npos_out / nout_valid if nout_valid else np.nan,
                "odds_ratio": orr,
                "p": p,
            }
            for c in numcols:
                d[c] = f.get(c, np.nan)
            d["resname"] = f.get("resname", "")
            d["aa"] = f.get("aa", "")
            hot.append(d)
    hot = pd.DataFrame(hot)
    if len(hot):
        hot["q"] = np.nan
        for _, g in hot.groupby("target_group"):
            hot.loc[g.index, "q"] = bh_adjust(g["p"].values)
        hot["designable_hotspot"] = (hot["n_contact"] >= 3) & (hot["q"] < 0.1) & (hot["odds_ratio"] > 1)
        hot["cold_region"] = (hot["n_contact"] >= 3) & (hot["q"] < 0.1) & (hot["odds_ratio"] < 1)
    else:
        hot["q"] = []
        hot["designable_hotspot"] = []
        hot["cold_region"] = []

    design.to_csv(out_dir / f"{out_prefix}_designs.csv", index=False)
    clusters.to_csv(out_dir / f"{out_prefix}_epitope_clusters.csv", index=False)
    target_yield.to_csv(out_dir / f"{out_prefix}_target_yield.csv", index=False)
    hot.to_csv(out_dir / f"{out_prefix}_residue_hotspots.csv", index=False)
    return design, clusters, target_yield, hot


def main() -> None:
    parser = argparse.ArgumentParser(description="Epitope clustering & corrected BH-FDR hotspot analysis.")
    default_out = Path(__file__).resolve().parents[1] / "atlas_derived"
    parser.add_argument("--data-dir", type=Path, default=default_out)
    args = parser.parse_args()

    d = pd.read_parquet(args.data_dir / "anthropic_contacts_norm.parquet")
    d["label"] = d["label"].astype(object)
    d["target_group"] = d["target"]
    f = pd.read_parquet(args.data_dir / "anthropic_target_residue_features.parquet")
    f["target_group"] = f["target"]
    design, clusters, ty, hot = analyze(d, f, "design_id", "target_group", "reskey", args.data_dir, "anthropic")
    print(f"clusters={len(clusters)}, hotspots={len(hot)}, designable={int(hot['designable_hotspot'].sum())}, cold={int(hot['cold_region'].sum())}")


if __name__ == "__main__":
    main()
