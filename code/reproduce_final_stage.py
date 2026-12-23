#!/usr/bin/env python3
"""Reproduce the final combined interface layers from the released tables.

This is the final-stage audit/reproduction entry point for Paper 1.  It starts
from the released, frozen design and residue tables (not from raw PDB models)
and independently recomputes three publication layers:

1. The 421 target-resolved interface clusters, from each design's
   ``target_residues`` contact set using Jaccard distance and average linkage
   at distance 0.50 (double precision);
2. The 52 designable hotspots and 20 cold regions, from the stored 2x2 contact
   counts and target-group label totals, using two-sided Fisher exact tests and
   exact within-group Benjamini-Hochberg adjustment;
3. The 47 pLDDT-scale design flags, from the target-residue feature tables and
   the chain:seq_index keys in ``target_residues``.  This step explicitly tests
   the 0-1 versus 0-100 source scale rather than treating every B-factor as a
   0-100 pLDDT.

It also checks the 55 contact-only designs, the 25 backbone-only models with
empty binder-side lists, and the two empty Cas9 clusters.  The script is
read-only and prints a structured pass/fail report.

Run from any directory:
    python 02_原始数据/code/reproduce_final_stage.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "02_原始数据" / "core"
DERIVED = ROOT / "02_原始数据" / "atlas_derived"
TABLES = ROOT / "03_表格"


def bh_exact(p: pd.Series) -> pd.Series:
    """Exact ascending-rank Benjamini-Hochberg q values, preserving NaNs."""
    p = pd.Series(p).astype(float)
    mask = p.notna().to_numpy()
    if not mask.any():
        return pd.Series(np.nan, index=p.index, dtype=float)
    vals = p.to_numpy()[mask]
    order = np.argsort(vals, kind="stable")
    ranked = vals[order]
    n = len(vals)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out_vals = np.empty_like(p.to_numpy(), dtype=float)
    out_vals[mask] = np.minimum(q, 1.0)[np.argsort(order, kind="stable")]
    out = pd.Series(out_vals, index=p.index, dtype=float)
    out.loc[~mask] = np.nan
    return out


def recompute_clusters(cd: pd.DataFrame, released: pd.DataFrame) -> None:
    """Recompute the 421 clusters from target-side contact sets."""
    parsed = []
    for value in cd["target_residues"]:
        if pd.isna(value) or not str(value).strip():
            parsed.append(frozenset())
        else:
            parsed.append(frozenset(json.loads(value)))
    cd = cd.copy()
    cd["_res"] = parsed
    group_count = 0
    recomputed = []
    observed = []
    for target_group, g in cd.groupby("target_group", sort=False):
        group_count += 1
        sets = list(g["_res"])
        tokens = sorted(set().union(*sets)) if sets else []
        token_index = {t: i for i, t in enumerate(tokens)}
        empty_rows = [i for i, s in enumerate(sets) if not s]
        X = np.zeros((len(g), len(tokens) + len(empty_rows)), dtype=np.float64)
        for i, s in enumerate(sets):
            for t in s:
                X[i, token_index[t]] = 1.0
        for k, i in enumerate(empty_rows):
            X[i, len(tokens) + k] = 1.0
        sizes = X.sum(axis=1)
        inter = X @ X.T
        union = sizes[:, None] + sizes[None, :] - inter
        D = np.where(union > 0, 1.0 - inter / np.maximum(union, 1.0), 1.0)
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(D, checks=False), method="average")
        labs = fcluster(Z, t=0.5, criterion="distance")
        recomputed.append(len(set(labs)))
        grp_sizes = sorted(pd.Series(labs).value_counts().tolist(), reverse=True)
        cur = released[released["target_group"] == target_group]["n_designs"].tolist()
        observed.append(sorted(cur, reverse=True))
        assert len(grp_sizes) == len(cur), (
            f"cluster count mismatch for {target_group}: {len(grp_sizes)} vs {len(cur)}"
        )
        assert grp_sizes == sorted(cur, reverse=True), (
            f"cluster-size distribution mismatch for {target_group}"
        )

    assert group_count == 35, f"expected 35 target groups, found {group_count}"
    assert int(sum(recomputed)) == 421, f"expected 421 clusters, found {sum(recomputed)}"
    assert len(cd) == 5109, f"expected 5,109 structure-linked designs, found {len(cd)}"
    print(
        "Clusters: PASS; groups=35; designs=5,109; "
        f"recomputed={sum(recomputed)}; released={len(released)}"
    )


def recompute_hotspots(cd: pd.DataFrame, t4: pd.DataFrame, anth: pd.DataFrame) -> None:
    """Recompute Fisher P values, within-group BH q values and hotspot flags."""
    labels = pd.to_numeric(cd["label"], errors="coerce")
    totals = (
        cd.assign(_lab=labels)
        .groupby("target_group")
        .agg(
            pos=("_lab", lambda s: int((s == 1).sum())),
            neg=("_lab", lambda s: int((s == 0).sum())),
        )
    )
    calc_p = np.full(len(t4), np.nan)
    calc_or = np.full(len(t4), np.nan)
    for i, row in t4.iterrows():
        tg = row["target_group"]
        a = int(row["n_pos_contact"])
        b = int(row["n_neg_contact"])
        c = int(totals.loc[tg, "pos"]) - a
        d = int(totals.loc[tg, "neg"]) - b
        if (a + b) > 0 and (c + d) > 0:
            odds, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            calc_p[i] = p
            calc_or[i] = odds
    t4 = t4.copy()
    t4["p_calc"] = calc_p
    t4["or_calc"] = calc_or
    finite = t4["p"].notna() & t4["p_calc"].notna()
    assert int(finite.sum()) == 2639
    assert np.nanmax(np.abs(t4.loc[finite, "p"].to_numpy() - t4.loc[finite, "p_calc"].to_numpy())) <= 1e-12
    finite_or = finite & np.isfinite(t4["odds_ratio"]) & np.isfinite(t4["or_calc"])
    assert np.nanmax(np.abs(t4.loc[finite_or, "odds_ratio"].to_numpy() - t4.loc[finite_or, "or_calc"].to_numpy())) <= 1e-12

    q_calc = t4.groupby("target_group", group_keys=False)["p"].apply(bh_exact)
    q_calc = q_calc.reindex(t4.index)
    assert np.nanmax(np.abs(t4["q"].to_numpy() - q_calc.to_numpy())) <= 1e-12
    assert int((q_calc < 0.1).sum()) == 88

    hotspot_calc = (t4["n_contact"] >= 3) & (q_calc < 0.1) & (t4["or_calc"] > 1)
    cold_calc = (t4["n_contact"] >= 3) & (q_calc < 0.1) & (t4["or_calc"] < 1)
    assert int(hotspot_calc.sum()) == 52
    assert int(cold_calc.sum()) == 20
    assert hotspot_calc.equals(t4["designable_hotspot"].astype(bool))
    assert cold_calc.equals(t4["cold_region"].astype(bool))
    assert int(anth["designable_hotspot"].sum()) == 13
    assert int(anth["cold_region"].sum()) == 18
    print(
        "Hotspots: PASS; residue rows=3,090; finite Fisher P=2,639; "
        "q<0.1=88; designable=52; cold=20; Anthropic-only subset=13/18"
    )


def recompute_plddt_flags(cd: pd.DataFrame, released: pd.DataFrame) -> None:
    """Recompute the 47 mixed-scale pLDDT design flags from residue features."""
    fa = pd.read_parquet(DERIVED / "anthropic_target_residue_features.parquet")
    fo = pd.read_parquet(DERIVED / "overath_target_residue_features.parquet")

    def feature_map(frame: pd.DataFrame, target_col: str) -> dict[str, dict[str, float]]:
        tmp = frame.copy()
        tmp["_key"] = tmp["chain"].astype(str) + ":" + tmp["seq_index"].astype(str)
        return {
            str(target): g.set_index("_key")["plddt"].to_dict()
            for target, g in tmp.groupby(target_col, sort=False)
        }

    anth_map = feature_map(fa, "target")
    over_map = feature_map(fo, "target_group")
    aliases = {
        "GDF-8 (latent)": "Latent GDF-8",
        "GDF-8 (mature)": "Mature GDF-8",
        "TNFα": "TNFa",
    }

    n_lt1 = []
    n_ge1 = []
    for _, row in cd.iterrows():
        keys = json.loads(row["target_residues"])
        if row["dataset"] == "Anthropic":
            mp = anth_map[aliases.get(row["target"], row["target"])]
        else:
            mp = over_map[str(row["target_group"]).replace("Overath::", "", 1)]
        vals = np.array([mp.get(k, np.nan) for k in keys], dtype=float)
        valid = vals[np.isfinite(vals)]
        lt = int((valid < 1).sum())
        ge = int((valid >= 1).sum())
        n_lt1.append(lt)
        n_ge1.append(ge)
    calc = pd.DataFrame({"_n_lt1": n_lt1, "_n_ge1": n_ge1}, index=cd.index)
    recomputed = calc["_n_lt1"] > 0
    expected_flag = pd.Series(np.nan, index=cd.index, dtype="object")
    expected_flag[(calc["_n_lt1"] > 0) & (calc["_n_ge1"] == 0)] = "all_0_1"
    expected_flag[(calc["_n_lt1"] > 0) & (calc["_n_ge1"] > 0)] = "mixed_0_1_and_0_100"
    released_flags = cd["plddt_scale_flag"]
    flagged = released_flags.notna()
    assert int(recomputed.sum()) == 47
    assert int(flagged.sum()) == 47
    assert (expected_flag[flagged].astype(str).to_numpy() == released_flags[flagged].astype(str).to_numpy()).all()
    assert (expected_flag.notna() == released_flags.notna()).all()
    assert int((released_flags == "all_0_1").sum()) == 20
    assert int((released_flags == "mixed_0_1_and_0_100").sum()) == 27
    assert cd.loc[recomputed, "mean_plddt"].isna().all()
    assert (
        cd.loc[recomputed, "n_plddt_lt1"].astype(int).to_numpy()
        == calc.loc[recomputed, "_n_lt1"].to_numpy()
    ).all()
    assert int(released["plddt_scale_flag"].notna().sum()) == 26
    assert int(released["n_plddt_lt1"].sum()) == 47
    print(
        "pLDDT scale flags: PASS; flagged designs=47 "
        "(all 0-1=20, mixed=27); propagated clusters=26; "
        "propagated residue flags=47"
    )


def check_structure_edges(cd: pd.DataFrame, released: pd.DataFrame) -> None:
    """Check the two empty clusters and the 55/25 contact edge cases."""
    target_contact = cd["target_residues"].map(
        lambda v: 0 if pd.isna(v) or not str(v).strip() else len(json.loads(v))
    )
    assert int((target_contact > 0).sum()) == 5107
    assert int((target_contact == 0).sum()) == 2
    empty_epitopes = released["rep_epitope"].map(
        lambda v: pd.isna(v) or not str(v).strip() or str(v).strip() == "[]"
    )
    assert int(empty_epitopes.sum()) == 2

    def nonempty_list(v):
        if pd.isna(v) or not str(v).strip():
            return False
        try:
            return len(json.loads(v)) > 0
        except Exception:
            return False

    par = cd["paratope_residues"]
    assert int(par.notna().sum()) == 5054
    assert int(par.isna().sum()) == 55
    empty_lists = int((par.notna() & ~par.map(nonempty_list)).sum())
    assert empty_lists == 25, f"expected 25 empty binder-side lists, found {empty_lists}"
    assert int(par.map(nonempty_list).sum()) == 5029
    print(
        "Structure edge cases: PASS; 5,107 with >=1 target contact; "
        "2 empty Cas9 contacts; 55 contact-only; 5,054 modeled; "
        "25 empty binder-side lists; 5,029 populated lists"
    )


def main() -> None:
    cd = pd.read_csv(CORE / "combined_designs.csv", low_memory=False)
    released = pd.read_csv(CORE / "combined_epitope_clusters.csv", low_memory=False)
    t4 = pd.read_csv(TABLES / "T4_epitope_hotspots.csv", low_memory=False)
    anth = pd.read_csv(DERIVED / "anthropic_residue_hotspots.csv", low_memory=False)

    recompute_clusters(cd, released)
    recompute_hotspots(cd, t4, anth)
    recompute_plddt_flags(cd, released)
    check_structure_edges(cd, released)
    print("FINAL_STAGE_REPRODUCTION_PASSED")


if __name__ == "__main__":
    main()
