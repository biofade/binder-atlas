#!/usr/bin/env python3
"""Verify and reproduce all audited Paper 1 (binder-atlas 1.1.0) core summaries.

Runs entirely from relative paths inside Paper1_binder-atlas/02_原始数据/ with
zero hardcoded local machine paths. Verifies:
  1. Label hierarchy & exact de-contaminated primary-set accounting
  2. Twist CAR-T fourclass coding stored in functional_label, with binding_label null for all 12,000 records
  3. Zero Chinese characters across core CSVs
  4. Structure-linked layer (5,109 designs; 5,054 modeled with paratope_residues; 5,107 with >=1 target contact)
  5. Corrected BH-FDR hotspots (52 designable hotspots, 20 cold regions in combined)
  6. Canonical 17-group heterogeneity (3,746 designs, 330 bins, Latent GDF-8 n=55/31)
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    data_root = Path(__file__).resolve().parents[1]
    master = pd.read_csv(data_root / "core/minibinder_clean_master.csv", low_memory=False)
    g2 = pd.read_csv(data_root / "core/minibinder_gate2_binary.csv", low_memory=False)
    cd = pd.read_csv(data_root / "core/combined_designs.csv", low_memory=False)
    hot = pd.read_csv(data_root / "atlas_derived/combined_residue_hotspots.csv", low_memory=False)
    het = pd.read_csv(data_root / "atlas_derived/epitope_cluster_heterogeneity_permutation.csv", low_memory=False)
    t7 = pd.read_csv(data_root / "audit/P1_T7_target_sampling_mix.csv", low_memory=False)

    # 1. Core counts
    assert len(master) == 22690
    non_cart = master[master["source"] != "Twist-BitsToBinders-CD20"]
    assert len(non_cart) == 10690
    non_cart_lab = non_cart[non_cart["binding_label"].notna()]
    assert len(non_cart_lab) == 9342
    assert len(g2) == 7143
    n_pos = int((g2["binding_label"] == 1).sum())
    n_neg = int((g2["binding_label"] == 0).sum())
    assert (n_pos, n_neg) == (1459, 5684)
    nonmb_lab = non_cart_lab[non_cart_lab["entity_type"] != "minibinder"]
    untested_mb_lab = non_cart_lab[(non_cart_lab["entity_type"] == "minibinder") & (non_cart_lab["is_tested"] != True)]
    assert len(g2) + len(nonmb_lab) + len(untested_mb_lab) == 9342

    # 2. Twist fourclass
    tw = master[master["source"] == "Twist-BitsToBinders-CD20"]
    assert tw["binding_label"].isna().all()
    assert tw["functional_label"].equals(tw["twist_fourclass"])
    vc = tw["twist_fourclass"].value_counts().to_dict()
    assert vc == {"Not Sig": 5941, "Not Recovered": 5186, "Up": 707, "Down": 166}, vc

    # 3. Zero Chinese chars
    for name, df in [("master", master), ("gate2", g2), ("combined_designs", cd)]:
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "str":
                assert not df[col].dropna().astype(str).str.contains(r"[\u4e00-\u9fff]", regex=True).any(), f"Chinese in {name}.{col}"

    # 4. Structure layer
    assert len(cd) == 5109
    assert int(cd["paratope_residues"].notna().sum()) == 5054
    assert int((cd["n_epitope_contact"] > 0).sum()) == 5107

    # 5. Hotspots & Heterogeneity
    assert int(hot["designable_hotspot"].sum()) == 52
    assert int(hot["cold_region"].sum()) == 20
    assert len(het) == 17 and int(het["n_designs"].sum()) == 3746 and int(het["n_clusters"].sum()) == 330
    gdf8 = het[het["target_group"] == "Anthropic::Latent GDF-8"].iloc[0]
    assert int(gdf8["n_designs"]) == 55 and int(gdf8["n_clusters"]) == 31

    # 6. P1_T7 canonicalized
    assert len(t7) == 15 and int(t7.isna().sum().sum()) == 0

    print("ALL AUDITED PAPER 1 INTEGRITY ASSERTIONS PASSED (1.1.0)!")
    print(f"  Master: {len(master):,} rows x {master.shape[1]} cols")
    print(f"  Primary set: {len(g2):,} rows ({n_pos:,} pos, {n_neg:,} neg; {100*n_pos/len(g2):.2f}%)")
    print(f"  Structure layer: {len(cd):,} designs ({int(cd['paratope_residues'].notna().sum()):,} modeled w/ paratope_residues; {int((cd['n_epitope_contact']>0).sum()):,} w/ >=1 target contact)")
    print(f"  Hotspots (exact BH-FDR): {int(hot['designable_hotspot'].sum())} designable hotspots, {int(hot['cold_region'].sum())} cold regions")
    print(f"  Heterogeneity (17 groups, n=55 Latent GDF-8): EGFR q={het.loc[het['target_group']=='Overath::EGFR::8e62b6ac24','q_bh'].iloc[0]:.6f}, PD-L1 q={het.loc[het['target_group']=='Anthropic::PD-L1','q_bh'].iloc[0]:.6f}, TREM2 q={het.loc[het['target_group']=='Anthropic::TREM2','q_bh'].iloc[0]:.6f}")


if __name__ == "__main__":
    main()
