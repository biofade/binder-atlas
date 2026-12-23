"""Paper 1 Figure 1 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import json
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, init_ref_canvas, mount_ax, mask_rect, paste_crop, patch_text, style_ax, wilson_ci, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper1 figure1.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("FIG_OUT_DIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    def short_target(t):
        s = str(t)
        if s == "SARS-CoV-2 RBD":
            return "SARS-CoV-2"
        return s

    # Panels a, b, c remain 100% pixel-identical to the reference artwork!
    # Load real datasets for panels d, e, f
    mb = pd.read_csv(os.path.join(DATA_DIR, "minibinder_gate2_binary.csv"))
    cl = pd.read_csv(os.path.join(DATA_DIR, "combined_epitope_clusters.csv"))

    # ── Panel d: Target coverage & real observed positive fraction ──
    mask_rect(ax_bg, 0.512, 0.236, 0.985, 0.432, color="white", zorder=2)
    tg = (mb.groupby("target", as_index=False)
            .agg(n=("binding_label", "size"),
                 pos=("binding_label", lambda s: int((s == 1.0).sum()))))
    tg["rate"] = tg["pos"] / tg["n"]
    top8 = tg.sort_values("n", ascending=False).head(8).sort_values("n", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(top8))
    ax_dn = fig.add_axes([0.607, 0.278, 0.118, 0.150], zorder=4)
    ax_dr = fig.add_axes([0.775, 0.278, 0.135, 0.150], zorder=4)

    ax_dn.barh(y_pos, top8["n"].values, height=0.64, color=PAL["steel"], alpha=0.80, zorder=3)
    for i, row in top8.iterrows():
        ax_dn.text(row["n"] * 1.015, i, f"{int(row['n']):,}", va="center", ha="left",
                   fontsize=8.4, fontweight="bold", color=PAL["charcoal"], zorder=5)
        rate = row["rate"]
        _, lo, hi = wilson_ci(row["pos"], row["n"])
        ax_dr.errorbar([rate], [i], xerr=[[rate - lo], [hi - rate]], fmt="o",
                       color=PAL["burgundy"], ecolor=PAL["burgundy"], ms=6.5,
                       lw=1.2, capsize=2.6, zorder=4)
        ax_dr.text(min(0.985, hi + 0.025), i, f"{rate * 100:.1f}%", va="center", ha="left",
                   fontsize=8.0, fontweight="bold", color=PAL["charcoal"])

    ax_dn.set_yticks(y_pos)
    ax_dn.set_yticklabels([short_target(t) for t in top8["target"]], fontsize=9.4, fontweight="bold")
    ax_dn.set_xlabel("Tested candidates", fontsize=9.2, fontweight="bold", labelpad=2)
    ax_dn.set_ylabel("Target group", fontsize=9.6, fontweight="bold", labelpad=3)
    ax_dn.set_xlim(0, top8["n"].max() * 1.18)
    ax_dn.set_ylim(-0.6, len(top8) - 0.4)
    style_ax(ax_dn, grid="x")
    ax_dn.tick_params(axis="x", labelsize=8.2)

    ax_dr.set_yticks(y_pos)
    ax_dr.set_yticklabels([])
    ax_dr.set_ylim(-0.6, len(top8) - 0.4)
    ax_dr.set_xlim(0.0, 1.0)
    ax_dr.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_dr.set_xlabel("Positive fraction (Wilson 95% CI)", fontsize=8.6, fontweight="bold", labelpad=2)
    style_ax(ax_dr, grid="x")
    ax_dr.tick_params(axis="x", labelsize=8.2)
    ax_dr.tick_params(axis="y", left=False)

    # ── Panel e: Interface-bin cluster size & composition distribution ──
    ax_e = mount_ax(fig, ax_bg, 0.092, 0.056, 0.478, 0.194,
                    mask_box=(0.015, 0.012, 0.492, 0.198))
    def parse_epitope(s):
        if pd.isna(s) or not str(s).strip():
            return set()
        return set(json.loads(s))

    cl_all = cl.copy()
    cl_all["ep_set"] = cl_all["rep_epitope"].map(parse_epitope)
    cl_nonempty = cl_all[cl_all["ep_set"].map(len) > 0].copy()
    cl_empty = cl_all[cl_all["ep_set"].map(len) == 0].copy()

    cl_nonempty["state"] = np.where(
        cl_nonempty["n_pos"] > 0, "positive",
        np.where(cl_nonempty["success_rate"].isna(), "unlabeled", "negative_only"))
    bin_labels = ["1–2", "3–5", "6–10", "11–25", "26–100", ">100"]
    bins = [0, 2, 5, 10, 25, 100, np.inf]
    cl_nonempty["size_bin"] = pd.cut(cl_nonempty["n_designs"], bins=bins,
                                     labels=bin_labels, right=True)
    pos_counts = [int(((cl_nonempty["size_bin"] == b) &
                       (cl_nonempty["state"] == "positive")).sum()) for b in bin_labels]
    neg_counts = [int(((cl_nonempty["size_bin"] == b) &
                       (cl_nonempty["state"] == "negative_only")).sum()) for b in bin_labels]
    unlabeled_counts = [int(((cl_nonempty["size_bin"] == b) &
                             (cl_nonempty["state"] == "unlabeled")).sum()) for b in bin_labels]

    pos_clusters = int((cl_nonempty["state"] == "positive").sum())
    neg_only_clusters = int((cl_nonempty["state"] == "negative_only").sum())
    unlabeled_clusters = int((cl_nonempty["state"] == "unlabeled").sum())
    total_plotted_clusters = pos_clusters + neg_only_clusters + unlabeled_clusters

    x_bins = np.arange(len(bin_labels))
    ax_e.bar(x_bins, neg_counts, width=0.68, color=PAL["steel"], alpha=0.82, zorder=3,
             label=f"Labeled negative-only (n = {neg_only_clusters})")
    ax_e.bar(x_bins, pos_counts, bottom=neg_counts, width=0.68,
             color=PAL["burgundy"], alpha=0.86, zorder=3,
             label=f"With ≥1 positive (n = {pos_clusters})")
    top_bottom = np.array(neg_counts) + np.array(pos_counts)
    ax_e.bar(x_bins, unlabeled_counts, bottom=top_bottom, width=0.68,
             color="#E8EAED", edgecolor=PAL["slate"], hatch="///", linewidth=0.8, zorder=3,
             label=f"Unlabeled, no binding label (n = {unlabeled_clusters})")
    totals = top_bottom + np.array(unlabeled_counts)
    for xi, total in zip(x_bins, totals):
        ax_e.text(xi, total + 6, f"{int(total)}", ha="center", va="bottom",
                  fontsize=9.0, fontweight="bold", color=PAL["charcoal"])
    max_cluster = int(cl_nonempty["n_designs"].max())
    xtick_labels = bin_labels[:-1] + [f">100\n(max {max_cluster:,})"]
    ax_e.set_xticks(x_bins)
    ax_e.set_xticklabels(xtick_labels, fontsize=9.6, fontweight="bold")
    ax_e.set_xlabel("Cluster size bin (candidates)", fontsize=11.0, fontweight="bold", labelpad=3)
    ax_e.set_ylabel("Count of clusters", fontsize=11.0, fontweight="bold", labelpad=4)
    ax_e.set_xlim(-0.65, len(bin_labels) - 0.35)
    ax_e.set_ylim(0, totals.max() * 1.22)
    style_ax(ax_e, grid="y")
    handles_e, labels_e = ax_e.get_legend_handles_labels()
    ax_e.legend([handles_e[1], handles_e[0], handles_e[2]],
                [labels_e[1], labels_e[0], labels_e[2]],
                loc="upper right", fontsize=8.2, frameon=False, handletextpad=0.4,
                labelspacing=0.35)

    # ── Panel f: Sequence length distribution by design source ──
    ax_f = mount_ax(fig, ax_bg, 0.585, 0.056, 0.962, 0.194,
                    mask_box=(0.512, 0.012, 0.985, 0.198))
    source_map = {
        "Anthropic-Claude-binder-design": "Anthropic",
        "Anthropic-ScorpionToxin-Binders": "Anthropic",
        "Overath2025-meta-analysis": "Overath",
        "ProteinBase": "ProteinBase",
        "BoltzGen-Adaptyv": "BoltzGen",
        "Adaptyv-EGFR-R2": "Other",
    }
    unknown_sources = sorted(set(mb["source"]) - set(source_map))
    if unknown_sources:
        raise ValueError(f"Unmapped source names: {unknown_sources}")
    mb["src_grp"] = mb["source"].map(source_map)
    order = ["Anthropic", "Overath", "ProteinBase", "BoltzGen"]
    colors = [PAL["steel"], PAL["sage"], PAL["ochre"], PAL["plum"]]
    data_list = []
    bucket_counts = {}
    for name in order:
        vals = pd.to_numeric(mb.loc[mb["src_grp"] == name, "binder_len"], errors="coerce").dropna().values
        vals = vals[(vals >= 30) & (vals <= 145)]
        if len(vals) == 0:
            raise ValueError(f"Empty sequence-length bucket for source group {name}")
        bucket_counts[name] = len(vals)
        data_list.append(vals)
    assert bucket_counts["BoltzGen"] == 24, bucket_counts
    assert bucket_counts["ProteinBase"] == 2110, bucket_counts
    other_vals = pd.to_numeric(mb.loc[mb["src_grp"] == "Other", "binder_len"], errors="coerce").dropna().values
    assert int(((other_vals >= 30) & (other_vals <= 145)).sum()) == 2

    positions = np.arange(1, 5)
    parts = ax_f.violinplot(data_list, positions=positions, widths=0.68,
                            showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_edgecolor(PAL["charcoal"])
        body.set_linewidth(0.9)
        body.set_alpha(0.58)

    for pos, vals, col in zip(positions, data_list, colors):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        lo, hi = np.percentile(vals, [5, 95])
        ax_f.plot([pos, pos], [lo, hi], color=PAL["charcoal"], lw=1.2, zorder=4)
        ax_f.add_patch(plt.Rectangle((pos - 0.10, q1), 0.20, q3 - q1,
                                     fc=col, ec=PAL["charcoal"], lw=1.0, zorder=5))
        ax_f.plot([pos - 0.10, pos + 0.10], [med, med], color=PAL["charcoal"], lw=1.8, zorder=6)

    ax_f.set_xticks(positions)
    ax_f.set_xticklabels([f"{name}\n(n = {bucket_counts[name]:,})" for name in order],
                         fontsize=9.4, fontweight="bold")
    ax_f.set_ylabel("Sequence length (aa)", fontsize=11.5, fontweight="bold", labelpad=4)
    ax_f.set_xlabel("Design source", fontsize=11.5, fontweight="bold", labelpad=3)
    ax_f.set_xlim(0.45, 4.65)
    ax_f.set_ylim(32, 138)
    style_ax(ax_f, grid="y")

    # Preserve the 4 crisp scaffold ribbon mini-icons from the reference right inside Panel f!
    icon_boxes = [
        ((0.635, 0.143, 0.678, 0.180), (0.638, 0.152, 0.676, 0.186)),
        ((0.728, 0.143, 0.772, 0.180), (0.730, 0.152, 0.768, 0.186)),
        ((0.822, 0.143, 0.868, 0.180), (0.824, 0.152, 0.862, 0.186)),
        ((0.916, 0.143, 0.960, 0.180), (0.916, 0.152, 0.954, 0.186)),
    ]
    for src_b, dst_b in icon_boxes:
        paste_crop(fig, REF_PATH, src_b, dst_b, zorder=7)

    # Correct the baked-in panel d title (the reference art says "17 target groups").
    mask_rect(ax_bg, 0.540, 0.432, 0.988, 0.480, color="white", zorder=4)
    ax_bg.text(0.600, 0.478,
               "Target coverage and positive fraction\n"
               "across displayed target groups.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)
    # Correct the reference-art axis-label typo on the schematic contact bar chart.
    mask_rect(ax_bg, 0.299, 0.245, 0.316, 0.315, color="white", zorder=4)
    ax_bg.text(0.308, 0.278, "Contacts", rotation=90, fontsize=10.5,
               fontweight="bold", color=PAL["charcoal"], ha="center", va="center", zorder=5)

    # Reconcile the 318 primary-set removals in the reference-art audit box:
    # 269 ProteinBase + 22 BoltzGen + 27 other/peptide = 318.
    mask_rect(ax_bg, 0.548, 0.902, 0.825, 0.930, color="white", zorder=4)
    ax_bg.text(0.602, 0.928, "Entity-type reclassification audit",
               fontsize=8.8, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)
    mask_rect(ax_bg, 0.595, 0.845, 0.720, 0.902, color="white", zorder=4)
    ax_bg.text(
        0.602, 0.899,
        "269 ProteinBase\nnanobodies/scFvs\n22 BoltzGen\n27 other/peptide\n318 removed",
        fontsize=6.8, fontweight="bold", color=PAL["charcoal"],
        ha="left", va="top", linespacing=1.08, zorder=5)

    # Keep the 55 source-annotation-only designs outside the 5,054-model denominator.
    mask_rect(ax_bg, 0.242, 0.510, 0.520, 0.628, color="white", zorder=4)
    ax_bg.text(
        0.409, 0.621,
        "Models used for\ncontact extraction\n(n = 5,054: 1,385 Anthropic,\n3,669 Overath)\n"
        "55 source-annotation-only designs\n(no extracted model)",
        fontsize=7.8, fontweight="bold", color=PAL["charcoal"],
        ha="center", va="top", linespacing=1.12, zorder=5)

    # Correct the duplicated L53 label in the TREM2 C4 inset: the adjacent
    # C4 contact residue is L54 (the main text lists L53 and L54 among the eight
    # residues at >=0.70).  The lower-left duplicate is the L54 position.
    mask_rect(ax_bg, 0.341, 0.313, 0.372, 0.331, color="white", zorder=6)
    ax_bg.text(0.356, 0.322, "L54", fontsize=9.8, fontweight="bold",
               color=PAL["charcoal"], ha="center", va="center", zorder=7)

    # Final integrity assertions for the 419 non-empty contact clusters.
    assert len(cl_all) == 421
    assert len(cl_empty) == 2
    assert total_plotted_clusters == 419
    assert pos_clusters == 106 and neg_only_clusters == 276 and unlabeled_clusters == 37

    save_figure(fig, OUT_DIR, "Figure1", dpi=300, tight=False)

if __name__ == "__main__":
    main()
