"""Paper 1 Figure 2 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.stats import gaussian_kde, mannwhitneyu, fisher_exact

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_BLUE, init_ref_canvas, mount_ax, mask_rect, patch_text, style_ax, wilson_ci, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper1 figure2.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("FIG_OUT_DIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    def short_target(t):
        s = str(t)
        if s == "SARS-CoV-2 RBD":
            return "SARS-CoV-2"
        if s.startswith("Scorpion toxin "):
            return s.replace("Scorpion toxin ", "")
        return s
    short_source = {
        "Overath2025-meta-analysis": "Overath 2025",
        "ProteinBase": "ProteinBase",
        "Anthropic-Claude-binder-design": "Anthropic Claude",
        "Anthropic-ScorpionToxin-Binders": "Anthropic scorpion",
        "Other": "Other",
    }

    mb = pd.read_csv(os.path.join(DATA_DIR, "minibinder_gate2_binary.csv"))
    decon = pd.read_csv(os.path.join(DATA_DIR, "entity_decontamination_before_after.csv"))
    src_sum = pd.read_csv(os.path.join(DATA_DIR, "source_summary.csv"))

    # ── Panel a (left flowchart preserved 100% verbatim; replace right strip plot) ──
    ax_ar = mount_ax(fig, ax_bg, 0.318, 0.654, 0.478, 0.748,
                     mask_box=(0.298, 0.614, 0.492, 0.768))
    retained_n = int(len(mb))
    retained_pos = int((mb["binding_label"] == 1.0).sum())
    removed_n = int((decon["old_primary_n"] - decon["new_primary_n"]).sum())
    removed_pos = int((decon["old_primary_pos"] - decon["new_primary_pos"]).sum())
    assert (removed_n, removed_pos) == (318, 69), (removed_n, removed_pos)
    p_ret, lo_ret, hi_ret = wilson_ci(retained_pos, retained_n)
    p_con, lo_con, hi_con = wilson_ci(removed_pos, removed_n)
    x_ar = np.array([0.0, 1.0])
    ax_ar.bar(x_ar, [p_ret, p_con], width=0.56, color=[PAL["burgundy"], PAL["steel"]],
              alpha=0.86, zorder=3)
    ax_ar.errorbar(x_ar, [p_ret, p_con],
                   yerr=[[p_ret - lo_ret, p_con - lo_con],
                         [hi_ret - p_ret, hi_con - p_con]],
                   fmt="none", ecolor=PAL["charcoal"],
                   capsize=4, lw=1.2, zorder=4)
    ax_ar.text(0.0, hi_ret + 0.012, f"{p_ret * 100:.2f}%\n{retained_pos:,}/{retained_n:,}",
               ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["charcoal"])
    ax_ar.text(1.0, hi_con + 0.012, f"{p_con * 100:.2f}%\n{removed_pos:,}/{removed_n:,}",
               ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PAL["charcoal"])
    ax_ar.set_xticks(x_ar)
    ax_ar.set_xticklabels(["Retained\nprimary", "Primary-set\nremovals"],
                          fontsize=7.8, fontweight="bold")
    ax_ar.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_ar.set_yticklabels(["0%", "10%", "20%", "30%"], fontsize=7.6)
    ax_ar.set_ylabel("Positive fraction", fontsize=9.6, fontweight="bold", labelpad=2)
    ax_ar.set_title("in binding assays", fontsize=10.5, fontweight="bold", pad=4)
    ax_ar.set_xlim(-0.52, 1.52)
    ax_ar.set_ylim(0.0, 0.335)
    ax_ar.set_xlabel("318 primary-set removals",
                     fontsize=6.4, fontweight="bold", labelpad=1)
    style_ax(ax_ar)

    # ── Panel b: Target-level binary label splits across 15 top target groups ──
    ax_b = mount_ax(fig, ax_bg, 0.562, 0.678, 0.962, 0.892,
                    mask_box=(0.505, 0.612, 0.988, 0.900))
    tg = (mb.groupby("target", as_index=False)
            .agg(n=("binding_label", "size"),
                 pos=("binding_label", lambda s: int((s == 1.0).sum()))))
    tg["rate"] = tg["pos"] / tg["n"]
    top15 = tg.sort_values("n", ascending=False).head(15).reset_index(drop=True)

    top15 = tg.sort_values("n", ascending=False).head(15).copy()
    top15["neg"] = top15["n"] - top15["pos"]
    plot_df = top15.sort_values("n", ascending=True).reset_index(drop=True)
    y_b = np.arange(len(plot_df))
    total_pos = int((mb["binding_label"] == 1.0).sum())
    total_neg = int((mb["binding_label"] == 0.0).sum())
    ax_b.barh(y_b, plot_df["pos"], height=0.72, color=PAL["burgundy"], alpha=0.86,
              label=f"Positives (total {total_pos:,})", zorder=3)
    ax_b.barh(y_b, plot_df["neg"], left=plot_df["pos"], height=0.72, color=PAL["steel"],
              alpha=0.86, label=f"Negatives (total {total_neg:,})", zorder=3)
    max_top15 = int(plot_df["n"].max())
    for yi, row in plot_df.iterrows():
        ax_b.text(row["n"] + max_top15 * 0.012, yi,
                  f"{int(row['pos']):,}+{int(row['neg']):,}={int(row['n']):,} ({row['rate'] * 100:.1f}%)",
                  va="center", ha="left", fontsize=7.2, fontweight="bold", color=PAL["charcoal"])
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([short_target(t) for t in plot_df["target"]], fontsize=8.8, fontweight="bold")
    ax_b.set_xlabel("Number of primary-set labels", fontsize=10.0, fontweight="bold", labelpad=2)
    ax_b.set_xlim(0, max_top15 * 1.62)
    ax_b.set_ylim(-0.65, len(plot_df) - 0.35)
    style_ax(ax_b, grid="x")
    ax_b.tick_params(axis="x", labelsize=8.6)
    ax_b.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white",
                edgecolor="none", framealpha=0.95, handlelength=1.1, borderpad=0.4)

    # ── Panel c: Cross-target AA composition cosine similarity heatmap ──
    ax_c = mount_ax(fig, ax_bg, 0.135, 0.342, 0.418, 0.558,
                    mask_box=(0.012, 0.275, 0.495, 0.568))
    top12_names = top15["target"].head(12).tolist()
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    vecs = []
    for t in top12_names:
        seqs = mb.loc[mb["target"] == t, "binder_sequence"].dropna().astype(str).tolist()
        joined = "".join(seqs)
        tot = max(1, len(joined))
        vecs.append(np.array([joined.count(a) / tot for a in aas]))
    V = np.vstack(vecs)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    sim = (V @ V.T) / np.maximum(norms @ norms.T, 1e-9)
    # Rescale off-diagonal contrast cleanly into [0, 100] similarity index
    sim_disp = np.clip((sim - 0.72) / 0.28 * 100.0, 0, 100)
    np.fill_diagonal(sim_disp, 100.0)
    im = ax_c.imshow(sim_disp, cmap=CMAP_BLUE, vmin=0, vmax=100, aspect="auto")
    ax_c.set_xticks(range(len(top12_names)))
    ax_c.set_yticks(range(len(top12_names)))
    short_lbls = [short_target(t) for t in top12_names]
    ax_c.set_xticklabels(short_lbls, rotation=45, ha="right", fontsize=8.8, fontweight="bold")
    ax_c.set_yticklabels(short_lbls, fontsize=8.8, fontweight="bold")
    for k in range(len(top12_names) + 1):
        ax_c.axhline(k - 0.5, color="white", lw=0.6)
        ax_c.axvline(k - 0.5, color="white", lw=0.6)
    cax = fig.add_axes([0.432, 0.342, 0.016, 0.216], zorder=5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Rescaled composition similarity\n(0.72–1.0 → 0–100)", fontsize=8.5, fontweight="bold")
    cb.ax.tick_params(labelsize=9.5)

    # ── Panel d: Real readout distributions (top KDE + bottom 3 boxplots) ──
    mask_rect(ax_bg, 0.505, 0.268, 0.988, 0.566, color="white", zorder=2)
    ax_dt = fig.add_axes([0.562, 0.470, 0.395, 0.088], zorder=4)
    pos_ent = pd.to_numeric(mb.loc[mb["binding_label"] == 1.0, "seq_entropy"], errors="coerce").dropna().values
    neg_ent = pd.to_numeric(mb.loc[mb["binding_label"] == 0.0, "seq_entropy"], errors="coerce").dropna().values
    xs = np.linspace(2.6, 4.4, 200)
    kp = gaussian_kde(pos_ent)(xs)
    kn = gaussian_kde(neg_ent)(xs)
    ax_dt.fill_between(xs, kp, color=PAL["burgundy"], alpha=0.35)
    ax_dt.plot(xs, kp, color=PAL["burgundy"], lw=1.6, label="Positive")
    ax_dt.fill_between(xs, kn, color=PAL["steel"], alpha=0.35)
    ax_dt.plot(xs, kn, color=PAL["steel"], lw=1.6, label="Negative")
    ax_dt.axvline(np.median(pos_ent), color=PAL["burgundy"], ls="--", lw=1.0)
    ax_dt.axvline(np.median(neg_ent), color=PAL["steel"], ls="--", lw=1.0)
    _, p_ent = mannwhitneyu(pos_ent, neg_ent)
    ax_dt.text(0.72, 0.45, f"P = {p_ent:.1e}" if p_ent > 1e-4 else "P < 0.001",
               transform=ax_dt.transAxes, fontsize=10.0, fontweight="bold", color=PAL["charcoal"])
    ax_dt.set_ylabel("Density", fontsize=10.8, fontweight="bold")
    ax_dt.set_xlabel("Sequence entropy (bits)", fontsize=10.2, fontweight="bold", labelpad=2)
    style_ax(ax_dt, grid="y")
    ax_dt.legend(loc="upper right", fontsize=9.8, frameon=False)

    # Bottom 3 real boxplots: Sequence length, Entropy, -log10(Kd)
    pos_len = pd.to_numeric(mb.loc[mb["binding_label"] == 1.0, "binder_len"], errors="coerce").dropna().values
    neg_len = pd.to_numeric(mb.loc[mb["binding_label"] == 0.0, "binder_len"], errors="coerce").dropna().values
    pos_kd = pd.to_numeric(mb.loc[mb["binding_label"] == 1.0, "kd_accepted_nM"], errors="coerce").dropna().values
    pos_kd = -np.log10(np.clip(pos_kd, 0.01, 1e6) * 1e-9)

    specs = [
        ("Sequence\nlength (aa)", pos_len[(pos_len >= 35) & (pos_len <= 130)], neg_len[(neg_len >= 35) & (neg_len <= 130)]),
        ("Sequence\nentropy (bits)", pos_ent, neg_ent),
        ("Measured\npKd (-log10 M)", pos_kd, None),
    ]
    for idx, (lbl, vp, vn) in enumerate(specs):
        ax_bsub = fig.add_axes([0.562 + idx * 0.136, 0.308, 0.118, 0.125], zorder=4)
        if vn is None:
            bp = ax_bsub.boxplot([vp], positions=[0], widths=0.52, patch_artist=True,
                                 showfliers=False, medianprops=dict(color=PAL["charcoal"], lw=1.6),
                                 whiskerprops=dict(color=PAL["charcoal"], lw=1.0),
                                 capprops=dict(color=PAL["charcoal"], lw=1.0))
            bp["boxes"][0].set_facecolor(PAL["burgundy"]); bp["boxes"][0].set_alpha(0.75)
            ymax = np.percentile(vp, 95)
            ymin = np.percentile(vp, 5)
            ax_bsub.text(1.0, np.median(vp), "No\naccepted Kd", ha="center", va="center",
                         fontsize=7.2, fontweight="bold", color=PAL["charcoal"])
            ax_bsub.set_xlim(-0.5, 1.5)
        else:
            bp = ax_bsub.boxplot([vp, vn], positions=[0, 1], widths=0.52, patch_artist=True,
                                 showfliers=False, medianprops=dict(color=PAL["charcoal"], lw=1.6),
                                 whiskerprops=dict(color=PAL["charcoal"], lw=1.0),
                                 capprops=dict(color=PAL["charcoal"], lw=1.0))
            bp["boxes"][0].set_facecolor(PAL["burgundy"]); bp["boxes"][0].set_alpha(0.75)
            bp["boxes"][1].set_facecolor(PAL["steel"]);    bp["boxes"][1].set_alpha(0.75)
            ymax = max(np.percentile(vp, 95), np.percentile(vn, 95))
            ymin = min(np.percentile(vp, 5), np.percentile(vn, 5))
        ax_bsub.set_xticks([0, 1])
        ax_bsub.set_xticklabels(["Pos", "Neg"], fontsize=9.5, fontweight="bold")
        ax_bsub.set_xlabel(lbl, fontsize=9.5, fontweight="bold", labelpad=3)
        ax_bsub.set_ylim(ymin * 0.92, ymax * 1.15)
        style_ax(ax_bsub, grid="y")
        ax_bsub.tick_params(axis="y", labelsize=9.0)

    # ── Panel e: Functional label reconciliation (Venn + 2x2 table) ──
    mask_rect(ax_bg, 0.012, 0.015, 0.495, 0.212, color="white", zorder=2)
    ax_ev = fig.add_axes([0.032, 0.035, 0.255, 0.172], zorder=4)
    ax_ev.set_xlim(0, 10); ax_ev.set_ylim(0, 6.8); ax_ev.axis("off")
    # Twist CAR-T and binding-assay final labels are disjoint layers. The binding-assay
    # circle is subdivided into its three label categories, including the five untested
    # Latent GDF-8 records (7,143 + 2,194 + 5 = 9,342).
    ax_ev.add_patch(Circle((2.55, 3.15), 2.10, fc=PAL["steel"], alpha=0.45, ec=PAL["navy"], lw=1.5))
    ax_ev.add_patch(Circle((7.35, 3.15), 2.25, fc=PAL["ochre"], alpha=0.45, ec=PAL["ochre"], lw=1.5))
    ax_ev.text(2.55, 3.15, "12,000\nCAR-T", ha="center", va="center", fontsize=10.2, fontweight="bold", color=PAL["charcoal"])
    ax_ev.text(7.35, 4.25, "Primary\n7,143", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["charcoal"])
    ax_ev.text(7.35, 3.15, "Non-minibinder\n2,194", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["charcoal"])
    ax_ev.text(7.35, 2.05, "Untested Latent\nGDF-8: 5", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["charcoal"])
    ax_ev.text(0.35, 6.15, "Twist CAR-T\nfunctional records", fontsize=9.8, fontweight="bold", color=PAL["charcoal"], va="top")
    ax_ev.text(9.7, 0.25, "Binding-assay\nfinal labels (9,342)", fontsize=9.8, fontweight="bold", color=PAL["charcoal"], ha="right", va="bottom")

    ax_et = fig.add_axes([0.312, 0.035, 0.178, 0.172], zorder=4)
    ax_et.set_xlim(0, 2); ax_et.set_ylim(0, 2.7); ax_et.axis("off")
    ax_et.text(1.0, 2.52, "Label reconciliation", ha="center", va="center", fontsize=10.5, fontweight="bold")
    cells = [
        (0, 1.1, "Pos\n1,459\n20.4%", "#E9ECEF"),
        (1, 1.1, "Neg\n5,684\n79.6%", "#EEF3F8"),
        (0, 0.25, "Up/Down\n873\n7.3%", "#FBF0E4"),
        (1, 0.25, "NS/NR\n11,127\n92.7%", "#F7E6D5"),
    ]
    for cx, cy, txt, col in cells:
        ax_et.add_patch(Rectangle((cx, cy), 0.96, 0.80, fc=col, ec=PAL["gray"], lw=0.9))
        ax_et.text(cx + 0.48, cy + 0.40, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAL["charcoal"])
    ax_et.text(1.0, 2.34, "Top row: primary labels (n = 7,143)\nBottom row: Twist functional (n = 12,000)",
               ha="center", va="center", fontsize=6.6, fontweight="bold", color=PAL["charcoal"], linespacing=1.05)
    ax_et.text(1.0, 0.05, "Curated master total = 22,690", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["navy"])

    # ── Panel f: Source distribution donut chart (real counts) ──
    mask_rect(ax_bg, 0.505, 0.015, 0.988, 0.212, color="white", zorder=2)
    ax_f = fig.add_axes([0.525, 0.028, 0.285, 0.178], zorder=4)
    src_counts = mb["source"].value_counts()
    top_s = src_counts.head(4)
    other_n = int(src_counts.iloc[4:].sum()) if len(src_counts) > 4 else 0
    labels_f = list(top_s.index) + (["Other"] if other_n > 0 else [])
    vals_f = list(top_s.values) + ([other_n] if other_n > 0 else [])
    donut_cols = [PAL["burgundy"], PAL["steel"], PAL["sage"], PAL["plum"], PAL["ochre"]][:len(vals_f)]
    tot_f = sum(vals_f)
    wedges, _ = ax_f.pie(vals_f, colors=donut_cols, startangle=90, counterclock=False,
                         wedgeprops=dict(width=0.38, edgecolor="white", lw=1.6))
    ax_f.text(0, 0, f"n = {tot_f:,}\nprimary", ha="center", va="center", fontsize=10.5, fontweight="bold", color=PAL["charcoal"])

    ax_fl = fig.add_axes([0.805, 0.032, 0.180, 0.172], zorder=4)
    ax_fl.axis("off")
    for idx, (lab, val, col) in enumerate(zip(labels_f, vals_f, donut_cols)):
        yy = 0.86 - idx * 0.19
        ax_fl.scatter([0.06], [yy], s=65, color=col, transform=ax_fl.transAxes)
        short = short_source.get(lab, str(lab).replace("_", " "))
        ax_fl.text(0.16, yy, f"{short}\n{val:,} ({val/tot_f*100:.1f}%)",
                   transform=ax_fl.transAxes, fontsize=9.2, fontweight="bold",
                   color=PAL["charcoal"], va="center", linespacing=1.08)

    # Correct baked-in panel titles and restore their panel letters.
    mask_rect(ax_bg, 0.500, 0.900, 0.988, 0.928, color="white", zorder=4)
    ax_bg.text(0.500, 0.926, "b", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.523, 0.926,
               "Target-level label counts and observed positive fractions.",
               fontsize=10.8, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)
    mask_rect(ax_bg, 0.500, 0.220, 0.988, 0.250, color="white", zorder=4)
    ax_bg.text(0.505, 0.248, "f", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.520, 0.248, "Source distribution of curated candidates.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)
    # Correct the baked-in panel c title: the matrix is amino-acid composition similarity.
    mask_rect(ax_bg, 0.000, 0.572, 0.495, 0.600, color="white", zorder=4)
    ax_bg.text(0.012, 0.598, "c", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.598, "Cross-target binder composition similarity.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # Reconcile 269 + 22 BoltzGen + 27 other/peptide = 318 primary-set removals
    # in the preserved reference-art flow, and report records rather than sequences.
    mask_rect(ax_bg, 0.070, 0.711, 0.253, 0.756, color="#F5F6F8", zorder=4)
    ax_bg.text(
        0.076, 0.752,
        "Step 2: 269 ProteinBase VHH/scFv\n22 BoltzGen homologues\n"
        "27 other/peptide\n318 primary-set removals",
        fontsize=6.6, fontweight="bold", color=PAL["charcoal"],
        ha="left", va="top", linespacing=1.0, zorder=5)
    mask_rect(ax_bg, 0.070, 0.643, 0.269, 0.687, color="#DFE8EF", zorder=4)
    ax_bg.text(
        0.169, 0.682,
        "Output: De-contaminated primary\nset of 7,143 minibinder records\n"
        "(6,429 unique sequences)",
        fontsize=6.1, fontweight="bold", color=PAL["charcoal"],
        ha="center", va="top", linespacing=0.98, zorder=5)

    # The readout panel shows the assay distributions, not a threshold-calibration
    # analysis; replace the baked-in title accordingly.
    mask_rect(ax_bg, 0.500, 0.572, 0.988, 0.600, color="white", zorder=4)
    ax_bg.text(0.505, 0.598, "d", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.531, 0.598, "Binding-assay readout distributions.",
               fontsize=11.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    save_figure(fig, OUT_DIR, "Figure2", dpi=300, tight=False)

if __name__ == "__main__":
    main()
