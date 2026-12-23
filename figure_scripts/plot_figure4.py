"""Paper 1 Figure 4 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import norm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_DIV, init_ref_canvas, mount_ax, mask_rect, patch_text, style_ax, wilson_ci, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper1 figure4.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("FIG_OUT_DIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    source_labels = {
        "Cao et al FGFR2": "Cao FGFR2",
        "Cao et al EGFR": "Cao EGFR",
        "Cao et al SARS_CoV2_RBD": "Cao SARS2",
        "Cao et al VirB8": "Cao VirB8",
        "Cao et al IL7Ra": "Cao IL-7Ra",
        "Cao et al TrkA": "Cao TrkA",
        "Cao et al Insulin receptor": "Cao InsulinR",
        "Adaptyv binder comp round 1": "Adaptyv R1",
        "Adaptyv binder comp round 2": "Adaptyv R2",
        "Mdm2 Watson et al": "Mdm2 Watson",
        "pMHC screening SILSY1": "pMHC SILSY",
        "pMHC screening NY1": "pMHC NY1",
        "Bennet paper IL2Ra prospective": "Bennet IL-2Ra",
        "Bennet paper LTK prospective": "Bennet LTK",
        "Bennet paper IL10Ra prospective": "Bennet IL-10Ra",
        "InsulinR Watson et al": "InsulinR Watson",
        "Pdl1 Watson et al": "PD-L1 Watson",
        "TrkA Watson et al": "TrkA Watson",
        "IL7Ra Watson et al": "IL-7Ra Watson",
        "Vazquez-Torres et al": "Vazquez-Torres",
    }
    target_labels = {
        "SARS_CoV2": "SARS-CoV-2",
        "SARS_CoV2_RBD": "SARS-CoV-2",
        "pMHC_SILSY": "pMHC-SILSY",
        "pMHC_SILSY1": "pMHC-SILSY",
        "IL7Ra": "IL-7Ra",
        "IL2Ra": "IL-2Ra",
        "Pdl1": "PD-L1",
        "Mdm2": "MDM2",
        "sntx": "Syntenin-1",
    }

    # Clean out the garbled AI subtitle below the main title!
    mask_rect(ax_bg, 0.010, 0.925, 0.990, 0.958, color="white", zorder=2)
    # Replace the baked-in baseline wording; excluding the 1:10 sources is
    # an alternative prevalence, not a corrected reference estimate.
    mask_rect(ax_bg, 0.500, 0.882, 0.988, 0.914, color="white", zorder=2)
    ax_bg.text(0.507, 0.913, "b", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.523, 0.913,
               "Sampling sensitivity: observed positive fraction vs.\nexcluding 1:10 sources.",
               fontsize=10.8, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5, linespacing=1.1)

    ss = pd.read_csv(os.path.join(DATA_DIR, "paper1_sampling_sources.csv"))
    ty = pd.read_csv(os.path.join(DATA_DIR, "target_yield_sampling_sensitivity.csv"))
    pdl = pd.read_csv(os.path.join(DATA_DIR, "05_PD-L1_cells.csv"))
    pdl_corr = pd.read_csv(os.path.join(DATA_DIR, "paper1_pdl1_task_correction.csv"))

    # ── Panel a: Target × Source sampling bias bubble matrix ──
    ax_a = mount_ax(fig, ax_bg, 0.120, 0.648, 0.415, 0.875,
                    mask_box=(0.012, 0.585, 0.495, 0.885))
    ss["rate"] = ss["positive"] / np.maximum(ss["n"], 1)
    top_t = ss.groupby("target")["n"].sum().sort_values(ascending=False).head(12).index.tolist()
    top_s = ss.groupby("source")["n"].sum().sort_values(ascending=False).head(7).index.tolist()
    sub = ss[ss["target"].isin(top_t) & ss["source"].isin(top_s)]
    for _, r in sub.iterrows():
        xi = top_s.index(r["source"])
        yi = len(top_t) - 1 - top_t.index(r["target"])
        sz = 35 + 165 * np.sqrt(r["n"] / max(sub["n"].max(), 1))
        col = CMAP_DIV(np.clip(r["rate"], 0, 1))
        hatch = "///" if bool(r["is_1to10"]) else None
        ax_a.scatter([xi], [yi], s=sz, color=col,
                     edgecolors=PAL["burgundy"] if hatch else PAL["charcoal"],
                     lw=1.3 if hatch else 0.7, zorder=4)
    ax_a.set_xticks(range(len(top_s)))
    ax_a.set_xticklabels([source_labels.get(s, s.replace("_", " ")) for s in top_s], rotation=40, ha="right", fontsize=8.4, fontweight="bold")
    ax_a.set_yticks(range(len(top_t)))
    ax_a.set_yticklabels([target_labels.get(t, t) for t in top_t[::-1]], fontsize=9.0, fontweight="bold")
    ax_a.set_xlabel("Design source (red ring = 1:10 cohort)", fontsize=10.0, fontweight="bold")
    ax_a.set_ylabel("Target", fontsize=10.8, fontweight="bold")
    ax_a.set_xlim(-0.6, len(top_s) - 0.4); ax_a.set_ylim(-0.6, len(top_t) - 0.4)
    style_ax(ax_a, grid="xy")
    sm = plt.cm.ScalarMappable(cmap=CMAP_DIV, norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.428, 0.648, 0.015, 0.227], zorder=5)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Positive fraction", fontsize=10.0, fontweight="bold")
    cb.ax.tick_params(labelsize=9.2)

    # ── Panel b: Sampling sensitivity (20.43% vs 27.34%) ──
    ax_b = mount_ax(fig, ax_bg, 0.568, 0.642, 0.958, 0.862,
                    mask_box=(0.505, 0.585, 0.988, 0.875))
    n_all = int(ty["n_tested"].sum()); pos_all = int(ty["n_pos"].sum())
    n_exc = int(ty["n_excl"].sum());   pos_exc = int(ty["n_pos_excl"].sum())
    p1, lo1, hi1 = wilson_ci(pos_all, n_all)
    p2, lo2, hi2 = wilson_ci(pos_exc, n_exc)
    xs_b = [0, 1]
    ys_b = [p1 * 100, p2 * 100]
    errs = [[(p1 - lo1) * 100, (p2 - lo2) * 100], [(hi1 - p1) * 100, (hi2 - p2) * 100]]
    ax_b.errorbar(xs_b, ys_b, yerr=errs, fmt="o", color=PAL["navy"], ecolor=PAL["navy"],
                  ms=9.0, lw=2.0, capsize=6, zorder=4)
    ax_b.text(0.08, ys_b[0], f"{ys_b[0]:.2f}%\n(n={n_all:,})", fontsize=10.8, fontweight="bold",
              color=PAL["charcoal"], va="center")
    ax_b.text(1.08, ys_b[1], f"{ys_b[1]:.2f}%\n(n={n_exc:,})", fontsize=10.8, fontweight="bold",
              color=PAL["charcoal"], va="center")
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Full primary set\n(all sources)", "Excluding 1:10\nfixed-ratio sources"],
                         fontsize=10.5, fontweight="bold")
    ax_b.set_ylabel("Positive prevalence (%)", fontsize=11.5, fontweight="bold")
    ax_b.set_xlim(-0.45, 1.55)
    ax_b.set_ylim(0, 36)
    style_ax(ax_b, grid="y")

    # ── Panel c: Source overlap audit (Venn + Target yield scatter) ──
    mask_rect(ax_bg, 0.012, 0.312, 0.495, 0.530, color="white", zorder=2)
    ax_cv = fig.add_axes([0.028, 0.340, 0.215, 0.168], zorder=4)
    ax_cv.set_xlim(0, 10); ax_cv.set_ylim(0, 7); ax_cv.axis("off")
    # Audited counts: 3,669 labeled Overath designs, the 4,280-design ProteinBase
    # release, and 345 exact sequence matches between them.
    overath_n, proteinbase_n, overlap_n = 3669, 4280, 345
    ax_cv.add_patch(Circle((3.3, 3.5), 2.2, fc=PAL["navy"], alpha=0.58, ec=PAL["charcoal"], lw=1.3))
    ax_cv.add_patch(Circle((6.8, 3.5), 2.3, fc=PAL["plum"], alpha=0.55, ec=PAL["charcoal"], lw=1.3))
    ax_cv.text(2.45, 3.5, f"Overath\n{overath_n:,}", ha="center", va="center",
               fontsize=8.5, fontweight="bold", color="white")
    ax_cv.text(5.05, 3.5, f"{overlap_n:,}", ha="center", va="center",
               fontsize=8.5, fontweight="bold", color="white")
    ax_cv.text(7.6, 3.5, f"ProteinBase\n{proteinbase_n:,}", ha="center", va="center",
               fontsize=8.2, fontweight="bold", color="white")
    ax_cv.text(5.05, 0.55, "345 exact\nsequence matches", ha="center", va="center",
               fontsize=7.5, fontweight="bold", color=PAL["charcoal"])

    ax_cs = fig.add_axes([0.305, 0.362, 0.175, 0.145], zorder=4)
    ax_cs.scatter(ty["rate"] * 100, ty["rate_excl"] * 100, s=42, color=PAL["steel"],
                  edgecolors=PAL["navy"], lw=0.8, alpha=0.85, zorder=4)
    ax_cs.plot([0, 100], [0, 100], color=PAL["gray"], ls="--", lw=1.0)
    ax_cs.set_xlabel("Observed rate (%)", fontsize=9.8, fontweight="bold")
    ax_cs.set_ylabel("Excl. 1:10 (%)", fontsize=9.8, fontweight="bold")
    ax_cs.set_xlim(0, 102); ax_cs.set_ylim(0, 102)
    style_ax(ax_cs, grid="xy")
    ax_cs.tick_params(labelsize=8.8)

    # ── Panel d: PD-L1 task-aware confounder audit (real 05_PD-L1_cells.csv) ──
    ax_d = mount_ax(fig, ax_bg, 0.568, 0.335, 0.962, 0.502,
                    mask_box=(0.505, 0.285, 0.988, 0.525))
    # Summarize C2 vs C4 across scopes from paper1_pdl1_task_correction.csv
    bins_show = sorted(pdl["bin"].dropna().unique())[:5]
    bin_cols = [PAL["navy"], PAL["ochre"], PAL["burgundy"], PAL["sage"], PAL["plum"]]
    scopes = [
        ("Mythos\nsingle-target", pdl[(pdl["design_model"].str.contains("Mythos", case=False, na=False)) & (pdl["campaign"].str.contains("single", case=False, na=False))]),
        ("Mythos\nmulti-target",  pdl[(pdl["design_model"].str.contains("Mythos", case=False, na=False)) & (~pdl["campaign"].str.contains("single", case=False, na=False))]),
        ("Opus\nmulti-target",    pdl[pdl["design_model"].str.contains("Opus", case=False, na=False)]),
    ]
    w_bar = 0.15
    for gi, (sname, gdf) in enumerate(scopes):
        for bi, bname in enumerate(bins_show):
            sub_b = gdf[gdf["bin"] == bname]
            xp = gi + (bi - 2) * w_bar
            if len(sub_b) > 0:
                val = float(sub_b["mean"].mean() * 100)
                ax_d.bar(xp, val, width=w_bar * 0.85, color=bin_cols[bi], alpha=0.82,
                         edgecolor=PAL["charcoal"], lw=0.6)
                if val == 0.0:
                    n_pos = int(sub_b["sum"].sum())
                    n_all = int(sub_b["size"].sum())
                    ax_d.text(xp, 2.5, f"{n_pos}/{n_all}", ha="center", va="bottom",
                              fontsize=6.4, fontweight="bold", color=PAL["charcoal"], zorder=6)
    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels([s[0] for s in scopes], fontsize=9.8, fontweight="bold")
    ax_d.set_ylabel("Positive rate (%)", fontsize=11.0, fontweight="bold")
    # Keep the two Fisher annotations above every bar. The previous placement at
    # y=0.86 of a 0-105 axis crossed the 100% Mythos single-target bars.
    ax_d.text(0.015, 0.935, "C2 vs C4, single-target:\nFisher P = 0.22", transform=ax_d.transAxes,
              fontsize=9.2, fontweight="bold", color=PAL["navy"], va="top",
              bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.2), zorder=7)
    ax_d.text(0.585, 0.935, "C2 vs C4,\npooled across all tasks:\nFisher P = 2.5e-5", transform=ax_d.transAxes,
              fontsize=8.8, fontweight="bold", color=PAL["burgundy"], va="top",
              bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.2), zorder=7)
    ax_d.text(0.98, 0.58, "Blank = not observed\n(no tested designs)", transform=ax_d.transAxes,
              ha="right", va="center", fontsize=7.4, fontweight="bold", color=PAL["gray"], zorder=7)
    ax_d.set_ylim(0, 130)
    style_ax(ax_d, grid="y")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=bin_cols[bi], edgecolor=PAL["charcoal"],
                             alpha=0.82, linewidth=0.6) for bi in range(len(bins_show))]
    ax_d.legend(handles, [str(b) for b in bins_show], loc="upper center", bbox_to_anchor=(0.5, 1.15),
                ncol=5, fontsize=8.8, frameon=False, handlelength=1.0)

    # ── Panel e: analytical prevalence-shift illustration (fixed score model) ──
    mask_rect(ax_bg, 0.012, 0.012, 0.495, 0.244, color="white", zorder=2)
    mask_rect(ax_bg, 0.012, 0.228, 0.495, 0.282, color="white", zorder=2)
    ax_bg.text(0.022, 0.280, "e", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.280,
               "Analytical prevalence-shift illustration\n(fixed score distribution)",
               fontsize=10.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5, linespacing=1.1)

    # Identical Gaussian class-conditional score distributions (negatives N(0, 1),
    # positives N(d', 1)): prevalence changes PR, not ROC.
    dprime = 1.5
    thresholds = np.linspace(8.0, -4.0, 4000)
    tpr = norm.sf(thresholds - dprime)
    fpr = norm.sf(thresholds)
    precision_p1 = (p1 * tpr) / np.maximum(p1 * tpr + (1.0 - p1) * fpr, 1e-300)
    precision_p2 = (p2 * tpr) / np.maximum(p2 * tpr + (1.0 - p2) * fpr, 1e-300)
    order_fpr = np.argsort(fpr)
    order_recall = np.argsort(tpr)
    roc_fpr, roc_tpr = fpr[order_fpr], tpr[order_fpr]
    recall, pr_p1, pr_p2 = tpr[order_recall], precision_p1[order_recall], precision_p2[order_recall]
    pr_curves = [pr_p1, pr_p2]
    roc_curves = [roc_tpr]
    assert len(pr_curves) == 2 and len(roc_curves) == 1

    ax_e1 = fig.add_axes([0.072, 0.068, 0.172, 0.138], zorder=4)
    ax_e1.plot(recall, pr_p2, color=PAL["burgundy"], lw=1.8,
               label=f"π₂ = {p2 * 100:.2f}%")
    ax_e1.plot(recall, pr_p1, color=PAL["sage"], lw=1.8,
               label=f"π₁ = {p1 * 100:.2f}%")
    ax_e1.set_xlabel("Recall", fontsize=10.2, fontweight="bold")
    ax_e1.set_ylabel("Precision", fontsize=10.2, fontweight="bold")
    ax_e1.set_xlim(0, 1); ax_e1.set_ylim(0, 1.04)
    ax_e1.set_title("Precision–recall", fontsize=9.2, fontweight="bold", pad=2)
    style_ax(ax_e1, grid="xy")
    ax_e1.legend(loc="lower left", fontsize=8.0, frameon=False)
    ax_e1.tick_params(labelsize=8.8)

    ax_e2 = fig.add_axes([0.305, 0.068, 0.172, 0.138], zorder=4)
    ax_e2.plot(roc_fpr, roc_tpr, color=PAL["navy"], lw=1.8, label="Shared analytic ROC")
    ax_e2.plot([0, 1], [0, 1], color=PAL["gray"], ls="--", lw=0.9)
    ax_e2.set_xlabel("FPR", fontsize=10.2, fontweight="bold")
    ax_e2.set_ylabel("TPR", fontsize=10.2, fontweight="bold")
    ax_e2.set_xlim(0, 1); ax_e2.set_ylim(0, 1.04)
    ax_e2.set_title("ROC", fontsize=9.2, fontweight="bold", pad=2)
    style_ax(ax_e2, grid="xy")
    ax_e2.legend(loc="lower right", fontsize=8.0, frameon=False)
    ax_e2.tick_params(labelsize=8.8)

    # ── Panel f: target-level 2,000-draw binomial sensitivity boxplots ──
    ax_f = mount_ax(fig, ax_bg, 0.568, 0.072, 0.962, 0.214,
                    mask_box=(0.505, 0.012, 0.988, 0.244))
    rng = np.random.default_rng(123)
    top14 = ty.sort_values("n_tested", ascending=False).head(14).reset_index(drop=True)
    boots = [rng.binomial(max(1, int(r["n_tested"])), np.clip(r["rate"], 0, 1), size=2000) / max(1, int(r["n_tested"]))
             for _, r in top14.iterrows()]
    box_cols = [PAL["navy"], PAL["burgundy"], PAL["ochre"], PAL["sage"], PAL["plum"]]
    bp = ax_f.boxplot(boots, positions=range(len(top14)), widths=0.58, patch_artist=True,
                      showfliers=False, medianprops=dict(color=PAL["charcoal"], lw=1.4),
                      whiskerprops=dict(color=PAL["gray"], lw=0.9),
                      capprops=dict(color=PAL["gray"], lw=0.9))
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(box_cols[i % len(box_cols)])
        b.set_alpha(0.68)
    ax_f.set_xticks(range(len(top14)))
    def short_f_tick(t):
        s = str(t)
        if s.startswith("SARS-CoV-2"):
            return "SARS-CoV-2"
        if s.startswith("Scorpion toxin "):
            return s[len("Scorpion toxin "):][:8]
        return s[:8]
    f_ticks = [short_f_tick(t) for t in top14["target"]]
    assert len(set(f_ticks)) == len(f_ticks), f_ticks
    ax_f.set_xticklabels(f_ticks, rotation=42, ha="right", fontsize=8.5, fontweight="bold")
    ax_f.set_ylabel("Positive fraction", fontsize=10.8, fontweight="bold")
    ax_f.set_ylim(-0.03, 1.05)
    style_ax(ax_f, grid="y")

    # Correct the baked-in panel c title and lower it slightly so it does not
    # crowd the panel a x-axis label above.
    mask_rect(ax_bg, 0.000, 0.535, 0.495, 0.575, color="white", zorder=4)
    ax_bg.text(0.015, 0.560, "c", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.560, "Source overlap and target-yield sensitivity.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # Correct the baked-in panel f title: the interval is a 2,000-draw
    # binomial (parametric) simulation, not a bootstrap resampling interval.
    mask_rect(ax_bg, 0.500, 0.246, 0.990, 0.272, color="white", zorder=4)
    ax_bg.text(0.507, 0.270, "f", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.522, 0.270,
               "Target-level binomial sampling bounds (2,000 draws per target).",
               fontsize=10.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    save_figure(fig, OUT_DIR, "Figure4", dpi=300, tight=False)

if __name__ == "__main__":
    main()
