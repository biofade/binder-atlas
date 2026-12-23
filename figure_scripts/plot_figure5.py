"""Paper 1 Figure 5 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import chi2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, init_ref_canvas, mount_ax, mask_rect, patch_text, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper1 figure5.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("FIG_OUT_DIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    def short_group(t):
        s = str(t)
        if s.startswith("Overath::"):
            return "Overath::" + s.split("::")[1]
        return s
    def axis_group(t):
        s = str(t)
        if s.startswith("Overath::"):
            return "O-" + s.split("::")[1]
        if s.startswith("Anthropic::"):
            return "A-" + s.split("::", 1)[1]
        return s

    # Panel a (Monte Carlo permutation schematic) stays 100% pixel-identical!
    ax_bg.text(0.030, 0.626,
               "100,000 permutations per group (17 eligible groups; 3,746 tested designs)",
               fontsize=9.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=6)
    h17 = pd.read_csv(os.path.join(DATA_DIR, "P1_heterogeneity_17groups.csv"))
    h17["q_use"] = pd.to_numeric(h17["q_bh_perm"], errors="coerce").fillna(1.0)
    h17["p_use"] = pd.to_numeric(h17["p_perm"], errors="coerce").fillna(1.0)
    h17["neglogq"] = -np.log10(np.clip(h17["q_use"], 1e-6, 1.0))

    # ── Panel b: 2x2 Empirical null vs observed chi2 for top 4 target groups ──
    mask_rect(ax_bg, 0.505, 0.620, 0.988, 0.878, color="white", zorder=2)
    top4 = h17.sort_values("p_use").head(4).reset_index(drop=True)
    b_cols = [PAL["steel"], PAL["plum"], PAL["burgundy"], PAL["sage"]]
    pos_b = [
        (0.558, 0.785, 0.182, 0.078),
        (0.778, 0.785, 0.182, 0.078),
        (0.558, 0.660, 0.182, 0.078),
        (0.778, 0.660, 0.182, 0.078),
    ]
    for i, row in top4.iterrows():
        x0, y0, w, h = pos_b[i]
        ax_bi = fig.add_axes([x0, y0, w, h], zorder=4)
        df_k = max(1, int(row["df"]))
        obs = float(row["chi2"])
        xmax = max(obs * 1.25, chi2.ppf(0.995, df_k) * 1.15)
        xs = np.linspace(0.01, xmax, 250)
        ys = chi2.pdf(xs, df_k)
        ax_bi.fill_between(xs, ys, color=b_cols[i], alpha=0.45)
        ax_bi.plot(xs, ys, color=b_cols[i], lw=1.6)
        ax_bi.annotate("", xy=(obs, 0), xytext=(obs, ys.max() * 0.45),
                       arrowprops=dict(arrowstyle="->", color=PAL["charcoal"], lw=1.4))
        ax_bi.text(0.52, 0.62, f"P = {row['p_use']:.4g}",
                   transform=ax_bi.transAxes, fontsize=8.6, fontweight="bold",
                   color=PAL["charcoal"])
        title_b = str(row["target_group"])
        if not title_b.startswith("Anthropic::Latent GDF-8"):
            title_b = title_b[:20]
        ax_bi.set_title(title_b, fontsize=9.8, fontweight="bold", pad=3)
        ax_bi.set_yticks([])
        if i >= 2:
            ax_bi.set_xlabel("Chi-square stat", fontsize=9.2, fontweight="bold", labelpad=2)
        style_ax(ax_bi)
        ax_bi.tick_params(axis="x", labelsize=8.5)

    fig.legend(
        [Line2D([0], [0], color=PAL["slate"], lw=1.6),
         Line2D([0], [0], marker="v", color="none", markerfacecolor=PAL["charcoal"],
                markeredgecolor=PAL["charcoal"], markersize=6.0, linestyle="none")],
        ["Theoretical χ² reference", "Empirical permutation P"],
        loc="upper left", bbox_to_anchor=(0.506, 0.900), ncol=2,
        fontsize=8.0, frameon=False, handlelength=1.2, columnspacing=1.1,
        handletextpad=0.4)

    # ── Panel c: Interface-bin heterogeneity across 17 target groups ──
    ax_c = mount_ax(fig, ax_bg, 0.088, 0.378, 0.482, 0.568,
                    mask_box=(0.012, 0.295, 0.495, 0.574))
    h_ord = h17.sort_values("neglogq", ascending=False).reset_index(drop=True)
    x_c = np.arange(len(h_ord))
    cols_c = [PAL["burgundy"] if q < 0.05 else (PAL["sage"] if q < 0.20 else PAL["slate"]) for q in h_ord["q_use"]]
    ax_c.axhline(-np.log10(0.05), color=PAL["gray"], ls="--", lw=1.1, zorder=1)
    ax_c.text(len(h_ord) - 0.5, -np.log10(0.05) + 0.08, "q = 0.05", ha="right", fontsize=9.8, fontweight="bold", color=PAL["gray"])
    ax_c.scatter(x_c, h_ord["neglogq"], s=65, c=cols_c, edgecolors=PAL["charcoal"], lw=0.6, zorder=4)
    for k in range(min(4, len(h_ord))):
        r = h_ord.iloc[k]
        if k == 0:
            xytext = (8, 8)
        elif k == 1:
            xytext = (8, -17)
        else:
            xytext = (8, -4)
        ax_c.annotate(f"{short_group(r['target_group'])}\nq={r['q_use']:.4g}",
                      (x_c[k], r["neglogq"]), xytext=xytext,
                      textcoords="offset points", fontsize=8.8, fontweight="bold", color=PAL["charcoal"])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([axis_group(t) for t in h_ord["target_group"]], rotation=45, ha="right", fontsize=8.0, fontweight="bold")
    ax_c.set_ylabel("-log10(adjusted q-value)", fontsize=11.0, fontweight="bold")
    ax_c.set_ylim(-0.15, h_ord["neglogq"].max() * 1.30)
    style_ax(ax_c, grid="y")

    # ── Panel d: Target group sample size vs -log10(q) ──
    ax_d = mount_ax(fig, ax_bg, 0.568, 0.365, 0.962, 0.568,
                    mask_box=(0.505, 0.310, 0.988, 0.576))
    n_vals = h17["n"].values
    nlq = h17["neglogq"].values
    ax_d.scatter(n_vals, nlq, s=62, c=[PAL["burgundy"] if q < 0.05 else PAL["steel"] for q in h17["q_use"]],
                 edgecolors=PAL["charcoal"], lw=0.6, zorder=4)
    ax_d.axhline(-np.log10(0.05), color=PAL["gray"], ls="--", lw=1.0)
    ax_d.set_xlabel("Total tested candidates (n)", fontsize=11.0, fontweight="bold")
    ax_d.set_ylabel("-log10(q-value)", fontsize=11.0, fontweight="bold")
    style_ax(ax_d, grid="xy")

    # ── Panel e: BH P-to-q mapping ──
    ax_e = mount_ax(fig, ax_bg, 0.088, 0.054, 0.482, 0.248,
                    mask_box=(0.012, 0.012, 0.495, 0.256))
    ps = np.sort(h17["p_use"].values)
    qs = np.sort(h17["q_use"].values)
    ax_e.plot([0, 1], [0, 1], color=PAL["gray"], ls="--", lw=1.0)
    ax_e.plot(ps, qs, "-o", color=PAL["navy"], ms=5.5, lw=1.6, zorder=4)
    ax_e.set_xlabel("Empirical P-value", fontsize=11.0, fontweight="bold")
    ax_e.set_ylabel("Adjusted q-value", fontsize=11.0, fontweight="bold")
    ax_e.set_xlim(-0.03, 1.03); ax_e.set_ylim(-0.03, 1.05)
    style_ax(ax_e, grid="xy")

    # ── Panel f: Effect size (Cramer's V) vs significance ──
    ax_f = mount_ax(fig, ax_bg, 0.568, 0.054, 0.962, 0.248,
                    mask_box=(0.505, 0.012, 0.988, 0.256))
    cv = pd.to_numeric(h17["cramers_v"], errors="coerce").fillna(0.0).values
    ax_f.axhspan(-np.log10(0.05), 2.5, color="#F2F4F7", zorder=0)
    ax_f.axhline(-np.log10(0.05), color=PAL["gray"], ls="--", lw=1.0)
    ax_f.axvline(0.10, color=PAL["gray"], ls="--", lw=1.0)
    cols_f = [PAL["burgundy"] if q < 0.05 else (PAL["ochre"] if v > 0.15 else PAL["steel"])
              for q, v in zip(h17["q_use"], cv)]
    ax_f.scatter(cv, nlq, s=65, c=cols_f, edgecolors=PAL["charcoal"], lw=0.6, zorder=4)
    ax_f.text(0.97, 0.86, "High-effect /\nhigh-significance", transform=ax_f.transAxes,
              ha="right", fontsize=9.5, fontweight="bold", color=PAL["burgundy"])
    ax_f.text(0.97, 0.16, "Null / underpowered", transform=ax_f.transAxes,
              ha="right", fontsize=9.5, fontweight="bold", color=PAL["gray"])
    ax_f.set_xlabel("Effect size (Cramer's V)", fontsize=11.0, fontweight="bold")
    ax_f.set_ylabel("-log10(q-value)", fontsize=11.0, fontweight="bold")
    ax_f.set_xlim(-0.02, max(0.55, cv.max() * 1.15))
    ax_f.set_ylim(-0.15, max(3.8, nlq.max() * 1.15))
    style_ax(ax_f, grid="xy")

    # Correct the baked-in panel b title and restore its panel letter.
    mask_rect(ax_bg, 0.500, 0.878, 0.988, 0.925, color="white", zorder=4)
    ax_bg.text(0.500, 0.923, "b", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.524, 0.923,
               "Observed statistics vs. theoretical χ² reference.",
               fontsize=11.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # Replace the baked-in panel-d title (the trend guide was removed).
    mask_rect(ax_bg, 0.500, 0.590, 0.988, 0.616, color="white", zorder=4)
    ax_bg.text(0.505, 0.612, "d", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.523, 0.612, "Target group sample size vs. −log10 adjusted q.",
               fontsize=10.8, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # Replace the baked-in panel-e title.
    mask_rect(ax_bg, 0.012, 0.258, 0.495, 0.324, color="white", zorder=4)
    ax_bg.text(0.022, 0.321, "e", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.321, "BH P-to-q mapping",
               fontsize=11.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # The canonical observed statistic is Pearson's chi-square; remove the
    # legacy "chi-square/Fisher" wording baked into the reference schematic.
    mask_rect(ax_bg, 0.325, 0.628, 0.480, 0.685, color="white", zorder=4)
    ax_bg.text(0.415, 0.675,
               "compare observed\nchi-square test\nstatistics against\nempirical null",
               fontsize=7.0, fontweight="bold", color=PAL["charcoal"],
               ha="center", va="top", linespacing=1.05, zorder=5)

    save_figure(fig, OUT_DIR, "Figure5", dpi=300, tight=False)

if __name__ == "__main__":
    main()
