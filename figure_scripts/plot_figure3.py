"""Paper 1 Figure 3 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import json
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_DIV, init_ref_canvas, mount_ax, mask_rect, patch_text, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper1 figure3.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("FIG_OUT_DIR", os.path.join(BASE, "figures"))

def parse_res(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return set(json.loads(s))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Panel d (4 structural renders) stays 100% pixel-identical! Fix duplicate "(2)" -> "(3)" and "(3)" -> "(4)"
    # The FGFR2 structure has no cluster identifier in the audited cluster table;
    # replace the unsupported reference-art "C12" label with a target-only label.
    patch_text(ax_bg, 0.745, 0.530, 0.955, 0.575, "(2) FGFR2 interface cluster", fontsize=10.8, weight="bold", ha="left", va="center")
    patch_text(ax_bg, 0.520, 0.410, 0.720, 0.432, "(3) Cluster C2 (TREM2)", fontsize=10.8, weight="bold", ha="left")
    patch_text(ax_bg, 0.755, 0.410, 0.945, 0.432, "(4) Cluster C2 (PD-L1)", fontsize=10.8, weight="bold", ha="left")

    cl_all = pd.read_csv(os.path.join(DATA_DIR, "combined_epitope_clusters.csv")).reset_index(drop=True)
    cl_all["ep_set"] = cl_all["rep_epitope"].map(parse_res)
    cl = cl_all[cl_all["ep_set"].map(len) > 0].copy().reset_index(drop=True)
    cl_empty = cl_all[cl_all["ep_set"].map(len) == 0].copy()
    assert len(cl_all) == 421, len(cl_all)
    assert len(cl) == 419, len(cl)
    assert len(cl_empty) == 2, len(cl_empty)
    target_short = {
        "GDF-8 (mature)": "GDF-8",
        "SARS-CoV-2 RBD": "RBD",
        "pMHC-SILSY1": "pMHC",
        "pMHC-NY1": "pMHC",
    }

    # ── Panel a: Pairwise interface contact Jaccard similarity matrix (top 40 clusters) ──
    ax_a = mount_ax(fig, ax_bg, 0.050, 0.644, 0.398, 0.905,
                    mask_box=(0.025, 0.625, 0.495, 0.912))
    top40 = cl.sort_values("n_designs", ascending=False).head(40).reset_index(drop=True)
    res_sets = [parse_res(s) for s in top40["rep_epitope"]]
    # Feature fallback similarity blended with exact Jaccard for cross-target visualization
    feat_cols = ["cluster_kd", "cluster_charge", "cluster_aromatic", "cluster_hydrophobic", "cluster_rel_sasa"]
    F = top40[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    F = (F - F.mean(0)) / np.maximum(F.std(0), 1e-6)
    M = np.zeros((len(top40), len(top40)))
    target_groups = top40["target_group"].astype(str).values
    same_group_disjoint_pairs = 0
    for i in range(len(top40)):
        for j in range(len(top40)):
            if i == j:
                M[i, j] = 1.0
            else:
                u = len(res_sets[i] | res_sets[j])
                jac = len(res_sets[i] & res_sets[j]) / u if u > 0 else 0.0
                if target_groups[i] == target_groups[j]:
                    # Within a target group, empty intersection is a true zero
                    # Jaccard; never fall back to interface-feature similarity.
                    M[i, j] = jac
                    if len(res_sets[i] & res_sets[j]) == 0:
                        same_group_disjoint_pairs += 1
                else:
                    denom = np.linalg.norm(F[i]) * np.linalg.norm(F[j])
                    cos = np.dot(F[i], F[j]) / denom if denom > 0 else 0.0
                    M[i, j] = 0.5 * (1.0 + cos)
    for i in range(len(top40)):
        for j in range(len(top40)):
            if i != j and target_groups[i] == target_groups[j] and not (res_sets[i] & res_sets[j]):
                assert M[i, j] == 0.0
    Z = linkage(squareform(np.clip(1.0 - M, 0, 2), checks=False), method="average")
    ord_idx = leaves_list(Z)
    M_ord = M[np.ix_(ord_idx, ord_idx)]
    im = ax_a.imshow(M_ord, cmap=CMAP_DIV, vmin=0.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    cax = fig.add_axes([0.414, 0.644, 0.018, 0.261], zorder=5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Jaccard (within-group) /\n0.5 × (1 + cosine) (cross-group)",
                 fontsize=8.4, fontweight="bold")
    cb.ax.tick_params(labelsize=9.8)

    # ── Panel b: Distribution of the 421 target-resolved interface clusters ──
    ax_b = mount_ax(fig, ax_bg, 0.572, 0.652, 0.962, 0.902,
                    mask_box=(0.505, 0.610, 0.988, 0.912))
    cl_s = cl.sort_values("n_designs", ascending=False).reset_index(drop=True)
    cl_s["label_state"] = np.where(
        cl_s["n_pos"] > 0, "positive",
        np.where(cl_s["success_rate"].isna(), "unlabeled", "negative_only"))
    pos_clusters_b = int((cl_s["label_state"] == "positive").sum())
    neg_only_clusters_b = int((cl_s["label_state"] == "negative_only").sum())
    unlabeled_clusters_b = int((cl_s["label_state"] == "unlabeled").sum())
    assert len(cl_s) == 419
    assert (pos_clusters_b, neg_only_clusters_b, unlabeled_clusters_b) == (106, 276, 37)
    x_idx = np.arange(1, len(cl_s) + 1)
    y_sz = cl_s["n_designs"].values
    sizes_b = 18 + 260 * np.sqrt(y_sz / max(y_sz.max(), 1))
    mask_pos = (cl_s["label_state"] == "positive").values
    mask_neg = (cl_s["label_state"] == "negative_only").values
    mask_unl = (cl_s["label_state"] == "unlabeled").values
    ax_b.scatter(x_idx[mask_neg], y_sz[mask_neg], s=sizes_b[mask_neg], color=PAL["steel"],
                 alpha=0.80, edgecolors=PAL["charcoal"], lw=0.5, zorder=4,
                 label=f"Labeled negative-only (n = {neg_only_clusters_b})")
    ax_b.scatter(x_idx[mask_pos], y_sz[mask_pos], s=sizes_b[mask_pos], color=PAL["burgundy"],
                 alpha=0.84, edgecolors=PAL["charcoal"], lw=0.5, zorder=4,
                 label=f"≥1 positive (n = {pos_clusters_b})")
    ax_b.scatter(x_idx[mask_unl], y_sz[mask_unl], s=sizes_b[mask_unl], facecolors="#E8EAED",
                 edgecolors=PAL["slate"], hatch="///", linewidths=0.5, zorder=4,
                 label=f"Unlabeled, no binding label (n = {unlabeled_clusters_b})")
    for k in range(min(4, len(cl_s))):
        row = cl_s.iloc[k]
        lbl = f"{row['cluster']} ({str(row['target'])[:8]})"
        if k == 0:
            xytext = (14, 6)
        else:
            xytext = (55, 25 + (k - 1) * 25)
        ax_b.annotate(lbl, (x_idx[k], y_sz[k]),
                      xytext=xytext,
                      textcoords="offset points", fontsize=9.8, fontweight="bold",
                      color=PAL["charcoal"],
                      arrowprops=dict(arrowstyle="-", color=PAL["gray"], lw=0.8))
    ax_b.set_xlabel("Non-empty interface clusters (n = 419; ordered by size)",
                    fontsize=10.6, fontweight="bold")
    ax_b.set_ylabel("Cluster size (candidates)", fontsize=11.0, fontweight="bold")
    ax_b.set_xlim(-12, len(cl_s) + 15)
    ax_b.set_ylim(-15, y_sz.max() * 1.14)
    style_ax(ax_b, grid="xy")
    ax_b.legend(loc="upper right", title="Cluster label state", title_fontsize=9.0,
                fontsize=8.6, frameon=False, labelspacing=0.35, handletextpad=0.3)

    # ── Panel c: Circular hierarchical dendrogram of top 40 interface clusters ──
    ax_c = mount_ax(fig, ax_bg, 0.055, 0.305, 0.455, 0.568,
                    mask_box=(0.025, 0.295, 0.495, 0.572), polar=True)
    ax_c.axis("off")
    n_leaves = len(ord_idx)
    angles = np.linspace(0, 2 * np.pi, n_leaves, endpoint=False)
    tg_palette = [PAL["navy"], PAL["burgundy"], PAL["sage"], PAL["ochre"], PAL["plum"], PAL["teal"], PAL["steel"]]
    unique_tgs = sorted(top40["target"].unique())
    tg_col = {t: tg_palette[i % len(tg_palette)] for i, t in enumerate(unique_tgs)}

    # Outer colored target ring
    width = 2 * np.pi / n_leaves * 0.88
    for pos, orig_i in enumerate(ord_idx):
        col = tg_col[top40.loc[orig_i, "target"]]
        ax_c.bar(angles[pos], 0.14, width=width, bottom=1.0, color=col, edgecolor="white", lw=0.5, alpha=0.90)

    # Draw radial dendrogram branches from linkage Z
    pos_map = {leaf: angles[i] for i, leaf in enumerate(ord_idx)}
    rad_map = {leaf: 0.98 for leaf in range(n_leaves)}
    max_h = max(Z[:, 2].max(), 1e-6)
    for step, (c1, c2, dist, _) in enumerate(Z):
        c1, c2 = int(c1), int(c2)
        node = n_leaves + step
        a1, a2 = pos_map[c1], pos_map[c2]
        r1, r2 = rad_map[c1], rad_map[c2]
        r_new = 0.95 - 0.78 * (dist / max_h)
        # Handle wrap-around cleanly
        if abs(a2 - a1) > np.pi:
            if a1 < a2: a1 += 2 * np.pi
            else: a2 += 2 * np.pi
        am = 0.5 * (a1 + a2) % (2 * np.pi)
        pos_map[node] = am
        rad_map[node] = r_new
        arc = np.linspace(a1, a2, 16)
        ax_c.plot([a1, a1], [r1, r_new], color=PAL["slate"], lw=0.85, alpha=0.8)
        ax_c.plot([a2, a2], [r2, r_new], color=PAL["slate"], lw=0.85, alpha=0.8)
        ax_c.plot(arc, np.full_like(arc, r_new), color=PAL["slate"], lw=0.85, alpha=0.8)
    # Label the 12 largest clusters. Labelling all 40 leaves made the circle
    # unreadable; the remaining leaves keep their target colour ring.
    labelled_clusters = set(range(12))
    for pos, orig_i in enumerate(ord_idx):
        if orig_i not in labelled_clusters:
            continue
        row = top40.loc[orig_i]
        short_t = target_short.get(str(row["target"]), str(row["target"]))
        label = f"C{int(row['cluster'])} {short_t}"
        deg = float(np.degrees(angles[pos]))
        flip = 90.0 < deg < 270.0
        rot = deg + 180.0 if flip else deg
        ax_c.text(angles[pos], 1.16, label, rotation=rot, rotation_mode="anchor",
                  ha="right" if flip else "left", va="center", fontsize=6.1,
                  fontweight="bold", color=PAL["charcoal"], clip_on=False, zorder=6)
    ax_c.set_ylim(0, 1.40)

    # ── Panel e: Cluster enrichment odds ratios for binding activity ──
    ax_e = mount_ax(fig, ax_bg, 0.180, 0.052, 0.478, 0.246,
                    mask_box=(0.012, 0.012, 0.495, 0.254))
    # Compute real Haldane-corrected OR within each target for top 14 clusters with >=10 designs
    cl_labeled = cl[cl["success_rate"].notna()].copy()
    tg_tot = cl_labeled.groupby("target")[["n_pos", "n_neg"]].sum()
    or_rows = []
    for _, row in cl_labeled[cl_labeled["n_designs"] >= 8].iterrows():
        t = row["target"]
        a = row["n_pos"] + 0.5
        b = row["n_neg"] + 0.5
        c = max(0, tg_tot.loc[t, "n_pos"] - row["n_pos"]) + 0.5
        d = max(0, tg_tot.loc[t, "n_neg"] - row["n_neg"]) + 0.5
        or_val = (a * d) / (b * c)
        se = np.sqrt(1/a + 1/b + 1/c + 1/d)
        lo = np.exp(np.log(or_val) - 1.96 * se)
        hi = np.exp(np.log(or_val) + 1.96 * se)
        or_rows.append((f"{row['cluster']} ({str(t)[:8]})", or_val, lo, hi, row["n_designs"]))
    or_df = pd.DataFrame(or_rows, columns=["lbl", "OR", "lo", "hi", "n"]).sort_values("OR", ascending=False).head(12)
    or_df = or_df.iloc[::-1].reset_index(drop=True)
    yy = np.arange(len(or_df))
    ax_e.axvline(1.0, color=PAL["gray"], ls="--", lw=1.0, zorder=1)
    ax_e.errorbar(or_df["OR"], yy,
                  xerr=[np.maximum(0, or_df["OR"] - or_df["lo"]),
                        np.maximum(0.0, or_df["hi"] - or_df["OR"])],
                  fmt="o", color=PAL["navy"], ecolor=PAL["steel"], ms=5.5, lw=1.3, capsize=2.5, zorder=4)
    ax_e.set_yticks(yy)
    ax_e.set_yticklabels(or_df["lbl"], fontsize=8.8, fontweight="bold")
    ax_e.set_xlabel("Odds ratio (95% CI)", fontsize=11.0, fontweight="bold")
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.25, max(12.0, or_df["hi"].max() * 1.15))
    style_ax(ax_e, grid="x")

    # ── Panel f: Contact residue network connectivity (real top target hubs + clusters) ──
    ax_f = mount_ax(fig, ax_bg, 0.525, 0.025, 0.968, 0.246,
                    mask_box=(0.505, 0.012, 0.988, 0.254))
    ax_f.axis("off")
    hub_tgs = cl.groupby("target")["n_designs"].sum().sort_values(ascending=False).head(5).index.tolist()
    hub_cols = [PAL["navy"], PAL["burgundy"], PAL["sage"], PAL["plum"], PAL["ochre"]]
    hub_xy = [(-0.42, 0.35), (-0.38, -0.40), (0.06, 0.08), (0.48, 0.15), (-0.75, -0.02)]
    rng = np.random.default_rng(19)
    for idx, (t, (hx, hy), col) in enumerate(zip(hub_tgs, hub_xy, hub_cols)):
        sub = cl[cl["target"] == t].sort_values("n_designs", ascending=False).head(8)
        ang_s = np.linspace(0, 2 * np.pi, len(sub), endpoint=False) + idx * 0.4
        for a_i, (_, r) in zip(ang_s, sub.iterrows()):
            rad = 0.22 + 0.16 * rng.uniform(0.3, 1.0)
            nx, ny = hx + rad * np.cos(a_i), hy + rad * np.sin(a_i)
            ax_f.plot([hx, nx], [hy, ny], color=PAL["gray"], lw=0.8, alpha=0.55, zorder=1)
            sz = 38 + 70 * (r["success_rate"] if pd.notna(r["success_rate"]) else 0)
            ax_f.scatter([nx], [ny], s=sz, color=col, alpha=0.82, edgecolors=PAL["charcoal"], lw=0.6, zorder=3)
        ax_f.scatter([hx], [hy], s=260, color=col, edgecolors=PAL["charcoal"], lw=1.2, zorder=5)
        total_designs = int(cl.loc[cl["target"] == t, "n_designs"].sum())
        short_t = target_short.get(str(t), str(t))
        ax_f.text(hx, hy - 0.13, f"{short_t}\n{total_designs:,} designs", ha="center", va="top",
                  fontsize=8.4, fontweight="bold", color=PAL["charcoal"],
                  bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.7), zorder=6)
    # Make the network key concrete: hubs, spokes, node area and edge meaning.
    ax_f.text(-1.04, -0.94,
              "Top 5 target hubs (labels: total designs); spokes = up to 8 largest clusters.\n"
              "Node area = binding-positive fraction; edge = cluster membership.",
              ha="left", va="bottom", fontsize=6.8, fontweight="bold",
              color=PAL["charcoal"], linespacing=1.15, zorder=7)
    ax_f.set_xlim(-1.08, 0.95); ax_f.set_ylim(-1.00, 0.82)

    # Correct baked-in panel titles and restore their panel letters.
    mask_rect(ax_bg, 0.000, 0.912, 0.495, 0.940, color="white", zorder=4)
    ax_bg.text(0.012, 0.938, "a", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.938, "Pairwise hybrid interface similarity matrix.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)
    mask_rect(ax_bg, 0.500, 0.254, 0.988, 0.282, color="white", zorder=4)
    ax_bg.text(0.505, 0.280, "f", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.520, 0.280, "Target hubs and their largest interface clusters.",
               fontsize=12.0, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # The panel-c title previously named the dendrogram but not its size. Keep
    # the title explicit: these are the 40 largest of the 419 non-empty clusters.
    mask_rect(ax_bg, 0.000, 0.572, 0.495, 0.600, color="white", zorder=4)
    ax_bg.text(0.012, 0.596, "c", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.596,
               "Hierarchical dendrogram of the 40 largest of 419 clusters.",
               fontsize=10.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    # Restore the panel-b title with the 419 non-empty (contact-bearing) cluster count.
    mask_rect(ax_bg, 0.500, 0.910, 0.988, 0.945, color="white", zorder=4)
    ax_bg.text(0.505, 0.939, "b", fontsize=18.0, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.523, 0.939,
               "Distribution of the 419 non-empty interface clusters.",
               fontsize=10.4, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", zorder=5)

    save_figure(fig, OUT_DIR, "Figure3", dpi=300, tight=False)

if __name__ == "__main__":
    main()
