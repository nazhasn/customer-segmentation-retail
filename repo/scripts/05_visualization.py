"""
05_visualization.py
--------------------
Generates all figures used in the paper (Figures 2–7).

Figures produced
----------------
  Figure 2  Elbow method + silhouette dual-axis chart
  Figure 3  Per-observation silhouette plot by segment
  Figure 4  PCA scatter plot of cluster solution
  Figure 5  Customer share vs revenue contribution bar chart
  Figure 6  Robustness comparison across clustering methods
  Figure 7  Standardised cluster centroids by RFM feature

Outputs
-------
  figures/fig2_elbow.png
  figures/fig3_silhouette.png
  figures/fig4_pca.png
  figures/fig5_revenue.png
  figures/fig6_robustness.png
  figures/fig7_centroids.png

Usage
-----
    python scripts/05_visualization.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

ROOT     = Path(__file__).resolve().parent.parent
CLU_FILE = ROOT / "outputs" / "rfm_clustered.csv"
NORM_FILE= ROOT / "outputs" / "rfm_normalized.csv"
VAL_FILE = ROOT / "outputs" / "validation_results.json"
FIG_DIR  = ROOT / "figures"
SEED     = 42
K        = 4

SEG_ORDER = ["Loyal Premium", "Price-Sensitive", "Occasional Buyers", "Dormant / At-Risk"]
COLORS    = {
    "Loyal Premium":    "#1A3A5C",
    "Price-Sensitive":  "#2E8B57",
    "Occasional Buyers":"#C47A1E",
    "Dormant / At-Risk":"#8B2020",
}
NAVY = "#1A3A5C"


def set_style():
    plt.rcParams.update({
        "font.family":       "DejaVu Serif",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "figure.facecolor":  "white",
        "axes.facecolor":    "#FAFAFA",
        "axes.labelsize":    11,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "axes.grid":         False,
    })


# ── Figure 2: Elbow + Silhouette ──────────────────────────────────────
def fig2_elbow(val, fig_dir):
    elbow = pd.DataFrame(val["elbow"])
    K_vals   = elbow["K"].tolist()
    inertia  = elbow["Inertia"].tolist()
    sil_vals = elbow["Silhouette"].tolist()

    fig, ax1 = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    ax2 = ax1.twinx()
    ax1.set_facecolor("#FAFAFA")

    l1, = ax1.plot(K_vals, inertia, "o-", color=NAVY,     lw=2.2, ms=8, label="Inertia (WCSS)")
    ax1.fill_between(K_vals, inertia, min(inertia)*0.9, alpha=0.07, color=NAVY)
    ax1.axvline(K, color="#C0392B", ls="--", lw=1.4, alpha=0.75)
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.set_xticks(K_vals)

    l2, = ax2.plot(K_vals, sil_vals, "s--", color="#2E8B57", lw=2.0, ms=7, label="Silhouette Coefficient")
    ax2.set_ylabel("Silhouette Coefficient", color="#2E8B57")
    ax2.tick_params(axis="y", labelcolor="#2E8B57")
    ax2.set_ylim(0.28, 0.62)

    ax1.annotate(
        "K = 4 selected",
        xy=(K, inertia[K - 2]),
        xytext=(5.6, inertia[K - 2] + 800),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
        fontsize=9.5, color="#C0392B", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", lw=0.8, alpha=0.9),
    )
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()],
               loc="upper right", fontsize=9.5, framealpha=0.95)
    plt.title("Figure 2: Elbow Method and Silhouette Analysis for K Selection",
              fontsize=11.5, pad=10, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig2_elbow.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Figure 3: Silhouette plot ─────────────────────────────────────────
def fig3_silhouette(rfm, X, fig_dir):
    km_lbl   = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X)
    sil_vals = silhouette_samples(X, km_lbl)
    mean_sil = sil_vals.mean()

    # Map cluster → segment for plotting order
    from scripts_utils import label_segments_local  # defined below inline
    seg_series = label_segments_local(rfm, km_lbl)

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
    ax.set_facecolor("#FAFAFA")
    y_lower, yticks, ylabels = 10, [], []

    for seg in SEG_ORDER:
        mask = seg_series == seg
        vals = np.sort(sil_vals[mask])
        n    = len(vals)
        y_upper = y_lower + n
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         alpha=0.82, color=COLORS[seg], edgecolor="none")
        yticks.append(y_lower + n / 2)
        ylabels.append(f"{seg}  (n={n})")
        y_lower = y_upper + 25

    ax.axvline(mean_sil, color="#C0392B", ls="--", lw=1.8)
    ax.text(mean_sil + 0.02, y_lower * 0.48,
            f"Mean = {mean_sil:.3f}", color="#C0392B", fontsize=9.5, va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#C0392B", lw=0.7, alpha=0.9))
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_xlim(-0.25, 0.9)
    ax.axvline(0, color="#333", lw=0.8)
    plt.title("Figure 3: Silhouette Plot by Customer Segment  (K = 4)",
              fontsize=11.5, pad=10, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig3_silhouette.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Figure 4: PCA scatter ─────────────────────────────────────────────
def fig4_pca(rfm, X, fig_dir):
    pca       = PCA(n_components=2, random_state=SEED)
    coords    = pca.fit_transform(X)
    var1, var2= pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(8.2, 5.5), dpi=180)
    ax.set_facecolor("#FAFAFA")
    offsets = {
        "Loyal Premium":    (12,  8),
        "Price-Sensitive":  (12,-16),
        "Occasional Buyers":(-12, 10),
        "Dormant / At-Risk":(12,  8),
    }
    for seg in SEG_ORDER:
        mask = rfm["Segment"] == seg
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   color=COLORS[seg], alpha=0.4, s=14, edgecolors="none")
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.scatter(cx, cy, color=COLORS[seg], s=220, marker="*",
                   edgecolors="white", lw=1, zorder=5)
        ax.annotate(seg, (cx, cy), textcoords="offset points", xytext=offsets[seg],
                    fontsize=9.5, color=COLORS[seg], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"))

    ax.set_xlabel(f"PC1  ({var1:.1f}% of variance)")
    ax.set_ylabel(f"PC2  ({var2:.1f}% of variance)")
    handles = [mpatches.Patch(color=COLORS[s], label=s, alpha=0.8) for s in SEG_ORDER]
    ax.legend(handles=handles, fontsize=9.5, framealpha=0.95, loc="upper right")
    ax.text(0.01, 0.02,
            "Note: PCA for visualization only. Clustering performed in 3D normalized RFM space. \u2605 = centroids.",
            transform=ax.transAxes, fontsize=8.5, color="#666", style="italic")
    plt.title("Figure 4: PCA Visualization of Cluster Solution  (K = 4)",
              fontsize=11.5, pad=10, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig4_pca.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Figure 5: Revenue concentration ──────────────────────────────────
def fig5_revenue(rfm, fig_dir):
    summary = rfm.groupby("Segment").agg(
        N=("Customer_ID", "count"),
        Rev=("Monetary", "sum"),
    )
    total_n   = summary["N"].sum()
    total_rev = summary["Rev"].sum()
    shares = [(summary.loc[s, "N"]   / total_n   * 100) for s in SEG_ORDER]
    revs   = [(summary.loc[s, "Rev"] / total_rev * 100) for s in SEG_ORDER]
    labels = [s.replace(" ", "\n") for s in SEG_ORDER]
    x, w   = np.arange(4), 0.36

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
    ax.set_facecolor("#FAFAFA")
    colors = [COLORS[s] for s in SEG_ORDER]
    b1 = ax.bar(x - w/2, shares, w, color=colors, alpha=0.60, edgecolor="white", lw=0.5)
    b2 = ax.bar(x + w/2, revs,   w, color=colors, alpha=1.00, edgecolor="white", lw=0.5, hatch="///")

    for bar, val in zip(b1, shares):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10)
    for bar, val in zip(b2, revs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 82)
    ax.axhline(0, color="#333", lw=0.5)
    lp_share = shares[0]; lp_rev = revs[0]
    ax.annotate(
        f"{lp_share:.0f}% of customers\n→ {lp_rev:.0f}% of revenue",
        xy=(x[0] + w/2, lp_rev), xytext=(1.6, 74),
        fontsize=9, color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="#EEF4FF", ec=NAVY, lw=0.8),
    )
    legend_el = [
        mpatches.Patch(fc="#888", alpha=0.60, label="% of Customers"),
        mpatches.Patch(fc="#888", alpha=1.00, hatch="///", label="% of Revenue"),
    ]
    ax.legend(handles=legend_el, fontsize=10, framealpha=0.95)
    plt.title("Figure 5: Customer Share vs Revenue Contribution by Segment",
              fontsize=11.5, pad=10, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig5_revenue.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Figure 6: Robustness comparison ──────────────────────────────────
def fig6_robustness(val, fig_dir):
    methods  = ["K-Means", "K-Medoids\n(PAM)", "Hierarchical\n(Ward)"]
    sil_comp = [
        val["primary"]["silhouette"],
        val["kmedoids"]["silhouette"],
        val["hierarchical"]["silhouette"],
    ]
    db_comp = [
        val["primary"]["davies_bouldin"],
        val["kmedoids"]["davies_bouldin"],
        val["hierarchical"]["davies_bouldin"],
    ]
    colors = [NAVY, "#2E6B9E", "#7B3F00"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=180)
    for ax, vals, ylabel, title, ylim in zip(
        axes,
        [sil_comp, db_comp],
        ["Silhouette Coefficient", "Davies-Bouldin Index"],
        ["Silhouette  (higher = better)", "Davies-Bouldin  (lower = better)"],
        [(0.38, 0.52), (0.60, 0.82)],
    ):
        ax.set_facecolor("#FAFAFA")
        bars = ax.bar(methods, vals, color=colors, alpha=0.85, edgecolor="white", lw=0.5, width=0.45)
        for bar, val_v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{val_v:.4f}", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        bars[0].set_edgecolor(NAVY)
        bars[0].set_linewidth(2)

    plt.suptitle("Figure 6: Robustness Comparison Across Clustering Methods  (K = 4)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = fig_dir / "fig6_robustness.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Figure 7: Standardised centroids ─────────────────────────────────
def fig7_centroids(rfm, X, fig_dir):
    rfm_c = rfm.copy()
    rfm_c[["R_z", "F_z", "M_z"]] = X
    features = ["R_z", "F_z", "M_z"]
    feat_labels = ["Recency\n(z-score)", "Frequency\n(z-score)", "Monetary\n(z-score)"]
    x_pos, w2 = np.arange(3), 0.18

    fig, ax = plt.subplots(figsize=(9, 5), dpi=180)
    ax.set_facecolor("#FAFAFA")
    for i, seg in enumerate(SEG_ORDER):
        mask  = rfm_c["Segment"] == seg
        vals  = rfm_c.loc[mask, features].mean().values
        ax.bar(x_pos + i*w2 - 1.5*w2, vals, w2,
               color=COLORS[seg], alpha=0.87, edgecolor="white", lw=0.4, label=seg)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(feat_labels, fontsize=11)
    ax.set_ylabel("Standardised Score (z)")
    ax.legend(fontsize=9.5, framealpha=0.95, loc="upper right")
    plt.title("Figure 7: Standardised Cluster Centroids by RFM Feature",
              fontsize=11.5, pad=10, fontweight="bold")
    plt.tight_layout()
    out = fig_dir / "fig7_centroids.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved {out}")


# ── Inline helper (avoids circular import) ───────────────────────────
def label_segments_local(rfm_df, km_labels):
    tmp = rfm_df.copy()
    tmp["_c"] = km_labels
    mon = tmp.groupby("_c")["Monetary"].mean()
    frq = tmp.groupby("_c")["Frequency"].mean()
    sorted_c = mon.sort_values(ascending=False).index.tolist()
    lmap = {sorted_c[0]: "Loyal Premium", sorted_c[-1]: "Dormant / At-Risk"}
    mid = [c for c in sorted_c if c not in lmap]
    lmap[frq[mid].idxmax()] = "Price-Sensitive"
    lmap[frq[mid].idxmin()] = "Occasional Buyers"
    return tmp["_c"].map(lmap)


# Monkey-patch so fig3 can call it
import sys
import types
mod = types.ModuleType("scripts_utils")
mod.label_segments_local = label_segments_local
sys.modules["scripts_utils"] = mod


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    rfm  = pd.read_csv(CLU_FILE)
    norm = pd.read_csv(NORM_FILE)
    X    = norm[["R_z", "F_z", "M_z"]].values

    with open(VAL_FILE) as f:
        val = json.load(f)

    set_style()

    print("Generating figures...")
    fig2_elbow(val, FIG_DIR)
    fig3_silhouette(rfm, X, FIG_DIR)
    fig4_pca(rfm, X, FIG_DIR)
    fig5_revenue(rfm, FIG_DIR)
    fig6_robustness(val, FIG_DIR)
    fig7_centroids(rfm, X, FIG_DIR)

    print(f"\nAll figures saved to: {FIG_DIR}/")


if __name__ == "__main__":
    main()
