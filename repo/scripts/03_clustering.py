"""
03_clustering.py
-----------------
Applies K-means clustering (primary) plus K-medoids (PAM) and
Ward hierarchical clustering (robustness checks) to the normalized
RFM feature matrix.

Algorithm details
-----------------
  K-Means   : Lloyd's algorithm; n_init=20; max_iter=300; tol=1e-4;
               random_state=SEED.
  K-Medoids : PAM implementation (no external dependency);
               random_state=SEED; max_iter=100.
  Hierarchical: sklearn AgglomerativeClustering; linkage='ward'; K=4.

Segment labelling
-----------------
  Clusters are labelled based on mean Monetary value:
    Highest mean Monetary → 'Loyal Premium'
    Lowest  mean Monetary → 'Dormant / At-Risk'
    Remaining: higher mean Frequency → 'Price-Sensitive'
              lower  mean Frequency → 'Occasional Buyers'

Outputs
-------
  outputs/rfm_clustered.csv     RFM table with Cluster and Segment columns

Usage
-----
    python scripts/03_clustering.py [--seed SEED] [--k K]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

ROOT    = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "outputs" / "rfm_normalized.csv"
OUT_DIR = ROOT / "outputs"

SEED = 42
K    = 4


# ── K-Medoids (PAM) — pure numpy, no external library ─────────────────
def kmedoids_pam(X: np.ndarray, k: int, max_iter: int = 100,
                 random_state: int = 42) -> np.ndarray:
    """
    Simple PAM K-medoids. Returns cluster label array (length n).
    Uses squared Euclidean distance for speed.
    """
    rng = np.random.RandomState(random_state)
    n   = len(X)
    med_idx = rng.choice(n, k, replace=False)

    for _ in range(max_iter):
        # Assignment step
        dists  = np.array([[np.sum((X[i] - X[m]) ** 2) for m in med_idx]
                           for i in range(n)])
        labels = dists.argmin(axis=1)

        # Update step — choose the member with minimum total distance to others
        new_meds = []
        for c in range(k):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                new_meds.append(med_idx[c])
                continue
            costs = [
                np.sum([np.sum((X[members[j]] - X[members[i]]) ** 2)
                        for j in range(len(members))])
                for i in range(len(members))
            ]
            new_meds.append(members[np.argmin(costs)])

        if set(new_meds) == set(med_idx):
            break
        med_idx = np.array(new_meds)

    dists  = np.array([[np.sum((X[i] - X[m]) ** 2) for m in med_idx]
                       for i in range(n)])
    return dists.argmin(axis=1)


# ── Segment labelling ──────────────────────────────────────────────────
def label_segments(rfm: pd.DataFrame, cluster_col: str = "Cluster") -> pd.Series:
    """
    Assigns human-readable segment names to clusters based on
    mean Monetary (high→Loyal Premium, low→Dormant) and
    mean Frequency for the middle two clusters.
    """
    summary = rfm.groupby(cluster_col)["Monetary"].mean()
    sorted_clusters = summary.sort_values(ascending=False).index.tolist()

    label_map = {
        sorted_clusters[0]: "Loyal Premium",
        sorted_clusters[-1]: "Dormant / At-Risk",
    }
    middle = [c for c in sorted_clusters if c not in label_map]
    freq   = rfm.groupby(cluster_col)["Frequency"].mean()
    label_map[freq[middle].idxmax()] = "Price-Sensitive"
    label_map[freq[middle].idxmin()] = "Occasional Buyers"

    return rfm[cluster_col].map(label_map)


def main(seed: int = SEED, k: int = K):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading normalized RFM data from: {IN_FILE}")
    rfm = pd.read_csv(IN_FILE)
    X   = rfm[["R_z", "F_z", "M_z"]].values
    print(f"  {len(rfm):,} customers | feature matrix shape: {X.shape}")

    # ── K-Means ────────────────────────────────────────────────────────
    print(f"\nRunning K-Means  (K={k}, seed={seed}, n_init=20)...")
    km     = KMeans(n_clusters=k, random_state=seed, n_init=20,
                    max_iter=300, tol=1e-4, algorithm="lloyd")
    km_lbl = km.fit_predict(X)
    km_sil = silhouette_score(X, km_lbl)
    print(f"  Inertia        : {km.inertia_:.1f}")
    print(f"  Silhouette     : {km_sil:.4f}")

    # ── K-Medoids ─────────────────────────────────────────────────────
    print(f"\nRunning K-Medoids PAM  (K={k}, seed={seed})...")
    kmed_lbl = kmedoids_pam(X, k, random_state=seed)
    kmed_sil = silhouette_score(X, kmed_lbl)
    print(f"  Silhouette     : {kmed_sil:.4f}")

    # ── Hierarchical ──────────────────────────────────────────────────
    print(f"\nRunning Hierarchical clustering (Ward, K={k})...")
    hc     = AgglomerativeClustering(n_clusters=k, linkage="ward")
    hc_lbl = hc.fit_predict(X)
    hc_sil = silhouette_score(X, hc_lbl)
    print(f"  Silhouette     : {hc_sil:.4f}")

    # ── Attach K-Means labels to RFM table ────────────────────────────
    rfm["Cluster"]    = km_lbl
    rfm["Segment"]    = label_segments(rfm, "Cluster")
    rfm["KMed_Cluster"] = kmed_lbl
    rfm["HC_Cluster"]   = hc_lbl

    # ── Cluster profile ───────────────────────────────────────────────
    print("\n── K-Means cluster profiles ──")
    profile = rfm.groupby("Segment").agg(
        N         =("Customer_ID", "count"),
        Recency   =("Recency",     "mean"),
        Frequency =("Frequency",   "mean"),
        Monetary  =("Monetary",    "mean"),
    ).round(1)
    profile["Revenue_%"] = (
        rfm.groupby("Segment")["Monetary"].sum()
        / rfm["Monetary"].sum() * 100
    ).round(1)
    profile["Share_%"] = (profile["N"] / profile["N"].sum() * 100).round(1)
    print(profile[["N", "Share_%", "Recency", "Frequency", "Monetary", "Revenue_%"]].to_string())

    out_path = OUT_DIR / "rfm_clustered.csv"
    rfm.to_csv(out_path, index=False)
    print(f"\nSaved clustered RFM to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--k",    type=int, default=K)
    args = parser.parse_args()
    main(seed=args.seed, k=args.k)
