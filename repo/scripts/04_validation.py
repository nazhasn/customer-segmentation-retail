"""
04_validation.py
-----------------
Computes all cluster validation metrics reported in the paper:

  Statistical validity
  --------------------
  • Silhouette coefficient  (Rousseeuw, 1987)
  • Davies-Bouldin index    (Davies & Bouldin, 1979)
  • Per-cluster silhouette distributions

  Cluster separation
  ------------------
  • One-way ANOVA for each RFM dimension
  • Eta-squared effect sizes (Cohen, 1988)
  • Standardised centroid positions

  Robustness
  ----------
  • 20-seed K-Means stability (Silhouette + ARI)
  • K-Means vs K-Medoids ARI agreement
  • K-Means vs Hierarchical ARI agreement

  Optimal K
  ---------
  • Elbow curve (WCSS across K=2–8)
  • Silhouette scores across K=2–8

Outputs
-------
  outputs/validation_results.json    All metrics as JSON
  outputs/elbow_data.csv             Inertia + silhouette by K
  outputs/centroid_profiles.csv      Standardised centroids

Usage
-----
    python scripts/04_validation.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as scipy_stats
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    adjusted_rand_score,
)

ROOT     = Path(__file__).resolve().parent.parent
IN_FILE  = ROOT / "outputs" / "rfm_clustered.csv"
NORM_FILE= ROOT / "outputs" / "rfm_normalized.csv"
OUT_DIR  = ROOT / "outputs"
SEED     = 42
K        = 4


def kmedoids_pam(X, k, max_iter=100, random_state=42):
    """Lean PAM implementation (see 03_clustering.py for documentation)."""
    rng = np.random.RandomState(random_state)
    n   = len(X)
    mid = rng.choice(n, k, replace=False)
    for _ in range(max_iter):
        d   = np.array([[np.sum((X[i]-X[m])**2) for m in mid] for i in range(n)])
        lbl = d.argmin(axis=1)
        nm  = []
        for c in range(k):
            mem = np.where(lbl == c)[0]
            if len(mem) == 0:
                nm.append(mid[c]); continue
            costs = [sum(np.sum((X[mem[j]]-X[mem[i]])**2) for j in range(len(mem)))
                     for i in range(len(mem))]
            nm.append(mem[np.argmin(costs)])
        if set(nm) == set(mid): break
        mid = np.array(nm)
    d = np.array([[np.sum((X[i]-X[m])**2) for m in mid] for i in range(n)])
    return d.argmin(axis=1)


def elbow_analysis(X, k_range=range(2, 9), seed=SEED):
    results = []
    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=seed, n_init=10)
        lbl = km.fit_predict(X)
        results.append({
            "K":         k,
            "Inertia":   round(km.inertia_, 1),
            "Silhouette":round(silhouette_score(X, lbl), 4),
            "DB_Index":  round(davies_bouldin_score(X, lbl), 4),
        })
    return pd.DataFrame(results)


def stability_test(X, k=K, base_seed=SEED, n_runs=20):
    base = KMeans(n_clusters=k, random_state=base_seed, n_init=20).fit_predict(X)
    sils, aris = [], []
    for s in range(n_runs):
        lbl = KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(X)
        sils.append(silhouette_score(X, lbl))
        aris.append(adjusted_rand_score(base, lbl))
    return {
        "n_runs":   n_runs,
        "sil_mean": round(float(np.mean(sils)),  4),
        "sil_std":  round(float(np.std(sils)),   5),
        "sil_min":  round(float(np.min(sils)),   4),
        "ari_mean": round(float(np.mean(aris)),  4),
        "ari_std":  round(float(np.std(aris)),   4),
        "ari_min":  round(float(np.min(aris)),   4),
    }


def anova_tests(rfm, segment_col="Segment"):
    results = {}
    for feature in ["Recency", "Frequency", "Monetary"]:
        groups = [
            rfm.loc[rfm[segment_col] == s, feature].values
            for s in rfm[segment_col].unique()
        ]
        F, p = scipy_stats.f_oneway(*groups)
        grand = np.concatenate(groups).mean()
        ss_b  = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        ss_t  = sum(((v - grand) ** 2).sum() for g in groups for v in g)
        eta2  = ss_b / ss_t
        results[feature] = {
            "F":    round(float(F),   2),
            "p":    float(p),
            "eta2": round(float(eta2), 4),
        }
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rfm  = pd.read_csv(IN_FILE)
    norm = pd.read_csv(NORM_FILE)
    X    = norm[["R_z", "F_z", "M_z"]].values

    km_lbl = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X)

    # ── Elbow / K-selection ───────────────────────────────────────────
    print("Running elbow analysis  (K = 2–8)...")
    elbow_df = elbow_analysis(X)
    print(elbow_df.to_string(index=False))
    elbow_df.to_csv(OUT_DIR / "elbow_data.csv", index=False)

    # ── Primary metrics at K=4 ────────────────────────────────────────
    sil    = silhouette_score(X, km_lbl)
    db     = davies_bouldin_score(X, km_lbl)
    sil_pp = silhouette_samples(X, km_lbl)
    print(f"\nK=4  Silhouette = {sil:.4f}  |  Davies-Bouldin = {db:.4f}")

    # ── ANOVA ─────────────────────────────────────────────────────────
    print("\nRunning one-way ANOVA across segments...")
    anova = anova_tests(rfm)
    for feat, res in anova.items():
        print(f"  {feat:12s}  F={res['F']:.1f}  p={res['p']:.2e}  η²={res['eta2']:.4f}")

    # ── Stability ─────────────────────────────────────────────────────
    print("\nRunning 20-seed stability test...")
    stab = stability_test(X)
    print(f"  Silhouette: {stab['sil_mean']} ± {stab['sil_std']}  (min {stab['sil_min']})")
    print(f"  ARI:        {stab['ari_mean']} ± {stab['ari_std']}  (min {stab['ari_min']})")

    # ── K-Medoids comparison ──────────────────────────────────────────
    print("\nRunning K-Medoids PAM (K=4)...")
    kmed_lbl = kmedoids_pam(X, K, random_state=SEED)
    kmed_sil = silhouette_score(X, kmed_lbl)
    kmed_db  = davies_bouldin_score(X, kmed_lbl)
    ari_kmed = adjusted_rand_score(km_lbl, kmed_lbl)
    print(f"  Silhouette={kmed_sil:.4f}  DB={kmed_db:.4f}  ARI vs K-Means={ari_kmed:.4f}")

    # ── Hierarchical comparison ───────────────────────────────────────
    hc_lbl  = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)
    hc_sil  = silhouette_score(X, hc_lbl)
    hc_db   = davies_bouldin_score(X, hc_lbl)
    ari_hc  = adjusted_rand_score(km_lbl, hc_lbl)
    print(f"\nHierarchical: Silhouette={hc_sil:.4f}  DB={hc_db:.4f}  ARI vs K-Means={ari_hc:.4f}")

    # ── PCA ───────────────────────────────────────────────────────────
    pca    = PCA(n_components=2, random_state=SEED)
    pca.fit(X)
    pca_var= [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]
    print(f"\nPCA explained variance: PC1={pca_var[0]}%  PC2={pca_var[1]}%")

    # ── Standardised centroids ────────────────────────────────────────
    rfm_with_norm = rfm.copy()
    rfm_with_norm[["R_z","F_z","M_z"]] = X
    centroids = (
        rfm_with_norm.groupby("Segment")[["R_z","F_z","M_z"]]
        .mean().round(4)
    )
    centroids.to_csv(OUT_DIR / "centroid_profiles.csv")
    print("\nStandardised centroids:")
    print(centroids.to_string())

    # ── Save all results as JSON ──────────────────────────────────────
    results = {
        "primary": {
            "K": K, "silhouette": round(sil, 4), "davies_bouldin": round(db, 4),
        },
        "elbow": elbow_df.to_dict(orient="records"),
        "anova": anova,
        "stability": stab,
        "kmedoids": {
            "silhouette": round(kmed_sil, 4),
            "davies_bouldin": round(kmed_db, 4),
            "ari_vs_kmeans": round(ari_kmed, 4),
        },
        "hierarchical": {
            "silhouette": round(hc_sil, 4),
            "davies_bouldin": round(hc_db, 4),
            "ari_vs_kmeans": round(ari_hc, 4),
        },
        "pca": {"pc1_var_pct": pca_var[0], "pc2_var_pct": pca_var[1]},
    }
    out_json = OUT_DIR / "validation_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll validation results saved to: {out_json}")


if __name__ == "__main__":
    main()
