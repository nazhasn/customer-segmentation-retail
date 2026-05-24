"""
06_robustness.py
-----------------
Dedicated robustness testing script. Produces a detailed console report
and saves extended robustness results as JSON.

Tests conducted
---------------
  1. K-Means  vs K-Medoids (PAM)  — cluster assignment agreement (ARI)
  2. K-Means  vs Hierarchical     — cluster assignment agreement (ARI)
  3. 20-seed  K-Means stability   — silhouette and ARI distribution
  4. K-selection sensitivity      — metrics at K=3 and K=5 vs K=4
  5. Feature sensitivity          — clustering on R+F only, R+M only, F+M only

Output
------
  outputs/robustness_extended.json

Usage
-----
    python scripts/06_robustness.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, adjusted_rand_score,
)

ROOT      = Path(__file__).resolve().parent.parent
NORM_FILE = ROOT / "outputs" / "rfm_normalized.csv"
CLU_FILE  = ROOT / "outputs" / "rfm_clustered.csv"
OUT_DIR   = ROOT / "outputs"
SEED      = 42
K         = 4


def kmedoids_pam(X, k, max_iter=100, random_state=42):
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


def metric_row(X, labels):
    return {
        "silhouette":     round(float(silhouette_score(X, labels)),    4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    norm = pd.read_csv(NORM_FILE)
    X_full = norm[["R_z", "F_z", "M_z"]].values

    km_base = KMeans(n_clusters=K, random_state=SEED, n_init=20)
    base_lbl = km_base.fit_predict(X_full)

    results = {}

    # ── 1. K-Means vs K-Medoids ────────────────────────────────────────
    print("=" * 60)
    print("TEST 1: K-Means vs K-Medoids (PAM)")
    kmed_lbl = kmedoids_pam(X_full, K, random_state=SEED)
    ari_kmed = adjusted_rand_score(base_lbl, kmed_lbl)
    km_m     = metric_row(X_full, base_lbl)
    kmed_m   = metric_row(X_full, kmed_lbl)
    print(f"  K-Means   Silhouette={km_m['silhouette']}  DB={km_m['davies_bouldin']}")
    print(f"  K-Medoids Silhouette={kmed_m['silhouette']}  DB={kmed_m['davies_bouldin']}")
    print(f"  ARI agreement: {ari_kmed:.4f}  (1.0 = identical)")
    results["kmeans_vs_kmedoids"] = {
        "kmeans": km_m, "kmedoids": kmed_m,
        "ari": round(ari_kmed, 4),
        "interpretation": "Near-identical" if ari_kmed > 0.95 else "Some differences"
    }

    # ── 2. K-Means vs Hierarchical ─────────────────────────────────────
    print("\nTEST 2: K-Means vs Hierarchical (Ward)")
    hc_lbl = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X_full)
    ari_hc = adjusted_rand_score(base_lbl, hc_lbl)
    hc_m   = metric_row(X_full, hc_lbl)
    print(f"  Hierarchical Silhouette={hc_m['silhouette']}  DB={hc_m['davies_bouldin']}")
    print(f"  ARI agreement: {ari_hc:.4f}")
    results["kmeans_vs_hierarchical"] = {
        "kmeans": km_m, "hierarchical": hc_m,
        "ari": round(ari_hc, 4),
    }

    # ── 3. 20-seed stability ───────────────────────────────────────────
    print("\nTEST 3: 20-seed K-Means stability")
    sils, aris = [], []
    for s in range(20):
        lbl = KMeans(n_clusters=K, random_state=s, n_init=10).fit_predict(X_full)
        sils.append(silhouette_score(X_full, lbl))
        aris.append(adjusted_rand_score(base_lbl, lbl))
    print(f"  Silhouette: mean={np.mean(sils):.4f}  std={np.std(sils):.5f}  "
          f"min={np.min(sils):.4f}  max={np.max(sils):.4f}")
    print(f"  ARI:        mean={np.mean(aris):.4f}  std={np.std(aris):.4f}  "
          f"min={np.min(aris):.4f}")
    results["stability_20seeds"] = {
        "sil_mean": round(float(np.mean(sils)), 4),
        "sil_std":  round(float(np.std(sils)),  5),
        "sil_min":  round(float(np.min(sils)),  4),
        "sil_max":  round(float(np.max(sils)),  4),
        "ari_mean": round(float(np.mean(aris)), 4),
        "ari_std":  round(float(np.std(aris)),  4),
        "ari_min":  round(float(np.min(aris)),  4),
        "per_seed_sil": [round(v, 4) for v in sils],
        "per_seed_ari": [round(v, 4) for v in aris],
    }

    # ── 4. K-selection sensitivity ─────────────────────────────────────
    print("\nTEST 4: K-selection sensitivity (K=3, K=4, K=5)")
    for k_test in [3, 4, 5]:
        lbl = KMeans(n_clusters=k_test, random_state=SEED, n_init=20).fit_predict(X_full)
        m   = metric_row(X_full, lbl)
        print(f"  K={k_test}  Silhouette={m['silhouette']}  DB={m['davies_bouldin']}")
    results["k_sensitivity"] = {}
    for k_test in [3, 4, 5]:
        lbl = KMeans(n_clusters=k_test, random_state=SEED, n_init=20).fit_predict(X_full)
        results["k_sensitivity"][f"K{k_test}"] = metric_row(X_full, lbl)

    # ── 5. Feature subset sensitivity ─────────────────────────────────
    print("\nTEST 5: Feature subset sensitivity")
    subsets = {
        "R+F only": X_full[:, [0, 1]],
        "R+M only": X_full[:, [0, 2]],
        "F+M only": X_full[:, [1, 2]],
        "R+F+M (full)": X_full,
    }
    results["feature_sensitivity"] = {}
    for name, Xs in subsets.items():
        lbl = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(Xs)
        ari = adjusted_rand_score(base_lbl, lbl)
        m   = metric_row(Xs, lbl)
        print(f"  {name:14s}  Silhouette={m['silhouette']}  "
              f"DB={m['davies_bouldin']}  ARI vs full={ari:.4f}")
        results["feature_sensitivity"][name] = {**m, "ari_vs_full": round(ari, 4)}

    # ── Save ───────────────────────────────────────────────────────────
    out_path = OUT_DIR / "robustness_extended.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull robustness results saved to: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
