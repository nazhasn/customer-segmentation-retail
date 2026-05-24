"""
run_all.py
-----------
Runs the full analysis pipeline end-to-end.

Pipeline steps
--------------
  Step 0  Download dataset (skipped if already present)
  Step 1  Preprocess raw transaction data
  Step 2  Build RFM features
  Step 3  Run clustering (K-Means, K-Medoids, Hierarchical)
  Step 4  Compute validation metrics (ANOVA, silhouette, DB, stability)
  Step 5  Generate all figures
  Step 6  Run extended robustness tests

Usage
-----
    python scripts/run_all.py
    python scripts/run_all.py --seed 42 --k 4
    python scripts/run_all.py --skip-download

Expected total runtime: ~3–5 minutes (K-Medoids PAM is the slow step).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT        = SCRIPTS_DIR.parent

STEPS = [
    ("00_download_data.py",    "Download UCI dataset"),
    ("01_preprocessing.py",    "Preprocess transactions"),
    ("02_rfm_construction.py", "Build RFM features"),
    ("03_clustering.py",       "Run clustering"),
    ("04_validation.py",       "Compute validation metrics"),
    ("05_visualization.py",    "Generate figures"),
    ("06_robustness.py",       "Run robustness tests"),
]


def run_step(script: str, description: str, extra_args=None) -> bool:
    path = SCRIPTS_DIR / script
    cmd  = [sys.executable, str(path)] + (extra_args or [])
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"  Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    t0     = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed= time.time() - t0
    if result.returncode != 0:
        print(f"\n  ✗ FAILED (exit code {result.returncode})")
        return False
    print(f"\n  ✓ Completed in {elapsed:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser(description="Run full segmentation analysis pipeline")
    parser.add_argument("--seed",          type=int, default=42,    help="Random seed (default: 42)")
    parser.add_argument("--k",             type=int, default=4,     help="Number of clusters (default: 4)")
    parser.add_argument("--skip-download", action="store_true",     help="Skip dataset download step")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Customer Segmentation Analysis Pipeline")
    print(f"  Seed={args.seed}  K={args.k}")
    print(f"{'='*60}")

    cluster_args = [f"--seed={args.seed}", f"--k={args.k}"]
    start_total  = time.time()
    failed       = []

    for script, desc in STEPS:
        if script == "00_download_data.py" and args.skip_download:
            print(f"\n  [SKIP] {desc}")
            continue
        extra = cluster_args if "clustering" in script else None
        ok    = run_step(script, desc, extra)
        if not ok:
            failed.append(script)
            print(f"\n  Pipeline halted at: {script}")
            print(f"  Check error output above and rerun.")
            sys.exit(1)

    total = time.time() - start_total
    print(f"\n{'='*60}")
    if failed:
        print(f"  Pipeline FAILED — {len(failed)} step(s) did not complete.")
    else:
        print(f"  Pipeline COMPLETE  ({total:.0f}s total)")
        print(f"\n  Outputs:")
        for d in ["outputs", "figures"]:
            p = ROOT / d
            files = list(p.glob("*"))
            files = [f for f in files if not f.name.startswith(".")]
            print(f"    {d}/  ({len(files)} files)")
            for f in sorted(files):
                print(f"      {f.name}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
