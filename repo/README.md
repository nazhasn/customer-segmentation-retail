# Customer Segmentation Analytics in Retail
## An Empirical K-Means Clustering Study

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### Overview

This repository contains the full analysis pipeline for the working paper:

> **Hassan, N. (2026). Customer Segmentation Analytics in Retail: An Empirical K-Means Clustering Study.**  
> SSRN Working Paper. Available at SSRN: https://ssrn.com/

The paper applies K-means clustering to Recency-Frequency-Monetary (RFM) features derived from retail transaction data, identifies four commercially meaningful customer segments, and interprets the findings through Dynamic Capabilities Theory and the Resource-Based View.

---

### Dataset

**Online Retail II Dataset**  
Source: UCI Machine Learning Repository  
URL: https://archive.ics.uci.edu/dataset/502/online+retail+ii  
Reference: Chen, D., Sain, S.L., & Guo, K. (2012). *Journal of Database Marketing & Customer Strategy Management*, 19(3), 197–208.

The dataset is **not included** in this repository (terms of use). Download it from the UCI link above and place the file at:

```
data/online_retail_II.xlsx
```

Alternatively, run the download helper:
```bash
python scripts/00_download_data.py
```

---

### Repository Structure

```
customer-segmentation-retail/
│
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
├── .gitignore
│
├── scripts/
│   ├── 00_download_data.py          # Download UCI dataset
│   ├── 01_preprocessing.py          # Data cleaning
│   ├── 02_rfm_construction.py       # RFM feature engineering
│   ├── 03_clustering.py             # K-means, K-medoids, hierarchical
│   ├── 04_validation.py             # Silhouette, DB index, ANOVA
│   ├── 05_visualization.py          # All paper figures (Figs 2–7)
│   ├── 06_robustness.py             # Stability analysis & method comparison
│   └── run_all.py                   # Run full pipeline end-to-end
│
├── notebooks/
│   └── Customer_Segmentation_Analysis.ipynb  # Full analysis as notebook
│
├── data/                            # Place dataset here (not committed)
├── outputs/                         # CSV outputs (RFM table, cluster profiles)
└── figures/                         # Generated figures (PNG)
```

---

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-segmentation-retail.git
cd customer-segmentation-retail

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset
python scripts/00_download_data.py

# 4. Run the full pipeline
python scripts/run_all.py
```

Or open the self-contained Jupyter notebook:
```bash
jupyter notebook notebooks/Customer_Segmentation_Analysis.ipynb
```

---

### Results Summary

| Segment | n | Share (%) | Avg Spend (£) | Revenue (%) |
|---|---|---|---|---|
| Loyal Premium | 577 | 15.2 | £7,606 | 65.5 |
| Price-Sensitive | 1,856 | 48.8 | £1,057 | 29.3 |
| Occasional Buyers | 859 | 22.6 | £324 | 4.2 |
| Dormant / At-Risk | 508 | 13.4 | £136 | 1.0 |

**Validation metrics (K = 4):**
- Silhouette coefficient: 0.4767
- Davies-Bouldin index: 0.7458
- K-medoids ARI agreement: 0.9792
- 20-seed stability ARI: 0.9970 ± 0.0037
- ANOVA η² (Monetary): 0.9176 (p < 0.001)

---

### Reproducibility

All random seeds fixed at **42** throughout.  
Python 3.11 | scikit-learn 1.5 | pandas 2.2 | numpy 1.26 | matplotlib 3.8

To exactly reproduce the paper results:
```bash
python scripts/run_all.py --seed 42
```

---

### Citing This Work

```bibtex
@article{hassan2026segmentation,
  title   = {Customer Segmentation Analytics in Retail: An Empirical K-Means Clustering Study},
  author  = {Hassan, Nazmul},
  journal = {SSRN Working Paper},
  year    = {2026},
  url     = {https://ssrn.com/}
}
```

---

### License

MIT License. See [LICENSE](LICENSE) for details.

---

### Contact

Nazmul Hassan  
MSc Business Analytics and Big Data  
University of Liverpool, UK  
nazmulhassan@liverpool.ac.uk
