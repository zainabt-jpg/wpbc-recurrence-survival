# Breast cancer recurrence on WPBC: classification or survival?

Code, data and results for the manuscript:

> Al-Ars ZT. *Classification or Survival? Leakage, Miscalibration and External Validation of Breast Cancer Risk Prediction in Four Cohorts.* (manuscript submitted for publication)

The study compares binary classifiers (logistic regression, random forest, XGBoost, each with no correction, class weights, SMOTE or ADASYN) with censoring-aware survival models (penalised Cox, random survival forest, gradient-boosted survival) on the 198 patients of the Wisconsin Prognostic Breast Cancer (WPBC) data, and measures how much SMOTE applied before the data split inflates performance. Predictions are scored as risk of recurrence by 24 and 36 months with Uno's C, time-dependent AUC, IPCW Brier score, the index of prediction accuracy and observed/expected ratios.

The same comparison is replicated on the Rotterdam tumour bank (1546 node-positive patients, 5 x 5-fold cross-validation) and externally validated on the German Breast Cancer Study Group 2 cohort (GBSG, 686 patients, 500 bootstrap resamples) at 36 and 60 months, with calibration curves, decision curves and three sensitivity analyses (fixed-horizon classifiers, full follow-up, node-negative patients added). A fourth cohort, METABRIC (1904 patients, gene expression of ERBB2 and MKI67 among the predictors, overall survival), replicates the comparison in 5 x 5-fold cross-validation at 60 and 120 months.

## Contents

| Path | What it is |
|---|---|
| `code/wpbc_experiments.py` | Runs every approach in 10 x 5-fold stratified cross-validation, plus the SMOTE-before-split demonstration. Writes per-fold results and out-of-fold predictions. |
| `code/wpbc_analysis.py` | Builds Tables 1-3 and Figures 1-4, with Nadeau-Bengio corrected confidence intervals and tests. |
| `code/figure_style.py` | Shared plotting style (colour-blind-safe palette, 600 dpi export). |
| `data/wpbc.data` | Breast Cancer Wisconsin (Prognostic) data (Wolberg, Street and Mangasarian, 1995; doi:10.24432/C5GK50), licensed CC BY 4.0. |
| `code/rotterdam_gbsg_experiments.py` | Rotterdam internal validation (5 x 5-fold) and Rotterdam to GBSG external validation with 500 bootstrap resamples. |
| `code/rotterdam_gbsg_sensitivity.py` | Sensitivity analyses S1-S3, validated in GBSG. |
| `code/rotterdam_gbsg_analysis.py` | Tables 3-5, Supplementary Tables S2-S4 and Figures 5-7 (observed/expected, calibration curves, decision curves). |
| `code/metabric_experiments.py`, `code/metabric_analysis.py` | METABRIC replication (Table 6 and Supplementary Table S5). |
| `data/metabric_deepsurv.h5` | METABRIC data as distributed with DeepSurv (Katzman et al., 2018; MIT licence). |
| `results_metabric/` | METABRIC tables; `raw/` holds per-fold results. |
| `data/rotterdam.csv`, `data/gbsg.csv` | Rotterdam and GBSG data as distributed with the R survival package (copies from the Rdatasets collection). |
| `results/` | WPBC tables (CSV) and figures (PDF, SVG, PNG) as reported in the paper. |
| `results_external/` | Rotterdam and GBSG tables and figures; `results_external/raw/` holds per-fold, per-resample results and GBSG predictions. |
| `results/raw/` | Per-fold metrics and out-of-fold predictions produced by `wpbc_experiments.py`. |

## Reproduce

Python 3.13 was used.

```bash
pip install -r requirements.txt
python code/wpbc_experiments.py data/wpbc.data out/raw                 # about 7 minutes on 4 cores
python code/wpbc_analysis.py data/wpbc.data out/raw code out           # tables and figures
python code/rotterdam_gbsg_experiments.py data/rotterdam.csv data/gbsg.csv out_ext/raw   # about 6 minutes on 4 cores
python code/rotterdam_gbsg_sensitivity.py data/rotterdam.csv data/gbsg.csv out_ext/raw   # about 2 minutes
python code/rotterdam_gbsg_analysis.py data/gbsg.csv out_ext/raw out_ext/raw code out_ext
python code/metabric_experiments.py data/metabric_deepsurv.h5 out_mb/raw                 # about 10 minutes on 4 cores
python code/metabric_analysis.py out_mb/raw out_mb
```

Add `--quick` to any experiment script for a short test run. The random seed is fixed at 2026.

## Licence

Code: MIT. WPBC data: CC BY 4.0, as distributed by the UCI Machine Learning Repository. Rotterdam and GBSG data: as distributed with the R survival package (LGPL). METABRIC data: as distributed with DeepSurv (MIT).
