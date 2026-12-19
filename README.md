# Breast cancer recurrence on WPBC: classification or survival?

Code, data and results for the manuscript:

> Al-Ars ZT. *Classification or Survival? A Leakage-Free Re-evaluation of Breast Cancer Recurrence Prediction on the Wisconsin Prognostic Dataset.* (manuscript submitted for publication)

The study compares binary classifiers (logistic regression, random forest, XGBoost, each with no correction, class weights, SMOTE or ADASYN) with censoring-aware survival models (penalised Cox, random survival forest, gradient-boosted survival) on the 198 patients of the Wisconsin Prognostic Breast Cancer (WPBC) data, and measures how much SMOTE applied before the data split inflates performance. Predictions are scored as risk of recurrence by 24 and 36 months with Uno's C, time-dependent AUC, IPCW Brier score, the index of prediction accuracy and observed/expected ratios.

## Contents

| Path | What it is |
|---|---|
| `code/wpbc_experiments.py` | Runs every approach in 10 x 5-fold stratified cross-validation, plus the SMOTE-before-split demonstration. Writes per-fold results and out-of-fold predictions. |
| `code/wpbc_analysis.py` | Builds Tables 1-3 and Figures 1-4, with Nadeau-Bengio corrected confidence intervals and tests. |
| `code/figure_style.py` | Shared plotting style (colour-blind-safe palette, 600 dpi export). |
| `data/wpbc.data` | Breast Cancer Wisconsin (Prognostic) data (Wolberg, Street and Mangasarian, 1995; doi:10.24432/C5GK50), licensed CC BY 4.0. |
| `results/` | Tables (CSV) and figures (PDF, SVG, PNG) as reported in the paper. |
| `results/raw/` | Per-fold metrics and out-of-fold predictions produced by `wpbc_experiments.py`. |

## Reproduce

Python 3.13 was used.

```bash
pip install -r requirements.txt
python code/wpbc_experiments.py data/wpbc.data out/raw                 # about 7 minutes on 4 cores
python code/wpbc_analysis.py data/wpbc.data out/raw code out           # tables and figures
```

Add `--quick` to the first command for a two-repeat test run. The random seed is fixed at 2026.

## Licence

Code: MIT. Data: CC BY 4.0, as distributed by the UCI Machine Learning Repository.
