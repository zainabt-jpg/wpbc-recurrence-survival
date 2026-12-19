"""Tables for metabric_experiments.py output.

Usage: python metabric_analysis.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats

res, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
d = pd.read_csv(os.path.join(res, "internal_per_fold.csv"))
desc = json.load(open(os.path.join(res, "data_description.json")))
LABEL = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost", "Cox": "Penalised Cox",
         "RSF": "Random survival forest", "GBS": "Gradient-boosted survival"}
SN = {"none": "no correction", "class_weight": "class weights", "smote": "SMOTE", "adasyn": "ADASYN"}
ORDER = [("classifier", m, s) for m in ["LR", "RF", "XGB"] for s in ["none", "class_weight", "smote", "adasyn"]] + \
        [("survival", m, "none") for m in ["Cox", "RSF", "GBS"]]
MET = ["bin_auc", "uno_c", "td_auc_60", "td_auc_120", "ipa_60", "ipa_120", "oe_60", "oe_120"]


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    se = np.sqrt((1 / len(x) + 0.25) * x.var(ddof=1)); h = stats.t.ppf(0.975, len(x) - 1) * se
    return x.mean(), x.mean() - h, x.mean() + h


fmt = lambda t: f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})"
rows, summ = [], {}
for k, m, s in ORDER:
    x = d[(d.kind == k) & (d.model == m) & (d.strategy == s)]
    r = {"Model": LABEL[m] if k == "survival" else f"{LABEL[m]}, {SN[s]}"}
    for c in MET:
        t = ci(x[c]); r[c] = fmt(t); summ[f"{k}|{m}|{s}|{c}"] = [round(float(v), 4) for v in t]
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out, "tableM2_internal.csv"), index=False)
leak = []
for m in ["LR", "RF", "XGB"]:
    a = ci(d[(d.kind == "classifier_leaky") & (d.model == m)].bin_auc); b = ci(d[(d.kind == "classifier") & (d.model == m) & (d.strategy == "smote")].bin_auc)
    leak.append({"Model": LABEL[m], "SMOTE inside training folds": fmt(b), "SMOTE before split": fmt(a), "Inflation": f"{a[0] - b[0]:+.3f}"})
    summ[f"leak|{m}"] = [round(float(b[0]), 4), round(float(a[0]), 4)]
pd.DataFrame(leak).to_csv(os.path.join(out, "tableM3_leakage.csv"), index=False)
json.dump({"description": desc, "summary": summ}, open(os.path.join(out, "summary_numbers.json"), "w"), indent=0)
print("ok")
