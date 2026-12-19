"""Replication of the classification-versus-survival comparison on METABRIC.

Usage:
    python metabric_experiments.py <metabric_deepsurv.h5> <out_dir> [--quick]

Data: the METABRIC version distributed with DeepSurv (Katzman et al., 2018): 1904 patients,
overall survival in months (administratively censored at 180 months), nine predictors (gene expression of MKI67, EGFR, PGR and ERBB2;
hormonal therapy, radiotherapy, chemotherapy, ER status, age). The train/test split of the
file is ignored and all patients are pooled.
Design: 5 x 5-fold stratified cross-validation with the same approaches as the Rotterdam
analysis, risk scored at 60 and 120 months, plus SMOTE before the split.
"""
import sys, os, json, warnings, time
import numpy as np, pandas as pd, h5py
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rotterdam_gbsg_experiments as M
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
HZ = [60, 120]
ADMIN_CENSOR = 180.0  # follow-up truncated at 15 years so that censoring weights stay defined in every fold
FEATURES = ["MKI67", "EGFR", "PGR", "ERBB2", "hormonal_therapy", "radiotherapy", "chemotherapy", "ER_positive", "age"]


def load(path):
    f = h5py.File(path, "r")
    X = np.vstack([f[k]["x"][:] for k in ("train", "test")]).astype(float)
    e = np.concatenate([f[k]["e"][:] for k in ("train", "test")]).astype(int)
    t = np.concatenate([f[k]["t"][:] for k in ("train", "test")]).astype(float)
    e = np.where(t > ADMIN_CENSOR, 0, e); t = np.minimum(t, ADMIN_CENSOR)
    return X, e, t


def internal(*a):
    M.HORIZONS = HZ
    return M.internal_unit(*a)


def leaky(*a):
    M.HORIZONS = HZ
    return M.leaky_unit(*a)


def main():
    path, out = sys.argv[1:3]
    reps = 1 if "--quick" in sys.argv else 5
    os.makedirs(out, exist_ok=True)
    M.HORIZONS = HZ
    X, e, t = load(path)
    d = {"n": int(len(e)), "events": int(e.sum()), "median_followup_censored": float(np.median(t[e == 0]))}
    for h in HZ:
        d[f"censored_before_{h}"] = int(((e == 0) & (t < h)).sum()); d[f"km_risk_{h}"] = float(M.km_risk(t, e, h))
    d.update({f"mean_{c}": float(X[:, j].mean()) for j, c in enumerate(FEATURES)})
    json.dump(d, open(os.path.join(out, "data_description.json"), "w"), indent=1)
    combos = [("classifier", m, s) for m in ["LR", "RF", "XGB"] for s in ["none", "class_weight", "smote", "adasyn"]] + \
             [("survival", m, "none") for m in ["Cox", "RSF", "GBS"]]
    jobs = [(k, m, s, tr, te, rep, fold) for rep in range(reps)
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=M.SEED + rep).split(X, e))
            for k, m, s in combos]
    t0 = time.time()
    rows = Parallel(n_jobs=-1, verbose=1)(delayed(internal)(k, m, s, X, e, t, tr, te, rep, fold) for k, m, s, tr, te, rep, fold in jobs)
    rows += Parallel(n_jobs=-1)(delayed(leaky)(m, X, e, rep, fold) for m in ["LR", "RF", "XGB"] for rep in range(reps) for fold in range(5))
    pd.DataFrame(rows).to_csv(os.path.join(out, "internal_per_fold.csv"), index=False)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
