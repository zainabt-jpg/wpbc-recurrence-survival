"""Classification or survival? Leakage-free re-evaluation of breast cancer
recurrence prediction on the Wisconsin Prognostic Breast Cancer (WPBC) data.

Usage:
    python wpbc_experiments.py <wpbc.data> <out_dir> [--quick]

The file is the UCI wpbc.data, either with the ID column (35 columns) or
without it (34 columns). Columns after the ID: outcome (R/N), time (months;
time to recurrence for R, disease-free follow-up for N), 30 nuclear features,
tumour size, lymph node status.

Three families are compared on the same repeated, stratified 5-fold splits:
  1. Common practice: binary R vs N classifier (follow-up time ignored),
     with no correction, class weights, SMOTE or ADASYN applied inside the
     training fold only.
  2. Censoring-aware survival models: penalised Cox, random survival forest,
     gradient-boosted survival.
  3. The leakage error: SMOTE on the whole dataset before splitting.
Every model's output is scored as a risk of recurrence by 24 and 36 months
with censoring-aware metrics (Uno's C, time-dependent AUC, IPCW Brier score,
observed/expected ratio against Kaplan-Meier).
"""
import sys, os, json, warnings, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN
from xgboost import XGBClassifier
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc, brier_score
from sksurv.nonparametric import kaplan_meier_estimator

warnings.filterwarnings("ignore")
SEED = 2026
HORIZONS = [24, 36]
NUCLEAR = [f"{m}_{s}" for s in ["mean", "se", "worst"] for m in
           ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave_points", "symmetry", "fractal_dimension"]]
CLINICAL = ["tumour_size", "lymph_nodes"]


class SafeADASYN(ADASYN):
    def _fit_resample(self, X, y):
        try:
            return super()._fit_resample(X, y)
        except (ValueError, RuntimeError):
            return X, y


def load(path):
    rows = [l.strip().split(",") for l in open(path) if l.strip()]
    if len(rows[0]) == 35:
        rows = [r[1:] for r in rows]
    df = pd.DataFrame(rows, columns=["outcome", "time"] + NUCLEAR + CLINICAL)
    df = df.replace("?", np.nan)
    for c in df.columns[1:]:
        df[c] = df[c].astype(float)
    df["event"] = (df.outcome == "R").astype(int)
    return df


def prep():
    return SkPipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])


# ---------------- classifiers (common practice) ----------------
def clf_pipeline(model, strategy, y):
    cw = strategy == "class_weight"
    if model == "LR":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced" if cw else None)
        grid = {"clf__C": [0.01, 0.1, 1]}
    elif model == "RF":
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1,
                                     class_weight="balanced" if cw else None)
        grid = {"clf__min_samples_leaf": [3, 10]}
    else:
        clf = XGBClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            random_state=SEED, n_jobs=1, eval_metric="logloss",
                            scale_pos_weight=((y == 0).sum() / (y == 1).sum()) if cw else 1.0)
        grid = {"clf__max_depth": [2, 3]}
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if strategy == "smote":
        steps.append(("samp", SMOTE(random_state=SEED)))
    elif strategy == "adasyn":
        steps.append(("samp", SafeADASYN(random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps), grid


# ---------------- survival models ----------------
def surv_pipeline(model):
    if model == "Cox":
        est = CoxnetSurvivalAnalysis(l1_ratio=0.5, fit_baseline_model=True, max_iter=100000)
        grid = {"est__alphas": [[0.3], [0.1], [0.03], [0.01]]}  # one penalty per fit, tuned in inner CV
    elif model == "RSF":
        est = RandomSurvivalForest(n_estimators=300, random_state=SEED, n_jobs=1)
        grid = {"est__min_samples_leaf": [5, 15]}
    else:
        est = GradientBoostingSurvivalAnalysis(n_estimators=150, learning_rate=0.05, subsample=0.8,
                                               random_state=SEED)
        grid = {"est__max_depth": [1, 2]}
    return SkPipeline([("pre", prep()), ("est", est)]), grid


def surv_risk_at(pipe, X, horizons):
    est = pipe.named_steps["est"]
    Xt = pipe.named_steps["pre"].transform(X)
    fns = est.predict_survival_function(Xt)
    return np.array([[1 - fn(h) for h in horizons] for fn in fns])


# ---------------- metrics ----------------
def km_event_rate(time, event, h):
    t, s = kaplan_meier_estimator(event.astype(bool), time)
    idx = np.searchsorted(t, h, side="right") - 1
    return 1 - (s[idx] if idx >= 0 else 1.0)


def surv_metrics(y_tr, y_te, risk_by_h, prefix=""):
    """risk_by_h: (n_test, len(HORIZONS)) predicted probability of recurrence by each horizon."""
    out = {}
    tau = max(HORIZONS)
    # Uno's concordance truncated at the last horizon, risk at that horizon
    out["uno_c"] = concordance_index_ipcw(y_tr, y_te, risk_by_h[:, -1], tau=tau)[0]
    for j, h in enumerate(HORIZONS):
        r = risk_by_h[:, j]
        out[f"td_auc_{h}"] = cumulative_dynamic_auc(y_tr, y_te, r, [h])[0][0]
        out[f"brier_{h}"] = brier_score(y_tr, y_te, (1 - r)[:, None], [h])[1][0]
        obs = km_event_rate(y_te["time"], y_te["event"], h)
        out[f"obs_{h}"] = obs
        out[f"exp_{h}"] = float(r.mean())
        out[f"oe_{h}"] = obs / max(r.mean(), 1e-9)
        # scaled Brier against the null model (KM risk from the training data)
        null = km_event_rate(y_tr["time"], y_tr["event"], h)
        bnull = brier_score(y_tr, y_te, np.full((len(y_te), 1), 1 - null), [h])[1][0]
        out[f"ipa_{h}"] = 1 - out[f"brier_{h}"] / bnull
    return out


def binary_metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return {"bin_auc": roc_auc_score(y, p), "bin_accuracy": accuracy_score(y, pred),
            "bin_f1": f1_score(y, pred, zero_division=0), "bin_recall": recall_score(y, pred, zero_division=0)}


def unit(kind, model, strategy, df, tr, te, rep, fold):
    X = df[NUCLEAR + CLINICAL].values
    yb = df.event.values
    ys = Surv.from_arrays(df.event.values.astype(bool), df.time.values)
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED + 10 * rep + fold)
    r = dict(kind=kind, model=model, strategy=strategy, rep=rep, fold=fold)
    if kind == "classifier":
        pipe, grid = clf_pipeline(model, strategy, yb[tr])
        gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=inner, n_jobs=1).fit(X[tr], yb[tr])
        p = gs.predict_proba(X[te])[:, 1]
        risk = np.column_stack([p] * len(HORIZONS))  # the classifier gives one "risk" for any horizon
        r.update(binary_metrics(yb[te], p))
    else:
        pipe, grid = surv_pipeline(model)
        gs = GridSearchCV(pipe, grid, cv=list(inner.split(X[tr], yb[tr])), n_jobs=1).fit(X[tr], ys[tr])
        risk = surv_risk_at(gs.best_estimator_, X[te], HORIZONS)
        r.update(binary_metrics(yb[te], risk[:, -1]))
    r["best_params"] = json.dumps({k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                                   for k, v in gs.best_params_.items()})
    r.update(surv_metrics(ys[tr], ys[te], risk))
    pred = pd.DataFrame({"kind": kind, "model": model, "strategy": strategy, "rep": rep, "fold": fold,
                         "idx": te, **{f"risk_{h}": risk[:, j] for j, h in enumerate(HORIZONS)}})
    return r, pred


def leaky_unit(model, df, rep, fold):
    """SMOTE on all 198 cases before splitting: the error behind many published accuracies."""
    X = prep().fit_transform(df[NUCLEAR + CLINICAL].values)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(X, df.event.values)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(Xs, ys))[fold]
    pipe, grid = clf_pipeline(model, "none", ys[tr])
    clf = SkPipeline([("clf", pipe.named_steps["clf"])])
    gs = GridSearchCV(clf, grid, scoring="neg_log_loss",
                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1).fit(Xs[tr], ys[tr])
    p = gs.predict_proba(Xs[te])[:, 1]
    r = dict(kind="classifier_leaky", model=model, strategy="smote_before_split", rep=rep, fold=fold)
    r.update(binary_metrics(ys[te], p))
    return r


def main():
    path, out_dir = sys.argv[1], sys.argv[2]
    reps = 2 if "--quick" in sys.argv else 10
    os.makedirs(out_dir, exist_ok=True)
    df = load(path)
    # description
    d = {"n": len(df), "recurrences": int(df.event.sum()), "missing_lymph_nodes": int(df.lymph_nodes.isna().sum()),
         "median_followup_nonrecurrent": float(df.time[df.event == 0].median())}
    for h in HORIZONS + [60]:
        d[f"censored_before_{h}"] = int(((df.event == 0) & (df.time < h)).sum())
        d[f"events_by_{h}"] = int(((df.event == 1) & (df.time <= h)).sum())
        d[f"km_risk_{h}"] = float(km_event_rate(df.time.values, df.event.values, h))
    json.dump(d, open(os.path.join(out_dir, "data_description.json"), "w"), indent=1)

    jobs = []
    for rep in range(reps):
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
                                        .split(df, df.event)):
            for m in ["LR", "RF", "XGB"]:
                for s in ["none", "class_weight", "smote", "adasyn"]:
                    jobs.append(("classifier", m, s, tr, te, rep, fold))
            for m in ["Cox", "RSF", "GBS"]:
                jobs.append(("survival", m, "none", tr, te, rep, fold))
    print(len(jobs), "units", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(unit)(k, m, s, df, tr, te, rep, fold)
                                         for k, m, s, tr, te, rep, fold in jobs)
    rows = [r for r, _ in res]
    rows += Parallel(n_jobs=-1)(delayed(leaky_unit)(m, df, rep, fold)
                                for m in ["LR", "RF", "XGB"] for rep in range(reps) for fold in range(5))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "results_per_fold.csv"), index=False)
    pd.concat([p for _, p in res]).to_csv(os.path.join(out_dir, "predictions.csv.gz"), index=False,
                                          compression="gzip")


if __name__ == "__main__":
    main()
