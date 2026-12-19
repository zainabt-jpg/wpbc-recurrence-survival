"""Replication and external validation of the WPBC findings on larger cohorts.

Development: Rotterdam tumour bank, node-positive patients (n = 1546).
External validation: German Breast Cancer Study Group 2 trial (GBSG, n = 686).
Both from the R `survival` package (Rdatasets copies), as used by Royston & Altman (2013).

Usage:
    python rotterdam_gbsg_experiments.py <rotterdam.csv> <gbsg.csv> <out_dir> [--quick]

Outcome: recurrence-free survival (recurrence or death, whichever first), in months.
Rotterdam follow-up is administratively censored at 84 months to match the GBSG follow-up.
The same three families as in the WPBC analysis are compared:
  1. binary classifiers on the event indicator (follow-up ignored), with no correction,
     class weights, SMOTE or ADASYN inside the training folds;
  2. survival models (penalised Cox, random survival forest, gradient-boosted survival);
  3. SMOTE on the whole development data before splitting (internal CV only).
Internal validation: 5 x 5-fold stratified CV on Rotterdam. External validation: models
fitted on all of Rotterdam (hyperparameters tuned by inner CV) and applied to GBSG,
with 500 bootstrap resamples of GBSG for confidence intervals.
"""
import sys, os, json, warnings, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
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
HORIZONS = [36, 60]
ADMIN_CENSOR = 84.0
DAYS_PER_MONTH = 365.25 / 12
FEATURES = ["age", "postmenopausal", "size_20_50", "size_gt50", "grade3", "nodes", "log_pgr", "log_er", "hormon"]


class SafeADASYN(ADASYN):
    def _fit_resample(self, X, y):
        try:
            return super()._fit_resample(X, y)
        except (ValueError, RuntimeError):
            return X, y


def features(df, size_cat):
    out = pd.DataFrame({"age": df.age.astype(float), "postmenopausal": df.meno.astype(float),
                        "size_20_50": (size_cat == "20-50").astype(float), "size_gt50": (size_cat == ">50").astype(float),
                        "grade3": (df.grade == 3).astype(float), "nodes": df.nodes.clip(upper=20).astype(float),
                        "log_pgr": np.log1p(df.pgr.astype(float)), "log_er": np.log1p(df.er.astype(float)),
                        "hormon": df.hormon.astype(float)})
    return out


def load_rotterdam(path):
    r = pd.read_csv(path)
    r = r[r.nodes > 0].reset_index(drop=True)
    event = ((r.recur == 1) | (r.death == 1)).astype(int)
    t = np.where(r.recur == 1, r.rtime, r.dtime) / DAYS_PER_MONTH
    event = np.where(t > ADMIN_CENSOR, 0, event); t = np.minimum(t, ADMIN_CENSOR)
    X = features(r, r["size"])
    return X, event.astype(int), t.astype(float)


def load_gbsg(path):
    g = pd.read_csv(path)
    size_cat = pd.Series(np.where(g["size"] <= 20, "<=20", np.where(g["size"] <= 50, "20-50", ">50")))
    g = g.assign(grade=g.grade.replace({1: 2}))  # Rotterdam has no grade 1; merged with grade 2
    X = features(g, size_cat)
    return X, g.status.values.astype(int), (g.rfstime / DAYS_PER_MONTH).values.astype(float)


def clf_pipeline(model, strategy, y):
    cw = strategy == "class_weight"
    if model == "LR":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced" if cw else None); grid = {"clf__C": [0.01, 0.1, 1]}
    elif model == "RF":
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1,
                                     class_weight="balanced" if cw else None); grid = {"clf__min_samples_leaf": [5, 20]}
    else:
        ratio = (y == 0).sum() / (y == 1).sum()
        clf = XGBClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            random_state=SEED, n_jobs=1, eval_metric="logloss",
                            scale_pos_weight=ratio if cw else 1.0); grid = {"clf__max_depth": [2, 3]}
    steps = [("sc", StandardScaler())]
    if strategy == "smote": steps.append(("samp", SMOTE(random_state=SEED)))
    elif strategy == "adasyn": steps.append(("samp", SafeADASYN(random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps), grid


def surv_pipeline(model):
    if model == "Cox":
        est = CoxnetSurvivalAnalysis(l1_ratio=0.5, fit_baseline_model=True, max_iter=100000)
        grid = {"est__alphas": [[0.1], [0.03], [0.01], [0.001]]}
    elif model == "RSF":
        est = RandomSurvivalForest(n_estimators=300, random_state=SEED, n_jobs=1); grid = {"est__min_samples_leaf": [10, 30]}
    else:
        est = GradientBoostingSurvivalAnalysis(n_estimators=150, learning_rate=0.05, subsample=0.8, random_state=SEED)
        grid = {"est__max_depth": [1, 2]}
    return SkPipeline([("sc", StandardScaler()), ("est", est)]), grid


def surv_risk_at(pipe, X):
    fns = pipe.named_steps["est"].predict_survival_function(pipe.named_steps["sc"].transform(X))
    return np.array([[1 - fn(h) for h in HORIZONS] for fn in fns])


def km_risk(time, event, h):
    t, s = kaplan_meier_estimator(event.astype(bool), time)
    i = np.searchsorted(t, h, side="right") - 1
    return 1 - (s[i] if i >= 0 else 1.0)


def surv_metrics(y_cens, y_te, risk, null_risk):
    """y_cens: data used to estimate the censoring distribution; null_risk: KM risk per horizon (benchmark)."""
    out = {"uno_c": concordance_index_ipcw(y_cens, y_te, risk[:, -1], tau=max(HORIZONS))[0]}
    for j, h in enumerate(HORIZONS):
        r = risk[:, j]
        out[f"td_auc_{h}"] = cumulative_dynamic_auc(y_cens, y_te, r, [h])[0][0]
        out[f"brier_{h}"] = brier_score(y_cens, y_te, (1 - r)[:, None], [h])[1][0]
        bnull = brier_score(y_cens, y_te, np.full((len(y_te), 1), 1 - null_risk[j]), [h])[1][0]
        out[f"ipa_{h}"] = 1 - out[f"brier_{h}"] / bnull
        obs = km_risk(y_te["time"], y_te["event"], h)
        out[f"obs_{h}"], out[f"exp_{h}"], out[f"oe_{h}"] = obs, float(r.mean()), obs / max(r.mean(), 1e-9)
    return out


def bin_metrics(y, p):
    return {"bin_auc": roc_auc_score(y, p), "bin_accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
            "bin_recall": recall_score(y, (p >= 0.5).astype(int), zero_division=0)}


def fit_predict(kind, model, strategy, X_tr, e_tr, t_tr, X_te, seed):
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    if kind == "classifier":
        pipe, grid = clf_pipeline(model, strategy, e_tr)
        gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=inner, n_jobs=1).fit(X_tr, e_tr)
        p = gs.predict_proba(X_te)[:, 1]
        return np.column_stack([p] * len(HORIZONS)), gs.best_params_
    pipe, grid = surv_pipeline(model)
    ys = Surv.from_arrays(e_tr.astype(bool), t_tr)
    gs = GridSearchCV(pipe, grid, cv=list(inner.split(X_tr, e_tr)), n_jobs=1).fit(X_tr, ys)
    return surv_risk_at(gs.best_estimator_, X_te), gs.best_params_


def internal_unit(kind, model, strategy, X, e, t, tr, te, rep, fold):
    risk, bp = fit_predict(kind, model, strategy, X[tr], e[tr], t[tr], X[te], SEED + 10 * rep + fold)
    y_tr, y_te = Surv.from_arrays(e[tr].astype(bool), t[tr]), Surv.from_arrays(e[te].astype(bool), t[te])
    r = dict(setting="internal", kind=kind, model=model, strategy=strategy, rep=rep, fold=fold, best_params=json.dumps({k: str(v) for k, v in bp.items()}))
    r.update(bin_metrics(e[te], risk[:, -1]))
    r.update(surv_metrics(y_tr, y_te, risk, [km_risk(t[tr], e[tr], h) for h in HORIZONS]))
    return r


def leaky_unit(model, X, e, rep, fold):
    Xs, ys = SMOTE(random_state=SEED).fit_resample(StandardScaler().fit_transform(X), e)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(Xs, ys))[fold]
    pipe, grid = clf_pipeline(model, "none", ys[tr])
    gs = GridSearchCV(SkPipeline([("clf", pipe.named_steps["clf"])]), grid, scoring="neg_log_loss",
                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1).fit(Xs[tr], ys[tr])
    r = dict(setting="internal", kind="classifier_leaky", model=model, strategy="smote_before_split", rep=rep, fold=fold)
    r.update(bin_metrics(ys[te], gs.predict_proba(Xs[te])[:, 1]))
    return r


def external_unit(kind, model, strategy, Xd, ed, td, Xv, ev, tv, n_boot):
    risk, bp = fit_predict(kind, model, strategy, Xd, ed, td, Xv, SEED)
    yv = Surv.from_arrays(ev.astype(bool), tv)
    null = [km_risk(tv, ev, h) for h in HORIZONS]  # benchmark: knowing the average risk in GBSG
    point = dict(setting="external", kind=kind, model=model, strategy=strategy, boot=-1, best_params=json.dumps({k: str(v) for k, v in bp.items()}))
    point.update(bin_metrics(ev, risk[:, -1])); point.update(surv_metrics(yv, yv, risk, null))
    rows = [point]
    rng = np.random.default_rng(SEED)
    for b in range(n_boot):
        i = rng.integers(0, len(ev), len(ev))
        yb = Surv.from_arrays(ev[i].astype(bool), tv[i])
        try:
            r = dict(setting="external", kind=kind, model=model, strategy=strategy, boot=b)
            r.update(bin_metrics(ev[i], risk[i, -1]))
            r.update(surv_metrics(yb, yb, risk[i], [km_risk(tv[i], ev[i], h) for h in HORIZONS]))
            rows.append(r)
        except ValueError:
            pass
    pred = pd.DataFrame({"kind": kind, "model": model, "strategy": strategy, "idx": np.arange(len(ev)),
                         **{f"risk_{h}": risk[:, j] for j, h in enumerate(HORIZONS)}})
    return rows, pred


def main():
    rpath, gpath, out = sys.argv[1:4]
    quick = "--quick" in sys.argv
    reps, n_boot = (1, 20) if quick else (5, 500)
    os.makedirs(out, exist_ok=True)
    Xd, ed, td = load_rotterdam(rpath); Xv, ev, tv = load_gbsg(gpath)
    desc = {}
    for name, X, e, t in (("rotterdam", Xd, ed, td), ("gbsg", Xv, ev, tv)):
        d = {"n": len(e), "events": int(e.sum()), "median_followup_censored": float(np.median(t[e == 0]))}
        for h in HORIZONS:
            d[f"censored_before_{h}"] = int(((e == 0) & (t < h)).sum()); d[f"km_risk_{h}"] = float(km_risk(t, e, h))
        d.update({f"mean_{c}": float(X[c].mean()) for c in FEATURES})
        desc[name] = d
    json.dump(desc, open(os.path.join(out, "data_description.json"), "w"), indent=1)
    X, Xvv = Xd[FEATURES].values, Xv[FEATURES].values
    combos = [("classifier", m, s) for m in ["LR", "RF", "XGB"] for s in ["none", "class_weight", "smote", "adasyn"]] + \
             [("survival", m, "none") for m in ["Cox", "RSF", "GBS"]]
    jobs = [(k, m, s, tr, te, rep, fold) for rep in range(reps)
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(X, ed))
            for k, m, s in combos]
    print(len(jobs), "internal units", flush=True); t0 = time.time()
    rows = Parallel(n_jobs=-1, verbose=2)(delayed(internal_unit)(k, m, s, X, ed, td, tr, te, rep, fold) for k, m, s, tr, te, rep, fold in jobs)
    rows += Parallel(n_jobs=-1)(delayed(leaky_unit)(m, X, ed, rep, fold) for m in ["LR", "RF", "XGB"] for rep in range(reps) for fold in range(5))
    pd.DataFrame(rows).to_csv(os.path.join(out, "internal_per_fold.csv"), index=False)
    print(f"internal done {time.time() - t0:.0f}s", flush=True)
    ext = Parallel(n_jobs=-1)(delayed(external_unit)(k, m, s, X, ed, td, Xvv, ev, tv, n_boot) for k, m, s in combos)
    pd.DataFrame([r for rs, _ in ext for r in rs]).to_csv(os.path.join(out, "external_bootstrap.csv"), index=False)
    pd.concat([p for _, p in ext]).to_csv(os.path.join(out, "external_predictions.csv.gz"), index=False, compression="gzip")
    print(f"all done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
