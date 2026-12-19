"""Sensitivity analyses for the Rotterdam -> GBSG external validation.

Usage:
    python rotterdam_gbsg_sensitivity.py <rotterdam.csv> <gbsg.csv> <out_dir> [--quick]

S1  Fixed-horizon classifiers: the label is "event by h months" and patients censored
    before h are dropped (the usual workaround for censoring), one model per horizon.
S2  Follow-up length: Rotterdam used with its full follow-up (no administrative censoring
    at 84 months), which changes the share of patients labelled as events.
S3  Broader development cohort: node-negative Rotterdam patients added (n = 2982).
All models are fitted on the development data and scored on GBSG with 500 bootstrap
resamples, using the same metrics as the main analysis.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rotterdam_gbsg_experiments as M
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sksurv.util import Surv

warnings.filterwarnings("ignore")


def load_rotterdam(path, admin=True, node_positive=True):
    r = pd.read_csv(path)
    if node_positive:
        r = r[r.nodes > 0]
    r = r.reset_index(drop=True)
    e = ((r.recur == 1) | (r.death == 1)).astype(int).values
    t = (np.where(r.recur == 1, r.rtime, r.dtime) / M.DAYS_PER_MONTH).astype(float)
    if admin:
        e = np.where(t > M.ADMIN_CENSOR, 0, e); t = np.minimum(t, M.ADMIN_CENSOR)
    return M.features(r, r["size"])[M.FEATURES].values, e.astype(int), t


def score(label, kind, model, strategy, risk, ev, tv, n_boot):
    yv = Surv.from_arrays(ev.astype(bool), tv)
    null = [M.km_risk(tv, ev, h) for h in M.HORIZONS]
    rows = [dict(analysis=label, kind=kind, model=model, strategy=strategy, boot=-1, **M.surv_metrics(yv, yv, risk, null))]
    rng = np.random.default_rng(M.SEED)
    for b in range(n_boot):
        i = rng.integers(0, len(ev), len(ev)); yb = Surv.from_arrays(ev[i].astype(bool), tv[i])
        try:
            rows.append(dict(analysis=label, kind=kind, model=model, strategy=strategy, boot=b,
                             **M.surv_metrics(yb, yb, risk[i], [M.km_risk(tv[i], ev[i], h) for h in M.HORIZONS])))
        except ValueError:
            pass
    return rows


def s1_unit(model, strategy, Xd, ed, td, Xv, ev, tv, n_boot):
    risk = np.zeros((len(ev), len(M.HORIZONS)))
    n_used = {}
    for j, h in enumerate(M.HORIZONS):
        keep = ~((ed == 0) & (td < h))
        y = ((ed == 1) & (td <= h)).astype(int)[keep]
        pipe, grid = M.clf_pipeline(model, strategy, y)
        gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=StratifiedKFold(3, shuffle=True, random_state=M.SEED), n_jobs=1)
        gs.fit(Xd[keep], y)
        risk[:, j] = gs.predict_proba(Xv)[:, 1]
        n_used[h] = int(keep.sum())
    rows = score("S1_fixed_horizon", "classifier_horizon", model, strategy, risk, ev, tv, n_boot)
    for r in rows:
        r.update({f"n_dev_{h}": n for h, n in n_used.items()})
    return rows


def refit_unit(label, kind, model, strategy, Xd, ed, td, Xv, ev, tv, n_boot):
    risk, _ = M.fit_predict(kind, model, strategy, Xd, ed, td, Xv, M.SEED)
    rows = score(label, kind, model, strategy, risk, ev, tv, n_boot)
    for r in rows:
        r.update(n_dev=len(ed), dev_event_rate=float(ed.mean()))
    return rows


def main():
    rpath, gpath, out = sys.argv[1:4]
    n_boot = 20 if "--quick" in sys.argv else 500
    os.makedirs(out, exist_ok=True)
    Xv_df, ev, tv = M.load_gbsg(gpath); Xv = Xv_df[M.FEATURES].values
    Xd, ed, td = load_rotterdam(rpath)
    Xf, ef, tf = load_rotterdam(rpath, admin=False)
    Xa, ea, ta = load_rotterdam(rpath, node_positive=False)
    combos = [("classifier", m, s) for m in ["LR", "XGB"] for s in ["none", "smote"]] + [("survival", "Cox", "none"), ("survival", "GBS", "none")]
    jobs = [delayed(s1_unit)(m, s, Xd, ed, td, Xv, ev, tv, n_boot) for m in ["LR", "XGB"] for s in ["none", "smote"]]
    jobs += [delayed(refit_unit)("S2_full_followup", k, m, s, Xf, ef, tf, Xv, ev, tv, n_boot) for k, m, s in combos]
    jobs += [delayed(refit_unit)("S3_all_nodes", k, m, s, Xa, ea, ta, Xv, ev, tv, n_boot) for k, m, s in combos]
    res = Parallel(n_jobs=-1, verbose=2)(jobs)
    pd.DataFrame([r for rs in res for r in rs]).to_csv(os.path.join(out, "sensitivity_bootstrap.csv"), index=False)
    json.dump({"S2_dev_event_rate": float(ef.mean()), "main_dev_event_rate": float(ed.mean()),
               "S3_n": int(len(ea)), "S3_event_rate": float(ea.mean())}, open(os.path.join(out, "sensitivity_description.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
