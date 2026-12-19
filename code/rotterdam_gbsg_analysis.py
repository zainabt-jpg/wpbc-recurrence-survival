"""Tables and figures for the Rotterdam -> GBSG replication and external validation.

Usage:
    python rotterdam_gbsg_analysis.py <gbsg.csv> <main_results_dir> <sensitivity_dir> <figure_style_dir> <out_dir>
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats

gpath, res_dir, sens_dir, style_dir, out_dir = sys.argv[1:6]
sys.path.insert(0, style_dir)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_style, PALETTE, MARKERS, save_figure, double_column, panel_label
import rotterdam_gbsg_experiments as M
from sksurv.nonparametric import kaplan_meier_estimator

os.makedirs(out_dir, exist_ok=True)
apply_style()
H = M.HORIZONS
LABEL = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost",
         "Cox": "Penalised Cox", "RSF": "Random survival forest", "GBS": "Gradient-boosted survival"}
SNAME = {"none": "no correction", "class_weight": "class weights", "smote": "SMOTE", "adasyn": "ADASYN",
         "smote_before_split": "SMOTE before split"}
ORDER = [("classifier", m, s) for m in ["LR", "RF", "XGB"] for s in ["none", "class_weight", "smote", "adasyn"]] + \
        [("survival", m, "none") for m in ["Cox", "RSF", "GBS"]]
METRICS = ["uno_c"] + [f"td_auc_{h}" for h in H] + [f"ipa_{h}" for h in H] + [f"oe_{h}" for h in H]
N_TE_N_TR = 0.25


def name(k, m, s):
    return LABEL[m] if k == "survival" else f"{LABEL[m]}, {SNAME[s]}"


def cv_ci(x):  # Nadeau-Bengio corrected interval over 5 x 5-fold CV
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    se = np.sqrt((1 / len(x) + N_TE_N_TR) * x.var(ddof=1))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return x.mean(), x.mean() - h, x.mean() + h


def boot_ci(point, b):
    b = np.asarray(b, float); b = b[~np.isnan(b)]
    return point, np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(t, nd=3):
    return f"{t[0]:.{nd}f} ({t[1]:.{nd}f} to {t[2]:.{nd}f})"


# ---------- Table R1: cohorts ----------
desc = json.load(open(os.path.join(res_dir, "data_description.json")))
rows = []
for c, lab in [("n", "Patients"), ("events", "Recurrences or deaths"), ("median_followup_censored", "Median follow-up of event-free patients (months)"),
               ("censored_before_36", "Event-free patients censored before 36 months"), ("censored_before_60", "Event-free patients censored before 60 months"),
               ("km_risk_36", "Kaplan-Meier risk by 36 months"), ("km_risk_60", "Kaplan-Meier risk by 60 months"),
               ("mean_age", "Mean age (years)"), ("mean_postmenopausal", "Postmenopausal (proportion)"), ("mean_size_gt50", "Tumour > 50 mm (proportion)"),
               ("mean_grade3", "Grade 3 (proportion)"), ("mean_nodes", "Mean positive nodes (capped at 20)"), ("mean_hormon", "Hormonal therapy (proportion)")]:
    f = (lambda v: f"{v:.0f}") if c in ("n", "events") or c.startswith("censored") else (lambda v: f"{v:.2f}")
    rows.append({"Characteristic": lab, "Rotterdam (development)": f(desc["rotterdam"][c]), "GBSG (external validation)": f(desc["gbsg"][c])})
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tableR1_cohorts.csv"), index=False)

# ---------- Table R2: internal validation ----------
d = pd.read_csv(os.path.join(res_dir, "internal_per_fold.csv"))
rows, summ = [], {}
for k, m, s in ORDER:
    x = d[(d.kind == k) & (d.model == m) & (d.strategy == s)]
    r = {"Model": name(k, m, s)}
    for c in ["bin_auc"] + METRICS:
        t = cv_ci(x[c]); r[c] = fmt(t); summ[(k, m, s, "int", c)] = t
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tableR2_internal.csv"), index=False)
leak = []
for m in ["LR", "RF", "XGB"]:
    a = cv_ci(d[(d.kind == "classifier_leaky") & (d.model == m)].bin_auc)
    b = summ[("classifier", m, "smote", "int", "bin_auc")]
    leak.append({"Model": LABEL[m], "SMOTE inside training folds": fmt(b), "SMOTE before split": fmt(a), "Inflation": f"{a[0] - b[0]:+.3f}"})
pd.DataFrame(leak).to_csv(os.path.join(out_dir, "tableR3_leakage.csv"), index=False)

# ---------- Table R4: external validation with bootstrap CIs and paired differences vs penalised Cox ----------
e = pd.read_csv(os.path.join(res_dir, "external_bootstrap.csv"))
ref = e[(e.model == "Cox")].set_index("boot")
rows = []
for k, m, s in ORDER:
    x = e[(e.kind == k) & (e.model == m) & (e.strategy == s)].set_index("boot")
    r = {"Model": name(k, m, s)}
    for c in ["bin_auc"] + METRICS:
        t = boot_ci(x.loc[-1, c], x.loc[x.index >= 0, c]); r[c] = fmt(t); summ[(k, m, s, "ext", c)] = t
    for c in ["uno_c", "ipa_36", "ipa_60"]:
        dd = (x[c] - ref[c]).dropna()
        p = 2 * min((dd.loc[dd.index >= 0] <= 0).mean(), (dd.loc[dd.index >= 0] >= 0).mean())
        r[f"diff_vs_cox_{c}"] = f"{dd.loc[-1]:+.3f} ({np.percentile(dd.loc[dd.index >= 0], 2.5):+.3f} to {np.percentile(dd.loc[dd.index >= 0], 97.5):+.3f})"
        r[f"p_vs_cox_{c}"] = "-" if m == "Cox" else (f"{max(p, 1 / 500):.3f}" if p >= 0.001 else "<0.002")
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tableR4_external.csv"), index=False)

# ---------- Table R5: sensitivity analyses ----------
sdf = pd.read_csv(os.path.join(sens_dir, "sensitivity_bootstrap.csv"))
sdesc = json.load(open(os.path.join(sens_dir, "sensitivity_description.json")))
ANAME = {"MAIN": "Main analysis", "S1_fixed_horizon": "S1 Fixed-horizon classifier (censored before h dropped)",
         "S2_full_followup": "S2 Full Rotterdam follow-up (no censoring at 84 months)", "S3_all_nodes": "S3 Node-negative patients added (n = 2982)"}
rows = []
main_sel = [("classifier", "LR", "none"), ("classifier", "LR", "smote"), ("classifier", "XGB", "none"), ("classifier", "XGB", "smote"), ("survival", "Cox", "none"), ("survival", "GBS", "none")]
for k, m, s in main_sel:
    rows.append({"Analysis": ANAME["MAIN"], "Model": name(k, m, s), **{c: fmt(summ[(k, m, s, "ext", c)]) for c in ["uno_c", "ipa_36", "ipa_60", "oe_36", "oe_60"]}})
for a in ["S1_fixed_horizon", "S2_full_followup", "S3_all_nodes"]:
    for (k, m, s), x in sdf[sdf.analysis == a].groupby(["kind", "model", "strategy"], sort=False):
        x = x.set_index("boot"); kk = "survival" if k == "survival" else "classifier"
        r = {"Analysis": ANAME[a], "Model": name(kk, m, s)}
        for c in ["uno_c", "ipa_36", "ipa_60", "oe_36", "oe_60"]:
            t = boot_ci(x.loc[-1, c], x.loc[x.index >= 0, c]); r[c] = fmt(t); summ[(a, k, m, s, c)] = t
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tableR5_sensitivity.csv"), index=False)

# ---------- Figure R1: external observed/expected ratios ----------
fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.55), sharey=True)
ylab = [name(*o) for o in ORDER]
for ax, h, lab in zip(axes, H, "ab"):
    for i, o in enumerate(ORDER):
        t = summ[(*o, "ext", f"oe_{h}")]
        col = PALETTE[0] if o[0] == "classifier" and o[2] == "none" else PALETTE[1] if o[0] == "classifier" else PALETTE[2]
        ax.errorbar(t[0], i, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt=MARKERS[0], color=col, ms=3.5, capsize=2, lw=0.9)
    ax.axvline(1, color="0.3", lw=0.8, ls="--")
    ax.set_title(f"Risk by {h} months"); ax.set_xlabel("Observed / expected events (GBSG)")
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ylab); ax.invert_yaxis(); panel_label(ax, lab)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=PALETTE[0], marker="o", ls="", label="Classifier, no correction"),
                        Line2D([], [], color=PALETTE[1], marker="o", ls="", label="Classifier, rebalanced"),
                        Line2D([], [], color=PALETTE[2], marker="o", ls="", label="Survival model")], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, bbox_transform=fig.transFigure)
fig.tight_layout(rect=(0, 0.06, 1, 1)); save_figure(fig, os.path.join(out_dir, "figR1_external_oe"))

# ---------- Figure R2: external calibration curves ----------
Xv, ev, tv = M.load_gbsg(gpath)
pred = pd.read_csv(os.path.join(res_dir, "external_predictions.csv.gz"))
CAL = [("classifier", "LR", "none"), ("classifier", "LR", "smote"), ("classifier", "XGB", "smote"), ("survival", "Cox", "none"), ("survival", "GBS", "none")]


def km_risk_ci(t, e, h):
    tt, s, ci = kaplan_meier_estimator(e.astype(bool), t, conf_type="log-log")
    i = np.searchsorted(tt, h, side="right") - 1
    if i < 0:
        return 0.0, 0.0, 0.0
    return 1 - s[i], 1 - ci[1][i], 1 - ci[0][i]


fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.5))
for ax, h, lab in zip(axes, H, "ab"):
    for j, (k, m, s) in enumerate(CAL):
        p = pred[(pred.kind == k) & (pred.model == m) & (pred.strategy == s)].sort_values("idx")[f"risk_{h}"].values
        g = pd.qcut(p, 5, labels=False, duplicates="drop")
        xs, ys, lo, hi = [], [], [], []
        for q in np.unique(g):
            sel = g == q; r = km_risk_ci(tv[sel], ev[sel], h)
            xs.append(p[sel].mean()); ys.append(r[0]); lo.append(r[1]); hi.append(r[2])
        ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], marker=MARKERS[j], color=PALETTE[j], ms=3.5, lw=1, capsize=1.5, label=name(k, m, s))
    ax.plot([0, 1], [0, 1], color="0.4", ls="--", lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel(f"Predicted risk by {h} months"); ax.set_ylabel(f"Observed risk by {h} months (Kaplan-Meier)"); panel_label(ax, lab)
axes[1].legend(loc="upper left", frameon=False, fontsize=6.5)
fig.tight_layout(); save_figure(fig, os.path.join(out_dir, "figR2_external_calibration"))


# ---------- Figure R3: decision curves at 60 months in GBSG ----------
def net_benefit(p, t, e, h, pt):
    n = len(p); high = p >= pt
    if high.sum() == 0:
        return 0.0
    r = km_risk_ci(t[high], e[high], h)[0]
    return (r * high.sum() - (1 - r) * high.sum() * pt / (1 - pt)) / n


thr = np.linspace(0.2, 0.8, 61)
fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.45))
dca = {}
for ax, h, lab in zip(axes, H, "ab"):
    prev = km_risk_ci(tv, ev, h)[0]
    ax.plot(thr, prev - (1 - prev) * thr / (1 - thr), color="0.55", lw=0.9, label="Treat all")
    ax.axhline(0, color="0.2", lw=0.8, label="Treat none")
    for j, (k, m, s) in enumerate(CAL):
        p = pred[(pred.kind == k) & (pred.model == m) & (pred.strategy == s)].sort_values("idx")[f"risk_{h}"].values
        nb = np.array([net_benefit(p, tv, ev, h, x) for x in thr]); dca[(h, name(k, m, s))] = nb
        ax.plot(thr, nb, color=PALETTE[j], lw=1.1, ls=["-", "--", ":", "-", "-."][j], label=name(k, m, s))
    ax.set_ylim(-0.05, prev - (1 - prev) * thr[0] / (1 - thr[0]) + 0.03); ax.set_xlabel(f"Threshold risk by {h} months"); ax.set_ylabel("Net benefit"); panel_label(ax, lab)
axes[1].legend(loc="upper right", frameon=False, fontsize=6.5)
fig.tight_layout(); save_figure(fig, os.path.join(out_dir, "figR3_external_decision_curves"))
pd.DataFrame({"threshold": thr, **{f"{h}m | {n}": v for (h, n), v in dca.items()}}).round(4).to_csv(os.path.join(out_dir, "decision_curves_values.csv"), index=False)

json.dump({"|".join(map(str, k)): [round(float(v), 4) for v in t] for k, t in summ.items()}, open(os.path.join(out_dir, "summary_numbers.json"), "w"), indent=0)
print("analysis done")
