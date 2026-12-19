"""Tables and figures for wpbc_experiments.py output.

Usage: python wpbc_analysis.py <wpbc.data> <results_dir> <figure_style_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy import stats

data_path, res_dir, style_dir, out_dir = sys.argv[1:5]
sys.path.insert(0, style_dir)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_style, PALETTE, MARKERS, save_figure, double_column, single_column
from wpbc_experiments import load, HORIZONS
from sksurv.nonparametric import kaplan_meier_estimator

os.makedirs(out_dir, exist_ok=True)
df = load(data_path)
d = pd.read_csv(os.path.join(res_dir, "results_per_fold.csv"), keep_default_na=False, na_values=[""])
preds = pd.read_csv(os.path.join(res_dir, "predictions.csv.gz"), keep_default_na=False, na_values=[""])
N_TE_N_TR = 0.25  # 5-fold CV

LABEL = {("classifier", "LR"): "Logistic regression", ("classifier", "RF"): "Random forest",
         ("classifier", "XGB"): "XGBoost", ("survival", "Cox"): "Penalised Cox",
         ("survival", "RSF"): "Random survival forest", ("survival", "GBS"): "Gradient-boosted survival",
         ("classifier_leaky", "LR"): "Logistic regression", ("classifier_leaky", "RF"): "Random forest",
         ("classifier_leaky", "XGB"): "XGBoost"}
SNAME = {"none": "No correction", "class_weight": "Class weights", "smote": "SMOTE", "adasyn": "ADASYN",
         "smote_before_split": "SMOTE before split"}
ORDER = [("classifier", m, s) for m in ["LR", "RF", "XGB"] for s in ["none", "class_weight", "smote", "adasyn"]] + \
        [("survival", m, "none") for m in ["Cox", "RSF", "GBS"]]


def mean_ci(x, corrected=True):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m, s2, J = x.mean(), x.var(ddof=1), len(x)
    se = np.sqrt((1 / J + (N_TE_N_TR if corrected else 0)) * s2)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h


def fmt(t, nd=3):
    return f"{t[0]:.{nd}f} ({t[1]:.{nd}f} to {t[2]:.{nd}f})"


# ---------- Table 1: cohort and censoring ----------
desc = json.load(open(os.path.join(res_dir, "data_description.json")))
pd.DataFrame([desc]).T.rename(columns={0: "value"}).to_csv(os.path.join(out_dir, "table1_cohort_censoring.csv"))

# ---------- Table 2: main results ----------
METS = [("bin_auc", "AUC vs R/N label"), ("bin_accuracy", "Accuracy vs R/N label"),
        ("bin_recall", "Recall vs R/N label"), ("uno_c", "Uno C (to 36 m)"),
        ("td_auc_24", "Time-dependent AUC 24 m"), ("td_auc_36", "Time-dependent AUC 36 m"),
        ("brier_24", "IPCW Brier 24 m"), ("brier_36", "IPCW Brier 36 m"),
        ("ipa_24", "Scaled Brier (IPA) 24 m"), ("ipa_36", "Scaled Brier (IPA) 36 m"),
        ("oe_24", "Observed/expected 24 m"), ("oe_36", "Observed/expected 36 m")]
rows = []
for kind, m, s in ORDER + [("classifier_leaky", mm, "smote_before_split") for mm in ["LR", "RF", "XGB"]]:
    g = d[(d.kind == kind) & (d.model == m) & (d.strategy == s)]
    r = {"family": {"classifier": "Binary classifier", "survival": "Survival model",
                    "classifier_leaky": "Binary classifier, leaky"}[kind],
         "model": LABEL[(kind, m)], "imbalance_handling": SNAME[s], "folds": len(g)}
    for k, lab in METS:
        r[lab] = fmt(mean_ci(g[k])) if g[k].notna().any() else ""
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "table2_main_results.csv"), index=False)

# ---------- Table 3: paired differences versus penalised Cox ----------
def paired(diff):
    diff = np.asarray(diff, float); J = len(diff); m = diff.mean(); s2 = diff.var(ddof=1)
    se = np.sqrt((1 / J + N_TE_N_TR) * s2); t = m / se
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(t), J - 1)

ref = d[(d.kind == "survival") & (d.model == "Cox")].set_index(["rep", "fold"])
rows = []
for kind, m, s in ORDER:
    if (kind, m) == ("survival", "Cox"):
        continue
    g = d[(d.kind == kind) & (d.model == m) & (d.strategy == s)].set_index(["rep", "fold"])
    r = {"model": LABEL[(kind, m)], "imbalance_handling": SNAME[s]}
    for k in ["uno_c", "td_auc_36", "brier_36", "ipa_36"]:
        mm, lo, hi, p = paired(g[k] - ref.loc[g.index, k])
        r[f"diff_{k}"] = f"{mm:.3f} ({lo:.3f} to {hi:.3f})"; r[f"p_{k}"] = round(p, 4)
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "table3_paired_vs_cox.csv"), index=False)

# ================= Figures =================
apply_style()

# Figure 1: Kaplan-Meier and censoring
fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.38))
t, s = kaplan_meier_estimator(df.event.astype(bool).values, df.time.values)
axes[0].step(t, 1 - s, where="post", color=PALETTE[0], lw=1.3)
cens = df[df.event == 0].time.values
axes[0].plot(cens, np.interp(cens, t, 1 - s), "|", color="0.4", ms=5, label="Censored (no recurrence yet)")
for h in HORIZONS:
    axes[0].axvline(h, color="0.6", lw=0.7, ls="--")
axes[0].set_xlabel("Months since surgery"); axes[0].set_ylabel("Cumulative recurrence (Kaplan-Meier)")
axes[0].set_title("(a)", loc="left", fontweight="bold")
axes[0].legend(frameon=False, loc="lower right")
bins = np.arange(0, 130, 6)
axes[1].hist([df[df.event == 1].time, df[df.event == 0].time], bins=bins, stacked=True,
             color=[PALETTE[1], "0.7"], label=["Recurrence (R)", "No recurrence (N): censored"])
axes[1].set_xlabel("Follow-up time (months)"); axes[1].set_ylabel("Patients")
axes[1].set_title("(b)", loc="left", fontweight="bold")
axes[1].legend(frameon=False)
fig.tight_layout(w_pad=3)
save_figure(fig, os.path.join(out_dir, "fig1_followup_and_censoring"))
plt.close(fig)

# Figure 2: leakage — AUC against the R/N label, correct vs SMOTE before split
fig, ax = plt.subplots(figsize=single_column(aspect=0.7))
for i, m in enumerate(["LR", "RF", "XGB"]):
    a = mean_ci(d[(d.kind == "classifier") & (d.model == m) & (d.strategy == "smote")]["bin_auc"])
    b = mean_ci(d[(d.kind == "classifier_leaky") & (d.model == m)]["bin_auc"])
    ax.plot([a[0], b[0]], [i, i], color="0.75", lw=1.5, zorder=1)
    ax.errorbar(a[0], i, xerr=[[a[0] - a[1]], [a[2] - a[0]]], fmt="o", color=PALETTE[0], ms=4,
                label="SMOTE inside training folds" if i == 0 else None)
    ax.errorbar(b[0], i, xerr=[[b[0] - b[1]], [b[2] - b[0]]], fmt="s", color=PALETTE[1], ms=4,
                label="SMOTE before the split" if i == 0 else None)
ax.axvline(0.5, color="0.5", lw=0.7, ls=":")
ax.set_yticks(range(3)); ax.set_yticklabels([LABEL[("classifier", m)] for m in ["LR", "RF", "XGB"]])
ax.set_xlim(0.45, 1.0)
ax.set_xlabel("AUC for recurrence (R vs N), repeated 5-fold CV")
ax.grid(axis="x", alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False)
fig.tight_layout()
save_figure(fig, os.path.join(out_dir, "fig2_leakage_inflation"))
plt.close(fig)

# Figure 3: discrimination and calibration by approach (36 months)
fig, axes = plt.subplots(1, 3, figsize=double_column(aspect=0.5), sharey=True)
labels = []
for i, (kind, m, s) in enumerate(ORDER):
    g = d[(d.kind == kind) & (d.model == m) & (d.strategy == s)]
    col = PALETTE[["none", "class_weight", "smote", "adasyn"].index(s)] if kind == "classifier" else PALETTE[5]
    mk = "o" if kind == "classifier" else "D"
    for ax, k in zip(axes, ["uno_c", "ipa_36", "oe_36"]):
        mm, lo, hi = mean_ci(g[k])
        ax.errorbar(mm, i, xerr=[[mm - lo], [hi - mm]], fmt=mk, color=col, ms=4, lw=0.8)
    labels.append(f"{LABEL[(kind, m)]}: {SNAME[s]}" if kind == "classifier" else LABEL[(kind, m)])
axes[0].set_yticks(range(len(ORDER))); axes[0].set_yticklabels(labels)
axes[0].invert_yaxis()
axes[0].set_xlabel("Uno C-index (to 36 m)"); axes[0].axvline(0.5, color="0.5", lw=0.7, ls=":")
axes[1].set_xlabel("Scaled Brier (IPA), 36 m"); axes[1].axvline(0, color="0.5", lw=0.7, ls="--")
axes[2].set_xlabel("Observed/expected, 36 m"); axes[2].axvline(1, color="0.5", lw=0.7, ls="--")
for ax, l in zip(axes, "abc"):
    ax.set_title(f"({l})", loc="left", fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    for y in [3.5, 7.5, 11.5]:
        ax.axhline(y, color="0.85", lw=0.6)
fig.tight_layout()
save_figure(fig, os.path.join(out_dir, "fig3_discrimination_calibration_36m"))
plt.close(fig)

# Figure 4: calibration at 36 months (first repeat, out-of-fold), predicted vs Kaplan-Meier observed by risk tertile
def km_at(time, event, h):
    tt, ss = kaplan_meier_estimator(event.astype(bool), time)
    i = np.searchsorted(tt, h, side="right") - 1
    return 1 - (ss[i] if i >= 0 else 1.0)

p0 = preds[preds.rep == 0]
fig, axes = plt.subplots(1, 3, figsize=double_column(aspect=0.36), sharey=True)
for ax, m in zip(axes, ["LR", "RF", "XGB"]):
    sets = [("classifier", m, "none"), ("classifier", m, "smote"), ("survival", {"LR": "Cox", "RF": "RSF", "XGB": "GBS"}[m], "none")]
    for j, (kind, mm, s) in enumerate(sets):
        g = p0[(p0.kind == kind) & (p0.model == mm) & (p0.strategy == s)].sort_values("idx")
        r = g["risk_36"].values; idx = g["idx"].values
        q = pd.qcut(r, 3, labels=False, duplicates="drop")
        xs, ys = [], []
        for b in np.unique(q):
            sel = idx[q == b]
            xs.append(r[q == b].mean()); ys.append(km_at(df.time.values[sel], df.event.values[sel], 36))
        lab = f"{LABEL[(kind, mm)]}" + (f" + {SNAME[s]}" if kind == "classifier" else "")
        ax.plot(xs, ys, marker=MARKERS[j], ms=4, lw=1, color=[PALETTE[0], PALETTE[2], PALETTE[5]][j], label=lab)
    ax.plot([0, 1], [0, 1], color="0.5", lw=0.8, ls="--")
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.set_xlabel("Predicted risk by 36 months")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
axes[0].set_ylabel("Observed risk by 36 months (KM)")
fig.tight_layout()
save_figure(fig, os.path.join(out_dir, "fig4_calibration_36m_tertiles"))
plt.close(fig)
print("written to", out_dir)
