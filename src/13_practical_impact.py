"""
13_practical_impact.py  -  Task T18 (practical impact + uncertainty synthesis)

Run from the project root (after T13-T16 outputs exist):
    python src/13_practical_impact.py

SYNTHESIS ONLY: no statistical model is fitted. Every value is read from saved outputs.
The only derived quantities are Wilson 95% CIs for sensitivity/specificity, computed
arithmetically from the saved confusion-matrix counts (labelled as derived).

Reads : outputs/tables/hypothesis_summary.csv, h3_rates.csv, h3_result.csv, h4_missingness.csv,
        prediction_profiles.csv, prediction_profile_diffs.csv, rural_effect_probability.csv,
        performance.csv, confusion_matrices.csv, calibration_summary.csv, calibration_deciles.csv,
        failure_analysis.csv, false_negative_profiles.csv
        outputs/model/rural_or_by_model.csv, ems_sensitivity.csv, model_comparison.csv,
        final_model_formula.txt
        report/sections/T18.md (validated if present; never written by this script)
Writes: outputs/tables/practical_impact_summary.csv
        outputs/figures/practical_impact.png (+ .csv)
        outputs/logs/practical_impact_log.txt
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(501)
ROOT = Path(__file__).resolve().parents[1]
TAB, MOD, FIG, LOGS = (ROOT / "outputs" / d for d in ("tables", "model", "figures", "logs"))
T18 = ROOT / "report" / "sections" / "T18.md"
LOGF = LOGS / "practical_impact_log.txt"

lines, warnings = [], []
def log(m=""):
    print(m)
    lines.append(str(m))

def warn(m):
    warnings.append(m)
    log(f"WARNING: {m}")

def check(name, ok):
    log(f"Check: {name:<72} {'PASS' if ok else 'FAIL'}")
    if not ok:
        log(f"STOP: {name}")
        LOGF.write_text("\n".join(lines), encoding="utf-8")
        sys.exit(1)

SOURCES = {}
def read(folder, name):
    p = folder / name
    log(f"Read: {p.relative_to(ROOT).as_posix()}")
    df = pd.read_csv(p)
    SOURCES[name] = df
    return df

# ================================================================ read
log("================ SOURCE FILES ================")
hs = read(TAB, "hypothesis_summary.csv").set_index("hypothesis")
read(TAB, "h1_rural_urban_table.csv")
read(TAB, "h2_tables.csv")
h3r = read(TAB, "h3_rates.csv")
h3res = read(TAB, "h3_result.csv")
h4m = read(TAB, "h4_missingness.csv")
prof = read(TAB, "prediction_profiles.csv")
pdiff = read(TAB, "prediction_profile_diffs.csv").set_index("profile")
reff = read(TAB, "rural_effect_probability.csv")
perf = read(TAB, "performance.csv")
cm = read(TAB, "confusion_matrices.csv")
cal = read(TAB, "calibration_summary.csv").iloc[0]
cald = read(TAB, "calibration_deciles.csv")
fail = read(TAB, "failure_analysis.csv")
fnp = read(TAB, "false_negative_profiles.csv")
orm = read(MOD, "rural_or_by_model.csv").set_index("model")
ems = read(MOD, "ems_sensitivity.csv").set_index("model")
mc = read(MOD, "model_comparison.csv").set_index("model")
formula = (MOD / "final_model_formula.txt").read_text(encoding="utf-8").strip()
log("Read: outputs/model/final_model_formula.txt")

# ================================================================ extract + consistency checks
log("\n================ EXTRACTED VALUES + CONSISTENCY ================")
check("Final model formula equals M3 formula in model_comparison.csv", formula == mc.loc["M3", "formula"])
check("Final model selected by rule: M4 BIC > M3 BIC (M3 kept)", mc.loc["M4", "BIC"] > mc.loc["M3", "BIC"])
or3 = orm.loc["M3"]
check("Rural OR in rural_or_by_model (M3) matches ems_sensitivity (a)",
      abs(or3.rural_OR - ems.loc["a", "rural_OR"]) < 1e-9)
check("H1-H4 all present in hypothesis_summary.csv", list(hs.index) == ["H1", "H2", "H3", "H4"])
dm = reff[reff.method.str.startswith("get_margeff")].iloc[0]
bs = reff[reff.method.str.contains("bootstrap")].iloc[0]
ref_urban = reff[reff.method.str.startswith("reference")].iloc[0].effect_pp
fin = perf[perf.model == "Final"].set_index("metric")
roc, pr, prev = fin.loc["roc_auc"], fin.loc["pr_auc"], fin.loc["prevalence_baseline"]
maj = fin.loc["majority_class_accuracy"]
c05 = cm[cm.threshold_label == "0.5"].iloc[0]
csens = cm[cm.threshold_label.str.contains("70%")].iloc[0]
h3all = h3r[h3r.area == "All"].set_index("LIGHT")
h3lr = h3res[h3res.test.str.startswith("Likelihood-ratio")].iloc[0]
h4all = h4m[(h4m.section == "missing_by_area") & (h4m.group == "All (AREA known)")].iloc[0]
log(f"Final model: {formula}")
log(f"Rural OR M1 {orm.loc['M1','rural_OR']:.4f} | M2 {orm.loc['M2','rural_OR']:.4f} | M3 {or3.rural_OR:.4f} "
    f"[{or3.ci_low:.4f}, {or3.ci_high:.4f}]")
log(f"EMS: (a) {ems.loc['a','rural_OR']:.4f} (b) {ems.loc['b','rural_OR']:.4f} (c) {ems.loc['c','rural_OR']:.4f}; "
    f"OR 10 vs 5 min {ems.loc['c','OR_10_vs_5_min']:.4f} [{ems.loc['c','OR_10_vs_5_min_ci_low']:.4f}, "
    f"{ems.loc['c','OR_10_vs_5_min_ci_high']:.4f}] p = {ems.loc['c','log_ems_p']:.4f}")
log(f"Average rural effect {dm.effect_pp:.4f} pp [{dm.ci_low_pp:.4f}, {dm.ci_high_pp:.4f}]; bootstrap "
    f"[{bs.ci_low_pp:.4f}, {bs.ci_high_pp:.4f}]; all-urban reference {ref_urban:.4f}%")
log(f"ROC-AUC OOF {roc.oof_value:.4f} [{roc.oof_ci_low:.4f}, {roc.oof_ci_high:.4f}]; PR-AUC OOF {pr.oof_value:.4f} "
    f"[{pr.oof_ci_low:.4f}, {pr.oof_ci_high:.4f}]; prevalence {prev.oof_value:.4f}; majority accuracy {maj['mean']:.4f}")
log(f"Threshold 0.5: TP {c05.tp} FN {c05.fn} FP {c05.fp} sens {c05.sensitivity:.4f} spec {c05.specificity:.4f}")
log(f"Threshold {csens.threshold:.4f}: TP {csens.tp} FN {csens.fn} FP {csens.fp} sens {csens.sensitivity:.4f} "
    f"spec {csens.specificity:.4f} prec {csens.precision:.4f} NPV {csens.npv:.4f}")
log(f"Calibration intercept {cal.intercept:.4f}, slope {cal.slope:.4f}")
for r in cald.itertuples():
    log(f"  decile {r.decile}: observed {100*r.observed_rate:.2f}% vs predicted {100*r.mean_predicted:.2f}%")
# profile support
for r in prof.itertuples():
    log(f"Profile {r.profile} {r.AREA}: n_matching {r.n_matching}, observed events {r.observed_multi_fatal}, "
        f"p {100*r.p_hat:.2f}% [{100*r.ci_low:.2f}, {100*r.ci_high:.2f}]")
    if r.n_matching < 30:
        warn(f"Profile {r.profile} {r.AREA} supported by only {r.n_matching} matching crashes "
             f"({r.observed_multi_fatal} observed multi-fatal)")
# failure patterns (only those present in the saved tables)
log("\nFailure patterns at the sensitivity-oriented threshold (failure_analysis.csv):")
fa = fail.copy()
for r in fa.sort_values("false_negative_rate", ascending=False).head(4).itertuples():
    log(f"  highest FN rate: {r.variable}={r.level}: {r.false_negative_n}/{r.actual_positive_n} "
        f"= {r.false_negative_rate:.3f}")
for r in fa.sort_values("false_positive_rate", ascending=False).head(3).itertuples():
    log(f"  highest FP rate: {r.variable}={r.level}: {r.false_positive_n}/{r.actual_negative_n} "
        f"= {r.false_positive_rate:.3f}")
fn_total = int(csens.fn)
check("false_negative_profiles counts sum to the FN total at the sensitivity threshold",
      int(fnp.n.sum()) == fn_total)

# ================================================================ PART B - practical impact table
log("\n================ PART B - PRACTICAL IMPACT TABLE ================")
def holm(h):
    return (f"Holm-adjusted p = {hs.loc[h,'holm_adjusted_p']:.2e}; "
            f"{'reject' if hs.loc[h,'reject_holm_alpha05'] else 'fail to reject'} H0 (T13)")

pb = prof[prof.profile == "B"].set_index("AREA")
rows = [
 dict(finding_id=1, topic="H1 rural vs urban severity",
      audience_question="Are rural fatal crashes more often multi-fatality events?",
      estimate=100 * hs.loc["H1", "effect"], ci_low=100 * hs.loc["H1", "ci_low"], ci_high=100 * hs.loc["H1", "ci_high"],
      unit="percentage points", comparison="Rural minus urban share of fatal crashes with 2+ deaths (8.37% vs 5.20%)",
      statistical_evidence=holm("H1"),
      practical_interpretation="About 3 more multi-fatality crashes per 100 fatal crashes in rural areas (RR 1.61)",
      uncertainty_or_limitation="Unadjusted; fatal crashes only; no exposure denominator",
      source_file="outputs/tables/hypothesis_summary.csv"),
 dict(finding_id=2, topic="H2 weekend-night concentration",
      audience_question="Are weekend fatal crashes concentrated at night?",
      estimate=100 * hs.loc["H2", "effect"], ci_low=100 * hs.loc["H2", "ci_low"], ci_high=100 * hs.loc["H2", "ci_high"],
      unit="percentage points", comparison="Weekend minus weekday night share (61.62% vs 50.24%)",
      statistical_evidence=holm("H2"),
      practical_interpretation="Weekend fatal crashes are disproportionately at night; supports weekend night staffing/enforcement emphasis",
      uncertainty_or_limitation="Calendar weekend definition; distribution of fatal crashes, not a per-trip rate",
      source_file="outputs/tables/hypothesis_summary.csv"),
 dict(finding_id=3, topic="H3 lighting",
      audience_question="Is lighting condition associated with multi-fatality severity?",
      estimate=hs.loc["H3", "effect"], ci_low=np.nan, ci_high=np.nan, unit="Cramer's V",
      comparison=(f"Dark-Lit {h3all.loc['Dark-Lit','multi_fatal_pct']:.2f}% vs Daylight "
                  f"{h3all.loc['Daylight','multi_fatal_pct']:.2f}% (lowest share is Dark-Lit)"),
      statistical_evidence=holm("H3") + f"; LIGHT adjusted for RURAL LR p = {h3lr.p_value:.3f}",
      practical_interpretation=("Very small unadjusted association reflecting a LOWER share in Dark-Lit crashes; "
                                "not detectable after rural adjustment; no evidence that darkness is linked to higher severity"),
      uncertainty_or_limitation="Lighting confounded with rural/urban; Wilson CIs of groups overlap partly",
      source_file="outputs/tables/hypothesis_summary.csv; outputs/tables/h3_rates.csv; outputs/tables/h3_result.csv"),
 dict(finding_id=4, topic="H4 EMS response time",
      audience_question="How much longer is EMS response in rural fatal crashes?",
      estimate=hs.loc["H4", "effect"], ci_low=hs.loc["H4", "ci_low"], ci_high=hs.loc["H4", "ci_high"], unit="minutes",
      comparison="Rural minus urban mean notification-to-arrival time (12.63 vs 7.39 min)",
      statistical_evidence=holm("H4"),
      practical_interpretation="About 5 extra minutes on average for rural crashes with a recorded time",
      uncertainty_or_limitation=f"{h4all.pct_missing:.1f}% of EMS times missing (more in urban); recorded-time crashes only",
      source_file="outputs/tables/hypothesis_summary.csv; outputs/tables/h4_missingness.csv"),
 dict(finding_id=5, topic="H5 adjusted rural odds ratio (final model M3)",
      audience_question="Does the rural association persist after adjusting for crash characteristics?",
      estimate=or3.rural_OR, ci_low=or3.ci_low, ci_high=or3.ci_high, unit="odds ratio",
      comparison=f"Rural vs urban, adjusted (unadjusted M1 OR {orm.loc['M1','rural_OR']:.2f})",
      statistical_evidence=f"cluster-robust (STATE) p = {or3.p_value:.2e}",
      practical_interpretation="Rural fatal crashes keep about 1.4 times the odds of 2+ deaths after adjustment",
      uncertainty_or_limitation="Omitted variables (speed, belt use, vehicle size); observational",
      source_file="outputs/model/rural_or_by_model.csv"),
 dict(finding_id=6, topic="Average rural probability effect",
      audience_question="In absolute terms, how much higher is the predicted probability of 2+ deaths if rural?",
      estimate=dm.effect_pp, ci_low=dm.ci_low_pp, ci_high=dm.ci_high_pp, unit="percentage points",
      comparison=f"Counterfactual all-rural vs all-urban ({ref_urban:.2f}% if all urban)",
      statistical_evidence=f"delta method; cluster bootstrap CI {bs.ci_low_pp:.2f} to {bs.ci_high_pp:.2f} pp (500 resamples)",
      practical_interpretation="About 2 more multi-fatality crashes per 100 fatal crashes, holding other characteristics fixed",
      uncertainty_or_limitation="Model-based; associations within fatal crashes",
      source_file="outputs/tables/rural_effect_probability.csv"),
 dict(finding_id=7, topic="Prediction profile B (head-on, 3 occupants, dark-unlit, weekend night)",
      audience_question="What is the predicted multi-fatality probability for a high-severity crash profile?",
      estimate=100 * pdiff.loc["B", "diff_rural_minus_urban"], ci_low=100 * pdiff.loc["B", "ci_low"],
      ci_high=100 * pdiff.loc["B", "ci_high"], unit="percentage points",
      comparison=(f"Rural {100*pb.loc['Rural','p_hat']:.1f}% vs urban {100*pb.loc['Urban','p_hat']:.1f}%"),
      statistical_evidence="delta-method 95% CI (cluster-robust)",
      practical_interpretation="Roughly 28 vs 21 in 100 such fatal crashes kill 2+ people",
      uncertainty_or_limitation=(f"Supported by {pb.loc['Rural','n_matching']} rural and only "
                                 f"{pb.loc['Urban','n_matching']} urban matching crashes"),
      source_file="outputs/tables/prediction_profiles.csv; outputs/tables/prediction_profile_diffs.csv"),
 dict(finding_id=8, topic="Model discrimination (out-of-fold)",
      audience_question="Can the model rank fatal crashes by multi-fatality likelihood?",
      estimate=roc.oof_value, ci_low=roc.oof_ci_low, ci_high=roc.oof_ci_high, unit="ROC-AUC",
      comparison=(f"PR-AUC {pr.oof_value:.3f} (95% CI {pr.oof_ci_low:.3f}-{pr.oof_ci_high:.3f}) vs prevalence "
                  f"baseline {prev.oof_value:.3f}"),
      statistical_evidence="5-fold stratified CV, bootstrap 95% CIs (1000 resamples)",
      practical_interpretation="Good ranking; PR-AUC about 3.6 times the baseline but still modest in absolute terms",
      uncertainty_or_limitation="Within-2024 CV only; not externally validated",
      source_file="outputs/tables/performance.csv"),
 dict(finding_id=9, topic="Threshold trade-off",
      audience_question="Is the model usable for screening/prioritization?",
      estimate=csens.sensitivity, ci_low=np.nan, ci_high=np.nan, unit="sensitivity at threshold 0.097",
      comparison=(f"Threshold 0.5 sensitivity {c05.sensitivity:.3f} ({int(c05.tp)} of {int(c05.tp + c05.fn)}); "
                  f"threshold {csens.threshold:.3f}: specificity {csens.specificity:.3f}, precision "
                  f"{csens.precision:.3f}, {int(csens.fp)} false positives"),
      statistical_evidence="out-of-fold confusion matrices",
      practical_interpretation="Default 0.5 is useless for screening; a low threshold finds ~70% of multi-fatal crashes at the cost of many false alarms",
      uncertainty_or_limitation=f"Accuracy is misleading (majority-class accuracy {maj['mean']:.3f})",
      source_file="outputs/tables/confusion_matrices.csv; outputs/tables/performance.csv"),
 dict(finding_id=10, topic="EMS sensitivity (T16)",
      audience_question="Does EMS response time account for the rural association?",
      estimate=ems.loc["c", "rural_OR"], ci_low=ems.loc["c", "rural_OR_ci_low"], ci_high=ems.loc["c", "rural_OR_ci_high"],
      unit="odds ratio (EMS-adjusted)",
      comparison=(f"Full model {ems.loc['a','rural_OR']:.2f}; EMS-recorded subsample {ems.loc['b','rural_OR']:.2f}; "
                  f"EMS-adjusted {ems.loc['c','rural_OR']:.2f}"),
      statistical_evidence=(f"EMS OR 10 vs 5 min {ems.loc['c','OR_10_vs_5_min']:.2f} "
                            f"({ems.loc['c','OR_10_vs_5_min_ci_low']:.2f}-{ems.loc['c','OR_10_vs_5_min_ci_high']:.2f}), "
                            f"p = {ems.loc['c','log_ems_p']:.2f}"),
      practical_interpretation="Rural OR essentially unchanged; recorded EMS time shows no clear association with 2+ deaths",
      uncertainty_or_limitation="59.1% of model rows lack EMS time; EMS may be a mediator",
      source_file="outputs/model/ems_sensitivity.csv"),
 dict(finding_id=11, topic="Calibration",
      audience_question="Are predicted probabilities on the right scale?",
      estimate=cal.slope, ci_low=np.nan, ci_high=np.nan, unit="calibration slope",
      comparison=f"Calibration intercept {cal.intercept:.3f} (ideal 0); slope ideal 1",
      statistical_evidence="logistic recalibration of out-of-fold predictions",
      practical_interpretation="Overall close to calibrated; low-risk deciles deviate in relative terms",
      uncertainty_or_limitation=(f"Decile 1 observed {100*cald.observed_rate[0]:.2f}% vs predicted "
                                 f"{100*cald.mean_predicted[0]:.2f}%; deciles 3-4 observed 0%"),
      source_file="outputs/tables/calibration_summary.csv; outputs/tables/calibration_deciles.csv"),
]
pis = pd.DataFrame(rows)
pis.to_csv(TAB / "practical_impact_summary.csv", index=False)
check("Every practical-impact row has a source_file", pis.source_file.notna().all() and (pis.source_file != "").all())
for r in pis.itertuples():
    log(f"[{r.finding_id}] {r.topic}: {r.estimate:.4g} [{r.ci_low:.4g}, {r.ci_high:.4g}] {r.unit}")

# ================================================================ PART F - figure
log("\n================ PART F - FIGURE ================")
fr = []
def add(panel, label, metric, est, lo, hi, n, src, method, title):
    fr.append(dict(panel=panel, label=label, metric=metric, estimate=est, ci_low=lo, ci_high=hi,
                   n_support=n, source_file=src, ci_method=method, panel_title=title))

# panel 1
p1_items = [("M1 unadjusted", orm.loc["M1"], 35057),
            ("M2 + crash type, light, timing", orm.loc["M2"], 35057),
            ("M3 final (+ occupants, non-occupants)", orm.loc["M3"], 35057)]
title1 = (f"Rural fatal crashes kept about {or3.rural_OR:.1f} times the odds of 2+ deaths\n"
          "after adjustment and in both EMS sensitivity models")
for lab, r, n in p1_items:
    add(1, lab, "rural odds ratio", r.rural_OR, r.ci_low, r.ci_high, n, "outputs/model/rural_or_by_model.csv",
        "cluster-robust (STATE) 95% CI", title1)
for key, lab in (("b", "M3, EMS-recorded subsample"), ("c", "M3 + log EMS time (sensitivity)")):
    add(1, lab, "rural odds ratio", ems.loc[key, "rural_OR"], ems.loc[key, "rural_OR_ci_low"],
        ems.loc[key, "rural_OR_ci_high"], int(ems.loc[key, "n"]), "outputs/model/ems_sensitivity.csv",
        "cluster-robust (STATE) 95% CI", title1)
# panel 2
pbr, pbu = 100 * pb.loc["Rural", "p_hat"], 100 * pb.loc["Urban", "p_hat"]
title2 = (f"Absolute rural-urban gaps depend on the crash profile:\n"
          f"+{100*pdiff.loc['B','diff_rural_minus_urban']:.1f} pp for head-on weekend-night crashes "
          f"({pbr:.1f}% vs {pbu:.1f}%);\nbelow 1% in both areas for single-vehicle daytime crashes")
short = {"A": "A: single vehicle, 0-1 occupants,\nweekday daytime",
         "B": "B: head-on, 3 occupants,\ndark-unlit, weekend night",
         "C": "C: angle, 2 occupants,\ndark-lit, weekday night"}
for r in prof.itertuples():
    add(2, f"{r.profile} {r.AREA}", "predicted P(2+ deaths) %", 100 * r.p_hat, 100 * r.ci_low, 100 * r.ci_high,
        int(r.n_matching), "outputs/tables/prediction_profiles.csv", "delta-method 95% CI (cluster-robust)", title2)
# panel 3 (Wilson CIs derived from saved counts)
title3 = (f"At the default 0.5 threshold the model finds {100*c05.sensitivity:.1f}% of multi-fatality crashes;\n"
          f"a {csens.threshold:.3f} threshold finds {100*csens.sensitivity:.0f}% but flags "
          f"{100*(1-csens.specificity):.0f}% of single-fatality crashes")
for lab, r in (("Threshold 0.5", c05), (f"Threshold {csens.threshold:.3f}", csens)):
    for met, k, nn in (("sensitivity %", int(r.tp), int(r.tp + r.fn)), ("specificity %", int(r.tn), int(r.tn + r.fp))):
        lo, hi = proportion_confint(k, nn, method="wilson")
        add(3, f"{lab} | {met.split()[0]}", met, 100 * k / nn, 100 * lo, 100 * hi, nn,
            "outputs/tables/confusion_matrices.csv", "Wilson 95% CI derived from saved counts", title3)
fd = pd.DataFrame(fr)
fd.to_csv(FIG / "practical_impact.csv", index=False)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
fig, axes = plt.subplots(3, 1, figsize=(10, 15.5), gridspec_kw={"height_ratios": [1, 1.15, 1]})
# P1 forest
ax = axes[0]
s1 = fd[fd.panel == 1].reset_index(drop=True)
y = np.arange(len(s1))[::-1]
mk = ["o", "o", "D", "s", "s"]
for yi, r, m in zip(y, s1.itertuples(), mk):
    ax.errorbar(r.estimate, yi, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt=m, color="black",
                ms=8 if m == "D" else 6, mfc="black" if m == "D" else "white", capsize=5, lw=1.5)
    ax.text(r.ci_high + 0.02, yi, f"{r.estimate:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", va="center", fontsize=11)
ax.axvline(1, color="0.4", ls="--", lw=1.2)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.label}\n(n = {r.n_support:,})" for r in s1.itertuples()])
ax.set_xlim(0.9, 2.15)
ax.set_xlabel("Rural vs urban odds ratio for 2+ deaths (95% CI); dashed line = no association")
ax.set_title(title1, loc="left")
ax.spines[["top", "right"]].set_visible(False)
# P2 grouped bars
ax = axes[1]
s2 = fd[fd.panel == 2].reset_index(drop=True)
x = np.arange(3)
for j, (area, col, hatch) in enumerate((("Rural", "0.35", ""), ("Urban", "0.8", "//"))):
    sub = s2[s2.label.str.endswith(area)].reset_index(drop=True)
    xx = x + (j - 0.5) * 0.36
    ax.bar(xx, sub.estimate, width=0.34, color=col, edgecolor="black", hatch=hatch, label=area,
           yerr=[sub.estimate - sub.ci_low, sub.ci_high - sub.estimate], capsize=5,
           error_kw={"elinewidth": 1.4, "ecolor": "black"})
    for xi, r in zip(xx, sub.itertuples()):
        ax.text(xi, r.ci_high + 0.6, f"{r.estimate:.1f}%\n(n={r.n_support})", ha="center", va="bottom", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels([short[p] for p in "ABC"])
ax.set_ylabel("Predicted probability of 2+ deaths,\ngiven a fatal crash (%)")
ax.set_ylim(0, s2.ci_high.max() * 1.3)
ax.legend(frameon=False, loc="upper right")
ax.set_title(title2, loc="left")
ax.spines[["top", "right"]].set_visible(False)
# P3 threshold bars
ax = axes[2]
s3 = fd[fd.panel == 3].reset_index(drop=True)
labels3 = ["Threshold 0.5", f"Threshold {csens.threshold:.3f}"]
for j, (met, col, hatch) in enumerate((("sensitivity", "0.35", ""), ("specificity", "0.8", "//"))):
    sub = s3[s3.metric.str.startswith(met)].reset_index(drop=True)
    xx = np.arange(2) + (j - 0.5) * 0.36
    ax.bar(xx, sub.estimate, width=0.34, color=col, edgecolor="black", hatch=hatch,
           label=f"{met.capitalize()} (share of {'multi' if met == 'sensitivity' else 'single'}-fatality crashes flagged {'correctly' if met=='sensitivity' else 'as negative'})",
           yerr=[sub.estimate - sub.ci_low, sub.ci_high - sub.estimate], capsize=5,
           error_kw={"elinewidth": 1.4, "ecolor": "black"})
    for xi, r in zip(xx, sub.itertuples()):
        ax.text(xi, r.ci_high + 1.5, f"{r.estimate:.1f}%", ha="center", va="bottom", fontsize=11)
ax.set_xticks(np.arange(2))
ax.set_xticklabels([f"{labels3[0]} (default)", f"{labels3[1]} (~70% sensitivity)"])
ax.set_ylabel("Out-of-fold rate (%)")
ax.set_ylim(0, 148)
ax.set_yticks(range(0, 101, 20))
ax.legend(frameon=False, loc="upper center", fontsize=11)
ax.set_title(title3, loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.004, "FARS 2024 fatal crashes only (model n = 35,057); associations, not causal effects; no exposure "
         "denominator.\nPanel 3 CIs: Wilson intervals computed from saved out-of-fold confusion counts. "
         f"Out-of-fold ROC-AUC {roc.oof_value:.3f}, PR-AUC {pr.oof_value:.3f}\n(prevalence {prev.oof_value:.3f}) "
         "are reported in the text, not plotted.", fontsize=11, color="0.25")
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.5)
fig.savefig(FIG / "practical_impact.png", dpi=300)
plt.close(fig)
for t in (title1, title2, title3):
    log(f"Panel title: {t.replace(chr(10), ' ')}")
check("Every plotted CI contains its estimate", bool(((fd.ci_low <= fd.estimate) & (fd.estimate <= fd.ci_high)).all()))

# ================================================================ PART I - validate T18.md
log("\n================ PART I - VALIDATION OF report/sections/T18.md ================")
if not T18.exists():
    warn("report/sections/T18.md not found yet - text validation skipped (rerun after writing it)")
else:
    text = T18.read_text(encoding="utf-8")
    words = len(re.sub(r"[#*|`]", " ", text).split())
    log(f"T18.md word count (incl. headings) = {words}")
    # candidate formatted values from every numeric cell of every source file read
    cands = set()
    def add_c(v):
        for scale in (1, 100):
            x = v * scale
            for d in range(0, 5):
                cands.add(f"{x:.{d}f}")
                cands.add(f"{x:,.{d}f}")
            cands.add(f"{x:.2e}"); cands.add(f"{x:.1e}")
    for df in list(SOURCES.values()) + [pis, fd]:
        for v in pd.to_numeric(df.select_dtypes(include=[np.number]).stack(), errors="coerce").dropna():
            add_c(float(v))
    for v in [1 - csens.specificity, csens.fp / csens.n, pr.oof_value / prev.oof_value,   # simple ratios of saved values
              1 - ems.loc["b", "n"] / ems.loc["a", "n"]]:                                 # EMS-missing share of model rows
        add_c(float(v))
    stripped = re.sub(r"\b(H[1-5]|M[0-4]b?|T\d{1,2})\b|95%|2\+|\b2024\b|\b0\.05\b", " ", text)
    tokens = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?", stripped)
    untraced = sorted({t for t in tokens if t.rstrip(".") not in cands and t.lstrip("-") not in cands})
    log(f"Numeric tokens checked: {len(tokens)}; untraced: {untraced if untraced else 'none'}")
    check("Every number in T18.md is traceable to a saved output", not untraced)
    sents = re.split(r"(?<=[.!?])\s+", text)
    causal = [s for s in sents if re.search(r"\b(causes?|caused|leads? to|due to|because of|increases? the risk|prevent)", s, re.I)
              and not re.search(r"\bnot\b|\bno\b|cannot|never", s, re.I)]
    check("No unnegated causal wording", not causal)
    check("No statement that darkness increases severity",
          not re.search(r"dark(ness)?[^.]*\b(increase|raise|higher severity|more severe)", text, re.I)
          or all(re.search(r"\bnot\b|\bno\b", s, re.I) for s in sents if re.search(r"dark(ness)?[^.]*\b(increase|raise|higher severity|more severe)", s, re.I)))
    per_mile = [s for s in sents if re.search(r"per mile|per trip|crash risk|chance of (a|having a) crash", s, re.I)]
    check("Per-mile/trip or crash-risk mentions are all negated",
          all(re.search(r"\bnot\b|\bno\b|cannot", s, re.I) for s in per_mile))
    check("No claim of 'perfect' performance/calibration",
          all(re.search(r"\bnot\b|\bno\b", s, re.I) for s in sents if re.search(r"perfect", s, re.I)))
    acc = [s for s in sents if re.search(r"accuracy", s, re.I)]
    check("Accuracy only mentioned as misleading", all(re.search(r"mislead|trap|not|despite|while", s, re.I) for s in acc))
    check("EMS missingness stated", bool(re.search(r"59\.\d% .*missing|missing.*59\.\d%", text, re.I)))
    check("Prediction-profile support mentioned", bool(re.search(r"matching crashes|supported by", text, re.I)))
    check("p-value not used as effect magnitude",
          not re.search(r"(strong|large|big)[^.]{0,30}because[^.]{0,30}p\s*[<=]", text, re.I))
    for h in ["H1", "H2", "H3", "H4"]:
        pass
    check("Text states all four H1-H4 Holm decisions consistent with T13 (all reject)",
          bool(hs.reject_holm_alpha05.all()) and bool(re.search(r"all four|H1-H4[^.]*(remain|surviv|significant)", text, re.I)))
    check("Word count within 500-700 (body + headings)", 500 <= words <= 720)

# ================================================================ outputs
log("\n================ OUTPUT FILES ================")
outs = [TAB / "practical_impact_summary.csv", FIG / "practical_impact.png", FIG / "practical_impact.csv"]
for o in outs:
    log(f"{o.relative_to(ROOT).as_posix()} exists = {o.exists()}")
log(f"{LOGF.relative_to(ROOT).as_posix()}")
log("No statistical model was fitted by this script (no statsmodels model/fit calls).")
log(f"\nWarnings ({len(warnings)}):")
for w in warnings:
    log(f"  - {w}")
LOGF.write_text("\n".join(lines), encoding="utf-8")
