"""
12_ems_sensitivity.py  -  Task T16: EMS response-time sensitivity analysis for H5.

Run from the project root (needs 09_logistic_model.py run first):
    python src/12_ems_sensitivity.py

Input : outputs/model/model_data.csv          (the model rows, from T8/T11)
        outputs/model/final_model_formula.txt (final model formula, M3)
        data/processed/fars_clean.csv         (only EMS_RESP_MIN is taken, merged on ST_CASE)
Output: outputs/model/ems_sensitivity.csv
        outputs/logs/ems_sensitivity_log.txt
        outputs/figures/ems_sensitivity_or.png + .csv  (rural OR in models a, b, c)
        report/sections/T16.md is written by hand from these files.

Models (all logistic, cluster-robust SE by STATE):
  (a) final model on all model rows
  (b) same model on the rows with EMS_RESP_MIN not missing
  (c) model (b) + np.log1p(EMS_RESP_MIN)
This is a sensitivity analysis, not the main model: EMS time is missing for ~59% of
crashes (more often in urban crashes), and EMS response may be a mediator between
rurality and deaths. Seed 501 (no randomness is used).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 501
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "fars_clean.csv"
MODEL_DATA = ROOT / "outputs" / "model" / "model_data.csv"
FORMULA_FILE = ROOT / "outputs" / "model" / "final_model_formula.txt"
OUT_CSV = ROOT / "outputs" / "model" / "ems_sensitivity.csv"
OUT_LOG = ROOT / "outputs" / "logs" / "ems_sensitivity_log.txt"
FIG_PNG = ROOT / "outputs" / "figures" / "ems_sensitivity_or.png"
FIG_CSV = ROOT / "outputs" / "figures" / "ems_sensitivity_or.csv"
FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
OUT_LOG.parent.mkdir(parents=True, exist_ok=True)

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ------------------------------------------------------------------ load and merge
formula = FORMULA_FILE.read_text().strip()
log(f"Final model formula: {formula}")

md = pd.read_csv(MODEL_DATA)
for c in ["MULTI_FATAL", "RURAL", "NIGHT", "WEEKEND", "NONOCC_INV"]:
    md[c] = md[c].astype(int)
md["VEH_GRP"] = md.VEH_GRP.astype(str)
md["OCC_GRP"] = md.OCC_GRP.astype(str)

ems = pd.read_csv(CLEAN, usecols=["ST_CASE", "EMS_RESP_MIN"], low_memory=False)
assert ems.ST_CASE.is_unique and md.ST_CASE.is_unique
n_before = len(md)
md = md.merge(ems, on="ST_CASE", how="left", validate="one_to_one")
assert len(md) == n_before, "merge changed the row count"
assert md.STATE.notna().all()

n_all = len(md)
sub = md[md.EMS_RESP_MIN.notna()].copy()
log(f"\nModel rows (a): {n_all}   rows with EMS_RESP_MIN (b, c): {len(sub)} "
    f"({len(sub) / n_all:.1%}); missing {n_all - len(sub)} ({1 - len(sub) / n_all:.1%})")
log(f"EMS_RESP_MIN in used rows: min {sub.EMS_RESP_MIN.min():.0f}, "
    f"median {sub.EMS_RESP_MIN.median():.0f}, max {sub.EMS_RESP_MIN.max():.0f}")
log("Rural share: all model rows {:.1%}, rows with EMS {:.1%}".format(
    md.RURAL.mean(), sub.RURAL.mean()))
log("MULTI_FATAL rate: all model rows {:.2%}, rows with EMS {:.2%}".format(
    md.MULTI_FATAL.mean(), sub.MULTI_FATAL.mean()))


def fit_cluster(f, data):
    return smf.logit(f, data=data).fit(
        disp=False, maxiter=300,
        cov_type="cluster", cov_kwds={"groups": data["STATE"].to_numpy()})


def rural_row(name, desc, res, data):
    ci = res.conf_int()
    return {
        "model": name, "description": desc, "n": int(res.nobs),
        "events": int(data.MULTI_FATAL.sum()), "n_clusters": data.STATE.nunique(),
        "rural_OR": np.exp(res.params["RURAL"]),
        "rural_OR_ci_low": np.exp(ci.loc["RURAL", 0]),
        "rural_OR_ci_high": np.exp(ci.loc["RURAL", 1]),
        "rural_p": res.pvalues["RURAL"],
        "converged": bool(res.mle_retvals["converged"]),
    }


# ------------------------------------------------------------------ (a), (b), (c)
res_a = fit_cluster(formula, md)
res_b = fit_cluster(formula, sub)
f_c = formula + " + np.log1p(EMS_RESP_MIN)"
res_c = fit_cluster(f_c, sub)
assert int(res_a.nobs) == n_all and int(res_b.nobs) == len(sub) == int(res_c.nobs)

rows = [
    rural_row("a", "final model, all model rows", res_a, md),
    rural_row("b", "final model, rows with EMS_RESP_MIN", res_b, sub),
    rural_row("c", "model (b) + log1p(EMS_RESP_MIN)", res_c, sub),
]

# EMS terms, model (c) only
term = "np.log1p(EMS_RESP_MIN)"
b = res_c.params[term]
ci_c = res_c.conf_int().loc[term]
delta = np.log1p(10) - np.log1p(5)          # change in log1p(EMS) from 5 to 10 minutes
rows[2].update({
    "log_ems_OR_per_unit": np.exp(b),
    "log_ems_OR_ci_low": np.exp(ci_c[0]),
    "log_ems_OR_ci_high": np.exp(ci_c[1]),
    "log_ems_p": res_c.pvalues[term],
    "OR_10_vs_5_min": np.exp(b * delta),
    "OR_10_vs_5_min_ci_low": np.exp(ci_c[0] * delta),
    "OR_10_vs_5_min_ci_high": np.exp(ci_c[1] * delta),
})

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)

# ------------------------------------------------------------------ report
log("\n--- Rural OR (cluster-robust 95% CI) ---")
for r in rows:
    log(f"({r['model']}) {r['description']:<38} n = {r['n']:>6}  events = {r['events']:>5}  "
        f"OR = {r['rural_OR']:.3f} [{r['rural_OR_ci_low']:.3f}, {r['rural_OR_ci_high']:.3f}]  "
        f"p = {r['rural_p']:.2e}  converged = {r['converged']}")
rc = rows[2]
log(f"\n(c) log1p(EMS_RESP_MIN): OR per 1-unit log = {rc['log_ems_OR_per_unit']:.3f} "
    f"[{rc['log_ems_OR_ci_low']:.3f}, {rc['log_ems_OR_ci_high']:.3f}], p = {rc['log_ems_p']:.3g}")
log(f"(c) implied OR for 10 vs 5 min (log1p change {delta:.4f}) = {rc['OR_10_vs_5_min']:.3f} "
    f"[{rc['OR_10_vs_5_min_ci_low']:.3f}, {rc['OR_10_vs_5_min_ci_high']:.3f}]")
log(f"\nSample change (a -> b): rural OR {rows[0]['rural_OR']:.3f} -> {rows[1]['rural_OR']:.3f}")
log(f"EMS adjustment (b -> c): rural OR {rows[1]['rural_OR']:.3f} -> {rows[2]['rural_OR']:.3f}")
log(f"\nSaved {OUT_CSV.relative_to(ROOT)}")

# ------------------------------------------------------------------ figure
plot = out[["model", "description", "n", "events", "rural_OR",
            "rural_OR_ci_low", "rural_OR_ci_high"]].copy()
plot.to_csv(FIG_CSV, index=False)

labels = [f"(a) All model crashes\nn = {rows[0]['n']:,}",
          f"(b) Crashes with a recorded\nEMS time, n = {rows[1]['n']:,}",
          f"(c) Same crashes, plus\nlog EMS time, n = {rows[2]['n']:,}"]
markers = ["o", "s", "D"]
ypos = [2, 1, 0]
fig, ax = plt.subplots(figsize=(9, 4.8))
for y, lab, mk, (_, r) in zip(ypos, labels, markers, plot.iterrows()):
    ax.errorbar(r.rural_OR, y,
                xerr=[[r.rural_OR - r.rural_OR_ci_low], [r.rural_OR_ci_high - r.rural_OR]],
                fmt=mk, color="black", markersize=9, capsize=5, linewidth=2)
    ax.text(r.rural_OR_ci_high + 0.03, y,
            f"{r.rural_OR:.2f}  [{r.rural_OR_ci_low:.2f}, {r.rural_OR_ci_high:.2f}]",
            va="center", fontsize=12)
ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.2)
ax.text(1.02, 2.55, "No difference (OR = 1)", ha="left", fontsize=11, color="dimgray")
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=12)
ax.set_xlim(0.9, 2.0)
ax.set_ylim(-0.5, 2.8)
ax.set_xlabel("Odds ratio for 2+ deaths, rural vs urban (95% CI)", fontsize=12)
ax.tick_params(axis="x", labelsize=12)
ax.set_title("The rural odds ratio stayed at about 1.4 whether or not\n"
             "EMS response time was in the model", fontsize=13)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.text(0.99, 0.01, "Cluster-robust CIs by state; FARS 2024", ha="right", fontsize=10,
         color="dimgray")
fig.tight_layout()
fig.savefig(FIG_PNG, dpi=300)
plt.close(fig)
log(f"Saved {FIG_PNG.relative_to(ROOT)} and {FIG_CSV.relative_to(ROOT)}")

OUT_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
