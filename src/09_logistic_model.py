"""
09_logistic_model.py  -  Task T8 (part 1: model dataset + baseline models M0, M1)
                         T11 will extend this file with M2-M4.

Run from the project root:
    python src/09_logistic_model.py

Input : data/processed/fars_clean.csv
Output: outputs/model/model_data.csv            (the ONLY rows every model uses)
        outputs/model/model_dataset_summary.txt (exclusion steps, final n, events)
        outputs/model/coef_M0_M1.csv            (coef, cluster-robust SE, OR, 95% CI, p)
        outputs/model/model_comparison.csv      (n, k, log-likelihood, AIC, BIC, McFadden R2)

Method: logistic regression (statsmodels logit), cluster-robust standard errors by STATE,
because crashes in the same state share laws, roads and EMS systems, so they are not
independent. Seed 501 (no randomness is used in this part).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

SEED = 501
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "fars_clean.csv"
MODEL_DIR = ROOT / "outputs" / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DATA = MODEL_DIR / "model_data.csv"
SUMMARY = MODEL_DIR / "model_dataset_summary.txt"
COEF = MODEL_DIR / "coef_M0_M1.csv"
COMPARISON = MODEL_DIR / "model_comparison.csv"

# Predictors that every model (M0-M4) must have complete. Order = order of exclusion steps.
REQUIRED = ["AREA", "LIGHT", "NIGHT", "WEEKEND", "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"]
# Extra columns carried along for later tasks (NOT used to drop rows):
#   ROAD for the optional M3b in T11, EMS_RESP_MIN is merged separately in T16.
EXTRA = ["ROAD"]

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- 1. model rows
df = pd.read_csv(CLEAN, low_memory=False)
log(f"Input: {CLEAN.relative_to(ROOT)}  rows = {len(df)}")
assert len(df) == 36297, "fars_clean.csv row count changed - rerun 01_clean.py"
assert df.ST_CASE.is_unique

log("\n--- Complete-case exclusion steps (in order) ---")
log(f"{'step':<28}{'rows removed':>14}{'rows left':>12}")
log(f"{'start':<28}{'':>14}{len(df):>12}")
steps = []
for col in REQUIRED:
    before = len(df)
    df = df[df[col].notna()]
    removed = before - len(df)
    steps.append((col, removed, len(df)))
    log(f"{'drop missing ' + col:<28}{removed:>14}{len(df):>12}")

n = len(df)
events = int(df.MULTI_FATAL.sum())
log(f"\nFinal model n = {n}  (removed {36297 - n} of 36297 = {(36297 - n) / 36297:.2%})")
log(f"MULTI_FATAL = 1: {events} ({events / n:.2%})   MULTI_FATAL = 0: {n - events}")

# Types and reference levels
df["RURAL"] = df.RURAL.astype(int)
df["NIGHT"] = df.NIGHT.astype(int)
df["WEEKEND"] = df.WEEKEND.astype(int)
df["NONOCC_INV"] = df.NONOCC_INV.astype(int)
df["MULTI_FATAL"] = df.MULTI_FATAL.astype(int)
df["VEH_GRP"] = df.VEH_GRP.astype(str)
df["OCC_GRP"] = df.OCC_GRP.astype(str)
assert set(df.AREA) == {"Rural", "Urban"}
assert (df.RURAL == (df.AREA == "Rural").astype(int)).all(), "RURAL and AREA disagree"
assert df.STATE.notna().all(), "STATE needed for clustering"

log("\nReference levels: AREA Urban (RURAL = 0), LIGHT Daylight, VEH_GRP 1, "
    "OCC_GRP 0-1, COLL No MV collision")
log("\n--- Events per category level in the model rows (flag < 10) ---")
for col in ["RURAL", "LIGHT", "NIGHT", "WEEKEND", "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"]:
    t = df.groupby(col).MULTI_FATAL.agg(n="size", events="sum")
    for lvl, r in t.iterrows():
        flag = "  <-- fewer than 10 events" if r.events < 10 else ""
        log(f"{col:<11}{str(lvl):<18}n = {int(r.n):>6}  events = {int(r.events):>5}{flag}")

keep = ["ST_CASE", "STATE", "MULTI_FATAL", "RURAL", "AREA", "LIGHT", "NIGHT", "WEEKEND",
        "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"] + EXTRA
df[keep].to_csv(MODEL_DATA, index=False)
log(f"\nSaved {MODEL_DATA.relative_to(ROOT)}  ({n} rows, {len(keep)} columns). "
    "Every model M0-M4 uses exactly these rows.")
log(f"Clusters (states) in model rows: {df.STATE.nunique()}")


# ---------------------------------------------------------------- 2. fit M0, M1
FORMULAS = {
    "M0": "MULTI_FATAL ~ 1",
    "M1": "MULTI_FATAL ~ RURAL",
}

def fit(formula, data):
    return smf.logit(formula, data=data).fit(
        disp=False, maxiter=200,
        cov_type="cluster", cov_kwds={"groups": data["STATE"].to_numpy()})

coef_rows, comp_rows = [], []
fits = {}
log("\n--- Model fits (cluster-robust SE by STATE) ---")
for name, formula in FORMULAS.items():
    res = fit(formula, df)
    fits[name] = res
    converged = bool(res.mle_retvals["converged"])
    assert converged, f"{name} did not converge"
    ci = res.conf_int()
    for term in res.params.index:
        coef_rows.append({
            "model": name, "term": term,
            "coef": res.params[term], "se_cluster": res.bse[term],
            "z": res.tvalues[term], "p_value": res.pvalues[term],
            "OR": np.exp(res.params[term]),
            "OR_ci_low": np.exp(ci.loc[term, 0]), "OR_ci_high": np.exp(ci.loc[term, 1]),
        })
    k = len(res.params)
    mcfadden = 1 - res.llf / res.llnull
    mcfadden = 0.0 if abs(mcfadden) < 1e-8 else mcfadden   # M0: exactly 0 up to rounding
    comp_rows.append({
        "model": name, "formula": formula, "n": int(res.nobs), "events": events,
        "k_params": k, "log_likelihood": res.llf, "AIC": res.aic, "BIC": res.bic,
        "mcfadden_r2": mcfadden, "converged": converged,
        "n_clusters": df.STATE.nunique(), "cov_type": "cluster (STATE)",
    })
    log(f"{name}: {formula}   converged = {converged}   n = {int(res.nobs)}")
    log(f"    log-likelihood = {res.llf:.3f}  AIC = {res.aic:.2f}  BIC = {res.bic:.2f}  "
        f"McFadden R2 = {mcfadden:.4f}")

coef = pd.DataFrame(coef_rows)
coef.to_csv(COEF, index=False)
pd.DataFrame(comp_rows).to_csv(COMPARISON, index=False)

# ---------------------------------------------------------------- 3. key results
m0, m1 = fits["M0"], fits["M1"]
p_base = 1 / (1 + np.exp(-m0.params["Intercept"]))
r = coef[(coef.model == "M1") & (coef.term == "RURAL")].iloc[0]
log("\n--- Key results ---")
log(f"M0 baseline P(2+ deaths) = {p_base:.4f}  (equals the sample rate {events / n:.4f})")
log(f"M1 rural OR = {r.OR:.3f}  95% CI [{r.OR_ci_low:.3f}, {r.OR_ci_high:.3f}]  "
    f"p = {r.p_value:.3g}  (cluster-robust SE = {r.se_cluster:.4f})")

# Sanity check vs the plain 2x2 odds ratio on the same rows (must match exactly)
t = pd.crosstab(df.RURAL, df.MULTI_FATAL)
or_2x2 = (t.loc[1, 1] * t.loc[0, 0]) / (t.loc[1, 0] * t.loc[0, 1])
match = np.isclose(or_2x2, r.OR)
log(f"Check: M1 OR equals 2x2 odds ratio on the same rows ({or_2x2:.4f}) -> "
    f"{'PASS' if match else 'FAIL'}")
assert match
in_range = 1.55 <= r.OR <= 1.80
log(f"Check: M1 rural OR in plan's expected range (about 1.6-1.7) -> "
    f"{'PASS' if in_range else 'CHECK'}")

# Naive (non-clustered) SE for comparison, to show what clustering by STATE changes
naive = smf.logit(FORMULAS["M1"], data=df).fit(disp=False)
log("\n--- Naive vs cluster-robust SE (M1) ---")
for term in ["Intercept", "RURAL"]:
    se_n, se_c = naive.bse[term], m1.bse[term]
    log(f"{term:<10} naive SE = {se_n:.5f}  cluster SE = {se_c:.5f}  ratio = {se_c / se_n:.2f}")
log("Ratio > 1: states differ in their baseline rate, so ignoring clustering would "
    "overstate certainty. Ratio near 1 for RURAL: the rural-urban contrast is similar "
    "across states.")

log(f"\nSaved {COEF.relative_to(ROOT)}")
log(f"Saved {COMPARISON.relative_to(ROOT)}  (T11 appends M2-M4)")
SUMMARY.write_text("\n".join(lines) + "\n")
print(f"Saved {SUMMARY.relative_to(ROOT)}")
