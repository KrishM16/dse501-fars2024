"""
04_h1_rural.py  -  Task T5 (H1: rural vs urban multiple-fatality crashes)

Run from the project root:
    python src/04_h1_rural.py

Spec: report/analysis_spec.md, section H1.
H0: P(MULTI_FATAL=1 | Rural) =  P(MULTI_FATAL=1 | Urban)
Ha: P(MULTI_FATAL=1 | Rural) >  P(MULTI_FATAL=1 | Urban)   (one-sided)

Input : data/processed/fars_clean.csv
        outputs/logs/cleaning_summary.txt   (T1 values, used only as a validation check)
Output: outputs/tables/h1_rural_urban_table.csv
        outputs/tables/h1_by_vehicles_occupants.csv
        outputs/tables/h1_result.csv
        outputs/figures/h1_rural_urban_ci.png  (+ .csv with the data behind it)
        outputs/logs/h1_rural_log.txt
No random operations are used; seed 501 is set for consistency with the project rule.
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (proportion_confint, proportions_ztest,
                                          confint_proportions_2indep)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(501)
ALPHA = 0.05

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "fars_clean.csv"
T1_LOG = ROOT / "outputs" / "logs" / "cleaning_summary.txt"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
LOGF = ROOT / "outputs" / "logs" / "h1_rural_log.txt"
for d in (TAB, FIG, LOGF.parent):
    d.mkdir(parents=True, exist_ok=True)

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

def fail(msg):
    log(f"STOP: {msg}")
    LOGF.write_text("\n".join(lines), encoding="utf-8")
    sys.exit(1)

def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=ALPHA, method="wilson")
    return float(lo), float(hi)

# ---------------------------------------------------------------- 1. validation
REQUIRED = ["ST_CASE", "STATE", "MULTI_FATAL", "AREA", "RURAL", "VEH_GRP", "OCC_GRP"]
df = pd.read_csv(DATA, low_memory=False, usecols=lambda c: c in REQUIRED,
                 dtype={"VEH_GRP": str, "OCC_GRP": str})
missing_cols = [c for c in REQUIRED if c not in df.columns]
if missing_cols:
    fail(f"required columns missing: {missing_cols}")
log(f"Input: {DATA.relative_to(ROOT)}  rows = {len(df)}")

if not df.ST_CASE.is_unique:
    fail("ST_CASE is not unique")
log("Check: ST_CASE unique ............................ PASS")

if not set(df.MULTI_FATAL.dropna().unique()) <= {0, 1} or df.MULTI_FATAL.isna().any():
    fail("MULTI_FATAL contains values other than 0/1 or missing values")
log("Check: MULTI_FATAL only 0/1, no missing ........... PASS")

n_total = len(df)
n_excl = int(df.AREA.isna().sum())
d = df[df.AREA.notna()].copy()
n = len(d)
if set(d.AREA.unique()) != {"Rural", "Urban"}:
    fail(f"AREA has unexpected values after dropping missing: {sorted(d.AREA.unique())}")
log("Check: AREA only Rural/Urban after exclusion ...... PASS")
if not ((d.AREA == "Rural") == (d.RURAL == 1)).all():
    fail("AREA and RURAL disagree")
log("Check: AREA consistent with RURAL ................. PASS")
log(f"Rows total = {n_total}, excluded (AREA missing; RUR_URB 6/8/9) = {n_excl}, final n = {n}")

# ---------------------------------------------------------------- 2. 2x2 table
g = d.groupby("AREA").MULTI_FATAL.agg(n="size", events="sum")
k_r, n_r = int(g.loc["Rural", "events"]), int(g.loc["Rural", "n"])
k_u, n_u = int(g.loc["Urban", "events"]), int(g.loc["Urban", "n"])
p_r, p_u = k_r / n_r, k_u / n_u

obs = np.array([[k_r, n_r - k_r], [k_u, n_u - k_u]])
chi2, p_chi2, dof, expected = stats.chi2_contingency(obs, correction=False)

rows = []
for i, (area, k, nn) in enumerate([("Rural", k_r, n_r), ("Urban", k_u, n_u)]):
    lo, hi = wilson(k, nn)
    rows.append({"area": area, "n": nn, "multi_fatal_events": k, "single_fatal": nn - k,
                 "multi_fatal_pct": 100 * k / nn, "wilson_ci_low_pct": 100 * lo,
                 "wilson_ci_high_pct": 100 * hi,
                 "expected_multi_fatal": expected[i, 0], "expected_single_fatal": expected[i, 1]})
tab = pd.DataFrame(rows)
tab.to_csv(TAB / "h1_rural_urban_table.csv", index=False)
log("\n--- AREA x MULTI_FATAL ---")
log(tab.round(4).to_string(index=False))

# Validation against T1 log (parsed, not hard-coded)
t1 = T1_LOG.read_text(encoding="utf-8")
sec = t1.split("--- MULTI_FATAL rate by AREA ---")[-1]
t1_vals = {m[0]: (int(m[1]), int(m[2]), float(m[3]))
           for m in re.findall(r"^(Rural|Urban)\s+(\d+)\s+(\d+)\s+([\d.]+)", sec, flags=re.M)}
m_excl = re.search(r"AREA.*?missing n = (\d+)", t1, flags=re.S)
log("\n--- Validation against outputs/logs/cleaning_summary.txt (T1) ---")
ok = True
for area, k, nn in [("Rural", k_r, n_r), ("Urban", k_u, n_u)]:
    tn, tk, tr = t1_vals[area]
    match = (tn == nn) and (tk == k) and (round(k / nn, 4) == tr)
    ok &= match
    log(f"{area}: T1 n={tn} events={tk} rate={tr:.4f} | T5 n={nn} events={k} "
        f"rate={k/nn:.4f} -> {'MATCH' if match else 'MISMATCH'}")
excl_match = m_excl is not None and int(m_excl.group(1)) == n_excl
log(f"Excluded rows: T1 {m_excl.group(1) if m_excl else 'n/a'} | T5 {n_excl} -> "
    f"{'MATCH' if excl_match else 'MISMATCH'}")
if not (ok and excl_match):
    fail("computed values differ from T1 cleaning_summary.txt - investigate before reporting")

# ---------------------------------------------------------------- 3. effect sizes
rd = p_r - p_u
rd_lo, rd_hi = confint_proportions_2indep(k_r, n_r, k_u, n_u, method="newcomb",
                                          compare="diff", alpha=ALPHA)
rr = p_r / p_u
rr_lo, rr_hi = confint_proportions_2indep(k_r, n_r, k_u, n_u, method="log",
                                          compare="ratio", alpha=ALPHA)
odds_r, odds_u = p_r / (1 - p_r), p_u / (1 - p_u)
orr = odds_r / odds_u
or_lo, or_hi = confint_proportions_2indep(k_r, n_r, k_u, n_u, method="logit",
                                          compare="odds-ratio", alpha=ALPHA)
cramers_v = float(np.sqrt(chi2 / n))   # 2x2: V = |phi|

# ---------------------------------------------------------------- 4. tests
z, p_z_one = proportions_ztest([k_r, k_u], [n_r, n_u], alternative="larger")  # pooled SE
p_z_two = 2 * stats.norm.sf(abs(z))
min_expected = float(expected.min())
exp_ok = bool((expected > 5).all())
z2_check = abs(z ** 2 - chi2) < 1e-6 * max(1.0, chi2)
direction_ok = p_r > p_u

log("\n--- Tests ---")
log(f"Pearson chi-square (no continuity correction): chi2 = {chi2:.4f}, df = {dof}, "
    f"p (two-sided) = {p_chi2:.3e}")
log(f"Expected counts: {np.round(expected, 2).tolist()}  min = {min_expected:.2f}  "
    f"all > 5: {'PASS' if exp_ok else 'FAIL'}")
log(f"Two-proportion z (pooled), Ha Rural > Urban: z = {z:.4f}, p one-sided = {p_z_one:.3e}")
log(f"Check z^2 == chi2: {z**2:.4f} vs {chi2:.4f} -> {'PASS' if z2_check else 'FAIL'}")
log(f"Check observed direction matches Ha (Rural > Urban): {'PASS' if direction_ok else 'FAIL'}")
log("\n--- Effect sizes ---")
log(f"Risk difference = {rd:.5f}  Newcombe 95% CI [{rd_lo:.5f}, {rd_hi:.5f}]")
log(f"Risk ratio      = {rr:.4f}  log 95% CI      [{rr_lo:.4f}, {rr_hi:.4f}]")
log(f"Odds ratio      = {orr:.4f}  Woolf 95% CI    [{or_lo:.4f}, {or_hi:.4f}]")
log(f"Cramer's V      = {cramers_v:.4f}")
if not exp_ok:
    fail("an expected cell count is <= 5; chi-square/z approximation not supported")

def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"

res = pd.DataFrame([
    {"hypothesis": "H1", "test": "Two-proportion z-test, pooled SE, one-sided Rural > Urban (primary)",
     "n": n, "statistic": z, "df": np.nan, "p_value": p_z_two, "p_one_sided": p_z_one,
     "effect_name": "risk difference Rural - Urban (Newcombe CI)", "effect": rd,
     "ci_low": rd_lo, "ci_high": rd_hi, "decision_alpha05": decide(p_z_one)},
    {"hypothesis": "H1", "test": "Pearson chi-square, no continuity correction (companion)",
     "n": n, "statistic": chi2, "df": dof, "p_value": p_chi2, "p_one_sided": np.nan,
     "effect_name": "Cramer's V", "effect": cramers_v, "ci_low": np.nan, "ci_high": np.nan,
     "decision_alpha05": decide(p_chi2)},
    {"hypothesis": "H1", "test": "Effect size: risk ratio Rural / Urban (log CI)",
     "n": n, "statistic": np.nan, "df": np.nan, "p_value": np.nan, "p_one_sided": np.nan,
     "effect_name": "risk ratio Rural / Urban", "effect": rr, "ci_low": rr_lo, "ci_high": rr_hi,
     "decision_alpha05": "n/a"},
    {"hypothesis": "H1", "test": "Effect size: odds ratio Rural / Urban (Woolf logit CI)",
     "n": n, "statistic": np.nan, "df": np.nan, "p_value": np.nan, "p_one_sided": np.nan,
     "effect_name": "odds ratio Rural / Urban", "effect": orr, "ci_low": or_lo, "ci_high": or_hi,
     "decision_alpha05": "n/a"},
])
res.to_csv(TAB / "h1_result.csv", index=False)

# ---------------------------------------------------------------- 5. descriptive strata
strat = []
for var in ["VEH_GRP", "OCC_GRP"]:
    for lvl in sorted(d[var].dropna().unique()):
        for area in ["Rural", "Urban"]:
            s = d[(d[var] == lvl) & (d.AREA == area)]
            nn, k = len(s), int(s.MULTI_FATAL.sum())
            lo, hi = wilson(k, nn) if nn > 0 else (np.nan, np.nan)
            strat.append({"stratum_var": var, "stratum": lvl, "area": area, "n": nn,
                          "multi_fatal_events": k,
                          "multi_fatal_pct": 100 * k / nn if nn else np.nan,
                          "wilson_ci_low_pct": 100 * lo, "wilson_ci_high_pct": 100 * hi})
strat = pd.DataFrame(strat)
strat.to_csv(TAB / "h1_by_vehicles_occupants.csv", index=False)
log("\n--- Descriptive: Rural vs Urban within VEH_GRP and OCC_GRP (not adjusted) ---")
log(strat.round(3).to_string(index=False))
log(f"Strata with fewer than 10 events: "
    f"{strat[strat.multi_fatal_events < 10][['stratum_var','stratum','area']].values.tolist()}")

# ---------------------------------------------------------------- 7. figure
fig_df = tab[["area", "n", "multi_fatal_events", "multi_fatal_pct",
              "wilson_ci_low_pct", "wilson_ci_high_pct"]].copy()
if direction_ok and rd_lo > 0:
    title = (f"Rural fatal crashes killed 2 or more people more often\n"
             f"than urban fatal crashes ({fig_df.multi_fatal_pct[0]:.1f}% vs "
             f"{fig_df.multi_fatal_pct[1]:.1f}%)")
elif direction_ok:
    title = ("Rural fatal crashes had a slightly higher multi-fatality share than urban,\n"
             "but the 95% CI for the difference includes zero")
else:
    title = "Rural fatal crashes were not more often multi-fatality crashes than urban"
fig_df["figure_title"] = title.replace("\n", " ")
fig_df.to_csv(FIG / "h1_rural_urban_ci.csv", index=False)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 11})
fig, ax = plt.subplots(figsize=(7, 5.2))
x = np.arange(len(fig_df))
yerr = np.vstack([fig_df.multi_fatal_pct - fig_df.wilson_ci_low_pct,
                  fig_df.wilson_ci_high_pct - fig_df.multi_fatal_pct])
ax.bar(x, fig_df.multi_fatal_pct, width=0.55, color=["0.35", "0.75"], edgecolor="black",
       yerr=yerr, capsize=8, error_kw={"elinewidth": 1.5, "ecolor": "black"})
for xi, row in zip(x, fig_df.itertuples()):
    ax.text(xi, row.wilson_ci_high_pct + 0.25, f"{row.multi_fatal_pct:.1f}%",
            ha="center", va="bottom", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels([f"{r.area}\n(n = {r.n:,} fatal crashes)" for r in fig_df.itertuples()])
ax.set_ylabel("Fatal crashes with 2+ deaths (%)")
ax.set_ylim(0, max(fig_df.wilson_ci_high_pct) * 1.25)
ax.set_title(title)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Error bars: Wilson 95% CI. Source: FARS 2024, fatal crashes only.",
         fontsize=11, color="0.25")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIG / "h1_rural_urban_ci.png", dpi=300)
plt.close(fig)
log(f"\nFigure title: {title.replace(chr(10), ' ')}")

# ---------------------------------------------------------------- save log
outs = [TAB / "h1_rural_urban_table.csv", TAB / "h1_by_vehicles_occupants.csv",
        TAB / "h1_result.csv", FIG / "h1_rural_urban_ci.png", FIG / "h1_rural_urban_ci.csv"]
log("\n--- Output files ---")
for o in outs:
    log(f"{o.relative_to(ROOT)}  exists = {o.exists()}")
log(f"{LOGF.relative_to(ROOT)}")
LOGF.write_text("\n".join(lines), encoding="utf-8")
