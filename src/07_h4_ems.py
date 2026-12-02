"""
07_h4_ems.py  -  Task T7 (H4: rural vs urban EMS response time)

Run from the project root:
    python src/07_h4_ems.py

H0: EMS response time is equal for Rural and Urban crashes
Ha: Rural EMS response time is longer (one-sided)

Input : data/processed/fars_clean.csv
        outputs/logs/cleaning_summary.txt (T1 counts, used only as a validation check)
Output: outputs/tables/h4_missingness.csv, h4_descriptives.csv, h4_result.csv
        outputs/figures/h4_ems_by_area.png (+ .csv)
        outputs/logs/h4_ems_log.txt
Seed 501 (bootstrap).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 501
ALPHA = 0.05
N_BOOT = 2000
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "fars_clean.csv"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
LOGF = ROOT / "outputs" / "logs" / "h4_ems_log.txt"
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

# ------------------------------------------------------------- load + validate
df = pd.read_csv(DATA)
for c in ["ST_CASE", "AREA", "MULTI_FATAL", "EMS_RESP_MIN", "EMS_MISSING"]:
    if c not in df.columns:
        fail(f"column {c} missing from fars_clean.csv")
if df["ST_CASE"].duplicated().any():
    fail("ST_CASE not unique")
if not set(df["AREA"].dropna().unique()) <= {"Rural", "Urban"}:
    fail("AREA has values other than Rural/Urban")
if not (df["EMS_MISSING"] == df["EMS_RESP_MIN"].isna().astype(int)).all():
    fail("EMS_MISSING inconsistent with EMS_RESP_MIN")
if not df["EMS_RESP_MIN"].dropna().between(0, 180).all():
    fail("EMS_RESP_MIN outside 0-180")

a = df[df["AREA"].notna()].copy()
log(f"Rows total {len(df):,}; AREA non-missing {len(a):,}")
if len(a) != 35969:
    fail(f"expected 35,969 rows with AREA, got {len(a)}")

# ------------------------------------------------------------ 1. missingness
rows = []
for g in ["Rural", "Urban"]:
    s = a[a["AREA"] == g]
    miss = int(s["EMS_MISSING"].sum())
    rows.append(dict(section="missing_by_area", group=g, n=len(s), valid_n=len(s) - miss,
                     missing_n=miss, pct_missing=100 * miss / len(s)))
tot_miss = int(a["EMS_MISSING"].sum())
rows.append(dict(section="missing_by_area", group="All (AREA known)", n=len(a),
                 valid_n=len(a) - tot_miss, missing_n=tot_miss, pct_missing=100 * tot_miss / len(a)))

ct = pd.crosstab(a["EMS_MISSING"], a["AREA"])
chi2, p_chi, dof, exp = stats.chi2_contingency(ct, correction=False)
cramers_v = float(np.sqrt(chi2 / (len(a) * (min(ct.shape) - 1))))
rows.append(dict(section="chi_square_EMS_MISSING_x_AREA", group="Pearson chi-square, no continuity correction",
                 n=len(a), statistic=chi2, df=dof, p_value=p_chi, effect=cramers_v,
                 effect_name="Cramer's V", min_expected=float(exp.min())))

for lab, v in [("EMS present", 0), ("EMS missing", 1)]:
    s = a[a["EMS_MISSING"] == v]
    k = int(s["MULTI_FATAL"].sum())
    lo, hi = wilson(k, len(s))
    rows.append(dict(section="multi_fatal_rate_by_EMS_status", group=lab, n=len(s),
                     multi_fatal_n=k, rate_pct=100 * k / len(s),
                     ci_low_pct=100 * lo, ci_high_pct=100 * hi))
miss_tab = pd.DataFrame(rows)
miss_tab.to_csv(TAB / "h4_missingness.csv", index=False)
log("\n-- Missingness --")
log(miss_tab.to_string(index=False))

# ----------------------------------------------------------- 2. descriptives
v = a[a["EMS_RESP_MIN"].notna()]
rur = v.loc[v["AREA"] == "Rural", "EMS_RESP_MIN"].to_numpy(float)
urb = v.loc[v["AREA"] == "Urban", "EMS_RESP_MIN"].to_numpy(float)
log(f"\nTest rows: Rural {len(rur):,}, Urban {len(urb):,}, total {len(v):,}")
if (len(rur), len(urb)) != (6515, 8104):
    fail(f"expected 6,515 rural + 8,104 urban EMS times, got {len(rur)} + {len(urb)}")

desc = []
for g, x in [("Rural", rur), ("Urban", urb)]:
    desc.append(dict(AREA=g, n=len(x), mean=x.mean(), sd=x.std(ddof=1), median=np.median(x),
                     q1=np.percentile(x, 25), q3=np.percentile(x, 75), skewness=stats.skew(x),
                     min=x.min(), max=x.max(), pct_over_60=100 * np.mean(x > 60)))
desc = pd.DataFrame(desc)
desc.to_csv(TAB / "h4_descriptives.csv", index=False)
log("\n-- Descriptives --")
log(desc.round(3).to_string(index=False))

# ------------------------------------------------------------------- 3. tests
n1, n2 = len(rur), len(urb)
res = []

def welch(x, y):
    """One-sided (x > y) Welch t-test with two-sided 95% CI for mean(x) - mean(y)."""
    t = stats.ttest_ind(x, y, equal_var=False, alternative="greater")
    v1, v2 = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(v1 + v2)
    df_w = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (len(y) - 1))
    d = x.mean() - y.mean()
    h = stats.t.ppf(1 - ALPHA / 2, df_w) * se
    return t.statistic, df_w, t.pvalue, d, d - h, d + h

def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"

# Mann-Whitney (supporting)
mw = stats.mannwhitneyu(rur, urb, alternative="greater", method="asymptotic")
U = float(mw.statistic)
rbc = 2 * U / (n1 * n2) - 1  # rank-biserial; = P(R>U) - P(R<U)
cles = U / (n1 * n2)         # P(rural > urban) + 0.5 P(tie)
res.append(dict(hypothesis="H4",
    test="Mann-Whitney U, one-sided Rural > Urban (supporting: robust to right skew; p underflows below 1e-300)",
    n=n1 + n2, statistic=U, df=np.nan, p_one_sided=float(mw.pvalue), effect_name="rank-biserial r (Rural vs Urban)",
    effect=rbc, ci_low=np.nan, ci_high=np.nan, decision_alpha05=decide(mw.pvalue)))
res.append(dict(hypothesis="H4", test="Effect size: common-language P(Rural time > Urban time), ties half",
    n=n1 + n2, effect_name="P(Rural > Urban)", effect=cles, decision_alpha05="n/a"))

# Welch t (primary, frozen in README/T2 spec; enters Holm in T13)
t, dfw, pw, d, lo, hi = welch(rur, urb)
res.append(dict(hypothesis="H4", test="Welch two-sample t-test, one-sided Rural > Urban (primary; mean in minutes)",
    n=n1 + n2, statistic=t, df=dfw, p_one_sided=pw,
    effect_name="mean difference Rural - Urban (min; Welch CI)",
    effect=d, ci_low=lo, ci_high=hi, decision_alpha05=decide(pw)))

# Bootstrap median difference
rng = np.random.default_rng(SEED)
bi = rng.integers(0, n1, size=(N_BOOT, n1))
bj = rng.integers(0, n2, size=(N_BOOT, n2))
boot = np.median(rur[bi], axis=1) - np.median(urb[bj], axis=1)
md = float(np.median(rur) - np.median(urb))
blo, bhi = np.percentile(boot, [2.5, 97.5])
res.append(dict(hypothesis="H4",
    test=f"Bootstrap percentile CI, {N_BOOT} resamples within area, seed {SEED} (medians are whole minutes, so CI is degenerate)" if blo == bhi else f"Bootstrap percentile CI, {N_BOOT} resamples within area, seed {SEED}",
    n=n1 + n2, effect_name="median difference Rural - Urban (min)",
    effect=md, ci_low=float(blo), ci_high=float(bhi),
    decision_alpha05="CI excludes 0" if blo > 0 else "CI includes 0"))

# Sensitivity: Welch on log(x + 1)
lt, ldf, lp, ld, llo, lhi = welch(np.log(rur + 1), np.log(urb + 1))
res.append(dict(hypothesis="H4", test="Sensitivity: Welch t-test on log(EMS_RESP_MIN + 1), one-sided Rural > Urban",
    n=n1 + n2, statistic=lt, df=ldf, p_one_sided=lp,
    effect_name="difference in mean log(min + 1) Rural - Urban", effect=ld,
    ci_low=llo, ci_high=lhi, decision_alpha05=decide(lp)))
res.append(dict(hypothesis="H4", test="Sensitivity: back-transformed ratio of geometric means of (min + 1)",
    n=n1 + n2, effect_name="ratio Rural / Urban", effect=float(np.exp(ld)),
    ci_low=float(np.exp(llo)), ci_high=float(np.exp(lhi)), decision_alpha05="n/a"))

cols = ["hypothesis", "test", "n", "statistic", "df", "p_value", "p_one_sided", "effect_name",
        "effect", "ci_low", "ci_high", "decision_alpha05"]
result = pd.DataFrame(res).reindex(columns=cols)
result = pd.concat([result[result["test"].str.contains("(primary;", regex=False)],
                    result[~result["test"].str.contains("(primary;", regex=False)]], ignore_index=True)
result.to_csv(TAB / "h4_result.csv", index=False)
log("\n-- Tests (h4_result.csv) --")
log(result.drop(columns=["hypothesis"]).to_string(index=False))

# direction check
if not (np.mean(rur) > np.mean(urb) and np.median(rur) > np.median(urb)):
    log("WARNING: observed direction does not match Ha")

# ------------------------------------------------------------------ 4. figure
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                     "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11})
grid = np.arange(0, 61)
fd = {"minutes": grid}
for g, x in [("Rural", rur), ("Urban", urb)]:
    fd[f"ecdf_{g.lower()}"] = [np.mean(x <= m) for m in grid]
fd = pd.DataFrame(fd)
fd["median_rural"] = np.median(rur)
fd["median_urban"] = np.median(urb)
fd.to_csv(FIG / "h4_ems_by_area.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.step(grid, fd["ecdf_rural"], where="post", color="black", lw=2,
        label=f"Rural (n = {n1:,}; median {np.median(rur):.0f} min)")
ax.step(grid, fd["ecdf_urban"], where="post", color="0.55", lw=2, ls="--",
        label=f"Urban (n = {n2:,}; median {np.median(urb):.0f} min)")
ax.axvline(np.median(rur), color="black", lw=1, ls=":")
ax.axvline(np.median(urb), color="0.55", lw=1, ls=":")
ax.axhline(0.5, color="0.8", lw=0.8, zorder=0)
ax.set_xlim(0, 60); ax.set_ylim(0, 1.0)
ax.set_xlabel("EMS response time, notification to arrival (minutes)")
ax.set_ylabel("Cumulative share of crashes (0-1)")
ax.legend(loc="lower right", frameon=False)
ax.set_title(f"Rural fatal crashes had longer EMS response times than\n"
             f"urban ones (median {np.median(rur):.0f} vs {np.median(urb):.0f} min), "
             f"among the {100 * len(v) / len(a):.0f}% of\n"
             f"crashes with a recorded time",
             loc="left")
fig.tight_layout()
fig.savefig(FIG / "h4_ems_by_area.png", dpi=300)
plt.close(fig)

log(f"\nSaved tables, figure and log. Seed {SEED}.")
LOGF.write_text("\n".join(lines), encoding="utf-8")
