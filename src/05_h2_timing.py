"""
05_h2_timing.py  -  Task T9 (H2: weekend nights)

Run from the project root:
    python src/05_h2_timing.py

Spec: report/analysis_spec.md, section H2.
H0: P(NIGHT=1 | WEEKEND=1) =  P(NIGHT=1 | WEEKEND=0)
Ha: P(NIGHT=1 | WEEKEND=1) >  P(NIGHT=1 | WEEKEND=0)   (one-sided)

Frozen definitions (README): NIGHT = HOUR_C 18-23 or 0-5; WEEKEND = Sat/Sun;
WEEKEND_NHTSA = Fri 18:00 - Mon 05:59 (sensitivity only).
The proposal's 42% vs 31% came from an exploratory definition and is NOT targeted here.

Input : data/processed/fars_clean.csv
        outputs/logs/cleaning_summary.txt   (T1 counts, validation only)
Output: outputs/tables/h2_result.csv, h2_tables.csv, h2_day_night_counts.csv
        outputs/figures/h2_hour_profile.png (+ .csv)
        outputs/figures/h2_severity_by_timegroup.png (+ .csv)
        outputs/logs/h2_timing_log.txt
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
LOGF = ROOT / "outputs" / "logs" / "h2_timing_log.txt"
for d_ in (TAB, FIG, LOGF.parent):
    d_.mkdir(parents=True, exist_ok=True)

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

def fail(msg):
    log(f"STOP: {msg}")
    LOGF.write_text("\n".join(lines), encoding="utf-8")
    sys.exit(1)

def check(name, ok):
    log(f"Check: {name:<55} {'PASS' if ok else 'FAIL'}")
    if not ok:
        fail(name)

def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=ALPHA, method="wilson")
    return float(lo), float(hi)

def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"

def t1_section_counts(text, header_start):
    """Return {level: count} and (valid, missing) for a cleaning_summary section."""
    block = text.split(f"--- {header_start}")[1].split("\n---")[0]
    cnt = {m[0]: int(m[1]) for m in re.findall(r"^(\S+)\s+(\d+)$", block, flags=re.M)}
    vm = re.search(r"valid n = (\d+), missing n = (\d+)", block)
    return cnt, (int(vm.group(1)), int(vm.group(2)))

# ================================================================ 1. validation
REQUIRED = ["ST_CASE", "DAY_WEEK", "DAY_WEEKNAME", "HOUR", "HOUR_C", "NIGHT",
            "WEEKEND", "WEEKEND_NHTSA", "MULTI_FATAL"]
raw = pd.read_csv(DATA, low_memory=False)
missing_cols = [c for c in REQUIRED if c not in raw.columns]
if missing_cols:
    fail(f"required columns missing: {missing_cols}")
df = raw[REQUIRED].copy()
del raw
n_total = len(df)
log(f"Input: {DATA.relative_to(ROOT)}  rows = {n_total}")
check("required columns exist", True)
check("ST_CASE unique", df.ST_CASE.is_unique)
check("WEEKEND only 0/1, no missing", df.WEEKEND.notna().all() and set(df.WEEKEND.unique()) <= {0, 1})
check("WEEKEND == DAY_WEEK in {1 (Sun), 7 (Sat)}",
      (df.WEEKEND == df.DAY_WEEK.isin([1, 7]).astype(int)).all())
check("MULTI_FATAL only 0/1, no missing",
      df.MULTI_FATAL.notna().all() and set(df.MULTI_FATAL.unique()) <= {0, 1})
hc = df.HOUR_C.dropna()
check("HOUR_C integer-valued in 0-23 when present", hc.between(0, 23).all() and (hc % 1 == 0).all())
check("HOUR_C missing exactly when HOUR not in 0-23",
      (df.HOUR_C.isna() == ~df.HOUR.between(0, 23)).all())
check("NIGHT missing exactly when HOUR_C missing", (df.NIGHT.isna() == df.HOUR_C.isna()).all())

n_excl = int(df.NIGHT.isna().sum())
d = df[df.NIGHT.notna()].copy()
d["NIGHT"] = d.NIGHT.astype(int)
d["HOUR_C"] = d.HOUR_C.astype(int)
n = len(d)
check("NIGHT only 0/1 after removing missing", set(d.NIGHT.unique()) <= {0, 1})
check("NIGHT == (HOUR_C 18-23 or 0-5) for every row",
      (d.NIGHT == ((d.HOUR_C >= 18) | (d.HOUR_C <= 5)).astype(int)).all())
check("WEEKEND_NHTSA non-missing and 0/1 on analysis rows",
      d.WEEKEND_NHTSA.notna().all() and set(d.WEEKEND_NHTSA.unique()) <= {0, 1})
d["WEEKEND_NHTSA"] = d.WEEKEND_NHTSA.astype(int)
nhtsa_rule = (((d.DAY_WEEK == 6) & (d.HOUR_C >= 18)) | d.DAY_WEEK.isin([7, 1]) |
              ((d.DAY_WEEK == 2) & (d.HOUR_C <= 5))).astype(int)
check("WEEKEND_NHTSA == Fri 18:00 - Mon 05:59 for every row", (d.WEEKEND_NHTSA == nhtsa_rule).all())
log(f"Rows total = {n_total}, excluded (HOUR 99 -> NIGHT missing) = {n_excl}, final n = {n}")

# validation against T1 counts (parsed from the log, not hard-coded)
t1 = T1_LOG.read_text(encoding="utf-8")
night_cnt, night_vm = t1_section_counts(t1, "NIGHT")
wk_cnt, _ = t1_section_counts(t1, "WEEKEND (Sat/Sun)")
nh_cnt, _ = t1_section_counts(t1, "WEEKEND_NHTSA")
log("\n--- Validation against outputs/logs/cleaning_summary.txt (T1) ---")
comp = [("NIGHT valid n", night_vm[0], n), ("NIGHT missing n", night_vm[1], n_excl),
        ("NIGHT = 1", night_cnt["1.0"], int(d.NIGHT.sum())),
        ("NIGHT = 0", night_cnt["0.0"], int((d.NIGHT == 0).sum())),
        ("WEEKEND = 1 (all rows)", wk_cnt["1"], int(df.WEEKEND.sum())),
        ("WEEKEND = 0 (all rows)", wk_cnt["0"], int((df.WEEKEND == 0).sum())),
        ("WEEKEND_NHTSA = 1", nh_cnt["1.0"], int(d.WEEKEND_NHTSA.sum())),
        ("WEEKEND_NHTSA = 0", nh_cnt["0.0"], int((d.WEEKEND_NHTSA == 0).sum()))]
all_ok = True
for name, a, b in comp:
    log(f"{name:<24} T1 = {a:>6}  T9 = {b:>6}  {'MATCH' if a == b else 'MISMATCH'}")
    all_ok &= (a == b)
if not all_ok:
    fail("counts differ from T1 cleaning_summary.txt - investigate before reporting")

# ================================================================ helper: 2x2 night-share comparison
def night_share_analysis(wk_col, label, test_suffix):
    g = d.groupby(wk_col).NIGHT.agg(n="size", night="sum")
    k1, n1 = int(g.loc[1, "night"]), int(g.loc[1, "n"])   # weekend
    k0, n0 = int(g.loc[0, "night"]), int(g.loc[0, "n"])   # weekday
    obs = np.array([[k1, n1 - k1], [k0, n0 - k0]])
    chi2, p_chi2, dof, expected = stats.chi2_contingency(obs, correction=False)
    z, p_one = proportions_ztest([k1, k0], [n1, n0], alternative="larger")
    p_two = 2 * stats.norm.sf(abs(z))
    diff = k1 / n1 - k0 / n0
    dlo, dhi = confint_proportions_2indep(k1, n1, k0, n0, method="newcomb", compare="diff", alpha=ALPHA)
    ratio = (k1 / n1) / (k0 / n0)
    rlo, rhi = confint_proportions_2indep(k1, n1, k0, n0, method="log", compare="ratio", alpha=ALPHA)
    v = float(np.sqrt(chi2 / (n1 + n0)))
    exp_ok = bool((expected > 5).all())
    z2_ok = abs(z ** 2 - chi2) < 1e-6 * max(1.0, chi2)

    rows = []
    for i, (grp, k, nn) in enumerate([("Weekend", k1, n1), ("Weekday", k0, n0)]):
        lo, hi = wilson(k, nn)
        rows.append({"table": label, "group": grp, "n": nn, "events": k,
                     "event_definition": "NIGHT = 1", "pct": 100 * k / nn,
                     "wilson_ci_low_pct": 100 * lo, "wilson_ci_high_pct": 100 * hi,
                     "expected_events": expected[i, 0], "expected_non_events": expected[i, 1],
                     "diff_vs_ref_pp": np.nan, "diff_ci_low_pp": np.nan, "diff_ci_high_pp": np.nan})
    log(f"\n--- {label} ---")
    log(pd.DataFrame(rows).drop(columns=["table", "event_definition"]).round(4).to_string(index=False))
    log(f"Expected counts: {np.round(expected, 2).tolist()}  min = {expected.min():.2f}")
    log(f"Night share difference (Weekend - Weekday) = {diff:.5f}  Newcombe 95% CI [{dlo:.5f}, {dhi:.5f}]")
    log(f"Night share ratio (Weekend / Weekday)      = {ratio:.4f}  log 95% CI [{rlo:.4f}, {rhi:.4f}]")
    log(f"Two-proportion z (pooled), Ha Weekend > Weekday: z = {z:.4f}, p one-sided = {p_one:.3e}")
    if p_one == 0.0:
        log(f"  p underflows double precision; log10(p one-sided) = "
            f"{stats.norm.logsf(z) / np.log(10):.1f}, i.e. p < 1e-300 (saved as 0 in CSV)")
    log(f"Pearson chi-square (no continuity correction): chi2 = {chi2:.4f}, df = {dof}, p = {p_chi2:.3e}")
    log(f"Cramer's V = {v:.4f}")
    check(f"{label}: all expected counts > 5", exp_ok)
    check(f"{label}: z^2 equals chi-square", z2_ok)
    log(f"Observed direction matches Ha (Weekend > Weekday): {'YES' if diff > 0 else 'NO'}")

    res = [
        {"hypothesis": "H2", "test": f"Two-proportion z-test, pooled SE, one-sided Weekend > Weekday night share{test_suffix}",
         "n": n1 + n0, "statistic": z, "df": np.nan, "p_value": p_two, "p_one_sided": p_one,
         "effect_name": "night share difference Weekend - Weekday (Newcombe CI)", "effect": diff,
         "ci_low": dlo, "ci_high": dhi, "decision_alpha05": decide(p_one)},
        {"hypothesis": "H2", "test": f"Pearson chi-square {wk_col} x NIGHT, no continuity correction"
                                     f"{' (companion)' if test_suffix == ' (primary)' else test_suffix}",
         "n": n1 + n0, "statistic": chi2, "df": dof, "p_value": p_chi2, "p_one_sided": np.nan,
         "effect_name": "Cramer's V", "effect": v, "ci_low": np.nan, "ci_high": np.nan,
         "decision_alpha05": decide(p_chi2)},
        {"hypothesis": "H2", "test": f"Effect size: night share ratio Weekend / Weekday (log CI)"
                                     f"{'' if test_suffix == ' (primary)' else test_suffix}",
         "n": n1 + n0, "statistic": np.nan, "df": np.nan, "p_value": np.nan, "p_one_sided": np.nan,
         "effect_name": "night share ratio Weekend / Weekday", "effect": ratio,
         "ci_low": rlo, "ci_high": rhi, "decision_alpha05": "n/a"},
    ]
    return rows, res, {"k1": k1, "n1": n1, "k0": k0, "n0": n0, "diff": diff, "p_one": p_one}

# ================================================================ PART A - primary
log("\n================ PART A - PRIMARY (WEEKEND = Sat/Sun) ================")
rows_a, res_a, prim = night_share_analysis("WEEKEND", "Primary: WEEKEND x NIGHT", " (primary)")

# ================================================================ PART B - secondary severity
log("\n================ PART B - SECONDARY (TIME_GROUP x MULTI_FATAL, not in Holm) ================")
ORDER = ["Weekday-Day", "Weekday-Night", "Weekend-Day", "Weekend-Night"]
d["TIME_GROUP"] = (np.where(d.WEEKEND == 1, "Weekend", "Weekday") + "-" +
                   np.where(d.NIGHT == 1, "Night", "Day"))
gb = d.groupby("TIME_GROUP").MULTI_FATAL.agg(n="size", events="sum").reindex(ORDER)
obs_b = np.column_stack([gb.events, gb.n - gb.events])
chi2_b, p_b, dof_b, exp_b = stats.chi2_contingency(obs_b, correction=False)
v_b = float(np.sqrt(chi2_b / (gb.n.sum() * (min(obs_b.shape) - 1))))
k_ref, n_ref = int(gb.loc["Weekday-Day", "events"]), int(gb.loc["Weekday-Day", "n"])
rows_b, res_b = [], []
for i, grp in enumerate(ORDER):
    k, nn = int(gb.loc[grp, "events"]), int(gb.loc[grp, "n"])
    lo, hi = wilson(k, nn)
    if grp == "Weekday-Day":
        dd, dlo, dhi = np.nan, np.nan, np.nan
    else:
        dd = k / nn - k_ref / n_ref
        dlo, dhi = confint_proportions_2indep(k, nn, k_ref, n_ref, method="newcomb",
                                              compare="diff", alpha=ALPHA)
        res_b.append({"hypothesis": "H2", "test": f"Rate difference {grp} - Weekday-Day, Newcombe CI (secondary)",
                      "n": nn + n_ref, "statistic": np.nan, "df": np.nan, "p_value": np.nan,
                      "p_one_sided": np.nan, "effect_name": f"MULTI_FATAL rate difference {grp} - Weekday-Day",
                      "effect": dd, "ci_low": dlo, "ci_high": dhi, "decision_alpha05": "n/a"})
    rows_b.append({"table": "Secondary: TIME_GROUP x MULTI_FATAL", "group": grp, "n": nn, "events": k,
                   "event_definition": "MULTI_FATAL = 1", "pct": 100 * k / nn,
                   "wilson_ci_low_pct": 100 * lo, "wilson_ci_high_pct": 100 * hi,
                   "expected_events": exp_b[i, 0], "expected_non_events": exp_b[i, 1],
                   "diff_vs_ref_pp": 100 * dd, "diff_ci_low_pp": 100 * dlo, "diff_ci_high_pp": 100 * dhi})
res_b.insert(0, {"hypothesis": "H2", "test": "Pearson chi-square TIME_GROUP (4) x MULTI_FATAL (secondary)",
                 "n": int(gb.n.sum()), "statistic": chi2_b, "df": dof_b, "p_value": p_b,
                 "p_one_sided": np.nan, "effect_name": "Cramer's V", "effect": v_b,
                 "ci_low": np.nan, "ci_high": np.nan, "decision_alpha05": decide(p_b)})
log(pd.DataFrame(rows_b).drop(columns=["table", "event_definition"]).round(4).to_string(index=False))
log(f"Chi-square 4x2: chi2 = {chi2_b:.4f}, df = {dof_b}, p = {p_b:.3e}, Cramer's V = {v_b:.4f}, "
    f"min expected = {exp_b.min():.2f}")
check("Secondary: all expected counts > 5", bool((exp_b > 5).all()))

# ================================================================ PART C - sensitivity
log("\n================ PART C - SENSITIVITY ONLY (WEEKEND_NHTSA = Fri 18:00 - Mon 05:59) ================")
log("NOTE: WEEKEND_NHTSA partly incorporates night hours (Fri/Sun-to-Mon nights) into the weekend")
log("definition, and its 'weekend day' is only Sat/Sun 06:00-17:59. The night-share comparison is")
log("therefore mechanically influenced by the definition; it is used only to check direction.")
rows_c, res_c, sens = night_share_analysis("WEEKEND_NHTSA", "Sensitivity only: WEEKEND_NHTSA x NIGHT",
                                           " (sensitivity only)")
log(f"Direction consistent with primary: {'YES' if np.sign(sens['diff']) == np.sign(prim['diff']) else 'NO'}")

pd.DataFrame(rows_a + rows_b + rows_c).to_csv(TAB / "h2_tables.csv", index=False)
pd.DataFrame(res_a + res_b + res_c).to_csv(TAB / "h2_result.csv", index=False)

# ================================================================ PART D - day x night diagnostic
log("\n================ PART D - DAY_WEEK x NIGHT diagnostic ================")
dn = (df.assign(NIGHT_LBL=df.NIGHT.map({0.0: "day_0600_1759", 1.0: "night_1800_0559"}).fillna("hour_unknown"))
        .pivot_table(index=["DAY_WEEK", "DAY_WEEKNAME"], columns="NIGHT_LBL", values="ST_CASE",
                     aggfunc="count", fill_value=0)
        .reset_index())
dn.columns.name = None
for c in ["day_0600_1759", "night_1800_0559", "hour_unknown"]:
    if c not in dn:
        dn[c] = 0
dn["WEEKEND_primary"] = dn.DAY_WEEK.isin([1, 7]).astype(int)
dn["night_share_pct_known_hour"] = 100 * dn.night_1800_0559 / (dn.day_0600_1759 + dn.night_1800_0559)
# early-morning (00-05) vs evening (18-23) split of night crashes, to show the calendar boundary
early = d[d.HOUR_C <= 5].groupby("DAY_WEEK").size()
late = d[d.HOUR_C >= 18].groupby("DAY_WEEK").size()
dn["night_0000_0559"] = dn.DAY_WEEK.map(early).fillna(0).astype(int)
dn["night_1800_2359"] = dn.DAY_WEEK.map(late).fillna(0).astype(int)
dn = dn[["DAY_WEEK", "DAY_WEEKNAME", "WEEKEND_primary", "day_0600_1759", "night_1800_0559",
         "night_0000_0559", "night_1800_2359", "hour_unknown", "night_share_pct_known_hour"]]
dn.to_csv(TAB / "h2_day_night_counts.csv", index=False)
log(dn.round(2).to_string(index=False))
log("Note: NIGHT is a clock-hour flag on the calendar day of the crash. Saturday 00:00-05:59 (Friday-night")
log("continuation) counts as Weekend-Night; Monday 00:00-05:59 counts as Weekday-Night; Friday 18:00-23:59")
log("counts as Weekday-Night in the primary analysis.")

# ================================================================ figures
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})

# --- Figure 1: hour profile
hp = (d.groupby(["WEEKEND", "HOUR_C"]).size().unstack(0).reindex(range(24), fill_value=0))
hp.columns = ["weekday_n", "weekend_n"]
hp["weekday_pct"] = 100 * hp.weekday_n / hp.weekday_n.sum()
hp["weekend_pct"] = 100 * hp.weekend_n / hp.weekend_n.sum()
hp["night_hour"] = [(1 if (h >= 18 or h <= 5) else 0) for h in hp.index]
hp = hp.reset_index().rename(columns={"HOUR_C": "hour"})
we_pct = 100 * prim["k1"] / prim["n1"]
wd_pct = 100 * prim["k0"] / prim["n0"]
more = "a larger" if we_pct > wd_pct else "a smaller"
title1 = (f"Night hours (6 pm-6 am) held {more} share of weekend fatal crashes\n"
          f"than weekday fatal crashes ({we_pct:.1f}% vs {wd_pct:.1f}%)")
hp["figure_title"] = title1.replace("\n", " ")
hp.to_csv(FIG / "h2_hour_profile.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.4))
for lo_, hi_ in [(-0.5, 5.5), (17.5, 23.5)]:
    ax.axvspan(lo_, hi_, color="0.88", zorder=0)
ax.plot(hp.hour, hp.weekday_pct, color="black", marker="o", ms=5, lw=1.8,
        label=f"Weekday (Mon-Fri), n = {prim['n0']:,}")
ax.plot(hp.hour, hp.weekend_pct, color="0.45", marker="s", ms=5, lw=1.8, ls="--",
        label=f"Weekend (Sat-Sun), n = {prim['n1']:,}")
ax.set_xticks(range(0, 24, 2))
ax.set_xlim(-0.5, 23.5)
ax.set_xlabel("Hour of day crash occurred (0 = midnight-00:59)")
ax.set_ylabel("Share of fatal crashes in group (%)")
ax.set_ylim(0, max(hp.weekday_pct.max(), hp.weekend_pct.max()) * 1.18)
ax.text(2.5, ax.get_ylim()[1] * 0.96, "NIGHT", ha="center", va="top", fontsize=11, color="0.3")
ax.text(20.5, ax.get_ylim()[1] * 0.96, "NIGHT", ha="center", va="top", fontsize=11, color="0.3")
ax.legend(loc="upper center", frameon=False)
ax.set_title(title1)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Shaded = NIGHT (18:00-05:59). Each line sums to 100%. FARS 2024, fatal crashes "
         "with known hour.", fontsize=11, color="0.25")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIG / "h2_hour_profile.png", dpi=300)
plt.close(fig)

# --- Figure 2: severity by time group
sv = pd.DataFrame(rows_b)[["group", "n", "events", "pct", "wilson_ci_low_pct", "wilson_ci_high_pct",
                           "diff_vs_ref_pp", "diff_ci_low_pp", "diff_ci_high_pp"]]
top = sv.loc[sv.pct.idxmax()]
others = sv[sv.group != top.group]
we, wd = sv[sv.group.str.startswith("Weekend")], sv[sv.group.str.startswith("Weekday")]
if (we.pct.min() > wd.pct.max()) and (we.diff_ci_low_pp > 0).all():
    title2 = (f"Weekend fatal crashes, by day or night, more often killed 2+ people\n"
              f"than weekday fatal crashes ({we.pct.min():.1f}-{we.pct.max():.1f}% vs "
              f"{wd.pct.min():.1f}-{wd.pct.max():.1f}%)")
elif (top.wilson_ci_low_pct > others.wilson_ci_high_pct).all():
    title2 = (f"{top.group} fatal crashes had the highest share with 2+ deaths\n"
              f"({top.pct:.1f}%; 95% CI above every other time group)")
else:
    title2 = (f"{top.group} fatal crashes had the highest point estimate of 2+ deaths\n"
              f"({top.pct:.1f}%), but 95% CIs overlap with at least one other group")
sv["figure_title"] = title2.replace("\n", " ")
sv.to_csv(FIG / "h2_severity_by_timegroup.csv", index=False)

fig, ax = plt.subplots(figsize=(8.5, 5.4))
x = np.arange(len(sv))
yerr = np.vstack([sv.pct - sv.wilson_ci_low_pct, sv.wilson_ci_high_pct - sv.pct])
ax.bar(x, sv.pct, width=0.6, color=["0.85", "0.45", "0.85", "0.45"], edgecolor="black",
       hatch=["", "", "//", "//"], yerr=yerr, capsize=7,
       error_kw={"elinewidth": 1.5, "ecolor": "black"})
for xi, r in zip(x, sv.itertuples()):
    ax.text(xi, r.wilson_ci_high_pct + 0.2, f"{r.pct:.1f}%", ha="center", va="bottom", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels([f"{g.replace('-', chr(10))}\n(n = {nn:,})" for g, nn in zip(sv.group, sv.n)])
ax.set_ylabel("Fatal crashes with 2+ deaths (%)")
ax.set_ylim(0, sv.wilson_ci_high_pct.max() * 1.22)
ax.set_title(title2)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Error bars: Wilson 95% CI. Night = 18:00-05:59; Weekend = Sat-Sun. "
         "FARS 2024, fatal crashes only.", fontsize=11, color="0.25")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIG / "h2_severity_by_timegroup.png", dpi=300)
plt.close(fig)
log(f"\nFigure 1 title: {title1.replace(chr(10), ' ')}")
log(f"Figure 2 title: {title2.replace(chr(10), ' ')}")

# ================================================================ output check
outs = [TAB / "h2_result.csv", TAB / "h2_tables.csv", TAB / "h2_day_night_counts.csv",
        FIG / "h2_hour_profile.png", FIG / "h2_hour_profile.csv",
        FIG / "h2_severity_by_timegroup.png", FIG / "h2_severity_by_timegroup.csv"]
log("\n--- Output files ---")
for o in outs:
    log(f"{o.relative_to(ROOT)}  exists = {o.exists()}")
check("all output files exist", all(o.exists() for o in outs))
log(f"{LOGF.relative_to(ROOT)}")
LOGF.write_text("\n".join(lines), encoding="utf-8")
