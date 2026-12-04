"""
08_hypothesis_summary.py  -  Task T13 (consolidate H1-H4, Holm correction, audit, summary figure)

Run from the project root:
    python src/08_hypothesis_summary.py

Reads ONLY saved outputs (no raw/clean data):
    outputs/tables/h1_result.csv, h2_result.csv, h3_result.csv, h4_result.csv
    outputs/tables/h1_rural_urban_table.csv, h2_tables.csv, h3_rates.csv,
    outputs/tables/h4_descriptives.csv, h4_missingness.csv
    report/sections/T5.md, T9.md, T10.md, T7.md   (audited, never modified)
Writes:
    outputs/tables/hypothesis_summary.csv
    outputs/figures/hypothesis_effects.png (+ .csv)
    outputs/logs/hypothesis_audit.txt
    outputs/logs/hypothesis_summary_log.txt
Holm family = the four primary confirmatory tests H1-H4, family-wise alpha 0.05.
No random operations; seed 501 set for consistency with the project rule.
"""
from pathlib import Path
import math
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(501)
ALPHA = 0.05

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
LOGS = ROOT / "outputs" / "logs"
SEC = ROOT / "report" / "sections"
LOGF = LOGS / "hypothesis_summary_log.txt"
AUDF = LOGS / "hypothesis_audit.txt"

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

def save_log():
    LOGF.write_text("\n".join(lines), encoding="utf-8")

def fail(msg):
    log(f"STOP: {msg}")
    save_log()
    sys.exit(1)

def check(name, ok):
    log(f"Check: {name:<70} {'PASS' if ok else 'FAIL'}")
    if not ok:
        fail(name)

def rel(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")

def read(p):
    log(f"Read: {rel(p)}")
    return pd.read_csv(p)

# ================================================================ inputs
log("================ FILES READ ================")
res = {h: read(TAB / f"{h.lower()}_result.csv") for h in ["H1", "H2", "H3", "H4"]}
h1_tab = read(TAB / "h1_rural_urban_table.csv")
h2_tab = read(TAB / "h2_tables.csv")
h3_rates = read(TAB / "h3_rates.csv")
h4_desc = read(TAB / "h4_descriptives.csv")
h4_miss = read(TAB / "h4_missingness.csv")
sections = {"T5": "H1", "T9": "H2", "T10": "H3", "T7": "H4"}
texts = {}
for s in sections:
    p = SEC / f"{s}.md"
    log(f"Read: {rel(p)}")
    texts[s] = p.read_text(encoding="utf-8")

# ================================================================ PART A - primary rows
log("\n================ PART A - PRIMARY TEST PER HYPOTHESIS ================")
def as_bool(x):
    return str(x).strip().lower() in {"true", "1", "yes"}

sel = {}
r = res["H1"]; m = r[r.test.str.contains("(primary)", regex=False)]
check("H1: exactly one row with '(primary)' in test name", len(m) == 1)
sel["H1"] = (m.iloc[0], "p_one_sided")
r = res["H2"]; m = r[r.test.str.contains("(primary)", regex=False)]
check("H2: exactly one row with '(primary)' in test name", len(m) == 1)
sel["H2"] = (m.iloc[0], "p_one_sided")
r = res["H3"]
check("H3: 'primary' column exists", "primary" in r.columns)
m = r[r.primary.map(as_bool)]
check("H3: exactly one row with primary == True", len(m) == 1)
sel["H3"] = (m.iloc[0], "p_value")
r = res["H4"]; m = r[r.test.str.contains("(primary", regex=False)]
check("H4: exactly one row with '(primary' in test name", len(m) == 1)
check("H4: primary row p_one_sided is populated", pd.notna(m.iloc[0].p_one_sided))
sel["H4"] = (m.iloc[0], "p_one_sided")

# concept checks: right test chosen, no secondary/sensitivity/supporting row
concept = {"H1": r"two-proportion z-test.*one-sided Rural > Urban",
           "H2": r"two-proportion z-test.*one-sided Weekend > Weekday",
           "H3": r"Pearson chi-square LIGHT x MULTI_FATAL",
           "H4": r"Welch.*one-sided Rural > Urban"}
for h, (row, pcol) in sel.items():
    check(f"{h}: selected test matches expected concept", bool(re.search(concept[h], row.test, re.I)))
    check(f"{h}: selected test is not secondary/sensitivity/supporting/companion",
          not re.search(r"secondary|sensitivity|supporting|companion|Mann-Whitney", row.test, re.I))
    p = float(row[pcol])
    check(f"{h}: raw p finite and in [0, 1]", math.isfinite(p) and 0 <= p <= 1)
    log(f"{h} selected -> test = '{row.test}' | p column = {pcol} | raw p = {p!r}")

# ================================================================ PART B - Holm
log("\n================ PART B - HOLM (family H1-H4, alpha 0.05) ================")
H = ["H1", "H2", "H3", "H4"]
raw_p = np.array([float(sel[h][0][sel[h][1]]) for h in H])   # full precision, no rounding
check("Holm family has exactly four hypotheses", len(raw_p) == 4)
reject, p_adj, _, _ = multipletests(raw_p, alpha=ALPHA, method="holm")

# manual step-down verification
order = np.argsort(raw_p, kind="stable")
m_ = len(raw_p)
manual_reject = np.zeros(m_, dtype=bool)
manual_adj = np.zeros(m_)
running_max, stopped = 0.0, False
log(f"{'step':<5}{'hyp':<5}{'raw p':<26}{'threshold':<18}{'adjusted p':<26}{'decision'}")
for step, idx in enumerate(order, start=1):
    thr = ALPHA / (m_ - step + 1)
    running_max = max(running_max, min(1.0, (m_ - step + 1) * raw_p[idx]))
    manual_adj[idx] = running_max
    if not stopped and raw_p[idx] <= thr:
        manual_reject[idx] = True
    else:
        stopped = True
    log(f"{step:<5}{H[idx]:<5}{float(raw_p[idx])!r:<26}{f'alpha/{m_ - step + 1}={thr:.5f}':<18}"
        f"{float(p_adj[idx])!r:<26}{'reject H0' if reject[idx] else 'fail to reject H0'}")
check("Manual step-down decisions agree exactly with statsmodels Holm",
      bool((manual_reject == reject).all()))
check("Manual adjusted p-values agree with statsmodels Holm (rel tol 1e-12)",
      bool(np.allclose(manual_adj, p_adj, rtol=1e-12, atol=0)))

# ================================================================ PART C - effects / summary
log("\n================ PART C - EFFECT SIZES ================")
def g(df, col, val):
    return df[df[col] == val].iloc[0]

# H1
h1r, h1u = g(h1_tab, "area", "Rural"), g(h1_tab, "area", "Urban")
h1_rr = res["H1"][res["H1"].effect_name.str.startswith("risk ratio")].iloc[0]
h1_v = res["H1"][res["H1"].effect_name == "Cramer's V"].iloc[0]
# H2
h2p = h2_tab[h2_tab.table.str.startswith("Primary")]
h2we, h2wd = g(h2p, "group", "Weekend"), g(h2p, "group", "Weekday")
h2_ratio = res["H2"][(res["H2"].effect_name.str.startswith("night share ratio")) &
                     (~res["H2"].test.str.contains("sensitivity"))].iloc[0]
h2_v = res["H2"][res["H2"].test.str.contains("WEEKEND x NIGHT", regex=False)].iloc[0]
# H3
h3a = h3_rates[h3_rates.area == "All"].set_index("LIGHT")
h3_lr = res["H3"][res["H3"].test.str.startswith("Likelihood-ratio")].iloc[0]
h3_dl = res["H3"][res["H3"].test.str.contains("Dark-Lit vs Daylight")].iloc[0]
# H4
h4r, h4u = g(h4_desc, "AREA", "Rural"), g(h4_desc, "AREA", "Urban")
h4_mw = res["H4"][res["H4"].test.str.startswith("Mann-Whitney")].iloc[0]
h4_med = res["H4"][res["H4"].effect_name.str.startswith("median difference")].iloc[0]
h4_all = h4_miss[(h4_miss.section == "missing_by_area") & (h4_miss.group == "All (AREA known)")].iloc[0]

def dec(i):
    return "reject H0" if i else "fail to reject H0"

info = {
 "H1": dict(
    q="Are rural fatal crashes more often multi-fatal (2+ deaths) than urban?",
    effect_scale=100, unit="pp",
    interp=(f"Rural {h1r.multi_fatal_pct:.2f}% [{h1r.wilson_ci_low_pct:.2f}, {h1r.wilson_ci_high_pct:.2f}] vs "
            f"Urban {h1u.multi_fatal_pct:.2f}% [{h1u.wilson_ci_low_pct:.2f}, {h1u.wilson_ci_high_pct:.2f}]; "
            f"RR {h1_rr.effect:.2f} [{h1_rr.ci_low:.2f}, {h1_rr.ci_high:.2f}]; Cramer's V {h1_v.effect:.3f}"),
    practical=(f"Small overall association (V) but a {100 * (h1_rr.effect - 1):.0f}% relative excess on a rare outcome; "
               "relevant to rural multi-casualty EMS planning"),
    limit="Unadjusted bivariate; fatal crashes only; no exposure; state clustering ignored (see H5)"),
 "H2": dict(
    q="Is the night share of fatal crashes larger on weekends than weekdays?",
    effect_scale=100, unit="pp",
    interp=(f"Night share Weekend {h2we.pct:.2f}% [{h2we.wilson_ci_low_pct:.2f}, {h2we.wilson_ci_high_pct:.2f}] vs "
            f"Weekday {h2wd.pct:.2f}% [{h2wd.wilson_ci_low_pct:.2f}, {h2wd.wilson_ci_high_pct:.2f}]; "
            f"ratio {h2_ratio.effect:.2f} [{h2_ratio.ci_low:.2f}, {h2_ratio.ci_high:.2f}]; "
            f"Cramer's V {h2_v.effect:.3f}"),
    practical="Supports weekend night-shift emphasis for enforcement and EMS staffing",
    limit="Calendar-weekend definition; not a per-trip/per-mile rate; fatal crashes only"),
 "H3": dict(
    q="Does the multi-fatality share differ across lighting conditions?",
    effect_scale=1, unit="",
    interp=("MULTI_FATAL % by LIGHT: " + "; ".join(
        f"{lv} {h3a.loc[lv, 'multi_fatal_pct']:.2f} [{h3a.loc[lv, 'wilson_ci_low_pct']:.2f}, "
        f"{h3a.loc[lv, 'wilson_ci_high_pct']:.2f}]" for lv in ["Daylight", "Dark-Unlit", "Dark-Lit", "Dawn/Dusk"])
        + f"; LIGHT adjusted for RURAL: LR({int(float(h3_lr.df))}) = {h3_lr.statistic:.2f}, p = {h3_lr.p_value:.3f}"),
    practical=("Very small association (V), reflecting a LOWER share in Dark-Lit crashes; not "
               "detectable once rural location is adjusted for"),
    limit="Unadjusted primary test; lighting confounded with rural/urban; fatal crashes only"),
 "H4": dict(
    q="Do rural fatal crashes have longer EMS response times than urban?",
    effect_scale=1, unit="min",
    interp=(f"Mean Rural {h4r['mean']:.2f} vs Urban {h4u['mean']:.2f} min; median {h4r['median']:.0f} vs "
            f"{h4u['median']:.0f} min (median diff {h4_med.effect:.0f}, bootstrap CI [{h4_med.ci_low:.0f}, "
            f"{h4_med.ci_high:.0f}]); Mann-Whitney supporting, rank-biserial r = {h4_mw.effect:.2f}"),
    practical="About 5 extra minutes on average in rural crashes - relevant to rural EMS coverage",
    limit=(f"Only crashes with recorded EMS time ({h4_all.pct_missing:.1f}% missing, more in urban); "
           "fatal crashes only; no distance data")),
}

rows = []
for i, h in enumerate(H):
    row, pcol = sel[h]
    df_val = row.df if pd.notna(row.df) else np.nan
    rows.append({
        "hypothesis": h, "research_question_short": info[h]["q"], "primary_test": row.test,
        "n": int(row.n), "statistic": float(row.statistic), "df": df_val,
        "raw_p": raw_p[i], "holm_adjusted_p": p_adj[i],
        "reject_raw_alpha05": bool(raw_p[i] < ALPHA), "reject_holm_alpha05": bool(reject[i]),
        "effect_name": row.effect_name, "effect": float(row.effect),
        "ci_low": float(row.ci_low) if pd.notna(row.ci_low) else np.nan,
        "ci_high": float(row.ci_high) if pd.notna(row.ci_high) else np.nan,
        "interpretation_short": info[h]["interp"], "practical_note": info[h]["practical"],
        "limitation_short": info[h]["limit"]})
summary = pd.DataFrame(rows)
summary.to_csv(TAB / "hypothesis_summary.csv", index=False)
for r_ in rows:
    log(f"{r_['hypothesis']}: {r_['effect_name']} = {r_['effect']:.6g} "
        f"[{r_['ci_low']:.6g}, {r_['ci_high']:.6g}] | raw p = {r_['raw_p']:.3e} | "
        f"Holm p = {r_['holm_adjusted_p']:.3e} | {dec(r_['reject_holm_alpha05'])}")
    log(f"    {r_['interpretation_short']}")

# ================================================================ PART D - audit
log("\n================ PART D - AUDIT OF T5, T9, T10, T7 ================")
p1, p2, p3, p4 = (float(sel[h][0][sel[h][1]]) for h in H)
h2sec = h2_tab[h2_tab.table.str.startswith("Secondary")].set_index("group")
h2sens = h2_tab[h2_tab.table.str.startswith("Sensitivity")].set_index("group")
h2sec_chi = res["H2"][res["H2"].test.str.contains("TIME_GROUP")].iloc[0]
h3_lev = res["H3"][res["H3"].test.str.startswith("Levene")].iloc[0]
h3_prim = sel["H3"][0]
h4_w = sel["H4"][0]
h4_chi = h4_miss[h4_miss.section.str.startswith("chi_square")].iloc[0]
h4_mr = h4_miss[(h4_miss.section == "missing_by_area") & (h4_miss.group == "Rural")].iloc[0]
h4_mu = h4_miss[(h4_miss.section == "missing_by_area") & (h4_miss.group == "Urban")].iloc[0]
h1_or = res["H1"][res["H1"].effect_name.str.startswith("odds ratio")].iloc[0]
h1_z = sel["H1"][0]; h2_z = sel["H2"][0]
n_raw = 36297  # total crashes, from cleaning_summary.txt (validation constant used by all scripts)

def f(x, d):
    return f"{float(x):,.{d}f}"

h3_one_death = float(res["H3"][res["H3"].effect_name == "FATALS == 1 overall"].iloc[0].effect)

# (label, expected string formatted from saved output, source)
trace = {
 "T5": [("final n", f(h1_z.n, 0), "h1_result.csv"), ("excluded", f(n_raw - h1_z.n, 0), "h1_result.csv n"),
        ("rural %", f(h1r.multi_fatal_pct, 2), "h1_rural_urban_table.csv"),
        ("rural CI low", f(h1r.wilson_ci_low_pct, 2), "h1_rural_urban_table.csv"),
        ("rural CI high", f(h1r.wilson_ci_high_pct, 2), "h1_rural_urban_table.csv"),
        ("urban %", f(h1u.multi_fatal_pct, 2), "h1_rural_urban_table.csv"),
        ("urban CI low", f(h1u.wilson_ci_low_pct, 2), "h1_rural_urban_table.csv"),
        ("urban CI high", f(h1u.wilson_ci_high_pct, 2), "h1_rural_urban_table.csv"),
        ("risk diff pp", f(100 * h1_z.effect, 2), "h1_result.csv"),
        ("RD CI low", f(100 * h1_z.ci_low, 2), "h1_result.csv"), ("RD CI high", f(100 * h1_z.ci_high, 2), "h1_result.csv"),
        ("RR", f(h1_rr.effect, 2), "h1_result.csv"), ("RR CI", f"{h1_rr.ci_low:.2f}-{h1_rr.ci_high:.2f}", "h1_result.csv"),
        ("OR", f(h1_or.effect, 2), "h1_result.csv"), ("OR CI", f"{h1_or.ci_low:.2f}-{h1_or.ci_high:.2f}", "h1_result.csv"),
        ("z", f(h1_z.statistic, 2), "h1_result.csv"), ("one-sided p", f"{p1:.2e}", "h1_result.csv"),
        ("chi-square(df)", f"chi-square({int(h1_v.df)}) = {h1_v.statistic:.2f}", "h1_result.csv"),
        ("Cramer's V", f(h1_v.effect, 3), "h1_result.csv")],
 "T9": [("final n", f(h2_z.n, 0), "h2_result.csv"), ("excluded", f(n_raw - h2_z.n, 0), "h2_result.csv n"),
        ("weekend night %", f(h2we.pct, 1), "h2_tables.csv"),
        ("weekend CI", f"{h2we.wilson_ci_low_pct:.1f}-{h2we.wilson_ci_high_pct:.1f}", "h2_tables.csv"),
        ("weekday night %", f(h2wd.pct, 1), "h2_tables.csv"),
        ("weekday CI", f"{h2wd.wilson_ci_low_pct:.1f}-{h2wd.wilson_ci_high_pct:.1f}", "h2_tables.csv"),
        ("difference pp", f(100 * h2_z.effect, 1), "h2_result.csv"),
        ("diff CI", f"{100 * h2_z.ci_low:.1f}-{100 * h2_z.ci_high:.1f}", "h2_result.csv"),
        ("ratio", f(h2_ratio.effect, 2), "h2_result.csv"),
        ("ratio CI", f"{h2_ratio.ci_low:.2f}-{h2_ratio.ci_high:.2f}", "h2_result.csv"),
        ("z", f(h2_z.statistic, 2), "h2_result.csv"), ("one-sided p", f"{p2:.2e}", "h2_result.csv"),
        ("chi-square(df)", f"chi-square({int(h2_v.df)}) = {h2_v.statistic:.2f}", "h2_result.csv"),
        ("Cramer's V", f(h2_v.effect, 3), "h2_result.csv"),
        ("Weekend-Night %", f(h2sec.loc["Weekend-Night", "pct"], 1), "h2_tables.csv"),
        ("Weekend-Day %", f(h2sec.loc["Weekend-Day", "pct"], 1), "h2_tables.csv"),
        ("Weekday-Day %", f(h2sec.loc["Weekday-Day", "pct"], 1), "h2_tables.csv"),
        ("Weekday-Night %", f(h2sec.loc["Weekday-Night", "pct"], 1), "h2_tables.csv"),
        ("secondary chi-square(df)", f"chi-square({int(h2sec_chi.df)}) = {h2sec_chi.statistic:.2f}", "h2_result.csv"),
        ("secondary p", f"{h2sec_chi.p_value:.2e}", "h2_result.csv"),
        ("NHTSA weekend %", f(h2sens.loc["Weekend", "pct"], 1), "h2_tables.csv"),
        ("NHTSA weekday %", f(h2sens.loc["Weekday", "pct"], 1), "h2_tables.csv")],
 "T10": [("primary n", f(h3_prim.n, 0), "h3_result.csv"),
         ("% one death", f(100 * h3_one_death, 1), "h3_result.csv"),
         ("Levene stat", f(h3_lev.statistic, 2), "h3_result.csv"), ("Levene p", f"{h3_lev.p_value:.2e}", "h3_result.csv"),
         ("chi-square", f(h3_prim.statistic, 2), "h3_result.csv"), ("df", f"{int(float(h3_prim.df))} degrees of freedom", "h3_result.csv"),
         ("p", f"{p3:.2e}", "h3_result.csv"), ("Cramer's V", f(h3_prim.effect, 3), "h3_result.csv"),
         ("min rate", f(h3a.multi_fatal_pct.min(), 2), "h3_rates.csv"), ("max rate", f(h3a.multi_fatal_pct.max(), 2), "h3_rates.csv"),
         ("adjusted n", f(h3_lr.n, 0), "h3_result.csv"), ("LR", f(h3_lr.statistic, 2), "h3_result.csv"),
         ("LR df", f"df={int(float(h3_lr.df))}", "h3_result.csv"), ("LR p", f(h3_lr.p_value, 3), "h3_result.csv")],
 "T7": [("area-known n", f(h4_all.n, 0), "h4_missingness.csv"), ("test n", f(h4_w.n, 0), "h4_result.csv"),
        ("rural n", f(h4r.n, 0), "h4_descriptives.csv"), ("urban n", f(h4u.n, 0), "h4_descriptives.csv"),
        ("rural skew", f(h4r.skewness, 1), "h4_descriptives.csv"), ("urban skew", f(h4u.skewness, 1), "h4_descriptives.csv"),
        ("medians", f"Median {h4r['median']:.0f} vs {h4u['median']:.0f} minutes", "h4_descriptives.csv"),
        ("mean diff", f(h4_w.effect, 2), "h4_result.csv"),
        ("mean diff CI", f"{h4_w.ci_low:.2f}-{h4_w.ci_high:.2f}", "h4_result.csv"),
        ("Welch p (as rounded in text)", f"{p4:.0e}", "h4_result.csv"),
        ("rank-biserial r", f(h4_mw.effect, 2), "h4_result.csv"),
        ("median diff", f"Median difference {h4_med.effect:.0f} min", "h4_result.csv"),
        ("pct missing", f(h4_all.pct_missing, 1), "h4_missingness.csv"),
        ("urban missing", f(h4_mu.pct_missing, 1), "h4_missingness.csv"),
        ("rural missing", f(h4_mr.pct_missing, 1), "h4_missingness.csv"),
        ("missingness p (as rounded)", f"{h4_chi.p_value:.0e}", "h4_missingness.csv")],
}

CAUSAL = re.compile(r"\b(causes?|caused|causing|leads? to|led to|because of|due to|drives?|driven by|"
                    r"increases? the risk|makes? .* more dangerous)\b", re.I)
P_ZERO = re.compile(r"\bp\s*=\s*0(?:\.0+)?(?![\d.]|e)", re.I)
RISK_RATE = re.compile(r"[^.]*\b(per mile|per trip|riskier|more dangerous)\b[^.]*\.", re.I)

def sentences_with(text, pat):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if re.search(pat, s, re.I)]

# reviewer findings, each verified by a predicate on the section text / saved outputs
FINDINGS = {
 "T10": [
  ("minor", "Primary result direction not stated: text gives the 5.22%-6.87% range but never says the LOWEST share "
   "is Dark-Lit (5.22%) and that Dark-Unlit (6.87%) is essentially equal to Daylight (6.85%); readers may assume darkness "
   "is linked to higher severity.",
   "h3_rates.csv (All: Daylight 6.85, Dark-Unlit 6.87, Dark-Lit 5.22, Dawn/Dusk 6.48); h3_result.csv pairwise Dark-Lit vs "
   "Daylight is the only Holm-significant pair",
   "Add: 'The association reflects a lower 2+ death share in Dark-Lit crashes (5.22%) than in Daylight (6.85%); "
   "Dark-Unlit (6.87%) did not differ from Daylight.'",
   lambda t: not re.search(r"Dark-Lit[^.]*\b(lower|lowest)\b", t)),
  ("minor", "Adjusted LR result reported but not interpreted (LR = 2.19, p = 0.535 means the LIGHT association is "
   "not detectable after adjusting for RURAL).",
   "h3_result.csv (Likelihood-ratio test for LIGHT adjusted for RURAL, p = 0.5346); h3_rates.csv (Dark-Lit: "
   "Urban n 7,347 vs Rural n 601)",
   "Add: 'After adjusting for rural location, lighting was no longer associated with 2+ deaths (LR p = 0.535), "
   "consistent with Dark-Lit crashes being mostly urban.'",
   lambda t: not re.search(r"no longer|not (statistically )?significant|did not improve|attenuat|explained", t, re.I)),
  ("minor", "Wording 'this is descriptive, not an adjusted causal comparison' implies that an adjusted comparison "
   "would be causal.",
   "report/analysis_spec.md section 7 item 3", "Replace with 'this is descriptive and unadjusted; all results are "
   "associations, not causal effects.'",
   lambda t: "adjusted causal comparison" in t),
  ("minor", "Exclusions not stated (708 crashes with unknown LIGHT; only the final n 35,589 is given).",
   "h3_result.csv n = 35589; README T10 registry (708 excluded)", "Add '708 crashes with unknown lighting were excluded.'",
   lambda t: "708" not in t),
  ("minor", "No H0/Ha stated and no section heading/structure, unlike the other hypothesis sections.",
   "report/analysis_spec.md H3", "Add '## H3 - Lighting' heading and H0/Ha sentence.",
   lambda t: ("H0" not in t) or (not t.lstrip().startswith("#"))),
  ("minor", "Figure h3_light_by_area.png has no companion CSV with the plotted data (project rule 4).",
   "outputs/figures/ (h3_light_by_area.csv absent)", "Have 06_h3_lighting.py save outputs/figures/h3_light_by_area.csv.",
   lambda t: not (FIG / "h3_light_by_area.csv").exists()),
 ],
 "T7": [
  ("minor", "Welch p reported as 'p = 2e-249' (1 significant figure); saved value is 2.27e-249 (README registry uses 2.3e-249).",
   "h4_result.csv p_one_sided = 2.266e-249", "Write 'p = 2.3e-249'.",
   lambda t: ("2e-249" in t) and ("2.3e-249" not in t) and ("2.27e-249" not in t)),
  ("minor", "Missingness chi-square reported as 'p = 2e-45'; saved value is 2.43e-45.",
   "h4_missingness.csv p_value = 2.434e-45", "Write 'chi-square(1) = 199.70, p = 2.4e-45'.",
   lambda t: ("2e-45" in t) and ("2.4e-45" not in t)),
  ("minor", "Primary Welch test statistic and df not reported (t = 34.57, df = 11,361).",
   "h4_result.csv statistic = 34.5685, df = 11361.46", "Add 't = 34.57, df = 11,361'.",
   lambda t: f"{h4_w.statistic:.2f}" not in t),
  ("minor", "Group means not reported although the primary test compares means (12.63 vs 7.39 min).",
   "h4_descriptives.csv mean", "Add 'mean 12.63 vs 7.39 min'.",
   lambda t: f"{h4r['mean']:.2f}" not in t),
  ("minor", "Required limitation missing: FARS contains fatal crashes only and no exposure/distance denominator.",
   "report/analysis_spec.md section 7 items 1-2", "Add 'FARS includes only fatal crashes and no exposure or distance data.'",
   lambda t: not re.search(r"only fatal|fatal crashes only|fatal-crash", t, re.I)),
  ("minor", "Upstream exclusion of response times > 180 min (46 crashes, frozen definition) not mentioned.",
   "outputs/logs/cleaning_summary.txt (dropped as > 180 min = 46)", "Add 'times over 180 min (46) were treated as missing'.",
   lambda t: "180" not in t),
  ("minor", "No motive paragraph (spec requires motive for EMS stakeholders).",
   "report/analysis_spec.md H4 Motive", "Add one-sentence motive on rural EMS access planning.",
   lambda t: "Motive" not in t),
 ],
 "T5": [], "T9": [],
}

aud = []
def a(msg=""):
    aud.append(msg)

a("HYPOTHESIS SECTION AUDIT (T13) - sections audited against saved outputs; sections NOT modified")
a("Note: no section is required to state a final reject/fail decision, because the confirmatory decision")
a("is made after Holm correction in T13; each section's direction and raw p were checked instead.\n")
status = {}
crit_total, minor_total = 0, 0
for s, h in sections.items():
    t = texts[s]
    crit, minor = [], []
    # 1. number traceability
    for label, exp, src in trace[s]:
        if exp and exp not in t:
            crit.append((label, f"expected '{exp}' (from {src}) not found in text", src,
                         f"Correct the value to '{exp}' as in {src}."))
    # 2. encoding
    bad = sorted({ch for ch in t if ord(ch) > 127 and ch not in "×⁰¹²³⁴⁵⁶⁷⁸⁹⁻"})
    if bad:
        minor.append(("encoding", f"non-ASCII/corrupted characters: {bad}", "n/a", "Replace with ASCII."))
    if "�" in t or "Ã" in t or "â€" in t:
        crit.append(("encoding", "mojibake characters found", "n/a", "Re-save as UTF-8."))
    # 3. p = 0
    if P_ZERO.search(t):
        crit.append(("p = 0", "text claims p = 0", "result CSV", "Write 'p < 1e-300'."))
    # 4. causal wording (unnegated)
    for sent in sentences_with(t, CAUSAL.pattern):
        if not re.search(r"\bnot\b|\bno\b", sent, re.I):
            crit.append(("causal wording", sent, "analysis_spec.md section 7", "Rephrase as association."))
    # 5. per-mile/riskier claims must be negated
    for sent in [m.group(0) for m in RISK_RATE.finditer(t)]:
        if not re.search(r"\bnot\b|\bno\b", sent, re.I):
            crit.append(("exposure claim", sent.strip(), "analysis_spec.md section 7", "Remove per-mile/trip claim."))
    # 6. association disclaimer
    if not re.search(r"association|not causation|not causal", t, re.I):
        minor.append(("causation disclaimer", "no explicit association-not-causation statement", "spec section 7",
                      "Add 'association, not causation'."))
    # 7. primary labelling - primary test named in section
    if not re.search(r"primary", t, re.I):
        minor.append(("primary label", "primary test not labelled", f"{h.lower()}_result.csv", "Label primary test."))
    # 8. reviewer findings (verified)
    for sev, problem, src, fix, pred in FINDINGS[s]:
        if pred(t):
            (crit if sev == "critical" else minor).append(("review", problem, src, fix))
    stat = "PASS" if not crit and not minor else "ISSUE"
    status[s] = (stat, len(crit), len(minor))
    crit_total += len(crit); minor_total += len(minor)
    a(f"==== report/sections/{s}.md ({h}) : {stat} ====")
    a(f"Numbers traced to outputs: {sum(1 for _, e, _ in trace[s] if e and e in t)}/{len(trace[s])}")
    for kind, items in [("CRITICAL", crit), ("MINOR", minor)]:
        for i, (label, prob, src, fix) in enumerate(items, 1):
            a(f"  [{kind} {i}] file: report/sections/{s}.md")
            a(f"      problem: {prob}")
            a(f"      conflicting/source output: {src}")
            a(f"      recommended correction: {fix}")
    a("")
n_pass = sum(1 for v in status.values() if v[0] == "PASS")
a("==== SUMMARY ====")
a(f"Total sections audited: {len(status)}")
a(f"Total PASS: {n_pass}")
a(f"Total ISSUE: {len(status) - n_pass}")
a(f"Critical issues: {crit_total}")
a(f"Minor wording/formatting issues: {minor_total}")
AUDF.write_text("\n".join(aud), encoding="utf-8")
for s, (st, c, mi) in status.items():
    log(f"Audit {s}: {st} (critical {c}, minor {mi})")
log(f"Audit totals: PASS {n_pass}, ISSUE {len(status) - n_pass}, critical {crit_total}, minor {minor_total}")

# ================================================================ PART E - figure
log("\n================ PART E - SUMMARY FIGURE ================")
fig_rows = []
def add(h, grp, metric, est, lo, hi, n, src, title):
    fig_rows.append({"hypothesis": h, "group": grp, "metric": metric, "estimate": est,
                     "ci_low": lo, "ci_high": hi, "n": n, "source_file": src, "panel_title": title})

hd = dict(zip(H, summary.to_dict("records")))
def holm_txt(h):
    return f"Holm p = {hd[h]['holm_adjusted_p']:.1e}, {dec(hd[h]['reject_holm_alpha05'])}"

t1 = (f"H1: Rural fatal crashes more often killed 2+ people ({h1r.multi_fatal_pct:.1f}% vs "
      f"{h1u.multi_fatal_pct:.1f}%).")
for rr_ in (h1r, h1u):
    add("H1", rr_.area, "MULTI_FATAL % (Wilson 95% CI)", rr_.multi_fatal_pct, rr_.wilson_ci_low_pct,
        rr_.wilson_ci_high_pct, rr_.n, "outputs/tables/h1_rural_urban_table.csv", t1)
t2 = (f"H2: Weekend fatal crashes were more often at night ({h2we.pct:.1f}% vs {h2wd.pct:.1f}%).")
for lab, rr_ in (("Weekend", h2we), ("Weekday", h2wd)):
    add("H2", lab, "Night share % (Wilson 95% CI)", rr_.pct, rr_.wilson_ci_low_pct, rr_.wilson_ci_high_pct,
        rr_.n, "outputs/tables/h2_tables.csv", t2)
lv_order = ["Daylight", "Dark-Unlit", "Dark-Lit", "Dawn/Dusk"]
lowest = h3a.multi_fatal_pct.idxmin()
oth = h3a.drop(lowest).multi_fatal_pct
t3 = (f"H3: The 2+ death share was lowest in {lowest} crashes ({h3a.loc[lowest, 'multi_fatal_pct']:.1f}% vs "
      f"{oth.min():.1f}-{oth.max():.1f}%).")
for lv in lv_order:
    add("H3", lv, "MULTI_FATAL % (Wilson 95% CI)", h3a.loc[lv, "multi_fatal_pct"], h3a.loc[lv, "wilson_ci_low_pct"],
        h3a.loc[lv, "wilson_ci_high_pct"], int(h3a.loc[lv, "n"]), "outputs/tables/h3_rates.csv", t3)
t4 = (f"H4: Rural EMS arrival took longer on average ({h4r['mean']:.1f} vs {h4u['mean']:.1f} min).")
for lab, rr_ in (("Rural", h4r), ("Urban", h4u)):
    se = rr_["sd"] / math.sqrt(rr_["n"])
    tq = stats.t.ppf(0.975, rr_["n"] - 1)
    add("H4", lab, "Mean EMS response min (t 95% CI from h4_descriptives mean/sd/n)", rr_["mean"],
        rr_["mean"] - tq * se, rr_["mean"] + tq * se, int(rr_["n"]), "outputs/tables/h4_descriptives.csv", t4)
fd = pd.DataFrame(fig_rows)
n_rej = int(summary.reject_holm_alpha05.sum())
suptitle = (f"{'All four H1-H4 associations' if n_rej == 4 else f'{n_rej} of four H1-H4 associations'} "
            f"remained statistically significant after Holm correction,\n"
            "but they are measured on different scales and differ in practical size")
fd["figure_title"] = suptitle.replace("\n", " ")
fd.to_csv(FIG / "hypothesis_effects.csv", index=False)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 11.5,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})
fig, axes = plt.subplots(4, 1, figsize=(9, 15))
panel_cfg = [("H1", t1, "Fatal crashes with 2+ deaths (%)", "%"),
             ("H2", t2, "Fatal crashes at night,\n18:00-05:59 (%)", "%"),
             ("H3", t3, "Fatal crashes with 2+ deaths (%)", "%"),
             ("H4", t4, "Mean EMS response time,\nnotification to arrival (min)", " min")]
for ax, (h, title, ylab, unit) in zip(axes, panel_cfg):
    sub = fd[fd.hypothesis == h].reset_index(drop=True)
    x = np.arange(len(sub))
    yerr = np.vstack([sub.estimate - sub.ci_low, sub.ci_high - sub.estimate])
    shades = ["0.35", "0.75", "0.55", "0.9"][:len(sub)]
    ax.bar(x, sub.estimate, width=0.55, color=shades, edgecolor="black", yerr=yerr, capsize=6,
           error_kw={"elinewidth": 1.4, "ecolor": "black"})
    for xi, r_ in zip(x, sub.itertuples()):
        ax.text(xi, r_.ci_high + sub.ci_high.max() * 0.03, f"{r_.estimate:.1f}{unit}", ha="center",
                va="bottom", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{gname}\n(n = {nn:,})" for gname, nn in zip(sub.group, sub.n)])
    ax.set_ylabel(ylab)
    ax.set_ylim(0, sub.ci_high.max() * 1.28)
    ax.set_title(f"{title}\n{holm_txt(h)}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(suptitle, fontsize=12.5, y=0.995)
fig.text(0.01, 0.005, "Error bars: 95% CIs (Wilson for %, t-interval for means). Each panel has its own scale.\n"
         "H4 uses only crashes with a recorded EMS time.\n"
         "Source: FARS 2024, fatal crashes only; associations, not causal effects.", fontsize=11, color="0.25")
fig.tight_layout(rect=(0, 0.045, 1, 0.975), h_pad=2.2)
fig.savefig(FIG / "hypothesis_effects.png", dpi=300)
plt.close(fig)
log(f"Figure suptitle: {suptitle.replace(chr(10), ' ')}")
for t_ in (t1, t2, t3, t4):
    log(f"Panel: {t_}")
# CI direction check
check("Every plotted CI contains its estimate (ci_low <= estimate <= ci_high)",
      bool(((fd.ci_low <= fd.estimate) & (fd.estimate <= fd.ci_high)).all()))

# ================================================================ PART I - quality checks
log("\n================ QUALITY CHECKS ================")
check("H4 primary is Welch, not Mann-Whitney",
      "Welch" in sel["H4"][0].test and "Mann-Whitney" not in sel["H4"][0].test)
check("H3 primary is the primary=True chi-square row",
      as_bool(sel["H3"][0].primary) and "chi-square" in sel["H3"][0].test.lower())
check("No secondary/sensitivity/supporting row entered Holm",
      not summary.primary_test.str.contains("secondary|sensitivity|supporting|companion", case=False).any())
check("Holm p-values were taken from saved CSV values (exact match)",
      all(raw_p[i] == float(sel[h][0][sel[h][1]]) for i, h in enumerate(H)))
outs = [TAB / "hypothesis_summary.csv", FIG / "hypothesis_effects.png", FIG / "hypothesis_effects.csv", AUDF]
for o in outs:
    log(f"{rel(o)} exists = {o.exists()}")
check("All T13 output files exist", all(o.exists() for o in outs))
log(f"{rel(LOGF)}")
save_log()
