"""
09_logistic_model.py  -  Task T8 (model dataset + M0, M1) and Task T11 (M2-M4, comparison,
                         diagnostics, final model, forest plot) for H5.

Run from the project root:
    python src/09_logistic_model.py

Input : data/processed/fars_clean.csv
Output (T8):  outputs/model/model_data.csv            (the ONLY rows every model uses)
              outputs/model/model_dataset_summary.txt (exclusion steps, final n, events)
              outputs/model/coef_M0_M1.csv
Output (T11): outputs/model/coef_all_models.csv       (M0-M4: coef, cluster SE, OR, 95% CI, p)
              outputs/model/model_comparison.csv      (n, k, log-lik, AIC, BIC, McFadden R2)
              outputs/model/lr_tests.csv              (nested LR tests, non-robust fits)
              outputs/model/diagnostics.txt           (convergence, GVIF, events per level, wide CIs)
              outputs/model/rural_or_by_model.csv     (how the rural OR changes M1 -> M4)
              outputs/model/final_model.pickle + final_model_formula.txt
              outputs/model/m3b_road_sensitivity.csv  (optional ROAD check, own rows)
              outputs/figures/model_forest_or.png + .csv
              report/sections/T11.md is written by hand from these files.

Method: logistic regression (binary outcome), statsmodels logit, cluster-robust SE by STATE
(crashes in one state share laws, roads and EMS systems, so they are not independent).
LR tests use ordinary (non-robust) fits because they need the ordinary likelihood.
Seed 501 (no randomness is used).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 501
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "fars_clean.csv"
MODEL_DIR = ROOT / "outputs" / "model"
FIG_DIR = ROOT / "outputs" / "figures"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DATA = MODEL_DIR / "model_data.csv"
SUMMARY = MODEL_DIR / "model_dataset_summary.txt"
COEF01 = MODEL_DIR / "coef_M0_M1.csv"
COEF_ALL = MODEL_DIR / "coef_all_models.csv"
COMPARISON = MODEL_DIR / "model_comparison.csv"
LR_TESTS = MODEL_DIR / "lr_tests.csv"
DIAG = MODEL_DIR / "diagnostics.txt"
RURAL_OR = MODEL_DIR / "rural_or_by_model.csv"
FINAL_PICKLE = MODEL_DIR / "final_model.pickle"
FINAL_FORMULA = MODEL_DIR / "final_model_formula.txt"
M3B = MODEL_DIR / "m3b_road_sensitivity.csv"
FOREST_PNG = FIG_DIR / "model_forest_or.png"
FOREST_CSV = FIG_DIR / "model_forest_or.csv"

# Predictors that every model (M0-M4) must have complete. Order = order of exclusion steps.
REQUIRED = ["AREA", "LIGHT", "NIGHT", "WEEKEND", "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"]
EXTRA = ["ROAD"]   # carried along for the optional M3b; NOT used to drop rows

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ================================================================ T8 PART 1: model rows
df = pd.read_csv(CLEAN, low_memory=False)
log(f"Input: {CLEAN.relative_to(ROOT)}  rows = {len(df)}")
assert len(df) == 36297, "fars_clean.csv row count changed - rerun 01_clean.py"
assert df.ST_CASE.is_unique

log("\n--- Complete-case exclusion steps (in order) ---")
log(f"{'step':<28}{'rows removed':>14}{'rows left':>12}")
log(f"{'start':<28}{'':>14}{len(df):>12}")
for col in REQUIRED:
    before = len(df)
    df = df[df[col].notna()]
    log(f"{'drop missing ' + col:<28}{before - len(df):>14}{len(df):>12}")

n = len(df)
events = int(df.MULTI_FATAL.sum())
log(f"\nFinal model n = {n}  (removed {36297 - n} of 36297 = {(36297 - n) / 36297:.2%})")
log(f"MULTI_FATAL = 1: {events} ({events / n:.2%})   MULTI_FATAL = 0: {n - events}")

for c in ["RURAL", "NIGHT", "WEEKEND", "NONOCC_INV", "MULTI_FATAL"]:
    df[c] = df[c].astype(int)
df["VEH_GRP"] = df.VEH_GRP.astype(str)
df["OCC_GRP"] = df.OCC_GRP.astype(str)
assert set(df.AREA) == {"Rural", "Urban"}
assert (df.RURAL == (df.AREA == "Rural").astype(int)).all(), "RURAL and AREA disagree"
assert df.STATE.notna().all(), "STATE needed for clustering"

log("\nReference levels: AREA Urban (RURAL = 0), LIGHT Daylight, VEH_GRP 1, "
    "OCC_GRP 0-1, COLL No MV collision")
log("\n--- Events per category level in the model rows (flag < 10) ---")
events_lines = []
for col in ["RURAL", "LIGHT", "NIGHT", "WEEKEND", "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"]:
    t = df.groupby(col).MULTI_FATAL.agg(n="size", events="sum")
    for lvl, r in t.iterrows():
        flag = "  <-- fewer than 10 events" if r.events < 10 else ""
        s = f"{col:<11}{str(lvl):<18}n = {int(r.n):>6}  events = {int(r.events):>5}{flag}"
        log(s)
        events_lines.append(s)

keep = ["ST_CASE", "STATE", "MULTI_FATAL", "RURAL", "AREA", "LIGHT", "NIGHT", "WEEKEND",
        "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL"] + EXTRA
df[keep].to_csv(MODEL_DATA, index=False)
df = df[keep].reset_index(drop=True)
log(f"\nSaved {MODEL_DATA.relative_to(ROOT)}  ({n} rows, {len(keep)} columns). "
    "Every model M0-M4 uses exactly these rows.")
log(f"Clusters (states) in model rows: {df.STATE.nunique()}")


# ================================================================ model formulas
LIGHT = "C(LIGHT, Treatment('Daylight'))"
COLL = "C(COLL, Treatment('No MV collision'))"
OCC = "C(OCC_GRP, Treatment('0-1'))"
VEH = "C(VEH_GRP, Treatment('1'))"

FORMULAS = {
    "M0": "MULTI_FATAL ~ 1",
    "M1": "MULTI_FATAL ~ RURAL",
    "M2": f"MULTI_FATAL ~ RURAL + {VEH} + {LIGHT} + WEEKEND * NIGHT + {COLL}",
}
FORMULAS["M3"] = FORMULAS["M2"] + f" + {OCC} + NONOCC_INV"
FORMULAS["M4"] = FORMULAS["M3"] + f" + RURAL:{LIGHT}"
STEP_NOTE = {
    "M0": "intercept only (baseline)",
    "M1": "+ rural",
    "M2": "+ vehicles, lighting, weekend x night, collision type",
    "M3": "+ occupants, pedestrian/cyclist involved (people at risk)",
    "M4": "+ rural x lighting interaction",
}


def fit_cluster(formula, data):
    return smf.logit(formula, data=data).fit(
        disp=False, maxiter=300,
        cov_type="cluster", cov_kwds={"groups": data["STATE"].to_numpy()})


def fit_plain(formula, data):
    return smf.logit(formula, data=data).fit(disp=False, maxiter=300)


def pretty(term):
    """Readable label for a patsy term name."""
    t = term
    for a, b in [(f"{LIGHT}[T.", "Light: "), (f"{COLL}[T.", "Collision: "),
                 (f"{OCC}[T.", "Occupants: "), (f"{VEH}[T.", "Vehicles: ")]:
        if t.startswith(a):
            t = b + t[len(a):].rstrip("]")
        t = t.replace(a, b)
    t = t.replace("]", "")
    t = t.replace("RURAL:Light: ", "Rural x Light: ")
    return {"RURAL": "Rural (vs urban)", "WEEKEND": "Weekend", "NIGHT": "Night",
            "WEEKEND:NIGHT": "Weekend x Night", "NONOCC_INV": "Pedestrian/cyclist involved"
            }.get(t, t)


# ================================================================ fit M0-M4
log("\n--- Model fits (cluster-robust SE by STATE) ---")
fits, plain = {}, {}
coef_rows, comp_rows = [], []
for name, formula in FORMULAS.items():
    res = fit_cluster(formula, df)
    pl = fit_plain(formula, df)
    assert int(res.nobs) == n, f"{name} used {int(res.nobs)} rows, expected {n}"
    fits[name], plain[name] = res, pl
    converged = bool(res.mle_retvals["converged"]) and bool(pl.mle_retvals["converged"])
    ci = res.conf_int()
    for term in res.params.index:
        coef_rows.append({
            "model": name, "term": term, "label": pretty(term),
            "coef": res.params[term], "se_cluster": res.bse[term], "z": res.tvalues[term],
            "p_value": res.pvalues[term], "OR": np.exp(res.params[term]),
            "OR_ci_low": np.exp(ci.loc[term, 0]), "OR_ci_high": np.exp(ci.loc[term, 1]),
        })
    mcf = 1 - res.llf / res.llnull
    mcf = 0.0 if abs(mcf) < 1e-8 else mcf
    comp_rows.append({
        "model": name, "step": STEP_NOTE[name], "formula": formula, "n": int(res.nobs),
        "events": events, "k_params": len(res.params), "log_likelihood": res.llf,
        "AIC": res.aic, "BIC": res.bic, "mcfadden_r2": mcf, "converged": converged,
        "n_clusters": df.STATE.nunique(), "cov_type": "cluster (STATE)",
    })
    log(f"{name}: k = {len(res.params):>2}  log-lik = {res.llf:10.3f}  AIC = {res.aic:9.2f}  "
        f"BIC = {res.bic:9.2f}  McFadden R2 = {mcf:.4f}  converged = {converged}")

coef = pd.DataFrame(coef_rows)
comp = pd.DataFrame(comp_rows)
coef[coef.model.isin(["M0", "M1"])].drop(columns="label").to_csv(COEF01, index=False)
coef.to_csv(COEF_ALL, index=False)
comp.to_csv(COMPARISON, index=False)

# T8 key results (kept so the T8 Registry numbers stay reproducible)
p_base = 1 / (1 + np.exp(-fits["M0"].params["Intercept"]))
r1 = coef[(coef.model == "M1") & (coef.term == "RURAL")].iloc[0]
t = pd.crosstab(df.RURAL, df.MULTI_FATAL)
or_2x2 = (t.loc[1, 1] * t.loc[0, 0]) / (t.loc[1, 0] * t.loc[0, 1])
assert np.isclose(or_2x2, r1.OR)
log(f"\nM0 baseline P(2+ deaths) = {p_base:.4f};  M1 rural OR = {r1.OR:.3f} "
    f"[{r1.OR_ci_low:.3f}, {r1.OR_ci_high:.3f}] (equals 2x2 OR {or_2x2:.4f}: PASS)")


# ================================================================ LR tests (non-robust)
log("\n--- Likelihood-ratio tests (ordinary fits, same rows) ---")
lr_rows = []
for small, big in [("M0", "M1"), ("M1", "M2"), ("M2", "M3"), ("M3", "M4")]:
    lr = 2 * (plain[big].llf - plain[small].llf)
    ddf = len(plain[big].params) - len(plain[small].params)
    p = stats.chi2.sf(lr, ddf)
    lr_rows.append({"comparison": f"{small} vs {big}", "added": STEP_NOTE[big],
                    "LR_stat": lr, "df": ddf, "p_value": p,
                    "delta_AIC": plain[big].aic - plain[small].aic,
                    "delta_BIC": plain[big].bic - plain[small].bic})
    p_txt = "< 1e-300" if p == 0 else f"{p:.3g}"
    log(f"{small} vs {big}: LR = {lr:9.2f}, df = {ddf:>2}, p = {p_txt}   "
        f"dAIC = {plain[big].aic - plain[small].aic:8.2f}  dBIC = {plain[big].bic - plain[small].bic:8.2f}")
lr_df = pd.DataFrame(lr_rows)
lr_df.to_csv(LR_TESTS, index=False)


# ================================================================ final model rule
m34 = lr_df[lr_df.comparison == "M3 vs M4"].iloc[0]
bic3, bic4 = fits["M3"].bic, fits["M4"].bic
choose_m4 = (bic4 < bic3) and (m34.p_value < 0.05)
FINAL = "M4" if choose_m4 else "M3"
rule = ("Final model rule (fixed in the plan before fitting): use M3 unless M4 has lower BIC "
        "AND the M3 vs M4 LR test has p < 0.05.")
decision = (f"M4 BIC = {bic4:.2f} vs M3 BIC = {bic3:.2f} ({'lower' if bic4 < bic3 else 'not lower'}); "
            f"LR p = {m34.p_value:.3g} ({'< 0.05' if m34.p_value < 0.05 else '>= 0.05'}) "
            f"-> final model = {FINAL}")
log("\n" + rule)
log(decision)
fits[FINAL].save(str(FINAL_PICKLE), remove_data=False)
FINAL_FORMULA.write_text(FORMULAS[FINAL] + "\n")
log(f"Saved {FINAL_PICKLE.relative_to(ROOT)} and {FINAL_FORMULA.relative_to(ROOT)}")


# ================================================================ rural OR across models
rows = []
for name in ["M1", "M2", "M3", "M4"]:
    r = coef[(coef.model == name) & (coef.term == "RURAL")].iloc[0]
    rows.append({"model": name, "step": STEP_NOTE[name], "rural_OR": r.OR,
                 "ci_low": r.OR_ci_low, "ci_high": r.OR_ci_high, "p_value": r.p_value,
                 "note": "rural OR in Daylight only (interaction model)" if name == "M4" else ""})
rural = pd.DataFrame(rows)
rural.to_csv(RURAL_OR, index=False)
log("\n--- Rural OR by model (cluster-robust 95% CI) ---")
for _, r in rural.iterrows():
    log(f"{r.model}: {r.rural_OR:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]  {r.step} {r.note}")
pct_m1 = (rural.loc[0, "rural_OR"] - 1)
pct_f = (rural.set_index("model").loc[FINAL if FINAL == "M3" else "M3", "rural_OR"] - 1)
log(f"Excess odds explained by controls (M1 -> M3): {pct_m1:.1%} -> {pct_f:.1%} "
    f"({1 - pct_f / pct_m1:.0%} of the excess odds)")


# ================================================================ diagnostics
TERM_LABEL = {VEH: "Vehicles", LIGHT: "Lighting", COLL: "Collision type",
              OCC: "Occupants", "C(ROAD, Treatment('Arterial'))": "ROAD (road type)"}


def gvif_table(formula, data):
    """Generalized VIF per term (Fox & Monette 1992); GVIF^(1/(2df)) comparable to sqrt(VIF)."""
    m = smf.logit(formula, data=data)
    X = pd.DataFrame(m.exog, columns=m.exog_names).drop(columns="Intercept")
    R = np.corrcoef(X.to_numpy(), rowvar=False)
    out = []
    det_R = np.linalg.det(R)
    cols = list(X.columns)
    # group dummy columns into their term: the part of the column name before "[T."
    groups = {}
    for c in cols:
        groups.setdefault(c.split("[T.")[0] if "[T." in c else c, []).append(c)
    for term_name, members in groups.items():
        idx = [cols.index(c) for c in members]
        rest = [i for i in range(len(cols)) if i not in idx]
        g = np.linalg.det(R[np.ix_(idx, idx)]) * np.linalg.det(R[np.ix_(rest, rest)]) / det_R
        k = len(idx)
        out.append({"term": TERM_LABEL.get(term_name, pretty(term_name)), "df": k, "GVIF": g,
                    "GVIF_adj": g ** (1 / (2 * k)), "VIF_equiv": (g ** (1 / (2 * k))) ** 2})
    return pd.DataFrame(out)

d_lines = ["T11 diagnostics", "=" * 60, ""]
d_lines.append("Convergence:")
for _, r in comp.iterrows():
    d_lines.append(f"  {r.model}: converged = {r.converged}")
d_lines.append("")
d_lines.append("Generalized VIF for M3 (VIF_equiv = GVIF^(1/(2df)) squared; flag >= 5).")
d_lines.append("WEEKEND, NIGHT and WEEKEND:NIGHT are expected to be correlated by construction.")
gv = gvif_table(FORMULAS["M3"], df)
for _, r in gv.iterrows():
    flag = "  <-- high" if r.VIF_equiv >= 5 else ""
    d_lines.append(f"  {r.term:<34} df = {int(r.df)}  GVIF = {r.GVIF:7.3f}  "
                   f"VIF_equiv = {r.VIF_equiv:6.3f}{flag}")
gv_main = gv[~gv.term.isin(["Weekend", "Night", "Weekend x Night"])]
d_lines.append(f"  Max VIF_equiv excluding the weekend x night terms = {gv_main.VIF_equiv.max():.3f}")
d_lines.append("")
d_lines.append("Outcome events per category level (flag < 10):")
d_lines += ["  " + s for s in events_lines]
d_lines.append("")
d_lines.append("Odds ratios with CI ratio (high / low) > 20 (unstable estimate):")
wide = coef[(coef.OR_ci_high / coef.OR_ci_low > 20)]
d_lines += ([f"  {r.model} {r.label}: OR {r.OR:.2f} [{r.OR_ci_low:.2f}, {r.OR_ci_high:.2f}]"
             for _, r in wide.iterrows()] or ["  none"])
d_lines.append("")
d_lines.append(rule)
d_lines.append(decision)


# ================================================================ optional M3b (ROAD)
road_rows = df[df.ROAD.notna()].reset_index(drop=True)
f3b = FORMULAS["M3"] + " + C(ROAD, Treatment('Arterial'))"
gv_b = gvif_table(f3b, road_rows)
max_vif_b = gv_b[~gv_b.term.isin(["Weekend", "Night", "Weekend x Night"])].VIF_equiv.max()
d_lines.append("")
d_lines.append(f"Optional M3b = M3 + ROAD. ROAD is missing for {n - len(road_rows)} model rows, "
               "so M3b cannot use the same rows as M0-M4.")
d_lines.append(f"It is fitted only as a sensitivity check on the {len(road_rows)} rows with ROAD, "
               "next to M3 refitted on those same rows. It is not a candidate final model.")
road_vif = gv_b[gv_b.term == "ROAD (road type)"].VIF_equiv.iloc[0]
d_lines.append(f"ROAD VIF_equiv = {road_vif:.3f}; max VIF_equiv (excl. weekend x night) = {max_vif_b:.3f}")
if max_vif_b < 5:
    m3_sub = fit_cluster(FORMULAS["M3"], road_rows)
    m3b = fit_cluster(f3b, road_rows)
    lr_b = 2 * (fit_plain(f3b, road_rows).llf - fit_plain(FORMULAS["M3"], road_rows).llf)
    df_b = len(m3b.params) - len(m3_sub.params)
    rows_b = []
    for nm, rr in [("M3 (ROAD rows)", m3_sub), ("M3b = M3 + ROAD", m3b)]:
        ci = rr.conf_int().loc["RURAL"]
        rows_b.append({"model": nm, "n": int(rr.nobs), "rural_OR": np.exp(rr.params["RURAL"]),
                       "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
                       "AIC": rr.aic, "BIC": rr.bic,
                       "LR_vs_M3_same_rows": lr_b if "M3b" in nm else np.nan,
                       "LR_df": df_b if "M3b" in nm else np.nan,
                       "LR_p": stats.chi2.sf(lr_b, df_b) if "M3b" in nm else np.nan})
    pd.DataFrame(rows_b).to_csv(M3B, index=False)
    for r in rows_b:
        d_lines.append(f"  {r['model']}: n = {r['n']}, rural OR = {r['rural_OR']:.3f} "
                       f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}], BIC = {r['BIC']:.2f}")
    d_lines.append(f"  LR M3 vs M3b = {lr_b:.2f}, df = {df_b}, p = {stats.chi2.sf(lr_b, df_b):.3g}")
else:
    d_lines.append("  VIF >= 5: M3b not fitted (road type too collinear with rural).")
DIAG.write_text("\n".join(d_lines) + "\n")
log("\n" + "\n".join(d_lines[d_lines.index("Generalized VIF for M3 (VIF_equiv = GVIF^(1/(2df)) squared; flag >= 5)."):]))


# ================================================================ forest plot (final model)
fc = coef[(coef.model == FINAL) & (coef.term != "Intercept")].copy()
order = ["Rural (vs urban)"] + [l for l in fc.label if l != "Rural (vs urban)"]
fc["label"] = pd.Categorical(fc.label, categories=order, ordered=True)
fc = fc.sort_values("label").reset_index(drop=True)
fc[["model", "term", "label", "OR", "OR_ci_low", "OR_ci_high", "p_value"]].to_csv(FOREST_CSV, index=False)

rural_f = fc[fc.label == "Rural (vs urban)"].iloc[0]
head_on = fc[fc.label == "Collision: Head-on"].iloc[0]
occ6 = fc[fc.label == "Occupants: 6+"].iloc[0]
coll_max = fc[fc.label.astype(str).str.startswith("Collision:")].sort_values("OR").iloc[-1]
assert coll_max.label == "Collision: Head-on", "title claim no longer true - edit the title"
title = (f"After adjustment, rural fatal crashes still have {rural_f.OR:.2f} times the odds of "
         f"2+ deaths;\nmore occupants raise the odds most (6+: OR {occ6.OR:.0f}),\n"
         f"and head-on is the riskiest collision type (OR {head_on.OR:.2f})")
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(10, 0.42 * len(fc) + 1.8))
y = np.arange(len(fc))[::-1]
ax.errorbar(fc.OR, y, xerr=[fc.OR - fc.OR_ci_low, fc.OR_ci_high - fc.OR],
            fmt="o", color="black", ecolor="0.35", capsize=3, markersize=5)
ax.axvline(1, color="0.5", linestyle="--", linewidth=1)
ax.set_xscale("log")
ticks = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]
ax.set_xticks(ticks)
ax.set_xticklabels([f"{t:g}" for t in ticks])
ax.minorticks_off()
ax.set_xlim(0.25, fc.OR_ci_high.max() * 2.2)
ax.set_yticks(y)
ax.set_yticklabels(fc.label.astype(str))
ax.set_xlabel("Adjusted odds ratio of 2+ deaths (log scale), 95% CI clustered by state")
ax.set_title(title, fontsize=12, loc="left")
for yi, (_, r) in zip(y, fc.iterrows()):
    ax.text(r.OR_ci_high * 1.08, yi, f"{r.OR:.2f}" if r.OR < 10 else f"{r.OR:.0f}",
            va="center", fontsize=9.5, color="0.2")
ax.grid(axis="x", color="0.9", linewidth=0.8)
ax.set_axisbelow(True)
fig.text(0.01, 0.005, f"Model {FINAL}, n = {n:,} fatal crashes (FARS 2024). Reference: urban, "
         "daylight, 1 vehicle, 0-1 occupants, no MV collision. Association, not causation.",
         fontsize=9, color="0.3")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FOREST_PNG, dpi=300)
plt.close(fig)
log(f"\nFigure title: {title.replace(chr(10), ' ')}")
log(f"Saved {FOREST_PNG.relative_to(ROOT)} and {FOREST_CSV.relative_to(ROOT)}")

for p in [COEF01, COEF_ALL, COMPARISON, LR_TESTS, DIAG, RURAL_OR, FINAL_PICKLE, FINAL_FORMULA]:
    assert p.exists(), p
SUMMARY.write_text("\n".join(lines) + "\n")
print(f"Saved {SUMMARY.relative_to(ROOT)}")
