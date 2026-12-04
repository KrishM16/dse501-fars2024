"""
10_prediction.py  -  Task T14: quantified predictions with 95% CIs (H5)

Run from the project root (after 09_logistic_model.py):
    python src/10_prediction.py

Input : outputs/model/final_model.pickle (statsmodels, cluster-robust by STATE)
        outputs/model/final_model_formula.txt
        outputs/model/model_data.csv
Output: outputs/tables/prediction_profiles.csv       (6 rows: 3 profiles x rural/urban)
        outputs/tables/prediction_profile_diffs.csv  (rural - urban per profile, delta-method CI)
        outputs/tables/rural_effect_probability.csv  (average marginal effect of RURAL, 2 methods)
        outputs/figures/prediction_profiles_ci.png + .csv
        outputs/logs/prediction_log.txt

Predicted probabilities use the final model's cluster-robust covariance (get_prediction).
The average rural effect is reported two ways: statsmodels get_margeff (discrete change,
delta method, cluster covariance) and a cluster bootstrap by STATE (500 resamples, seed 501).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.iolib.smpickle import load_pickle
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 501
N_BOOT = 500
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs" / "model"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
LOG_DIR = ROOT / "outputs" / "logs"
for p in (TAB_DIR, FIG_DIR, LOG_DIR):
    p.mkdir(parents=True, exist_ok=True)

PICKLE = MODEL_DIR / "final_model.pickle"
FORMULA = (MODEL_DIR / "final_model_formula.txt").read_text().strip()
PROFILES_CSV = TAB_DIR / "prediction_profiles.csv"
DIFFS_CSV = TAB_DIR / "prediction_profile_diffs.csv"
RURAL_CSV = TAB_DIR / "rural_effect_probability.csv"
FIG = FIG_DIR / "prediction_profiles_ci.png"
FIG_CSV = FIG_DIR / "prediction_profiles_ci.csv"
LOG = LOG_DIR / "prediction_log.txt"

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

assert PICKLE.exists(), "Run src/09_logistic_model.py first (final_model.pickle is not in git)"
res = load_pickle(str(PICKLE))
data = pd.read_csv(MODEL_DIR / "model_data.csv", dtype={"VEH_GRP": str, "OCC_GRP": str})
log(f"Final model formula: {FORMULA}")
log(f"Covariance type: {res.cov_type}   n = {int(res.nobs)}   model rows = {len(data)}")
assert int(res.nobs) == len(data)
assert "RURAL:" not in FORMULA and "ROAD" not in FORMULA, \
    "Final model has interaction/ROAD terms: update the profiles to fill them"

# ---------------------------------------------------------------- 1. profiles
PROFILES = {
    "A": {"desc": "Single vehicle, no collision with another vehicle, 0-1 occupants, "
                  "daylight, weekday daytime",
          "short": "A: single vehicle,\n0-1 occupants, daylight",
          "vals": dict(VEH_GRP="1", COLL="No MV collision", OCC_GRP="0-1", NONOCC_INV=0,
                       LIGHT="Daylight", WEEKEND=0, NIGHT=0)},
    "B": {"desc": "Head-on, 2 vehicles, 3 occupants, dark and unlit, weekend night",
          "short": "B: head-on, 3 occupants,\ndark-unlit, weekend night",
          "vals": dict(VEH_GRP="2", COLL="Head-on", OCC_GRP="3", NONOCC_INV=0,
                       LIGHT="Dark-Unlit", WEEKEND=1, NIGHT=1)},
    "C": {"desc": "Angle, 2 vehicles, 2 occupants, dark but lit, weekday night",
          "short": "C: angle, 2 occupants,\ndark-lit, weekday night",
          "vals": dict(VEH_GRP="2", COLL="Angle", OCC_GRP="2", NONOCC_INV=0,
                       LIGHT="Dark-Lit", WEEKEND=0, NIGHT=1)},
}

rows = []
for key, prof in PROFILES.items():
    for area, rural in [("Rural", 1), ("Urban", 0)]:
        r = dict(prof["vals"], RURAL=rural, AREA=area, profile=key)
        m = data
        for c, v in prof["vals"].items():
            m = m[m[c] == v]
        m = m[m.RURAL == rural]
        r["n_matching"] = len(m)
        r["observed_multi_fatal"] = int(m.MULTI_FATAL.sum())
        rows.append(r)
prof_df = pd.DataFrame(rows)
log("\n--- Real crashes matching each profile (need >= 20) ---")
for _, r in prof_df.iterrows():
    flag = "" if r.n_matching >= 20 else "   <-- fewer than 20: change this profile"
    log(f"Profile {r.profile} {r.AREA:<5}: n = {r.n_matching:>5}  "
        f"(observed 2+ death crashes = {r.observed_multi_fatal}){flag}")
assert (prof_df.n_matching >= 20).all(), "a profile has fewer than 20 matching crashes"

# ---------------------------------------------------------------- 2. predictions + CI
pred = res.get_prediction(prof_df).summary_frame(alpha=0.05)
prof_df["p_hat"] = pred["predicted"].to_numpy()
prof_df["se"] = pred["se"].to_numpy()
prof_df["ci_low"] = pred["ci_lower"].to_numpy()
prof_df["ci_high"] = pred["ci_upper"].to_numpy()
prof_df["description"] = prof_df.profile.map({k: v["desc"] for k, v in PROFILES.items()})
prof_df["per_100"] = (prof_df.p_hat * 100).round(1)
prof_df["per_100_ci"] = [f"{lo * 100:.1f} to {hi * 100:.1f}"
                         for lo, hi in zip(prof_df.ci_low, prof_df.ci_high)]

# Rural - urban difference per profile, delta method with the cluster covariance
beta = res.params.to_numpy()
V = res.cov_params().to_numpy()

def exog_for(new_rows):
    """Design-matrix rows for new data, built with the same formula on data + new rows."""
    tmp = pd.concat([data, new_rows.assign(MULTI_FATAL=0, STATE=0)], ignore_index=True)
    m = smf.logit(FORMULA, data=tmp)
    assert list(m.exog_names) == list(res.params.index), "design columns differ from model"
    return m.exog[-len(new_rows):]

diff_rows = []
for key in PROFILES:
    pr = prof_df[(prof_df.profile == key) & (prof_df.RURAL == 1)].iloc[0]
    pu = prof_df[(prof_df.profile == key) & (prof_df.RURAL == 0)].iloc[0]
    two = prof_df[prof_df.profile == key].sort_values("RURAL", ascending=False)
    # exog for the two rows via the model's transform of new data
    ex = exog_for(two[list(PROFILES[key]["vals"]) + ["RURAL"]].reset_index(drop=True))
    p = 1 / (1 + np.exp(-(ex @ beta)))
    grad = p[0] * (1 - p[0]) * ex[0] - p[1] * (1 - p[1]) * ex[1]
    d = p[0] - p[1]
    se_d = float(np.sqrt(grad @ V @ grad))
    z = stats.norm.ppf(0.975)
    assert np.isclose(p[0], pr.p_hat) and np.isclose(p[1], pu.p_hat)
    diff_rows.append({"profile": key, "description": PROFILES[key]["desc"],
                      "p_rural": pr.p_hat, "p_urban": pu.p_hat,
                      "diff_rural_minus_urban": d, "se_delta": se_d,
                      "ci_low": d - z * se_d, "ci_high": d + z * se_d,
                      "ratio_rural_over_urban": pr.p_hat / pu.p_hat})
diffs = pd.DataFrame(diff_rows)
prof_df = prof_df.merge(diffs[["profile", "diff_rural_minus_urban"]], on="profile")

out_cols = ["profile", "AREA", "description", "n_matching", "observed_multi_fatal", "p_hat",
            "se", "ci_low", "ci_high", "per_100", "per_100_ci", "diff_rural_minus_urban",
            "VEH_GRP", "COLL", "OCC_GRP", "NONOCC_INV", "LIGHT", "WEEKEND", "NIGHT", "RURAL"]
prof_df[out_cols].to_csv(PROFILES_CSV, index=False)
diffs.to_csv(DIFFS_CSV, index=False)

log("\n--- Predicted P(2+ deaths) with 95% CI (cluster-robust) ---")
for _, r in prof_df.iterrows():
    log(f"Profile {r.profile} {r.AREA:<5}: p = {r.p_hat:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}]"
        f"  -> out of 100 crashes like this, about {r.p_hat * 100:.1f} would kill 2+ people "
        f"(95% CI {r.ci_low * 100:.1f} to {r.ci_high * 100:.1f})")
log("\n--- Rural minus urban, same profile (delta method) ---")
for _, r in diffs.iterrows():
    log(f"Profile {r.profile}: {r.diff_rural_minus_urban * 100:+.2f} pp "
        f"[{r.ci_low * 100:+.2f}, {r.ci_high * 100:+.2f}]  (rural/urban = {r.ratio_rural_over_urban:.2f})")

# ---------------------------------------------------------------- 3. average rural effect
me = res.get_margeff(at="overall", method="dydx", dummy=True)
mf = me.summary_frame()
r_me = mf.loc["RURAL"]
ame, ame_lo, ame_hi = r_me["dy/dx"], r_me["Conf. Int. Low"], r_me["Cont. Int. Hi."]
log(f"\n--- Average marginal effect of RURAL (get_margeff, dummy=True, cluster cov) ---")
log(f"AME = {ame * 100:.2f} pp  95% CI [{ame_lo * 100:.2f}, {ame_hi * 100:.2f}]  p = {r_me['Pr(>|z|)']:.3g}")

# Same quantity by counterfactual averaging + cluster bootstrap by STATE
def avg_diff(result, df):
    d1, d0 = df.copy(), df.copy()
    d1["RURAL"], d0["RURAL"] = 1, 0
    return float(np.mean(result.predict(d1)) - np.mean(result.predict(d0)))

point = avg_diff(res, data)

# Cluster bootstrap by STATE. The design matrices are built once (formula -> numpy), then
# whole states are resampled with replacement and the logit is refitted on the numpy rows.
import statsmodels.api as sm
y = data.MULTI_FATAL.to_numpy()
X = smf.logit(FORMULA, data=data).exog
X1 = smf.logit(FORMULA, data=data.assign(RURAL=1)).exog
X0 = smf.logit(FORMULA, data=data.assign(RURAL=0)).exog
assert np.allclose(np.mean(1 / (1 + np.exp(-(X1 @ res.params.to_numpy()))))
                   - np.mean(1 / (1 + np.exp(-(X0 @ res.params.to_numpy())))), point)
rng = np.random.default_rng(SEED)
state_rows = [np.flatnonzero(data.STATE.to_numpy() == s) for s in data.STATE.unique()]
start = res.params.to_numpy()
boots, failed = [], 0
for b in range(N_BOOT):
    pick = rng.integers(0, len(state_rows), size=len(state_rows))
    idx = np.concatenate([state_rows[i] for i in pick])
    try:
        fb = sm.Logit(y[idx], X[idx]).fit(disp=False, maxiter=100, start_params=start)
        if not fb.mle_retvals["converged"]:
            failed += 1
            continue
        bb = fb.params
        boots.append(float(np.mean(1 / (1 + np.exp(-(X1[idx] @ bb))))
                           - np.mean(1 / (1 + np.exp(-(X0[idx] @ bb))))))
    except Exception:
        failed += 1
boots = np.array(boots)
b_lo, b_hi = np.percentile(boots, [2.5, 97.5])
log(f"Counterfactual average (everyone rural - everyone urban) = {point * 100:.2f} pp")
log(f"Cluster bootstrap by STATE: {len(boots)} of {N_BOOT} resamples used ({failed} failed), "
    f"95% percentile CI [{b_lo * 100:.2f}, {b_hi * 100:.2f}] pp, bootstrap SE = {boots.std(ddof=1) * 100:.2f} pp")
baseline = float(np.mean(res.predict(data.assign(RURAL=0))))
log(f"Average predicted P(2+ deaths) if every crash were urban = {baseline * 100:.2f}%, "
    f"if every crash were rural = {(baseline + point) * 100:.2f}%")

pd.DataFrame([
    {"method": "get_margeff (discrete change, delta method, cluster-robust cov)",
     "effect_pp": ame * 100, "ci_low_pp": ame_lo * 100, "ci_high_pp": ame_hi * 100,
     "n_boot_used": np.nan, "seed": np.nan},
    {"method": f"counterfactual average, cluster bootstrap by STATE ({N_BOOT} resamples, percentile CI)",
     "effect_pp": point * 100, "ci_low_pp": b_lo * 100, "ci_high_pp": b_hi * 100,
     "n_boot_used": len(boots), "seed": SEED},
    {"method": "reference: average predicted probability if all urban (%)",
     "effect_pp": baseline * 100, "ci_low_pp": np.nan, "ci_high_pp": np.nan,
     "n_boot_used": np.nan, "seed": np.nan},
]).to_csv(RURAL_CSV, index=False)

# ---------------------------------------------------------------- 4. figure
fig_df = prof_df[["profile", "AREA", "p_hat", "ci_low", "ci_high", "n_matching"]].copy()
fig_df[["p_pct", "ci_low_pct", "ci_high_pct"]] = fig_df[["p_hat", "ci_low", "ci_high"]] * 100
fig_df.to_csv(FIG_CSV, index=False)

pB = prof_df[(prof_df.profile == "B")].set_index("AREA")
title = (f"A rural night head-on crash has about a {pB.loc['Rural', 'p_hat'] * 100:.0f}% chance "
         f"(95% CI {pB.loc['Rural', 'ci_low'] * 100:.0f} to {pB.loc['Rural', 'ci_high'] * 100:.0f}%) "
         f"of killing two or more people,\nvs {pB.loc['Urban', 'p_hat'] * 100:.0f}% for the same "
         f"crash in an urban area")
assert pB.loc["Rural", "p_hat"] > pB.loc["Urban", "p_hat"]

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(10, 5.8))
x = np.arange(len(PROFILES))
for off, area, marker, fill in [(-0.12, "Rural", "o", "black"), (0.12, "Urban", "s", "white")]:
    s = fig_df[fig_df.AREA == area].set_index("profile").loc[list(PROFILES)]
    ax.errorbar(x + off, s.p_pct, yerr=[s.p_pct - s.ci_low_pct, s.ci_high_pct - s.p_pct],
                fmt=marker, color="black", markerfacecolor=fill, ecolor="0.3",
                capsize=4, markersize=8, label=area)
    for xi, (_, r) in zip(x + off, s.iterrows()):
        ax.text(xi + 0.05, r.p_pct, f"{r.p_pct:.1f}%", va="center", fontsize=10.5, color="0.15")
ax.set_xlim(-0.5, len(PROFILES) - 0.35)
ax.set_xticks(x)
ax.set_xticklabels([v["short"] for v in PROFILES.values()])
ax.set_ylabel("Predicted chance of 2+ deaths (%), 95% CI")
ax.set_ylim(0, max(fig_df.ci_high_pct) * 1.12)
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
ax.set_title(title, fontsize=12, loc="left")
fig.text(0.01, 0.01, "Final model (M3), FARS 2024 fatal crashes; CIs use state-clustered "
         "standard errors. Probabilities are for a crash that is already fatal.",
         fontsize=9, color="0.3")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG, dpi=300)
plt.close(fig)
log(f"\nFigure title: {title.replace(chr(10), ' ')}")
log(f"Saved {PROFILES_CSV.relative_to(ROOT)}, {DIFFS_CSV.relative_to(ROOT)}, "
    f"{RURAL_CSV.relative_to(ROOT)}, {FIG.relative_to(ROOT)}, {FIG_CSV.relative_to(ROOT)}")
LOG.write_text("\n".join(lines) + "\n")
print(f"Saved {LOG.relative_to(ROOT)}")
