"""Task T10: analyze lighting condition and multiple-fatality severity.

Run from the project root:
    python src/06_h3_lighting.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import logit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(501)
ALPHA = 0.05
LIGHT_LEVELS = ["Daylight", "Dark-Unlit", "Dark-Lit", "Dawn/Dusk"]
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "fars_clean.csv"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
REPORT = ROOT / "report" / "sections" / "T10.md"
N_TOTAL_EXPECTED = 36297
N_LIGHT_MISSING_EXPECTED = 708


def fail(message):
    raise RuntimeError(message)


def wilson(events, n):
    low, high = proportion_confint(events, n, alpha=ALPHA, method="wilson")
    return float(low), float(high)


def result_row(test, n, statistic=np.nan, df=np.nan, p_value=np.nan,
               effect_name="", effect=np.nan, ci_low=np.nan, ci_high=np.nan,
               primary=False, detail=""):
    return {
        "hypothesis": "H3",
        "test": test,
        "primary": primary,
        "n": n,
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "effect_name": effect_name,
        "effect": effect,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "detail": detail,
    }


def light_rate_rows(data, area_name):
    rows = []
    for light in LIGHT_LEVELS:
        group = data[data["LIGHT"] == light]
        n = len(group)
        events = int(group["MULTI_FATAL"].sum())
        rate = events / n
        low, high = wilson(events, n)
        rows.append(
            {
                "area": area_name,
                "LIGHT": light,
                "n": n,
                "multi_fatal_events": events,
                "multi_fatal_pct": 100 * rate,
                "wilson_ci_low_pct": 100 * low,
                "wilson_ci_high_pct": 100 * high,
                "FATALS_one_death_pct": 100 * group["FATALS"].eq(1).mean(),
                "FATALS_mean": group["FATALS"].mean(),
                "FATALS_variance": group["FATALS"].var(ddof=1),
            }
        )
    return rows


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Cleaned FARS data not found: {DATA}")
    required = [
        "ST_CASE", "STATE", "MULTI_FATAL", "FATALS", "LIGHT", "RURAL", "AREA",
    ]
    df = pd.read_csv(DATA, low_memory=False, dtype={"LIGHT": "string", "AREA": "string"})
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        fail(f"Required columns are missing: {missing_columns}")
    if len(df) != N_TOTAL_EXPECTED:
        fail(f"Expected {N_TOTAL_EXPECTED} rows; found {len(df)}.")
    if not df["ST_CASE"].is_unique:
        fail("ST_CASE is not unique.")
    if df["MULTI_FATAL"].isna().any() or not set(df["MULTI_FATAL"].unique()) <= {0, 1}:
        fail("MULTI_FATAL must contain only 0/1 and no missing values.")
    if not (df["MULTI_FATAL"] == (df["FATALS"] >= 2).astype(int)).all():
        fail("MULTI_FATAL does not equal FATALS >= 2.")

    n_excluded = int(df["LIGHT"].isna().sum())
    if n_excluded != N_LIGHT_MISSING_EXPECTED:
        fail(
            f"Expected {N_LIGHT_MISSING_EXPECTED} rows missing LIGHT; found {n_excluded}."
        )
    analysis = df[df["LIGHT"].notna()].copy()
    if set(analysis["LIGHT"].unique()) != set(LIGHT_LEVELS):
        fail(f"Unexpected LIGHT levels: {sorted(analysis['LIGHT'].unique())}")
    n_primary = len(analysis)
    if n_primary != N_TOTAL_EXPECTED - N_LIGHT_MISSING_EXPECTED:
        fail(f"Expected n={N_TOTAL_EXPECTED - N_LIGHT_MISSING_EXPECTED}; found {n_primary}.")
    if analysis["MULTI_FATAL"].isna().any():
        fail("MULTI_FATAL is missing in the H3 analysis rows.")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    fatal_one_overall = float(analysis["FATALS"].eq(1).mean())
    fatal_groups = {
        light: analysis.loc[analysis["LIGHT"] == light, "FATALS"].to_numpy()
        for light in LIGHT_LEVELS
    }
    fatal_one_by_light = {
        light: float(np.mean(values == 1))
        for light, values in fatal_groups.items()
    }
    levene_stat, levene_p = stats.levene(
        *fatal_groups.values(), center="median"
    )
    classical_anova = stats.f_oneway(*fatal_groups.values())
    welch = anova_oneway(list(fatal_groups.values()), use_var="unequal")
    kruskal = stats.kruskal(*fatal_groups.values())

    counts = pd.crosstab(analysis["LIGHT"], analysis["MULTI_FATAL"]).reindex(
        index=LIGHT_LEVELS, columns=[0, 1], fill_value=0
    )
    chi2, p_chi2, dof, expected = stats.chi2_contingency(
        counts.to_numpy(), correction=False
    )
    cramers_v = float(np.sqrt(chi2 / n_primary))
    expected_ok = bool((expected > 5).all())
    if not expected_ok:
        fail(f"H3 chi-square has an expected cell count <= 5: {expected.min():.3f}.")

    overall_rows = light_rate_rows(analysis, "All")
    area_analysis = analysis[analysis["AREA"].notna()].copy()
    for area in ["Rural", "Urban"]:
        if not ((area_analysis["AREA"] == area) == (area_analysis["RURAL"] == (1 if area == "Rural" else 0))).all():
            fail(f"AREA and RURAL disagree for {area}.")
    area_rows = []
    for area in ["Rural", "Urban"]:
        area_rows.extend(light_rate_rows(area_analysis[area_analysis["AREA"] == area], area))
    rates = pd.DataFrame(overall_rows + area_rows)

    daylight_events = int(counts.loc["Daylight", 1])
    daylight_n = int(counts.loc["Daylight"].sum())
    pairwise_rows = []
    pairwise_p = []
    pairwise_meta = []
    for light in LIGHT_LEVELS[1:]:
        level_events = int(counts.loc[light, 1])
        level_n = int(counts.loc[light].sum())
        pair_table = np.array(
            [
                [level_events, level_n - level_events],
                [daylight_events, daylight_n - daylight_events],
            ]
        )
        pair_chi2, pair_p, pair_df, _ = stats.chi2_contingency(
            pair_table, correction=False
        )
        diff = level_events / level_n - daylight_events / daylight_n
        diff_low, diff_high = confint_proportions_2indep(
            level_events,
            level_n,
            daylight_events,
            daylight_n,
            method="newcomb",
            compare="diff",
            alpha=ALPHA,
        )
        pairwise_p.append(pair_p)
        pairwise_meta.append(
            (light, level_events, level_n, pair_chi2, pair_df, pair_p, diff, diff_low, diff_high)
        )
    adjusted = multipletests(pairwise_p, alpha=ALPHA, method="holm")
    for meta, p_holm, reject in zip(pairwise_meta, adjusted[1], adjusted[0]):
        light, events, n, pair_chi2, pair_df, p, diff, diff_low, diff_high = meta
        pairwise_rows.append(
            result_row(
                f"Pairwise Pearson chi-square: {light} vs Daylight (Holm-adjusted)",
                n + daylight_n,
                pair_chi2,
                pair_df,
                p_holm,
                f"risk difference {light} - Daylight (Newcombe 95% CI); unadjusted p={p:.6g}",
                diff,
                diff_low,
                diff_high,
                detail=f"Holm reject at alpha 0.05: {bool(reject)}",
            )
        )

    adjusted_data = analysis[analysis["RURAL"].notna()].copy()
    if adjusted_data["RURAL"].nunique() != 2:
        fail("RURAL must have both 0 and 1 levels in the adjusted H3 analysis.")
    formula_reduced = "MULTI_FATAL ~ RURAL"
    formula_full = "MULTI_FATAL ~ C(LIGHT, Treatment(reference='Daylight')) + RURAL"
    reduced = logit(formula_reduced, data=adjusted_data).fit(disp=False)
    full_unclustered = logit(formula_full, data=adjusted_data).fit(disp=False)
    full_clustered = logit(formula_full, data=adjusted_data).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": adjusted_data["STATE"]},
    )
    lr_stat = 2 * (full_unclustered.llf - reduced.llf)
    lr_df = int(full_unclustered.df_model - reduced.df_model)
    lr_p = float(stats.chi2.sf(lr_stat, lr_df))
    if lr_stat < -1e-8:
        fail(f"Nested H3 model likelihood decreased (LR statistic={lr_stat:.6g}).")

    result_rows = [
        result_row(
            "Pearson chi-square LIGHT x MULTI_FATAL (primary)",
            n_primary,
            chi2,
            dof,
            p_chi2,
            "Cramer's V",
            cramers_v,
            primary=True,
            detail=f"minimum expected count={expected.min():.2f}; all expected counts > 5={expected_ok}",
        ),
        result_row(
            "One-way ANOVA FATALS by LIGHT (continuity; assumptions not met)",
            n_primary,
            classical_anova.statistic,
            f"{len(LIGHT_LEVELS) - 1}, {n_primary - len(LIGHT_LEVELS)}",
            classical_anova.pvalue,
            "FATALS == 1 overall",
            fatal_one_overall,
            detail="group FATALS == 1 proportions: "
            + "; ".join(f"{light}={fatal_one_by_light[light]:.4f}" for light in LIGHT_LEVELS),
        ),
        result_row(
            "Welch ANOVA FATALS by LIGHT (continuity; assumptions not met)",
            n_primary,
            welch.statistic,
            f"{float(welch.df[0]):.2f}, {float(welch.df[1]):.2f}",
            welch.pvalue,
            "FATALS == 1 overall",
            fatal_one_overall,
            detail=f"Welch numerator/denominator df={float(welch.df[0]):.2f}/{float(welch.df[1]):.2f}",
        ),
        result_row(
            "Levene test for unequal FATALS variances (median-centered)",
            n_primary,
            levene_stat,
            f"{len(LIGHT_LEVELS) - 1}, {n_primary - len(LIGHT_LEVELS)}",
            levene_p,
            "center",
            "median",
        ),
        result_row(
            "Kruskal-Wallis FATALS by LIGHT (continuity)",
            n_primary,
            kruskal.statistic,
            len(LIGHT_LEVELS) - 1,
            kruskal.pvalue,
            "FATALS == 1 overall",
            fatal_one_overall,
        ),
        result_row(
            "Likelihood-ratio test for LIGHT adjusted for RURAL",
            len(adjusted_data),
            lr_stat,
            lr_df,
            lr_p,
            "Full model formula",
            detail=formula_full,
        ),
    ] + pairwise_rows

    z_975 = stats.norm.ppf(0.975)
    for term in full_clustered.params.index:
        if term == "Intercept":
            continue
        coef = float(full_clustered.params[term])
        robust_se = float(full_clustered.bse[term])
        ci_low = coef - z_975 * robust_se
        ci_high = coef + z_975 * robust_se
        result_rows.append(
            result_row(
                f"Cluster-robust adjusted OR: {term}",
                len(adjusted_data),
                p_value=float(full_clustered.pvalues[term]),
                effect_name="adjusted odds ratio (95% cluster-robust CI)",
                effect=float(np.exp(coef)),
                ci_low=float(np.exp(ci_low)),
                ci_high=float(np.exp(ci_high)),
                detail=f"coef={coef:.6g}; robust SE={robust_se:.6g}; p={full_clustered.pvalues[term]:.6g}; clusters={adjusted_data['STATE'].nunique()}",
            )
        )

    h3_result = pd.DataFrame(result_rows)
    h3_result.to_csv(TABLES / "h3_result.csv", index=False)
    rates.to_csv(TABLES / "h3_rates.csv", index=False)

    rates_area = rates[rates["area"].isin(["Rural", "Urban"])]
    rural_rates = rates_area[rates_area["area"] == "Rural"].set_index("LIGHT")["multi_fatal_pct"]
    urban_rates = rates_area[rates_area["area"] == "Urban"].set_index("LIGHT")["multi_fatal_pct"]
    higher_n = sum(rural_rates[level] > urban_rates[level] for level in LIGHT_LEVELS)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(LIGHT_LEVELS))
    offsets = {"Rural": -0.07, "Urban": 0.07}
    style = {"Rural": ("black", "o", "-"), "Urban": ("0.45", "s", "--")}
    for area in ["Rural", "Urban"]:
        area_data = rates_area[rates_area["area"] == area].set_index("LIGHT").reindex(LIGHT_LEVELS)
        values = area_data["multi_fatal_pct"].to_numpy()
        low = values - area_data["wilson_ci_low_pct"].to_numpy()
        high = area_data["wilson_ci_high_pct"].to_numpy() - values
        color, marker, linestyle = style[area]
        ax.errorbar(
            x + offsets[area],
            values,
            yerr=np.vstack([low, high]),
            marker=marker,
            linestyle=linestyle,
            color=color,
            capsize=3,
            label=area,
        )
    ax.set(
        xlabel="Lighting condition (LIGHT)",
        ylabel="Fatal crashes with 2+ deaths (%)",
        title=f"Rural 2+ death share was higher than urban in {higher_n} of 4 lighting groups",
    )
    ax.set_xticks(x, LIGHT_LEVELS)
    ax.legend(title="AREA", frameon=False)
    ax.text(
        0.99,
        0.98,
        "Wilson 95% confidence intervals; FARS 2024",
        ha="right",
        va="top",
        transform=ax.transAxes,
        color="0.35",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "h3_light_by_area.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    rural_diff_levels = [
        level for level in LIGHT_LEVELS if rural_rates[level] > urban_rates[level]
    ]
    rural_comparison = (
        "all four" if len(rural_diff_levels) == len(LIGHT_LEVELS)
        else f"{len(rural_diff_levels)} of four"
    )
    report = (
        f"Lighting condition may be related to the severity of fatal crashes, but the proposal's "
        f"ANOVA on FATALS is a weak primary test: {100 * fatal_one_overall:.1f}% of the "
        f"{n_primary:,} crashes with known LIGHT had one death, and group means/variances differ. "
        f"The median-centered Levene test gave statistic {levene_stat:.2f} (p={levene_p:.3g}). "
        f"We retain classical ANOVA, Welch ANOVA, and Kruskal-Wallis only for continuity; the "
        f"primary analysis uses a chi-square test of LIGHT by MULTI_FATAL, a binary severity outcome. "
        f"The chi-square was {chi2:.2f} with {dof} degrees of freedom (p={p_chi2:.3g}); "
        f"Cramer's V was {cramers_v:.3f}. MULTI_FATAL rates ranged from "
        f"{rates[rates.area.eq('All')]['multi_fatal_pct'].min():.2f}% to "
        f"{rates[rates.area.eq('All')]['multi_fatal_pct'].max():.2f}% across lighting groups, "
        f"with Wilson 95% intervals reported in h3_rates.csv. Pairwise comparisons against Daylight "
        f"use Holm-adjusted chi-square p-values. Rural rates exceeded urban rates in "
        f"{rural_comparison} lighting groups; this is descriptive, not an adjusted "
        f"causal comparison. In the complete-case model with known RURAL status (n={len(adjusted_data):,}), "
        f"the likelihood-ratio test for adding LIGHT to RURAL gave LR={lr_stat:.2f}, "
        f"df={lr_df}, p={lr_p:.3g}; adjusted odds ratios use state-clustered standard errors. "
        f"Group-level one-death percentages, FATALS means and variances, rate confidence intervals, "
        f"and Holm-adjusted daylight comparisons are saved in the tables for review. The four lighting "
        f"groups are Daylight, Dark-Unlit, Dark-Lit, and Dawn/Dusk; the tables preserve counts and "
        f"intervals for each area and group. These findings "
        f"apply only to fatal crashes and do not estimate exposure-based crash risk."
    )
    word_count = len(report.split())
    if not 200 <= word_count <= 250:
        fail(f"T10 report must contain 200-250 words; generated {word_count}.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report + "\n", encoding="utf-8")

    print(f"Input n={len(df):,}; excluded for missing LIGHT={n_excluded}; primary n={n_primary:,}")
    print(f"LIGHT x MULTI_FATAL: chi2({dof})={chi2:.4f}, p={p_chi2:.4g}, Cramer's V={cramers_v:.4f}")
    print(f"Adjusted LR test: LR({lr_df})={lr_stat:.4f}, p={lr_p:.4g}; n={len(adjusted_data):,}")
    print(f"One death overall={100 * fatal_one_overall:.2f}%; Levene p={levene_p:.4g}")
    print(f"Saved outputs/tables/h3_result.csv, h3_rates.csv, outputs/figures/h3_light_by_area.png")
    print(f"Saved report/sections/T10.md ({word_count} words)")


if __name__ == "__main__":
    main()
