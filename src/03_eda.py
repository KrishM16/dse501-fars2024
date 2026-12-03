"""Exploratory data analysis for Task T6.

Run from the project root:
    python src/03_eda.py
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(501)
ALPHA = 0.05
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "fars_clean.csv"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
LOG = ROOT / "outputs" / "logs" / "eda_findings.txt"
REPORT = ROOT / "report" / "sections" / "T6.md"

CATEGORICAL_LEVELS = {
    "NIGHT": ["0", "1", "Missing"],
    "WEEKEND": ["0", "1"],
    "LIGHT": ["Daylight", "Dark-Unlit", "Dark-Lit", "Dawn/Dusk", "Missing"],
    "VEH_GRP": ["1", "2", "3+"],
    "OCC_GRP": ["0-1", "2", "3", "4-5", "6+"],
    "NONOCC_INV": ["0", "1"],
    "COLL": ["No MV collision", "Rear-end", "Head-on", "Angle", "Sideswipe/Other", "Missing"],
    "ROAD": ["Interstate/Freeway", "Arterial", "Collector", "Local", "Missing"],
    "WEATHER_GRP": ["Clear", "Cloudy", "Rain", "Snow/Sleet", "Fog/Other", "Missing"],
}
AREA_ORDER = ["Rural", "Urban"]
OCC_ORDER = ["0-1", "2", "3", "4-5", "6+"]
LIGHT_ORDER = ["Daylight", "Dark-Unlit", "Dark-Lit", "Dawn/Dusk"]


def fail(message):
    raise RuntimeError(message)


def require_columns(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        fail(f"Required columns missing from {DATA.name}: {missing}")


def wilson_interval(events, n):
    low, high = proportion_confint(events, n, alpha=ALPHA, method="wilson")
    return float(low), float(high)


def group_rate_table(df, group_column, levels, filter_missing=True):
    data = df.copy()
    if filter_missing:
        data = data[data[group_column].notna()]
    rows = []
    for group in AREA_ORDER:
        area_data = data[data["AREA"] == group]
        for level in levels:
            cell = area_data[area_data[group_column] == level]
            n = len(cell)
            events = int(cell["MULTI_FATAL"].sum())
            low, high = wilson_interval(events, n)
            rows.append(
                {
                    "area": group,
                    "group": level,
                    "n": n,
                    "multi_fatal_events": events,
                    "multi_fatal_pct": 100 * events / n if n else np.nan,
                    "wilson_ci_low_pct": 100 * low,
                    "wilson_ci_high_pct": 100 * high,
                }
            )
    return pd.DataFrame(rows)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def table1(df):
    rows = []
    groups = [("Rural", df[df["AREA"] == "Rural"]),
              ("Urban", df[df["AREA"] == "Urban"]),
              ("All", df)]
    for area, group in groups:
        row = {
            "area": area,
            "n": len(group),
            "multi_fatal_pct": 100 * group["MULTI_FATAL"].mean(),
            "PERMVIT_median": group["PERMVIT"].median(),
            "PERMVIT_q1": group["PERMVIT"].quantile(0.25),
            "PERMVIT_q3": group["PERMVIT"].quantile(0.75),
            "EMS_RESP_MIN_median": group["EMS_RESP_MIN"].median(),
            "EMS_RESP_MIN_q1": group["EMS_RESP_MIN"].quantile(0.25),
            "EMS_RESP_MIN_q3": group["EMS_RESP_MIN"].quantile(0.75),
            "EMS_missing_pct": 100 * group["EMS_MISSING"].mean(),
        }
        row["PERMVIT_median_IQR"] = (
            f"{row['PERMVIT_median']:g} [{row['PERMVIT_q1']:g}, {row['PERMVIT_q3']:g}]"
        )
        if pd.notna(row["EMS_RESP_MIN_median"]):
            row["EMS_RESP_MIN_median_IQR"] = (
                f"{row['EMS_RESP_MIN_median']:g} "
                f"[{row['EMS_RESP_MIN_q1']:g}, {row['EMS_RESP_MIN_q3']:g}]"
            )
        else:
            row["EMS_RESP_MIN_median_IQR"] = "NA"

        for column, levels in CATEGORICAL_LEVELS.items():
            if pd.api.types.is_numeric_dtype(group[column]):
                values = group[column].map(
                    lambda value: "Missing" if pd.isna(value) else str(int(value))
                )
            else:
                values = group[column].astype("string").fillna("Missing")
            for level in levels:
                row[f"{column}_{level}_pct"] = (
                    100 * values.eq(level).sum() / len(group) if len(group) else np.nan
                )
        rows.append(row)
    return pd.DataFrame(rows)


def make_fatal_distribution(df):
    grouped = pd.Series(
        {
            **{str(value): int(df["FATALS"].eq(value).sum()) for value in range(1, 9)},
            "9+": int(df["FATALS"].ge(9).sum()),
        }
    )
    data = pd.DataFrame(
        {
            "fatalities": grouped.index,
            "crashes": grouped.values,
            "share_pct": grouped.values / len(df) * 100,
        }
    )
    data.to_csv(FIGURES / "eda_1_fatals_distribution.csv", index=False)
    one_death_pct = 100 * df["FATALS"].eq(1).mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["fatalities"], data["share_pct"], color="0.55", edgecolor="black")
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in data["share_pct"]], padding=3, fontsize=8)
    ax.set(
        xlabel="Deaths in fatal crash",
        ylabel="Share of fatal crashes (%)",
        title=f"{one_death_pct:.1f}% of fatal crashes had exactly one death",
    )
    ax.text(
        0.99,
        0.98,
        "Source: FARS 2024, fatal crashes only",
        ha="right",
        va="top",
        transform=ax.transAxes,
        color="0.35",
        fontsize=8,
    )
    save_figure(fig, FIGURES / "eda_1_fatals_distribution.png")
    return one_death_pct


def make_missingness(df):
    variables = ["AREA", "HOUR_C", "LIGHT", "COLL", "ROAD", "WEATHER_GRP", "EMS_RESP_MIN"]
    data = pd.DataFrame(
        [
            {
                "variable": column,
                "missing_n": int(df[column].isna().sum()),
                "n_total": len(df),
                "missing_pct": 100 * df[column].isna().mean(),
            }
            for column in variables
        ]
    )
    data.to_csv(FIGURES / "eda_2_missingness.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(data["variable"], data["missing_pct"], color="0.65", edgecolor="black")
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in data["missing_pct"]], padding=3, fontsize=8)
    ax.set(
        ylabel="Missing records (%)",
        xlabel="Analysis variable",
        title=f"EMS response time was missing for {data.loc[data.variable.eq('EMS_RESP_MIN'), 'missing_pct'].iloc[0]:.1f}% of fatal crashes",
    )
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(0, max(10, data["missing_pct"].max() * 1.15))
    ax.text(
        0.99,
        0.98,
        "Denominator: all fatal crashes; FARS 2024",
        ha="right",
        va="top",
        transform=ax.transAxes,
        color="0.35",
        fontsize=8,
    )
    save_figure(fig, FIGURES / "eda_2_missingness.png")
    return data


def make_hour_profile(df):
    data = df[df["HOUR_C"].notna()].copy()
    data["day_type"] = np.where(data["WEEKEND"] == 1, "Weekend (Sat-Sun)", "Weekday (Mon-Fri)")
    counts = (
        data.groupby(["day_type", "HOUR_C"], observed=False)
        .size()
        .rename("crashes")
        .reset_index()
    )
    totals = counts.groupby("day_type")["crashes"].transform("sum")
    counts["share_pct"] = 100 * counts["crashes"] / totals
    counts["hour"] = counts["HOUR_C"].astype(int)
    counts = counts[["day_type", "hour", "crashes", "share_pct"]]
    counts.to_csv(FIGURES / "eda_3_hour_weekday_weekend.csv", index=False)

    peak_hours = (
        counts.loc[counts.groupby("day_type")["share_pct"].idxmax()]
        .set_index("day_type")["hour"]
    )
    weekday_peak = int(peak_hours["Weekday (Mon-Fri)"])
    weekend_peak = int(peak_hours["Weekend (Sat-Sun)"])
    labels = {0: "midnight", **{hour: f"{hour}:00" for hour in range(1, 24)}}
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, style, marker in [
        ("Weekday (Mon-Fri)", "-", "o"),
        ("Weekend (Sat-Sun)", "--", "s"),
    ]:
        subset = counts[counts["day_type"] == label].sort_values("hour")
        ax.plot(subset["hour"], subset["share_pct"], linestyle=style, marker=marker,
                color="black" if style == "-" else "0.45", label=label, markersize=4)
    ax.set(
        xlabel="Hour of day crash occurred",
        ylabel="Share of crashes in day type (%)",
        title=(
            f"Weekday fatal crashes peaked at {labels[weekday_peak]}; "
            f"weekend fatal crashes peaked at {labels[weekend_peak]}"
        ),
    )
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    ax.text(
        0.99,
        0.98,
        "Each line sums to 100%; HOUR 99 excluded. FARS 2024",
        ha="right",
        va="top",
        transform=ax.transAxes,
        color="0.35",
        fontsize=8,
    )
    save_figure(fig, FIGURES / "eda_3_hour_weekday_weekend.png")


def make_group_rate_figure(data, group_column, levels, filename, title, xlabel):
    data.to_csv(FIGURES / f"{filename}.csv", index=False)
    positions = np.arange(len(levels))
    offsets = {"Rural": -0.07, "Urban": 0.07}
    styles = {"Rural": ("black", "o", "-"), "Urban": ("0.45", "s", "--")}
    fig, ax = plt.subplots(figsize=(9, 5))
    for area in AREA_ORDER:
        subset = data[data["area"] == area].set_index("group").reindex(levels)
        color, marker, linestyle = styles[area]
        x = positions + offsets[area]
        y = subset["multi_fatal_pct"].to_numpy()
        lower = y - subset["wilson_ci_low_pct"].to_numpy()
        upper = subset["wilson_ci_high_pct"].to_numpy() - y
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            color=color,
            marker=marker,
            linestyle=linestyle,
            capsize=3,
            label=area,
        )
    ax.set(
        xlabel=xlabel,
        ylabel="Fatal crashes with 2+ deaths (%)",
        title=title,
    )
    ax.set_xticks(positions, levels)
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
    save_figure(fig, FIGURES / f"{filename}.png")


def make_occupant_rates(df):
    data = group_rate_table(df[df["AREA"].notna()], "OCC_GRP", OCC_ORDER)
    for area in AREA_ORDER:
        rates = data.loc[data["area"] == area, "multi_fatal_pct"].to_numpy()
        if not np.all(np.diff(rates) > 0):
            fail(f"Occupant-group assertion title is not true for {area}.")
    rural = data[data["area"] == "Rural"].set_index("group")["multi_fatal_pct"]
    urban = data[data["area"] == "Urban"].set_index("group")["multi_fatal_pct"]
    title = (
        f"2+ death shares rose with occupants: rural {rural.iloc[0]:.1f}-{rural.iloc[-1]:.1f}%, "
        f"urban {urban.iloc[0]:.1f}-{urban.iloc[-1]:.1f}%"
    )
    make_group_rate_figure(
        data,
        "OCC_GRP",
        OCC_ORDER,
        "eda_4_rate_by_occupants_area",
        title,
        "Persons in motor vehicles (OCC_GRP)",
    )


def make_light_rates(df):
    data = group_rate_table(df[df["AREA"].notna()], "LIGHT", LIGHT_ORDER)
    differences = []
    for light in LIGHT_ORDER:
        rates = data.loc[data["group"] == light].set_index("area")["multi_fatal_pct"]
        differences.append(rates["Rural"] > rates["Urban"])
    count_higher = int(sum(differences))
    title = (
        f"Rural 2+ death share was higher than urban in {count_higher} of "
        f"{len(LIGHT_ORDER)} lighting groups"
    )
    make_group_rate_figure(
        data,
        "LIGHT",
        LIGHT_ORDER,
        "eda_5_rate_by_light_area",
        title,
        "Lighting condition (LIGHT)",
    )


def make_ems_plot(df):
    data = df.loc[
        df["AREA"].notna() & df["EMS_RESP_MIN"].notna(),
        ["ST_CASE", "AREA", "EMS_RESP_MIN"],
    ].copy()
    data.to_csv(FIGURES / "eda_6_ems_by_area.csv", index=False)
    summaries = (
        data.groupby("AREA")["EMS_RESP_MIN"]
        .agg(n="count", zero_n=lambda values: int(values.eq(0).sum()),
             median="median", q1=lambda values: values.quantile(0.25),
             q3=lambda values: values.quantile(0.75))
        .reindex(AREA_ORDER)
    )
    summaries.to_csv(TABLES / "eda_6_ems_summary.csv")
    rural_median = summaries.loc["Rural", "median"]
    urban_median = summaries.loc["Urban", "median"]
    fig, ax = plt.subplots(figsize=(7, 5))
    samples = [data.loc[data["AREA"] == area, "EMS_RESP_MIN"] for area in AREA_ORDER]
    box = ax.boxplot(
        samples,
        tick_labels=AREA_ORDER,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for patch, color in zip(box["boxes"], ["0.35", "0.75"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
    ax.set_yscale("symlog", linthresh=1)
    ax.set(
        xlabel="Crash area",
        ylabel="EMS notification-to-arrival time (minutes, symlog scale)",
        title=f"Median EMS response was {rural_median:.0f} min rural and {urban_median:.0f} min urban",
    )
    ax.set_xticklabels(
        [f"{area}\n(n={int(summaries.loc[area, 'n']):,})" for area in AREA_ORDER]
    )
    ax.text(
        0.99,
        0.02,
        "Symlog scale retains 0-minute values; FARS 2024",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        color="0.35",
        fontsize=8,
    )
    save_figure(fig, FIGURES / "eda_6_ems_by_area.png")


def unknown_code_counts(df):
    code_map = {
        "RUR_URB 6/8/9": ("RUR_URB", [6, 8, 9]),
        "HOUR 99": ("HOUR", [99]),
        "LGT_COND 6-9": ("LGT_COND", [6, 7, 8, 9]),
        "MAN_COLL 98/99": ("MAN_COLL", [98, 99]),
        "FUNC_SYS 96/98/99": ("FUNC_SYS", [96, 98, 99]),
        "WEATHER 98/99": ("WEATHER", [98, 99]),
    }
    return {
        label: int(df[column].isin(codes).sum())
        for label, (column, codes) in code_map.items()
    }


def write_findings_and_report(df, one_death_pct, missingness):
    ems_overall = 100 * df["EMS_MISSING"].mean()
    ems_by_area = df.groupby("AREA")["EMS_MISSING"].mean() * 100
    dark_unlit = df[df["LIGHT"] == "Dark-Unlit"]
    rural_dark_share = 100 * dark_unlit["AREA"].eq("Rural").mean()
    rural_baseline = 100 * df["AREA"].eq("Rural").mean()
    occ_rates = df.groupby("OCC_GRP")["MULTI_FATAL"].mean() * 100
    fatals_5plus = int(df["FATALS"].ge(5).sum())
    weather_counts = df["WEATHER_GRP"].value_counts()
    unknowns = unknown_code_counts(df)
    missing_counts = {
        row.variable: (int(row.missing_n), float(row.missing_pct))
        for row in missingness.itertuples(index=False)
    }

    findings = [
        f"Class imbalance: {one_death_pct:.2f}% of fatal crashes had exactly one death; "
        f"{int(df['MULTI_FATAL'].sum()):,} ({100 * df['MULTI_FATAL'].mean():.2f}%) had 2+ deaths.",
        f"EMS response: missing overall in {ems_overall:.2f}% of crashes; "
        f"{ems_by_area['Rural']:.2f}% rural and {ems_by_area['Urban']:.2f}% urban.",
        f"Sparse categories: FATALS >= 5 in {fatals_5plus} crashes; "
        f"Snow/Sleet in {int(weather_counts.get('Snow/Sleet', 0))}; "
        f"Fog/Other in {int(weather_counts.get('Fog/Other', 0))}.",
        f"Lighting-rural confounding: {rural_dark_share:.2f}% of Dark-Unlit crashes were rural, "
        f"compared with {rural_baseline:.2f}% of crashes with known AREA.",
        f"Occupant count is mechanically linked to fatalities: MULTI_FATAL was "
        f"{occ_rates['0-1']:.2f}% for 0-1 occupants and {occ_rates['6+']:.2f}% for 6+.",
        "No exposure denominator: these are fatal crashes only; FARS does not provide vehicle-miles "
        "or traffic volume here, so counts/shares are not per-mile risk.",
        "Unknown/not-reported source codes: " + "; ".join(
            f"{label}={count:,}" for label, count in unknowns.items()
        ) + ".",
    ]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(
        "EDA findings - FARS 2024 fatal crashes\n\n"
        + "\n".join(f"- {item}" for item in findings)
        + "\n",
        encoding="utf-8",
    )

    dark_light_higher = sum(
        df.loc[(df["LIGHT"] == light) & df["AREA"].notna()]
        .groupby("AREA")["MULTI_FATAL"]
        .mean()
        .reindex(AREA_ORDER)
        .pipe(lambda values: values["Rural"] > values["Urban"])
        for light in LIGHT_ORDER
    )
    report = (
        f"Exploratory summaries describe {len(df):,} FARS 2024 fatal crashes, not all crashes or "
        f"driving exposure. The distribution is strongly imbalanced: {one_death_pct:.1f}% of crashes "
        f"had exactly one death and {fatals_5plus} had five or more. This matters for later "
        f"classification because a high raw accuracy can still miss the less common 2+ death outcome. "
        f"EMS response time was missing for {ems_overall:.1f}% of crashes, including "
        f"{ems_by_area['Rural']:.1f}% in rural and {ems_by_area['Urban']:.1f}% in urban crashes; "
        f"descriptive response-time summaries therefore use only observed values. "
        f"The weekday/weekend hourly profiles peak at different hours, and each line is normalized "
        f"within its day type rather than showing counts. Multi-fatality shares increased from "
        f"{occ_rates['0-1']:.1f}% among crashes with 0-1 motor-vehicle occupants to "
        f"{occ_rates['6+']:.1f}% with six or more. Occupant count is mechanically connected to "
        f"the number of deaths and should not be read as an independent causal factor. "
        f"Dark-Unlit crashes were {rural_dark_share:.1f}% rural, compared with {rural_baseline:.1f}% "
        f"of crashes with known area; rural rates were higher in all {dark_light_higher} "
        f"lighting groups, so lighting comparisons may reflect area differences. Sparse groups "
        f"include {int(weather_counts.get('Snow/Sleet', 0))} Snow/Sleet and "
        f"{int(weather_counts.get('Fog/Other', 0))} Fog/Other crashes. Unknown or not-reported codes "
        f"remain in the raw columns while affected derived values are missing: "
        f"RUR_URB 6/8/9 ({unknowns['RUR_URB 6/8/9']}), HOUR 99 ({unknowns['HOUR 99']}), "
        f"LGT_COND 6-9 ({unknowns['LGT_COND 6-9']}), MAN_COLL 98/99 "
        f"({unknowns['MAN_COLL 98/99']}), FUNC_SYS 96/98/99 "
        f"({unknowns['FUNC_SYS 96/98/99']}), and WEATHER 98/99 "
        f"({unknowns['WEATHER 98/99']}). Since these data contain fatal crashes only and lack an "
        f"exposure denominator, the figures describe crash composition, not the risk per mile driven."
    )
    word_count = len(re.findall(r"\b[\w+/.-]+\b", report))
    if not 200 <= word_count <= 250:
        fail(f"T6 report section must be 200-250 words; generated {word_count}.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report + "\n", encoding="utf-8")
    return findings, word_count


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Cleaned FARS data not found: {DATA}")
    df = pd.read_csv(
        DATA,
        low_memory=False,
        dtype={"AREA": "string", "LIGHT": "string", "VEH_GRP": "string",
               "OCC_GRP": "string", "COLL": "string", "ROAD": "string",
               "WEATHER_GRP": "string"},
    )
    required = [
        "ST_CASE", "FATALS", "MULTI_FATAL", "AREA", "RURAL", "HOUR_C", "NIGHT",
        "WEEKEND", "LIGHT", "VEH_GRP", "OCC_GRP", "NONOCC_INV", "COLL", "ROAD",
        "WEATHER_GRP", "PERMVIT", "EMS_RESP_MIN", "EMS_MISSING",
    ]
    require_columns(df, required)
    if not df["ST_CASE"].is_unique:
        fail("ST_CASE is not unique.")
    if df["MULTI_FATAL"].isna().any() or not set(df["MULTI_FATAL"].unique()) <= {0, 1}:
        fail("MULTI_FATAL must contain only 0/1 and no missing values.")
    if not ((df["MULTI_FATAL"] == (df["FATALS"] >= 2).astype(int)).all()):
        fail("MULTI_FATAL does not match FATALS >= 2.")
    if not ((df["AREA"].isna()) | df["AREA"].isin(AREA_ORDER)).all():
        fail("AREA has values outside Rural, Urban, and missing.")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table1(df).to_csv(TABLES / "table1_by_area.csv", index=False)

    one_death_pct = make_fatal_distribution(df)
    missingness = make_missingness(df)
    make_hour_profile(df)
    make_occupant_rates(df)
    make_light_rates(df)
    make_ems_plot(df)
    findings, report_words = write_findings_and_report(df, one_death_pct, missingness)

    print(f"Input: {DATA.relative_to(ROOT)} (n={len(df):,})")
    print(f"Table 1: {TABLES.relative_to(ROOT) / 'table1_by_area.csv'}")
    print(f"Figures and source CSVs: {FIGURES.relative_to(ROOT)} (6 figure pairs)")
    print(f"Findings: {LOG.relative_to(ROOT)} ({len(findings)} bullets)")
    print(f"Report section: {REPORT.relative_to(ROOT)} ({report_words} words)")
    print("EDA checks: ST_CASE unique, MULTI_FATAL recoding, and AREA categories PASS")


if __name__ == "__main__":
    main()
