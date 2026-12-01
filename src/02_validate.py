"""Independently audit the cleaned FARS 2024 crash data.

Run from the project root:
    python src/02_validate.py

The audit recomputes derived fields from the raw accident file and does not
import or call the cleaning pipeline.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "FARS2024_accident.csv"
CLEAN = ROOT / "data" / "processed" / "fars_clean.csv"
REPORT = ROOT / "outputs" / "logs" / "validation_report.txt"
INVENTORY = ROOT / "outputs" / "tables" / "variable_inventory.csv"
EMS_MAX_MIN = 180


def clock_minutes(hour, minute):
    valid = hour.between(0, 23) & minute.between(0, 59)
    return (hour * 60 + minute).where(valid)


def derived_from_raw(raw):
    hour = pd.to_numeric(raw["HOUR"], errors="coerce")
    day_week = pd.to_numeric(raw["DAY_WEEK"], errors="coerce")
    hour_clean = hour.where(hour.between(0, 23))

    notification = clock_minutes(
        pd.to_numeric(raw["NOT_HOUR"], errors="coerce"),
        pd.to_numeric(raw["NOT_MIN"], errors="coerce"),
    )
    arrival = clock_minutes(
        pd.to_numeric(raw["ARR_HOUR"], errors="coerce"),
        pd.to_numeric(raw["ARR_MIN"], errors="coerce"),
    )
    crash = clock_minutes(
        hour,
        pd.to_numeric(raw["MINUTE"], errors="coerce"),
    )
    response = arrival - notification
    response = response.where(response >= 0, response + 1440)
    crash_to_arrival = arrival - crash
    crash_to_arrival = crash_to_arrival.where(
        crash_to_arrival >= 0, crash_to_arrival + 1440
    )

    week_end_sensitivity = (
        ((day_week == 6) & (hour_clean >= 18))
        | day_week.isin([7, 1])
        | ((day_week == 2) & (hour_clean <= 5))
    )

    return {
        "MULTI_FATAL": (pd.to_numeric(raw["FATALS"], errors="coerce") >= 2).astype(int),
        "RURAL": pd.to_numeric(raw["RUR_URB"], errors="coerce").map({1: 1, 2: 0}),
        "AREA": pd.to_numeric(raw["RUR_URB"], errors="coerce").map(
            {1: "Rural", 2: "Urban"}
        ),
        "HOUR_C": hour_clean,
        "NIGHT": (((hour_clean >= 18) | (hour_clean <= 5)).astype(float)).where(
            hour_clean.notna()
        ),
        "WEEKEND": day_week.isin([1, 7]).astype(int),
        "WEEKEND_NHTSA": week_end_sensitivity.astype(float).where(hour_clean.notna()),
        "TIME_BLOCK": pd.cut(
            hour_clean,
            [-1, 5, 11, 17, 23],
            labels=["00-05", "06-11", "12-17", "18-23"],
        ).astype(object),
        "LIGHT": pd.to_numeric(raw["LGT_COND"], errors="coerce").map(
            {1: "Daylight", 2: "Dark-Unlit", 3: "Dark-Lit", 4: "Dawn/Dusk", 5: "Dawn/Dusk"}
        ),
        "VEH_GRP": pd.cut(
            pd.to_numeric(raw["VE_TOTAL"], errors="coerce"),
            [0, 1, 2, np.inf],
            labels=["1", "2", "3+"],
        ).astype(object),
        "OCC_GRP": pd.cut(
            pd.to_numeric(raw["PERMVIT"], errors="coerce"),
            [-1, 1, 2, 3, 5, np.inf],
            labels=["0-1", "2", "3", "4-5", "6+"],
        ).astype(object),
        "NONOCC_INV": (pd.to_numeric(raw["PERNOTMVIT"], errors="coerce") > 0).astype(int),
        "COLL": pd.to_numeric(raw["MAN_COLL"], errors="coerce").map(
            {
                0: "No MV collision",
                1: "Rear-end",
                2: "Head-on",
                6: "Angle",
                7: "Sideswipe/Other",
                8: "Sideswipe/Other",
                9: "Sideswipe/Other",
                10: "Sideswipe/Other",
                11: "Sideswipe/Other",
            }
        ),
        "ROAD": pd.to_numeric(raw["FUNC_SYS"], errors="coerce").map(
            {
                1: "Interstate/Freeway",
                2: "Interstate/Freeway",
                3: "Arterial",
                4: "Arterial",
                5: "Collector",
                6: "Collector",
                7: "Local",
            }
        ),
        "WEATHER_GRP": pd.to_numeric(raw["WEATHER"], errors="coerce").map(
            {
                1: "Clear",
                10: "Cloudy",
                2: "Rain",
                12: "Rain",
                3: "Snow/Sleet",
                4: "Snow/Sleet",
                11: "Snow/Sleet",
                5: "Fog/Other",
                6: "Fog/Other",
                7: "Fog/Other",
                8: "Fog/Other",
            }
        ),
        "EMS_RESP_MIN_RAW": response,
        "EMS_RESP_MIN": response.where(response <= EMS_MAX_MIN),
        "CRASH_TO_ARR_MIN": crash_to_arrival.where(crash_to_arrival <= EMS_MAX_MIN),
        "EMS_MISSING": response.where(response <= EMS_MAX_MIN).isna().astype(int),
    }


CODEBOOK = {
    "RUR_URB": {
        "RUR_URBNAME": {
            1: "Rural",
            2: "Urban",
            6: "Trafficway Not in State Inventory",
            8: "Not Reported",
            9: "Unknown",
        }
    },
    "LGT_COND": {
        "LGT_CONDNAME": {
            1: "Daylight",
            2: "Dark - Not Lighted",
            3: "Dark - Lighted",
            4: "Dawn",
            5: "Dusk",
            6: "Dark - Unknown Lighting",
            7: "Other",
            8: "Not Reported",
            9: "Reported as Unknown",
        }
    },
    "MAN_COLL": {
        "MAN_COLLNAME": {
            0: "The First Harmful Event was Not a Collision with a Motor Vehicle in Transport",
            1: "Front-to-Rear",
            2: "Front-to-Front",
            6: "Angle",
            7: "Sideswipe - Same Direction",
            8: "Sideswipe - Opposite Direction",
            9: "Rear-to-Side",
            10: "Rear-to-Rear",
            11: "Other",
            98: "Not Reported",
            99: "Reported as Unknown",
        }
    },
    "FUNC_SYS": {
        "FUNC_SYSNAME": {
            1: "Interstate",
            2: "Other Freeways and Expressways",
            3: "Other Principal Arterial",
            4: "Minor Arterial",
            5: "Major Collector",
            6: "Minor Collector",
            7: "Local",
            96: "Trafficway Not in State Inventory",
            98: "Not Reported",
            99: "Unknown",
        }
    },
    "WEATHER": {
        "WEATHERNAME": {
            1: "Clear",
            2: "Rain",
            3: "Sleet or Hail",
            4: "Snow",
            5: "Fog, Smog, Smoke",
            6: "Severe Crosswinds",
            7: "Blowing Sand, Soil, Dirt",
            8: "Other",
            10: "Cloudy",
            11: "Blowing Snow",
            12: "Freezing Rain or Drizzle",
            98: "Not Reported",
            99: "Reported as Unknown",
        }
    },
}

TIME_FIELDS = {
    "HOUR": "HOURNAME",
    "MINUTE": "MINUTENAME",
    "NOT_HOUR": "NOT_HOURNAME",
    "NOT_MIN": "NOT_MINNAME",
    "ARR_HOUR": "ARR_HOURNAME",
    "ARR_MIN": "ARR_MINNAME",
}

TIME_CODEBOOK = {
    "HOUR": {99: "Unknown Hours"},
    "MINUTE": {99: "Unknown Minutes"},
    "NOT_HOUR": {88: "Not Applicable (Not Notified)", 99: "Unknown"},
    "NOT_MIN": {
        88: "Not Applicable (Not Notified)",
        98: "Unknown if Notified",
        99: "Unknown",
    },
    "ARR_HOUR": {
        88: "Not Applicable",
        99: "Unknown EMS Scene Arrival Hour",
    },
    "ARR_MIN": {
        88: "Not Applicable",
        97: "Officially Cancelled",
        98: "Unknown if Arrived",
        99: "Unknown EMS Scene Arrival Minutes",
    },
}

INVENTORY_ROWS = [
    ("FATALS", "none", "MULTI_FATAL", "outcome", "binary", "none", "1 when FATALS >= 2; else 0", "H1-H5"),
    ("RUR_URB", "RUR_URBNAME", "RURAL", "predictor", "binary", "6, 8, 9", "1 for code 1; 0 for code 2; other codes missing", "H1, H3, H4, H5"),
    ("RUR_URB", "RUR_URBNAME", "AREA", "predictor/descriptive", "categorical", "6, 8, 9", "1=Rural; 2=Urban; other codes missing", "H1, H3, H4, H5"),
    ("HOUR", "HOURNAME", "HOUR_C", "predictor/descriptive", "integer hour", "99", "Keep 0-23; other values missing", "H2, H3, T6"),
    ("HOUR", "HOURNAME", "NIGHT", "predictor/descriptive", "binary", "99", "1 for hours 18-23 or 0-5; missing hour stays missing", "H2, H5"),
    ("DAY_WEEK", "DAY_WEEKNAME", "WEEKEND", "predictor/descriptive", "binary", "none", "1 for DAY_WEEK 1 or 7; else 0", "H2, H5"),
    ("DAY_WEEK, HOUR", "DAY_WEEKNAME, HOURNAME", "WEEKEND_NHTSA", "descriptive", "binary", "HOUR 99", "Fri 18:00-Mon 05:59; missing hour stays missing", "H2 sensitivity"),
    ("HOUR", "HOURNAME", "TIME_BLOCK", "descriptive", "categorical", "99", "00-05, 06-11, 12-17, 18-23; invalid hour missing", "T6"),
    ("LGT_COND", "LGT_CONDNAME", "LIGHT", "predictor/descriptive", "categorical", "6, 7, 8, 9", "1=Daylight; 2=Dark-Unlit; 3=Dark-Lit; 4/5=Dawn/Dusk; others missing", "H3, H5, T6"),
    ("VE_TOTAL", "none", "VEH_GRP", "predictor/descriptive", "categorical", "none", "1, 2, or 3+ vehicles", "H1, H5, T6"),
    ("PERMVIT", "none", "OCC_GRP", "predictor/descriptive", "ordinal categorical", "none", "0-1, 2, 3, 4-5, or 6+ motor-vehicle occupants", "H5, T6"),
    ("PERNOTMVIT", "none", "NONOCC_INV", "predictor/descriptive", "binary", "none", "1 when PERNOTMVIT > 0; else 0", "H5, T6"),
    ("MAN_COLL", "MAN_COLLNAME", "COLL", "predictor/descriptive", "categorical", "98, 99", "0=No MV collision; 1=Rear-end; 2=Head-on; 6=Angle; 7/8/9/10/11=Sideswipe/Other", "H5, T6"),
    ("FUNC_SYS", "FUNC_SYSNAME", "ROAD", "predictor/descriptive", "categorical", "96, 98, 99", "1/2=Interstate/Freeway; 3/4=Arterial; 5/6=Collector; 7=Local", "H5, T6"),
    ("WEATHER", "WEATHERNAME", "WEATHER_GRP", "descriptive", "categorical", "98, 99", "1=Clear; 10=Cloudy; 2/12=Rain; 3/4/11=Snow/Sleet; 5-8=Fog/Other", "T6"),
    ("NOT_HOUR, NOT_MIN, ARR_HOUR, ARR_MIN", "NOT_HOURNAME, NOT_MINNAME, ARR_HOURNAME, ARR_MINNAME", "EMS_RESP_MIN_RAW", "descriptive", "minutes", "88, 97, 98, 99 and invalid clock values", "Arrival minus notification; add 1440 when negative; before >180 exclusion", "H4, T16"),
    ("NOT_HOUR, NOT_MIN, ARR_HOUR, ARR_MIN", "NOT_HOURNAME, NOT_MINNAME, ARR_HOURNAME, ARR_MINNAME", "EMS_RESP_MIN", "descriptive", "minutes", "88, 97, 98, 99 and response >180", "EMS_RESP_MIN_RAW; values over 180 become missing", "H4, T16"),
    ("HOUR, MINUTE, ARR_HOUR, ARR_MIN", "HOURNAME, MINUTENAME, ARR_HOURNAME, ARR_MINNAME", "CRASH_TO_ARR_MIN", "descriptive", "minutes", "88, 97, 98, 99 and invalid clock values", "Arrival minus crash time; add 1440 when negative; values over 180 missing", "T4 audit"),
    ("NOT_HOUR, NOT_MIN, ARR_HOUR, ARR_MIN", "NOT_HOURNAME, NOT_MINNAME, ARR_HOURNAME, ARR_MINNAME", "EMS_MISSING", "descriptive", "binary", "88, 97, 98, 99 or response >180", "1 when EMS_RESP_MIN is missing; else 0", "H4, T16"),
]


def add_check(checks, lines, name, passed, expected, observed, detail=""):
    status = "PASS" if passed else "FAIL"
    message = f"[{status}] {name}: expected={expected}; observed={observed}"
    if detail:
        message += f"; {detail}"
    lines.append(message)
    checks.append((name, bool(passed)))


def series_mismatch_count(expected, observed):
    expected_missing = expected.isna()
    observed_missing = observed.isna()
    mismatch = expected_missing != observed_missing
    both_present = ~expected_missing & ~observed_missing

    if pd.api.types.is_numeric_dtype(expected):
        exp_values = pd.to_numeric(expected, errors="coerce")
        obs_values = pd.to_numeric(observed, errors="coerce")
        equal = np.isclose(
            exp_values[both_present].to_numpy(dtype=float),
            obs_values[both_present].to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
            equal_nan=False,
        )
        mismatch.loc[both_present] |= ~equal
    else:
        equal = (
            expected[both_present].astype("string").to_numpy()
            == observed[both_present].astype("string").to_numpy()
        )
        mismatch.loc[both_present] |= ~equal
    return mismatch


def check_codebook(raw, checks, lines):
    for code_column, label_columns in CODEBOOK.items():
        code = pd.to_numeric(raw[code_column], errors="coerce")
        for label_column, mapping in label_columns.items():
            expected_label = code.map(mapping)
            mismatch = series_mismatch_count(
                expected_label,
                raw[label_column].astype("string"),
            )
            add_check(
                checks,
                lines,
                f"Codebook mapping {code_column}/{label_column}",
                not mismatch.any(),
                "all observed code-label pairs match FARS 2024 labels",
                f"{int(mismatch.sum())} mismatched rows",
            )
        unknown = sorted(set(code.dropna().astype(int)) - set(mapping))
        add_check(
            checks,
            lines,
            f"Known code set {code_column}",
            not unknown,
            sorted(mapping),
            sorted(set(code.dropna().astype(int))),
            f"unmapped codes={unknown}",
        )

    special_codes = {88, 97, 98, 99}
    for field, label_field in TIME_FIELDS.items():
        values = pd.to_numeric(raw[field], errors="coerce")
        special = values.isin(special_codes)
        details = []
        for code in sorted(set(values[special].astype(int))):
            labels = sorted(raw.loc[values == code, label_field].dropna().astype(str).unique())
            details.append(f"{code} ({', '.join(labels) if labels else 'no label'})")
        invalid = (
            values.notna()
            & ~values.between(
                0,
                59 if field.endswith("MINUTE") or field.endswith("_MIN") else 23,
            )
            & ~values.isin(TIME_CODEBOOK[field])
        )
        allowed_special = special_codes.intersection(set(values.dropna().astype(int)))
        add_check(
            checks,
            lines,
            f"Time codes and clock range {field}",
            not invalid.any(),
            "valid clock range or documented special code 88/97/98/99",
            f"special codes observed: {details or 'none'}; other out-of-range count={int(invalid.sum())}",
        )
        label_mismatch = pd.Series(False, index=raw.index)
        for code, expected_label in TIME_CODEBOOK[field].items():
            code_rows = values == code
            actual_labels = raw.loc[code_rows, label_field].astype("string")
            label_mismatch.loc[code_rows] = (
                actual_labels.ne(expected_label).fillna(True)
            )
        add_check(
            checks,
            lines,
            f"Time special-code labels {field}/{label_field}",
            not label_mismatch.any(),
            "special-code labels match FARS 2024 labels",
            f"{int(label_mismatch.sum())} mismatched rows",
        )
        if allowed_special:
            lines.append(
                f"  FARS special-code labels in {label_field}: {', '.join(details)}"
            )


def build_inventory():
    columns = [
        "raw_column",
        "label_column",
        "derived_column",
        "role",
        "type",
        "unknown_codes",
        "recoding_rule",
        "used_in",
    ]
    return pd.DataFrame(INVENTORY_ROWS, columns=columns)


def main():
    if not RAW.exists():
        raise FileNotFoundError(f"Raw FARS file not found: {RAW}")
    if not CLEAN.exists():
        raise FileNotFoundError(f"Cleaned FARS file not found: {CLEAN}")

    raw = pd.read_csv(RAW, encoding="latin1", low_memory=False)
    clean = pd.read_csv(CLEAN, low_memory=False)
    expected_fields = set(derived_from_raw(raw))
    missing_columns = expected_fields - set(clean.columns)
    if missing_columns:
        raise ValueError(f"Cleaned file is missing derived columns: {sorted(missing_columns)}")

    checks = []
    lines = [
        "FARS 2024 independent validation report",
        "",
        "What each script does",
        "- src/01_clean.py: reads the raw FARS file, creates derived analysis fields,",
        "  and saves data/processed/fars_clean.csv plus outputs/logs/cleaning_summary.txt.",
        "- src/02_validate.py: independently recalculates those fields from the raw file,",
        "  compares them with the cleaned file, checks counts/codes/data ranges, and writes",
        "  this report plus outputs/tables/variable_inventory.csv.",
        "- The validator does not import or run the cleaner; it applies the same frozen",
        "  project definitions so the cleaned output can be checked against the raw data.",
        "",
        f"Raw file: {RAW.relative_to(ROOT)}",
        f"Clean file: {CLEAN.relative_to(ROOT)}",
        "Codebook checks use the 2024 FARS code labels carried in the raw file's NAME columns.",
        "Limitation: code-label comparisons do not independently verify definitions against the FARS Analytical User's Manual.",
        "No code from src/01_clean.py is imported or executed.",
        "",
    ]

    add_check(checks, lines, "Row count", len(raw) == 36297 and len(clean) == 36297, 36297, f"raw={len(raw)}, cleaned={len(clean)}")
    add_check(checks, lines, "Total deaths", raw["FATALS"].sum() == 39254, 39254, int(raw["FATALS"].sum()))
    add_check(checks, lines, "ST_CASE unique", raw["ST_CASE"].is_unique and clean["ST_CASE"].is_unique, "unique in both files", f"raw={raw['ST_CASE'].nunique()}, cleaned={clean['ST_CASE'].nunique()}")
    case_order_matches = raw["ST_CASE"].reset_index(drop=True).equals(
        clean["ST_CASE"].reset_index(drop=True)
    )
    add_check(
        checks,
        lines,
        "ST_CASE row alignment",
        case_order_matches,
        "cleaned rows align with raw rows",
        f"matching={case_order_matches}",
    )

    derived = derived_from_raw(raw)
    for column, expected in derived.items():
        observed = clean[column]
        mismatch = series_mismatch_count(expected, observed)
        add_check(
            checks,
            lines,
            f"Recomputed {column}",
            not mismatch.any(),
            "0 row-level mismatches",
            f"{int(mismatch.sum())} row-level mismatches",
        )
        lines.append(
            f"  Missing count {column}: expected={int(expected.isna().sum())}; "
            f"observed={int(observed.isna().sum())}"
        )

    expected_multi = int((pd.to_numeric(raw["FATALS"], errors="coerce") >= 2).sum())
    observed_multi = int(pd.to_numeric(clean["MULTI_FATAL"], errors="coerce").sum())
    add_check(checks, lines, "MULTI_FATAL positive count", expected_multi == observed_multi == 2343, 2343, observed_multi)

    area_counts = derived["AREA"].value_counts(dropna=False)
    observed_area_counts = clean["AREA"].value_counts(dropna=False)
    expected_area = {"Rural": 14442, "Urban": 21527}
    for label, expected_count in expected_area.items():
        observed_count = int(observed_area_counts.get(label, 0))
        raw_count = int(area_counts.get(label, 0))
        add_check(checks, lines, f"AREA count {label}", raw_count == observed_count == expected_count, expected_count, f"raw recode={raw_count}, cleaned={observed_count}")
    missing_area = int(derived["AREA"].isna().sum())
    add_check(checks, lines, "AREA missing count", missing_area == int(clean["AREA"].isna().sum()) == 328, 328, f"raw recode={missing_area}, cleaned={int(clean['AREA'].isna().sum())}")

    lines.extend(["", "FARS 2024 codebook/code-label checks"])
    check_codebook(raw, checks, lines)

    lines.extend(["", "EMS time-code counts"])
    for field, label_field in TIME_FIELDS.items():
        values = pd.to_numeric(raw[field], errors="coerce")
        counts = values[values.isin([88, 97, 98, 99])].value_counts().sort_index()
        lines.append(f"{field}: " + (", ".join(f"{int(code)}={int(count)}" for code, count in counts.items()) or "no 88/97/98/99 values"))

    lines.extend(["", "EMS_RESP_MIN hand-check sample (random_state=501)"])
    notification = clock_minutes(
        pd.to_numeric(raw["NOT_HOUR"], errors="coerce"),
        pd.to_numeric(raw["NOT_MIN"], errors="coerce"),
    )
    arrival = clock_minutes(
        pd.to_numeric(raw["ARR_HOUR"], errors="coerce"),
        pd.to_numeric(raw["ARR_MIN"], errors="coerce"),
    )
    valid_times = notification.notna() & arrival.notna()
    response = arrival - notification
    crosses_midnight = valid_times & (response < 0)
    cross_indices = raw.index[crosses_midnight]
    other_indices = raw.index[valid_times & ~crosses_midnight]
    if len(cross_indices) < 2 or len(other_indices) < 8:
        add_check(checks, lines, "EMS hand-check sample availability", False, "at least 2 cross-midnight and 8 other valid rows", f"cross-midnight={len(cross_indices)}, other={len(other_indices)}")
    else:
        cross_sample = raw.loc[cross_indices].sample(n=2, random_state=501)
        other_sample = raw.loc[other_indices].sample(n=8, random_state=501)
        sample = pd.concat([cross_sample, other_sample]).sample(frac=1, random_state=501)
        sample_matches = True
        for index, row in sample.iterrows():
            diff = int(arrival.loc[index] - notification.loc[index])
            expected_response = diff + (1440 if diff < 0 else 0)
            expected_clean = expected_response if expected_response <= EMS_MAX_MIN else np.nan
            observed_clean = clean.loc[index, "EMS_RESP_MIN"]
            sample_matches &= bool(
                (pd.isna(expected_clean) and pd.isna(observed_clean))
                or expected_clean == observed_clean
            )
            lines.append(
                f"ST_CASE={row['ST_CASE']}; NOT={int(row['NOT_HOUR']):02d}:{int(row['NOT_MIN']):02d}; "
                f"ARR={int(row['ARR_HOUR']):02d}:{int(row['ARR_MIN']):02d}; "
                f"crosses_midnight={diff < 0}; recomputed={expected_response}; "
                f"cleaned={observed_clean}; expected_clean={expected_clean}"
            )
        lines.append("Spot-check review: all 10 clock calculations and cleaned values were checked.")
        add_check(checks, lines, "EMS hand-check sample availability", True, "2 cross-midnight and 8 other valid rows", f"sampled 2 cross-midnight and 8 other valid rows")
        add_check(
            checks,
            lines,
            "EMS hand-check sample calculations",
            sample_matches,
            "all 10 sampled values match",
            "all 10 sampled values match" if sample_matches else "at least one sampled value differs",
        )

    clean_numeric = pd.to_numeric(clean["EMS_RESP_MIN"], errors="coerce")
    add_check(checks, lines, "No negative EMS response minutes", not (clean_numeric.dropna() < 0).any(), "all >= 0", f"negative count={int((clean_numeric.dropna() < 0).sum())}")
    clean_hour = pd.to_numeric(clean["HOUR_C"], errors="coerce")
    invalid_hour = clean_hour.notna() & ~clean_hour.between(0, 23)
    add_check(checks, lines, "HOUR_C range", not invalid_hour.any(), "all nonmissing values in 0-23", f"invalid count={int(invalid_hour.sum())}")
    add_check(checks, lines, "EMS_RESP_MIN upper bound", not (clean_numeric.dropna() > EMS_MAX_MIN).any(), f"all <= {EMS_MAX_MIN}", f"over-limit count={int((clean_numeric.dropna() > EMS_MAX_MIN).sum())}")

    inventory = build_inventory()
    INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY, index=False)
    lines.extend(["", f"Variable inventory saved: {INVENTORY.relative_to(ROOT)} ({len(inventory)} derived columns)"])

    failed = [name for name, passed in checks if not passed]
    lines.extend(["", f"Checks: {len(checks) - len(failed)} PASS; {len(failed)} FAIL"])
    if failed:
        lines.append("Failed checks: " + "; ".join(failed))
    else:
        lines.append("Overall: PASS")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nValidation report saved: {REPORT.relative_to(ROOT)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
