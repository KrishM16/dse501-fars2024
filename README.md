# DSE 501 - FARS 2024: When Fatal Crashes Turn Deadlier

Team: Pragya Kumari, Krish Mehta, Gauri Maid, Rahel Abreham

**Rule:** every number in the report or slides must come from a file in `outputs/` and be listed in the Result Registry below. Nobody types numbers from memory or from the console.

## 1. Setup and run order

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the raw file at data/raw/FARS2024_accident.csv (not committed to git)
python src/01_clean.py          # T1  -> data/processed/fars_clean.csv
python src/02_validate.py       # T4
python src/03_eda.py            # T6
python src/04_h1_rural.py       # T5
python src/05_h2_timing.py      # T9
python src/06_h3_lighting.py    # T10
python src/07_h4_ems.py         # T7
python src/08_hypothesis_summary.py   # T13
python src/09_logistic_model.py       # T8 + T11
python src/10_prediction.py           # T14
python src/11_evaluation.py           # T15
python src/12_ems_sensitivity.py      # T16
```

Every script reads only `data/processed/fars_clean.csv` (or saved model files) and writes to `outputs/tables`, `outputs/figures`, `outputs/model` or `outputs/logs`. Random seed = 501 everywhere.

## 2. Frozen definitions (created by 01_clean.py, reviewed in T2)

| Column | Definition | Missing when |
|---|---|---|
| MULTI_FATAL | 1 if FATALS >= 2, else 0 | never |
| RURAL / AREA | RUR_URB 1 = Rural, 2 = Urban | RUR_URB 6, 8, 9 (328 crashes) |
| HOUR_C | HOUR 0-23 | HOUR 99 (253) |
| NIGHT | HOUR_C 18-23 or 0-5 (NHTSA 6:00 pm - 5:59 am) | HOUR 99 |
| WEEKEND | Saturday or Sunday (DAY_WEEK 7, 1) | never |
| WEEKEND_NHTSA | Fri 18:00 - Mon 05:59 (sensitivity only) | HOUR 99 |
| LIGHT | Daylight, Dark-Unlit, Dark-Lit, Dawn/Dusk | LGT_COND 6-9 (708) |
| VEH_GRP | VE_TOTAL 1, 2, 3+ | never |
| OCC_GRP | PERMVIT 0-1, 2, 3, 4-5, 6+ (persons in motor vehicles) | never |
| NONOCC_INV | 1 if PERNOTMVIT > 0 (pedestrian/cyclist involved) | never |
| COLL | No MV collision, Rear-end, Head-on, Angle, Sideswipe/Other | MAN_COLL 98, 99 |
| ROAD | Interstate/Freeway, Arterial, Collector, Local | FUNC_SYS 96, 98, 99 |
| WEATHER_GRP | Clear, Cloudy, Rain, Snow/Sleet, Fog/Other | WEATHER 98, 99 |
| EMS_RESP_MIN | EMS arrival - EMS notification (min), +1440 if past midnight | any time code 88/97/98/99, or > 180 min |
| EMS_MISSING | 1 if EMS_RESP_MIN missing | never |

Reference levels for models: AREA = Urban, LIGHT = Daylight, VEH_GRP = 1, OCC_GRP = 0-1, COLL = No MV collision.

### Hypotheses (frozen in T2 - full detail in `report/analysis_spec.md`)

| H | Ha (direction) | Variables | Rows | Primary test (p into Holm) | Effect size + 95% CI | Script |
|---|---|---|---|---|---|---|
| H1 | Rural more often MULTI_FATAL (one-sided) | MULTI_FATAL, AREA | AREA non-missing | One-sided two-proportion z (+ chi-square) | Risk diff, RR, OR, Cramer's V | 04_h1_rural.py |
| H2 | Night share bigger on weekends (one-sided) | NIGHT, WEEKEND; MULTI_FATAL (secondary); WEEKEND_NHTSA (sens.) | NIGHT non-missing | One-sided two-proportion z (+ chi-square WEEKEND x NIGHT) | Diff + ratio of night shares, Cramer's V; MULTI_FATAL rate in 4 groups (Wilson) | 05_h2_timing.py |
| H3 | MULTI_FATAL rate differs by LIGHT (two-sided) | MULTI_FATAL, LIGHT, RURAL, FATALS (continuity) | LIGHT non-missing | Chi-square LIGHT x MULTI_FATAL, df 3 (plan change from proposal ANOVA) | Wilson rates, diff vs Daylight, Cramer's V, rural-adjusted OR | 06_h3_lighting.py |
| H4 | Rural EMS time longer (one-sided) | EMS_RESP_MIN, EMS_MISSING, AREA | EMS_RESP_MIN and AREA non-missing | One-sided Welch t (+ Mann-Whitney U) | Mean diff (Welch CI), median diff (bootstrap CI, seed 501) | 07_h4_ems.py |
| H5 | OR_RURAL > 1 after controls (one-sided) | M0-M4 variables, STATE clusters | Common complete case for M4 | Logistic, cluster-robust SE by STATE; use M3 unless M4 has lower BIC and LR p < 0.05 | Adjusted OR_RURAL, AME of RURAL | 09_logistic_model.py |

Holm across the H1-H4 primary p-values, family alpha 0.05. EMS-adjusted H5 model is sensitivity only (12_ems_sensitivity.py).

## 3. Result Registry (one block per task - copy the template)

```
### T<number> - <title>
Owner: <name> | Date done: <date> | Script: src/<file>.py | Command: python src/<file>.py
Input: <files>                Output: <files>
Question / hypothesis: <H0 / Ha>
Variables + filters: <columns used, rows excluded and why, final n>
Method + why: <test/model and why it fits this data>
Assumption checks: <what was checked, result>
Key result: n = ..., estimate = ..., 95% CI [.., ..], statistic = ..., p = ...
Plain-language meaning: <one sentence, association not causation>
Figures/tables: <filename> - <assertion sentence that is the slide/figure title>
Limitation / failure: <one or two sentences>
```

<!-- Registry entries go below this line -->

### T2 - Analysis specification for H1-H5
Owner: Gauri Maid | Date done: 2026-11-29 | Script: none (documentation task) | Command: n/a
Input: README.md, outputs/logs/cleaning_summary.txt, proposal hypotheses, execution plan (M0-M4)                Output: report/analysis_spec.md, README hypothesis table
Question / hypothesis: H1-H5 H0/Ha frozen in report/analysis_spec.md (one-sided for H1, H2, H4, H5; two-sided for H3)
Variables + filters: per hypothesis, complete case on the variables used; final n to be logged by each analysis script
Method + why: see spec; H3 primary changed from ANOVA on FATALS to chi-square on MULTI_FATAL (93.5% of FATALS = 1, unequal variances); ANOVA family kept for continuity only
Assumption checks: specified per hypothesis in the spec (not yet run)
Key result: none - no analysis run in T2
Plain-language meaning: n/a
Figures/tables: none
Limitation / failure: the proposal's H2 figures (42% vs 31%) used an exploratory definition that cannot be reproduced; the frozen NIGHT/WEEKEND definitions are used instead
