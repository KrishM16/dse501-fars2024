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

### T4 - Validate the cleaned data
Owner: Rahel Abreham | Date done: 2026-11-30 | Script: src/02_validate.py | Command: python src/02_validate.py
Input: data/raw/FARS2024_accident.csv, data/processed/fars_clean.csv                Output: outputs/logs/validation_report.txt, outputs/tables/variable_inventory.csv
Question / hypothesis: n/a - independent audit of T1 cleaning outputs
Variables + filters: all 19 derived columns; raw and cleaned files each contain 36,297 rows
Method + why: independently recomputed every derived column from the raw CSV; checked expected row/death/event/area counts, codebook labels and time special codes, missingness, impossible values, and EMS notification-to-arrival times
Assumption checks: row alignment and unique ST_CASE PASS; all derived-column row comparisons PASS; 2 midnight-crossing and 8 other valid EMS rows spot-checked; HOUR_C and EMS range checks PASS
Key result: 54 PASS, 0 FAIL; MULTI_FATAL = 2,343; Rural = 14,442; Urban = 21,527; AREA missing = 328
Plain-language meaning: independently recalculated clean variables match the raw FARS accident data for all audited rows.
Figures/tables: outputs/tables/variable_inventory.csv - inventory documents each derived variable's source, recoding, role, type, unknown codes, and hypotheses
Limitation / failure: code-label comparisons use the FARS labels included in the raw CSV; mappings have not been independently cross-checked against the FARS Analytical User's Manual.

feature/t9-h2-weekend-nights
### T9 - H2 Weekend nights
Owner: Gauri Maid | Date done: 2026-11-29 | Script: src/05_h2_timing.py | Command: python src/05_h2_timing.py
Input: data/processed/fars_clean.csv (+ outputs/logs/cleaning_summary.txt for validation only)                Output: outputs/tables/h2_result.csv, outputs/tables/h2_tables.csv, outputs/tables/h2_day_night_counts.csv, outputs/figures/h2_hour_profile.png (+ .csv), outputs/figures/h2_severity_by_timegroup.png (+ .csv), outputs/logs/h2_timing_log.txt
Question / hypothesis: H0: P(NIGHT=1 | WEEKEND=1) = P(NIGHT=1 | WEEKEND=0); Ha (one-sided): weekend night share > weekday night share
Variables + filters: NIGHT (HOUR_C 18-23 or 0-5), WEEKEND (Sat/Sun), MULTI_FATAL (secondary), WEEKEND_NHTSA (sensitivity only); 253 of 36,297 rows excluded (HOUR 99 -> NIGHT missing); final n = 36,044 (Weekend 11,716, Weekday 24,328)
Method + why: one-sided pooled two-proportion z-test (primary; enters Holm in T13) - two binary variables, directional Ha; Pearson chi-square WEEKEND x NIGHT without continuity correction (companion); Wilson CIs, Newcombe CI for difference, log CI for ratio; secondary TIME_GROUP (4) x MULTI_FATAL chi-square with Newcombe differences vs Weekday-Day (not in Holm); sensitivity with WEEKEND_NHTSA
Assumption checks: ST_CASE unique PASS; NIGHT/WEEKEND/MULTI_FATAL only 0/1 PASS; HOUR_C valid 0-23 PASS; NIGHT equals HOUR_C rule PASS; WEEKEND_NHTSA equals Fri 18:00-Mon 05:59 rule PASS; counts match T1 cleaning_summary.txt PASS; expected counts > 5 in all tables PASS (min 5396.76 primary, 290.83 secondary); z^2 = chi-square PASS; direction matches Ha PASS
Key result: n = 36,044; night share Weekend 61.62% [60.73, 62.49] vs Weekday 50.24% [49.61, 50.87]; difference = 11.38 pp, 95% CI [10.29, 12.46]; ratio = 1.23 [1.20, 1.25]; z = 20.30, one-sided p = 6.53e-92 (primary); chi-square(1) = 412.06, p = 1.31e-91; Cramer's V = 0.107; decision at alpha 0.05 (before Holm): reject H0. Secondary MULTI_FATAL %: Weekday-Day 6.42 [6.00, 6.87], Weekday-Night 5.59 [5.19, 6.01], Weekend-Day 7.27 [6.55, 8.07], Weekend-Night 7.54 [6.95, 8.17]; chi-square(3) = 34.09, p = 1.90e-07, V = 0.031. Sensitivity (WEEKEND_NHTSA): 69.44% vs 43.24%, difference 26.20 pp [25.20, 27.20], ratio 1.61 [1.58, 1.64], z = 49.05, p < 1e-300, chi-square(1) = 2406.32, V = 0.258 - same direction
Plain-language meaning: weekend fatal crashes were more concentrated in night hours than weekday fatal crashes (association, not causation; not a per-mile risk)
Figures/tables: h2_hour_profile.png - "Night hours (6 pm-6 am) held a larger share of weekend fatal crashes than weekday fatal crashes (61.6% vs 50.2%)"; h2_severity_by_timegroup.png - "Weekend fatal crashes, by day or night, more often killed 2+ people than weekday fatal crashes (7.3-7.5% vs 5.6-6.4%)"
Limitation / failure: proposal's 42% vs 31% used an exploratory definition and is not reproduced; WEEKEND_NHTSA is mechanically tied to night hours (direction check only); FARS has only fatal crashes and no exposure; Weekend-Day vs Weekday-Day difference CI lower bound is barely above 0 (0.0013 pp)

### T5 - H1 Rural vs urban multiple-fatality crashes
Owner: Gauri Maid | Date done: 2026-11-29 | Script: src/04_h1_rural.py | Command: python src/04_h1_rural.py
Input: data/processed/fars_clean.csv (+ outputs/logs/cleaning_summary.txt for validation only)                Output: outputs/tables/h1_rural_urban_table.csv, outputs/tables/h1_by_vehicles_occupants.csv, outputs/tables/h1_result.csv, outputs/figures/h1_rural_urban_ci.png (+ .csv), outputs/logs/h1_rural_log.txt
Question / hypothesis: H0: P(MULTI_FATAL=1 | Rural) = P(MULTI_FATAL=1 | Urban); Ha (one-sided): Rural > Urban
Variables + filters: MULTI_FATAL, AREA (VEH_GRP, OCC_GRP descriptive only); 328 of 36,297 rows excluded (AREA missing, RUR_URB 6/8/9); final n = 35,969 (Rural 14,442, Urban 21,527)
Method + why: one-sided two-proportion z-test, pooled SE (primary; enters Holm in T13) - binary outcome, two independent groups, directional Ha; Pearson chi-square without continuity correction as companion (proposal test); Wilson CIs per group; Newcombe CI for risk difference; log CI for RR; Woolf CI for OR
Assumption checks: ST_CASE unique PASS; MULTI_FATAL only 0/1 PASS; AREA only Rural/Urban PASS; all expected counts > 5 PASS (min 934.72); z^2 = chi-square PASS; observed direction matches Ha PASS; n and events match T1 cleaning_summary.txt PASS
Key result: n = 35,969; Rural 8.37% [7.93, 8.83] vs Urban 5.20% [4.91, 5.50]; risk difference = 3.17 pp, 95% CI [2.64, 3.72]; RR = 1.61 [1.49, 1.74]; OR = 1.67 [1.53, 1.81]; z = 11.99, one-sided p = 1.98e-33 (primary); chi-square(1) = 143.78, p = 3.96e-33; Cramer's V = 0.063; decision at alpha 0.05 (before Holm): reject H0
Plain-language meaning: among fatal crashes, rural crashes were about 1.6 times as likely as urban crashes to kill 2 or more people (association, not causation)
Figures/tables: h1_rural_urban_ci.png - "Rural fatal crashes killed 2 or more people more often than urban fatal crashes (8.4% vs 5.2%)"; h1_by_vehicles_occupants.csv - descriptive strata (rural rate higher in every VEH_GRP and in OCC_GRP 2 to 6+; reversed in OCC_GRP 0-1: Rural 0.24% vs Urban 0.55%)
Limitation / failure: unadjusted comparison; FARS has only fatal crashes and no exposure denominator, so this is severity given a fatal crash, not risk per mile; state clustering ignored in this bivariate test (addressed in H5)

### T6 - EDA and data problems
Owner: Rahel Abreham | Date done: 2026-11-30 | Script: src/03_eda.py | Command: python src/03_eda.py
Input: data/processed/fars_clean.csv                Output: outputs/tables/table1_by_area.csv, outputs/figures/eda_*.png and companion CSVs, outputs/logs/eda_findings.txt, report/sections/T6.md
Question / hypothesis: descriptive - characterize fatal-crash severity, data quality, timing, area, lighting, occupants, and EMS response
Variables + filters: 36,297 fatal crashes; AREA-stratified rates exclude 328 crashes with unknown AREA; hour plot excludes 253 with unknown HOUR; EMS summaries use 14,716 nonmissing response times
Method + why: categorical percentages and median/IQR for Table 1; crash-hour shares normalized within weekday/weekend; Wilson 95% CIs for MULTI_FATAL rates; grayscale charts at 300 dpi
Assumption checks: ST_CASE unique PASS; MULTI_FATAL matches FATALS >= 2 PASS; AREA categories valid PASS; Table 1 level percentages sum to 100%; six plots and source CSVs generated
Key result: 93.54% had one death; MULTI_FATAL prevalence = 6.46%; EMS response missing = 59.46% overall (54.89% rural; 62.35% urban); 7 data-problem findings recorded
Plain-language meaning: severity patterns differ across occupant, lighting, and area groups, while missingness and lack of an exposure denominator limit interpretation.
Figures/tables: outputs/figures/eda_1_fatals_distribution.png - "93.5% of fatal crashes had exactly one death"; outputs/figures/eda_4_rate_by_occupants_area.png - "2+ death shares rose with occupants: rural 0.2-32.3%, urban 0.5-20.5%"
Limitation / failure: EDA is descriptive and unadjusted; occupant count is mechanically tied to fatality count, and FARS fatal-crash data have no exposure denominator. The EMS boxplot uses a symlog scale so zero-minute values remain visible.
main

### T8 - Model dataset + baseline models (M0, M1)
Owner: Krish | Date done: Nov 30, 2026 | Script: src/09_logistic_model.py (part 1) | Command: python src/09_logistic_model.py
Input: data/processed/fars_clean.csv                Output: outputs/model/model_data.csv, model_dataset_summary.txt, coef_M0_M1.csv, model_comparison.csv
Question / hypothesis: H5 setup. Build one fixed set of model rows and the baseline models. M1 asks: before any controls, how much higher are the odds of 2+ deaths in a rural fatal crash?
Variables + filters: complete cases on AREA, LIGHT, NIGHT, WEEKEND, VEH_GRP, OCC_GRP, NONOCC_INV, COLL. Removed AREA 328, LIGHT 672, NIGHT 174, COLL 66 (total 1,240 = 3.42%). Final n = 35,057 with 2,275 multi fatal crashes (6.49%), 51 state clusters. All later models (M2-M4, T14, T15, T16) use exactly these rows.
Method + why: logistic regression (binary outcome), statsmodels logit with cluster-robust SE by STATE (crashes in one state share laws, roads and EMS, so they are not independent). References: Urban, Daylight, VEH_GRP 1, OCC_GRP 0-1, No MV collision.
Assumption checks: both models converged; M1 OR equals the 2x2 odds ratio on the same rows (PASS); every category level has >= 67 events (no level < 10); clustering widens the intercept SE by 40% (ratio 1.40) but leaves the RURAL SE almost unchanged (ratio 1.00).
Key result: n = 35,057; M0 baseline P(2+ deaths) = 0.0649; M1 rural OR = 1.674, 95% CI [1.537, 1.823], z = 11.83, p = 2.6e-32. M0 AIC 16845.29, BIC 16853.76; M1 AIC 16707.31, BIC 16724.24, McFadden R2 = 0.0083.
Plain-language meaning: before accounting for any crash characteristics, the odds that a fatal crash kills two or more people are about 1.7 times as high in rural areas as in urban areas (association, not causation).
Figures/tables: coef_M0_M1.csv and model_comparison.csv feed the model comparison table in T11 (no figure for T8).
Limitation / failure: unadjusted; rurality is tied to vehicles, occupants, lighting and collision type, which T11 adds. 3.42% of crashes dropped for missing predictors. FARS has fatal crashes only, so this is severity given a fatal crash, not crash risk.
### T7 - H4 Rural vs urban EMS response time
Owner: Pragya Kumari | Date done: 2026-12-01 | Script: src/07_h4_ems.py | Command: python src/07_h4_ems.py
Input: data/processed/fars_clean.csv                Output: outputs/tables/h4_missingness.csv, h4_descriptives.csv, h4_result.csv, outputs/figures/h4_ems_by_area.png (+ .csv), outputs/logs/h4_ems_log.txt, report/sections/T7.md
Question / hypothesis: H0: EMS response time equal for Rural and Urban; Ha (one-sided): Rural longer
Variables + filters: EMS_RESP_MIN, EMS_MISSING, AREA, MULTI_FATAL; 328 rows with AREA missing excluded (n = 35,969); tests use 14,619 rows with a recorded time (Rural 6,515, Urban 8,104); 21,350 missing (59.36%)
Method + why: one-sided Welch t (PRIMARY, as frozen in T2 spec; enters Holm in T13); Mann-Whitney U one-sided as supporting because times are right-skewed (skewness 3.50 rural, 6.87 urban); bootstrap median-difference CI (2,000 resamples, seed 501); Welch t on log(min+1) as sensitivity; chi-square EMS_MISSING x AREA
Assumption checks: ST_CASE unique, AREA only Rural/Urban, EMS_MISSING consistent, group counts match T1 log PASS; strong right skew confirmed (Welch CLT-robust at this n); chi-square min expected 5,870
Key result: median Rural 10 vs Urban 6 min; mean 12.63 vs 7.39; Mann-Whitney U = 37,994,149, one-sided p < 1e-300 (underflows to 0), rank-biserial r = 0.439, P(rural > urban) = 0.720; Welch mean diff 5.24 min, 95% CI [4.94, 5.54], t = 34.57, df = 11,361, p = 2.3e-249; median diff 4 min, bootstrap 95% CI [4, 4]; log-scale ratio 1.61 [1.57, 1.64]. Missing: Rural 54.89% vs Urban 62.35%, chi-square(1) = 199.70, p = 2.4e-45, V = 0.075; MULTI_FATAL % EMS present 6.82 [6.42, 7.24] vs missing 6.23 [5.92, 6.57]
Plain-language meaning: among fatal crashes with a recorded time, rural EMS arrival took longer than urban (association, not causation)
Figures/tables: h4_ems_by_area.png - "Rural fatal crashes had longer EMS response times than urban ones (median 10 vs 6 min), among the 41% of crashes with a recorded time"
Limitation / failure: 59% of times missing, more so in urban crashes, so the result covers recorded times only and bias direction is unknown; bootstrap median CI is degenerate [4, 4] because medians are whole minutes; no exposure or distance data. Welch t is primary per the frozen spec; Mann-Whitney is supporting and agrees.

### T11 - Main logistic models (M2-M4), comparison, diagnostics (H5)
Owner: Krish | Date done: Dec 3, 2026 | Script: src/09_logistic_model.py (complete, also reproduces T8) | Command: python src/09_logistic_model.py
Input: data/processed/fars_clean.csv (builds outputs/model/model_data.csv)
Output: outputs/model/coef_all_models.csv, model_comparison.csv, lr_tests.csv, diagnostics.txt, rural_or_by_model.csv, m3b_road_sensitivity.csv, final_model_formula.txt, final_model.pickle (not in git, rebuilt by run_all.py); outputs/figures/model_forest_or.png + .csv; report/sections/T11.md
Question / hypothesis: H5. H0: after adjusting for vehicles, lighting, timing, collision type and people at risk, rural and urban fatal crashes have the same odds of 2+ deaths (OR = 1). Ha: rural OR > 1.
Variables + filters: model_data.csv, n = 35,057, 2,275 multi fatal (6.49%), 51 state clusters, same rows for every model. M2 = RURAL + VEH_GRP + LIGHT + WEEKEND*NIGHT + COLL; M3 = M2 + OCC_GRP + NONOCC_INV; M4 = M3 + RURAL:LIGHT. Optional M3b = M3 + ROAD on the 34,919 rows with ROAD (sensitivity only, ROAD missing for 138 model rows).
Method + why: logistic regression (binary outcome), cluster-robust SE by STATE; nested LR tests on ordinary fits; final model rule fixed in advance: M3 unless M4 has lower BIC AND LR p < 0.05.
Assumption checks: all models converged; max adjusted GVIF 2.55 (excluding the weekend x night terms by construction, max 3.24); every category level has >= 67 events; no OR with CI ratio > 20.
Key result: rural OR M1 1.674 [1.537, 1.823] -> M2 1.620 [1.488, 1.764] -> M3 1.416 [1.288, 1.558], p = 7.2e-13. McFadden R2: M1 0.0083, M2 0.0749, M3 0.2028, M4 0.2038. LR M2 vs M3 = 2153.8, df 5, p < 1e-300. LR M3 vs M4 = 17.25, df 3, p = 0.00063, but BIC M4 13640.96 > M3 13626.82, so final model = M3. M3b sensitivity: rural OR 1.468 [1.339, 1.611] vs M3 on same rows 1.422 [1.296, 1.560].
Plain-language meaning: among fatal crashes with the same vehicles, people at risk, lighting, timing and collision type, rural crashes still have about 1.4 times the odds of killing two or more people; more occupants explain about 38% of the rural excess odds (association, not causation).
Figures/tables: model_forest_or.png - After adjustment, rural fatal crashes still have 1.42 times the odds of 2+ deaths; more occupants raise the odds most (6+: OR 124), and head-on is the riskiest collision type (OR 1.60)
Limitation / failure: no data on speed, seat belt use or vehicle size, so the remaining rural OR may reflect these; occupant count is partly mechanical (2+ deaths needs 2+ people); severity given a fatal crash only, not crash risk.

### T14 - Quantified predictions with 95% CIs (H5)
Owner: Krish | Date done: Dec 3, 2026 | Script: src/10_prediction.py | Command: python src/10_prediction.py (needs 09_logistic_model.py run first; about 30 s)
Input: outputs/model/final_model.pickle (rebuilt by run_all.py), final_model_formula.txt, model_data.csv
Output: outputs/tables/prediction_profiles.csv, prediction_profile_diffs.csv, rural_effect_probability.csv; outputs/figures/prediction_profiles_ci.png + .csv; outputs/logs/prediction_log.txt; report/sections/T14.md
Question / hypothesis: H5 in probability terms. How likely is a fatal crash to kill 2+ people for realistic crash profiles, and how much does rural location add on average?
Variables + filters: final model M3 on the 35,057 model rows. Profiles A (1 vehicle, no MV collision, 0-1 occupants, daylight, weekday day), B (2 vehicles, head-on, 3 occupants, dark-unlit, weekend night), C (2 vehicles, angle, 2 occupants, dark-lit, weekday night), each rural and urban. Matching real crashes: A 1,422 rural / 874 urban, B 75 / 27, C 22 / 313 (all >= 20).
Method + why: get_prediction with the cluster-robust covariance for each profile; delta method for the rural minus urban difference per profile; average marginal effect of RURAL (get_margeff, discrete change) plus a cluster bootstrap by STATE (500 resamples, seed 501) of the average predicted difference (everyone rural minus everyone urban).
Assumption checks: every profile cell has >= 20 matching crashes; 500 of 500 bootstrap refits converged; delta-method and bootstrap CIs agree.
Key result: P(2+ deaths) A rural 0.0060 [0.0045, 0.0080], urban 0.0042 [0.0032, 0.0057]; B rural 0.2790 [0.2482, 0.3120], urban 0.2146 [0.1816, 0.2518]; C rural 0.0495 [0.0412, 0.0594], urban 0.0355 [0.0298, 0.0422]. Rural minus urban: A +0.18 pp [0.11, 0.24], B +6.44 pp [4.91, 7.97], C +1.40 pp [0.93, 1.88]. Average rural effect = +1.90 pp, 95% CI [1.39, 2.41] (delta method), bootstrap [1.39, 2.45]; average predicted probability 5.65% if all urban vs 7.55% if all rural.
Plain-language meaning: out of 100 fatal head-on crashes at night on an unlit road with three occupants, about 28 kill two or more people in rural areas vs about 21 in urban areas; across all crashes, rural location adds about 2 percentage points (association, not causation).
Figures/tables: prediction_profiles_ci.png - A rural night head-on crash has about a 28% chance (95% CI 25 to 31%) of killing two or more people, vs 21% for the same crash in an urban area
Limitation / failure: probabilities are conditional on the crash already being fatal; profile C rural rests on only 22 real crashes; the model omits speed, seat belt use and vehicle size.

### T10 - H3 Lighting and severity
Owner: Rahel Abreham | Date done: 2026-12-03 | Script: src/06_h3_lighting.py | Command: python src/06_h3_lighting.py
Input: data/processed/fars_clean.csv                Output: outputs/tables/h3_result.csv, outputs/tables/h3_rates.csv, outputs/figures/h3_light_by_area.png, report/sections/T10.md
Question / hypothesis: H0: MULTI_FATAL rate is equal across LIGHT levels; Ha: at least one level differs
Variables + filters: FATALS, MULTI_FATAL, LIGHT; 708 rows excluded for missing LIGHT; primary n = 35,589; adjusted RURAL model n = 35,297
Method + why: primary Pearson chi-square LIGHT x MULTI_FATAL; pairwise 2x2 chi-square vs Daylight with Holm correction; ANOVA/Welch/Kruskal retained for continuity; rural-adjusted logistic LR test
Assumption checks: 93.53% of known-LIGHT crashes had one death; median Levene F = 8.60, p = 1.06e-05; minimum primary expected count = 102.89; all expected counts > 5
Key result: chi-square(3) = 27.04, p = 5.76e-06 (before H1-H4 Holm correction); Cramer's V = 0.0276; adjusted LIGHT LR(3) = 2.19, p = 0.535
Plain-language meaning: lighting groups differed slightly in unadjusted severity share, but adding lighting to a rural-only logistic model did not improve fit.
Figures/tables: outputs/figures/h3_light_by_area.png - "Rural 2+ death share was higher than urban in 4 of 4 lighting groups"; outputs/tables/h3_rates.csv contains Wilson 95% intervals.
Limitation / failure: the primary test is unadjusted; the adjusted comparison uses only crashes with known AREA and includes state-clustered standard errors for adjusted odds ratios. FARS has no exposure denominator.
### T13 - H1-H4 summary, Holm correction and audit
Owner: Gauri Maid | Date done: 2026-12-03 | Script: src/08_hypothesis_summary.py | Command: python src/08_hypothesis_summary.py
Input: outputs/tables/h1_result.csv, h2_result.csv, h3_result.csv, h4_result.csv, h1_rural_urban_table.csv, h2_tables.csv, h3_rates.csv, h4_descriptives.csv, h4_missingness.csv; report/sections/T5.md, T9.md, T10.md, T7.md (audited, not modified)                Output: outputs/tables/hypothesis_summary.csv, outputs/figures/hypothesis_effects.png (+ .csv), outputs/logs/hypothesis_audit.txt, outputs/logs/hypothesis_summary_log.txt, report/sections/T13.md
Question / hypothesis: do the H1-H4 primary results survive family-wise error control (Holm, alpha 0.05)?
Variables + filters: one primary row per hypothesis - H1 "(primary)" one-sided z (p_one_sided); H2 "(primary)" one-sided z (p_one_sided); H3 primary=True Pearson chi-square LIGHT x MULTI_FATAL (p_value); H4 "(primary" one-sided Welch t (p_one_sided; Mann-Whitney not used); no companion/secondary/sensitivity rows entered Holm
Method + why: statsmodels multipletests(method="holm") on full-precision raw p from the saved CSVs; verified by manual step-down (alpha/4, /3, /2, /1) - decisions and adjusted p agree exactly
Assumption checks: exactly one primary row per H PASS; raw p finite in [0, 1] PASS; family size 4 PASS; plotted CIs contain estimates PASS
Key result: Holm order H4 (raw 2.27e-249, thr 0.0125, adj 9.07e-249), H2 (6.53e-92, 0.0167, 1.96e-91), H1 (1.98e-33, 0.025, 3.96e-33), H3 (5.76e-06, 0.05, 5.76e-06) - all four reject H0. Effects: H1 RD 3.17 pp [2.64, 3.72]; H2 night-share diff 11.38 pp [10.29, 12.46]; H3 Cramer's V 0.028 (Dark-Lit lowest 5.22%); H4 mean diff 5.24 min [4.94, 5.54]
Plain-language meaning: all four associations remain after multiple-testing control, but H3 is very small and reflects lower severity in Dark-Lit crashes; associations, not causation
Figures/tables: hypothesis_effects.png - "All four H1-H4 associations remained statistically significant after Holm correction, but they are measured on different scales and differ in practical size" (four panels, separate scales)
Audit: T5 PASS, T9 PASS, T10 ISSUE (7 minor), T7 ISSUE (7 minor), 0 critical - details in outputs/logs/hypothesis_audit.txt; sections not edited
Limitation / failure: H1-H4 are bivariate and ignore state clustering (p-values may be too small); H4 covers only crashes with recorded EMS time (59.4% missing); FARS is fatal-crash-only with no exposure; H5 handles adjustment
### T15 - Model performance, calibration, and failure analysis
Owner: Rahel Abreham | Date done: 2026-12-03 | Script: src/11_evaluation.py | Command: python src/11_evaluation.py
Input: outputs/model/model_data.csv, outputs/model/final_model_formula.txt                Output: outputs/tables/performance.csv, performance_by_fold.csv, oof_predictions.csv, confusion_matrices.csv, failure_analysis.csv, calibration_summary.csv, calibration_deciles.csv, false_negative_profiles.csv; outputs/figures/eval_roc_pr.png, eval_calibration.png, eval_confusion.png; report/sections/T15.md
Question / hypothesis: n/a - estimate out-of-fold predictive performance and describe calibration and errors for M2 and the T11 final model
Variables + filters: MULTI_FATAL and T11 predictors; same fixed complete-case n = 35,057 used in model development; 2,275 multi-fatal crashes (6.49%)
Method + why: five-fold StratifiedKFold (shuffle=True, random_state=501); fold-mean and SD for majority accuracy, ROC-AUC, average precision, prevalence, Brier score, and log loss; 1,000 outcome-stratified bootstrap resamples for OOF ROC-AUC and PR-AUC CIs; final-model confusion metrics at 0.5 and threshold closest to 70% OOF sensitivity; calibration intercept/slope and decile reliability; subgroup FNR/FPR by AREA, LIGHT, OCC_GRP, COLL, and NONOCC_INV
Assumption checks: all 10 model-fold fits converged; every row received one held-out prediction; all fold test sets contained both outcome classes; confusion counts sum to n
Key result: final ROC-AUC = 0.834 [0.827, 0.841], PR-AUC = 0.233 [0.221, 0.246] vs prevalence baseline 0.065; majority-class accuracy = 93.51%; at threshold 0.5 sensitivity = 0.004, while threshold 0.0970 gives sensitivity = 0.699 and specificity = 0.788; calibration intercept = -0.027, slope = 0.986
Plain-language meaning: the final model ranks multi-fatal crashes better than M2, but predicting them requires a lower threshold and produces many false positives; the accuracy baseline alone is misleading.
Figures/tables: eval_roc_pr.png - the T11 final model has higher out-of-fold ROC-AUC and PR-AUC than M2; eval_calibration.png - decile-level predictions track observed frequencies; eval_confusion.png - a sensitivity-oriented threshold catches substantially more multi-fatal crashes but increases false positives.
Limitation / failure: performance is evaluated only among fatal crashes and does not estimate risk per mile or nonfatal-crash performance. Threshold and subgroup rates are descriptive; FARS lacks speed, belt-use, and vehicle-size variables that may help explain errors.

### T16 - EMS response-time sensitivity for H5
Owner: Pragya Kumari | Date done: 2026-12-03 | Script: src/12_ems_sensitivity.py | Command: python src/12_ems_sensitivity.py (needs 09_logistic_model.py run first)
Input: outputs/model/model_data.csv, outputs/model/final_model_formula.txt, data/processed/fars_clean.csv (EMS_RESP_MIN only, merged on ST_CASE)                Output: outputs/model/ems_sensitivity.csv, outputs/figures/ems_sensitivity_or.png (+ .csv), outputs/logs/ems_sensitivity_log.txt, report/sections/T16.md
Question / hypothesis: does the rural OR for 2+ deaths (H5) change when restricted to crashes with a recorded EMS time, and when log EMS response time is added? Sensitivity only, not the main model.
Variables + filters: final model M3 formula; (a) all 35,057 model rows (2,275 events); (b) 14,325 rows with EMS_RESP_MIN (985 events; 20,732 missing = 59.1%); (c) = (b) + np.log1p(EMS_RESP_MIN); 51 state clusters in (a)
Method + why: logistic regression with cluster-robust SE by STATE (same as T11); the same formula is fit on the full and the EMS subsample so the sample change and the EMS adjustment are separated; OR for 10 vs 5 min = exp(b x (log1p(10) - log1p(5))), CI by scaling the coefficient CI
Assumption checks: ST_CASE unique in both files and merge keeps 35,057 rows; model (a) reproduces T11 M3 (OR 1.416); all three models converged
Key result: rural OR (a) 1.416 [1.288, 1.558], p = 7.2e-13; (b) 1.427 [1.276, 1.596], p = 4.7e-10; (c) 1.419 [1.263, 1.595], p = 4.2e-09. log1p EMS OR per 1-unit log = 1.015 [0.926, 1.112], p = 0.751; implied OR 10 vs 5 min = 1.009 [0.955, 1.066]
Plain-language meaning: among crashes with a recorded time, the rural odds ratio stays about 1.4 whether or not response time is in the model, and response time itself shows no clear association with 2+ deaths (association, not causation)
Figures/tables: outputs/figures/ems_sensitivity_or.png (+ .csv) - "The rural odds ratio stayed at about 1.4 whether or not EMS response time was in the model"; table outputs/model/ems_sensitivity.csv
Limitation / failure: 59% of EMS times are missing, more often in urban crashes (62% vs 55%), so the subsample is not random (rural share 44.6% vs 40.1% in all rows); EMS response may be a mediator between rurality and deaths, so adjusting for it can mask part of the rural effect; severity given a fatal crash only.

### T18 - Practical impact and uncertainty
Owner: Gauri Maid | Date done: 2026-12-04 | Script: src/13_practical_impact.py (synthesis only) | Command: python src/13_practical_impact.py
Input: outputs/tables/hypothesis_summary.csv, h1_rural_urban_table.csv, h2_tables.csv, h3_rates.csv, h3_result.csv, h4_missingness.csv, prediction_profiles.csv, prediction_profile_diffs.csv, rural_effect_probability.csv, performance.csv, confusion_matrices.csv, calibration_summary.csv, calibration_deciles.csv, failure_analysis.csv, false_negative_profiles.csv; outputs/model/rural_or_by_model.csv, ems_sensitivity.csv, model_comparison.csv, final_model_formula.txt                Output: outputs/tables/practical_impact_summary.csv, outputs/figures/practical_impact.png (+ .csv), outputs/logs/practical_impact_log.txt, report/sections/T18.md
Question / hypothesis: what do H1-H5, T14-T16 mean in practice for state DOT safety analysts, traffic-safety program managers and rural EMS planners, and how uncertain are they?
Variables + filters: no new inferential model fitted; all values read from saved outputs; only derived quantities are Wilson CIs for sensitivity/specificity from saved out-of-fold confusion counts (figure panel 3)
Method + why: 11-row practical impact table (estimate, CI, unit, evidence, interpretation, limitation, source_file); 3-panel assertion-evidence figure with separate scales; automated traceability check of every number in T18.md
Assumption checks: final formula = M3 PASS; M4 BIC > M3 BIC PASS; rural OR matches T11/T16 PASS; FN profile counts sum to FN total PASS; all T18 numbers traced (78 tokens) PASS; no causal / per-mile / "perfect" / darkness-increases-severity wording PASS
Key result: robust - rural association: H1 +3.17 pp [2.64, 3.72]; adjusted OR 1.42 [1.29, 1.56] (M1 1.67); average probability effect +1.9 pp [1.39, 2.41] (cluster bootstrap [1.39, 2.45]); EMS subsample OR 1.43 [1.28, 1.60], EMS-adjusted 1.42 [1.26, 1.60]. Prediction: ROC-AUC 0.834 [0.827, 0.841], PR-AUC 0.233 [0.221, 0.246] vs prevalence 0.065; threshold 0.5 detects 9 of 2,275; threshold 0.097 sensitivity 69.9%, specificity 78.8%, precision 18.6%, 6,942 false positives; calibration intercept -0.027, slope 0.986
Plain-language meaning: among fatal crashes, rural location is consistently associated with more 2+ death crashes (about 2 pp on average, 6.4 pp for profile B); the model ranks crashes well but is a screening aid only with a low threshold and many false alarms (association, not causation)
Figures/tables: practical_impact.png - panel titles: "Rural fatal crashes kept about 1.4 times the odds of 2+ deaths after adjustment and in both EMS sensitivity models"; "Absolute rural-urban gaps depend on the crash profile: +6.4 pp for head-on weekend-night crashes (27.9% vs 21.5%); below 1% in both areas for single-vehicle daytime crashes"; "At the default 0.5 threshold the model finds 0.4% of multi-fatality crashes; a 0.097 threshold finds 70% but flags 21% of single-fatality crashes"
Limitation / failure: key model limitation - all 67 multi-fatal 0-1 occupant crashes and 120 of 127 with pedestrians/cyclists missed; urban miss rate 44.5% vs rural 16.8%; EMS time missing for 59.1% of model rows and EMS OR 10 vs 5 min 1.01 [0.95, 1.07] (no clear association; possible mediator); H3 lighting association tiny and not detectable after rural adjustment; thin profile support (urban B n = 27, rural C n = 22); fatal-crash-only data, no exposure, omitted speed/belt/vehicle size, bivariate tests ignore state clustering
