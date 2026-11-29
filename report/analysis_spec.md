# Analysis Specification - H1 to H5 (Task T2)

DSE 501 - FARS 2024: When Fatal Crashes Turn Deadlier
Status: frozen before any hypothesis-testing code is written. Changes require a note in the "Change log" at the end.

This document contains **no results**. The only counts quoted are from `outputs/logs/cleaning_summary.txt` (T1), with the source given every time. All result numbers will come from files written by the scripts listed in README section 1.

---

## 0. Common rules for all hypotheses

| Item | Rule |
|---|---|
| Unit of analysis | One row = one **fatal** crash (`ST_CASE`). 36,297 rows in `data/processed/fars_clean.csv` (cleaning_summary.txt). |
| Outcome | `MULTI_FATAL` = 1 if `FATALS` >= 2, else 0. Prevalence 2,343 / 36,297 (cleaning_summary.txt). `FATALS` is used directly only for the H3 continuity analysis. |
| Population of inference | Severity **given that a fatal crash occurred**. FARS has no non-fatal crashes and no exposure data (VMT, trips), so no result can describe crash *risk* or *rate per mile*. |
| Missing data | Complete-case analysis per hypothesis. We drop only the rows missing a variable that hypothesis uses. Every script logs the rows used and dropped. Missing codes are fixed in README "Frozen definitions". Nobody re-codes them in an analysis script. |
| Alpha | 0.05. One-sided where the proposal's Ha says "more", "bigger" or "longer" (H1, H2, H4, H5). Two-sided where Ha says "differ" (H3). |
| Multiple testing | Holm across the four primary H1-H4 p-values (section 6). |
| Confidence intervals | Always 95%, **two-sided**, even when the test is one-sided, so the effect size can be read in both directions. |
| Seed | 501 for every random step (bootstrap, any resampling). |
| Software | pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib only. |
| Language | "is associated with", "higher among", never "causes", "leads to" or "increases risk of". |
| Outputs | Every reported number goes to a CSV/TXT in `outputs/tables`, `outputs/model` or `outputs/logs`. Every figure goes to `outputs/figures` as a 300 dpi grayscale-friendly PNG, with a CSV of the same name holding the data behind it. |

---

## H1 - Rural vs urban (script `src/04_h1_rural.py`, task T5)

**Motive.** If a rural fatal crash is more likely to kill two or more people, rural trauma systems and state DOTs need to plan for more simultaneous victims per call. That means more mutual-aid units, air-medical activation and rural road countermeasures aimed at high-severity crash types.

**Hypotheses** (proposal wording, made precise)
- H0: P(MULTI_FATAL = 1 | Rural) = P(MULTI_FATAL = 1 | Urban)
- Ha (one-sided): P(MULTI_FATAL = 1 | Rural) > P(MULTI_FATAL = 1 | Urban)

**Variables.** `MULTI_FATAL`, `AREA` (Rural / Urban; `RURAL` 1/0).

**Rows used.** Rows with non-missing `AREA`. We expect 35,969 (36,297 minus 328 with `RUR_URB` 6/8/9, from cleaning_summary.txt). The script must confirm this.

**Primary method and why.** Two-proportion comparison on a 2 x 2 table (AREA x MULTI_FATAL).
- **Primary test (used for Holm):** one-sided two-proportion z-test (pooled SE), Ha: p_rural > p_urban. The outcome is binary and the comparison is directional. With about 2,300 events, the normal approximation is accurate even though the outcome is imbalanced (~6.5%).
- **Reported alongside:** Pearson chi-square test of independence, with no continuity correction so that chi-square = z^2. This is the test named in the proposal and is kept for continuity. It is two-sided by construction.

**Effect sizes to report (each with 95% CI)**
- Risk difference p_rural - p_urban (Newcombe hybrid-score CI).
- Risk ratio p_rural / p_urban (log-method CI).
- Odds ratio (Woolf log-method CI).
- Cramer's V (= |phi| for a 2 x 2 table). Report its point value with a qualitative note: it is small for a rare outcome, so read it next to the RR.
- Group n, events and rate for each area, each rate with a Wilson 95% CI.

**Assumptions to check**
- Independence of crashes: one row per crash, `ST_CASE` unique (asserted in 01_clean.py). Note that crashes within a state may be correlated. H5 addresses this with cluster-robust SEs.
- All expected cell counts >= 5 (log the expected table).
- The direction of the observed difference matches Ha before reading the one-sided p.

**Sensitivity analysis.** Examine rural-versus-urban MULTI_FATAL rates within VEH_GRP and OCC_GRP. This checks whether the unadjusted rural difference may partly reflect crash composition and motivates H5.

**Practical question answered.** "Given that a crash was fatal, how much more likely is it to have killed two or more people if it happened on a rural rather than an urban road?"

---

## H2 - Weekend nights (script `src/05_h2_timing.py`, task T9)

**Motive.** Enforcement (impaired-driving checkpoints) and EMS staffing are scheduled by day and shift. If night crashes are a larger share of weekend fatal crashes, that supports concentrating night-shift resources on weekends. The secondary severity breakdown shows whether those crashes are also deadlier.

**Hypotheses** (proposal wording)
- H0: P(NIGHT = 1 | WEEKEND = 1) = P(NIGHT = 1 | WEEKEND = 0)
- Ha (one-sided): P(NIGHT = 1 | WEEKEND = 1) > P(NIGHT = 1 | WEEKEND = 0)

**Variables.**
- Primary: `NIGHT` (HOUR_C 18-23 or 0-5) and `WEEKEND` (Sat/Sun).
- Secondary: `MULTI_FATAL`.
- Sensitivity: `WEEKEND_NHTSA`.

**Rows used.** Rows with non-missing `NIGHT`. We expect 36,044 (36,297 minus 253 with HOUR 99, from cleaning_summary.txt). `WEEKEND` is never missing.

**Note on the proposal's 42% vs 31%.** The proposal quoted night shares of 42% vs 31% from an exploratory definition that we cannot reliably reproduce. We do not try to match those values. The final analysis uses only the frozen definitions above, and the report will say so explicitly.

**Primary method and why.**
- **Primary test (used for Holm):** one-sided two-proportion z-test comparing the night share on weekends vs weekdays. Both variables are binary, and Ha is directional ("bigger share on weekends").
- **Reported alongside:** Pearson chi-square test of WEEKEND x NIGHT (2 x 2, no continuity correction), the proposal's test.
- **Secondary (descriptive, not in Holm):** the MULTI_FATAL rate in the four groups Weekday-Day, Weekday-Night, Weekend-Day and Weekend-Night. Each group gets n, events, rate and a Wilson 95% CI, plus a 4 x 2 chi-square. This links timing to severity and feeds the `WEEKEND*NIGHT` term in H5.

**Effect sizes to report (each with 95% CI)**
- Night share on weekends and on weekdays (Wilson CIs).
- Difference in night share, weekend minus weekday (Newcombe CI).
- Ratio of night shares (log CI).
- Cramer's V for WEEKEND x NIGHT.
- Secondary: MULTI_FATAL rate per group (Wilson CI), and each group's rate difference vs Weekday-Day.

**Assumptions to check**
- Expected counts >= 5 in both tables.
- Independence of crashes (as H1).
- Check the definitional overlap: NIGHT and the Sat/Sun boundaries split Friday-night and Sunday-night crashes. Log counts by DAY_WEEK x NIGHT so readers can see where the boundary falls.

**Sensitivity analysis.** Repeat the primary test and effect sizes with `WEEKEND_NHTSA` (Fri 18:00 - Mon 05:59) in place of `WEEKEND`. Caveat to state: under this definition, weekend hours are partly defined by night hours. Weekend-day is restricted to Sat/Sun 06:00-17:59, so the night share is mechanically inflated. Read the sensitivity result as "does the direction hold", not as an independent estimate.

**Practical question answered.** "Are fatal crashes on weekends more concentrated at night than on weekdays? And among fatal crashes, is weekend-night the time block with the highest share of multi-fatality crashes?"

---

## H3 - Lighting (script `src/06_h3_lighting.py`, task T10)

**Motive.** Roadway lighting is something agencies can actually change. If dark-unlit fatal crashes are more often multi-fatal than daylight crashes, that supports prioritising lighting and visibility treatments on unlit corridors. The rural adjustment checks that this is not just "unlit roads are rural roads".

**Hypotheses** (proposal wording, two-sided)
- H0 (proposal): mean FATALS per crash is equal across the four LIGHT groups.
- Ha (proposal): mean FATALS differs in at least one LIGHT group.
- **Primary H0 (approved plan update):** P(MULTI_FATAL = 1) is the same in every LIGHT group (LIGHT is independent of MULTI_FATAL).
- **Primary Ha:** P(MULTI_FATAL = 1) differs in at least one LIGHT group.

**Why the primary method changed.** The proposal specified one-way ANOVA on FATALS. Data inspection after the proposal showed that 93.5% of crashes have FATALS = 1 (33,954 / 36,297 MULTI_FATAL = 0, from cleaning_summary.txt). FATALS is therefore an extremely skewed count with almost no variation below the tail, and group variances are unequal. A comparison of means is dominated by a few very large crashes and mostly measures whether a crash had 2+ deaths. The team therefore made the binary MULTI_FATAL analysis primary. The ANOVA-family tests are kept only for continuity with the proposal. The report must say this was a **plan change after the proposal**, not the original method.

**Variables.** `LIGHT` (Daylight [ref], Dark-Unlit, Dark-Lit, Dawn/Dusk), `MULTI_FATAL`, `FATALS` (continuity only), `RURAL` (adjusted check), `STATE` (cluster).

**Rows used.**
- Primary and continuity analyses: rows with non-missing `LIGHT`. We expect 35,589 (36,297 minus 708 with LGT_COND 6-9, from cleaning_summary.txt).
- Rural-adjusted check: rows with non-missing `LIGHT` and `AREA`. The script logs this n.

**Primary method and why.**
- **Primary test (used for Holm):** Pearson chi-square test of independence, LIGHT (4 levels) x MULTI_FATAL (df = 3), two-sided. This fits a binary outcome across 4 nominal groups and needs no normality or equal-variance assumption.
- **Group rates:** n, events and MULTI_FATAL rate per LIGHT group, each with a Wilson 95% CI. Wilson is chosen over Wald because it behaves well for proportions near 0.
- **Rural-adjusted logistic check (not in Holm):** compare the logits `MULTI_FATAL ~ RURAL` and `MULTI_FATAL ~ RURAL + C(LIGHT)` on the same rows. Use a likelihood-ratio test for C(LIGHT) (df = 3). Report the LIGHT odds ratios vs Daylight with cluster-robust (STATE) 95% CIs, plus a cluster-robust Wald test of the three LIGHT coefficients. The LR test assumes independent rows, so the robust Wald test is the check against state clustering.
- **Continuity only (not in Holm, not interpreted as primary):** one-way ANOVA, Welch ANOVA (unequal variances) and Kruskal-Wallis on FATALS by LIGHT. Report group mean FATALS with 95% CI and group SDs, plus Levene's test to document the unequal variances.

**Effect sizes to report (each with 95% CI where defined)**
- MULTI_FATAL rate per LIGHT group (Wilson).
- Rate difference of each group vs Daylight (Newcombe).
- Cramer's V for the 4 x 2 table.
- Adjusted ORs vs Daylight (cluster-robust CI).
- Continuity: group means of FATALS (t-based CI) and eta-squared from the ANOVA.

**Assumptions to check**
- Expected counts >= 5 for the chi-square.
- Standardised (adjusted) residuals per cell, to show which LIGHT groups drive any difference.
- For the logistic check: no empty event cells by LIGHT x RURAL, and the model converges.
- For the continuity tests, *document* that their assumptions fail: FATALS skew and the share equal to 1, and the Levene result. This is why they are not primary.

**Sensitivity analysis.** Stratify by AREA: repeat the LIGHT x MULTI_FATAL chi-square and Wilson rates separately for Rural and Urban crashes. Lighting and rurality are confounded (unlit roads are mostly rural), and the stratified tables show whether the lighting pattern exists within each area.

**Practical question answered.** "Among fatal crashes, are crashes in dark conditions (especially unlit) more likely to kill two or more people than daylight crashes? Does this hold after accounting for rural location?"

---

## H4 - EMS response time (script `src/07_h4_ems.py`, task T7)

**Motive.** EMS response time is a planning lever for EMS agencies and state trauma systems, through station siting, staffing and air-medical coverage. Measuring how much longer rural responses are, among fatal crashes, quantifies the rural access gap. The missingness analysis shows how far this field can be trusted.

**Hypotheses** (proposal wording)
- H0: mean EMS_RESP_MIN (Rural) = mean EMS_RESP_MIN (Urban)
- Ha (one-sided): mean EMS_RESP_MIN (Rural) > mean EMS_RESP_MIN (Urban)

**Variables.** `EMS_RESP_MIN` (EMS arrival minus EMS notification, minutes; > 180 set to missing), `EMS_MISSING`, `AREA`, plus `MULTI_FATAL` and `STATE` for the missingness table.

**Rows used.**
- Missingness table: all rows with non-missing `AREA` (35,969 expected).
- Tests: rows with non-missing `EMS_RESP_MIN` and `AREA`. From cleaning_summary.txt we expect 6,515 Rural + 8,104 Urban. The script confirms this.
- 21,581 of 36,297 rows have missing EMS_RESP_MIN (cleaning_summary.txt), roughly 59%. This is the main threat to H4.

**Primary method and why.**
- **Step 1, missingness table (before any test):** EMS_MISSING rate by AREA, by MULTI_FATAL and by STATE (top/bottom states), with a chi-square of EMS_MISSING x AREA. If missingness differs by area, the H4 comparison applies only to crashes with a recorded time, and the report must say so.
- **Primary test (used for Holm):** one-sided Welch t-test, Ha: mean rural > mean urban. The proposal named a t-test. Welch is used because the group SDs differ (cleaning_summary.txt shows different spreads), and the large n makes the t-test robust to skew through the CLT.
- **Reported alongside:** one-sided Mann-Whitney U test (rural > urban), which is robust to the right skew and outliers in response times. The effect size for it is the common-language effect size P(rural time > urban time), derived from U.
- **Bootstrap:** 95% percentile CI for the **difference in medians** (rural minus urban). Use 2,000 resamples, resampled within each AREA group, seed 501. The median is the more representative "typical" response time for skewed data.

**Effect sizes to report (each with 95% CI)**
- Mean difference with its Welch 95% CI.
- Median per group and median difference with its bootstrap 95% CI.
- Common-language effect size from U.
- Per-group n, mean, SD, median and IQR.

**Assumptions to check**
- Right skew per group (histogram/box plot, skewness logged). This justifies Mann-Whitney and the median.
- Unequal variances (SD ratio, Levene), which justifies Welch.
- Independence (one row per crash; state clustering noted as a limitation).
- The missingness pattern (Step 1), which bounds what population the result describes.
- The effect of the 180-minute cap: log how many rows the cap removed per area. The total is 46 (cleaning_summary.txt).

**Sensitivity analysis.** Repeat the Welch comparison using log(EMS_RESP_MIN + 1), and compare conclusions with Mann-Whitney U and the bootstrap median difference.

**Practical question answered.** "Among fatal crashes with a recorded EMS time, how many more minutes does EMS typically take to arrive at rural crashes than at urban crashes? How complete is that record?"

---

## H5 - Rural after controls (script `src/09_logistic_model.py`, tasks T8 + T11)

**Motive.** Rural crashes differ from urban ones in type: more single-vehicle, head-on, dark-unlit and higher-occupancy crashes. Stakeholders need to know whether the rural excess in multi-fatality crashes remains after these crash characteristics are accounted for, or whether it reflects the mix of crash types. The answer determines whether rural-specific or crash-type-specific countermeasures are the better target.

**Hypotheses** (proposal wording)
- H0: beta_RURAL = 0 (OR_RURAL = 1) in the selected adjusted model.
- Ha (one-sided): beta_RURAL > 0 (OR_RURAL > 1).

**Variables.** `MULTI_FATAL` (outcome), `RURAL`, `VEH_GRP`, `LIGHT`, `WEEKEND`, `NIGHT`, `COLL`, `OCC_GRP`, `NONOCC_INV`, and `STATE` (clusters). Optional: `ROAD`. Sensitivity: `EMS_RESP_MIN`.
Reference levels: RURAL 0 (Urban), LIGHT Daylight, VEH_GRP 1, OCC_GRP 0-1, COLL No MV collision.

**Rows used.** One common complete-case sample: rows with non-missing values on **every** M4 variable (MULTI_FATAL, RURAL, VEH_GRP, LIGHT, WEEKEND, NIGHT, COLL, OCC_GRP, NONOCC_INV). M0-M4 are all fitted on this same sample so that LR tests and BIC are comparable. The script logs n, events and rows dropped by reason. M3b, if fitted, also requires non-missing ROAD and is compared with M3 refitted on the M3b sample.

**Nested models** (statsmodels formula; logit link; `cov_type="cluster"`, groups = STATE)

| Model | Formula (RHS) | Purpose |
|---|---|---|
| M0 | `1` | Intercept-only baseline |
| M1 | `RURAL` | Unadjusted rural association |
| M2 | `RURAL + C(VEH_GRP) + C(LIGHT) + WEEKEND*NIGHT + C(COLL)` | Proposal-based adjusted model (WEEKEND*NIGHT expands to WEEKEND + NIGHT + WEEKEND:NIGHT) |
| M3 | M2 `+ C(OCC_GRP) + NONOCC_INV` | Adds people exposed in vehicles and non-occupant involvement (occupant count bounds the chance of 2+ deaths) |
| M4 | M3 `+ RURAL:C(LIGHT)` | Does the lighting association differ between rural and urban crashes? |
| M3b (exploratory) | M3 `+ C(ROAD)` | Exploratory only; fitted only if VIF < 5; never replaces M3 |

**Primary method and why.** Multivariable logistic regression. The outcome is binary and imbalanced (~6.5%). There are about 2,300 events for roughly 20 parameters, which is comfortably above 10 events per parameter, so ordinary ML logistic regression is appropriate without penalisation or rare-event correction. Crashes in the same state share reporting practices, EMS systems and road networks, so we use cluster-robust SEs by STATE for all coefficient CIs and Wald tests.

**Model selection rule (frozen).** Use M3, unless M4 has a lower BIC **and** the M3-vs-M4 likelihood-ratio test has p < 0.05. H5 is tested on the selected model. M3b = M3 + C(ROAD) is exploratory and fitted only if adding ROAD does not create problematic multicollinearity (VIF < 5). It does not alter the pre-specified M3/M4 final-model selection rule.

**Effect sizes to report (each with 95% CI)**
- OR_RURAL in M1 (unadjusted) and in M2, M3 and M4/selected model (adjusted), each with a cluster-robust 95% CI and a one-sided p for the selected model. The change from M1 to M3 shows how much of the rural association the covariates account for.
- All adjusted ORs of the selected model (table).
- Average marginal effect of RURAL (percentage-point difference in predicted MULTI_FATAL probability) with a delta-method 95% CI, which is easier for stakeholders to read than an OR.
- If M4 is selected: the rural OR within each LIGHT level (from the interaction), with CIs.
- Model comparison table: log-likelihood, df, AIC, BIC, McFadden pseudo-R^2, and the LR test (statistic, df, p) for M0->M1, M1->M2, M2->M3 and M3->M4.

**Assumptions to check**
- Multicollinearity: GVIF for each term in M3 (and M3b).
- Separation / sparse cells: event counts for each level of each categorical. OCC_GRP 0 has already been merged into 0-1 for this reason (01_clean.py). Also check convergence and look for extreme SEs.
- Events per parameter >= 10 (log events and parameter count).
- Number of STATE clusters (log it). Cluster-robust SEs need a reasonable number of clusters.
- Predictive performance and calibration are not assessed in H5. They are evaluated separately in T15 using out-of-fold predictions, calibration plots, Brier score, ROC-AUC and PR-AUC.
- Influence: refit the selected model leaving out one state at a time and log the range of OR_RURAL.
- Linearity in the logit does not apply, since every predictor is categorical or binary.
- **Known limitation:** the LR tests and BIC use the ordinary ML likelihood, which assumes independent rows. Cluster-robust Wald tests are reported next to each LR test as the check.

**Sensitivity analysis (EMS model, script `src/12_ems_sensitivity.py`, T16).** Fit the selected model plus `EMS_RESP_MIN` on rows with a recorded EMS time, and refit the selected model without EMS on that **same** subsample. Compare OR_RURAL between the two fits. This is not the main model for two reasons: about 59% of rows lack EMS_RESP_MIN (cleaning_summary.txt), and EMS response time may lie on the path between rurality and death (a mediator), so adjusting for it would remove part of the association we want to measure. The interpretation must be labelled "sensitivity, restricted subsample, possible mediator".

**Practical question answered.** "If we compare rural and urban fatal crashes that look alike on vehicles, lighting, timing, collision type, occupants and pedestrian involvement, are rural crashes still more likely to kill two or more people? By how much?"

---

## 6. Multiple testing

- **Family:** the four primary confirmatory tests, one p-value each.

| Hypothesis | p-value entering Holm |
|---|---|
| H1 | One-sided two-proportion z-test, Rural > Urban |
| H2 | One-sided two-proportion z-test, night share Weekend > Weekday |
| H3 | Pearson chi-square, LIGHT x MULTI_FATAL (df 3) |
| H4 | One-sided Welch t-test, Rural > Urban |

- **Procedure:** Holm step-down at family-wise alpha = 0.05 (`statsmodels.stats.multitest.multipletests(method="holm")`). Sort the p-values in ascending order, p(1) <= ... <= p(4). Reject H(k) while p(k) <= 0.05 / (4 - k + 1), and stop at the first failure. Report both raw and Holm-adjusted p-values in `outputs/tables/hypothesis_summary.csv` (script `08_hypothesis_summary.py`, T13).
- **Not in the family:** the companion tests (chi-square for H1/H2, Mann-Whitney for H4, ANOVA/Welch/Kruskal-Wallis for H3), the secondary and sensitivity analyses, and the H3 adjusted check. They are interpreted as supporting evidence, labelled as such, and never used to claim significance on their own.
- **H5** is a separate model-based analysis, tested at alpha = 0.05 one-sided on the pre-specified selected model. It is reported with its CI and not added to the Holm family, because it re-uses the H1 contrast under adjustment and is not an independent question.
- If a companion test and its primary test disagree in conclusion, the report says so explicitly.

---

## 7. Limitations to state everywhere

Every results section, figure caption and slide that reports an H1-H5 result carries the relevant items below.

1. **Fatal crashes only.** FARS includes only crashes with at least one death within 30 days. Results describe severity *given a fatal crash*, not the probability that a crash becomes fatal.
2. **No exposure.** There are no vehicle-miles, trips or population at risk, so nothing here is a crash *rate*. "Rural crashes are more often multi-fatal" does not mean "rural driving is more dangerous per mile".
3. **Association, not causation.** These are observational, cross-sectional data. Unmeasured factors (speed, restraint use, alcohol, vehicle age, distance to trauma centre) may explain any association.
4. **Occupancy bounds the outcome.** A crash with one person in vehicles and no non-occupants cannot be multi-fatal. Unadjusted comparisons (H1-H3) partly reflect differences in how many people were involved. M3 addresses this only for H5.
5. **Missing data.** Each analysis is complete-case. EMS_RESP_MIN is missing for about 59% of crashes (cleaning_summary.txt) and probably not at random. LIGHT, AREA, NIGHT and COLL have smaller missing shares, given per variable in cleaning_summary.txt.
6. **Definitions matter.** NIGHT, WEEKEND, the LIGHT grouping (Dawn and Dusk merged), the EMS 180-minute cap and the RUR_URB coding are analyst choices, frozen in the README. The proposal's 42% vs 31% night-share figures came from a different exploratory definition and are not reproduced.
7. **Clustering.** Crashes within a state share reporting practices and systems. Only H5 (and the H3 adjusted check) use cluster-robust SEs. The bivariate tests treat crashes as independent, so their p-values may be too small.
8. **Single year.** FARS 2024 only. Results may not generalise to other years, and the data may be revised in later FARS releases.
9. **Rare outcome.** MULTI_FATAL prevalence is about 6.5%. Small absolute differences can produce large relative measures (RR, OR), so absolute differences are always reported next to relative ones.
10. **Reporting quality.** FARS fields such as EMS times and light condition are recorded by police and EMS, and quality varies by state.

---

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-11-29 | Spec created (T2). H3 primary method changed from ANOVA on FATALS (proposal) to chi-square on MULTI_FATAL; ANOVA family kept for continuity. H2 uses frozen NIGHT/WEEKEND definitions; proposal's 42% vs 31% not reproduced. | 93.5% of FATALS = 1, unequal group variances; exploratory definition not reproducible. |
