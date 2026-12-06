# Gauri Maid – Presentation Section (T21): Slide Content Plan

**Section:** Hypothesis testing → adjusted model → prediction → uncertainty and practical use
**Slides:** 4 | **Target time:** 4:30 (window 4:15–4:45)
**Style:** Assertion–evidence. The headline states the finding, one visual is the evidence, and the explanation goes in the speaker notes.
**Audience:** State DOT safety analysts, traffic-safety program managers and rural EMS planners.
**Number rule:** Every number below comes from a saved output file, listed per slide. Nothing has been recomputed.

**Story arc:**
1. We asked four questions rigorously.
2. Three show practically large differences and one is negligible.
3. The rural difference survives adjustment, but its absolute size depends on the crash profile.
4. The model can support prioritization only with a heavy false-alarm cost and clear limits.

---

## Slide 1 — Statistical approach

**1. Slide number:** 1

**2. Assertion headline:**
> We tested four pre-specified questions as one family, keeping the overall false-positive rate at 5%

**3. Purpose:** Show that the project went beyond descriptive comparisons. Each question had one pre-specified primary test, effects are reported with 95% CIs, and the Holm correction controlled family-wise error.

**4. On-slide text (minimal):** Build this as a four-row table, the slide's only visual.

| Question (fatal crashes) | Primary test | What we report |
|---|---|---|
| **H1** Rural vs urban: share with 2+ deaths | One-sided two-proportion z-test | Difference in percentage points + 95% CI |
| **H2** Weekend vs weekday: share at night | One-sided two-proportion z-test | Difference in percentage points + 95% CI |
| **H3** Lighting (4 groups): share with 2+ deaths | Chi-square test (df 3) | Cramér's V (effect size) |
| **H4** Rural vs urban: EMS response time | One-sided Welch t-test | Mean difference in minutes + 95% CI |

Footer strip, one line:
> Holm step-down correction · family-wise α = 0.05 · effect sizes and 95% CIs, not p-values alone

**5. Figure/file:** No existing figure fits. Build the table above as a native slide table: grayscale, bold H-labels, large font (≥ 20 pt), no formulas. Its content comes from `outputs/tables/hypothesis_summary.csv` (columns `primary_test` and `effect_name`).

**6. What to emphasize:** The right-hand column ("What we report"). It sets up the message of slide 2: effect sizes, not just p-values. Optionally put a thin bracket around all four rows labeled "one family → Holm".

**7. Speaker notes:**
- Before any modelling, we fixed four questions in our analysis specification: rural severity, weekend-night timing, lighting, and rural EMS response time.
- Each has one primary test chosen in advance: one-sided two-proportion z-tests for H1 and H2, a chi-square test across the four lighting groups for H3, and a one-sided Welch t-test for H4.
- Four tests raise the chance of at least one false positive, so we treated them as one family and applied the Holm correction, which holds the family-wise error rate at 5%.
- We report every effect with a 95% confidence interval, or Cramér's V for lighting. With tens of thousands of crashes almost anything is "significant", so size is what matters.
- Caveat: these tests are bivariate and ignore clustering within states. Slide 3 addresses that.

*Backup for Q&A (not scripted):* Companion and sensitivity tests were kept out of the Holm family. A manual step-down check matched the statsmodels decisions. The Welch test allows rural and urban response times to vary differently.

**8. Target speaking time:** 60 seconds

**9. Number sources:**

| Item | Source |
|---|---|
| Test names, df 3, effect types | `outputs/tables/hypothesis_summary.csv` (`primary_test`, `df`, `effect_name`) |
| Holm, α = 0.05 / 5% | `outputs/tables/hypothesis_summary.csv` (`holm_adjusted_p`, `reject_holm_alpha05`); method in `report/sections/T13.md` |

**10. Transition:**
> "So what did those four tests actually find — and which differences are big enough to matter?"

---

## Slide 2 — Main H1–H4 results

**1. Slide number:** 2

**2. Assertion headline:**
> All four associations survived Holm correction, but only rural severity, weekend nights and rural EMS delay are practically large — lighting is negligible

**3. Purpose:** Give the practical magnitude of each result, separate statistical significance from practical importance, and correct the intuitive (wrong) reading of lighting.

**4. On-slide text (minimal):** Place one callout beside each panel.

- **H1:** Rural **+3.17 pp** (95% CI 2.64–3.72)
- **H2:** Weekend nights **+11.38 pp** (10.29–12.46)
- **H3:** Cramér's V **0.028** — Dark-Lit *lowest*; not detectable after rural adjustment
- **H4:** Rural EMS **+5.24 min** (4.94–5.54) — recorded times only

Footer:
> All Holm-adjusted p < 0.001 · significant ≠ important

**5. Figure/file:** `outputs/figures/hypothesis_effects.png`

**6. What to emphasize:**
- **Layout.** The figure is tall: four stacked panels at 2700×4500 px. In PowerPoint, crop it into four panels and arrange them in a 2×2 grid:
  - top row: H1 and H2;
  - bottom row: H3 and H4.
- **Crop and keep.** Crop off the figure's own title, because the slide headline replaces it. Keep the footnote line "Error bars: 95% CIs… associations, not causal effects."
- **Emphasize:**
  - the gap between the rural and urban bars in H1 and H4;
  - the weekend bar in H2;
  - in H3, the **Dark-Lit bar (5.2%)**: put an outline or arrow on it labeled "lowest, not highest".

**7. Speaker notes:**
- **H1:** 8.37% of rural vs 5.20% of urban fatal crashes killed two or more people. That is 3.17 points higher (95% CI 2.64 to 3.72), roughly three more per 100 fatal crashes.
- **H2:** 61.62% of weekend vs 50.24% of weekday fatal crashes were at night, 11.38 points higher (10.29 to 12.46). This supports a weekend-night emphasis for staffing and enforcement.
- **H4:** Among crashes with a recorded time, rural EMS arrival averaged 12.63 vs 7.39 minutes, 5.24 minutes longer (4.94 to 5.54).
- **H3 is the cautionary tale.** It is significant, but Cramér's V is only 0.028. Dark-but-lit crashes had the *lowest* multi-fatality share, 5.22% vs 6.85% in daylight, and after adjusting for rural location lighting was no longer detectable (p = 0.535). There is no evidence that darkness goes with higher severity.
- All four survive Holm, but significance only says "unlikely to be chance". Effect size says whether it matters for planning.

*Backup for Q&A:* H4 uses recorded times only. 59.4% are missing, more often in urban crashes.

**8. Target speaking time:** 65 seconds

**9. Number sources:**

| Number | Source |
|---|---|
| 8.37%, 5.20%, +3.17 pp (2.64–3.72) | `outputs/tables/hypothesis_summary.csv` (H1: `interpretation_short`, `effect`, `ci_low`, `ci_high`); also `practical_impact_summary.csv` finding 1 |
| "about 3 more per 100" | `outputs/tables/practical_impact_summary.csv` finding 1 (`practical_interpretation`) |
| 61.62%, 50.24%, +11.38 pp (10.29–12.46) | `hypothesis_summary.csv` (H2); `practical_impact_summary.csv` finding 2 |
| V = 0.028; Dark-Lit 5.22%; Daylight 6.85%; LR p = 0.535 | `hypothesis_summary.csv` (H3 `effect`, `interpretation_short`); `practical_impact_summary.csv` finding 3 |
| 12.63 vs 7.39 min; +5.24 min (4.94–5.54); 59.4% missing | `hypothesis_summary.csv` (H4 `effect`, CI, `interpretation_short`, `limitation_short`); `practical_impact_summary.csv` finding 4 |
| All Holm p < 0.001 (largest Holm p = 5.76e-06, H3) | `hypothesis_summary.csv` (`holm_adjusted_p`) |

**10. Transition:**
> "These are raw comparisons, though. Rural crashes differ in many ways — so does the rural gap survive once we adjust for what kind of crash it was?"

---

## Slide 3 — Adjusted model and quantified prediction

**1. Slide number:** 3

**2. Assertion headline:**
> After adjustment, rural fatal crashes still have about 1.4 times the odds of 2+ deaths — but the absolute gap depends strongly on the crash profile

**3. Purpose:** Show that the rural association persists in the final adjusted model (M3), turn it into probabilities stakeholders can use, and show that the absolute difference ranges from tiny to several percentage points depending on the crash.

**4. On-slide text (minimal):**

Left-side callout box (two lines):
- **Adjusted rural odds ratio: 1.42** (95% CI 1.29–1.56) — unadjusted 1.67
- **Average difference: +1.90 pp** (1.39–2.41)

Label on the profile B pair in the figure:
> Head-on · 3 occupants · dark-unlit · weekend night
> **Rural 27.9%** (24.8–31.2) vs **Urban 21.5%** (18.2–25.2)

Footer:
> Probabilities given the crash is already fatal · urban profile B based on 27 matching crashes

**5. Figure/file:** `outputs/figures/prediction_profiles_ci.png`. It is wide (3000×1740) and fits a 16:9 slide well.
- **Backup option:** if the team wants the odds-ratio path on screen instead, use the **top panel only** of `outputs/figures/practical_impact.png`, the rural OR forest plot showing M1 1.67 → M3 1.42.
- **Recommendation:** use the profile figure. It is more intuitive for this audience, and the OR fits in a text callout.

**6. What to emphasize:**
- **Middle pair (profile B).** Highlight it and make sure both 95% CI bars are clearly visible.
- **Profiles A and C.** Leave them visible but de-emphasized (for example, a light gray overlay). They show the contrast: profile A is below 1% in both areas.
- **Title.** Crop off the figure's embedded title, because the slide headline replaces it. Keep its footnote ("Probabilities are for a crash that is already fatal").

**7. Speaker notes:**
- We fit logistic regression with state-clustered standard errors. The final model, M3, was chosen by a pre-set BIC rule.
- Unadjusted, rural fatal crashes had 1.67 times the odds of 2+ deaths. After adjusting for vehicles, lighting, timing, collision type, occupants and pedestrian involvement, the odds ratio is 1.42 (1.29 to 1.56). Part of the raw gap reflects rural crashes carrying more occupants.
- In probability terms: holding everything else fixed, switching every crash from urban to rural raises the average predicted probability from 5.65% by 1.90 points (1.39 to 2.41).
- But the gap varies. A head-on, three-occupant crash on a dark, unlit road on a weekend night gives 27.9% rural (24.8 to 31.2) vs 21.5% urban (18.2 to 25.2), a 6.4-point gap. A single-vehicle weekday-daytime crash is below 1% in both.
- Cautions: these are probabilities for a crash that is already fatal, not the chance of a crash happening. And the urban profile rests on only 27 matching crashes.

*Backup for Q&A:* A state-level cluster bootstrap gave 1.39 to 2.45 points. Only 2 of the 27 urban profile-B crashes were multi-fatal.

**8. Target speaking time:** 70 seconds

**9. Number sources:**

| Number | Source |
|---|---|
| OR 1.42 (1.29–1.56); M1 OR 1.67 | `outputs/model/rural_or_by_model.csv` (M3, M1); `practical_impact_summary.csv` finding 5 |
| +1.90 pp (1.39–2.41); 5.65% if all urban; bootstrap 1.39–2.45 | `outputs/tables/rural_effect_probability.csv`; `practical_impact_summary.csv` finding 6 |
| 27.9% (24.8–31.2); 21.5% (18.2–25.2); n = 27, 2 multi-fatal | `outputs/tables/prediction_profiles.csv` (profile B: `per_100`, `per_100_ci`, `n_matching`, `observed_multi_fatal`) |
| +6.4 pp | `outputs/tables/prediction_profile_diffs.csv` (B `diff_rural_minus_urban` = 0.0644); `practical_impact_summary.csv` finding 7 |
| Profile A below 1% (0.6% rural, 0.4% urban) | `outputs/tables/prediction_profiles.csv` (profile A `per_100`) |

**10. Transition:**
> "If the model can tell these crash profiles apart, can planners use it to flag likely multi-fatality crashes? That depends on what we're willing to accept."

---

## Slide 4 — Uncertainty, failures and practical use

**1. Slide number:** 4

**2. Assertion headline:**
> The model ranks crashes well, but it can support prioritization only if planners accept that fewer than 1 in 5 flagged crashes is truly multi-fatal

**3. Purpose:**
- Show realistic performance and the threshold trade-off.
- Show the false-alarm burden, the systematic failures and the EMS-data limits.
- Close with the interpretation boundary: these are associations among fatal crashes, not causal effects or crash risk per mile or trip.

**4. On-slide text (minimal):** Three evidence lines beside the figure.

- **Ranking:** ROC-AUC **0.834** (0.827–0.841)
- **Default threshold 0.5:** found **9 of 2,275** multi-fatal crashes
- **Low threshold 0.097:** found **69.9%** — but **6,942 false alarms**

One small "Misses" line:
> Missed: all 67 multi-fatal crashes with 0–1 occupants · 120 of 127 with pedestrians/cyclists

Closing banner at the bottom (bold):
> These are associations among fatal crashes — not causal effects or crash risk per mile or trip.

**5. Figure/file:** `outputs/figures/eval_confusion.png`. It shows the false-alarm count directly, and its wide 2-panel format suits 16:9.
- **Alternative:** the **bottom panel only** of `outputs/figures/practical_impact.png`, which shows sensitivity and specificity bars with Wilson CIs. Use it if the team prefers a rate view. It does not show the 6,942 count, though, which is the core message of this slide.

**6. What to emphasize:**
- **Left panel:** the **"9"** cell (Actual 1 / Predicted 1).
- **Right panel:** the **"6,942"** cell (false positives) next to the **"1,591"** cell (true positives found). Box them or add an arrow.
- **Panel subtitles:** the left panel's subtitle reads only "0.5". Re-label the panels on the slide as "Default threshold 0.5" and "Low threshold 0.097".

**7. Speaker notes:**
- Out-of-fold ROC-AUC was 0.834 (0.827 to 0.841). PR-AUC was 0.233, about 3.6 times the 0.065 baseline: useful but modest. Accuracy misleads: calling every crash single-fatal scores 93.5% and finds none.
- At the default 0.5 threshold, the model found 9 of 2,275 multi-fatal crashes. At 0.097 it found 69.9%, but it also produced 6,942 false positives, so only 18.6% of flagged crashes were truly multi-fatal.
- Failures are systematic. All 67 multi-fatal crashes with 0–1 occupants were missed, and so were 120 of 127 involving pedestrians or cyclists.
- EMS time is missing for 59.1% of model crashes. With response time added, the rural odds ratio stays 1.42, and response time showed no clear association with 2+ deaths (OR 1.01, 0.95 to 1.07).
- For DOT and EMS planners, this is at most a prioritization aid with a heavy false-alarm cost. It is not deployment-ready. And these are associations among fatal crashes, not causal effects or crash risk per mile or trip.

*Backup for Q&A:*
- PR-AUC 95% CI is 0.221–0.246.
- Specificity at 0.097 is 78.8%.
- The miss rate is 44.5% urban vs 16.8% rural.
- The rural OR is 1.43 on the EMS-recorded subsample.
- The EMS OR compares 10 vs 5 min (p = 0.75), and EMS time may be a mediator.
- Validation is within-2024 cross-validation only, not external.

**8. Target speaking time:** 75 seconds

**9. Number sources:**

| Number | Source |
|---|---|
| ROC-AUC 0.834 (0.827–0.841); PR-AUC 0.233 (0.221–0.246); prevalence 0.065; 93.5% | `outputs/tables/performance.csv` (Final `roc_auc`, `pr_auc`, `prevalence_baseline`, `majority_class_accuracy`); `practical_impact_summary.csv` findings 8–9 |
| "about 3.6 times" | `outputs/tables/practical_impact_summary.csv` finding 8 (`practical_interpretation`) |
| 9 of 2,275 (threshold 0.5) | `outputs/tables/confusion_matrices.csv` (0.5 row: tp = 9; tp + fn = 9 + 2,266); `practical_impact_summary.csv` finding 9 |
| 0.097; 69.9%; 78.8%; 18.6%; 6,942; 1,591 | `outputs/tables/confusion_matrices.csv` (row "closest to 70% sensitivity": `threshold`, `sensitivity`, `specificity`, `precision`, `fp`, `tp`) |
| 67 (0–1 occupants); 120 of 127 (pedestrian/cyclist); 44.5% urban vs 16.8% rural miss rate | `outputs/tables/failure_analysis.csv` (OCC_GRP 0-1; NONOCC_INV 1; AREA `false_negative_rate`) |
| 59.1% EMS missing | `outputs/tables/practical_impact_summary.csv` finding 10; equals 1 − 14,325 / 35,057 in `outputs/model/ems_sensitivity.csv` |
| Rural OR 1.43 (subsample), 1.42 (EMS-adjusted); EMS OR 1.01 (0.95–1.07), p = 0.75 | `outputs/model/ems_sensitivity.csv` (models b, c); `practical_impact_summary.csv` finding 10 |

**10. Transition (hand-off to the next presenter):**
> "So the model is a prioritization aid with clear limits, not a crystal ball. [Next presenter] will now take us through ___." *(Fill in once the team order is set.)*

---

## Timing summary

| Slide | Content | Target |
|---|---|---|
| 1 | Approach: four tests, Holm, CIs | 0:60 |
| 2 | H1–H4 magnitudes; H3 nuance | 1:05 |
| 3 | Adjusted OR; probabilities; profile B | 1:10 |
| 4 | Performance; false alarms; failures; EMS; boundary | 1:15 |
| **Total** | | **4:30** (window 4:15–4:45) |

**Timing basis:** The scripted speaker notes are about 127, 150, 158 and 158 words (593 total), plus about 60 words of transitions. At 140–150 words per minute that is about 4:20–4:40, leaving room for pauses and pointing at figures. Lines marked *Backup for Q&A* are not part of the script.

---

## Final check

- [x] Exactly four slides.
- [x] Total 4:30, within 4:00–4:45 and inside the 4:15–4:45 target.
- [x] Every number is traced to a saved output (source table on each slide).
- [x] H3 is interpreted correctly:
  - very small V (0.028);
  - Dark-Lit has the *lower* share;
  - not detectable after rural adjustment (p = 0.535);
  - never "darkness makes crashes deadlier".
- [x] Uncertainty appears throughout:
  - CIs on every effect;
  - EMS missingness (slides 2 and 4);
  - the thin urban profile (slide 3);
  - CV-only validation (slide 4).
- [x] Model failures are included: threshold 0.5, false alarms, missed groups, urban miss rate.
- [x] The practical audience is addressed: rural preparedness, weekend-night staffing, prioritization trade-off.
- [x] No causal wording. "Associated", "difference" and "gap" are used throughout, and the closing banner restates the boundary.
- [x] No per-mile or per-trip interpretation, except in the explicit disclaimer.
- [x] No claim that the model is deployment-ready (it is stated as *not* deployment-ready).
- [x] The slides form one story: rigorous questions → magnitudes → adjusted and quantified → limits and use.
