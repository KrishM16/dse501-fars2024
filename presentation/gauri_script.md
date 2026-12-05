# Gauri Maid – Presentation Script (T22)

**Covers:** the four slides in `presentation/gauri_slides.md`
**Target:** 4:15–4:30 at a relaxed presenting pace (609 spoken words at about 135–140 words per minute with pauses, so about 4:21–4:31, aim for 4:25)

**How to read this script:**
- Text in [square brackets] is a pointing cue. Don't say it aloud.
- *Transition →* marks the bridge line into the next slide. Say it aloud.
- Numbers are rounded the way they are shown on the slides and figures.

---

## Slide 1 — We tested four pre-specified questions as one family

**Target time:** 1:02 (142 words)

Our project asks one question: once a crash is already fatal, what makes it more likely to kill two or more people?

[POINT TO TABLE] Before seeing results, we fixed four hypotheses: rural severity, weekend nights, lighting and EMS response time.

Each got the test that fits its data. H1 and H2 compare two percentages, so we used z-tests. Lighting has four groups, so that's a chi-square test. EMS time is in minutes, and rural and urban times vary differently, so we used a Welch t-test.

Four tests raise the chance of a false alarm somewhere. So we treated them as one family and used the Holm correction, which keeps that overall chance at five percent.

[POINT TO "WHAT WE REPORT" COLUMN] And with tens of thousands of crashes, almost anything is significant. So we report how big each effect is, with a 95% confidence interval.

*Transition →* So what did we find?

---

## Slide 2 — All four survived Holm, but only three are practically large

**Target time:** 0:59 (135 words)

All four survived Holm. But significant doesn't mean important, so let's look at size.

[POINT TO H1] 8.4 percent of rural fatal crashes killed two or more people, versus 5.2 percent of urban ones. That's 3.17 percentage points, roughly three more per hundred fatal crashes.

[POINT TO H2] On weekends, 61.6 percent of fatal crashes happened at night, versus 50.2 percent on weekdays. That's about 11 points higher.

[POINT TO H4] Where response time was recorded, rural EMS took about 5.2 minutes longer.

[POINT TO H3 – DARK-LIT BAR] Lighting is the surprise. It's significant, but Cramér's V is just 0.028, which is tiny. Dark but lit crashes actually had the lowest share. And once we accounted for rural versus urban, lighting was no longer detectable. So there's no evidence that darkness goes with more multi-fatality crashes.

*Transition →* These are raw comparisons, though. Does the rural gap hold up after adjustment?

---

## Slide 3 — The rural association persists, but its size depends on the crash

**Target time:** 1:12 (166 words)

[POINT TO OR CALLOUT] Unadjusted, rural fatal crashes had 1.67 times the odds of killing two or more people. An odds ratio of 1 would mean no difference. Above 1 means rural crashes were more often multi-fatal.

But rural crashes tend to carry more people, and more people on board means more people who can die. After adjusting for that, plus collision type, lighting and timing, the odds ratio dropped to 1.42. So part of the gap is crash mix, but a clear association remains.

In probability terms, the average predicted chance of two or more deaths is about 1.9 percentage points higher for rural crashes.

[POINT TO PROFILE B] But it depends on the crash. Take a head-on crash with three people, on a dark, unlit road, on a weekend night: 27.9 percent rural versus 21.5 percent urban. [POINT TO PROFILE A] For a single-car daytime crash, it's under one percent either way.

Remember, these are chances given the crash was already fatal, not the chance of crashing.

*Transition →* So can the model actually flag crashes in practice?

---

## Slide 4 — Useful for prioritization only with many false alarms

**Target time:** 1:12 (166 words)

[POINT TO ROC-AUC] A ROC-AUC of 0.834 means the model ranks a random multi-fatal crash above a random single-fatal one about 83 percent of the time.

Multi-fatal crashes are rare, so we also check PR-AUC: 0.233, against a baseline of 0.065. Better, but modest.

That's why accuracy misleads. Predicting "one death" for every crash is 93.5 percent accurate, and it catches nothing.

[POINT TO DEFAULT THRESHOLD] At the usual 0.5 cutoff, the model caught just 9 of 2,275. [POINT TO LOW THRESHOLD] Lowering it to 0.097 catches about 70 percent, [POINT TO 6,942 CELL] but with 6,942 false alarms. Only 18.6 percent of flagged crashes were truly multi-fatal.

[POINT TO "MISSED" LINE] It also missed every multi-fatal crash with zero or one recorded occupant.

EMS time is missing for 59.1 percent of crashes. Adding it left the rural odds ratio around 1.42, with no clear link between response time and multiple deaths.

[POINT TO BOTTOM BANNER] So these results can inform prioritization and rural preparedness. But they're associations among fatal crashes. They don't establish causes, and they don't measure crash risk per mile.

*Hand-off →* With that, I'll hand over to [NEXT PRESENTER].

---

## Likely questions (Q&A — not part of the timed script)

**1. Why Holm instead of testing each hypothesis separately?**
- If each of four tests uses a 5% cutoff, the chance of at least one false positive across the set is well above 5%. Holm keeps that family-wise chance at 5%.
- It works by testing the smallest p-value at 0.05/4, then the next at 0.05/3, and so on, so it is less conservative than Bonferroni.
- All four hypotheses passed even after the correction.

**2. Why a Welch t-test for EMS?**
- It compares mean response times without assuming rural and urban times have the same spread, which they don't.
- With thousands of recorded times, comparing means is reliable even though the times are skewed.
- A Mann-Whitney check agreed, with a median difference of 4 minutes.
- It only covers crashes with a recorded time.

**3. Why is 93.5% accuracy misleading?**
- Only about 6.5% of fatal crashes kill two or more people.
- A "model" that always predicts one death is right 93.5% of the time but finds none of the cases we care about.
- That's why we use PR-AUC, sensitivity and precision instead.

**4. What does ROC-AUC 0.834 mean?**
- It measures ranking. Given one multi-fatal and one single-fatal crash, the model ranks the multi-fatal one higher about 83% of the time (95% CI 0.827–0.841).
- 0.5 would be a coin flip; 1 would be perfect.
- It says nothing about whether the probabilities themselves are accurate. We checked that separately with calibration: intercept −0.027, slope 0.986.

**5. Why did the rural OR drop from 1.67 to 1.42?**
- Rural fatal crashes tend to involve more occupants, and a crash can't kill two people if only one is present.
- Adding crash type, lighting and timing barely moved the odds ratio. The drop came when we added occupants and pedestrian or cyclist involvement.
- So part of the raw gap is crash composition, but 1.42 (95% CI 1.29–1.56) remains after adjustment.

**6. Does longer EMS response cause more deaths?**
- We can't say either way.
- In the subset with a recorded time, response time showed no clear association with 2+ deaths: odds ratio 1.01 for 10 vs 5 minutes, 95% CI 0.95–1.07.
- But 59.1% of times are missing, not at random, and response time may sit on the path between rurality and deaths.
- So this is neither evidence that EMS speed matters nor that it doesn't.

**7. Why is H3 significant if the effect is tiny?**
- With tens of thousands of crashes, even very small differences reach significance.
- Cramér's V is only 0.028, and the lowest share was in Dark-Lit crashes.
- After adjusting for rural location, lighting was no longer detectable (p = 0.535). The raw difference largely reflects where lit and unlit crashes happen.

**8. What is the biggest limitation?**
- FARS only includes fatal crashes and has no exposure data such as miles driven. So we describe severity given a fatal crash, not crash risk per mile or per trip.
- It is also observational and lacks speed, seat-belt use and vehicle size, so all results are associations, not causal effects.
