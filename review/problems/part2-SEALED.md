**Do not open until you have done the blind rating (see review/blind-rating.md).**

# Part 2 problems about the 20 final photos (SEALED)

**Stage 2 ("Check"), 15 December 2026.** First pass: Part 2. This file holds every Part 2 problem that depends on the results on the 20 final photos, or that would tell a rater which output is which. It includes one finding computed on the development pairs, because it reveals which kind of candidate the search tends to pick. The method, development, classifier, freeze and code problems are in `review/problems/part2.md`.

**Check script:** `review/checks/part2_SEALED_eval20_stats.py` (same blinding warning at its top). Run as `python3 review/checks/part2_SEALED_eval20_stats.py "<repo root>"`. It recomputes every sign test from `reports/eval20_results.json` and the objective's development picks from `reports/enhance_tuning.json`. Its output today:

```
sign tests in summary: 6 -> [clip_content_sim, ssim_content, edge_iou_content, clip_style_sim, gram_heldout_dist, colour_emd_style]; Bonferroni threshold 0.05/6 = 0.0083
  clip_content_sim     better on 10/20, worse on 10, p = 1.0000
  colour_emd_style     better on 2/20, worse on 18, p = 0.0004
  ssim_content         better on 15/20, worse on 5, p = 0.0414
  edge_iou_content     better on 15/20, worse on 5, p = 0.0414
  clip_style_sim       better on 9/20, worse on 11, p = 0.8238
  gram_heldout_dist    better on 10/20, worse on 10, p = 1.0000
target prob mean: baseline 0.1660 -> enhanced 0.1592; higher for enhanced on 10/20
  profile coarse   n=17  mean d colour +0.0264  mean d SSIM +0.0622
  profile fine     n= 2  mean d colour -0.0015  mean d SSIM +0.0170
  profile uniform  n= 1  mean d colour +0.0022  mean d SSIM -0.0192
colour improved on: content_11, content_15 (finex0.25, finex1)
enhanced SSIM: trace (frozen code) mean 0.5383, recomputed mean 0.5358, shift -0.0025
trace objectives that do not equal log p + 16*SSIM: 0/180
dev pairs, frozen objective at mu=16 picks: coarsex0.25, finex1, coarsex0.25, coarsex0.25, coarsex4, coarsex0.25
  of which coarse: 5 / 6
  dev_vineyard  coarsex0.25  d colour +0.0222 d CLIP content +0.0095
  dev_river     finex1       d colour -0.0043 d CLIP content -0.0202
  dev_beach     coarsex0.25  d colour +0.0491 d CLIP content +0.0537
  dev_church    coarsex0.25  d colour +0.0412 d CLIP content +0.0603
  dev_alley     coarsex4     d colour +0.0186 d CLIP content -0.0318
  dev_florist   coarsex0.25  d colour +0.0011 d CLIP content +0.1074
```

All six p-values match the JSON. All 20 pair files match `eval20_results.json` (Stage 1).

---

## Must fix

### P2S-01 §2.9 says the development data "did not surface" the colour problem, but the development data saved before the freeze already shows it

- **Severity:** must fix
- **Fix type:** limitation (the objective is frozen; wording only)
- **Location:** `src/build_report.py:1062–1068` (REPORT.md:499); also `:1100–1110` (REPORT.md:509, "the reason it can be diagnosed …")
- **Evidence:** `part2_SEALED_eval20_stats.py`, development section. With the frozen objective J = log p + 16·SSIM on the saved full runs in `enhance_tuning.json`, the search picks the **coarse** profile on **5 of 6** development pairs. Those 5 picks move the colour distance *away* from the painting on all 5 (+0.0011 to +0.0491). The only pair where colour improves is the one `fine` pick (dev_river). The same pattern later appears on the 20 photos (coarse on 17/20; colour improved only on the 2 `fine` picks). The data was saved before the first FREEZE record (its digest is in `FREEZE_before_eval_attempt1.json`).
- **Why it matters:** the report's main excuse for the negative result is that the interaction could not have been seen before the freeze. An examiner who recomputes J from the saved development file sees it in one line. In the defense this is far better admitted than discovered.
- **Exact fix:** replace "Neither could be tried after the freeze, and trying them before would have required noticing the interaction, which the development-set measurements in §2.5 did not surface because they compared candidates within an image rather than asking which *kind* of candidate kept winning." with: "Neither could be tried after the freeze. The warning sign was already in the development data: recomputing the final objective on the six development pairs shows it picks the coarse profile on five of them, and those five picks move the colour away from the painting. We did not look at the development results that way before freezing, which is the real lesson of this part." At `:1106–1110`, delete "and the reason it can be diagnosed rather than merely regretted is that the development-set measurements in §2.5 had already killed two earlier designs, which is what made it natural to ask *which kind* of candidate kept winning". Team: confirm whether anyone looked at this before the freeze.
- **Status:** checked
- **Stage 1 claim IDs:** S82, S94 (context)

### P2S-02 "Significantly improves structural fidelity" overstates the result (introduction and §2.9)

- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:100–104` (REPORT.md:11) and `:995–1000` (REPORT.md:480)
- **Evidence:** the only structure measures with p < 0.05 are SSIM (p = 0.0414), which is the objective's own term and which the report itself disqualifies (REPORT.md:375), and edge IoU (p = 0.0414), a secondary measure. Six sign tests were run, so the Bonferroni threshold is 0.0083 and neither survives it. The primary content measure shows no effect (10/20, p = 1.0). Colour (2/20, p = 0.0004) does survive.
- **Why it matters:** this is the headline sentence in the introduction. A stats-aware examiner will catch "significantly" resting on one secondary metric with no correction.
- **Exact fix:**
  - Introduction (`:101–104`): "it significantly improves structural fidelity to the photograph and significantly worsens colour fidelity to the painting, at nine times the computation" becomes "it keeps slightly more of the photograph's edges (a secondary measure: better on 15 of 20, p = 0.04, not significant after correcting for six tests), shows no change on the primary content measure, and makes the colours significantly less like the painting's (better on only 2 of 20, p = 0.0004), at nine times the computation".
  - §2.9 (`:996–998`): "It makes outputs significantly more faithful to the photograph's structure and significantly less faithful to the painting's palette" becomes "It keeps slightly more of the photograph's edges (not significant after correction) and makes the palette significantly less faithful to the painting".
- **Status:** checked
- **Stage 1 claim IDs:** S1, S67, S69, S70

### P2S-03 The appendix captions say "visibly" and "over-stylised", but nobody looked: they are templates chosen from two numbers

- **Severity:** must fix
- **Fix type:** team only
- **Location:** `src/build_report.py:1370–1390` (template rules at `:1377–1385`); REPORT.md:673–770; also `:971–975` (REPORT.md:473, "visible in the appendix for the two photographs paired with the Fishing painting") and `:1107` (REPORT.md:509, "visually convincing")
- **Evidence:** each verdict is picked by a rule on Δ CLIP content and Δ colour (`build_report.py:1377–1385`): "a clear case of the trade-off — visibly more of the photograph survives" when Δ CLIP > 0.02 and Δ colour > 0 (pairs 03, 05, 07, 08, 14, 18, 20); "the chosen candidate over-stylised this photograph" when Δ CLIP < −0.02 (pairs 01, 09, 10, 13, 19; pair 09 chose `coarsex1`, the baseline's own weight); "little visible difference in content … paid its cost for nothing" when |Δ CLIP| ≤ 0.02 and Δ colour > 0 (pairs 02, 04, 06, 12, 16, 17). The numbers in every caption match the pair files (Stage 1 A1–A20).
- **Why it matters:** these are human claims about images that no human checked. The plan requires each caption to match what we see. The defense will ask us to talk through pairs.
- **Exact fix:** after the blind rating, the three of us look at each `reports/figures/eval20/pair_XX.jpg`. For each pair, either keep the verdict, or write our own sentence into a per-pair override dict in `src/build_report.py` (for example `CAPTION_OVERRIDES = {"content_09": "…"}`, used before the rule at `:1377`). Remove "visibly" and "over-stylised" from the templates unless a person confirmed them. Each of us prepares one win, one loss and one trade-off pair to talk through. Check the red speckle claim (`:973–975`) on pairs 04 and 07 and keep it only if we see it. Change "visually convincing" (`:1107`) to what we actually judge.
- **Status:** not checked (needs: the team's own look at the 20 pairs, after the blind rating)
- **Stage 1 claim IDs:** A23, A24, A25, S66, S90

---

## Should fix

### P2S-04 The cause of the negative result is presented as proven, but it is an untested explanation

- **Severity:** should fix
- **Fix type:** limitation (no reruns after the freeze; wording only)
- **Location:** `src/build_report.py:1028–1090` (REPORT.md:487–503), `:104` (REPORT.md:11 "identifies the cause"), `:500–503` (REPORT.md:224, "drive this project's Part-2 result"), `:646–648` (REPORT.md:328, the 5% confound "cannot account for the differences reported below"), `:883` (REPORT.md:445, "the whole story"); `EXPLAINER.md:505–522`
- **Evidence:**
  - "One observation settles the mechanism beyond argument … it is the cause of it" rests on 2 photos with different paintings and no intervention.
  - No image was rerun with the profile forced, and no run with normalised profiles exists. μ was never varied on these photos, so "it is not simply that μ is too large" is untested.
  - Nothing tests that the classifier ignores colour. It was trained with only mild colour jitter (`style_classifier.py:175`: saturation 0.15, hue 0.02), so it was never pushed to ignore colour.
  - "The Gram matrix of conv1_1 is close to a colour-covariance matrix" is not measured. Also, the loss scales each layer by 4/C² (`part2.md` P2-17), so the per-layer weights in the profiles are not the whole story.
- **Why it matters:** the diagnosis is the strongest part of the write-up if stated as a hypothesis, and the easiest to attack if stated as proof.
- **Exact fix:**
  - `:1079–1088`: replace "One observation settles the mechanism beyond argument." with "One observation fits this explanation." Replace "The profile choice is not merely correlated with the colour result, it is the cause of it." with "With only two such photos this is consistent with the profile being the cause, not proof of it; the direct test (repainting the same photos with the profile forced) was not run, because the method was frozen."
  - `:1028`: "Why — and it is not simply that μ is too large." becomes "Why: our explanation."
  - `:1058–1060`: "a classifier that is invariant to colour" becomes "a classifier that we did not train to rely on colour (and did not test for it)".
  - `:104`: "identifies the cause" becomes "proposes a cause".
  - `:503`: "turns out to drive" becomes "is our explanation for".
  - `:647–648`: "and cannot account for the differences reported below" becomes "and we did not test whether it contributes".
  - `:883`: "turns out to be the whole story" becomes "is our main explanation (§2.9)".
- **Status:** checked
- **Stage 1 claim IDs:** S3, S4, S5, S51, S71, S75, S76, S78, S79, S81, S85, X4, X6, X7, X9

### P2S-05 "The search's own numbers look much kinder": the classifier probability did not go up

- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:1091–1096` (REPORT.md:505)
- **Evidence:** the mean target-painting probability falls from 0.1660 (baseline) to 0.1592 (enhanced), and is higher for the enhanced output on only 10 of 20 photos. Only SSIM rises (15/20).
- **Why it matters:** a checkable false statement in the section that warns against trusting the objective.
- **Exact fix:** replace "They look much kinder: the classifier's probability of the target painting and SSIM both behave as the search intends." with "SSIM, one of the two terms, does rise (better on 15 of 20). The other, the classifier's probability of the target painting, does not: its mean falls slightly (0.166 to 0.159) and it is higher for the enhanced output on only 10 of 20 photos, so at μ = 16 the SSIM term dominates the choice."
- **Status:** checked
- **Stage 1 claim IDs:** S86

### P2S-06 The first preference-study attempt cannot be checked, and its rater is not named

- **Severity:** should fix
- **Fix type:** team only
- **Location:** `src/build_report.py:888–921` (REPORT.md:457–462), `:947–951` (REPORT.md:466)
- **Evidence:** "baseline preferred for content preservation 11 to 1, p = 0.0063", "17 of 20 on the left" and "the left-hand image in all 12 items" all come from `reports/preference_study_attempt1/`, which is not in the repo. The arithmetic of 0.0063 and 0.0013 holds (Stage 1). "The single rater was not independent … already knew" and "has since seen its key" are statements about a person. A rebuild from this repo drops the whole paragraph silently (`:888`, `if attempt1:`).
- **Why it matters:** the report says "kept … so the claim can be checked", and it cannot be. An examiner may also ask which of us was the rater.
- **Exact fix:** team: Lydia confirms who rated attempt 1 and provides the folder. If the folder is added, keep the paragraph (it then rebuilds). If not, rewrite it without numbers: "A first attempt, rated by one person who knew the methods, used a left/right coin flip that came out badly unbalanced; we discarded it and its result." Then report the new three-rater blind result (part2.md P2-10) as the study.
- **Status:** not checked (needs: `reports/preference_study_attempt1/` and the team)
- **Stage 1 claim IDs:** S54, S55, S57, S58, S59, S63

---

## Nice to have

### P2S-07 "The change moves mean SSIM by about 0.005": the measured shift is about 0.003

- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:789–790` (REPORT.md:398)
- **Evidence:** the trace SSIM (frozen code) against the recomputed `ssim_content`: enhanced −0.0025; baseline −0.0034 (Stage 1 S18). The paired mean difference moves from 0.0527 to 0.0536.
- **Why it matters:** small, but it is a typed number with no source.
- **Exact fix:** "moves mean SSIM by about 0.005" becomes "moves mean SSIM by about 0.003".
- **Status:** checked
- **Stage 1 claim IDs:** S16, S18

### P2S-08 The app's Generate button uses the enhanced mode by default, and the report never says why, given the result

- **Severity:** nice to have
- **Fix type:** team only (the decision and the wording)
- **Location:** `student/engine.py:392` (`mode: str = "enhanced"`); `src/build_report.py` Part 4 table (REPORT.md:632–633)
- **Evidence:** the enhancement is 9× slower and worse on the primary style measure, but the app runs it by default. The assignment requires "Integrate your final improved pipeline into this flow".
- **Why it matters:** "Why does your app ship the slower mode that is worse on colour?" is a likely defense question (the plan lists it).
- **Exact fix:** add one sentence to Part 4 or §2.9: "The Generate tab runs the enhanced pipeline because the assignment asks for the improved pipeline in the app; given the result in §2.9, the baseline mode is also available and is faster." Team decides the wording.
- **Status:** checked
- **Stage 1 claim IDs:** none
