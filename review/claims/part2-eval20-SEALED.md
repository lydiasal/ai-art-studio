**Do not open until you have done the blind rating (see review/blind-rating.md).**

# Part 2 claims about the 20 final photographs (SEALED)

Checked on 15 December 2026, read-only. This file has every Part-2 claim about the final 20-photo evaluation: §2.6, §2.7, §2.9, the Visual appendix, and the result sentences in the report introduction, §2.1, §2.4, §2.8 and `EXPLAINER.md`. The method, tuning, classifier and freeze claims are in `review/claims/part2.md`.

Status words: supported · contradicted · no saved evidence · human claim, team must confirm · can't check here.

The numbers were recomputed from `reports/eval20_results.json` and `reports/eval20_pairs/*.json`. The 20 pair files are identical to `eval20_results.json` → `pairs`. The sign tests were recomputed by hand (two-sided binomial).

---

## 1. `reports/REPORT.md`

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| S1 | Intro: the enhancement "significantly improves structural fidelity to the photograph" | REPORT.md:11 | The only structure measures with p < 0.05 are SSIM (p = 0.0414), which the report itself disqualifies because it is the objective's own term (§2.5, REPORT.md:375), and edge IoU (p = 0.0414), a *secondary* metric. With 6 sign tests (`summary.*.sign_test` non-null for 6 metrics), 0.0414 does not survive a Bonferroni correction (0.05 / 6 = 0.0083). The primary content metric shows no effect (p = 1.0). | contradicted |
| S2 | Intro: it "significantly worsens colour fidelity to the painting, at nine times the computation" | REPORT.md:11 | `summary.colour_emd_style`: 2/20, p = 0.0004 (survives the correction); `compute.extra_cost_factor` 8.997 | supported |
| S3 | Intro: "§2.9 identifies the cause in the objective's own construction" | REPORT.md:11 | The cause is argued, not tested (see S62–S66) | no saved evidence |
| S4 | §2.1: which layers are weighted "turns out to drive this project's Part-2 result (§2.9)" | REPORT.md:224 | As S3 | no saved evidence |
| S5 | §2.4: the 5% profile-total confound "cannot account for the differences reported below" | REPORT.md:328 | No run with normalised profiles exists | no saved evidence |
| S6 | §2.6: "The baseline, the style classifier, μ and the candidate set were all fixed before this evaluation ran; `reports/FREEZE.json` records a SHA-256 digest and timestamp" | REPORT.md:390 | `FREEZE.json` (= `FREEZE_before_eval.json`, `cmp` identical), 2026-12-08T23:16:24Z. `style_policy.json` `dd1252d7…` and the `style_classifier.pt` LFS oid `d1a59729…` match it. The timestamps are written by the script itself, and `git_commit` is `null`. | supported |
| S7 | "`python -m src.freeze_evidence --verify` re-checks them" | REPORT.md:390 | freeze_evidence.py:92–110. Run today it would print CHANGED for `run_eval20.py`, `metrics_style.py`, `ood.json` and exit 1. | supported |
| S8 | "The only thing that varies per image is which candidate the search picks" | REPORT.md:390 | enhance.py:240–264; all other settings come from `style_policy.json`. The painting per photo also varies (run_eval20.py:48–69), but it is the same for both methods. | supported |
| S9 | "Three freeze records exist" | REPORT.md:392 | There are **four** distinct records: `FREEZE_before_eval_attempt1`, `FREEZE_before_eval` (= `FREEZE`), `FREEZE_after_analysis` (2026-12-09T00:51Z, not mentioned in the report) and `FREEZE_after_review_fixes`. `FREEZE_after_analysis` holds a third version of `metrics_style.py` (`e1ea5466…`). | contradicted |
| S10 | Attempt 1 "painted all 20 photographs and then crashed in its own summary code on a variable renamed during the redesign" | REPORT.md:394 | No log, traceback or old code is saved. The two records differ only in `run_eval20.py`. | no saved evidence |
| S11 | `FREEZE_before_eval.json`: "Only `src/run_eval20.py` differs from the first record; every model, policy and data artefact has an identical digest" | REPORT.md:395 | Digest diff: only `src/run_eval20.py` (`4db3f34e` → `6572a663`) | supported |
| S12 | `FREEZE_after_review_fixes.json` is "the state now, after an external code review" | REPORT.md:396 | The digests match the files now (`.pt` checked through their LFS oids). The "external code review" is a statement about people. | human claim, team must confirm |
| S13 | "Three files differ from the evaluation state" (`run_eval20.py`, `metrics_style.py`, `ood.json`) | REPORT.md:396–399 | Digest diff confirms exactly these three | supported |
| S14 | "… and none of them is part of the frozen procedure" | REPORT.md:396 | `src/enhance.py:218, 245–247` imports `ssim` from `src/metrics_style.py` and uses it **inside the objective J**. Changing its padding changes the frozen search. The app (`engine.py:437`) now runs the changed version. | contradicted |
| S15 | `run_eval20.py`: "The paired win counts were initially computed on raw differences … the fix added a table of metric directions" | REPORT.md:397 | The current code has the direction table (metrics_style.py:243–255; run_eval20.py:206–216). The old code is not in the repo. | no saved evidence |
| S16 | `metrics_style.py`: "the SSIM convolutions were zero-padded … reference implementations use a valid convolution. Corrected" | REPORT.md:398 | Current code is unpadded (metrics_style.py:91–95); the old code is not in the repo. Indirect sign: the SSIM stored in the search traces (computed at paint time) differs from the recomputed `ssim_content` by about 0.003 per image. | supported |
| S17 | "the metrics were recomputed **from the saved output images**, not re-measured from new paintings" | REPORT.md:398 | `compute.pairs_reused_from_cache 20`, `this_process_wall_clock_minutes 0.12`; the `--remetrics` path at run_eval20.py:135–149 | supported |
| S18 | The SSIM fix "moves mean SSIM by about 0.005 and moves baseline and enhanced almost identically, so no paired difference and no conclusion changes" | REPORT.md:398 | Recomputed from the traces (old SSIM) against `ssim_content` (new): baseline −0.0034, enhanced −0.0025 on average; the paired mean difference goes from 0.0527 to 0.0536. So the shift is about 0.003, close to the claim. | supported |
| S19 | `ood.json` was re-derived because "the quantile was interpolating between order statistics" | REPORT.md:399 | A Part 1 file; its reason is checked in the Part 1 claims | no saved evidence |
| S20 | "Part 2 does not use this file" (`ood.json`) | REPORT.md:399 | No Part-2 module reads `ood.json` (`grep -n ood src/nst.py src/enhance.py src/style_classifier.py src/run_eval20.py` finds nothing) | supported |
| S21 | "every artefact the evaluation actually depends on … has an identical digest before and after" | REPORT.md:401 | The listed six are identical. But `metrics_style.py`, which the evaluation and the objective use, changed (S14). | contradicted |
| S22 | "The procedure that produced the reported outputs is the one that was frozen" | REPORT.md:401 | The outputs were painted against the `FREEZE_before_eval` state. The trace objectives equal `log p + 16·SSIM_trace` exactly for all 180 candidates. | supported |
| S23 | "The script now writes each pair's result to `reports/eval20_pairs/` as it finishes" | REPORT.md:403 | run_eval20.py:134, 192; 20 files present | supported |
| S24 | "20 personal photographs that were never used for training, tuning or development" | REPORT.md:405 | A statement about what people did. Note that Part 1's `calibrate_ood.py:47` ran on them (described as qualitative). | human claim, team must confirm |
| S25 | "11 different paintings across the set (the assignment asks for at least 5)" | REPORT.md:405 | `protocol.n_distinct_paintings` 11. The comment at run_eval20.py:45 wrongly says "Eight". | supported |
| S26 | "Both methods ran at the same resolution (384 px) and the same final step count (300)" | REPORT.md:405 | Every pair has `size 384`, `steps 300`; enhance.py:226–227 uses `base_cfg.size` | supported |
| S27 | The classifier probability and SSIM "are **not** used as evidence of quality … labelled as the objective" | REPORT.md:407 | Table roles "search objective" (REPORT.md:418, 425) | supported |
| S28 | "Two were nominated in advance as primary" | REPORT.md:407 | No pre-registration exists: nothing in the code or JSON marks a primary metric, and nothing dated shows it was chosen before the run | no saved evidence |
| S29 | "seven metrics and seven significance tests on twenty images" | REPORT.md:412 | 7 metrics are computed (metrics_style.py:231–237), but only **6** sign tests (`tv_ratio` has none: `summary.tv_ratio.sign_test null`) | contradicted |
| S30 | "the Gram distance is computed at VGG layers the objective never uses" | REPORT.md:412 | metrics_style.py:39 (conv2_2, conv3_3, conv4_3, conv5_2) vs the objective's conv1_1…conv5_1 + conv4_2 | supported |
| S31 | Row `clip_content_sim`: 0.7593 / 0.7668 / +0.0075 / 10/20 / p 1.0000 | REPORT.md:416 | `summary.clip_content_sim` | supported |
| S32 | Row `colour_emd_style`: 0.0677 / 0.0901 / +0.0224 / 2/20 / p 0.0004 | REPORT.md:417 | `summary.colour_emd_style` (p = 422/1048576) | supported |
| S33 | Row `ssim_content`: 0.4822 / 0.5358 / +0.0536 / 15/20 / p 0.0414 | REPORT.md:418 | `summary.ssim_content` | supported |
| S34 | Row `edge_iou_content`: 0.1451 / 0.1608 / +0.0157 / 15/20 / p 0.0414 | REPORT.md:419 | `summary.edge_iou_content` | supported |
| S35 | Row `clip_style_sim`: 0.6350 / 0.6280 / −0.0070 / 9/20 / p 0.8238 | REPORT.md:420 | `summary.clip_style_sim` | supported |
| S36 | Row `gram_heldout_dist`: 1.8e-07 / 1.87e-07 / +7.2e-09 / 10/20 / p 1.0000 | REPORT.md:421 | `summary.gram_heldout_dist` | supported |
| S37 | Row `tv_ratio`: 2.3153 / 2.3554 / +0.0401 | REPORT.md:422 | `summary.tv_ratio` | supported |
| S38 | Rows `content_loss` 0.0655 / 0.0752 and `style_loss` 6.71e-08 / 7.25e-08 | REPORT.md:423–424 | `summary.content_loss`, `summary.style_loss` | supported |
| S39 | Row `search_objective_target_prob`: 0.1660 / 0.1592 / −0.0067 | REPORT.md:425 | `summary.search_objective_target_prob` | supported |
| S40 | "Better on" counts only moves in the metric's own better direction | REPORT.md:427 | run_eval20.py:207–216 | supported |
| S41 | "The last four rows are the search's own objective terms and the cost" | REPORT.md:427 | The last four rows are `tv_ratio`, `content_loss`, `style_loss`, `target_prob`. `tv_ratio` is an artefact metric, not an objective term, and there is no cost row (`seconds` is left out). | contradicted |
| S42 | Figure: "Paired comparison on all 20 photographs" | REPORT.md:430 | `reports/figures/part2_eval20_metrics.png` exists | supported |
| S43 | "The baseline takes 25.0 s per image and the enhancement 224.5 s, a factor of **9.0×**" | REPORT.md:434 | `compute.baseline_seconds_mean 24.96`, `enhanced_seconds_mean 224.51`, `extra_cost_factor 8.997` | supported |
| S44 | That is the cost of "all 9 candidates at the full 300 steps … with no screening stage" | REPORT.md:434 | `compute.candidates_per_image 9`, `screening` "none"; every pair has `trials 9` | supported |
| S45 | "Painting the whole evaluation set took 83 minutes on mps — Apple M3 Pro (36 GiB)" | REPORT.md:434 | `compute.total_compute_minutes 83.16`, `device` | supported |
| S46 | "the summary was later recomputed from the saved per-pair results, so this figure is the painting cost, not one process's wall clock" | REPORT.md:434 | `pairs_reused_from_cache 20`, wall clock 0.12 min; run_eval20.py:235–241 | supported |
| S47 | Candidate table: coarsex0.25 8, coarsex4 5, coarsex1 4, finex0.25 1, uniformx4 1, finex1 1 | REPORT.md:436–443 | `chosen_candidate_counts` | supported |
| S48 | "it used 6 of the nine candidates … spanning all three style-weight multipliers" | REPORT.md:445 | As S47 (multipliers ×0.25, ×1, ×4 all present) | supported |
| S49 | "That rules out the failure mode where a per-image search collapses to one fixed setting" | REPORT.md:445 | As S48 | supported |
| S50 | "On seventeen of the twenty it picked the same layer profile" | REPORT.md:445 | coarse = 8 + 5 + 4 = 17 | supported |
| S51 | "that concentration turns out to be the whole story" | REPORT.md:445 | A causal reading; see S64–S66 | no saved evidence |
| S52 | §2.7: "Quantitative style-transfer metrics are optional in the assignment" | REPORT.md:455 | assignment.txt:150 "style-transfer metrics are optional" | supported |
| S53 | The study shows A and B with the method hidden, "three forced choices per pair", and the key in a separate file | REPORT.md:455 | 3 questions and a separate key: preference_study.py:43–47, 39. But "tie" is allowed (line 48; docstring lines 13–14), so the choices are not forced. | contradicted |
| S54 | Attempt 1: "the baseline preferred for content preservation 11 to 1, sign-test p = 0.0063" | REPORT.md:457 | `reports/preference_study_attempt1/` is not in the repo. The arithmetic holds: 2·13/4096 = 0.0063. | can't check here |
| S55 | "the draw put the baseline on the left in **17 of 20** items" | REPORT.md:459 | Needs the attempt-1 key | can't check here |
| S56 | "Under a fair coin that is about a one-in-a-thousand outcome" | REPORT.md:459 | P(at least 17 of 20) = 1351/1048576 = 0.0013 (one-sided) | supported |
| S57 | "The single rater was not independent of the implementation — they already knew what the two methods were" | REPORT.md:460 | A statement about a person | human claim, team must confirm |
| S58 | The rater "chose the left-hand image in all 12 items they were willing to decide" | REPORT.md:460 | Needs the attempt-1 ballot | can't check here |
| S59 | "The raw ballots and key of that attempt are kept in `reports/preference_study_attempt1/`" | REPORT.md:462 | Folder not in the repo | can't check here |
| S60 | Corrected design: "exactly 10 of the 20 items have the baseline on the left, asserted at build time" | REPORT.md:464 | preference_study.py:70–71, 106–108. The generated `INSTRUCTIONS.md` text (line 128) and the score protocol (line 181) still say "coin flip per item". | supported |
| S61 | The scorer reports each rater's left/right split "with a warning when a rater decides one way more than 85% of the time" | REPORT.md:464 | preference_study.py:210–230 (it also warns below 15%) | supported |
| S62 | "This study has not been run under the corrected design" | REPORT.md:466 | Needs `reports/preference_study/`; see also `review/blind-rating.md` | can't check here |
| S63 | "the rater who completed the first attempt has since seen its key" | REPORT.md:466 | A statement about a person | human claim, team must confirm |
| S64 | `score` "reports inter-rater agreement, and flags any rater whose answers look like position bias" | REPORT.md:466 | preference_study.py:233–244, 221–230 | supported |
| S65 | "Until the study is run, the enhancement's assessment rests on the automatic measures alone" | REPORT.md:468 | As S62 | supported |
| S66 | §2.8: the red speckle "is visible in the appendix for the two photographs paired with the Fishing painting" | REPORT.md:473 | Two photos are paired with Fishing (content_04, content_07: run_eval20.py:52, 55). "Visible" says someone looked. | human claim, team must confirm |
| S67 | §2.9: "significantly more faithful to the photograph's structure" | REPORT.md:480 | As S1 | contradicted |
| S68 | "… and significantly less faithful to the painting's palette, at nine times the computation" | REPORT.md:480 | As S2 | supported |
| S69 | "on the two measures nominated in advance … no gain on content and a significant loss on style" | REPORT.md:480 | Numbers as S31, S32 ("in advance": S28) | supported |
| S70 | Bullets: CLIP content 0.7593 → 0.7668 (10/20, p 1.0); colour 0.0677 → 0.0901 (2/20, p 0.0004); edge 0.1451 → 0.1608 (15/20, p 0.0414); CLIP style 0.6350 → 0.6280 (9/20, p 0.8238) | REPORT.md:482–485 | As S31–S35 | supported |
| S71 | "it is not simply that μ is too large" | REPORT.md:487 | No other μ was run on these images (it could not be, after the freeze), so this is not tested | no saved evidence |
| S72 | "It chose the **coarse** layer profile on 17 of the 20 photographs, and the weakest style weight on 9 of 20" | REPORT.md:487 | coarse 17; ×0.25 is coarsex0.25 8 + finex0.25 1 = 9 | supported |
| S73 | Profile table: coarse 17, +0.0264, +0.0622; fine 2, −0.0015, +0.0170; uniform 1, +0.0022, −0.0192 | REPORT.md:489–493 | Recomputed from `pairs` (enhanced − baseline of `colour_emd_style`, `ssim_content`, grouped by profile): identical | supported |
| S74 | "The coarse profile weights the first style layer at 0.25 against 1.0 for uniform and 2.0 for fine" | REPORT.md:495 | enhance.py:47–49 | supported |
| S75 | "Colour is overwhelmingly a *shallow*-layer statistic: the Gram matrix of conv1_1 is close to a colour-covariance matrix" | REPORT.md:495 | No measurement in the repo. Note also that the loss scales each layer by 1/C² on top of the Gram normalisation (see part2.md R7), so the per-layer weights are not the whole story. | no saved evidence |
| S76 | A profile that suppresses the early layers "preserves the photograph's structure … and stops transferring the painting's palette" | REPORT.md:495 | Agrees with S73, but no intervention was run (for example, the same image with each profile forced) | no saved evidence |
| S77 | "The SSIM implementation here is computed on **luminance only**" | REPORT.md:497 | metrics_style.py:62–63, 89 | supported |
| S78 | "the style classifier can identify which of twenty paintings a patch came from using texture and brush shape without needing the palette to match" | REPORT.md:497 | No colour-invariance test exists. Training used only mild colour jitter (style_classifier.py:175: saturation 0.15, hue 0.02), so the classifier was never pushed to ignore colour. | no saved evidence |
| S79 | "So neither term … rewards colour fidelity at all" | REPORT.md:497 | Depends on S78 | no saved evidence |
| S80 | "The search … did, on 17 of 20 images, … [select] the one profile that suppresses the colour-carrying layers" | REPORT.md:497 | coarse on 17 (S50) | supported |
| S81 | The fix: "put a colour term in the objective … or … drop the layer profiles" | REPORT.md:499 | Never tried | no saved evidence |
| S82 | "trying them before would have required noticing the interaction, which the development-set measurements in §2.5 did not surface" | REPORT.md:499 | The development data saved **before the freeze** already shows it. Recomputing J at μ = 16 from `enhance_tuning.json` → `pairs` (full-run `full_target_prob`, `ssim_content`) gives picks `coarsex0.25, finex1, coarsex0.25, coarsex0.25, coarsex4, coarsex0.25`, so coarse on **5 of 6** development pairs. Command: `python3 -c "import json,math;e=json.load(open('reports/enhance_tuning.json'));print([max(p['candidates'],key=lambda r:math.log(max(r['full_target_prob'],1e-9))+16*r['ssim_content'])['candidate'] for p in e['pairs']])"` | contradicted |
| S83 | "μ being set from only six development pairs" | REPORT.md:501 | 6 pairs is true, but no saved run sets μ at all (part2.md R80) | supported |
| S84 | "The colour distance improved on exactly 2 of the twenty photographs (content_11, content_15) — and those are exactly the 2 … `fine`" | REPORT.md:503 | `pairs`: colour improved only on content_11 (`finex0.25`) and content_15 (`finex1`) | supported |
| S85 | "The profile choice is not merely correlated with the colour result, it is the cause of it" | REPORT.md:503 | n = 2, with different photos and paintings, and no intervention. Causation is not shown. | no saved evidence |
| S86 | The search's own numbers "look much kinder: the classifier's probability of the target painting and SSIM both behave as the search intends" | REPORT.md:505 | SSIM goes up (S33), but the mean target probability goes **down**, 0.1660 → 0.1592 (S39). So the classifier score does not "look kinder". | contradicted |
| S87 | "Reporting those as evidence … is exactly what the assignment warns against" | REPORT.md:505 | assignment.txt:150 "Higher classifier confidence alone …" | supported |
| S88 | "225 s per image against 25 s, a factor of 9.0" | REPORT.md:507 | As S43 | supported |
| S89 | "a cheaper variant would need a screening scheme that actually transfers, which §2.5 shows none of the obvious ones do" | REPORT.md:507 | `screening_validation.json` (measured with the *old* objective; part2.md R69) | supported |
| S90 | "the style transfer itself is correct and visually convincing" | REPORT.md:509 | "Visually convincing" is a judgement | human claim, team must confirm |
| S91 | "the optimiser investigation in §2.2 is a real finding" | REPORT.md:509 | The non-monotonicity is real (part2.md R16), but its stated mechanism is contradicted (part2.md R19) | supported |
| S92 | "the freeze discipline held" | REPORT.md:509 | It held for the evaluation run (S11, S22). Afterwards the objective's SSIM changed (S14), and the report presents three records while there are four (S9). | supported |
| S93 | "the search varies its answer per image instead of collapsing to one setting" | REPORT.md:509 | As S48 | supported |
| S94 | "the development-set measurements in §2.5 had already killed two earlier designs" | REPORT.md:509 | `enhance_tuning.json`, `screening_validation.json` | supported |
| S95 | Appendix: for each of the 20, content, style, baseline and enhanced "side by side and at the same resolution" | REPORT.md:645 | `reports/figures/eval20/pair_01…20.jpg` exist (64 files in the folder); built by run_eval20.py:174–177 with equal cells | supported |
| A1 | Pair 01: vangogh-poets-garden.jpg, chosen `coarsex4`, Δ CLIP content −0.0204, Δ colour +0.0351; caption Δ edge −0.009 | REPORT.md:649, 673/675 | `eval20_pairs/content_01.json` → `style`, `enhanced.candidate`, enhanced − baseline of `clip_content_sim`, `colour_emd_style`, `edge_iou_content` | supported |
| A2 | Pair 02: cezanne-bay-of-marseille.jpg, chosen `coarsex0.25`, Δ CLIP content −0.0056, Δ colour +0.0162; caption Δ edge +0.040 | REPORT.md:650, 678/680 | `eval20_pairs/content_02.json`, same keys | supported |
| A3 | Pair 03: vangogh-moulin-de-blute-fin.jpg, chosen `coarsex1`, Δ CLIP content +0.0610, Δ colour +0.0230; caption Δ edge +0.006 | REPORT.md:651, 683/685 | `eval20_pairs/content_03.json`, same keys | supported |
| A4 | Pair 04: vangogh-fishing-in-spring.jpg, chosen `coarsex0.25`, Δ CLIP content −0.0130, Δ colour +0.0362; caption Δ edge +0.030 | REPORT.md:652, 688/690 | `eval20_pairs/content_04.json`, same keys | supported |
| A5 | Pair 05: cross-beach-at-cabasson.jpg, chosen `coarsex0.25`, Δ CLIP content +0.0554, Δ colour +0.0788; caption Δ edge +0.038 | REPORT.md:653, 693/695 | `eval20_pairs/content_05.json`, same keys | supported |
| A6 | Pair 06: signac-les-andelys.jpg, chosen `coarsex0.25`, Δ CLIP content +0.0173, Δ colour +0.0361; caption Δ edge +0.050 | REPORT.md:654, 698/700 | `eval20_pairs/content_06.json`, same keys | supported |
| A7 | Pair 07: vangogh-fishing-in-spring.jpg, chosen `coarsex0.25`, Δ CLIP content +0.0446, Δ colour +0.0343; caption Δ edge +0.034 | REPORT.md:655, 703/705 | `eval20_pairs/content_07.json`, same keys | supported |
| A8 | Pair 08: cezanne-bay-of-marseille.jpg, chosen `coarsex0.25`, Δ CLIP content +0.1229, Δ colour +0.0218; caption Δ edge +0.015 | REPORT.md:656, 708/710 | `eval20_pairs/content_08.json`, same keys | supported |
| A9 | Pair 09: redon-still-life-with-flowers.jpg, chosen `coarsex1`, Δ CLIP content −0.0287, Δ colour +0.0086; caption Δ edge −0.002 | REPORT.md:657, 713/715 | `eval20_pairs/content_09.json`, same keys | supported |
| A10 | Pair 10: seurat-grande-jatte.jpg, chosen `coarsex4`, Δ CLIP content −0.1016, Δ colour +0.0237; caption Δ edge +0.007 | REPORT.md:658, 718/720 | `eval20_pairs/content_10.json`, same keys | supported |
| A11 | Pair 11: vangogh-moulin-de-blute-fin.jpg, chosen `finex0.25`, Δ CLIP content +0.0200, Δ colour −0.0015; caption Δ edge +0.021 | REPORT.md:659, 723/725 | `eval20_pairs/content_11.json`, same keys | supported |
| A12 | Pair 12: vangogh-la-berceuse.jpg, chosen `uniformx4`, Δ CLIP content −0.0064, Δ colour +0.0022; caption Δ edge −0.025 | REPORT.md:660, 728/730 | `eval20_pairs/content_12.json`, same keys | supported |
| A13 | Pair 13: seurat-grande-jatte.jpg, chosen `coarsex4`, Δ CLIP content −0.0477, Δ colour +0.0197; caption Δ edge −0.014 | REPORT.md:661, 733/735 | `eval20_pairs/content_13.json`, same keys | supported |
| A14 | Pair 14: vangogh-self-portrait-1887.jpg, chosen `coarsex0.25`, Δ CLIP content +0.0676, Δ colour +0.0277; caption Δ edge +0.044 | REPORT.md:662, 738/740 | `eval20_pairs/content_14.json`, same keys | supported |
| A15 | Pair 15: cross-beach-at-cabasson.jpg, chosen `finex1`, Δ CLIP content +0.0073, Δ colour −0.0015; caption Δ edge +0.003 | REPORT.md:663, 743/745 | `eval20_pairs/content_15.json`, same keys | supported |
| A16 | Pair 16: vangogh-la-berceuse.jpg, chosen `coarsex1`, Δ CLIP content −0.0130, Δ colour +0.0071; caption Δ edge +0.007 | REPORT.md:664, 748/750 | `eval20_pairs/content_16.json`, same keys | supported |
| A17 | Pair 17: vangogh-la-berceuse.jpg, chosen `coarsex4`, Δ CLIP content −0.0194, Δ colour +0.0281; caption Δ edge +0.005 | REPORT.md:665, 753/755 | `eval20_pairs/content_17.json`, same keys | supported |
| A18 | Pair 18: gauguin-te-raau-rahi.jpg, chosen `coarsex0.25`, Δ CLIP content +0.0747, Δ colour +0.0097; caption Δ edge +0.055 | REPORT.md:666, 758/760 | `eval20_pairs/content_18.json`, same keys | supported |
| A19 | Pair 19: vangogh-self-portrait-1887.jpg, chosen `coarsex4`, Δ CLIP content −0.0940, Δ colour +0.0212; caption Δ edge −0.001 | REPORT.md:667, 763/765 | `eval20_pairs/content_19.json`, same keys | supported |
| A20 | Pair 20: vangogh-self-portrait-1887.jpg, chosen `coarsex1`, Δ CLIP content +0.0291, Δ colour +0.0215; caption Δ edge +0.012 | REPORT.md:668, 768/770 | `eval20_pairs/content_20.json`, same keys | supported |
| A21 | "Positive Δ CLIP content is better; positive Δ colour distance is worse … the enhancement minus the baseline" | REPORT.md:670 | build_report.py:1359–1362; metric directions in metrics_style.py:243–255 | supported |
| A22 | Caption verdict "wins on both axes … closer to the painting's palette and closer to the photograph" (pairs 11, 15) | REPORT.md:723, 743 | The numbers agree (Δ CLIP > 0, Δ colour < 0) | supported |
| A23 | Caption verdict "a clear case of the trade-off — **visibly** more of the photograph survives" (pairs 03, 05, 07, 08, 14, 18, 20) | REPORT.md:683, 693, 703, 708, 738, 758, 768 | **Nobody looked.** The sentence is a template picked by the rule Δ CLIP > 0.02 and Δ colour > 0 (build_report.py:1377–1379) | human claim, team must confirm |
| A24 | Caption verdict "loses on content … the chosen candidate **over-stylised** this photograph" (pairs 01, 09, 10, 13, 19) | REPORT.md:673, 713, 718, 733, 763 | A template picked by Δ CLIP < −0.02 (build_report.py:1380–1382). "Over-stylised" is never checked; pair 09 chose `coarsex1`, the baseline's own weight. | human claim, team must confirm |
| A25 | Caption verdict "little **visible** difference in content … paid its cost for nothing" (pairs 02, 04, 06, 12, 16, 17) | REPORT.md:678, 688, 698, 728, 748, 753 | A template picked by \|Δ CLIP\| ≤ 0.02 and Δ colour > 0 (build_report.py:1383–1385) | human claim, team must confirm |

**Most important (worst first)**

1. **S14 / S21: a frozen part changed after the evaluation, and the report says it didn't.** `metrics_style.ssim` is the objective's SSIM term. Its change is not "outside the frozen procedure". The app now runs the changed search.
2. **S82: the key §2.9 excuse is contradicted by the team's own development data.** At μ = 16 the search already picks the coarse profile on 5 of 6 development pairs. That was visible before the freeze.
3. **S1 / S67: "significantly improves structural fidelity"** rests on the objective's own SSIM and on one secondary metric at p = 0.041, uncorrected for 6 tests.
4. **S86: the classifier score did not go up.** The report says the objective's numbers "look much kinder", but the mean target probability fell.
5. **S9: there are four freeze records, not three.** The missing one holds an undocumented intermediate `metrics_style.py`.
6. **A23–A25: the captions say "visibly" and "over-stylised"**, but they are automatic templates. Either look at each pair and confirm, or reword.
7. **S29, S41, S53:** six tests, not seven; no cost row in the table; the choices are not "forced" because tie is allowed.
8. **No saved evidence:** S3, S4, S5, S10, S15, S19, S28, S51, S71, S75, S76, S78, S79, S81, S85.

---

## 2. `EXPLAINER.md` (result lines)

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| X1 | "**Part 2's enhancement did not work**" | EXPLAINER.md:73–74 | Primary metrics: no content gain (p = 1.0), colour worse (p = 0.0004) | supported |
| X2 | "On your 20 photographs it made colour match **significantly worse** and left content unchanged, at 9× the compute" | EXPLAINER.md:501–502 | S31, S32, S43 | supported |
| X3 | "The search picked the **`coarse`** profile on **17 of 20** photographs. `coarse` down-weights `conv1_1` to 0.25 and raises the deep layers" | EXPLAINER.md:505–506 | S50, S74 | supported |
| X4 | "Colour is a shallow-layer statistic … Suppress `conv1_1` and you stop transferring the palette" | EXPLAINER.md:507–510 | As S75, S76 | no saved evidence |
| X5 | "Our SSIM is computed on luminance only" | EXPLAINER.md:511 | As S77 | supported |
| X6 | "the painting classifier can identify which of twenty paintings a patch came from using texture alone" | EXPLAINER.md:512–514 | As S78 | no saved evidence |
| X7 | "So the objective contained no term that valued colour" | EXPLAINER.md:516 | As S79 | no saved evidence |
| X8 | "the **only two** photographs where colour improved are the **only two** where the search chose the `fine` profile" | EXPLAINER.md:517–519 | As S84 | supported |
| X9 | The lesson: "combining a colour-blind content term with a colour-invariant classifier gives a search over style-layer weights no reason to preserve colour" | EXPLAINER.md:521–522 | A generalisation resting on X6 | no saved evidence |

**Most important (worst first)**

1. **X6 / X7 / X9:** "the classifier is colour-invariant" is the step the whole diagnosis hangs on, and nothing tests it.
2. **X4:** the shallow-layer colour argument is plausible but unmeasured.
