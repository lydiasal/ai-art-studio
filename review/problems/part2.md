# Part 2 problems: Generative Engine (method, development set, tuning, classifier, freeze, code)

**Stage 2 ("Check"), 15 December 2026.** First pass: Part 2. Branch `review`, draft tag `draft` (`648b92c`).

**Blinding.** This file says nothing about the results on the 20 final photos: no per-photo outcomes, no aggregate eval20 numbers, nothing about which method kept content or colour better (on the 20 photos or on the development pairs). Those problems are in `review/problems/part2-SEALED.md`. Do not open that file until you have done the blind rating (`review/blind-rating.md`).

**What was checked, and how.** Every Stage 1 claim in `review/claims/part2.md` was rechecked against the code and saved files. Read-only, `python3` without torch, numpy or PIL. The weights (Git LFS pointers), `data/`, `eval/content20/`, the W&B runs and the preference-study folders are not in this clone, so any check that needs them is marked **not checked**.

**Check scripts** (all in `review/checks/`, run as `python3 <script> "<repo root>"`):

| Script | What it checks |
|---|---|
| `part2_freeze_diff.py` | every FREEZE record against the others and against today's files; which Part 2 files no record covers |
| `part2_heldout_reads.py` | code that reads the 20-photo folder or ties a design choice to it; photo sizes; SHA-1 of the photos (not checked: folder missing) |
| `part2_eval_protocol_neutral.py` | neutral protocol only: number of paintings, same size and steps, same output pixel size for both methods |
| `part2_classifier_numbers.py` | crop counts recovered from the saved accuracies; on the 6 development pairs, whether p(target painting) rises with the style weight |
| `part2_optimizer_and_dev.py` | the optimiser numbers behind §2.2; which development photos and paintings are really used; the per-layer scale of the style loss |
| `part2_gallery_vs_starter.py` | the 20 paintings against the course starter kit (needs a second argument: the starter folder) |
| `mu_recompute.py`, `tile_leak_sim.py` | Stage 1 scripts, rerun today with the same output |

**Fix rules used below.** Report text is fixed in `src/build_report.py`, never in `REPORT.md`. Five files are in the FREEZE records (`src/nst.py`, `src/enhance.py`, `src/style_classifier.py`, `src/run_eval20.py`, `src/metrics_style.py`). Editing even a comment in them changes their digest, so their stale comments are recorded in `CODE_GUIDE.md` instead (see P2-18). Where the report prints a string from a result JSON (`optimizer_comparison.json` → `conclusion`, `style_classifier.json` → `negatives`), the fix is to stop printing that string in `build_report.py` and write the corrected text there. The JSON stays as the run wrote it.

---

## Must fix

### P2-01 The "human pick" that justifies the objective was made during implementation, not by an independent rater

- **Severity:** must fix
- **Fix type:** team only (who picked, and whether we redo the picks), then wording
- **Location:** `src/build_report.py:728–739` (REPORT.md:371, 373); `src/enhance.py:73–74`; `src/tune_enhance.py:115–119`, `271–273`; `EXPLAINER.md:358`
- **Evidence:** `reports/human_candidate_picks.json` → `disclosure`: the picks were made during implementation, "not by an independent rater. They are used only to choose one scalar (lambda) …". The report uses the same picks a second time, to support μ (REPORT.md:373, "agrees with the human pick … on 4 of 6"). `mu_recompute.py` at μ = 16: multiplier agreement 4/6, exact-candidate agreement **0/6**. The visual notes the report quotes ("a cathedral facade needs a quarter of the baseline weight …") are notes saved with the same picks (`human_candidate_picks.json` → `notes`).
- **Why it matters:** these picks are the only target outside the objective that the report uses to defend the final design. Calling the implementer's own judgement "a human" pick is a false human claim. It is also the first thing an examiner will ask about once they see the file's own disclosure.
- **Exact fix:**
  1. Team: confirm in writing who made the picks.
  2. Optional, team (about 15 minutes): each of us picks the best candidate on `reports/figures/candidate_sheets/*.jpg`, with the candidate labels covered. If we do this, the report says it was done after the freeze, as a check.
  3. `src/build_report.py:728–732`, replace "A human looking at the same nine candidates per pair picks three different multipliers … Agreement between the automatic choice and that human choice was at chance level." with: "On the same nine candidates per pair, a pick made during implementation (not an independent human rater; see `reports/human_candidate_picks.json`) used three different multipliers. Agreement between the automatic choice and that pick was at chance level."
  4. `:736–738`, replace "and agrees with the human pick of the style-weight multiplier on 4 of 6 development pairs against a 1-in-3 chance rate" with "and agrees with the saved pick of the style-weight multiplier on 4 of 6 development pairs (chance is 1 in 3), though never on the exact candidate (0 of 6)".
  5. `EXPLAINER.md:358`: superseded by `CODE_GUIDE.md` (already correct there).
- **Status:** checked
- **Stage 1 claim IDs:** R74, R75, R79, E23, M18

### P2-02 No saved evidence for how μ = 16 was chosen, and the stated "range 8–24" does not match the saved data

- **Severity:** must fix
- **Fix type:** limitation (μ is frozen); team only for the true history
- **Location:** `src/build_report.py:738–742` (REPORT.md:373); `src/enhance.py:85`; `src/tune_style.py:198`; `run_all.sh:69–74`
- **Evidence:**
  - No script sweeps μ and no JSON contains it. `16.0` is a hard-coded default (`enhance.py:85`, `tune_style.py:198`). `tune_enhance.py` chooses λ for the first objective (`enhance_tuning.json` → `chosen_lambda 2.0`), never μ.
  - `run_all.sh:69–74` stops unless `style_policy.json` (μ included) exists, and only then trains the classifier (line 74) whose log-probability μ is meant to balance. So the documented pipeline cannot have produced μ.
  - `mu_recompute.py` (today): all three multipliers are chosen for μ = 6 to 20, only two for μ = 22 to 32, so "non-degenerate over 8–24" is wrong. Multiplier agreement with the saved pick is 4/6 only for μ = 16, 18, 20; it is 2/6 (below the 1-in-3 chance rate) for μ = 2 to 14. Exact-candidate agreement is 0/6 for every μ above 0.
- **Why it matters:** "Where does 16 come from?" is a near-certain defense question. The current text describes a sweep that does not exist.
- **Exact fix:** team first writes down how 16 was really chosen. Then replace `:738–742` ("μ was set to 16, the middle of the range 8–24 … presented as a tuned optimum.") with: "μ = 16 was set by hand during development; no saved script sweeps it. Recomputing the objective from the saved development runs (`review/checks/mu_recompute.py`) shows that μ = 16 to 20 give the same picks, which agree with the saved pick of the multiplier on 4 of 6 pairs, while μ = 2 to 14 agree on only 2 of 6. With six development pairs this is weak support, and we state it as a limitation rather than a tuned optimum." If the team wants the check script cited from the report, copy it into `src/` first (the `review/` folder is not submitted).
- **Status:** checked (history of the choice: not checked, needs the team)
- **Stage 1 claim IDs:** R78, R79, R80, M7, M21, E11, E21

### P2-03 A frozen part changed after the evaluation, and the report says it did not

- **Severity:** must fix
- **Fix type:** limitation (the SSIM code is frozen; the frozen version is not saved, so it cannot be restored and checked against its digest)
- **Location:** `src/build_report.py:780–799` and `:1108` (REPORT.md:396, 401, 509); `src/enhance.py:218, 245–247`; `src/metrics_style.py:77–98`; `student/engine.py:437–438`
- **Evidence:** `part2_freeze_diff.py`: `src/metrics_style.py` has three versions, `a2d1ba77` (before the evaluation), `e1ea5466` (`FREEZE_after_analysis`), `65e99780` (today). `enhance.py:218` imports `ssim` from it and `:245–247` puts it inside J. So the objective's second term changed after the freeze. The app (`engine.py:437`) and any rerun of the enhancement now use the changed SSIM. The reported outputs were painted with the frozen one (every trace objective equals log p + 16·SSIM_trace exactly, Stage 1 S22).
- **Why it matters:** the assignment requires a frozen procedure (Part 2.5a). The report says "none of them is part of the frozen procedure" and "every artefact the evaluation actually depends on … has an identical digest", and both are false. An examiner who diffs the records will find it.
- **Exact fix:** in `src/build_report.py`:
  - `:781–782`, replace "and none of them is part of the frozen procedure:" with "and one of them, `src/metrics_style.py`, is part of the frozen procedure, because its `ssim()` is the second term of the search objective:".
  - After the `metrics_style.py` bullet (`:786–790`), add: "Because the objective uses this function, the enhancement as it runs today (in the app, or if rerun) is not byte-for-byte the frozen procedure: its SSIM term now uses the unpadded version. The outputs reported here were painted before the change, with the frozen version. We kept the correction because the old code was not saved, so it could not be restored and checked against its recorded digest."
  - `:795–799`, replace "every artefact the evaluation actually depends on … is the one that was frozen." with "the style policy, the style classifier, `src/nst.py`, `src/enhance.py`, the development-set results and the evaluation photo manifest have identical digests before and after. The procedure that produced the reported outputs is the one that was frozen; the only frozen file changed since is `src/metrics_style.py` (above)."
  - `:1108`, replace "the freeze discipline held" with "the freeze held for the evaluation run".
- **Status:** checked
- **Stage 1 claim IDs:** E28, M9, S14, S21, S92 (neutral parts)

### P2-04 The held-out rule: the 20 photos shaped three design choices, and nothing shows the method was frozen before they arrived

- **Severity:** must fix
- **Fix type:** team only (the timeline, and who looked at the photos), then wording
- **Location:** `src/build_report.py:545–551`, `:659–661`, `:804–805` (REPORT.md:269, 333, 405); `src/build_dev_content.py:6–7, 26–27`; `src/nst.py:52–55`; `src/run_eval20.py:44–47`; `README.md:111–117`; `EXPLAINER.md:195, 391`
- **Evidence** (`part2_heldout_reads.py`):
  - **Design choices tied to the photos.** `build_dev_content.py:26`: "Subject families that mirror the final evaluation photos". `nst.py:52–55`: the 1.6 aspect cap in `load_tensor` is justified by "most of the evaluation photographs are 945x2048". It keeps 614 of 832 px (74%) of the long side of such a photo. `run_eval20.py:44–47`: each photo was paired with a painting by its subject, so someone looked at the photos before the run.
  - **Other readers of the folder.** `src/calibrate_ood.py:47, 256` (Part 1, described as qualitative) and `src/preference_study.py:77` (after the evaluation, legitimate). `README.md:111` says "read by exactly one script".
  - **The test is weak.** `tests/run_tests.py:505–541` compares file paths and exact SHA-1s only, so a resized copy would pass.
  - **Timeline.** The photos' WhatsApp names say 8 Dec 2026, 19:49 local time (`eval/content20_manifest.json`). The first FREEZE record is 21:45 UTC the same day. No record has a git commit (`git_commit: null` in all five), and `enhance_tuning.json`, `human_candidate_picks.json` and `screening_validation.json` carry no date. So nothing shows that the second design (SSIM, μ) predates the photos.
  - **Neutral protocol checks pass** (`part2_eval_protocol_neutral.py`): 11 distinct paintings (code and JSON agree; the assignment asks for 5), all 20 pairs at size 384 and 300 steps, and all 20 baseline/enhanced output pairs have identical pixel sizes.
- **Why it matters:** "never used for classifier training, tuning, or method development" is an explicit requirement (Part 2.5b). The report's "no parameter in this project was chosen by looking at them" is too strong, and the defense will ask when the photos arrived.
- **Exact fix:**
  1. Team: write the real timeline (photos received → development set built → second design → μ set → freeze → evaluation run), from chat logs or file dates on the inputs machine. It goes into the report and the question bank.
  2. `src/build_report.py:549–551`, replace "It exists so that the 20 personal photos stay untouched: no parameter in this project was chosen by looking at them." with: "It exists so that the 20 personal photos are not used for tuning. No model or setting was trained or tuned on them. Three choices did depend on them, and we state them: the development categories were picked to resemble the kinds of scene in the final photos; the aspect-ratio cap in `load_tensor` (the long side is cropped to at most 1.6 times the short side) was set with their 945×2048 phone format in mind; and each final photo was paired with a painting of a related subject before the run. All three apply equally to the baseline and the enhancement."
  3. `:659–661`: keep "before the evaluation photographs were touched" only if the timeline confirms it. Otherwise write "before the final evaluation was run".
  4. `:804–805`: "20 personal photographs that were never used for training, tuning or development" becomes "20 personal photographs that were not used to train or tune any model or setting (see §2.3 for the choices they did influence)".
  5. `README.md:111–112`: list the readers truthfully (`run_eval20.py`; `preference_study.py` after the evaluation; `calibrate_ood.py`, qualitative only, Part 1).
- **Status:** checked (photo SHA-1s against the manifest: not checked, needs `eval/content20/`; timeline: not checked, needs the team)
- **Stage 1 claim IDs:** R31, R60, M20, M22, E4, E31, S24

### P2-05 "Judged by eye": nobody has confirmed who chose the baseline style weight

- **Severity:** must fix
- **Fix type:** team only
- **Location:** `src/build_report.py:562–572` (REPORT.md:273, 280); `student/checkpoints/style_policy.json` → `notes.baseline_selection`; `README.md:87–88`; `EXPLAINER.md:55–57, 206–208, 476–482`; `src/build_report.py:516–520` (REPORT.md:231, "looked less stylised")
- **Evidence:** the only record is the policy's own note ("chosen by visual inspection of the development-set comparison strips"). Every other judgement in this draft that the files attribute (`human_candidate_picks.json`) was made during implementation, not by an independent rater. The visual descriptions at REPORT.md:280 ("below about 10⁵ the output is a recoloured photograph …") and REPORT.md:231 are not tied to any person.
- **Why it matters:** the assignment requires the baseline to be tuned by looking (Part 2.3b). The report must say truthfully how this choice was made. Either way, each of us must be able to say what the strips show.
- **Exact fix:** team: each of us opens the 6 strips in `reports/figures/style_grid/strip_*.jpg` (development data, safe to view before the blind rating) and writes down which weight we would choose and why. If all three of us land on 1e6, keep the text and add "confirmed by each team member on the development strips after the draft was written". If the original choice was made another way, say so in `:563` ("… and the results judged by eye by <who>"). Rewrite `:568–571` in our own words from what we see. Do the same for "looked less stylised" at `:518–519`, using `reports/figures/optimizer_comparison.jpg`.
- **Status:** not checked (needs: the team's statement)
- **Stage 1 claim IDs:** R17, R36, R38, M15, E1, E7, E34

### P2-06 The style classifier's validation split leaks, so 99.66% is optimistic

- **Severity:** must fix
- **Fix type:** limitation (retraining is not allowed)
- **Location:** `src/build_report.py:603–614` (REPORT.md:304, 306); `src/style_classifier.py:19–25, 132–144, 263–266`
- **Evidence:** `tile_leak_sim.py` (today): **59.1%** of training crops overlap a validation tile; **85.5%** of validation-tile area lies inside at least one training crop. A crop is 18–45% of the painting's side (`style_classifier.py:136`) while a tile is 25%. The same validation split also picks the best epoch (`:263–266`), and there is no test split. Train accuracy is 1.0 from epoch 3 (`style_classifier.json` → `history`).
- **Why it matters:** the report claims "no validation crop region was ever trained on". That is false, and it is the kind of split leak the course warns about (keep related versions in one split).
- **Exact fix:** `src/build_report.py:603–607`, replace "A crop belongs to the split of the tile its centre falls in, so no validation crop region was ever trained on." with: "A crop belongs to the split of the tile its centre falls in. This does not fully separate the splits: a crop can be up to 45% of the painting's side while a tile is 25%, so training crops centred next to a validation tile overlap it. Re-simulating the crop plan, about 85% of the validation-tile area lies inside at least one training crop. The same split also chose the best epoch. The validation accuracy below is therefore optimistic." At `:612–614`, change "reliably distinguishes" to "distinguishes".
- **Status:** checked (simulation uses Python `random`, not the numpy seed; the exact crops need the `.pt` file's `crop_plan`)
- **Stage 1 claim IDs:** R48, R51, E9

### P2-07 The classifier's training data is described wrongly in the report, the code and the JSON

- **Severity:** must fix
- **Fix type:** mechanical (plus one fact the team confirms on the inputs machine)
- **Location:** `src/build_report.py:600–602` prints `style_classifier.json` → `negatives` (REPORT.md:302); `src/style_classifier.py:27–28, 280`; `EXPLAINER.md:355`
- **Evidence:** the function that builds the photo class (`style_classifier.py:81–120`) takes Oxford-IIIT Pet *training* images plus Places365 *validation* scenes, and excludes the development photos (by Places365 index, `:108–111`, and by path, `:116–117`). The report and JSON say "Oxford-IIIT Pet training images + Part-2 development photos" (a string hard-coded at `:280`). If `data/places365` was missing at training time, the code silently uses Pets only (`:105–106`). `part2_classifier_numbers.py` shows 1200 photo crops either way, so the saved numbers cannot tell the two cases apart.
- **Why it matters:** the assignment asks for the classifier's training data (Part 2.4b, Part 4 outline). The current sentence is wrong.
- **Exact fix:** team: on the inputs machine, check that `data/places365` exists (the training run's printout, or W&B run `part2-style-classifier`, would also show it). Then in `src/build_report.py:601–602` stop printing `clf['negatives']` and write: "Random crops of the 20 paintings (160 per painting), plus a 21st 'photograph' class made of crops of 600 Oxford-IIIT Pet training images and 600 Places365 validation scenes. The development photos and the 20 evaluation photos are excluded." `style_classifier.py:27–28, 280` is a frozen file: record the error in `CODE_GUIDE.md` (already there), do not edit it.
- **Status:** checked (whether Places365 was really used: not checked, needs `data/places365` or the training log)
- **Stage 1 claim IDs:** R44, E20

### P2-08 The development set is described wrongly

- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:545–559` (REPORT.md:269, 271); `EXPLAINER.md:194`; `src/build_dev_content.py:6–7`
- **Evidence** (`part2_optimizer_and_dev.py`): `build_dev_content.py` builds 14 photos, but only 6 are used by any script (vineyard, river, beach, church, alley, florist). The other 8 are never used. All tuning uses the same 6 fixed (photo, painting) pairs (`tune_style.py:36–43` = `tune_enhance.py:47–54`); the optimiser comparison uses 3 of them. They are all places, with no people or animals, while the final set has people, pets and a selfie (`run_eval20.py:48–68` comments). Only 6 of the 20 paintings appear in development, and 6 of the 11 final-evaluation paintings never do. The final photos are 632–1536 px wide, at most 2048 px on the long side (`eval/content20_manifest.json`), not "several thousand pixels wide". "Stable … across both optimisers" has no evidence: the style-weight grid is Adam only (30 runs, all `adam`).
- **Why it matters:** the assignment asks for a development set "covering different subjects and style paintings" (Part 2.2a). The text overstates it and contains two factual errors an examiner can check from the repo.
- **Exact fix:** `src/build_report.py:545–548`, replace with: "The development set is **6 fixed (photo, painting) pairs**. The photos are Places365 validation scenes (vineyard, river, beach, church, alley, florist shop), one per category, chosen with a fixed seed by `src/build_dev_content.py` (which builds 14 such photos; the other 8 were never used). They cover 6 of the 20 paintings and include no people or animals, unlike the final photos; that is a limitation of the set." `:555–559`: "several thousand pixels wide" becomes "632 to 1536 px wide (most are 945×2048 phone images)". Delete "and across both optimisers", and change "The style weight was nevertheless stable across six very different pairs" to "On the six development pairs the same style weight worked for all of them".
- **Status:** checked (`data/dev_content/PROVENANCE.json` itself: not checked, needs `data/`)
- **Stage 1 claim IDs:** R27, R28, R29, R33, R34, E3

### P2-09 The PDF shows no style-weight strip, only a folder name

- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:564–573` (REPORT.md:276–280)
- **Evidence:** §2.3 shows a line chart (`part2_style_weight.png`) and says "The comparison strips for every pair are in `reports/figures/style_grid/`". Six strips exist (`reports/figures/style_grid/strip_*_adam.jpg`, real JPEGs, 2100×324). The plan's Stage 4 checklist requires at least one in the PDF, and the assignment asks to "briefly illustrate how your parameter choices affected the results" (Part 2.3c).
- **Why it matters:** an easy mark to lose. The strip is the direct visual evidence for "tuned by looking".
- **Exact fix:** in `src/build_report.py`, after the paragraph ending at `:572`, add `doc.figure("style_grid/strip_dev_church__cezanne-bay-of-marseille_adam.jpg", "One development pair across the five style weights (1e4 to 1e8, left to right after the photo and the painting). The chosen weight is 1e6.")`. Choose the pair as a team (P2-05). `doc.figure` checks `FIG / filename`, so the subfolder path works.
- **Status:** checked
- **Stage 1 claim IDs:** none (assignment requirement)

### P2-10 §2.7 must be redone after the blind rating, and the study scripts are not ready for three raters

- **Severity:** must fix
- **Fix type:** mechanical (the code), plus the team's ratings
- **Location:** `src/preference_study.py:49, 128, 181, 233–244, 246–256`; `src/build_report.py:888–896, 945–957` (REPORT.md:455, 466)
- **Evidence:**
  - `RATERS = ("rater1", "rater2")` (`:49`).
  - Inter-rater agreement compares only the first two ballots (`:233–236`, `names[0], names[1]`), so a third rater is ignored.
  - The pooled sign test adds every rater's answers together (`:246–256`), so one item counts up to three times. With 20 items and 3 raters, that overstates significance.
  - The report says "three forced choices per pair", but `tie` is allowed (`:48`).
  - The generated instructions (`:128`) and the score protocol (`:181`) still say "coin flip per item", but the build is balanced (`:65–71`).
  - The first-attempt paragraph is printed only if `reports/preference_study_attempt1/results.json` exists (`build_report.py:888`). That folder is not in the repo, so a rebuild from this repo silently drops it.
- **Why it matters:** the report calls this "the clearest gap in the project". Once we rate, §2.7 is the only human evidence in Part 2, so it must be scored correctly.
- **Exact fix:**
  - `preference_study.py:49`: `RATERS = ("rater1", "rater2", "rater3")`.
  - `:233–244`: compute agreement for every pair of raters, plus Fleiss' kappa or mean pairwise agreement.
  - `:246–256`: pool by item (each item's majority answer across raters, ties dropped), not by rater×item, and keep the per-rater tests.
  - `:128` and `:181`: "balanced: exactly half of the items have the baseline on the left, in a seeded random order".
  - `build_report.py:894`: "three forced choices" becomes "three questions per pair, each answered A, B or tie".
  - After the rating: rewrite `:945–957` with the real result. Then decide with Lydia whether the attempt-1 folder is added to the repo or the attempt-1 paragraph is rewritten without its numbers (sealed detail in `part2-SEALED.md`).
  - Do **not** run `build` again if the draft's prepared study folder is used. Its key must stay unopened.
- **Status:** checked (code); the study itself: not checked, needs `reports/preference_study/` or `eval/content20/`
- **Stage 1 claim IDs:** M11, S53, S60, S61, S62, S64 (neutral parts)

---

## Should fix

### P2-11 §2.2's explanation, that L-BFGS "stalls near its initialisation", is contradicted by its own numbers, and the set-up has two features that could cause the effect

- **Severity:** should fix
- **Fix type:** mechanical (wording). A re-measurement would be "changes results" (May approves) and needs torch and the development photos.
- **Location:** `src/build_report.py:516–543` (REPORT.md:231, 233, 259, 262), including the JSON `conclusion` printed at `:538`; `src/nst.py:154–156, 229–232, 241–259, 262–265`; `src/compare_optimizers.py:7–10, 134–138`
- **Evidence:**
  - **The runs moved.** `part2_optimizer_and_dev.py`: every run starts from the photo (content loss 0). At 1e8, L-BFGS ends with content loss 0.278 / 0.285 / 0.449, as far from the photo as Adam (0.318 / 0.205 / 0.379) or further. So it did not stall near its start. The non-monotonic style loss itself is real: 4 violations, including beach 1e4 → 1e6.
  - **The L-BFGS set-up is unusual** (code reading). Each "step" is one L-BFGS iteration (`max_iter=1`, `nst.py:230`), and the pixels are clamped to [0, 1] after every step, outside the optimiser (`:264–265`). Clamping changes the image without L-BFGS knowing, which corrupts its curvature memory.
  - **The logged loss may not be the final image's.** The losses are those of the last closure call (`:256–258`). With a strong-Wolfe line search, PyTorch evaluates the closure at trial points, and the step it accepts need not be the last point evaluated. Both optimisers' logged losses are also from before the last update and clamp.
  - Line-search behaviour was never logged, and nothing records that L-BFGS was "the first one tried".
- **Why it matters:** §2.2 is presented as "a real finding" (REPORT.md:509). An examiner can disprove the stated mechanism from the table in the report itself.
- **Exact fix:**
  - `src/build_report.py:522–525`, replace "The explanation is that … stalls near its initialisation." with: "We did not log the line search, so we cannot say exactly why. The runs did not stall: at the largest weight L-BFGS moved as far from the photo as Adam (see the content losses below). Two features of our set-up may contribute: we run one L-BFGS iteration per step and clamp the pixels to [0, 1] after each step outside the optimiser, which invalidates L-BFGS's curvature memory. The losses we log are also those of the last loss evaluation, which for L-BFGS may be a line-search trial point rather than the final image."
  - `:538`: stop printing `optcmp['conclusion']` and write: "Adam is used for the baseline because, in this set-up, its achieved style loss falls as the style weight rises, while L-BFGS's does not; L-BFGS is also slower per image here (64 s against 25 s)."
  - `:515–516`: drop "and it was the first one tried" unless the team confirms it.
  - Record `nst.py:154–156` and `compare_optimizers.py:7–10` in `CODE_GUIDE.md` (the first is in a frozen file; the second may be edited).
  - Optional (May approves): rerun `compare_optimizers.py` with the losses recomputed on the final clamped image, and with L-BFGS without the per-step clamp. It overwrites `optimizer_comparison.json` and the figure, but no frozen file.
- **Status:** checked (whether the trial-point logging changes the numbers: not checked, needs torch and `data/dev_content/`)
- **Stage 1 claim IDs:** R15, R19, R24, R26 (caption), E6

### P2-12 "At every λ the search chose one style-weight multiplier" is false for three of the seven λ values

- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:726–727` and the figure caption `:748–752` (REPORT.md:371, 378, 380); `src/enhance.py:71–72`
- **Evidence:** `enhance_tuning.json` → `lambda_selection.*.picks`: λ = 0 → only ×4; λ = 0.25 → ×1 and ×4; λ = 0.5 → ×0.25 and ×1; λ = 1.0 → ×0.25 and ×1; λ = 2, 4, 8 → only ×0.25. The report's own table (REPORT.md:363–369) shows two multipliers at 0.25–1.0. The λ picks also come from the 100-step screening scores (`tune_enhance.py:132`), not the full runs.
- **Why it matters:** the claim and the table next to it disagree on the same page.
- **Exact fix:** `:726–728`: "At every λ the search chose one style-weight multiplier for all six pairs: the per-image search had degenerated into a global style-weight setting with extra steps." becomes "At four of the seven λ values the search chose one style-weight multiplier for all six pairs, and at the other three it mixed only two: the per-image search had nearly degenerated into a global style-weight setting." Caption at `:751–752`: "chooses one style-weight multiplier for every image at every λ" becomes "chooses at most two style-weight multipliers across the six images, and only one at most λ values".
- **Status:** checked
- **Stage 1 claim IDs:** R73, R83

### P2-13 The report never says what the classifier is, how it was trained, or how much data it had

- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:596–620` (§2.4, REPORT.md:298–312)
- **Evidence:** §2.4 has task, data source, split rule, accuracy and role, but no model, no training settings, no crop counts and no scoring rule (grep of §2.4 for ResNet, epoch settings and crop counts finds nothing). From the code: ResNet-18 pretrained on ImageNet, with a new 21-way head and only `layer4` unfrozen (the Part 1 `Analyzer` class, `style_classifier.py:207–208`); AdamW, learning rate 1e-3 for the head and 1e-4 for the backbone, weight decay 1e-4; label smoothing 0.05; batch 48; 6 epochs; 224 px crops with flips and mild colour jitter (`:174–175, 194–210`). Scoring averages the softmax over 5 fixed 55% crops (`:315–333`). `part2_classifier_numbers.py`: 3525 training and 875 validation crops (3200 painting, 1200 photo; 240 photo crops in validation); training took 3.8 minutes.
- **Why it matters:** the assignment says "Train or fine-tune a classifier of your choice" and asks for its training data (Part 2.4). The examiner will ask what the model was.
- **Exact fix:** in `src/build_report.py`, after the Training data paragraph (`:602`), add: "**Model and training.** The classifier reuses the Part 1 model class: an ImageNet-pretrained ResNet-18 with a new 21-way head, fine-tuned with only its last block (`layer4`) unfrozen. AdamW (learning rate 1e-3 for the head, 1e-4 for the backbone), cross-entropy with label smoothing 0.05, batch 48, 6 epochs, 224 px crops with horizontal flips and mild colour jitter. 3525 training and 875 validation crops (3200 painting crops, 1200 photograph crops); training took about 4 minutes. To score a stylised output, it averages the softmax over five fixed crops (centre and four corners, each 55% of the image)." Derive the crop counts from the `.pt` file's `crop_plan` once the real weights are available, to confirm.
- **Status:** checked (crop counts: derived from saved accuracy fractions; confirm against the `.pt` `crop_plan`)
- **Stage 1 claim IDs:** none (assignment requirement)

### P2-14 Part 2 does not say what it reused, and cites none of its sources

- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py` §2.1 (from `:476`) and §2.3 (REPORT.md:216–296)
- **Evidence:**
  - Part 2 mentions "Gatys, Ecker and Bethge" and "Places365" by name only, with no reference.
  - The VGG-19 weights, CLIP (used for the metrics), the Oxford-IIIT Pet images and the Part 1 model class are reused without saying so.
  - The paintings' source is never given. `part2_gallery_vs_starter.py` shows all 21 files in `materials/styles/` are byte-identical to the starter kit. The starter's `DATA.md` says they are CC0 artworks from the Art Institute of Chicago, and `manifest.json` → `source.license` agrees. So Stage 1's E2 ("shipped with the starter") is now **supported**.
- **Why it matters:** the assignment says "Clearly identify what you reused and what you implemented and evaluated for each task". The plan's Stage 4 also requires every dataset, pretrained model and painting to be cited.
- **Exact fix:** add a short "Reused and built" paragraph at the start of §2.1 in `src/build_report.py`: "**Reused:** VGG-19 with ImageNet weights from torchvision (Simonyan & Zisserman, 2015); the 20 paintings from the course starter kit (Art Institute of Chicago open access, CC0); Places365 validation photos (Zhou et al., 2017) for development; the Part 1 ResNet-18 model class and Oxford-IIIT Pet training images for the classifier's photo class; the Part 3 CLIP model for evaluation metrics. **Built and evaluated here:** the style-transfer loop, losses and hooks; the baseline tuning; the style classifier; the candidate search and its evaluation." Add the Gatys et al. (2016) reference.
- **Status:** checked
- **Stage 1 claim IDs:** E2 (now supported)

### P2-15 Resolution, steps, initialisation, learning rate and content weight were never varied, and the report gives no reason for them

- **Severity:** should fix
- **Fix type:** team only (the reasons), then wording
- **Location:** `src/build_report.py:576–590` (REPORT.md:282–295); `src/nst.py:48–66`
- **Evidence:** `style_baseline_grid.json` has 30 runs, all Adam, 300 steps, 384 px, content weight 1, the same layers and content initialisation. Only the style weight varies. No loss-per-step curve was ever saved (`log_every=0` everywhere), so "300 steps is enough" has no evidence. The table row "384 px (short side resized, centre cropped)" is incomplete: the long side is cropped only when it is over 1.6 times the short side (`nst.py:63–65`), and the painting goes through the same resize and crop.
- **Why it matters:** the assignment asks to "document the selected settings, including image resolution, initialization procedure and optimization steps, and briefly illustrate how your parameter choices affected the results" (Part 2.3c). The values are documented, but not why they were chosen.
- **Exact fix:** after the table (`:589`), add: "Only the style weight was varied. Only the ratio of style weight to content weight matters, so fixing the content weight at 1 and sweeping the style weight covers the content–style trade-off. Resolution (384 px), step count (300), initialisation (the content photo) and Adam's learning rate (0.02) were fixed, not tuned: <team's reason, e.g. about 25 s per image on our laptop, `optimizer_comparison.json` → `verdict.adam.mean_seconds_per_image`>." Resolution row: "384 px on the short side; the long side is centre-cropped to at most 614 px (1.6 × 384); the painting is resized the same way".
- **Status:** checked (the reasons: not checked, needs the team)
- **Stage 1 claim IDs:** R40 (note)

### P2-16 The freeze-record story is incomplete: four records, not three; only 14 files covered; no commit; `--verify` fails today

- **Severity:** should fix
- **Fix type:** mechanical (plus team confirmation of the "external code review")
- **Location:** `src/build_report.py:764–800` (REPORT.md:390–399); `src/freeze_evidence.py:26–41, 62–66, 80–82`; `README.md:50`; `EXPLAINER.md:227–228, 361–372`
- **Evidence** (`part2_freeze_diff.py`):
  - There are four distinct records. `FREEZE.json` is a byte-identical copy of `FREEZE_before_eval.json`. `FREEZE_after_analysis.json` (00:51 UTC) is not mentioned in the report, and it holds an intermediate `metrics_style.py` (`e1ea5466`).
  - Every record has `git_commit: null`, and the timestamps are written by the script itself.
  - The records hash 14 files. Not covered: the 20 paintings, `src/models.py` (the classifier's architecture, which `StyleScorer` builds), `student/engine.py`, `tune_style.py`, `tune_enhance.py`, `validate_screening.py`, `compare_optimizers.py`, `build_dev_content.py`, `preference_study.py`, `human_candidate_picks.json`, `screening_validation.json`, `optimizer_comparison.json`, `style_classifier.json` and `tests/run_tests.py`.
  - Today vs `FREEZE.json`: `ood.json`, `run_eval20.py` and `metrics_style.py` differ, so `--verify` exits 1.
  - Running `freeze_evidence` without `--verify` overwrites `FREEZE.json` (`:80–82`).
  - No log is saved for "attempt 1 … crashed in its own summary code". The old `run_eval20.py` and `metrics_style.py` are not in the repo (one commit only).
- **Why it matters:** the report presents the records as proof of the freeze ("the differences between them are the point"), so they must be described exactly.
- **Exact fix:**
  - `:772`: "Three freeze records exist" becomes "Four freeze records exist (`FREEZE.json` is a copy of the second)".
  - Add a bullet for `FREEZE_after_analysis.json`: "after the first analysis; it records an intermediate version of `src/metrics_style.py` that was changed again in the review fixes".
  - Add after the list: "The records hash 14 files; they do not cover the gallery paintings, `src/models.py` or the tuning scripts, and they carry no git commit, so they show the state of those 14 files at each moment, not what happened before."
  - `:779–780`: "after an external code review" stays only if the team confirms who reviewed.
  - `README.md:50`: "timestamps + digests of 14 files".
  - Stage 3 (plan): our own hash list adds the paintings, `src/models.py` and the eight `.pt` LFS oids.
- **Status:** checked
- **Stage 1 claim IDs:** M12, M19, E13, E24, E25, E27, E29, S6, S7, S9, S10, S11, S12, S13, S15, S16 (neutral parts)

### P2-17 "Normalising by C·H·W keeps the magnitude comparable across layers" is unsupported, and the loss adds a second per-layer scale

- **Severity:** should fix
- **Fix type:** limitation (the loss is frozen)
- **Location:** `src/build_report.py:486–489` (REPORT.md:222); `src/nst.py:76–81, 249–251`
- **Evidence:** `part2_optimizer_and_dev.py` (algebra). The Gram matrix is divided by C·H·W, then `F.mse_loss` averages over the C×C entries, which divides by C² again. Compared with Gatys' per-layer loss, each layer is scaled by 4/C². conv4_1 and conv5_1 (512 channels) therefore count 64 times less than conv1_1 (64 channels) at equal layer weight. No per-layer loss values were ever saved, so "comparable magnitude" was not measured.
- **Why it matters:** examiners like to ask about the Gram normalisation (course Ch5 §9). The per-layer weights are also the main search axis of the enhancement, so their real effect matters.
- **Exact fix:** `:486–489`, replace "Normalising by `C·H·W` keeps the magnitude comparable across layers of very different sizes, so one style weight works for all of them." with "The Gram matrix is divided by `C·H·W`, and the mean squared error then averages over its C×C entries. Compared with Gatys' formula, each layer's term is therefore scaled by 4/C², so at equal layer weights the 512-channel layers count 64 times less than `conv1_1`. We did not measure the per-layer loss sizes; this is part of the frozen method."
- **Status:** checked (algebra); per-layer magnitudes: not checked, needs torch and the development photos
- **Stage 1 claim IDs:** R7

### P2-18 Stale docstrings and comments in the Part 2 code

- **Severity:** should fix
- **Fix type:** mechanical
- **Location and evidence:**
  - `src/enhance.py:1–24`: describes the first design (screening, λ, relative content distance).
  - `src/enhance.py:73–74`: "doubles agreement with a human pick of the best candidate (4/6 …)". The 4/6 is agreement on the multiplier, not the candidate (0/6), and the picks were made during implementation.
  - `src/enhance.py:79`: "agreed … on only a third of the pairs". JSON mean top-1 agreement is 0.524.
  - `src/enhance.py:51–54`: "narrower multipliers … hard to tell apart". No run with 0.5/2 exists.
  - `src/style_classifier.py:19–25` and `:27–28`, `:280`: see P2-06 and P2-07.
  - `src/metrics_style.py:1–8`: "every metric here is deliberately disjoint from the objective", but `ssim` is in the objective. `:78`: "scikit-image is not allowed" (Stage 1: it is in the course environment).
  - `src/run_eval20.py:44–45`: "Eight different paintings"; there are 11.
  - `src/nst.py:154–156`: "stalls" (P2-11).
  - `src/tune_enhance.py:1–23`: λ and screening; `:22–23` tells the user to pass `--lambda-content` to `tune_style freeze`, a flag that does not exist (`tune_style.py:189–198`).
  - `src/compare_optimizers.py:7–10`: "stalls".
  - `src/preference_study.py:10, 128, 181`: "coin flip".
- **Why it matters:** the defense may have us open a main file. A docstring that contradicts the code looks like we never read it.
- **Exact fix:**
  - The five FREEZE-listed files (`nst.py`, `enhance.py`, `style_classifier.py`, `run_eval20.py`, `metrics_style.py`): do not edit them. Add a "Known stale comments" table to the Part 2 section of `CODE_GUIDE.md` with each line above and the correct statement. (Alternative, only if May approves: comment-only edits, checked by an AST-equality script and recorded in our own hash list and `CHANGES.md`.)
  - The non-frozen files (`tune_enhance.py`, `compare_optimizers.py`, `preference_study.py`): fix the text directly, and add a header line to `tune_enhance.py`: "This script belongs to the first design (λ, screening). The final objective's μ was not chosen here."
- **Status:** checked
- **Stage 1 claim IDs:** M9, §4 "Stale docstrings" items, R69 (caveat)

### P2-19 The Part 2 pipeline cannot be reproduced as documented

- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/tune_enhance.py:199`; `run_all.sh:69–79`; `README.md:85–95`; `notebooks/README.md` (run order)
- **Evidence:**
  - `tune_enhance.py:199` calls `EnhancementPolicy(screen_steps=screen_steps)`, but `EnhancementPolicy` has no such field (`enhance.py:85–89`). So `tune_enhance render` raises `TypeError` before painting, and `run_all.sh part2` stops there (line 78).
  - `validate_screening` and `tune_enhance select` are in the README but not in `run_all.sh`.
  - `tune_style freeze` is run by hand and fixes μ before the classifier exists (`run_all.sh:59–74`).
  - `tune_enhance select` and `run_all.sh:82` (`freeze_evidence` without `--verify`) overwrite FREEZE-tracked files.
- **Why it matters:** the assignment asks for code that includes the experiments, and the plan requires one consistent run order across `run_all.sh`, the README and `notebooks/README.md`.
- **Exact fix:**
  - `tune_enhance.py:199`: `policy = EnhancementPolicy()`. The candidates are the same; `screen_steps` is already passed separately.
  - `run_all.sh:76–79`: rename the step to "first design: λ and screening (historical; overwrites a frozen file)". Add `validate_screening` and `tune_enhance select` to it, and add a line that μ = 16 is set by hand in `tune_style freeze`.
  - Write the same order in `README.md:85–95` and `notebooks/README.md`.
  - Add `tune_enhance`, `tune_style` and plain `freeze_evidence` to the plan's "never rerun" list.
- **Status:** checked (by reading; the crash cannot be run here without torch)
- **Stage 1 claim IDs:** M7, M16, M18, §4 "run_all.sh order"

### P2-20 The main text has no side-by-side example images, only the appendix

- **Severity:** should fix
- **Fix type:** team only (after the blind rating)
- **Location:** `src/build_report.py`, §2.6–§2.9 (REPORT.md:388–509)
- **Evidence:** the only image figures in §2.6–§2.9 are metric charts (`part2_eval20_metrics.png`, `part2_candidate_choices.png`). Side-by-side outputs appear only in the appendix, with captions written by rules (see the sealed file). The assignment says "Use side-by-side images to show where your method improves on the baseline and where it falls short. Discuss content preservation, style similarity, artifacts, and trade-offs" (Part 2.5c).
- **Why it matters:** the examiner reads the discussion, not 20 appendix strips. Examples chosen and described by us are also the best defense material (the plan's "one win, one loss, one trade-off").
- **Exact fix:** after the blind rating, the team picks three pairs and adds them to §2.9 with `doc.figure("eval20/pair_XX.jpg", "<our caption>")`, each caption written from what we see.
- **Status:** not checked (needs: the blind rating first)
- **Stage 1 claim IDs:** none (assignment requirement)

### P2-21 Errors in §2.6's description of the metrics protocol

- **Severity:** should fix
- **Fix type:** mechanical (team confirms "in advance")
- **Location:** `src/build_report.py:811–822` and `:852–856` (REPORT.md:407, 412, 427)
- **Evidence:**
  - "seven metrics and seven significance tests": seven metrics are computed, but only six have a sign test (`eval20_results.json` → `summary.tv_ratio.sign_test` is null).
  - "The last four rows are the search's own objective terms and the cost": those rows are `tv_ratio`, `content_loss`, `style_loss` and the target probability. `tv_ratio` is an artefact metric, not an objective term, and there is no cost row (`seconds` is excluded at `:829`).
  - "Two were nominated in advance as primary": nothing dated or in code marks a metric as primary before the run.
- **Why it matters:** small, checkable errors in the section that argues the evaluation is rigorous.
- **Exact fix:**
  - `:819–820`: "seven metrics and seven significance tests" becomes "seven metrics and six significance tests".
  - `:854–855`: "The last four rows are the search's own objective terms and the cost" becomes "The last four rows are the artefact ratio and the search's own terms (the two losses and the classifier probability)".
  - `:814`: "nominated in advance" stays only if the team confirms when; otherwise "Two are treated as primary".
- **Status:** checked
- **Stage 1 claim IDs:** S28, S29, S41 (neutral)

### P2-22 Where the 20 photos came from, and consent from the people in them

- **Severity:** should fix
- **Fix type:** team only
- **Location:** `eval/content20_manifest.json` (WhatsApp file names); the Visual appendix; `run_eval20.py:58–68` (people, a selfie, a person holding a cat)
- **Evidence:** all 20 are WhatsApp images from one evening. Several show people, and the PDF will show them in the appendix.
- **Why it matters:** the plan requires the team to confirm the source and that everyone shown agrees to appear. It is also a likely defense question ("whose photos are these?").
- **Exact fix:** Lydia confirms the source. Each person shown agrees, or that photo's appendix strip is cropped or blurred (the evaluation itself does not change). Add one sentence to §2.6: "The 20 photos are our own (taken by <who>), used with the consent of everyone shown."
- **Status:** not checked (needs: the team)
- **Stage 1 claim IDs:** none (plan requirement)

---

## Nice to have

### P2-23 "A unit test asserts both" (frozen weights and eval mode): no test checks eval mode

- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:504–506` (REPORT.md:225); `tests/run_tests.py:316–326`
- **Evidence:** the test checks `requires_grad` and the pixel gradient only. `grep -n training tests/run_tests.py` finds only Analyzer tests.
- **Why it matters:** a small false claim about tests.
- **Exact fix:** in `tests/run_tests.py`, after line 322, add `assert not vgg.features.training, "VGG must be in eval mode"`. Tests are not frozen; the test runs on CPU with downloaded VGG weights.
- **Status:** checked (by reading)
- **Stage 1 claim IDs:** R11

### P2-24 Other sentences with no saved evidence

- **Severity:** nice to have
- **Fix type:** mechanical
- **Location and fix** (all in `src/build_report.py`):
  - `:508` "which gives slightly smoother results": make it "which Gatys et al. report gives slightly more pleasing results" (no max-pool run exists). (R14)
  - `:640` "found by a unit test after the policy was frozen": make it "noticed after the policy was frozen and recorded in `tests/run_tests.py`", or delete "found by a unit test". (R57)
  - `:679–681` "a larger style weight converges more slowly": make it "a likely reason is that …"; no per-step curves were saved. (R65)
  - `:687` "which costs about the same": delete; `screening_validation.json` has no timings. (R67)
  - `:734–736` "SSIM is comparable across images: a photograph full of fine detail loses structural similarity faster": make it "we expected SSIM to be comparable across images …" (R77)
  - `:971–972` the border colour numbers (152, 81, 62) and (117, 145, 129): compute them with a small script on the inputs machine (PIL), or delete them. (R86)
  - `:979–980` "which costs nothing and removes the frame …": make it "which should remove the frame … (not tried)". (R90)
  - Code comment `enhance.py:51–54`: record it in `CODE_GUIDE.md` (P2-18).
- **Evidence:** no script or JSON in the repo produces these; Stage 1 checked each.
- **Why it matters:** each one is a question we could not answer with evidence.
- **Status:** checked (R86 numbers: not checked, needs PIL to read the painting)
- **Stage 1 claim IDs:** R14, R57, R65, R67, R77, R86, R90

### P2-25 The screening tests ranked candidates with the first objective, not the final one

- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:697–702` (REPORT.md:357); `src/validate_screening.py:41–42`; `src/tune_enhance.py:249–252`
- **Evidence:** every screening comparison uses `log p − λ · relative content distance`. No screening run saved an SSIM, so the final objective's screening validity cannot be recomputed.
- **Why it matters:** "no cheap screening works" is shown for the first objective only. An examiner may ask whether it holds for the final one.
- **Exact fix:** after "None of the three cheap schemes picks the full run's winner reliably" (`:698`), add "(measured with the first objective; we did not repeat it for the final SSIM objective)".
- **Status:** checked
- **Stage 1 claim IDs:** R69 (caveat), S89 (neutral part)

---

## Cheap wins (no training, little time)

1. **Show that the classifier's signal works on stylised images** (§2.4, after `:614`). On the 6 development pairs, p(target painting) rises from ×0.25 to ×1 to ×4 in **18 of 18** (pair, profile) series (`part2_classifier_numbers.py`). Add: "On the development pairs, the classifier's probability of the target painting rose with the style weight in every one of the 18 (pair, profile) series, so it does respond to how much style was applied, not only to real paintings." This answers the obvious question "why trust a classifier trained on real paintings to score stylised photos?"
2. **One "shared vs automatic" table in §2.4**, built from `style_policy.json`. Shared for every image: everything in `baseline` plus μ, the 3 multipliers and the 3 profiles. Chosen automatically per image: which of the 9 candidates, by the highest J. Chosen by us per image, before the run: which painting goes with which photo. The Part 4 outline asks for exactly this, and today it is spread over §2.3, §2.4 and §2.6.
3. **One sentence on one-off compute.** Development runs saved with timings: 13.1 minutes for the style-weight grid and 13.3 minutes for the optimiser comparison; classifier training 3.8 minutes (`style_baseline_grid.json`, `optimizer_comparison.json`, `style_classifier.json`). The candidate-tuning runs saved no timings. The assignment asks to "report any extra computation".

## For the question bank (hard defense questions)

1. **"Where does μ = 16 come from, and what happens at other values?"** See P2-02: `src/enhance.py:85`, `src/tune_style.py:198`, `run_all.sh:69–74`, and `review/checks/mu_recompute.py` output. The honest answer is that it was set by hand and is weakly supported, plus the team's own account.
2. **"Your classifier was trained on crops of real paintings and photos. Why should its probability mean anything for a stylised photo, and how honest is 99.66%?"** See `src/style_classifier.py:123–162` (crop plan), `:315–333` (5-view scoring), `tile_leak_sim.py` (85.5% overlap), and cheap win 1 (18/18 on development).
3. **"Why Adam and not L-BFGS? Is it the optimiser or your set-up?"** See `src/nst.py:229–236` (`max_iter=1`, learning rate 1) and `:262–265` (clamp outside the optimiser), plus the content losses in `reports/optimizer_comparison.json` → `runs` (P2-11).
4. **"Walk me through the style loss. What do dividing by C·H·W and then taking an MSE do to each layer's weight?"** See `src/nst.py:73–81` and `:246–252`, the 4/C² factor in `part2_optimizer_and_dev.py` (P2-17), and course Ch5 §9.
5. **"Prove the 20 photos were held out. When did you get them, and what did they influence?"** See P2-04: `part2_heldout_reads.py`, `build_dev_content.py:26`, `nst.py:52–55`, `run_eval20.py:44–47`, the FREEZE timestamps, and the team's timeline.
