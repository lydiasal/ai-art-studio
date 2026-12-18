# Part 2 claims: Generative Engine (method, development set, tuning, classifier, freeze)

Checked on 15 December 2026 against the `review` branch (draft commit `648b92c`). Read-only: files, grep, and `python3` without torch or numpy.

**Blinding.** This file says nothing about the results on the 20 final photographs. Those claims (all of §2.6, §2.7, §2.9, the Visual appendix, and the result sentences elsewhere) are in `review/claims/part2-eval20-SEALED.md`. Do not open that file until you have done the blind rating (`review/blind-rating.md`).

**Status words.** supported · contradicted · no saved evidence · human claim, team must confirm · can't check here.

**Two check scripts** were written for this review (they are not in the repo; copy them into `review/` if you want to keep them):

- `review/checks/tile_leak_sim.py`: rebuilds the classifier's painting-crop plan and measures train/validation overlap.
- `review/checks/mu_recompute.py`: recomputes the final objective on the six development pairs from `reports/enhance_tuning.json`.

Run each as `python3 <script> "<repo root>"`.

---

## 1. `reports/REPORT.md` §2.1–§2.5 and §2.8

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| R1 | "Gatys, Ecker and Bethge's method, written from scratch" | REPORT.md:218 | `src/nst.py` builds the losses and the loop itself (lines 73–81, 241–259). No style-transfer library is imported. | supported |
| R2 | A `forward_hook` on each named convolution collects its output in one forward pass | REPORT.md:220 | nst.py:110–114 (register hooks), 123–130 (one pass fills `_captured`). Note: the hook sits on the Conv2d module, but torchvision's next ReLU is in-place, so the stored tensor ends up post-ReLU, except for the deepest hooked layer. | supported |
| R3 | "rather than slicing the network into pieces" | REPORT.md:220 | Activations come from hooks (nst.py:120). The network is still cut after the deepest needed layer (nst.py:103–104), but only to save compute. | supported |
| R4 | "the hooks are removable, so the same instance serves different layer configurations" | REPORT.md:220 | `close()` removes the hooks (nst.py:132–135). In practice one instance serves several configurations because all 8 candidate layers are hooked at once (nst.py:189, 195), not because hooks get removed. | supported |
| R5 | Content loss is the MSE of activations at `conv4_2` | REPORT.md:221 | nst.py:244, `style_policy.json` → `baseline.content_layer = "conv4_2"` | supported |
| R6 | Gram `G = F Fᵀ / (C·H·W)`, compared by MSE with the painting's | REPORT.md:222 | nst.py:79–81 (Gram), 249–251 (MSE) | supported |
| R7 | "Normalising by C·H·W keeps the magnitude comparable across layers … so one style weight works for all of them" | REPORT.md:222 | No per-layer loss magnitudes are saved anywhere. Also, `F.mse_loss` divides by C² again (nst.py:249). So compared with the lecture formula, each layer is scaled by 4/C², which makes a 512-channel layer count 64× less than a 64-channel layer. | no saved evidence |
| R8 | A Gram entry is the average co-activation over positions; it discards *where* and keeps *what co-occurs* (moment matching) | REPORT.md:224 | Matches the course: Ch5 §9 notes ("measures which features co-activate, not where"; the shuffle example). | supported |
| R9 | "early layers respond mostly to colour and fine strokes while deep layers respond to larger forms" | REPORT.md:224 | Course Ch5 §9: "Matching higher layers reproduces larger, more complex local structures"; the tutorial says "style from early layers (colours, textures)". The rest of this sentence, which points to §2.9, is in the sealed file. | supported |
| R10 | Only the pixels are optimised; every VGG parameter has `requires_grad=False`; the network is in `eval` mode | REPORT.md:225 | nst.py:104 (`.eval()`), 105–106, 227 (`canvas.requires_grad_(True)`), 233–234 (optimizer gets only `[canvas]`) | supported |
| R11 | "a unit test asserts both" (frozen weights and eval mode) | REPORT.md:225 | tests/run_tests.py:317–326 checks only `requires_grad`. No test checks the VGG's `.training` flag (`grep -n "training" tests/run_tests.py` finds only Analyzer tests, lines 605–607). | contradicted |
| R12 | "another asserts that gradient reaches the input pixels" | REPORT.md:225 | tests/run_tests.py:323–325 | supported |
| R13 | Max-pooling is replaced by average pooling, "as Gatys suggests" | REPORT.md:226 | nst.py:98–102; `style_policy.json` → `avg_pool: true`; course Ch5 §9 "Average pooling instead of max pooling" | supported |
| R14 | Average pooling "gives slightly smoother results" | REPORT.md:226 | No max-pooling comparison was run in the repo. The statement comes from the paper. | no saved evidence |
| R15 | "L-BFGS is the usual choice … and it was the first one tried" | REPORT.md:231 | No history: the repo has one commit (`git log` → `648b92c`), and nothing records the order of attempts. | no saved evidence |
| R16 | As the style weight increased, L-BFGS's achieved style loss "sometimes increased too" | REPORT.md:231 | `optimizer_comparison.json` → `verdict.lbfgs.violations` lists 4 increases (beach 1e4→1e6 and 1e6→1e8; vineyard 1e6→1e8; church 1e6→1e8) | supported |
| R17 | Images at the largest weight "looked **less** stylised" | REPORT.md:231 | Says someone looked. In numbers, L-BFGS style loss is higher at 1e8 than at 1e6 on all 3 pairs. | human claim, team must confirm |
| R18 | "A larger weight cannot make the objective's own style term worse, so this had to be the optimiser" | REPORT.md:231 | This holds for a perfect minimiser. It is a reasoning step, not a measurement. | supported |
| R19 | Gradient scales with the weight, so the strong-Wolfe line search "overshoots or refuses to move, and the run stalls near its initialisation" | REPORT.md:233 | The run starts from the content photo (content loss 0). At 1e8, L-BFGS ends with content loss 0.278 / 0.286 / 0.449 (`optimizer_comparison.json` → `runs`), as far from the start as Adam (0.318 / 0.205 / 0.379) or further. The runs moved a long way, so they did not stall near the start. Line-search behaviour itself was never logged. | contradicted |
| R20 | Compared "on the same pairs, step count and resolution" | REPORT.md:233 | `optimizer_comparison.json` → `setup`: 3 pairs, 300 steps, 384 px, both optimisers | supported |
| R21 | The 18-row optimiser table (losses and seconds) | REPORT.md:235–254 | Every value matches `optimizer_comparison.json` → `runs[]` (checked row by row) | supported |
| R22 | "lbfgs … monotonic: **no** (4 violations), 64 s per image" | REPORT.md:256 | `verdict.lbfgs`: `monotonic_in_style_weight false`, 4 violations, `mean_seconds_per_image 63.92` | supported |
| R23 | "adam … **yes** (0 violations), 25 s per image" | REPORT.md:257 | `verdict.adam`: true, 0 violations, 24.97 s | supported |
| R24 | "at the largest weight L-BFGS stalls close to its initialisation, so the image ends up less stylised" | REPORT.md:259 (same text in `optimizer_comparison.json` → `conclusion`, nst.py:154–156) | See R19: the content losses show the run moved far from the start | contradicted |
| R25 | "L-BFGS is also slower per image here" | REPORT.md:259 | 63.9 s vs 25.0 s (`verdict.*.mean_seconds_per_image`) | supported |
| R26 | Figure: "L-BFGS loses stylisation at the largest style weight instead of gaining it" | REPORT.md:262, 264 | The style loss rises from 1e6 to 1e8 on all 3 L-BFGS pairs (`runs`). Figure file `reports/figures/optimizer_comparison.jpg` exists. | supported |
| R27 | "The development set is **14 Places365 validation photographs**" | REPORT.md:269 | The code asks for 14 categories (`src/build_dev_content.py:28–43`), but `data/dev_content/` is not in the repo | can't check here |
| R28 | It covers "the same subject families as the final evaluation photos" | REPORT.md:269 | The 14 categories are places only (build_dev_content.py:28–43). The comments in `src/run_eval20.py:48–68` show the final set also has people, a selfie, parrots, a dog, a person with a cat and a statue, and none of those families is in the development set. | contradicted |
| R29 | "… crossed with six paintings" | REPORT.md:269 | All tuning uses only 6 fixed (photo, painting) pairs (tune_style.py:36–43, tune_enhance.py:47–54, compare_optimizers.py:36–40). The other 8 development photos are never used by any script (`grep -rn "dev_waterfall\|dev_field\|…" src` finds nothing). | contradicted |
| R30 | "Its provenance is recorded in `data/dev_content/PROVENANCE.json`" | REPORT.md:269 | Written by build_dev_content.py:86–94; file not in repo | can't check here |
| R31 | "no parameter in this project was chosen by looking at them [the 20 photos]" | REPORT.md:269 | This is about what people did. Note: the painting assigned to each photo was chosen by subject ("each subject family is paired with paintings of a related subject", run_eval20.py:44–47), so someone looked at the photos to pair them. | human claim, team must confirm |
| R32 | "Places365 validation images are distributed at 256 px, so rendering them at 384 px upsamples them" | REPORT.md:271 | build_dev_content.py:47 (`small=True`, the 256-px version), PROVENANCE text at line 87 | supported |
| R33 | "the personal photographs are several thousand pixels wide" | REPORT.md:271 | `eval/content20_manifest.json`: widths are 632–1536 px, and the longest side is at most 2048 px. 15 of the 20 are 945×2048 WhatsApp images. | contradicted |
| R34 | "The style weight was nevertheless stable across six very different pairs and across both optimisers" | REPORT.md:271 | The style-weight grid is Adam-only (`style_baseline_grid.json`: 30 runs, all `adam`). The optimiser comparison has only 3 pairs and shows L-BFGS is not monotonic. Nothing records stability across optimisers. | no saved evidence |
| R35 | Style weight swept over 1e4 … 1e8 "on 6 fixed pairs" | REPORT.md:273 | `style_baseline_grid.json` → `style_weights`, `dev_pairs` (6), 30 runs at 300 steps, 384 px | supported |
| R36 | "the results judged by eye" | REPORT.md:273 | Says a person judged | human claim, team must confirm |
| R37 | Figure: as the weight rises, "similarity to the photo falls and similarity to the painting rises" | REPORT.md:276–278 | Means over the 6 pairs, from `style_baseline_grid.json`: CLIP content 0.819 → 0.769 → 0.704 → 0.667 → 0.629, CLIP style 0.649 → 0.669 → 0.703 → 0.742 → 0.752 | supported |
| R38 | "below about 10⁵ … a recoloured photograph; around 10⁶ … palette and brush texture appear while the subject stays completely legible; by 10⁸ texture overwhelms" | REPORT.md:280 | A visual judgement | human claim, team must confirm |
| R39 | "The comparison strips for every pair are in `reports/figures/style_grid/`" | REPORT.md:280 | 6 `strip_*.jpg` plus 30 renders are in that folder | supported |
| R40 | Settings table: 384 px (short side, centre crop), 300 steps, Adam with the default learning rate, content initialisation, conv4_2, five style layers, content weight 1, style weight 1e6, average pooling, seed 1337 | REPORT.md:282–293 | `student/checkpoints/style_policy.json` → `baseline`; the default lr is 0.02 (nst.py:158, 234). Note: the long side is only cropped when it is over 1.6× the short side (nst.py:63–65). | supported |
| R41 | "the single shared baseline: … identical for every content photo and every painting" | REPORT.md:295 | One `baseline` in `StylePolicy` (enhance.py:131); `run_eval20.py:161` always uses it | supported |
| R42 | Task: "21-way: which of the 20 gallery paintings is this patch from, or is it a photograph" | REPORT.md:300 | `style_classifier.json` → `task`, `classes` (21 entries, the last is `__photograph__`) | supported |
| R43 | "Random crops of the 20 paintings, plus photograph crops as a 21st class" | REPORT.md:302 | style_classifier.py:123–162 | supported |
| R44 | Photograph class: "Oxford-IIIT Pet training images + Part-2 development photos" | REPORT.md:302 | The code takes Pet training images plus **Places365 validation scenes** and explicitly **excludes** the development photos (style_classifier.py:81–89, 108–111, 116–117). The report copies a hard-coded string (style_classifier.py:280) that the function itself contradicts. Which data really went in can't be seen without `data/`. | contradicted |
| R45 | "the 20 evaluation photos are excluded by assertion" | REPORT.md:302 | style_classifier.py:115–119; tests/run_tests.py:512–520. The check compares file paths only. | supported |
| R46 | Each painting is cut into a 4×4 grid and "three tiles per painting are reserved for validation" | REPORT.md:304 | style_classifier.py:58–59, 132–134 | supported |
| R47 | "A crop belongs to the split of the tile its centre falls in" | REPORT.md:304 | style_classifier.py:141–144 | supported |
| R48 | "… so no validation crop region was ever trained on" | REPORT.md:304 | A crop is 18–45% of the painting's side (line 136), while a tile is 25%. So a training crop centred in a neighbouring tile covers part of a validation tile. `tile_leak_sim.py` (same scheme, Python `random` instead of the numpy seed): **59.1% of training crops overlap a validation tile; 85.5% of validation-tile area lies inside at least one training crop.** | contradicted |
| R49 | "99.66% accuracy (best of 6 epochs, at epoch 6), with 100.00% recall on the photograph class" | REPORT.md:306 | `style_classifier.json` → `best`: `val_acc 0.99657`, `epoch 6`, `val_photo_recall 1.0` | supported |
| R50 | "This task is easy" | REPORT.md:306 | `history`: train accuracy is 1.0 from epoch 3; validation accuracy is ≥ 0.99 from epoch 1 | supported |
| R51 | "the classifier reliably distinguishes these particular paintings from photographs" | REPORT.md:306 | Validation numbers as in R49, but measured on a split that overlaps training (R48), so they are optimistic | supported |
| R52 | It "paints a fixed set of nine candidates and scores each with J = log p(target painting \| output) + μ · SSIM(output, content photo)" | REPORT.md:308–310 | enhance.py:91–117 (candidates), 240–247 (score) | supported |
| R53 | "The candidate with the highest J is returned" | REPORT.md:312 | enhance.py:261–264; tests/run_tests.py:672–674 | supported |
| R54 | Table: multipliers ×0.25/×1/×4, profiles uniform/fine/coarse, 9 candidates, μ = 16.0, screening none | REPORT.md:314–320 | `style_policy.json` → `enhancement` | supported |
| R55 | The per-layer profile table | REPORT.md:322–326 | enhance.py:46–50; `style_policy.json` → `enhancement.layer_profiles` | supported |
| R56 | "uniform = 5, fine = 5.25, coarse = 5.25 … raises the total style strength by 5%" | REPORT.md:328 | Sums of enhance.py:47–49 | supported |
| R57 | The confound was "found by a unit test after the policy was frozen" | REPORT.md:328 | Nothing dates the test, and `tests/` is not in any FREEZE record. The test (tests/run_tests.py:642–644) only asserts a spread below 10%; the confound is written down in a comment. | no saved evidence |
| R58 | "small beside the 16-fold span of the multipliers" | REPORT.md:328 | 4 / 0.25 = 16 | supported |
| R59 | "left in place rather than breaking the freeze" | REPORT.md:328 | The `style_policy.json` digest `dd1252d7…` is the same in all four FREEZE records and in the file now | supported |
| R60 | The first design "was measured on the development set before the evaluation photographs were touched" | REPORT.md:333 | `enhance_tuning.json` has no timestamp. Its digest first appears in `FREEZE_before_eval_attempt1.json` (2026-12-08 21:45 UTC). The photos' WhatsApp names say 2026-12-08 19:49 (`eval/content20_manifest.json` → `original_name`). Nothing shows the order. | no saved evidence |
| R61 | The first design painted each candidate "for 100 of the 300 steps … and repainted only the winner" | REPORT.md:335 | `enhance_tuning.json` → `setup.screen_steps 100`, `full_steps 300`; tune_enhance.py:16–20 | supported |
| R62 | "every candidate was painted at both budgets on all six development pairs" | REPORT.md:335 | `enhance_tuning.json` → `pairs` (6) × `candidates` (9), each with `screen_*` and `full_*` | supported |
| R63 | Screening table (λ, rank correlation, worst pair, same winner) | REPORT.md:337–345 | `enhance_tuning.json` → `screening_validity` (all 21 numbers match) | supported |
| R64 | "the short run picked a different winner about half the time" | REPORT.md:347 | Mean `top1_agreement` = 0.524 | supported |
| R65 | "a larger style weight converges more slowly" | REPORT.md:347 | No loss-per-step curves were saved for the candidates | no saved evidence |
| R66 | "a snapshot … systematically flatters the weaker candidates" | REPORT.md:347 | From `enhance_tuning.json`: whenever the screen winner and the full winner have different multipliers, the screen winner has the weaker one in 7 of 8 cases | supported |
| R67 | The smaller-resolution repair "costs about the same" | REPORT.md:349 | `screening_validation.json` saves no timings | no saved evidence |
| R68 | Second screening table (0.875/52%/83%; 0.820/21%/50%; 0.845/45%/83%) | REPORT.md:351–355 | `screening_validation.json` → `schemes.*.mean_spearman`, `mean_top1_agreement`, best `per_lambda` | supported |
| R69 | "None of the three cheap schemes picks the full run's winner reliably, so the screening stage was removed" | REPORT.md:357 | JSON as R68; enhance.py:76–83, 213–216. Caveat: every screening test ranked candidates with the *old* objective (λ and relative content distance, validate_screening.py:41–42), not the final SSIM objective. | supported |
| R70 | Painting every candidate "costs about nine times the baseline" | REPORT.md:357 | Nine full paints by design (enhance.py:88, 240–242). The measured factor is in the sealed file. | supported |
| R71 | The first objective was "log p(target) − λ · (content distance / that image's baseline content distance)" | REPORT.md:359 | tune_enhance.py:7, 132; validate_screening.py:41–42; enhance.py:13–16 | supported |
| R72 | Failure-2 table (Δ CLIP content, Δ CLIP style, candidates chosen, per λ) | REPORT.md:361–369 | `enhance_tuning.json` → `lambda_selection.*.delta_clip_*`, `picks` (all match). Note: these picks come from the 100-step screening scores (tune_enhance.py:132). | supported |
| R73 | "At every λ the search chose one style-weight multiplier for all six pairs" | REPORT.md:371 (also enhance.py:71–72) | `lambda_selection.*.picks`: at λ = 0.25 the multipliers are ×1 and ×4, at 0.5 they are ×0.25 and ×1, and at 1.0 they are ×0.25 and ×1. The report's own table (rows 0.25–1.0) shows two multipliers. | contradicted |
| R74 | "A human looking at the same nine candidates per pair picks three different multipliers" | REPORT.md:371 | `human_candidate_picks.json` → `disclosure`: the picks were made during implementation, "**not by an independent rater**". Three multipliers is true (×4, ×1, ×0.25), but it was not an independent human pick. | contradicted |
| R75 | "a cathedral facade needs a quarter of the baseline weight … a backlit beach needs four times it" | REPORT.md:371 | The picker's notes (`human_candidate_picks.json` → `notes`); a visual judgement | human claim, team must confirm |
| R76 | "Agreement between the automatic choice and that human choice was at chance level" | REPORT.md:371 | `lambda_selection.*.human_agreement`: 0–33% for the exact candidate (chance = 1/9). At the chosen λ = 2, multiplier agreement is 2/6 (chance = 1/3). | supported |
| R77 | "SSIM is comparable across images: a photograph full of fine detail loses structural similarity faster" | REPORT.md:373 | No measurement saved | no saved evidence |
| R78 | With `J = log p + μ·SSIM` "the search produces a genuine spread of per-image choices" | REPORT.md:373 | No script saves this. `mu_recompute.py` at μ = 16: 3 distinct candidates covering all 3 multipliers on the 6 development pairs. | supported |
| R79 | It "agrees with the human pick of the style-weight multiplier on 4 of 6 development pairs against a 1-in-3 chance rate" | REPORT.md:373 | `mu_recompute.py`: 4/6 at μ = 16, 18 and 20. Exact-candidate agreement is **0/6**. The "human" pick was made during implementation (R74). | supported |
| R80 | "μ was set to 16, the middle of the range 8–24 over which the selection is non-degenerate" | REPORT.md:373 | No μ sweep exists in any script or JSON. 16 is a hard-coded default (enhance.py:85, tune_style.py:198), and `run_all.sh` requires the frozen policy, μ included, to exist **before** it trains the classifier that μ is meant to balance (run_all.sh:69–74). `mu_recompute.py` finds all 3 multipliers chosen for μ = 6–20 and only 2 at 22–24, so "8–24" does not match the saved data. | no saved evidence |
| R81 | "SSIM is now part of the search objective, so it can no longer serve as evidence of quality" | REPORT.md:375 | enhance.py:218, 245–247 | supported |
| R82 | The primary content measure is "CLIP image-to-image similarity, computed with a completely different network" | REPORT.md:375 | metrics_style.py:158–174 (uses `src.curator.Clip`) | supported |
| R83 | Figure: "with a content penalty relative to each image's own baseline, the search chooses one style-weight multiplier for every image at every λ" | REPORT.md:378, 380 | As R73 | contradicted |
| R84 | Figure: "Within a pair, more painting-likeness costs structure; across pairs the whole cloud sits at a different absolute SSIM" | REPORT.md:383, 385 | From `enhance_tuning.json`: within each pair the correlation of log p(target) with SSIM is −0.77 to −0.90, and SSIM ranges differ by pair (vineyard 0.24–0.49, alley 0.63–0.70) | supported |
| R85 | "A Gram matrix is a global statistic … it has no notion of where in the picture something happened" | REPORT.md:473 | Course Ch5 §9 (the shuffle example) | supported |
| R86 | The Fishing painting's red border has mean colour "(152, 81, 62) against a picture centre of (117, 145, 129)" | REPORT.md:473 | No script or JSON computes this | no saved evidence |
| R87 | `seurat-grande-jatte.jpg` "has a border Seurat painted himself" | REPORT.md:473 | `materials/styles/manifest.json` → date "1884–86, border added 1888–89" | supported |
| R88 | "Those border pixels contribute to the style statistics exactly as the brushwork does" | REPORT.md:473 | `load_tensor` uses the whole painting with no border crop (nst.py:60–66, 294) | supported |
| R89 | "stylised outputs acquire red speckle along their own edges" | REPORT.md:473 | A visual observation (the development pick note for `dev_river` says the same). The appendix part of this sentence is in the sealed file. | human claim, team must confirm |
| R90 | The border-crop fix "costs nothing and removes the frame from the statistics without touching the brushwork" | REPORT.md:475 | Never tried | no saved evidence |

**Most important (worst first)**

1. **R74: the "human" pick was made during implementation, not by an independent rater.** `human_candidate_picks.json` says so itself. The report (§2.5) and EXPLAINER call it a human pick. These picks are the only "outside" target used to justify the objective and its weight. The team must either redo the picks themselves on the development sheets or change the wording.
2. **R80: no evidence of how μ = 16 was chosen.** No script sweeps μ. The value is a default, `run_all.sh` expects it frozen before the classifier exists, and the saved data does not match the "8–24" range.
3. **R48: the classifier's validation split leaks.** Training crops cover about 85% of the validation tiles, so "no validation crop region was ever trained on" is false and 99.66% is optimistic.
4. **R44: wrong training-data description.** The report says development photos were negatives. The code excludes them and uses Places365 instead.
5. **R73 / R83: "at every λ … one multiplier"** is false for three of the seven λ values, and the report's own table shows it.
6. **R19 / R24: "L-BFGS stalls near its initialisation"** is contradicted by its own content losses. The non-monotonic result itself is real (R16).
7. **R28 / R29 / R33: the development set is described wrongly.** It has 6 pairs, not 14 photos × 6 paintings; no people or animals, unlike the final set; and the final photos are not "several thousand pixels wide".
8. **R11:** no test checks that the VGG is in eval mode.
9. **No saved evidence:** R7, R14, R15, R34, R57, R60, R65, R67, R77, R86, R90.

---

## 2. `README.md` (Part 2 lines)

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| M1 | Part 2 is trained in `tune_style.py`, `style_classifier.py`, `tune_enhance.py` and runs in `ArtEngine.stylize`, `ArtEngine.generate` | README.md:11 | student/engine.py:357, 388 | supported |
| M2 | `nst.py`: "Gatys NST (forward hooks, Gram loss)" | README.md:40 | nst.py:73–135 | supported |
| M3 | `compare_optimizers.py`: "evidence that L-BFGS is not monotonic here" | README.md:41 | `optimizer_comparison.json` → `verdict` | supported |
| M4 | `tune_style.py`: "visual-inspection grid + freezing the baseline" | README.md:42 | tune_style.py:71–115, 149–171. `freeze` also writes the enhancement settings, μ included. | supported |
| M5 | `style_classifier.py`: "20 paintings vs photograph" | README.md:43 | style_classifier.py:123–126 | supported |
| M6 | `enhance.py`: "frozen enhancement procedure + style policy" | README.md:44 | enhance.py:58–157 | supported |
| M7 | `tune_enhance.py`: "dev-set choice of the objective's weight" | README.md:45 | It chooses **λ for the old relative objective** (`enhance_tuning.json` → `chosen_lambda 2.0`) and never computes μ. Its `render` mode now crashes: `EnhancementPolicy(screen_steps=…)` at tune_enhance.py:199, but `EnhancementPolicy` has no such field (enhance.py:85–89). | contradicted |
| M8 | `validate_screening.py`: "evidence that no cheap screening stage works" | README.md:46 | `screening_validation.json` | supported |
| M9 | `metrics_style.py`: "metrics that sit OUTSIDE the search objective" | README.md:47 | Its `ssim()` is used **inside** the objective (enhance.py:218, 245–247) | contradicted |
| M10 | `run_eval20.py`: "final evaluation on the 20 personal photos" | README.md:48 | run_eval20.py:107–289 | supported |
| M11 | `preference_study.py`: "blinded 2-rater preference study" | README.md:49 | preference_study.py:49 `RATERS = ("rater1", "rater2")` | supported |
| M12 | `freeze_evidence.py`: "timestamps + digests of everything the eval depends on" | README.md:50 | freeze_evidence.py:26–41 hashes 14 files. `tune_enhance.py`, `human_candidate_picks.json`, `screening_validation.json` and `tests/` are not hashed, and `git_commit` is `null` in every record. | contradicted |
| M13 | `build_dev_content.py` "builds the Part-2 development content set" | README.md:53 | build_dev_content.py:46–96 | supported |
| M14 | `content20_manifest.json`: "their sizes and SHA-1 digests" | README.md:61 | The file has `width`, `height`, `bytes`, `sha1` for 20 photos | supported |
| M15 | `tune_style freeze … # chosen by eye` | README.md:87–88 | Says a person chose | human claim, team must confirm |
| M16 | `tune_enhance render --style-weight 1e6 # all 9 candidates on dev` | README.md:90 | Crashes with `TypeError` at tune_enhance.py:199 before painting anything (see M7) | contradicted |
| M17 | `validate_screening # can screening be cheap? (no)` | README.md:91 | `screening_validation.json` | supported |
| M18 | `tune_enhance select # uses human_candidate_picks.json` | README.md:92 | tune_enhance.py:58, 123. It also rewrites `reports/enhance_tuning.json`, a file the FREEZE records hash. | supported |
| M19 | `freeze_evidence --verify # nothing changed meanwhile` | README.md:95 | It compares with `FREEZE.json` (freeze_evidence.py:92–110). Run today, it would report `run_eval20.py`, `metrics_style.py` and `ood.json` as CHANGED and exit 1 (see E28). | supported |
| M20 | The 20 photos "are read by exactly one script, `src/run_eval20.py`" | README.md:111–112 | `src/preference_study.py:76–78` and `src/calibrate_ood.py:47` also read `eval/content20/`. style_classifier.py:115 and the tests list it for exclusion checks. | contradicted |
| M21 | "All visual tuning of the style-transfer baseline and the choice of lambda happen on `data/dev_content/`" | README.md:112–114 | tune_style.py:36–43; tune_enhance.py:47–54. The final objective uses μ, not λ, and no script chooses μ (R80). | supported |
| M22 | "A test … asserts that no evaluation photo appears among the style classifier's training negatives, and that the development and evaluation sets share no files" | README.md:114–117 | tests/run_tests.py:512–520 (paths), 541 (digests) | supported |
| M23 | The perceptual metrics "are implemented directly rather than taken from `scikit-image` or `torchmetrics`" | README.md:136–139 | metrics_style.py:77–132 (SSIM, edge IoU and colour EMD written out; Canny comes from OpenCV) | supported |

**Most important (worst first)**

1. **M7 / M16:** `tune_enhance.py` does not choose "the objective's weight" (μ), and the documented `render` command crashes.
2. **M9:** `metrics_style.py` is not fully outside the objective, because its SSIM function *is* the objective's second term. This matters for the freeze (E28).
3. **M12:** the freeze records do not hash "everything", and they carry no git commit.
4. **M20:** two more scripts read the 20 photos.

---

## 3. `EXPLAINER.md` (Part 2 lines; result lines are in the sealed file)

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| E1 | Gatys from scratch, with a "baseline tuned by eye" | EXPLAINER.md:55–57 | Code as R1; "by eye" says a person judged | human claim, team must confirm |
| E2 | "20 public-domain paintings, shipped with the starter" | EXPLAINER.md:193 | 20 paintings with CC0 licences in `materials/styles/manifest.json`. Nothing in the repo shows they came with the starter kit. | no saved evidence |
| E3 | "14 Places365 photographs — the DEVELOPMENT set" | EXPLAINER.md:194 | As R27 | can't check here |
| E4 | `eval/content20/` is "FROZEN, touched once at the end" | EXPLAINER.md:195 | `calibrate_ood.py:47` (Part 1) also runs on them. There are two "before evaluation" FREEZE records because the evaluation ran twice. | contradicted |
| E5 | `nst.py`: VGGFeatures with hooks, `gram_matrix()`, losses, loop, `StyleConfig` | EXPLAINER.md:198–201 | nst.py:73–282 | supported |
| E6 | `compare_optimizers.py` "Found L-BFGS non-monotonic in the style weight" | EXPLAINER.md:203–204 | As R16 | supported |
| E7 | `tune_style.py` renders a sweep "so a HUMAN can look at it and choose" | EXPLAINER.md:206–208 | Says a person chose | human claim, team must confirm |
| E8 | `freeze` writes `style_policy.json`, "the app reads this" | EXPLAINER.md:209–210 | tune_style.py:149–171; engine.py:103 | supported |
| E9 | 4×4 tile split "so validation crops are from regions never trained on" | EXPLAINER.md:212–215 | As R48 | contradicted |
| E10 | `enhance.py`: 9 candidates = 3 multipliers × 3 profiles, `J = log p + μ·SSIM`, returns the best | EXPLAINER.md:218–221 | enhance.py:91–117, 245–264 | supported |
| E11 | "`src/tune_enhance.py` ── fixes μ on the DEV set, using criteria outside J" | EXPLAINER.md:223 | As M7: it fixes λ of the old objective, never μ | contradicted |
| E12 | `validate_screening.py` "tested whether candidates could be screened cheaply. No." | EXPLAINER.md:224–225 | `screening_validation.json` (`enhance_tuning.json` is written by `tune_enhance.py`, not this script) | supported |
| E13 | `freeze_evidence.py`: "SHA-256 + timestamp of everything, BEFORE the next step" | EXPLAINER.md:227–228 | As M12: 14 files, not everything; the timestamps are self-reported | contradicted |
| E14 | `run_eval20.py`: same resolution and steps; writes `eval20_results.json`, `eval20_pairs/`, figures | EXPLAINER.md:230–234 | run_eval20.py:161–193, 245–274 | supported |
| E15 | `preference_study.py` "builds the blinded human study" | EXPLAINER.md:236 | preference_study.py:52–146 | supported |
| E16 | NST tests: hooks fire, backbone gets no gradient but pixels do, losses fall, a zero style weight leaves the photo alone, repeat runs match, aspect ratio preserved | EXPLAINER.md:302 | tests/run_tests.py:304, 317, 351, 370, 386, 402 | supported |
| E17 | Model tests: "the candidate set being the documented nine, and the search returning the candidate with the best objective" | EXPLAINER.md:304 | tests/run_tests.py:620–680 | supported |
| E18 | `style_classifier.pt` is "the 21-way painting/photograph patch classifier" | EXPLAINER.md:324 | style_classifier.py:271–276. The file is a Git LFS pointer here: oid `d1a59729…`, 44,831,371 bytes. | supported |
| E19 | `style_policy.json`: 300 Adam steps, 384 px, style weight 1e6, conv4_2; 9 candidates, μ = 16 | EXPLAINER.md:325 | `style_policy.json` | supported |
| E20 | `style_classifier.json` has "task, training data, splits and validation performance" | EXPLAINER.md:355 | Its keys are `best, history, classes, minutes, task, negatives`. There is no split description (crop counts are only inside the `.pt`), and `negatives` is wrong (R44). | contradicted |
| E21 | `enhance_tuning.json`: "All 9 candidates × 6 dev pairs at both budgets. The basis for choosing μ …" | EXPLAINER.md:356 | The first part holds. The file contains a **λ** selection (`chosen_lambda: 2.0`); μ appears nowhere in it. μ can be recomputed from its numbers (R79), but nothing did that. | contradicted |
| E22 | `screening_validation.json`: "Three screening schemes … None adequate" | EXPLAINER.md:357 | `schemes` has 3 entries | supported |
| E23 | `human_candidate_picks.json`: "A human's pick of the best candidate per dev pair" | EXPLAINER.md:358 | The file's `disclosure`: made during implementation | contradicted |
| E24 | `FREEZE*.json`: "Four timestamped SHA-256 records" | EXPLAINER.md:361 | 5 files, of which `FREEZE.json` is a byte-identical copy of `FREEZE_before_eval.json` (`cmp`), so 4 distinct records | supported |
| E25 | `FREEZE_before_eval_attempt1.json`: the first run "painted all 20 photos, then crashed in its own summary code" | EXPLAINER.md:369 | No log or traceback is saved | no saved evidence |
| E26 | `FREEZE_before_eval.json`: "Only `run_eval20.py` differs from the record above" | EXPLAINER.md:370 | Digest diff: only `src/run_eval20.py` (`4db3f34e` → `6572a663`) | supported |
| E27 | `FREEZE_after_analysis.json`: "After the summary was fixed" | EXPLAINER.md:371 | It also records a third, undocumented version of `src/metrics_style.py` (`e1ea5466…`), different from both before (`a2d1ba77…`) and after-review (`65e99780…`). So more than the summary changed. | contradicted |
| E28 | `FREEZE_after_review_fixes.json`: "Three files differ — all reporting or Part-1 — and **every artefact Part 2 depends on is byte-identical**" | EXPLAINER.md:372 | Three files differ: true (`run_eval20.py`, `metrics_style.py`, `ood.json`). But `metrics_style.ssim()` is part of the enhancement objective (enhance.py:218, 245–247), so a Part-2 dependency **did** change. Rerunning the enhancement today (the app does) uses a different SSIM from the one frozen. | contradicted |
| E29 | "`python -m src.freeze_evidence --verify` re-checks the current state against `FREEZE.json`" | EXPLAINER.md:374 | freeze_evidence.py:92–110. Today it would exit 1 (E28). | supported |
| E30 | Figures: "All generated by `build_figures.py` from the JSON. None drawn by hand." | EXPLAINER.md:383–385 | `style_grid/`, `candidate_sheets/`, `eval20/` and `optimizer_comparison.jpg` are written by tune_style.py:93/107, tune_enhance.py:106, run_eval20.py:172–177 and compare_optimizers.py:125, not by `build_figures.py` | contradicted |
| E31 | `content20/`: "Read by exactly one script, `run_eval20.py`" | EXPLAINER.md:391 | As M20 | contradicted |
| E32 | Optimisation: start from a copy of the photo, content loss at conv4_2, style loss over 5 layers, backprop to the pixels, clamp, 300 times | EXPLAINER.md:442–453 | nst.py:226, 244–251, 255, 262–265; `style_policy.json` → `steps 300` | supported |
| E33 | `forward_hook` on each named conv; `requires_grad_(False)` on VGG; `canvas.requires_grad_(True)` | EXPLAINER.md:466–469 | nst.py:105–106, 110–114, 227 | supported |
| E34 | Style-weight table "what you see" (10⁴ … 10⁸, "architecture starts to warp" at 10⁷) | EXPLAINER.md:476–482 | A visual judgement | human claim, team must confirm |
| E35 | "The assignment requires this to be chosen **by looking**" | EXPLAINER.md:484 | Assignment Part 2.3 "Tune the baseline by eye" (`notes/project - AI Art Studio.md`) | supported |
| E36 | §4.5 method: nine variants (3 weights × 3 profiles), `J`, keep the best | EXPLAINER.md:489–499 | enhance.py as E10 | supported |
| E37 | §4.6: `generate(mode="enhanced")` loads the frozen policy, paints nine candidates, returns the winner | EXPLAINER.md:526–528 | engine.py:388–443 → enhance.py:202–288 | supported |
| E38 | Quick reference: hooks in `VGGFeatures.__init__`, `gram_matrix()`, `style_policy.json`, `Enhancer.enhance()`, `METRIC_BETTER` | EXPLAINER.md:539–543 | nst.py:110–114, 73; enhance.py:202; metrics_style.py:243 | supported |
| E39 | Gram `G = F·Fᵀ / (C·H·W)`, "position is thrown away", second moments | EXPLAINER.md:417–435 | nst.py:79–81; course Ch5 §9 | supported |

**Most important (worst first)**

1. **E23:** the "human" pick was made during implementation (same as R74).
2. **E28 (with E27):** a Part-2 dependency changed after the evaluation. The SSIM function is inside the frozen objective. An undocumented intermediate metrics version also exists.
3. **E11 / E21:** μ is not fixed by `tune_enhance.py` and is not in `enhance_tuning.json`.
4. **E9:** the tile split does leak.
5. **E13, E20, E30, E31, E4:** wrong descriptions of what the freeze covers, what a JSON contains, who wrote the figures and who reads the photos.
6. **No saved evidence:** E2, E25.

---

## 4. Also found in the code (not claims in the three documents, but things you can be asked about)

- **Stale docstrings.** `src/enhance.py:1–24` still describes the *old* design (a screening run and the relative content distance). The class docstring at enhance.py:60–84 and the code describe the new one. `src/style_classifier.py:27–28` says development photos are negatives; the function at lines 81–89 says the opposite. `src/tune_enhance.py:1–23` describes λ and screening.
- **`run_eval20.py:44–45`** says "Eight different paintings are used". The `ASSIGNMENT` dict has 11.
- **The preference-study text is stale.** The generated `INSTRUCTIONS.md` (preference_study.py:128) and the score protocol (line 181) still say "coin flip per item", but the build is balanced (lines 70–71).
- **`run_all.sh` order:** `tune_style freeze` is run by hand (the note at run_all.sh:59–68), and the script stops unless `style_policy.json`, with μ already in it, exists (lines 69–71). Only then does it train the classifier (line 74) and run `tune_enhance` (line 78). It never runs `validate_screening` or `tune_enhance select`.
- **Dead code:** `enhance.style_gram_distance` (enhance.py:172–180) is never called; `content_distance` is used only by the old-design scripts.
- **The L-BFGS set-up** is unusual: `max_iter=1` per step (nst.py:230), so one L-BFGS iteration per "step". Gatys-style code usually lets L-BFGS run many iterations per call. This is worth knowing if you are asked why L-BFGS did badly.
- **Freeze timing.** The photo file names say they arrived 2026-12-08 19:49 (local time). The first freeze record is 21:45 UTC the same day. The FREEZE files have no git commit and no outside timestamp, so they show the state at that moment, not what happened before it.
