# Part 2 second pass: verdicts on `review/problems/part2.md`

**Stage 2 ("Check"), 15 December 2026.** Second pass on the Part 2 list. Branch `review`, draft tag `draft`.

**Blinding.** This file says nothing about results on the 20 final photos. The verdicts on `part2-SEALED.md` are in `review/problems/part2-SEALED-second-pass.md`. Do not open that file until you have done the blind rating.

**How we checked.** Everything was read-only. We reran all seven cited scripts (`part2_freeze_diff`, `part2_heldout_reads`, `part2_eval_protocol_neutral`, `part2_classifier_numbers`, `part2_optimizer_and_dev`, `mu_recompute`, `tile_leak_sim`) and got the same output as the first pass. We also ran `part2_gallery_vs_starter` against `../ai-art-studio-2027-students` and got the same result. We reread the cited code and JSON lines directly.

One check the first pass could not do: we read the real `inputs/weights/style_classifier.pt` with `zipfile` + `pickletools.dis`, which only disassembles the pickle and never executes it. Its `crop_plan` says `train_crops 3525`, `val_crops 875`, `grid 4`, `val_tiles_per_painting 3`, `crops_per_painting 160`.

No repo file was changed except this file and the sealed one.

---

## 1. Verdict table

| ID | First-pass severity | Verdict | Final severity | One-line reason |
|---|---|---|---|---|
| P2-01 | must fix | holds, fix changed | must fix | The disclosure in `human_candidate_picks.json` is explicit, and 4/6 (multiplier) and 0/6 (exact candidate) both recompute. But these numbers need a saved source in the submission, and the optional re-pick must wait until after the blind rating. |
| P2-02 | must fix | holds, fix changed | must fix | No μ sweep exists anywhere, and μ = 16, 18, 20 give identical picks. The 4/6 is in-sample, though (μ sits where agreement peaks), and against the 1-in-3 chance rate it gives p ≈ 0.10. The new text should say both. |
| P2-03 | must fix | holds, fix changed | must fix | `enhance.py:218` imports `ssim` from the changed `metrics_style.py`. The new sentence "the only frozen file changed since is `metrics_style.py`" is itself wrong: `run_eval20.py` and `ood.json` changed too. |
| P2-04 | must fix | holds, fix changed | must fix | Confirmed, and the evidence is stronger than the first pass says. 5 of the 6 development pairs use the very painting later assigned to the final photo with the same kind of scene. The README fix also misses two readers and a stale "lambda". |
| P2-05 | must fix | team must confirm | must fix until the team answers | Only the team knows who chose 1e6. Viewing the strips should wait until after the blind rating, not happen before it as the fix says. |
| P2-06 | must fix | holds, fix changed | must fix | Overlap is certain: a crop is up to 45% of the side, a tile 25%. But "about 85%" comes from a different random generator in `review/`, which is not submitted. Either compute the exact figure with a saved script, or drop the number. |
| P2-07 | must fix | holds | must fix | The code excludes development photos and uses Pets + Places365. The JSON and report text are wrong. The Places365 question stays open: there is circumstantial support, but no proof. |
| P2-08 | must fix | holds, fix changed | must fix | Only 6 of the 14 photos are used, no evidence covers "both optimisers", and "several thousand px wide" is wrong. The fix's "632 to 1536 px wide" is also wrong: 632–1536 is the short side, and the widths are 704–1536. |
| P2-09 | must fix | holds | must fix | 6 real 2100×324 strips exist, and `doc.figure` accepts the subfolder path. Choosing the pair means looking at development outputs, so do it after the blind rating (see P2-X2). |
| P2-10 | must fix | holds, fix changed | must fix | Agreement uses only the first two ballots, and pooling counts rater×item. Two corrections: `score()` already reads every `*.csv`, so `RATERS` only matters for `build`, and the new scoring must be committed before anyone scores. |
| P2-11 | should fix | holds, fix changed | should fix | The logged content losses contradict "stalls", and the conclusion string is hard-coded in `compare_optimizers.py:134–138`. The new text leans on those same logged losses while warning they may be trial points, so it should be softened. The "no clamp" rerun would need the frozen `nst.py` loop. |
| P2-12 | should fix | holds | should fix | Rechecked `lambda_selection.*.picks`: one multiplier at λ = 0, 2, 4, 8, and two at λ = 0.25, 0.5, 1. The picks come from `screen_*` scores (`tune_enhance.py:132–133`). |
| P2-13 | should fix | holds | should fix | All settings match the code. The crop counts 3525/875 are now **confirmed** from the real `.pt`'s `crop_plan`, so the "derive from `.pt`" step is done. |
| P2-14 | should fix | holds | should fix | Reran the gallery check: 21/21 files byte-identical to the starter kit, which says CC0, Art Institute of Chicago. `build_report.py` has no reference list at all. |
| P2-15 | should fix | holds | should fix | `style_baseline_grid.json`: 30 runs, all Adam, 300 steps, 384 px, only the style weight varies. The resolution row is incomplete (`nst.py:63–65`). |
| P2-16 | should fix | holds, fix changed | should fix | Five files hold four distinct records, and `--verify` exits 1 today. The fix forgets the §2.6 opener (`:769`), which still says `--verify` re-checks them. |
| P2-17 | should fix | holds, fix changed | should fix | The 4/C² algebra is right. The new wording "count 64 times less" is wrong in absolute terms: the factor is relative to the lecture's formula, and real per-layer sizes also depend on activation sizes. |
| P2-18 | should fix | holds | should fix | Each stale line checked. Recording them in `CODE_GUIDE.md` rather than editing frozen files is the right call. |
| P2-19 | should fix | holds, fix changed | should fix | The `TypeError` is real (`EnhancementPolicy` has no `screen_steps`). Making `tune_enhance render` runnable again lets it overwrite `reports/enhance_tuning.json`, which is in every FREEZE record, so add a guard. |
| P2-20 | should fix | holds | should fix | §2.6–2.9 have only metric charts; the side-by-side images are in the appendix only. Team action after the rating, as stated. |
| P2-21 | should fix | holds, fix changed | should fix | 7 metrics, 6 sign tests, and the last four rows are `tv_ratio`, `content_loss`, `style_loss`, target prob. But the new wording calls the two NST losses "the search's own terms", and they are not (the search uses p and SSIM). |
| P2-22 | should fix | team must confirm | should fix | Only the team can say whose photos these are and whether the people shown agree. |
| P2-23 | nice to have | holds | nice to have | The test checks `requires_grad` only. `nst.py:104` does call `.eval()`, so the proposed assert will pass. |
| P2-24 | nice to have | holds, fix changed | nice to have | All seven items are unsourced. "Costs about the same" (R67) has an arithmetic basis (pixel-steps), so reword it rather than delete it. |
| P2-25 | nice to have | holds | nice to have | `validate_screening.py` and `tune_enhance.py` rank with `log p − λ·content_norm` only, and no screening run saved an SSIM. |

**Missed problems added:** P2-X1 (should fix) and P2-X2 (must fix, ordering only).

---

## 2. Details (every verdict that is not "holds")

### P2-01: holds, fix changed
The evidence holds. At μ = 16 the picks agree with `human_candidate_picks.json` on the multiplier in 4/6 pairs and on the exact candidate in 0/6, and the file's `disclosure` says they were not made by an independent rater. Two changes to the fix:

1. **The numbers need a saved source.** "4 of 6" and the new "0 of 6" are typed into `build_report.py`. The only code that produces them is `review/checks/mu_recompute.py`, and `review/` is never submitted. The plan's rule is that every number in the report comes from a saved result. So compute both in `build_report.py` at build time: take the argmax of `log(full_target_prob) + μ·ssim_content` over `enhance_tuning.json` → `pairs`, with μ from `style_policy.json`, and compare it with `human_candidate_picks.json` → `picks`. Both files are submitted. Do the same for P2-02's figures.
2. **Timing of the optional re-pick (step 2).** Looking at the development candidate sheets teaches what each kind of candidate looks like, including the baseline setting (`uniformx1`). Do this step only **after** the blind rating (see P2-X2).

The replacement wording itself is fine.

### P2-02: holds, fix changed
Every number was confirmed. μ = 16, 18 and 20 give identical picks on all six pairs. Multiplier agreement is 2/6 for μ = 2–14, 4/6 for μ = 16–20, 3/6 for μ = 22–32 and 3/6 at μ = 0. We also checked that the recompute is faithful: `tune_enhance.py` scored `ssim_content` through `StyleMetrics.reference()`, which uses the same `load_tensor` geometry as the objective's `content_ref`, and both used the padded SSIM that was frozen at the time.

One nuance in the evidence: "non-degenerate over 8–24" matches no single definition.
- If "non-degenerate" means at least two multipliers, every μ from 2 to 32 qualifies.
- If it means all three, the range is 6–20.

So the range is unsupported, not simply contradicted.

Changes to the fix:
1. Add that the support is **in-sample**. μ = 16 lies in the only range where agreement with the saved picks peaks, so if μ was chosen by looking at that agreement, the 4/6 cannot also serve as evidence for it.
2. The "1-in-3 chance rate" framing overstates even the in-sample result. The one-sided binomial probability of at least 4 matches out of 6 when each match has probability one third is:

$$
P(X \ge 4) = \binom{6}{4}\left(\frac{1}{3}\right)^4\left(\frac{2}{3}\right)^2 + \binom{6}{5}\left(\frac{1}{3}\right)^5\frac{2}{3} + \left(\frac{1}{3}\right)^6 = \frac{73}{729} \approx 0.10
$$

   In words: getting 4 or more right out of 6 by pure chance happens about 1 time in 10, so 4/6 is not convincing evidence. Suggested text: "…agree with the saved pick of the multiplier on 4 of 6 pairs, which is not significantly above chance (about 1 in 10 by luck) and was measured on the same six pairs μ was set on."
3. Compute the numbers in `build_report.py`, as in P2-01, instead of copying the check script into `src/`.

### P2-03: holds, fix changed
`enhance.py:218` imports `ssim` from `metrics_style.py`, and `:245–247` puts it inside the objective. `part2_freeze_diff.py` shows three digests of `metrics_style.py`. The problem is real.

The fix's third bullet, however, says "the only frozen file changed since is `src/metrics_style.py`". That is false: `src/run_eval20.py` (also one of the five frozen files) and `student/checkpoints/ood.json` changed too, and the same paragraph lists them.

Corrected wording for `:795–799`: "…the style policy, the style classifier, `src/nst.py`, `src/enhance.py`, the development-set results and the evaluation photo manifest have identical digests before and after. The outputs reported here were produced by the frozen procedure. Of the code the enhancement itself runs, only `src/metrics_style.py` has changed since (above)."

The other bullets are fine.

### P2-04: holds, fix changed
The evidence holds, and there is more. The development pairs (`tune_style.py:36–43` = `tune_enhance.py:47–54`) use, for 5 of 6 scenes, exactly the painting that `run_eval20.py:47–68` later assigns to the final photo of the same kind:

| development pair | final photos | painting |
|---|---|---|
| vineyard | content_01 | Poet's Garden |
| river | content_04, content_07 | Fishing in Spring |
| beach | content_05, content_15 | Beach at Cabasson |
| church | content_02, content_08 (stone) | Bay of Marseille |
| florist | content_09 (flowers) | Redon |

Only the alley pair differs. So either the development set was built after seeing the final photos, or the final pairing was copied from the development set. Only the team's timeline can say which.

The timing evidence also fits. The WhatsApp names give 19:49 local time on 8 December. If local means Israel (UTC+2), that is 17:49 UTC, about 4 hours before the first FREEZE record (21:45 UTC). The saved timings (grid 13 min, optimiser comparison 13 min, classifier 3.8 min) show that the whole development phase could fit in those 4 hours.

Changes to the fix:
1. In item 2, add: "the six development pairs use five of the paintings that were later paired with final photos of the same kind of scene."
2. In item 5 (README), list every reader truthfully: `run_eval20.py`; `preference_study.py` (after the evaluation); `calibrate_ood.py` (Part 1, qualitative); `style_classifier.py` (lists the folder only to exclude it); `tests/run_tests.py`. Also fix `README.md:113` "and the choice of lambda": the final method has μ, not λ.

### P2-05: team must confirm
No file says who chose 1e6. The only record is the policy note, and the only other attributed judgement (`human_candidate_picks.json`) was made during implementation, not by an independent rater. So it is plausible, not proven, that 1e6 was chosen the same way.

One correction to the fix: it calls the style-grid strips "safe to view before the blind rating". They are not fully safe. They show the baseline setting (uniform, 1e6) on six photos, so a rater who studies them learns what the baseline output looks like, which could help them recognise it in the blind items. Do this check, and the strip choice in P2-09, **after** the blind rating (P2-X2). If the team confirms a person made the choice, this drops to a wording check.

### P2-06: holds, fix changed
The leak follows from the geometry alone. A painting crop is 18–45% of the side (`style_classifier.py:136`) and is assigned by its centre, while a tile is 25%. A crop centred in a training tile next to a validation tile therefore reaches into the validation tile. So "no validation crop region was ever trained on" is false.

But "about 85%" (and 59.1%) come from `tile_leak_sim.py`, which re-simulates the scheme with Python `random` over 20 seeds, not the real `default_rng(1337)` draws. That script lives in `review/`, which is not submitted. Corrected fix, two options:

- **(a)** On the inputs machine (numpy available), add a small script, e.g. `src/check_classifier_split.py`. It rebuilds the painting part of `build_crop_plan()` exactly: same `default_rng(1337)`, same order, painting sizes from the files, and the painting crops come first, so no photo data is needed. It writes the overlap shares to `reports/classifier_split_overlap.json`, and `build_report.py` prints those.
- **(b)** Drop the number: "…so training crops centred next to a validation tile overlap it, and much of the validation tiles' area is also seen in training."

Keep the remaining sentences ("The same split also chose the best epoch… optimistic").

### P2-08: holds, fix changed
The evidence holds. The 14 photos are built, only 6 are used, and the grid is 30 Adam runs. In the manifest, the widths are 945 (15 photos), 1290, 704, 1536 (2) and 1046. So "632 to 1536 px wide" is wrong: 632 is the *height* of the 1046×632 photo.

Corrected text: "632 to 1536 px on the short side, which is the side resized to 384 (most are 945×2048 phone images)". The rest of the fix is fine.

### P2-10: holds, fix changed
The evidence holds: `:233–236` compares `names[0]` and `names[1]` only, and `:246–256` sums over raters. Corrections:

1. **`RATERS` does not affect scoring.** `score()` reads every `ballots/*.csv` (`:167`), so a third ballot is scored per rater without any change. `RATERS` only controls which blank ballots `build` writes. If the draft's prepared folder is used (no `build`), just copy a blank ballot to `rater3.csv`. The one-line change is harmless, but it is not what makes a third rater count. `review/blind-rating.md` should say the same.
2. **Pre-register the scoring change.** The new pooling and agreement code must be merged, and the commit noted, **before** anyone runs `score`. Otherwise the analysis could be chosen after seeing the result.
3. **Define the pooled rule exactly.** Per item and question, count the three raters' votes for each method, ignoring ties. The item goes to the method with more votes, and an equal count drops the item. Then run the sign test over items (at most 20).
4. For agreement, report the raw agreement for each pair of raters and their mean. Fleiss' kappa is not in the course, so leave it out unless it is explained.

### P2-11: holds, fix changed
The evidence holds. The content losses at 1e8 under L-BFGS are 0.278, 0.285 and 0.449. The `conclusion` string is hard-coded in `compare_optimizers.py:134–138`, so it was written regardless of the data. On the first-pass trial-point point, we checked: with `max_iter=1` and `strong_wolfe`, PyTorch calls the closure at the start point and then at each line-search trial, and restores the parameters after each trial (`_directional_evaluate`). So `state` holds the last trial's losses.

Two changes to the fix:
1. The new text says "The runs did not stall… (see the content losses below)" and, two sentences later, that those losses may be trial points. Soften the first claim: "The logged losses do not show a stall: at the largest weight L-BFGS's logged content loss is as large as Adam's or larger."
2. The optional rerun "L-BFGS without the per-step clamp" cannot be done by rerunning `compare_optimizers.py`. The clamp is inside `StyleTransfer.run` in the frozen `nst.py`. It needs a separate loop inside `compare_optimizers.py` (May approves), or drop that half of the option.

### P2-16: holds, fix changed
The evidence holds. Add one item to the fix. `:768–769` says `reports/FREEZE.json` "records … and `python -m src.freeze_evidence --verify` re-checks them", but today that command exits 1. Change it to: "…and `python -m src.freeze_evidence --verify` compares today's files with it. Run today, it reports the three files changed after the evaluation, explained below."

### P2-17: holds, fix changed
The algebra is right. In the code, the Gram matrix is divided by C·H·W and the mean squared error then averages over the C² entries:

$$
\text{code}_l = \frac{1}{C^2}\sum_{i,j}\left(\frac{G_{ij}-A_{ij}}{CHW}\right)^2 = \frac{1}{C^4 (HW)^2}\sum_{i,j}(G_{ij}-A_{ij})^2
$$

The lecture's per-layer style loss (Ch5) is:

$$
E_l = \frac{1}{4C^2 (HW)^2}\sum_{i,j}(G_{ij}-A_{ij})^2
$$

So the ratio between the two is:

$$
\frac{\text{code}_l}{E_l} = \frac{4}{C^2}
$$

In words: compared with the lecture's formula, each layer's term in our code is multiplied by an extra factor that shrinks with the square of the channel count.

But the fix's "at equal layer weights the 512-channel layers count 64 times less than `conv1_1`" reads as an absolute statement. In absolute terms it is not shown: each layer's actual loss also depends on its activation and Gram sizes, which were never measured. Corrected wording: "Compared with the per-layer loss in Gatys et al. (and the lecture), each layer's term here carries an extra factor 4/C², so relative to that formula the 512-channel layers are down-weighted 64 times more than `conv1_1`. We did not measure the actual per-layer loss sizes. This is part of the frozen method."

### P2-19: holds, fix changed
The crash is real: `EnhancementPolicy` has only `mu_ssim`, `multipliers`, `profiles`, `max_candidates` and `name` (`enhance.py:85–89`). But once `tune_enhance.py:199` is fixed, `tune_enhance render` writes `reports/enhance_tuning.json` (a file in every FREEZE record) and the candidate sheets. Add a guard to the fix: at the start of `main()`, refuse to run if `reports/enhance_tuning.json` exists unless `--force` is passed. Keep the first-pass documentation steps. Also note that `run_all.sh` ends with `preference_study build`, which would rebuild the study folder (see P2-10). That is one more reason to list `run_all.sh part2` as never-rerun.

### P2-21: holds, fix changed
The evidence holds (from `eval20_results.json` key names only: six `sign_test` entries, and `tv_ratio` has none). But the corrected sentence calls the two NST losses "the search's own terms". The search's objective is `log p + μ·SSIM` (`enhance.py:245–247`). `content_loss` and `style_loss` are the style-transfer optimisation's losses. Corrected: "The last four rows are the artefact ratio, the style-transfer loop's own two losses, and the classifier probability the search maximises. None is a quality measure, so they are shown without a win count."

Also note that the SSIM row is labelled "search objective" but still gets a win count and p-value, because it has a `sign_test`. That contradicts "objective terms … shown without a win count". Either reword to "the classifier probability is shown without a win count", or suppress the count for SSIM in the table code.

### P2-22: team must confirm
Nothing in the repo can settle the source of the photos or consent. The WhatsApp names and the subject comments in `run_eval20.py:48–68` (people, a selfie, a person holding a cat) confirm that people appear. The fix is fine.

### P2-24: holds, fix changed
All seven are unsourced as stated. One exception: "which costs about the same" (R67) has an arithmetic basis, even with no timings. 300 steps at 192–256 px is about 0.75–1.3 times the pixel-steps of 100 steps at 384 px:

$$
\frac{300 \cdot 192^2}{100 \cdot 384^2} = 0.75, \qquad \frac{300 \cdot 256^2}{100 \cdot 384^2} \approx 1.33
$$

Reword it to "which costs a similar number of pixel-steps (we did not time it)" instead of deleting it. The other items' fixes stand.

---

## 3. Missed problems

### P2-X1 The report and README cite `data/dev_content/PROVENANCE.json`, which is not in the repo and will not be in the zip

- **Severity:** should fix
- **Fix type:** mechanical (plus one file copied from the draft author's machine)
- **Location:** `src/build_report.py:548–549` (REPORT.md §2.3); `README.md:113–114`; `CODE_GUIDE.md:938`
- **Evidence:** `git ls-files data` is empty. `data/` exists neither in this clone nor in `inputs/data/` (Pets only), and the plan excludes datasets from the zip. So the only record of which six Places365 images form the development set cannot be opened by an examiner. Neither can `data/dev_content_reserved.json`, which the classifier uses to exclude them.
- **Why it matters:** the plan's Stage 4 rule is that every file the report names is in the zip, or the text says why not. The development set is an assignment item (Part 2.2a), and its provenance is the main thing that separates it from the 20 photos.
- **Exact fix:** get `data/dev_content/PROVENANCE.json` from the machine that built the development set (it is small metadata, not a dataset). Save it as `reports/dev_content_provenance.json`, change both citations to that path, and in the report add the six categories and Places365 indices in one line. If it cannot be found, say so in the report: "the Places365 indices were recorded in `data/dev_content/PROVENANCE.json`, which is not included; `src/build_dev_content.py` rebuilds the set deterministically from Places365".
- **Status:** checked (file absence); the file's content: not checked, needs the draft author's machine
- **Stage 1 claim IDs:** R27 (context)

### P2-X2 Three fixes send the team to development outputs before the blind rating

- **Severity:** must fix (ordering only; no text change)
- **Fix type:** team only (scheduling)
- **Location:** `part2.md` P2-01 step 2 (`reports/figures/candidate_sheets/`), P2-05 (`reports/figures/style_grid/strip_*.jpg`, `reports/figures/optimizer_comparison.jpg`), P2-09 (choosing a strip); `review/blind-rating.md` ("Until you have rated, do not open")
- **Evidence:** the baseline is one fixed setting, uniform layers at style weight 1e6 (`style_policy.json`). The strips, the optimiser figure and the candidate sheets (`uniformx1`) all show what that setting does to a photo. P2-05 calls the strips "safe to view before the blind rating", and `blind-rating.md` does not list them.
- **Why it matters:** a rater who has studied what the baseline setting looks like may recognise it in the A/B sheets. The blind rating is the only human evidence Part 2 will have, and it cannot be repeated once it is compromised.
- **Exact fix:** add `reports/figures/style_grid/`, `reports/figures/candidate_sheets/` and `reports/figures/optimizer_comparison.jpg` to the "do not open" list in `review/blind-rating.md`. Schedule P2-01 step 2, P2-05 and the strip choice in P2-09 for after all three ballots are in.
- **Status:** checked
- **Stage 1 claim IDs:** none (process)
