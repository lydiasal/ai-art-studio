# Part 1 problems: second-pass check

Stage 2 ("Check"), second pass on `review/problems/part1.md`, 15 Dec 2026. Branch `review` (`src/build_report.py` and `REPORT.md` are unchanged since tag `draft`). We reran all four `review/checks/part1_*.py` scripts and re-read the cited code, JSON, figures, README, `run_all.sh`, the assignment and notes ch05 §8b. Everything was read-only. No problem was deleted.

**Inputs still missing here:** the same as for the first pass (weights and logits, `data/`, `wandb/`, `eval/content20/`). Verdicts that depend on them say so.

## 1. Verdict table

| ID | First-pass severity | Verdict | Final severity | One-line reason |
|---|---|---|---|---|
| P1-01 | must fix | holds, fix changed | must fix | `ood.json` uses `maxlogit_breed`, which reads only the breed logits, so the claim is false. But the species scores do beat breed MSP (0.9845 / 0.9885 vs 0.9795), so the new text must not say "the opposite". Read the numbers from the JSON. |
| P1-02 | must fix | holds | must fix | `build_figures.py:130` loads `analyzer_final_test_logits.pt`. The PNG's bars (Birman ≈ +0.13, Basset −0.06) match the hierarchical model, and the colour bar overlaps the right panel. |
| P1-03 | must fix | holds | must fix | 49/64 = 77% (group McNemar counts 83−34 vs 68−53). The table directly below shows 3 of the 5 largest gains marked "yes". Prefer the integer group counts over delta × n. |
| P1-04 | must fix | holds, fix changed | must fix | 13 COMPLETE + 17 PRUNED is confirmed. But `user_attrs.epoch` is the *best* epoch, not the stopping epoch, so the fix's "13 ran to the end" is wrong. |
| P1-05 | must fix | holds | must fix | Both fine-tuned models have `aug = light` (crop and flip only). `int(224*1.14) = 255`. The assignment explicitly asks for "transformations". |
| P1-06 | must fix | holds, fix changed | must fix | 10.31% of distance-4 pairs are never compared, and test is never hashed. The new text still overclaims, because buckets with more than 400 members are skipped (`data_pets.py:78`). |
| P1-07 | must fix | downgrade | should fix | Every listed use scores a fixed model, with no tuning. The proposed README text ("only by `run_eval20.py`") is itself false (`preference_study.py:77` opens the photos). The test split was scored by calibration at least twice. |
| P1-08 | should fix | holds | should fix | Confirmed: there is no optimiser, schedule, patience, epochs, loss or 0.3 weight anywhere in Part 1. The proposed sentence matches `train_analyzer.py` (AdamW, 1 warm-up epoch, cosine, best-epoch restore). |
| P1-09 | should fix | holds | should fix | Confirmed (light 0.9283 vs standard 0.9211, completed trials only, n = 9 vs 4). Add "completed" to the 0.7-point sentence. |
| P1-10 | should fix | holds, fix changed | should fix | The test TPR of 0.9240 (279 of 3669 refused) is confirmed. The fix states an unproven cause as fact, and gives the energy FPR without saying it is on calibration subset A. |
| P1-11 | should fix | holds, fix changed | should fix | The hash and key change is confirmed. But the fix's "the data were unchanged" cannot be shown: the Places A/B draw depends on `data/dev_content_reserved.json` existing, and `run_all.sh` runs calibration before that file is built. |
| P1-12 | should fix | holds | should fix | Validation gap 2/738 images, test gap 21 images, one seed each. No flat-vs-hierarchical paired test exists. The 19-image figure checks out (3669 × 0.00518). |
| P1-13 | should fix | team must confirm | should fix | Only `wandb/` settles it. One evidence bullet is off: README:71-72 and `run_all.sh:8` offer login *or* offline, so there is no contradiction. |
| P1-14 | should fix | team must confirm | should fix | The facts check out (notes ch05:206, mapping judgement calls, Birman→Ragdoll 23). The *reason* must come from the team. The suggested sentence risks supplying one for them. |
| P1-15 | should fix | holds, fix changed | should fix | The gaps are real. But `run_all.sh:47` already runs `analysis_part1`, so add only the hierarchical command. Moving `calibrate_ood` into the Part 2 section breaks `./run_all.sh part1`; a comment does the job. |
| P1-16 | should fix | downgrade | nice to have | The errors are real, but the plan already removes `EXPLAINER.md` before the zip (plan, Stage 1). This is a zip-checklist item, not a report fix. |
| P1-17 | should fix | team must confirm | should fix | Rank-keyed captions are confirmed (`build_report.py:447-448`). Only the team can say what content_14/19 show and give consent. |
| P1-18 | nice to have | evidence wrong | nice to have | logsumexp(logits) *is* exactly the log of the unnormalised density exp(−E). The report's "proportional" is loose, not wrong. The first-pass replacement text is the muddled one. The missing citations still hold. |
| P1-19 | nice to have | holds | nice to have | All four labels are confirmed (the OOD tick label wraps to 6 lines). The Optuna title does say "colour = unfrozen stages", but nothing says which colour is 1 and which is 2. |
| P1-20 | nice to have | holds | nice to have | Every comment is confirmed wrong. None of these files is in any FREEZE record, so editing comments is safe. Mention the >400 bucket skip in the :75 comment as well. |
| P1-21 | nice to have | holds | nice to have | `engine.py:281-290` picks species and breed independently. Test consistency is 0.991. The ~1% is measured before the open-set filter, so the in-app rate is probably lower. |
| P1-22 | nice to have | holds | nice to have | `ood_calibration.json` protocol: Places365 and Flowers102 only. |
| P1-23 | nice to have | holds, fix changed | nice to have | Bullets 1–3 are right. Bullet 4 would compute "about 99%" from a *test* number, which is used to motivate the design. Use the validation number instead (see P1-X1). |
| P1-24 | nice to have | holds | nice to have | The pointers are confirmed (`run_all.sh` commands sit at 35/38/41/44; the cited lines are the `step` labels). `analysis_part1.py:240` loads `{finetuned}.pt`. |

**Counts:** holds 11 · holds, fix changed 7 · downgrade 2 · team must confirm 3 · evidence wrong 1 (24 in total). Final severities: 6 must fix, 10 should fix, 8 nice to have.

## 2. Details (verdicts other than "holds")

**P1-01 (holds, fix changed).** The core is right. `ood.json` → `maxlogit_breed`, computed from `breed_logits` only (`calibrate_ood.py:76`), and the same in `engine.py:344-345`. So the species head plays no part in rejection. Three corrections to the fix:
- **(a)** The evidence says the table "shows the opposite". It does not quite. Both species-based scores beat the softmax baseline `msp_breed` (AUROC 0.9845 and 0.9885 vs 0.9795), and `hierarchy_prod` has the highest AUPR of all five (0.9912 vs 0.9887). They lose only to max-logit and energy. The :377-382 replacement should say: "We also tested it as a second opinion for rejection. The two scores that use it beat the softmax score but not max-logit, so the shipped rule uses the breed head only." The AUROCs should be read from `ood["selection"]`, not typed (plan rule: no typed numbers).
- **(b)** The proposed reason at :230-233, "the open-set threshold … was calibrated on this model", is a consequence of the choice, not a reason for it. Keep only "it adds the species level to the app's answer" until the team states the real reason.
- **(c)** Compute the 0.57 from `fine`/`final`, as the current code already does.

**P1-04 (holds, fix changed).** The miscount and the double-plotted pruned trials are confirmed (figure viewed). But `user_attrs.epoch` is `result["best"]["epoch"]` (`tune_analyzer.py:75-77`), the *best* epoch, so "ended completed trials at epochs 6–12" misreads the key. With patience 4, trials 19, 23, 25 and 28 (best epochs 7, 7, 6, 7) stopped at epochs 10–11. So the fix's "13 ran to the end" is false. Use: "30 trials of at most 12 epochs, with early stopping after 4 epochs without improvement. 13 completed and 17 were stopped by the median pruner." In the figure, compute "best so far" over COMPLETE trials only.

**P1-06 (holds, fix changed).** The pigeonhole result and the missing test hashing are confirmed (`data_pets.py:127` hashes `trainval._images` only). The fix needs two changes:
- **(a)** The new sentence ("pairs … that share at least one 16-bit block … were merged") is still not what the code does. A block shared by more than 400 images is skipped entirely (`:78`). So either add "blocks shared by more than 400 images were skipped", or have the item-2 script report the largest bucket size (this needs only the trainval hashes) and drop the clause if none exceeded 400.
- **(b)** Item 2 re-hashes with today's Pillow. The script should first rebuild the trainval groups and check that they reproduce the recorded 11 groups / 23 images (`pets_dataset_stats.json`) before its cross-split count is trusted (LANCZOS output can differ across versions, as P1-15 notes).

Severity stays must fix: the assignment's data-prep requirement and the plan's Stage 2 explicitly call for the cross-split check.

**P1-07 (downgrade to should fix).** The statements are imprecise, and the first pass agrees none of the uses tuned anything. "Used once" is easily read as "used only for the final scoring". This is a wording risk, not a wrong result. Two fix corrections:
- **(a)** The proposed README:111-112 text "used for the Part 2 evaluation only by `src/run_eval20.py`" is false. `preference_study.py:76-77` opens each photo to build the blind ballots. `style_classifier.py:53,115` only lists the file names to assert none is a training negative. Say: "read by `src/run_eval20.py` (the evaluation) and `src/preference_study.py` (the ballots, after it); `src/style_classifier.py` lists them only to check none is used for training; `src/calibrate_ood.py` scores them after its threshold is fixed."
- **(b)** "once more for the open-set report" is also too strong. `calibrate_ood.py:194-196` scores the test split on every run, and it ran at least twice (P1-11). Use: "It is scored only after a model and its settings are fixed: once per saved model, and by the open-set calibration script for §1.5."

**P1-10 (holds, fix changed).** The numbers are confirmed: test TPR 0.92396, so 279 of 3669 are refused. Two corrections:
- **(a)** The cause sentence ("its pets look slightly more confident than unseen ones, and a threshold set there is a little too strict") is a plausible hypothesis, not a measured fact. Write "probably because the validation split also picked the epoch and the model…".
- **(b)** Energy's 1.4% vs 2.2% are *calibration subset A* rates (`selection[*].calib_fpr`), so say "on the calibration data". The held-out rows were computed only for the selected score.

Optionally also note that the softmax score at its own threshold kept 93.0% of test pets, so the shortfall is not specific to max-logit.

**P1-11 (holds, fix changed).** The hash change (1ffd518414d4, 299 B → e34230bdc036, 332 B) and the key mismatch are confirmed. But the proposed sentence "The score choice rule and the data were unchanged" cannot be supported:
- `places_paths()` (`calibrate_ood.py:151-156`) drops the indices in `data/dev_content_reserved.json` before drawing subsets A/B.
- The documented order (`run_all.sh` :44 before :52) means the first calibration may have run before that file existed. The re-derivation (9 Dec, after the Part 2 evaluation) certainly ran with it.
- Neither `calibrate_ood.py` nor `ood_calibration.json` nor the reserved file is in any FREEZE record. So the A/B subsets, and every number in the §1.5 tables, may differ from the first run.

The team must confirm whether `data/dev_content_reserved.json` existed at the first calibration. Until then, the fix text should say only what is known: "The threshold file was regenerated once, after the Part 2 evaluation, to take an actual validation score as the threshold (`method="lower"`). The earlier file was not kept, so we cannot show that the earlier run drew the same Places365 subsets."

Two weak hints the team can use:
- Rewriting the current file with the engine's old key names gives exactly 299 bytes, but only for the scores `maxlogit_breed` or `hierarchy_prod`. This is consistent with an unchanged score, but it is not proof.
- EXPLAINER.md:71-72 gives "16.2% → 2.0%", slightly below the current 16.5% → 2.2%. That is what a slightly higher, interpolated threshold would give, so these may be the old file's numbers.

**P1-13 (team must confirm).** Only the `wandb/` folder or the dashboard can show whether "34 runs" and "synced" are true. 34 = 1 baseline + 30 trials + 2 retrains + 1 style classifier, which is consistent. One evidence bullet is wrong: README:71-72 says "run `wandb login` first, **or** prefix a command with `WANDB_MODE=offline`", and `run_all.sh:8` says the same. So README does not contradict "recorded offline". README only needs changing if one option was not actually used. The rest of the fix (a link and screenshot, or the offline wording) stands.

**P1-14 (team must confirm).** Every fact cited checks out. notes ch05:206: "Fine-tuning adds little over transfer learning here because ImageNet features already fit pets". The mapping's two judgement calls are at `analysis_part1.py:43,52`. Birman→Ragdoll has 23 baseline errors. But the problem *is* "who chose and why", which only the students can answer. One caution: the suggested report sentence ("we kept it because the baseline is not near perfect … and because §1.3 measures *where* …") is a reason written after the fact. Per the plan ("Only the team: the reasons behind our choices"), use it only if it is what actually happened.

**P1-15 (holds, fix changed).** All five gaps are confirmed. Fix corrections:
- **(a)** `run_all.sh:47` already runs `python -m src.analysis_part1`. Add only the `--finetuned analyzer_final --out reports/part1_analysis_hierarchical.json` line there, and both lines in README after :81.
- **(b)** Moving `calibrate_ood` from the `part1` section into `part2`, after `build_dev_content`, changes what `./run_all.sh part1` does. A smaller, sufficient fix is a comment at `run_all.sh:43` and README:81: "the reported run had `data/dev_content_reserved.json` present (built by `src.build_dev_content`); without it a different Places365 subset is drawn." Also link this to P1-11.

The rest stands. The `.gitignore` gap the README text touches (`data/` and `eval/content20/` are *not* ignored, `git check-ignore` returns nothing) belongs to the app list (`app_zip_manifest.py` §5). Coordinate, because the rebuild PRs run on the machine that holds the photos.

**P1-16 (downgrade to nice to have).** Every error listed is real. One possible source: "16.2% → 2.0%" may be the old `ood.json` run (see P1-11), so it is stale rather than invented. But the plan already says "Before the zip, `EXPLAINER.md` is removed or replaced by it" (Stage 1). The real risk, that it ends up in the zip, is already covered. Keep it as a Stage 4 checklist line. The "Superseded…" header is optional.

**P1-17 (team must confirm).** Confirmed in code:
- The captions are attached to `ranked[0]` and `ranked[1]`, which today are content_19 (3.798) and content_14 (2.831).
- The set summary at :439-440 is typed.
- The print at `calibrate_ood.py:265` is garbled.

Whether the captions are true, which breed content_19 received, and consent can only come from the team with `eval/content20/`. The fix (key by file name) stands.

**P1-18 (evidence wrong).** Per Liu et al. (2020), the classifier defines p(x) = exp(−E(x)) / Z, with E(x) = −logsumexp(logits) at temperature 1. The *unnormalised* density is exp(−E(x)), and its log is exactly logsumexp(logits). So the report's "proportional to the log of the unnormalised density" is true (with factor 1). "Equal to" would be more precise. It is the *normalised* log-density that differs by an additive constant (−log Z). The first-pass replacement, "up to a constant it is the log of the unnormalised density", mixes the two. Corrected fix for :402-405: "…keeps it in a smoother form: it is the log of the unnormalised density a softmax classifier implicitly assigns to the input, so up to a constant (the log normaliser) it ranks inputs by that density (Liu et al., 2020)…". The citations part holds unchanged (MSP: Hendrycks & Gimpel 2017; max-logit: Hendrycks et al. 2022; energy: Liu et al. 2020). The severity stays nice to have, for the citations.

**P1-23 (holds, fix changed).** Bullets 1–3 are right: 238 = only-one-correct; 2942/37 = 79.5; 2483/3669 = 67.7%. Bullet 4 would compute "about 99%" from `hier["hierarchy"]["species_acc_implied_by_breed"]`, a *test* number. In §1.5 that number is the reason given for the extension's design. Compute it from validation instead (`fine["best"]["val_species_acc_from_breed"]` = 99.7%) and say "validation images". See P1-X1.

## 3. Missed problems

### P1-X1
- **Title:** The extension's design is justified with a test-set number.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:342-345` (→ REPORT.md §1.5, first paragraph)
- **Evidence:** "The species implied by the predicted breed is correct on about 99% of test images, so a species head has almost nothing left to win. Rather than present a table of non-results, the extension was combined with the problem the app actually has." The design choice (adding open-set rejection) is argued from test accuracy. The same fact is available on validation: `analyzer_finetune_result.json` `best.val_species_acc_from_breed` = 0.9973 (baseline: 0.9959).
- **Why it matters:** The report stresses elsewhere that test data never shaped a choice (§1.4: "the test set was not consulted at any point"). A sentence that motivates the extension with a test number invites "did you look at test results before designing the extension?" The validation number makes the same point without that question.
- **Exact fix (`src/build_report.py:343-344`):** "The species implied by the predicted breed is already correct on {pct(fine['best']['val_species_acc_from_breed'])} of validation images, so…" (P1-23 bullet 4 then becomes unnecessary).
- **Status:** checked
- **Stage 1 claim IDs:** none (new)

### P1-X2
- **Title:** The §1.4 "selected" column prints raw floats to 17 digits.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:329-331` (→ REPORT.md:132-141)
- **Evidence:** The table shows head_lr `0.001951757650252517`, weight_decay `0.00043850064999742495` and dropout `0.05792818344981235`, straight from `best_params`.
- **Why it matters:** In a required table ("selected hyperparameters"), this looks like a pasted log rather than a summary. It costs nothing to fix.
- **Exact fix:** Format floats with 3 significant digits in that table (`f"{v:.3g}"` when `isinstance(v, float)`). Optionally add a note row that unfreeze = 1 tied with unfreeze = 2 at the best value (cheap win 2).
- **Status:** checked
- **Stage 1 claim IDs:** none (new)
