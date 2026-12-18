# Check C: Stage 3 fixes R-23, R-16, R-32, R-40, R-59, R-31, R-12, R-07

All eight branches have one commit on `review` (e794caa3). Each check was rerun on its branch and on an export of `review` with the check copied in. `frozen_hashes.py verify` was run on every branch. Every report was built in a temporary copy, and the built `REPORT.md` was diffed against `review`'s. No branch touches a frozen file, `REPORT.md`, a PDF or a figure. None adds a personal path. None states a result on the 20 final photos.

| R-ID | check on review | check on branch | frozen | verdict | one-line reason |
|---|---|---|---|---|---|
| R-23 | FAIL | PASS | PASS | fixed with notes | The script is read-only. Rerun in a temporary copy, it writes a byte-identical JSON. An independent all-pairs and logits recount gives the same 13 / 23 (20 + 3) / 88.74→88.70, 90.49→90.46, 89.92→89.88. Merge note below. |
| R-16 | FAIL | PASS | PASS | needs May | The facts check out: the 5 scripts, the 40-photo sample, and 3 files changed against `FREEZE.json` that all match `after_review_fixes`. But the README states the μ/baseline sentence without the R-03/R-06 caveat (T4, T5). "Choosing settings" goes beyond the second-pass wording. |
| R-32 | FAIL | PASS | PASS | fixed with notes | 92.83% vs 92.11% (9 vs 4 completed trials) reproduces. The two groups also differ in label smoothing and in search stage, so the gap is a hint only. Suggested wording below. |
| R-40 | FAIL | PASS | PASS | fixed | The 4/C² algebra matches the lecture's formula (notes ch05: E_l = 1/(4N²M²)·Σ). It follows the second-pass wording. Only a plain-English tweak is suggested. |
| R-59 | FAIL | PASS | PASS | fixed | `engine.py` returns `torch.topk(…, k=5)` probabilities. The wording matches the spec. |
| R-31 | FAIL | PASS | PASS | needs May | Every number reproduces (92.4%, 279/3669, 1.4% vs 2.2% on calibration data). "Regenerated **once**" and "**to** take an actual validation score" go beyond what the FREEZE records show. The T2 clause is correctly left out. |
| R-12 | FAIL | PASS | PASS | fixed with notes | Rerunning `analysis_part3` gives a byte-identical JSON. All existing keys are unchanged. An independent recount from `feature_b_results.json` matches every new number. One wording fix. The kept "tags were visible" sentence is P3-05 (team). |
| R-07 | FAIL | PASS | PASS | needs May | The numbers are right and the figure renders well. But 4 sentences keep or assert the T12 history (first run picked the head; `test` "used once to detect" the problem). The README now points to a frozen note that repeats the claims the report dropped. |

---

## Notes on every verdict other than "fixed"

**R-23 (fixed with notes).**
- Read-only confirmed. `src/check_duplicates.py` writes only `reports/duplicates_check.json`, and `data_pets.dhash` / `duplicate_groups` have no side effects. A run in a scratch copy changed only that file, and the file is byte-identical to the committed one.
- Independent recount with a separate Hamming loop and the saved logits:
  - 13 trainval pairs;
  - 23 test images with a trainval copy (20 at distance 0, 3 at distance 1);
  - 22 of the 23 right for each model;
  - 88.74→88.70, 90.49→90.46 and 89.92→89.88.
- The largest hash block holds 14 images, so "none was that large" is true. Without blocks over 400, the pigeonhole argument makes "compares every pair up to distance 3" true.
- Notes:
  1. The branch still prints "…and is used once". R-16 replaces that clause, and the two branches merge cleanly in `build_report.py`.
  2. `CODE_GUIDE.md` conflicts with R-16, R-32, R-40, R-31 and R-07. All of them rewrite the same `build_report.py` line references (CODE_GUIDE lines 189, 209, 646, 1180). Whoever merges must recompute those numbers once, at the end.
  3. The spec's file name `duplicates_all_splits.json` became `duplicates_check.json`. The spec only said "e.g.", so this is fine.

**R-16 (needs May).** Verified points:
- `calibrate_ood.py:255-292`, `style_classifier.py:115`, `preference_study.py:77` and `tests/run_tests.py:514,541` all open `eval/content20/`.
- The test draws `_photo_sources(n_pets=20, n_places=20)`, which is 40 photos, and the report reads that number from the test file.
- `eval20_results.json` → `compute.pairs_reused_from_cache` = 20.
- Hashes, recomputed with the real weights: `FREEZE.json` = `FREEZE_before_eval.json`. Today differs from it in exactly `ood.json`, `run_eval20.py` and `metrics_style.py`, and all three equal `FREEZE_after_review_fixes.json`.
- The test split chooses nothing in code. The OOD score is picked on val vs Places A (`calibrate_ood.py:220`), and Optuna never reads test.

Open points:
1. README: "The style-transfer baseline and the enhancement weight μ were set on the development photos." RANKED marks this clause "[wording follows R-03 and R-06]". R-03 says μ = 16 has no saved source (T4). R-06 says the 20 photos shaped three choices (T5). The fix dropped the caveat and states it flatly.
2. §1.1 "never used for … choosing settings". The second pass (PA-08) asked for only "never used for training or tuning", because the app's model choice cites the test gap and its real reason is T1.
3. The "`--verify` currently reports three files" claim holds only with the real weights in place. With LFS pointers it also flags the `.pt` files.
4. README's `tests/run_tests.py` description is incomplete. The test also checks a 40-photo training sample, and `_real_photo()` can load an evaluation photo when `dev_content` is missing.

**R-32 (fixed with notes).** Recomputed from `optuna_analyzer.json`: 13 completed trials, light 9 (mean 0.92833) and standard 4 (mean 0.92111), gap 0.72 points.

On fairness:
- Excluding pruned trials is right in itself. A pruned trial's value comes from a stopped, partial run, so it is not comparable.
- But the 4 completed standard trials are trials 0–3. `MedianPruner(n_startup_trials=5)` never prunes those, and TPE samples them at random.
- All 11 later standard trials were pruned. The 9 completed light trials are TPE-guided survivors of pruning (6 light trials were pruned).
- All 4 standard completions used label smoothing 0.1, and all 9 light completions used 0.0.

So the 0.7-point gap mixes augmentation, smoothing and the stage of the search. The sentence's "may" keeps the conclusion honest, but it should say the groups are not matched (wording below). The baseline's settings (standard, 0.05) and the fine-tuned model's (light, 0.0, unfreeze 1 = layer4) match `analyzer_*_result.json`.

**R-31 (needs May).** FREEZE records, by sha256 of `student/checkpoints/ood.json`:

| record | time (UTC) | hash / size |
|---|---|---|
| `attempt1` | 8 Dec 21:45 | 1ffd51 / 299 B |
| `before_eval` = `FREEZE` | 8 Dec 23:16 | 1ffd51 / 299 B |
| `after_analysis` | 9 Dec 00:51 | 1ffd51 / 299 B |
| `after_review_fixes` | 9 Dec 01:18 | e34230 / 332 B |
| today | | e34230 / 332 B |

What this supports:
- **"After the Part 2 evaluation":** supported. The change falls between 00:51 and 01:18 UTC on 9 Dec. That is after the record taken before the evaluation, and after the post-evaluation analysis record, which also changed `run_eval20.py` and `metrics_style.py`. The only caveat is that the evaluation's own time is inferred from record names, because `eval20_results.json` has no timestamp.
- **"Once":** not shown. The records only show one hash change between snapshots. They cannot exclude several runs inside the 27-minute window or before `attempt1`. The second pass notes it "ran at least twice".
- **"To take an actual validation score":** this purpose is inferred, not recorded. The current code's docstring explains `method="lower"`, but nothing shows the old file used interpolation.
- **"Played no part in either version's choice":** this claims knowledge of the unsaved earlier run. `calibrate_ood.py` is not in any FREEZE record.

Other points:
- "This is probably because the validation split also picked the epoch and the model…" is a hedged hypothesis, as the second pass asked. It is supported only indirectly (val 92.8% vs test 89.9% breed accuracy).
- The parrot sentence reveals nothing new: §1.5 already lists the parrots.
- T2 clause ("earlier file was not kept … same Places365 subsets") is left out. That is correct, but May should know §1.5 then has no word on the subsets.

**R-12 (fixed with notes).** Rerunning `src.analysis_part3` in a scratch copy reproduces `part3_analysis.json` byte for byte. Every key from `review` is unchanged, and the only new key is `components_by_query_group_on_final`.

An independent recount from `feature_b_results.json` → `final_per_query_by_candidate` matches every number:
- tag-word split: n = 11 / 9, raw CLIP 0.6552 / 0.8063, ensembling +0.0691 / −0.0172, tag-blend step +0.0495 / +0.0068;
- median split: median 0.71217, no ties, 10 / 10, +0.0659 / −0.0053, step +0.0582 / +0.0023;
- `test`: −0.0074 (n = 16), −0.0314 (n = 4).

"Ensembling never sees the tags" is true: `curator.embed_query` uses only the templates. "Frozen configuration was not changed" is supported, since the `curator.pt` hash is identical in all five FREEZE records.

Notes:
- "Neither component's overall gain is resolved" is jargon.
- The unchanged lead-in "The relevance judgments were written while the gallery tags were visible" is a P3-05 team claim. The new paragraph now leans on it.

**R-07 (needs May).** Numbers checked against `feature_b_results.json`:
- 0.9752 in-sample / 0.7731 CV;
- head 0.7154 vs raw CLIP 0.7232 on `final`;
- tag grid of 6, with `"0.00"` = `prompt_ensemble` = 0.78176;
- decay grid of 5;
- 0.7893 vs 0.7818;
- `cv_folds` = 5.

The figure was rendered in a scratch copy (not committed). The legend sits outside the axes and is not cropped (`bbox_inches="tight"`).

Against the spec (P3-04), the fix correctly left out the history parts of the table roles. But it kept or reworded four history sentences that T12 must confirm, instead of leaving them out or neutralising them:
- (a) "The first version … That picked the 512-parameter diagonal head." This is kept from the draft. Its only support is a note in `feature_b_results.json` written by the same pipeline.
- (b) "Because the first held-out split had already been used once to *detect* this problem, a third split … was added." This is the sentence the brief names.
- (c) "…not a clean estimate, because it was used to detect the problem."
- (d) The §3.4 role "already used once to detect the selection problem". "Once" is T12: how many runs scored the splits.

It also dropped P3-04's "had not been scored before the corrected configuration was frozen". That is fine, because it is a history claim too.

README now sends readers to the `about` note in `eval/feature_b_queries.json` for "why a third split exists". That note is frozen and cannot be edited. It still says the queries were "Written by a human … BEFORE any CLIP model was run" and that `final` is "a clean, never-before-scored test set": exactly the claims the report drops (P3-05, T12). P3-14 asked for this pointer, but May should decide whether to point only to §3.3.

`CODE_GUIDE.md:1256` still lists "the unsaved '0.729' number" as a weak point. That line belongs to R-48/R-49, but it is stale once R-07 merges.

**Out of scope, seen while checking R-40.** The untouched next sentence says Gram "Entry `G[i,j]` is the average co-activation … over all spatial positions". With division by C·H·W, the entry is that average divided by C.

---

## Sentences for May

**R-23** (§1.1)
1. "Pairs within a Hamming distance of 4 that share at least one 16-bit block of the hash (blocks shared by more than 400 images are skipped, but none was that large) were merged into groups with union-find." **OK**
2. "The block shortcut compares every pair up to distance 3 but can miss pairs at exactly distance 4." **OK**
3. "An all-pairs check over all 7,349 images (`src/check_duplicates.py`) found that it missed none of the 13 near-duplicate pairs inside trainval." **OK**
4. "The split code never compared the test split with trainval." **OK**
5. "The same all-pairs check finds **23 test images with a near-identical copy in trainval** (20 with identical hashes, 3 at distance 1)." **OK**
6. "Removing them changes test accuracy from 88.74% to 88.70% (baseline), 90.49% to 90.46% (fine-tuned) and 89.92% to 89.88% (hierarchical), so the order of the models does not change." **OK**. Optional addition: "(each model gets 22 of the 23 right)", which is in the JSON.
7. "We did not re-split, because that would mean retraining." **OK**. This is a logical consequence, not a history claim.

**R-16**
1. §1.1 "The official `test` split is left exactly as published." **OK**
2. §1.1 "It is never used for training, tuning or choosing settings." **Change** to "It is never used for training or tuning." This is the second-pass verifiable wording; whether it influenced the shipped model depends on T1.
3. §1.1 "It is scored only after a model and its settings are fixed: once per saved model, and by the open-set calibration script for §1.5." **OK**
4. Part 4 "…a SHA-1 check that the development and evaluation photos share no file, and a file-path check against a 40-photo sample of the style classifier's photo sources; that last check cannot detect a copied or resized photo, so it is not proof that the 20 photos are absent from every training source…" **OK**
5. README "The 20 photos live in `eval/content20/` (not in the zip). `src/run_eval20.py` paints and scores them." **OK**. The photos are not in git.
6. README "`src/calibrate_ood.py` runs the Part 1 analyzer on them after its score and threshold are fixed, and saves the scores in `reports/ood_calibration.json` (key `personal_photos`)" **OK**
7. README "`src/style_classifier.py` lists them only to check that none is a training photo; `src/preference_study.py` builds the rating sheets from them after the evaluation" **OK**
8. README "`tests/run_tests.py` checks them against the development photos." **Change** to "…checks them against the development photos and against a 40-photo sample of the style classifier's photo sources."
9. README "The evaluation ran more than once: `reports/FREEZE_before_eval_attempt1.json` records a first attempt, and the saved results come from a later run that reused its cached paintings." **OK**. Supported by the file names and `pairs_reused_from_cache` = 20. The full story is still T5.
10. README "The style-transfer baseline and the enhancement weight μ (`mu_ssim`) were set on the development photos." **Needs a team answer** (T4, T5). Its wording must follow R-03 and R-06.
11. README "`python -m src.freeze_evidence --verify` currently reports three files changed since `FREEZE.json` (…); all three match the later record `FREEZE_after_review_fixes.json`." **Change**: add "with the real weights in place". With LFS pointers, the `.pt` files are flagged too.
12. README "Part 1's test split (3669 images) is never used for training or tuning. It is scored only after a model and its settings are fixed: once for each saved model, and by the open-set calibration script for §1.5." **OK**
13. README comments "paints and scores the 20 photos" and "compares today's files with FREEZE.json". **OK**

**R-32** (end of §1.3)
1. "**Limitation.** The baseline used fixed settings (standard augmentation, label smoothing 0.05), while the fine-tuned model's settings were chosen by 30 Optuna trials and use light augmentation and no label smoothing." **OK**
2. "In the search, the completed trials with light augmentation averaged 0.7 points higher validation accuracy than the completed ones with standard augmentation (92.83% against 92.11%; 9 and 4 trials)." **Change**: keep it and add "The two groups are not matched: the four standard trials are the search's first four, which Optuna draws at random and never prunes, and all of them used label smoothing 0.1, so this is a hint rather than a controlled comparison."
3. "So part of the measured gain may come from these settings rather than from unfreezing layer4." **OK**
4. "A baseline trained with the same augmentation would separate the two. We did not run it." **Change**: say "the same augmentation and label smoothing", since smoothing differs too.

**R-40** (Part 2, style-loss bullet)
1. "The mean squared error then averages over the C×C entries of the Gram matrix." **OK**
2. "Compared with the per-layer loss in Gatys et al. (and the lecture), each layer's term here therefore carries an extra factor 4/C², so relative to that formula the 512-channel layers are down-weighted 64 times more than `conv1_1`." **Change**, for plain English only: "…carries an extra factor 4/C². So, compared with that formula, the two 512-channel layers (`conv4_1`, `conv5_1`) get 64 times less weight than `conv1_1`, which has 64 channels." The maths is correct either way.
3. "We did not measure the actual per-layer loss sizes." **OK**
4. "This is part of the frozen method." **OK**

**R-59** (Part 4 table)
1. "…returns the species/breed hierarchy and the five most likely breeds with their probabilities…" **OK**

**R-31** (§1.5)
1. "The threshold is set so that 95% of *validation* pet photos are accepted." **OK**
2. "The threshold file was regenerated once, after the Part 2 evaluation, to take an actual validation score as the threshold (`method="lower"`)." **Change, or a team answer (T2).** Suggested: "The threshold file `ood.json` changed after the Part 2 evaluation (between the last two freeze records). The current file takes an actual validation score as the threshold (`method="lower"`)." Keep "once" and the purpose only if the team confirms them.
3. "The regeneration also re-scored the 20 personal photos, which played no part in either version's choice." **Change** to "The regeneration also re-scored the 20 personal photos; the script scores them only after the score and threshold are fixed." That drops the claim about the unsaved earlier run.
4. "The rule picks the score with the highest AUROC on the selection data, so it uses no held-out data." **Change**, for plain English: "on the selection data (validation pets against Places365 subset A)".
5. "`energy_breed` would have given a lower false-accept rate on the calibration data at this operating point (1.4% against 2.2%), but a slightly lower AUROC." **OK** (0.987 vs 0.990)
6. "On the test split the same threshold keeps only 92.4% of pet photos (279 of 3669 refused), below the 95% target." **OK**
7. "This is probably because the validation split also picked the epoch and the model, so its pets look slightly more confident than unseen ones, and a threshold set there is a little too strict." **OK as a hedged guess**. It is flagged because it uses "probably because". May decides whether to keep a hypothesis.
8. "This is the extension's main cost." **OK** (a judgement)
9. "Both held-out sources are far from pets (scenes and flowers)." **OK**
10. "Apart from the parrot photos among the personal photos below, which are checked only qualitatively, we did not test other animals, which are the most likely false accepts in practice." **Change**, minor: "…which are probably the most likely false accepts", since that part is unmeasured.
11. "…a threshold that keeps 95% of validation pet photographs (92.4% on test) necessarily rejects some cluttered ones." **OK**
12. Missing on purpose: "The earlier file was not kept, so we cannot show that the earlier run drew the same Places365 subsets." **Needs a team answer** (T2).

**R-12** (§3.5)
1. "…each held-out split's queries were partitioned by whether a query shares a content word with any tag of its own relevant paintings" plus the table with both splits. **OK**
2. "On the `final` split the gain is **+0.1187** on queries that share a tag word and **-0.0104** on queries that do not." **OK**
3. "This split does not isolate the tag blend." **OK**
4. "Prompt ensembling alone, which never sees the tags, shows the same pattern on the same queries (+0.0691 against -0.0172)." **OK**
5. "The tag blend's own step on top of ensembling is +0.0495 on tag-word queries and +0.0068 on the others, which fits the lexical-overlap concern." **OK**
6. "But the two groups also differ in difficulty: raw CLIP scores 0.6552 on the tag-word queries and 0.8063 on the others." **OK**
7. "Split at raw CLIP's median instead (harder half first), ensembling gains +0.0659 against -0.0053, and the tag blend's own step +0.0582 against +0.0023." **OK**. Optional: "(10 queries each)".
8. "On the `test` split the chosen configuration shows no gain in either group (-0.0074, n = 16; -0.0314, n = 4)." **OK**
9. "With twenty queries per split, the data cannot tell a lexical-overlap effect from a difficulty effect, and neither component's overall gain is resolved (§3.4)." **Change**: "…and for neither component does the 95% interval of its overall gain exclude zero (§3.4)."
10. "The frozen configuration was not changed in response to this analysis." **OK**. `curator.pt` is identical in every FREEZE record.
11. "A future version should either drop the tag blend or validate it against judgments written without the tags in view." **OK**
12. Kept from the draft: "The relevance judgments were written while the gallery tags were visible…" **Needs a team answer** (P3-05).

**R-07** (§3.2–3.4, §3.6, figure, README)
1. Role column: dev "develop and select (see §3.3 for how)", final "main held-out split". **OK**
2. Column headers "dev nDCG@5 (5-fold CV if trained, else dev mean)", "s.d. across 5 folds" and tag blend "1 (picked from 6 values)". **OK**
3. "The first version of this experiment selected the improvement by its score **on the development queries**. That picked the 512-parameter diagonal head." **Needs a team answer** (T12). It is kept from the draft.
4. "The first version's results were not saved." **OK**
5. "In the saved run, a head of the same design refitted on all 20 development queries scores nDCG@5 0.9752 on those queries, but 0.7731 under 5-fold cross-validation." **OK**
6. "It does not beat raw CLIP on the `final` split either, where it was scored for the ablation only: 0.7154 against 0.7232 (component table, §3.4)." **Change**: "either" points to a comparison the text never makes. Suggested: "Under cross-validation it also scores below raw CLIP (0.7731 against 0.7745), and on the `final` split, where it was scored for the ablation only, it scores 0.7154 against 0.7232 (§3.4)." The 0.7745 is `dev_cv.baseline`.
7. "Selection now uses **5-fold cross-validation inside the development split**, which scores every *trained* configuration (the fusion ranker and the head) only on development queries it was not fitted on." **OK**
8. "Configurations with nothing to train (raw CLIP, prompt ensembling and each tag weight) are simply averaged over all 20 development queries." **OK**
9. "Two settings were then picked as the best of these same scores: the tag weight (best of 6) and the fusion ranker's weight decay (best of 5), so those two scores are slightly optimistic." **Change**: drop "slightly", because the size was never measured. Write "so those two scores are optimistic".
10. "Because the first held-out split had already been used once to *detect* this problem, a third split of 20 new queries was added as a further test set." **Needs a team answer** (T12). Neutral form until then: "A third split of 20 new queries was added as a further test set."
11. "The `test` split is reported for transparency, but it is not a clean estimate, because it was used to detect the problem." **Needs a team answer** (T12). Neutral form: "The `test` split is reported for transparency; `eval/feature_b_queries.json` records that it was first scored under the earlier protocol, so it is not a clean estimate."
12. "The `final` split is the main result." **OK**
13. "In the run that produced these numbers, the configuration was chosen before either held-out split was scored." **OK**. This is the code order in `run_feature_b.py`.
14. "In the same run, the other 4 candidates were also scored on `final`, for the ablation table only." **OK**
15. Caption "Development scores (5-fold CV if trained, else dev mean) against held-out `final` scores. The star is the in-sample fit of the 512-parameter head in the saved run." **OK**
16. §3.4 "…selected by the highest development nDCG@5 (see §3.3)." **OK**
17. §3.4 `test` role "reported for transparency — already used once to detect the selection problem". **Needs a team answer** (T12, "once"). Neutral form: "reported for transparency; first scored under the earlier protocol".
18. §3.4 `final` role "main held-out result". **OK**
19. §3.6 "**How the tag weight was chosen.** The tag weight 0.1 is the best of 6 values on the same 20 development queries it is scored on, and weight 0 is plain prompt ensembling, so the tag blend could not score below ensembling in this comparison. Its development advantage over ensembling is small (0.7893 against 0.7818) and comes from a best-of-6 pick, so it is not evidence that the tag blend helps. The configuration stays frozen; this is a limitation of the selection, not a result." **OK**
20. Figure labels "diagonal head, in-sample dev fit (saved run)" and "dev (5-fold CV if trained, else dev mean)", with the legend outside the axes. **OK**
21. README "The single tag weight has nothing to train and is picked on all 20 dev queries." **OK**
22. README "`reports/feature_b_results.json` records the head's in-sample versus cross-validated gap; the `about` note in `eval/feature_b_queries.json` and report §3.3 explain why a third split exists." **Needs a team answer** (T12, P3-05). The frozen `about` note repeats "written by a human … BEFORE any CLIP model was run" and "never-before-scored". Until the team confirms, point to §3.3 only.
