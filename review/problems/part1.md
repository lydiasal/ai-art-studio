# Part 1 problems: Smart Subject Analyzer

Stage 2 ("Check"), Part 1 reviewer, 15 Dec 2026. Branch `review`, compared with tag `draft`.

**Scope.** Report §1.1–1.5 (`reports/REPORT.md:1-212`, built by `src/build_report.py:84-463`), the Part 1 code (`src/models.py`, `train_analyzer.py`, `tune_analyzer.py`, `calibrate_ood.py`, `data_pets.py`, `analysis_part1.py`, and the Part 1 figures in `build_figures.py`), the Part 1 result JSON, README / `run_all.sh`, and Part 1's share of the assignment and CHECKLIST.

**Inputs not available here.** Real weights and test logits (LFS pointers only), `data/` (Oxford-IIIT Pet, Places365, Flowers102, `pets_splits.json`, `optuna_analyzer.db`), `wandb/`, `eval/content20/`. torch is not installed. Anything that needs one of these says **not checked** and names the input.

**Check scripts** (all read-only, python3, no torch, no network; run from the repo root with `.` as the argument):

| Script | What it shows |
|---|---|
| `review/checks/part1_optuna_states.py` | real trial states, ties at the best value, light vs standard augmentation, search vs retrain schedule |
| `review/checks/part1_dhash_buckets.py` | share of distance-4 hash pairs the bucket shortcut never compares |
| `review/checks/part1_gain_share.py` | net gain by ImageNet group, mapping sensitivity, McNemar recomputed, which model the per-class figure shows |
| `review/checks/part1_report_vs_sources.py` | report sentences against configs, JSON, engine keys, FREEZE records, figure sources, reproduction commands |

**Frozen, never changed by any fix below:** the `.pt` files, `student/checkpoints/*.json` (including `ood.json`), the results JSON in `reports/`, and the FREEZE records. Every report-text fix goes into `src/build_report.py`, never `REPORT.md` or the PDF.

**Summary:** 24 problems. 7 must fix, 10 should fix, 7 nice to have. By fix type: 15 mechanical, 6 limitation, 3 team only, 0 changes results.

---

## Must fix

### P1-01
- **Title:** The species head is not a "second rejection signal". That claim is the report's main reason for shipping the hierarchical model.
- **Severity:** must fix
- **Fix type:** mechanical (remove the false claim). The team confirms the real reason for shipping the hierarchical model.
- **Location:** `src/build_report.py:230-233` (→ REPORT.md:68), `:363-364` (→ REPORT.md:159), `:377-382` (→ REPORT.md:169); also EXPLAINER.md:321 (see P1-16)
- **Evidence:** `part1_report_vs_sources.py` §C: `ood.json score = 'maxlogit_breed'`, and `calibrate_ood.py:76` computes it from `breed_logits` only. `engine.py:344-345` uses the same breed-only score. `ood_calibration.json` `selection`: `msp_species` AUROC 0.9845 / FPR 4.0% and `hierarchy_prod` 0.9885 / 8.6% both lose to `maxlogit_breed` 0.9901 / 2.2%. The table that REPORT.md:169 says "shows" the second opinion working shows the opposite.
- **Why it matters:** This is the stated reason for (a) shipping a model that is 0.57 points worse on test, and (b) joining the two extensions. Any examiner who reads the score table sees the contradiction. It is also an obvious defense question.
- **Exact fix (`src/build_report.py`):**
  - :230-233, replace "because the species level and the second rejection signal are worth the … point of breed accuracy they cost." with: "because it adds the species level to the app's answer, and the open-set threshold in §1.5 was calibrated on this model. It costs {0.57} points of test breed accuracy against the flat model."
  - :363-364, replace "The auxiliary species loss costs some breed accuracy; what it buys is the species level in the UI and a second confidence signal for rejection." with the P1-12 sentence plus: "What it adds is the species level in the app's answer. The rejection rule does not use it (see below)."
  - :377-382, replace "It earns it as a second opinion for rejection, which is what the table below shows." with: "We also tested it as a second opinion for rejection. The two scores that use it, `msp_species` and `hierarchy_prod`, had lower AUROC on the selection data than max-logit (0.9845 and 0.9885 against 0.9901), so the shipped rule uses the breed head only. In this project the species head adds only the species label in the app."
  - Keep :405-408 (why the two hierarchy scores were *included*). It is true as a reason for testing them.
- **Status:** checked
- **Stage 1 claim IDs:** #33, #56, #58, #107

### P1-02
- **Title:** The per-class figure and the confusion figure show the hierarchical model, but the report presents them as the flat fine-tuned comparison. Their numbers contradict the table right above them.
- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_figures.py:128-182` (`per_class_delta`; line 130 loads `analyzer_final_test_logits.pt`). Shown at REPORT.md:103-108.
- **Evidence:** `part1_gain_share.py` §5. The table (from `part1_analysis.json`, flat model) gives Birman +18.0 pt, Staffordshire +10.1 pt and Beagle −8.0 pt. `part1_analysis_hierarchical.json` gives +13.0, +3.4 and −5.0, which are the bar lengths in `reports/figures/part1_per_class_delta.png` (Birman ≈ +0.13). `analysis_part1.py:141` defaults to `analyzer_finetune`. The figure does not. Second defect in the same function: in `part1_confusion_crops.png` the colour bar is drawn on top of the right panel. `fig.colorbar(im, ax=axes)` at :181 fights `figure.autolayout: True` (:27).
- **Why it matters:** A figure that disagrees with its own table looks like an error in the results, and the captions say "from freezing to fine-tuning". The overlapping colour bar hides part of the data.
- **Exact fix:** `src/build_figures.py:130`: change `analyzer_final_test_logits.pt` to `analyzer_finetune_test_logits.pt`. `:166`: change `plt.subplots(1, 2, figsize=(10, 4.6))` to `plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")`. Then the daily rebuild PR reruns `python -m src.build_figures` (safe to rerun: it writes only `reports/figures/`) on the inputs machine.
- **Status:** checked (the mismatch). Regenerating the figure is not checked (needs: `analyzer_baseline_test_logits.pt`, `analyzer_finetune_test_logits.pt`, `data/pets_splits.json`).
- **Stage 1 claim IDs:** none (new)

### P1-03
- **Title:** "Essentially all of the benefit" comes from non-ImageNet breeds: it is 77%, and the split depends on two hand-made mapping choices.
- **Severity:** must fix
- **Fix type:** mechanical (the team confirms the mapping; see P1-14)
- **Location:** `src/build_report.py:287-298` (→ REPORT.md:87); EXPLAINER.md:70 (see P1-16)
- **Evidence:** `part1_gain_share.py` §1–3:
  - The net extra correct images are +15 for breeds with an ImageNet class and +49 without, so the share is 49/64 = **77%**. The total of 64 matches McNemar (151 − 87).
  - 3 of the 5 largest gains are ImageNet breeds: Staffordshire +10.1, Egyptian Mau +8.2, Wheaten +8.0.
  - If the two debatable mappings (`analysis_part1.py:43` American Pit Bull Terrier → "American Staffordshire terrier", `:52` Egyptian Mau → "Egyptian cat") move to "no class", the split becomes +0 vs +64.
- **Why it matters:** "Essentially all" is contradicted by the table directly below it. The good finding only stays credible if it is stated at its real size. The sensitivity to two judgement calls is a likely defense question.
- **Exact fix (`src/build_report.py:294-298`):** replace "Essentially all of the benefit comes from … breeds ImageNet already knows." with: "Most of the benefit comes from the breeds the pretrained network had never been asked to separate: 49 of the 64 net extra correct test images (77%), although 3 of the 5 largest per-class gains are ImageNet breeds. This split rests on a hand-made breed-to-class mapping with two judgement calls (American Pit Bull Terrier → 'American Staffordshire terrier', Egyptian Mau → 'Egyptian cat'). Counting those two as 'no class' would put all 64 in the no-class group. Two thirds of the test set is made of breeds ImageNet already has, which is why the average gain is modest." Compute 49, 64 and the share in code from `per_class` (delta × n), not as typed numbers.
- **Status:** checked
- **Stage 1 claim IDs:** #41, #88 (EXPLAINER wording in P1-16), #42

### P1-04
- **Title:** "30 completed, 17 pruned": only 13 trials completed. The Optuna figure also plots each pruned trial twice.
- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:327-328` (→ REPORT.md:129); the cause is `src/tune_analyzer.py:119` (`n_completed` counts trials with a value); figure `src/build_figures.py:104-114`
- **Evidence:** `part1_optuna_states.py` §1: `states in trials[]: {'COMPLETE': 13, 'PRUNED': 17}`, `n_completed=30`, `trials with a non-null value: 30`. In the figure, `trials` (:104) includes the 17 pruned trials, which are drawn as dots at their last reported value *and* as grey crosses at the bottom (`reports/figures/part1_optuna.png`). "12 epochs each" is the maximum: early stopping (patience 4) ended completed trials at epochs 6–12 (`user_attrs.epoch`).
- **Why it matters:** 13 + 17 = 30, so "30 completed, 17 pruned" doesn't add up. A grader checking the search summary sees it at once, and it is a required item ("Summarize the Optuna search space, results").
- **Exact fix:** `src/build_report.py:327-328`: compute `completed = sum(t["state"] == "COMPLETE" for t in optuna["trials"])` and print "**Budget.** 30 trials of at most 12 epochs (early stopping after 4 epochs without improvement); 13 ran to the end and 17 were stopped early by the median pruner." `src/build_figures.py:104`: plot only `state == "COMPLETE"` trials as dots, and the pruned ones as crosses at their own last value (`t["value"]`), labelled "pruned (last value before stopping)". Leave `optuna_analyzer.json` unchanged (frozen evidence). Leave `tune_analyzer.py:119` as is and only add a comment (see P1-20).
- **Status:** checked
- **Stage 1 claim IDs:** #48, #47 (wording)

### P1-05
- **Title:** The transforms paragraph describes the baseline's augmentation, not the final models'. It also gives the evaluation resize as 256 px, but it is 255.
- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:165-171` (→ REPORT.md:35)
- **Evidence:** `part1_report_vs_sources.py` §A. The baseline used `aug = standard`, but `analyzer_finetune` and `analyzer_final` used `aug = light`. `data_pets.py:208, :212` add colour jitter, rotation and random erasing only for "standard". `int(224 * 1.14) = 255` (`data_pets.py:196`).
- **Why it matters:** §1.1 must describe the transformations of the models compared. As written, it is wrong for both fine-tuned models, including the app's model. A grader who opens `data_pets.py` sees it.
- **Exact fix (`src/build_report.py:165-171`):** "**Transforms.** Training, both strengths: random resized crop to 224 px (scale 0.65–1.0) and horizontal flip. The 'standard' strength adds colour jitter (0.25, 0.25, 0.25, 0.04), ±12° rotation and random erasing (p = 0.25). The frozen baseline used 'standard'. Optuna searched the strength, chose 'light' (crop and flip only), and both fine-tuned models use it. Evaluation: resize the short side to 255 px (224 × 1.14), centre crop 224 px, ImageNet normalisation." Read the strength per model from `config.aug` instead of typing it.
- **Status:** checked
- **Stage 1 claim IDs:** #15, #16, #17

### P1-06
- **Title:** The duplicate check is weaker than claimed, and the test split was never compared with train/validation.
- **Severity:** must fix
- **Fix type:** limitation (the split is frozen; changing the grouping means retraining). The wording and a read-only check are allowed.
- **Location:** `src/build_report.py:153-164` (→ REPORT.md:33); `src/data_pets.py:71-85` (bucket shortcut, false comment at :75), `:127` (only trainval hashed); `tests/run_tests.py:467-474`
- **Evidence:** `part1_dhash_buckets.py`:
  - a constructed pair has `hamming = 4, shares a bucket = False`;
  - `distance 4: 65536/635376 = 0.1031 of pairs never compared`; distances 0–3 are always compared (pigeonhole);
  - Monte Carlo: 0.1025;
  - with 5 blocks, all pairs at distance ≤ 4 would share a block.

  Buckets with more than 400 members are skipped (:78). The only "duplicate" test uses two toy hashes, not the real split (`part1_report_vs_sources.py` §K). Test images are never hashed (:127), so trainval–test near-duplicates were never looked for. The plan's Stage 2 asks for exactly this check.
- **Why it matters:** The assignment requires that duplicates and related versions stay in one split, and the report says "no near-duplicate pair straddles the train/validation boundary", which the code does not guarantee. It says nothing about test. Duplicates in test would inflate both models' test scores.
- **Exact fix:**
  1. `src/build_report.py:156-163`, new text: "every training/validation image was fingerprinted with an 8×8 difference hash, and pairs within a Hamming distance of 4 that share at least one 16-bit block of the hash were merged into groups with union-find. That found **11 groups covering 23 images**, and splitting is done over groups. The block shortcut compares every pair up to distance 3 but misses about 10% of pairs at exactly distance 4, and the official test split was not included in this check." Then add the result of item 2 as one sentence.
  2. On the inputs machine, run a fresh read-only script (`review/checks/part1_dups_all_splits.py`, to be written there) that hashes all 7,349 images and compares every pair across train, val and test with no bucket shortcut. Report the number of cross-split pairs at distance ≤ 4. If there are any, state them as a limitation. No re-split.
  3. Rename the toy test (P1-20).
- **Status:** checked (the code gap and the share of missed pairs). The real number of missed or cross-split pairs is not checked (needs: `data/oxford_pet/`, `data/pets_splits.json`).
- **Stage 1 claim IDs:** #9, #10, #11, #12, #13, #94, #103

### P1-07
- **Title:** The held-out data claims are too strong. The test split is not "used once", and the 20 photos are not "read by exactly one script".
- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:162-163` (→ REPORT.md:33 "is used once"); `README.md:111-112`, `:118-119`; `src/build_report.py:230-233` (the test gap is used to justify the app's model)
- **Evidence:** `part1_report_vs_sources.py` §D:
  - The test split is scored by `train_analyzer.py:250-251` for each of the 3 saved models, and again by `calibrate_ood.py:194` for the open-set report.
  - `eval/content20/` is read by `calibrate_ood.py:47, :256`, and also by `style_classifier.py:53`, `preference_study.py:77` and `run_eval20.py:38`.

  None of these uses tunes anything on the test set or the photos.
- **Why it matters:** These sentences are easy to falsify, and staff say they grade the process. Getting the protocol statements exactly right is cheap and protects the much stronger true claim (no tuning on test).
- **Exact fix:**
  - `src/build_report.py:162-163`: "The official `test` split is left exactly as published. It is never used for training, tuning or choosing settings. It is scored once per saved model (baseline, flat and hierarchical fine-tuned) and once more for the open-set report in §1.5."
  - `README.md:118-119`: "**Part 1's test split** (3669 images) is never used for training or tuning. It is scored once for each saved model and once for the open-set report."
  - `README.md:111-112`: "The 20 photos live in `eval/content20/`. They are used for the Part 2 evaluation only by `src/run_eval20.py`. `src/calibrate_ood.py` also scores them with the Part 1 analyzer, after its score and threshold are fixed, for the qualitative check in §1.5." (Other readers of the folder: see the app reviewer.)
  - In P1-01's new :230-233 text, the 0.57-point test gap is stated as a cost, not as the reason for the choice.
- **Status:** checked
- **Stage 1 claim IDs:** #14, #80, #81

---

## Should fix

### P1-08
- **Title:** The report never describes how the models were trained: loss, optimiser, schedule, epochs, early stopping, the baseline's own settings, or the hierarchical loss.
- **Severity:** should fix
- **Fix type:** mechanical (every value is in the result JSON `config`)
- **Location:** `src/build_report.py:175-186` (§1.2), `:357-365` (§1.5)
- **Evidence:** `part1_report_vs_sources.py` §I. Part 1 of REPORT.md does not mention AdamW, cosine, early stopping, patience, 0.3 (the species loss weight), 15/18 epochs or cross-entropy. Configs:
  - baseline: head_lr 0.003, 15 epochs, dropout 0.2, label smoothing 0.05, aug standard, weight decay 1e-4, patience 5.
  - retrained fine-tuned models: 18 epochs and patience 6, against the search's 12 epochs and patience 4 (`part1_optuna_states.py` §4).
  - the hierarchical model: the flat search's best settings plus `species_loss_weight 0.3` (`train_analyzer.py:50, :200-201`), with no separate search (`tune_analyzer.py:106-111`).
- **Why it matters:** The assignment asks to describe the "model" and the selected hyperparameters, and to explain how the extension was implemented. Without the baseline's settings, a reader can't judge whether the comparison is fair (P1-09). The defense will ask "how was the hierarchical model trained?"
- **Exact fix:** after the bullet list at `src/build_report.py:186`, add a table built from `base/fine/final["config"]` with these rows: trained part (head / layer4 + head / layer4 + both heads), head (dropout + linear), epochs (max) and patience, head lr / backbone lr, batch size, weight decay, dropout, label smoothing, augmentation, loss. Add one sentence above it: "All models use cross-entropy, AdamW, one warm-up epoch then a cosine schedule, and keep the epoch with the best validation accuracy (early stopping). The two retrained models ran up to 18 epochs with patience 6, longer than the 12-epoch search trials. The hierarchical model reuses the flat model's best settings and adds a species cross-entropy term with weight 0.3; it was not tuned separately." In §1.5 (:357), add: "It shares the backbone and adds a second linear head for cat/dog, trained jointly with loss = breed CE + 0.3 × species CE."
- **Status:** checked
- **Stage 1 claim IDs:** #98 (note), #22

### P1-09
- **Title:** The baseline vs fine-tuned comparison mixes unfreezing with different, untuned training settings.
- **Severity:** should fix
- **Fix type:** limitation (fixing it would need a tuned or light-augmentation baseline, i.e. retraining)
- **Location:** `src/train_analyzer.py:280-282` (baseline preset); report §1.2/§1.3 (`src/build_report.py:175-260`)
- **Evidence:** `part1_optuna_states.py` §3:
  - The baseline is untuned, with aug standard and label smoothing 0.05; the fine-tuned model got 30 Optuna trials and uses aug light and smoothing 0.0.
  - Among completed fine-tuning trials, light averages 0.9283 and standard 0.9211 on validation.
  - Trials 1 and 2 (standard aug, fine-tuned) score *below* the frozen baseline's 0.9187.

  So part of the +1.8 pt test gain may come from the augmentation and tuning, not from unfreezing. Course context: Tutorial 6 (notes ch05 §8b) used this dataset and backbone and found "fine-tuning adds little".
- **Why it matters:** "Is your comparison fair?" is the obvious examiner question. Saying the limitation yourself scores better than having it pointed out.
- **Exact fix (limitation wording, add at the end of §1.3, `src/build_report.py` after :318):** "**Limitation.** The baseline used fixed settings (standard augmentation, label smoothing 0.05), while the fine-tuned model's settings were chosen by 30 Optuna trials and use light augmentation and no smoothing. In the search, light-augmentation trials averaged 0.7 points higher validation accuracy than standard ones, so part of the measured gain may come from these settings rather than from unfreezing layer4. A baseline trained with the same augmentation would separate the two. We did not run it."
- **Status:** checked
- **Stage 1 claim IDs:** none directly (Stage 1 summary "defense risk" item 6)

### P1-10
- **Title:** The rejection threshold keeps 92.4% of test pets, not 95%. This, and the score-selection rule, are not discussed.
- **Severity:** should fix
- **Fix type:** limitation (the threshold is frozen; wording only)
- **Location:** `src/build_report.py:391-392` (→ REPORT.md:171 "set to keep 95% of genuine pet photos"), `:414-427` (→ REPORT.md:183-191), `:456-458` ("keeps 95% of clean pet photographs")
- **Evidence:** `part1_report_vs_sources.py` §F:
  - The validation TPR is 0.951 for every score, but the held-out (test) TPR is 0.9240, so **279 of 3669 genuine test pet photos are refused**.
  - The rule is the highest validation AUROC (`calibrate_ood.py:220`), and the report doesn't state it ("report states the rule? NOT FOUND").
  - At the operating point, energy has a lower FPR than the selected max-logit (1.4% vs 2.2%).
  - Likely cause: the validation split was also used for early stopping and model choice, so the validation pets' scores are a little higher than the test pets' (the validation accuracy is 92.8% against 89.9% on test).
- **Why it matters:** The assignment asks to "discuss where it succeeded or failed". About 1 in 13 real pet photos refused is the extension's main cost. Graders will see 92.4% next to "95%".
- **Exact fix:**
  - :391-392: "The threshold is set so that 95% of *validation* pet photos are accepted."
  - After the "Selected" line (:415), add: "The rule, fixed before any held-out data was scored, is the highest AUROC on the selection data (`calibrate_ood.py:220`). Energy would have given a lower false-accept rate at this operating point (1.4% vs 2.2%), but a slightly lower AUROC."
  - After the held-out table (:420), add: "On the test split the same threshold keeps only 92.4% of pet photos (279 of 3669 refused), below the 95% target. The validation split was also used to pick the epoch and the model, so its pets look slightly more confident than unseen ones, and a threshold set there is a little too strict. This is the extension's main cost."
  - :456-458: "keeps 95% of validation pet photographs (92.4% on test)".
- **Status:** checked
- **Stage 1 claim IDs:** #60, #59

### P1-11
- **Title:** `ood.json` was re-derived after the Part 2 evaluation, so the 20 photos had already been scored, and §1.5 doesn't say so. The old file is lost, and the new keys broke the app's rejection message.
- **Severity:** should fix
- **Fix type:** limitation (frozen file; wording only). The engine display fix belongs to the app reviewer.
- **Location:** `src/build_report.py:386-393` (§1.5 protocol); `REPORT.md:399` (the only mention, in Part 2 §2.6); `student/engine.py:225, :309-310`
- **Evidence:**
  - `part1_report_vs_sources.py` §G: `ood.json` has sha256 `1ffd518414d4`, 299 B in `FREEZE.json`, `FREEZE_before_eval*.json` and `FREEZE_after_analysis.json`, but `e34230bdc036`, 332 B in `FREEZE_after_review_fixes.json` and now.
  - The current keys are `tpr_at_threshold_on_validation` / `fpr_at_threshold_on_calibration_ood`, while the engine reads `tpr_at_threshold` / `fpr_at_threshold` (so a rejected photo shows "TPR nan%"). The model card says "MSP <" for a max-logit score.
  - `calibrate_ood.py:255-262` scores `eval/content20/` on every run, so the re-run scored the 20 photos again.
  - Since `method="lower"` gives a threshold no higher than the interpolated one, the old threshold was at least 2.9824. So content_14 (2.831) was rejected under both versions. content_19's outcome and whether the score choice changed cannot be shown without the old file.
- **Why it matters:** A frozen file changed after the evaluation, and Part 1 does not say so. Even if harmless, an examiner who diffs the FREEZE records will ask. The broken display is visible in the UI demo.
- **Exact fix:** after the protocol paragraph at `src/build_report.py:393`, add: "The threshold file was regenerated once, after the Part 2 evaluation: the quantile rule was changed to take an actual validation score (`method="lower"`), because interpolation had left the validation acceptance rate just under 95%. The score choice rule and the data were unchanged; the earlier file was not kept. The regeneration re-scored the 20 personal photos below, which played no part in either version's choice." Engine: hand to the app reviewer (read the `_on_validation` / `_on_calibration_ood` keys; say "max-logit" instead of "MSP").
- **Status:** checked (the hashes, keys and display bug in code). Not checked whether the old file chose the same score or gave the same photo outcomes (needs: the old 299-byte `ood.json` from the training machine or a backup). The on-screen nan is not checked (needs: real weights and the app).
- **Stage 1 claim IDs:** #109 (side finding), app side findings (nan%, "MSP")

### P1-12
- **Title:** "The auxiliary species loss costs some breed accuracy" is a causal claim with no evidence behind it.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:362-364` (→ REPORT.md:159); `:224-228` (→ REPORT.md:68, "validation prefers the flat model")
- **Evidence:** one run each, same seed. On validation the flat model leads by 0.9309 vs 0.9282 = 2 images of 738 (`part1_optuna_states.py` §4; 1 image = 0.136 pt). On test it leads by 0.57 pt, about 21 images. No paired test between the two exists: `part1_analysis_hierarchical.json` compares the hierarchical model with the *baseline* only. "Breed accuracy when the species head is wrong: 52.6%" (REPORT.md:167) rests on 19 images.
- **Why it matters:** A gap this small can be noise. Saying "costs" invites "how do you know?", and the team has no answer.
- **Exact fix:**
  - :362-364: "…a little below the flat fine-tuned model (0.57 points, about 21 test images; one run of each, so we cannot say whether the species loss causes the gap)."
  - :226-228: "Validation prefers the flat model by 2 of 738 images (93.1% vs 92.8%); we followed the rule and use the flat model in the graded comparison."
  - Species table row (:375-376): add "(19 images)".
  - Cheap win 1 gives the missing paired test.
- **Status:** checked (the sizes). The paired flat-vs-hierarchical test is not checked (needs: `analyzer_finetune_test_logits.pt`, `analyzer_final_test_logits.pt`).
- **Stage 1 claim IDs:** #55, #57, #31

### P1-13
- **Title:** The W&B evidence can't be verified, and the report has no dashboard link or W&B chart.
- **Severity:** should fix
- **Fix type:** team only (needs the `wandb/` runs and an account decision)
- **Location:** `src/build_report.py:202-214` (→ REPORT.md:56); `README.md:71`, `run_all.sh:8` ("run `wandb login` first")
- **Evidence:**
  - "34 runs in total" is counted from `wandb/offline-run-*` at build time (:202), and `wandb/` is git-ignored and not here. A rebuild without it silently drops the number.
  - "synced to the dashboard" has no link anywhere in the repo.
  - "recorded with `WANDB_MODE=offline` so that no credential was ever handled" contradicts README's "run `wandb login` first".
  - The curves in the report are re-plots of `history` from the result JSON (`build_figures.py:49-71`), not W&B output.
- **Why it matters:** The assignment says to log the config and the training and validation metrics of both models in W&B, and to "Include W&B training and validation curves for both models". If the runs or the sync don't exist, the sentence is false. If they do, a link or a screenshot is cheap proof.
- **Exact fix:** On the inputs machine, the team counts `wandb/offline-run-*` and checks that it holds the baseline, the 30 trials and both retrains. Then either (a) `wandb sync`, add the project link and one W&B screenshot of the baseline and fine-tuned curves to §1.2, or (b) replace :209-211 with "The runs were recorded offline (`WANDB_MODE=offline`) and are kept in `wandb/`; the curves below are re-plotted from the same per-epoch records." In both cases, make README:71 match what was actually done.
- **Status:** not checked (needs: `wandb/`)
- **Stage 1 claim IDs:** #26, #27, #28, #29, #30

### P1-14
- **Title:** The team must own the "why" claims: why this dataset (Tutorial 6 used the same one), the Birman/Ragdoll rationale, and the hand-made ImageNet mapping.
- **Severity:** should fix
- **Fix type:** team only
- **Location:** `src/build_report.py:137-145` (→ REPORT.md:25); `src/analysis_part1.py:36-78` ("Reviewed by hand"); EXPLAINER.md:48-49
- **Evidence:**
  - notes `ch05 - CNN Architectures.md:184-206`: Tutorial 6 uses Oxford-IIIT Pet with ResNet-18 and concludes "Fine-tuning adds little over transfer learning here because ImageNet features already fit pets". The report doesn't mention this.
  - Who reviewed the mapping is unknown. Its two judgement calls decide the §1.3 conclusion (`part1_gain_share.py` §3: +15/+49 becomes +0/+64).
  - Birman → Ragdoll is the second-largest baseline confusion (23, `part1_analysis.json` top_confusions), so the data supports "hard". Who chose the dataset, and why, is for the team.
- **Why it matters:** The defense grades "understanding the process and the work you did". "Why this dataset, when the tutorial already did it?" is close to certain, and the mapping drives a headline conclusion.
- **Exact fix:** The team writes down who chose the dataset and who checked the mapping (into the "who did what" timeline). Suggested report sentence after :145, to be approved by May: "Tutorial 6 used the same dataset and backbone and found that fine-tuning adds little; we kept it because the baseline is not near perfect (91.9% validation) and because §1.3 measures *where* fine-tuning helps." The team either confirms the two mapping calls or states them as the sensitivity in P1-03.
- **Status:** not checked (needs: the team)
- **Stage 1 claim IDs:** #5, #38, #85, #87

### P1-15
- **Title:** Reproduction gaps: some Part 1 outputs have no command, the split file isn't in the repo, the run order changes the open-set data, and the "git-ignored" claim is false.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `README.md:22, :32, :74-81`; `run_all.sh:44, :47, :52`; `src/build_report.py:353`; `src/calibrate_ood.py:151-153, :165`
- **Evidence:** `part1_report_vs_sources.py` §K:
  - No command writes `reports/part1_analysis_hierarchical.json`, which the report reads (:353). README doesn't list `analysis_part1` at all.
  - `data/pets_splits.json` is not in the repo (`False`). Without it the exact split can only be rebuilt by re-hashing, and the hash uses PIL's LANCZOS resize (`data_pets.py:49`), which may differ across Pillow versions.
  - `run_all.sh` runs `calibrate_ood` (line 44) before `build_dev_content` (line 52), which writes `data/dev_content_reserved.json` (`build_dev_content.py:95`). `calibrate_ood.py:151-156` excludes those indices when it draws Places subsets A/B, so a clean `./run_all.sh` draws different subsets from the reported re-derived run.
  - `calibrate_ood.py:165` downloads Flowers102 (`download=True`).
  - README:22 and :32 say the checkpoints are "not committed" / "git-ignored", but they are committed through LFS (`.gitattributes`) and `.gitignore` has no such entry.
- **Why it matters:** The submission is graded on process. A reader must be able to see which command made each result, and which images are in each split.
- **Exact fix:**
  - README after :81 and `run_all.sh` after :47: add `python -m src.analysis_part1` and `python -m src.analysis_part1 --finetuned analyzer_final --out reports/part1_analysis_hierarchical.json`.
  - Move the `calibrate_ood` step after `build_dev_content` in both files, with the comment "needs data/dev_content_reserved.json".
  - Note the Flowers102 download in README.
  - Copy `data/pets_splits.json` (indices only, no images) from the inputs machine into the submission, e.g. `reports/pets_splits.json`, and cite it in §1.1.
  - README:22 and :32: "committed through Git LFS (pointer files); the real weights are shared separately (drive link in the report)". Coordinate this with the app reviewer.
- **Status:** checked (the gaps). Copying the split file is not checked (needs: `data/pets_splits.json`).
- **Stage 1 claim IDs:** #77, #79

### P1-16
- **Title:** EXPLAINER.md repeats Part 1 errors and adds new ones. It must not go into the submission.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** EXPLAINER.md:35, :70-72, :85, :129, :131, :133, :148, :303, :321
- **Evidence:** Stage 1 claims file. "16.2% → 2.0%" appears in no result file (`ood_calibration.json`: 17.0% → 2.1% held out, 16.5% → 2.2% on calibration). "Nothing in `src/` is imported by the running app" is false (`engine.py:138`). "essentially all" is 77% (P1-03). "second rejection signal" is false (P1-01). "perceptual-hashes every image": trainval only. "no number … typed by hand": several are. "a Havanese — 79%" has no saved output.
- **Why it matters:** If the zip includes it, a grader reading it finds wrong numbers that contradict the report.
- **Exact fix:** Remove `EXPLAINER.md` from the submission zip (the plan already replaces it with `CODE_GUIDE.md`). If it is kept in the repo, add a first line: "Superseded by CODE_GUIDE.md; contains known errors."
- **Status:** checked
- **Stage 1 claim IDs:** #84, #88, #89, #90, #91, #92, #93, #94, #103, #107

### P1-17
- **Title:** The descriptions of the 20 personal photos in §1.5 are typed text, attached by score rank, with no saved source.
- **Severity:** should fix
- **Fix type:** team only
- **Location:** `src/build_report.py:436-459` (→ REPORT.md:198-205); `src/calibrate_ood.py:265`
- **Evidence:** `part1_report_vs_sources.py` §H:
  - "a small dog filling the frame" and "a person holding a cat…" are attached to `ranked[0]` / `ranked[1]` (:447-448), whatever those files show. Today these are content_19 (3.798) and content_14 (2.831).
  - "landscapes, buildings, people, a still life and three photographs of a parrot" is typed (:439-440).
  - `calibrate_ood.py:265` expects "~15 of 20" with a garbled reason, which does not match 19/20.
  - Which breed content_19 was given ("accepted and classified") is not saved anywhere.
  - The photos show people, so consent applies (plan, Stage 2).
- **Why it matters:** Only the team can confirm what the photos show. The text would silently go wrong if the photos or the scores changed, and an examiner may ask "what breed did it say?".
- **Exact fix:** The team looks at content_14 and content_19 (after the blind rating) and confirms or rewrites the two descriptions and the set summary. Key the descriptions by file name, not rank: replace the `ranked[0]` / `ranked[1]` tuple at :447-448 with `{"content_19.jpeg": "...", "content_14.jpeg": "..."}` looked up by `r["file"]`. Add the predicted breed of content_19 from an app screenshot. Confirm consent for every person shown.
- **Status:** not checked (needs: `eval/content20/`, the team)
- **Stage 1 claim IDs:** #70, #71, #73, #75

---

## Nice to have

### P1-18
- **Title:** The energy-score wording is wrong ("proportional"), and the OOD scores have no citations.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:401-405` (→ REPORT.md:173)
- **Evidence:** The negative energy, logsumexp of the logits, equals the log of the model's implicit unnormalised density only up to an additive constant (the log normaliser). That is not proportional. The only citation is a code comment (`calibrate_ood.py:15`, Liu et al. 2020). The report has none for MSP or max-logit. These methods are not from the course (CODE_GUIDE Part 1, file 4).
- **Why it matters:** It is a small theory error, in a section the assignment asks to explain ("the theoretical principles behind it"), and uncited methods look home-made.
- **Exact fix:** :402-405: "…keeps it in a smoother form; up to a constant it is the log of the unnormalised density that a softmax classifier implicitly assigns to the input (Liu et al., 2020), which is why it is used as an out-of-distribution score." Add citations: MSP (Hendrycks & Gimpel, 2017), max-logit (Hendrycks et al., 2022), energy (Liu et al., 2020).
- **Status:** checked
- **Stage 1 claim IDs:** #64

### P1-19
- **Title:** Ambiguous labels in Part 1 figures and tables.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:416-420` and `src/build_figures.py:199-209` ("baseline msp breed places subset b"); `src/build_figures.py:119-124` (Optuna right panel); `:49-71` (training curves); `src/build_report.py:190` ("fine-tuned + hierarchy (final)")
- **Evidence:**
  - "baseline msp breed" is the *hierarchical model's* MSP (`calibrate_ood.py:241-247`), not the frozen baseline of §1.2. In the figure it wraps to six lines (`part1_ood.png`).
  - The Optuna panel colours points by `unfreeze` but has no legend.
  - The loss panel is labelled "cross-entropy loss", but the baseline's loss includes label smoothing 0.05 and the hierarchical loss includes 0.3 × species CE (`train_analyzer.py:111-113, :167`), so the levels can't be compared across models.
  - The table calls the hierarchical model "(final)", while the text says the flat model is the selected final configuration.
- **Why it matters:** These labels can confuse a grader about which model is which.
- **Exact fix:**
  - Display key `baseline_msp_breed_places_subset_b` → "MSP, same model (Places B)".
  - Add `fig.colorbar(..., label="unfrozen stages")` or a two-entry legend.
  - Loss panel title: "Loss (baseline includes label smoothing; hierarchical includes the species term)".
  - Table label: "fine-tuned + hierarchy (app model, extension)".
- **Status:** checked
- **Stage 1 claim IDs:** none (new)

### P1-20
- **Title:** Misleading code comments, docstrings and a test name in the Part 1 code.
- **Severity:** nice to have
- **Fix type:** mechanical (comment-only edits; these scripts are never rerun)
- **Location and exact fix:**
  - `src/data_pets.py:75`: "any pair within 4 bits shares one" → "any pair within 3 bits shares one; about 10% of pairs at exactly 4 bits share none and are not compared".
  - `src/calibrate_ood.py:15`: "-logsumexp(logits), the energy score" → "logsumexp(logits), the negative energy (Liu et al., 2020)".
  - `src/calibrate_ood.py:265`: drop the "(expected ~15 of 20 …)" text.
  - `src/analysis_part1.py:3`: "88.7% to 93%" → "88.7% to 90.5% on test".
  - `src/tune_analyzer.py:119`: add the comment "counts PRUNED trials too (Optuna stores their last value); see the `state` field for the real count".
  - `tests/run_tests.py:467`: rename to `duplicate_groups_merges_identical_hashes`.
- **Evidence:** `part1_dhash_buckets.py`; `part1_optuna_states.py` §1; `part1_report_vs_sources.py` §H, §K; code at the lines above
- **Why it matters:** Graders and teammates read the code, and each of these misdescribes what it does.
- **Status:** checked
- **Stage 1 claim IDs:** #10 (comment), #48 (cause), #103

### P1-21
- **Title:** The app can show a species that contradicts the breed (cat → Beagle). This is not discussed.
- **Severity:** nice to have
- **Fix type:** limitation (changing the rule in `engine.py` would change the Part 1 behaviour; May decides)
- **Location:** `student/engine.py:281-290` (species from the species head, breed from the breed head, chosen independently)
- **Evidence:** `analyzer_final_result.json` test `hierarchy_consistency` 0.991, so the two heads disagree on 0.9% of test images, about 33. `engine.py` returns both levels without checking that they agree.
- **Why it matters:** Hierarchical classification is meant to give a consistent answer, and an examiner may test it live.
- **Exact fix:** Limitation wording after the species table (`src/build_report.py:382`): "The app takes the species from the species head and the breed from the breed head, so on about 1% of test images the two levels disagree; a consistent rule (e.g. the species implied by the breed) would remove this." Optional engine change only with May's approval.
- **Status:** checked (code and JSON). The UI behaviour is not checked (needs: real weights and the app).
- **Stage 1 claim IDs:** none (new)

### P1-22
- **Title:** The open-set rejection was only tested against scenes and flowers, never against other animals.
- **Severity:** nice to have
- **Fix type:** limitation
- **Location:** `src/build_report.py:416-427` (→ REPORT.md:185-191)
- **Evidence:** `ood_calibration.json` protocol: Places365 and Flowers102 only. The only animal non-pets are three parrot photos, checked qualitatively (REPORT.md:198).
- **Why it matters:** For a pet app, the realistic false accepts are other animals (foxes, rabbits, wolves). The assignment asks to discuss failures.
- **Exact fix:** Add after :427: "Both held-out sources are far from pets (scenes and flowers). We did not measure other animals, which are the most likely false accepts in practice; the three parrot photos below are the only animal non-pets we tried."
- **Status:** checked
- **Stage 1 claim IDs:** none (new)

### P1-23
- **Title:** Small wording fixes and typed numbers in Part 1.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location and exact fix (`src/build_report.py`):**
  - :250-251 (→ REPORT.md:75): "Of the 238 images the two models disagree on" → "Of the 238 images where exactly one of the two models is right". The 262 images that both models get wrong are not counted, and some of them are disagreements too (two different wrong breeds).
  - :139-140: compute "about 80" from `stats["splits"]["train"]` (2942 / 37 = 79.5) instead of typing it.
  - :297: compute "two thirds" from `groups["has_imagenet_class"]["n_images"] / 3669` (67.7%).
  - :344: compute "about 99%" from `hier["hierarchy"]["species_acc_implied_by_breed"]` (99.35%).
- **Evidence:** `part1_analysis.json` `mcnemar` (discordant 238, both_wrong recorded separately); Stage 1 #93 lists the typed numbers; plan Main rules: "Numbers typed straight into the report's source code need a source file, or they come out."
- **Why it matters:** Every number in the report should come from a saved result. These are all correct today, but they are typed.
- **Status:** checked
- **Stage 1 claim IDs:** #35, #6, #42, #53, #93 (Part 1 part)

### P1-24
- **Title:** Small errors in the Part 1 section of CODE_GUIDE.md (which may be submitted).
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location and exact fix (`CODE_GUIDE.md`):**
  - :612: "`student/checkpoints/analyzer_finetune.pt` (only for the hierarchy part)" → "`student/checkpoints/<finetuned>.pt`, i.e. `analyzer_final.pt` in the hierarchical run (`analysis_part1.py:240`)".
  - :441: "lines 34, 37 and 40" → "lines 35, 38 and 41".
  - :515: "line 43" → "line 44".
  - :614: add "Rerun only with `--out` to a new file; the default overwrites `reports/part1_analysis.json`, which is evidence."
  - Add P1-02 (figure source), P1-10 (92.4% on test) and P1-15 (run order) to the "Known gaps" notes.
- **Evidence:** `grep -n "src\." run_all.sh` → data_pets :28, train_analyzer :31, tune_analyzer :35/:38/:41, calibrate_ood :44, analysis_part1 :47; `analysis_part1.py:240`
- **Why it matters:** The code guide is our defense tool, and its line pointers must be right.
- **Status:** checked
- **Stage 1 claim IDs:** none (code guide)

---

## Cheap wins (no training)

1. **Paired flat-vs-hierarchical test.** `python -m src.analysis_part1 --baseline analyzer_finetune --finetuned analyzer_final --out reports/part1_flat_vs_hier.json` reads only saved test logits and writes a *new* file. It gives the McNemar p for the 0.57-point gap, which turns P1-12's "we cannot say" into a number. Needs the real logits. May approves before it goes in the report.
2. **What the search learned, in two sentences in §1.4.** Computed in `build_report.py` from `optuna_analyzer.json`: light augmentation beat standard (validation mean 92.8% vs 92.1% over completed trials), and unfreezing one or two stages tied at the best value (trials 23 and 27, 687/738), so "unfreeze = 1" is a tie-break, not a preference. No data needed (`part1_optuna_states.py` §2–3).
3. **Two Subject-tab screenshots in §1.5 / §4:** a pet accepted (species → breed, top-5), and a non-pet rejected with its reason. They show the required UI integration and the extension at work. Take them during the app check on the inputs machine, after the nan display fix (P1-11).

## For the question bank (not problems)

1. *"Why is test accuracy about 3 points below validation for every model (91.9 → 88.7, 93.1 → 90.5)?"* → The validation split picks the epoch (`train_analyzer.py:225-245`) and, for the fine-tuned model, the settings (`tune_analyzer.py:79`), so it is optimistic. With 738 images, 1 image is 0.14 pt. The same effect explains the open-set TPR drop (P1-10).
2. *"Optuna chose to unfreeze only layer4. Did it really prefer that over two stages?"* → No. Trials 23, 27 and 29 tie at 687/738, and trial 27 unfroze two stages. Optuna keeps the first best trial (`optuna_analyzer.json` trials; `part1_optuna_states.py` §2).
3. *"Can the same individual animal appear in train and test?"* → Probably yes. The official Oxford split is kept as published, and the hash (`data_pets.py:47-91`) only catches near-identical copies, not different photos of the same pet. Say this honestly. P1-06's check measures copies only.
4. *"Why is the baseline's training accuracy below its validation accuracy, while the fine-tuned model reaches ~100% training accuracy?"* → The baseline trains with standard augmentation and dropout 0.2 in train mode, and the frozen features limit memorising. The fine-tuned model's 8.4M unfrozen weights memorise 80 photos per breed (Tutorial 6, notes ch05 §8b), and early stopping kept epoch 11 (`analyzer_finetune_result.json` best.epoch; `part1_training_curves.png`).
5. *"Why McNemar and not a two-proportion test? What are 151 and 87?"* → Both models see the same images, so the data is paired. Only images where exactly one model is right carry information (`analysis_part1.py:111-124`; `part1_analysis.json` mcnemar; CODE_GUIDE Part 1 "Other files").
