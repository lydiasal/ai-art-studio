# Question-bank seeds from Stage 2

**15 December 2026.** Every "For the question bank" item from the four first-pass lists (`review/problems/part1.md`, `part2.md`, `part3.md`, `app.md`), deduplicated and grouped by part. The second passes and the sealed lists had none. Nothing here gives results on the 20 final photos.

These are seeds for the Stage 5 question bank, not finished answers. Each answer points to where the evidence is. Where an R-ID is given, the answer changes once that fix is merged (see `review/problems/RANKED.md`), so write the final answer from the fixed version.

## Part 1: pet breed classifier

1. **"Why is test accuracy about 3 points below validation for every model (91.9 → 88.7, 93.1 → 90.5)?"**
   The validation split picks the epoch (`src/train_analyzer.py:225–245`) and, for the fine-tuned model, the settings (`src/tune_analyzer.py:79`), so it is optimistic. With 738 validation images, one image is 0.14 points. The same effect explains why the open-set threshold keeps fewer test pets than validation pets (R-31).

2. **"Optuna chose to unfreeze only layer4. Did it really prefer that over two stages?"**
   No. Trials 23, 27 and 29 tie at 687/738, and trial 27 unfroze two stages; Optuna keeps the first best trial. See `reports/optuna_analyzer.json` → `trials` (R-19, cheap win 1).

3. **"Can the same animal, or the same photo, appear in train and test?"**
   The same photo: yes, a little. An all-pairs check of all 7,349 images finds 23 test images with a near-identical copy in trainval (20 with identical hashes, 3 at distance 1). Removing them moves test accuracy by at most 0.04 points for any model, so no comparison changes; we kept the official split because re-splitting means retraining (R-23). The same animal in different photos: probably yes, and the hash cannot catch that, because it only finds near-identical copies (`src/data_pets.py:47–91`). Say this honestly.

4. **"Why is the baseline's training accuracy below its validation accuracy, while the fine-tuned model reaches about 100%?"**
   The baseline trains with standard augmentation and dropout 0.2 in training mode, and its frozen features limit memorising. The fine-tuned model's 8.4M unfrozen weights can memorise about 80 photos per breed (Tutorial 6, notes ch05 §8b), and early stopping kept epoch 11 (`reports/analyzer_finetune_result.json` → `best.epoch`; `part1_training_curves.png`).

5. **"Why McNemar and not a two-proportion test? What are 151 and 87?"**
   Both models classify the same test images, so the data is paired. Only images where exactly one model is right carry information: 151 where only the fine-tuned model is right, 87 where only the baseline is (`src/analysis_part1.py:111–124`; `reports/part1_analysis.json` → `mcnemar`).

6. **"Your rejection threshold is 2.98. How can that be a probability? On which data did you pick it, and what do TPR and FPR mean here?"**
   It is not a probability: the score is the largest breed logit (max-logit), not the maximum softmax probability, whatever the old Models tab said (R-28). The threshold keeps 95% of *validation* pets (true positive rate); the false positive rate is the share of non-pet calibration photos accepted. See `student/checkpoints/ood.json`, `student/engine.py:332–353`, `src/calibrate_ood.py:268`.

7. **"What does the app show when the species head and the breed head disagree, and why keep the species head at all?"**
   They disagree on about 1% of test images (`reports/part1_analysis_hierarchical.json` → `consistency_head_vs_breed` = 0.991), and the app shows both as they are (`student/engine.py:283–289`; R-53). The species head is not used for rejection (R-11); what it adds is the species level in the app's answer. The team must agree on the real reason it ships (T1).

## Part 2: style transfer

1. **"Where does μ = 16 come from, and what happens at other values?"**
   It is a hand-set default (`src/enhance.py:85`, `src/tune_style.py:198`); no script sweeps it, and `run_all.sh:69–74` needs it before the classifier it balances exists. Recomputed on the six development pairs, μ = 16 to 20 give the same picks; agreement with the saved pick of the multiplier is 4 of 6 there and 2 of 6 for μ = 2 to 14, which is weak, in-sample support (R-03). Add the team's own account (T4).

2. **"Your classifier was trained on crops of real paintings and photos. Why should its probability mean anything for a stylised photo, and how honest is 99.66%?"**
   On the development pairs its target-painting probability rose with the style weight in every (pair, profile) series (cheap win 3). The 99.66% is optimistic, because training crops overlap the validation tiles and the same split picked the epoch (R-14). See `src/style_classifier.py:123–162` (crop plan) and `:315–333` (five-view scoring).

3. **"Why Adam and not L-BFGS? Is it the optimiser or your set-up?"**
   Possibly the set-up: one L-BFGS iteration per step with the pixels clamped outside the optimiser, which breaks its curvature memory, and losses logged at the last line-search trial point (`src/nst.py:229–236`, `:262–265`). The logged content losses do not show a stall (`reports/optimizer_comparison.json` → `runs`; R-39).

4. **"Walk me through the style loss. What do dividing by C·H·W and then taking a mean squared error do to each layer's weight?"**
   The mean squared error averages over the C × C Gram entries, so compared with the lecture's (Gatys') formula each layer's term carries an extra factor of 4 divided by C squared. Relative to that formula, the 512-channel layers are down-weighted 64 times more than conv1_1. We never measured the actual per-layer sizes (`src/nst.py:73–81`, `:246–252`; course Ch5 §9; R-40).

5. **"Prove the 20 photos were held out. When did you get them, and what did they influence?"**
   No model or setting was trained or tuned on them, but three choices depended on them: the development scenes were picked to resemble them (`src/build_dev_content.py:26`), the aspect-ratio cap was set with their phone format in mind (`src/nst.py:52–55`), and each was paired with a painting before the run (`src/run_eval20.py:44–47`). The photos' file names say 8 December, 19:49, about four hours before the first freeze record. The team's timeline is the real answer (T5; R-06, R-16).

## Part 3: painting search

1. **"Your tag weight was 'selected by cross-validation'. On which queries was 0.1 actually chosen, and could the tag blend have lost to prompt ensembling?"**
   It was the best of six values on the same 20 development queries it was scored on; nothing is fitted, so the "CV" score is the plain mean. Weight 0 is prompt ensembling itself, so the tag blend could not score below it (`src/run_feature_b.py:86–96`, `src/curator.py:304–343`; R-07).

2. **"§3.5 blames the gain on tag-word overlap. Why does prompt ensembling, which never sees the tags, show the same pattern, and what does the `test` split say?"**
   The tag-word queries are also the harder ones for raw CLIP, so the split mixes word overlap with difficulty; on `test` there is no gain in either group. With 20 queries per split the data cannot separate the two explanations (`reports/part3_analysis.json` → `tag_overlap`; R-12).

3. **"Where does 0.729 come from? Show us the first run. Who changed the protocol, and after seeing what?"**
   No saved file contains it; the first run was not saved. The saved run shows the same head design at 0.975 in-sample on the development queries against 0.773 under cross-validation, and below raw CLIP on `final` (`reports/feature_b_results.json` → `grids.diagonal_head_in_sample_vs_cv`, `heldout.final_all_candidates.diagonal_head_512`; R-07). Who ran it and when is for the team (T12).

4. **"Who wrote the 60 queries and judgments, when, and with what on screen? Were the `final` queries written after you had seen CLIP rankings?"**
   The query file's own `about` note says the `final` queries were written later, after the first run (`eval/feature_b_queries.json` → `about`). The rest is the team's agreed answer (H6; R-05).

5. **"Why did 512 weights overfit 20 queries, and what would a trained ranker need to work? Are your held-out queries really new?"**
   512 free weights fitted to 16–20 queries reach almost perfect in-sample scores and do not generalise (`src/curator.py:346–407`; course ch01 §2 on overfitting). The held-out queries are new wordings, but the gallery is fixed: 23 of 40 have exactly the same clearly relevant paintings as some development query, which the assignment's design makes unavoidable (R-37).

## The app and the whole project

1. **"Walk me through pressing Generate: how many paintings are made, how long does it take, and what happens if the classifier can't load?"**
   The enhanced mode paints 9 candidates at full settings and keeps the one with the highest log p + 16 · SSIM (`student/engine.py:388–443`, `src/enhance.py:202–288`, `student/checkpoints/style_policy.json`). The caption should show the whole search time, not one paint (R-28). Before R-43, the baseline and the fallback also needed the classifier; after it, they don't.

2. **"Is the app running exactly the method you evaluated?"**
   Same code and the same defaults, but not the same entry point: `src/run_eval20.py:160–166` calls `Enhancer` directly, while the app goes through the engine and takes steps, size and trials from the sidebar (`student/engine.py:400–404`, `src/enhance.py:223–224`). The sidebar starts at the frozen values, so never touch it in the demo (R-28).

3. **"What did you reuse, what did you build, and which tools did you use?"**
   The reuse/built table in the report (R-10), `review/human-claims.md` and `review/timeline.md`. All three of us give the same answer (T17).
