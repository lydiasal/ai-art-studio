# Stage 1 summary: the worst problems found so far

**15 December 2026.** Four checks, one per area, compared every claim in the report, README and EXPLAINER against the draft's own code, configs and saved results. Nothing was run with the real models. This page leaves out the results on the 20 final photos; those are sealed until the blind rating.

| Area | Claims | Supported | Contradicted | No saved evidence | Team must confirm | Can't check here |
|---|---|---|---|---|---|---|
| Part 1 | 112 | 76 | 22 | 5 | 4 | 5 |
| Part 2 (method) | 152 | 98 | 27 | 14 | 10 | 3 |
| Part 2 (20 photos, sealed) | 129 | not shown until after the blind rating | | | | |
| Part 3 | 93 | 59 | 16 | 11 | 7 | 0 |
| App and whole project | 140 | 92 | 34 | 4 | 3 | 7 |

The detail is in `review/claims/`. These are first findings: Stage 2 checks them again, and the second pass tries to disprove each one.

## The worst problems, by part

### Part 1: pet breed classifier
1. **The species head is not used for rejecting non-pets.** The report's main reason for shipping the hierarchical model is that the species head gives "a second rejection signal". The chosen rejection score uses only the breed head.
2. **"30 completed" Optuna trials:** only 13 completed. The other 17 were stopped early, and the script counts them as completed.
3. **"Essentially all" of the fine-tuning gain comes from non-ImageNet breeds:** it is 77%, and 3 of the top 5 gains are ImageNet breeds.
4. **The duplicate grouping is weaker than claimed.** Its shortcut misses some near-duplicate pairs, and test images were never compared with train and validation.
5. **The augmentation description is wrong.** The final model used only crop and flip.
6. **Defense risk:** the course's Tutorial 6 used the same dataset and ResNet-18 and concluded that fine-tuning adds little. Also, the baseline used fixed settings while the fine-tuned model got 30 Optuna trials.

### Part 2: style transfer (method only)
1. **The "human pick" was made during implementation, not by an independent rater.** `reports/human_candidate_picks.json` says so itself, but the report calls it a human pick. These picks are the only outside target used to justify the enhancement's objective.
2. **No evidence of how μ = 16 was chosen.** μ is the weight on keeping the photo's structure in the search objective. No script searches over it; it is a default value.
3. **The style classifier's validation split leaks.** Training crops cover about 85% of the validation tiles, so its 99.66% validation accuracy is too optimistic.
4. **The classifier's photo data is described wrongly.** The code uses Pets and Places365 photos, not the development photos.
5. **The development set is described wrongly.** It has 6 pairs, not 14 photos × 6 paintings.
6. **A frozen file changed after the freeze.** The SSIM function used inside the search objective was edited after the freeze record.

### Part 3: painting search
1. **The "protocol error" story has no saved evidence.** Its key number, 0.729, is typed by hand into the report's code.
2. **The tag blend's "cross-validated" score is really in-sample.** Its weight was chosen on the same 20 queries it was scored on.
3. **§3.5's conclusion is contradicted:** prompt ensembling alone shows the same pattern the report blames on the tag blend.
4. **"Improves it consistently" is wrong:** it is worse on 4 of the 20 final queries.
5. **The failure example is actually one of the better queries.**

### The app and the project as a whole
1. **The held-out photo test doesn't test what it claims.** It checks file names of a different 40-photo sample, for the style classifier only.
2. **The 20 final photos are read by more than one script.** `calibrate_ood.py` also scores them.
3. **The freeze check fails today:** three files differ from `FREEZE.json`.
4. **Report numbers are typed by hand into `build_report.py`.** A rebuild from this repo silently drops two passages.
5. **The stated reasons for writing the metrics by hand are false:** scikit-image, torchmetrics and pytest are all in the course environment.
6. **Checkpoints are committed through Git LFS,** not git-ignored as the README says. Without the real weights, the app crashes on its first page.
7. **App display bugs:**
   - a rejected photo shows "nan%"
   - the Models tab says "MSP", but the score is max-logit
   - the enhanced caption shows one candidate's time, not the whole search's
   - the trials slider goes to 50, but only 9 candidates exist

**Good news:** `student/app.py` is byte-identical to the course's version, as the report says.

## EXPLAINER.md is wrong in many places

It says nothing in `src/` is imported by the app (seven modules are), that `curator.pt` holds the gallery embeddings (it doesn't), and that no report number is typed by hand. `CODE_GUIDE.md` replaces it.

## Stage 1 status

| "Done when" item | Status |
|---|---|
| Blind ballots in | **Blocked:** needs the 20 original photos (`eval/content20/`) from Lydia |
| Claims list | Done: `review/claims/` |
| Code guide covers the main files | Draft done: `CODE_GUIDE.md`, not yet checked by us |
| Each of us explains one main file to a teammate | Not started |
