# Stage 3, round 1: what May approves (17 December)

36 fixes, one branch each (`fix/R-xx`). Each was checked by a verifier that didn't make it: every check fails on `review`, passes on its branch, and no frozen file changed. The verifiers' full notes are in this folder (`stage3-verify-A.md`, `-B.md`, `-C.md`). **Nothing is merged or pushed yet.**

No sentence on this page says anything about the 20 final photos' results, so it is safe to read before the blind rating. **Don't open the diffs of R-41 and R-54 before you rate:** they edit text next to the §2.6–2.8 results.

## 1. Ready to merge as they are (24): mechanical, verified

| Area | Branches |
|---|---|
| Safety | R-25 (run_all guard), R-26 (.gitignore), R-44 (one run order; includes R-25) |
| Rating | R-02 (scoring by item, every pair of raters; now also reads ballots saved from Excel/Numbers) |
| App | R-28 (MSP / nan% / search time / CLIP name), R-43 (picture without the classifier), R-58, R-45, R-56 |
| Part 1 text | R-18 (77%), R-19 (13 completed, 17 pruned), R-20, R-21 (code only), R-34, R-51, R-52 |
| Part 2/3 text | R-22, R-36, R-55, R-54 (5 of 7 sentences), R-06 part A, R-41 |
| Docs | R-48, R-50 |

## 2. The verifiers' wording corrections (I recommend all of them)

| Branch | Now | Proposed |
|---|---|---|
| R-39, R-48, R-49 | L-BFGS's content loss is "as large as Adam's or larger" | "on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs)", with the numbers computed |
| R-49 | top-1 agreement "goes from 1/6 to 5/6" | "ranges from 1/6 to 5/6 (mean 0.52)" |
| R-06 | "include no people or animals"; "the same style weight worked for all of them" | drop both (no saved evidence) |
| R-22 | "helps most … q58, q57" | name the actual top gains, computed (q30 is larger than q58) |
| R-32 | "(92.83% against 92.11%; 9 and 4 trials)" | add: "The two groups are not matched: the four standard trials are the search's first four (random, never pruned), and all used label smoothing 0.1, so this is a hint, not a controlled comparison." And "a baseline trained with the same augmentation **and label smoothing**" |
| R-40 | "the 512-channel layers are down-weighted 64 times more than conv1_1" | "the two 512-channel layers (conv4_1, conv5_1) get 64 times less weight than conv1_1, which has 64 channels" |
| R-12 | "neither component's overall gain is resolved" | "for neither component does the 95% interval of its overall gain exclude zero" |
| R-16 | test split "never used for training, tuning or choosing settings" | "never used for training or tuning" |
| R-16 | README: the tests check the photos "against the development photos" | add "and against a 40-photo sample of the style classifier's photo sources" |
| R-16 | README: `--verify` "reports three files changed" | add "with the real weights in place" |
| R-31 | "regenerated once … to take an actual validation score" | "`ood.json` changed after the Part 2 evaluation (between the last two freeze records). The current file takes an actual validation score as the threshold." |
| R-31 | "…which played no part in either version's choice" | "…the script scores them only after the score and threshold are fixed" |
| R-31 | "the most likely false accepts" | "probably the most likely false accepts" |
| R-07 | "It does not beat raw CLIP on the final split either" | "Under cross-validation it also scores below raw CLIP (0.7731 against 0.7745), and on the final split … 0.7154 against 0.7232" |
| R-07 | "so those two scores are slightly optimistic" | "so those two scores are optimistic" |
| R-23 | (optional) | add "(each model gets 22 of the 23 right)" |

## 3. Neutral wording until the team answers (I recommend this too)

These sentences state something only the team knows. Until the answer comes, the report uses the neutral version, and the question stays open in `problems/RANKED.md`.

| Branch | The claim | Question | Neutral version for now |
|---|---|---|---|
| R-11 | the app loads the hierarchical model "because it adds the species level" | T1 | "The app loads it; it adds the species level to the app's answer." |
| R-07 | the first version "picked the 512-parameter diagonal head" on dev scores | T12 | keep (it is the draft's account), marked for T12 |
| R-07 | "Because the first held-out split had already been used once to detect this problem, a third split…" | T12 | "A third split of 20 new queries was added as a further test set." |
| R-07 | `test` "is not a clean estimate, because it was used to detect the problem" | T12 | "`eval/feature_b_queries.json` records that it was first scored under the earlier protocol, so it is not a clean estimate." |
| R-07 | README points to the frozen `about` note | T12, P3-05 | point to §3.3 only |
| R-16 | README: "the baseline and μ were set on the development photos" | T4, T5 | keep, with "(see report §2.3 and §2.5)", which R-03/R-06 will settle |
| R-12 | "The relevance judgments were written while the gallery tags were visible" | P3-05 / H6 | keep (the draft's claim), marked for H6 |

## 4. New numbers in the report (your approval, as the plan requires)

- **R-18:** "essentially all" → 49 of 64 (77%); "two thirds" → 68%
- **R-19:** 30 completed → 13 completed, 17 pruned
- **R-23:** 23 test images duplicated; accuracy 88.74→88.70, 90.49→90.46, 89.92→89.88
- **R-31:** 95% → 92.4% kept on test (279 of 3669 refused)
- **R-32:** light 92.83% vs standard 92.11% (completed trials)
- **R-57:** gain difference +0.073 [−0.031, +0.177]; P@5 ceilings 0.550 / 0.470
- **R-12:** new §3.5 numbers, both splits (all recomputed by a verifier)
- **R-07:** 0.729 → 0.7154 vs 0.7232; 0.9752 relabelled as the in-sample refit (CV 0.7731)
- **R-11:** "about 99% of test" → 99.7% of validation
- **R-06:** 14 photos → 6 pairs; "several thousand px" → 632–1536 px short side

## After approval

1. Apply sections 2 and 3 on their branches. Each fixer gets one more attempt, and a verifier rechecks.
2. Merge into `review` in a safe order: R-25 → R-44; R-43 before R-45; R-12 before R-48. Add one `CHANGES.md` line per merge, with "May" as approver.
3. Redo `CODE_GUIDE.md`'s line numbers once, and run `frozen_hashes verify` after every merge.
4. Do the first "rebuild" (report and figures) as its own step.
5. Push `review` and open the PRs, only when May says so.
