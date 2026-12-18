# Check A: Stage 3 results

Each check was run on its branch worktree, and on an export of `review` with the check copied in. R-44 was also run on an export of `fix/R-25`, its base. R-26 was run on a detached `review` worktree because its check needs git. `frozen_hashes.py verify` was run on every branch twice, before and after the checks, and passed both times. Every worktree was clean after the checks ran. No commits were made and no branches were moved. All worktrees and temporary copies have been removed.

| R-ID | check on review | check on branch | frozen | verdict | one-line reason |
|---|---|---|---|---|---|
| R-02 | FAIL (KeyError `no_majority`) | PASS | PASS | fixed with notes | By-item pooling and all-pairs agreement are correct, and they match an independent recount of a 2-rater, mixed-case 20-item ballot. The spec's `:920` wording step is missing, and one CODE_GUIDE pointer is stale |
| R-25 | FAIL (5 sections not refused) | PASS | PASS | fixed with notes | Guard and header match PA-21. CODE_GUIDE still says "stops … (lines 69–71)", now 84–86. R-44 corrects it |
| R-26 | FAIL (12 paths not ignored) | PASS | PASS | fixed with notes | Spec rules added. One extra rule (`preference_study/sheets/`) and one comment that states a plan the team never gave |
| R-44 | FAIL (vs `fix/R-25`) | PASS | PASS | fixed | Same command list in all three files. The `tune_enhance` guard works and the TypeError is gone. Pointers checked (50/53/56, 61, 89–91, 124/127) |
| R-48 | FAIL | PASS | PASS | fixed with notes | Matches the P1-20, P2-18 and P3-13 texts, and the edits are comment-only. One spec sentence ("as large as Adam's or larger") holds for only 2 of 3 pairs |
| R-49 | FAIL | PASS | PASS | fixed with notes | Table rows checked against the code and JSON (11 paintings, 15/20 at 945×2048, 600+600 negatives, crops 0.18–0.45, 92.4%). Two wording issues |
| R-50 | FAIL | PASS | PASS | fixed | Docstring and `notebooks/README.md` now carry the true sentence. No other copy of the old claim remains outside `review/` |
| R-28 | FAIL (8 lines) | PASS | PASS | fixed with notes | TPR/FPR come from the right `ood.json` keys (0.9512 → 95%, 0.022 → 2%), and the label matches `calibrated_on`. The `:241` line and the caption check are correctly left for later |
| R-43 | FAIL (no picture without classifier) | PASS | PASS | fixed | A separate run with the real classifier: `_baseline` and the old `enhancer.baseline_paint` give a pixel-identical image (max diff 0) and the same losses |
| R-58 | FAIL (RuntimeError) | PASS | PASS | fixed | Real `curator.pt` has `fusion` (4,), but `use_fusion` is False, so the submitted app's behaviour is unchanged |
| R-45 | FAIL (6) | PASS | PASS | fixed | All 4 data tests that call `build_splits()` now skip without `data/pets_splits.json`. Case B (dataset, no split file) writes no split file. Every CKPT guard uses `_have` |
| R-56 | FAIL (test passes in train mode) | PASS | PASS | fixed | One assert. The check proves it fails when VGG is in training mode |
| R-18 | FAIL | PASS | PASS | fixed | 83−34 = 49 and 68−53 = 15. Pit Bull +7 (n 100) and Mau +8 (n 97) add up to 15, so moving them gives 64 of 64 ("all 64" follows). 2483/3669 = 68% |
| R-19 | FAIL | PASS | PASS | fixed with notes | 13 COMPLETE / 17 PRUNED counted from `state`. Floats at 3 significant figures, and each trial drawn once. The patience is read by parsing the source code |

## Notes on verdicts other than "fixed"

**R-02.** The doubts are settled.
- **Two raters:** the item result is the sign of the two votes added together (enhanced +1, baseline −1, tie 0).
  - If both raters pick the same method, or one picks a method and the other says tie, that method wins the item.
  - A split vote, or two ties, drops the item.
  - The sign test then runs over at most 20 items. That is sensible.
- **Real ballot format:** `score()` lower-cases and strips the answers, so `A`, `a`, ` b `, `Tie` and `TIE` all work. Blank template rows are skipped, and items one rater left blank count only that rater's vote. An independent recount of the pooled counts and the agreement matched exactly.

Open points:
1. The spec step "`:920` 'so the claim can be checked' → '(kept by the team; not in the code zip)'" was not done, and the commit doesn't mention it. R-26 now also git-ignores `reports/preference_study_attempt1/`, so that sentence points to a folder that can never be in the repo.
2. The results-table header and the "Pooled by item (…)" line in §2.7 go beyond the lines the spec lists. They are needed because the `pooled` keys changed, and they contain no results.
3. In `CODE_GUIDE.md`, `preference_study.py:76–78` is now 80–82.
4. The commit has no `CHANGES:` line. R-25 and R-26 don't have one either.
5. Advisory, from before R-02: a ballot saved as "CSV UTF-8" by Excel or Numbers starts with a BOM. `row["item"]` then raises a `KeyError`; this was tested. Open the ballots with `encoding="utf-8-sig"` before anyone scores, or check the two files first.

**R-25.** The `(lines 69–71)` pointer in CODE_GUIDE §Part 2, step 4, is stale on this branch alone. R-44, which is based on R-25, sets it to 89–91. Merge them together. The commit has no `CHANGES:` line.

**R-26.**
- `reports/preference_study/sheets/` is ignored, which the spec did not ask for. The reason given is that the sheets show the personal photos. It is sensible, but it is May's call.
- The `.gitignore` comment says "The ballots are committed after the rating". The team never said this: `review/blind-rating.md` only says the ballots are sent to Lydia. Drop the sentence or have May confirm it.
- The commit has no `CHANGES:` line.

**R-48.** The new `compare_optimizers.py` docstring uses the RANKED/R-39 wording: "at the largest weight L-BFGS's logged content loss is as large as Adam's or larger". `optimizer_comparison.json` at 1e8 gives:

| dev pair | L-BFGS | Adam |
|---|---|---|
| beach | 0.278 | 0.318 |
| vineyard | 0.285 | 0.205 |
| church | 0.449 | 0.379 |

So "or larger" holds for 2 of the 3 pairs, and on the beach pair L-BFGS is lower. "Comparable to Adam's (larger on 2 of 3 pairs)" would be exact. This needs May, because the same sentence is in R-49's table and in R-39's planned report text.

**R-49.**
1. "Top-1 agreement goes from 1/6 to 5/6 over the 7 λ values" suggests a steady rise. The values are 0.67, 0.33, 0.5, 0.17, 0.5, 0.67, 0.83, so "ranges from 1/6 to 5/6 (mean 0.52)" is more accurate.
2. The same "or larger" wording as R-48.
3. P1-24's `run_all.sh` pointers and the "in neither run_all.sh nor README" line are left to R-44. That is stated and fine, but it needs R-44 merged too.

**R-28.** The `:241` PA-X1 line waits for R-14, and the enhanced-caption check waits for the blind rating. Both are blocked in RANKED, so leaving them out is correct. Everything else matches the spec, and the frozen-procedure note reads `trials` = 9 from the loaded policy.

**R-19.** No JSON records the early-stopping patience (4), so `_search_patience()` parses `suggest()` in `src/tune_analyzer.py`. That is a submitted file, so the numbers rule holds. But it reflects today's source, not a record of the run. Acceptable; May may prefer a one-line note.

**Across branches (for the merge).**
- R-18 and R-19 both shift `build_report.py` line numbers and rewrite the same CODE_GUIDE pointers (545 → 566 vs 567, and so on).
- R-28, R-43 and R-58 do the same for `engine.py`.
- R-26, R-44 and R-45 edit README around line 65.

After merging, CODE_GUIDE line pointers need one re-sync pass.

**Blinding.** A `grep` run for R-50 over the branch (`review/` not excluded) printed one line of `review/problems/part2-SEALED-second-pass.md`. The file was not opened, and nothing from it is used or repeated here.
