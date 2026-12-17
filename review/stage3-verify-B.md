# Verifier B: Stage 3 results

Every check below was rerun on its own branch (detached worktrees under `verify_B/`) and on an export of `review` with the check file copied in. Every review-side FAIL is a real assertion failure, not a crash. `frozen_hashes.py verify` was run on each branch. Each branch has one commit on `e794caa` (review). None commits REPORT.md, a PDF or a figure. No diff adds a personal path, name or email, and none quotes a result on the 20 final photos.

| R-ID | check on review | check on branch | frozen | verdict | one-line reason |
|---|---|---|---|---|---|
| R-20 | FAIL | PASS | PASS | fixed with notes | The text is right: light = crop+flip, 255 px, and both strengths are read from `config.aug`. The transform constants are typed but match `data_pets.py`, and they could be parsed from it. |
| R-21 | FAIL | PASS | PASS | fixed | It now reads `analyzer_finetune_test_logits.pt`. With the real logits, the top per-class gains match `part1_analysis.json` (Birman +0.18). The figure uses the constrained layout. |
| R-34 | FAIL | PASS | PASS | fixed | Every table value comes from `config`. AdamW, cosine, 1 warm-up epoch, best-val-epoch restore and the 0.3 species CE all match `train_analyzer.py`. "Not tuned separately" matches `tune_analyzer --retrain-best --hierarchical`. |
| R-51 | FAIL | PASS | PASS | fixed | "MSP, same model" is right (`calibrate_ood.py:241–247`). The loss-title claims match `train_analyzer.py`: the baseline has label smoothing 0.05, and the species term goes into the train and val loss. |
| R-52 | FAIL | PASS | PASS | fixed with notes | 2942/37 = 79.5 is computed. 238 = images where exactly one model is right. "Two thirds" is left to R-18 (which does compute it), so it stays typed until R-18 merges. |
| R-11 | FAIL | PASS | PASS | needs May | Every number checks out (2 of 738, 0.57 pt ≈ 21 images, 19 images, 99.7% val, AUROCs). But it adds a "because" reason the team never gave (T1). |
| R-22 | FAIL | PASS | PASS | fixed with notes | All per-query numbers and counts recompute exactly (8/40 perfect; 8/7, 4/7, 7/4; CI lower bound −0.018). Small wording points are below. |
| R-36 | FAIL | PASS | PASS | fixed | `run_feature_b.py` overrides only `weight_decay` in `train_fusion` (the report takes it from the grid), and calls `train_head` with all defaults. So 400/0.05/0.5 and 300/0.05/0.05/0.02 are right, and so are sum vs mean, Adam decay 0, grade > 0, the grid, the pick 1.0 (the edge) and the 0.010 span. |
| R-57 | FAIL | PASS | PASS | fixed with notes | My independent recompute agrees: mean +0.0728, and a stdlib bootstrap gives CI [−0.031, +0.174] against the saved [−0.031, +0.177]. A numpy rerun of `analysis_part3` gives a byte-identical JSON. Only AP/final of the 10 intervals excludes zero. P@5 ceilings are 0.550 / 0.470, with at most 4 relevant paintings per query. |
| R-55 | FAIL | PASS | PASS | fixed | The required sentence is added verbatim. `validate_screening.py` has no SSIM term. |
| R-54 | FAIL | PASS | PASS | fixed with notes (partial) | 5 of 7 items are reworded as the spec and skeptic asked. The two §2.8 items (border colours `:971–972`, "costs nothing" `:979–980`) are not done. |
| R-06 | FAIL | PASS | PASS | fixed with notes | Part A only. Manifest sizes check out: short side 632–1536, and 15/20 are 945×2048. `nst.py:61` does resize the short side. 6 pairs, 14 built, 8 unused, 6 of 20 paintings, and the grid is Adam only. Parts B and C are still open (H4/T5, PROVENANCE.json). |
| R-39 | FAIL | PASS | PASS | needs May | The means 0.337 vs 0.301 are right. But "as large as Adam's or larger" is false for one pair (dev_beach: L-BFGS 0.278 < Adam 0.318). |
| R-41 | FAIL | PASS | PASS | fixed with notes | Six sign tests and seven metrics are counted correctly from key names. The last-four-rows wording and the SSIM win-count sentence match the table code. "Nominated in advance" is dropped (T9). It edits §2.6, though (see below). |

## Notes on every verdict other than "fixed"

**R-20 (fixed with notes).** The scale 0.65–1.0, the jitter (0.25, 0.25, 0.25, 0.04), ±12°, erasing p = 0.25 and the 1.14 multiplier are typed into `build_report.py`. They match `src/data_pets.py:196–213` exactly. They could be read from that file instead. `build_report.py` imports no torch, so the way to do it is an `ast`/regex parse of `data_pets.py`, the same approach R-06 and R-36 use and the one `fix_R-20.py` already uses. Until then, only rerunning the check would catch drift. These are code constants, not results, so this is not a numbers-rule violation of the result kind.

**R-52 (fixed with notes).** Bullet 3 ("two thirds") was moved to R-18 on purpose. `fix/R-18` replaces it with a computed share. If R-18 is not merged, the typed "two thirds" stays.

**R-11 (needs May).** New text in §1.2: *"the app loads it, because it adds the species level to the app's answer."* The team never gave a reason (T1 is unanswered). This "because" is the RANKED spec's own placeholder wording, but it is still a reason stated for the team. May should approve it, or change it to a neutral statement such as "the app loads it; it adds the species level to the app's answer" until T1 is answered. Everything else is correct and computed. Minor: "so the shipped rule uses the breed head only" is a fair causal claim, because `calibrate_ood` selects the score by the highest AUROC.

**R-22 (fixed with notes).** The text follows P3-06 with the skeptic's corrections. Two small wording points:
- (a) "helps most where raw CLIP is weak: q58, q57" reads as the two largest gains. The largest gains are actually q57 +0.418, q30 +0.392 and q58 +0.369, so "for example" would be more accurate.
- (b) "The weakest queries describe technique, composition or colour": the three named are indeed the three lowest under the improved configuration. But the subject/technique labelling is still unconfirmed (T13/R-37).

**R-57 (fixed with notes).** It adds a new key to `reports/part3_analysis.json`. Existing values are unchanged (frozen group c PASS). Under `review/safe-to-rerun.md`, new printed numbers need May's approval. Other notes:
- The JSON's old `cross_split.reading` string still contains the "overlapping intervals" argument. It is not printed in the report.
- R-12 also edits `analysis_part3.py` and `part3_analysis.json`, so expect a merge conflict.
- "nDCG@5 was the metric fixed for selection in advance" is supported by `feature_b_results.json` `setup.selection_rule`. It still sits under R-05/R-07's open questions about the held-out history.

**R-54 (fixed with notes, partial).** Items `:971–972` (border colours) and `:979–980` ("costs nothing") are in §2.8. The fixer skipped them because of fixer rule 7 (no edits to §2.6–2.9). They remain open until after the blind rating, or until the coordinator lifts the rule for them. The five done items match P2-24, plus the skeptic's "similar number of pixel-steps".

**R-06 (fixed with notes).** Numbers verified. Two sentences come from the spec but have no saved evidence:
- (a) "include no people or animals". The development photos are not in the repo (`data/`), and this is inferred from the Places365 category names. Beach and alley scenes often contain people, so someone should look at the 6 photos, or the sentence should be softened.
- (b) "the same style weight worked for all of them" is a visual judgement with no per-pair saved evidence (tied to R-04/H1).

"No parameter in this project was chosen by looking at them" is still there, as Part B intends.

**R-39 (needs May).** The answer to "honest?" is mostly, but not exactly. The per-pair content losses at 1e8 are:

| pair | L-BFGS | Adam |
|---|---|---|
| beach | 0.278 | 0.318 |
| vineyard | 0.285 | 0.205 |
| church | 0.449 | 0.379 |

So the mean statement is true, but the main clause "L-BFGS's logged content loss is as large as Adam's or larger" reads as holding on every pair, and it fails on beach. Suggested wording, with the counts computed: "on average L-BFGS's logged content loss is larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs)". The rest is correct:
- "first one tried" is dropped (T7).
- The set-up features match `nst.py:230–265` (max_iter = 1, strong-Wolfe, clamp outside the step, losses logged in the closure).
- The new conclusion is built from `verdict` (64 s vs 25 s).

**R-41 (fixed with notes).** The content is correct and quotes no 20-photo result (I checked key names and sign-test presence only). But it edits §2.6, which fixer brief rule 7 forbids before the blind rating, while the R-54 fixer obeyed the same rule. RANKED does not list R-41 as "after blind rating". The coordinator or May should decide whether this protocol-only §2.6 edit may merge now.

**All branches.** Every branch rewrites the same `CODE_GUIDE.md` line-number pointers for `build_report.py` (e.g. "lines 545, 666, 738–739") with different offsets. The shifts I spot-checked (R-06, R-20, R-36, R-54) are correct per branch, but they will conflict when merged and must be recomputed after the last merge.
