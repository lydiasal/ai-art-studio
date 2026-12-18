# Claims check — Part 3, Feature B (Semantic Curator)

Stage 1, read-only. Report sections checked: `reports/REPORT.md` "What was built" item 3 (line 12) and §3.1–3.6 (lines 512–624). Also every Part 3 claim in `README.md` and `EXPLAINER.md`. The last rows (93–98) are claims in the code docstrings and the query file. They are not in the report, but the examiners can read them.

Short names used below:
- `FB` = `reports/feature_b_results.json`
- `P3` = `reports/part3_analysis.json`
- `Q` = `eval/feature_b_queries.json`
- "our count" = a python3 command (no torch) run on the saved per-query rows in `FB`. Commands are summarised under the table.

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| 1 | "CLIP text-to-painting retrieval over the 20-painting gallery" | REPORT.md:12 | `materials/styles/manifest.json` has 20 items; `FB` `setup.gallery_size` = 20 | supported |
| 2 | "an improvement evaluated against raw CLIP on held-out queries" | REPORT.md:12 | `FB` `heldout.test`, `heldout.final` (baseline vs improved) | supported |
| 3 | "the application ranks the 20 paintings by how well they match" | REPORT.md:517 | `src/curator.py:236-241` (`rank`); `student/engine.py:458-463` (`match_style`) | supported |
| 4 | "`ViT-B-32-quickgelu` with the OpenAI weights" | REPORT.md:517 | `src/curator.py:41-42`; `FB` `setup.clip_model` | supported |
| 5 | "which is never fine-tuned" | REPORT.md:517 | `src/curator.py:67` (`.eval()`), `:70,:78` (`no_grad`); the optimisers only get `w` (`:292`) or `head` (`:359`), never CLIP weights | supported |
| 6 | "Sixty queries" | REPORT.md:519 | `Q` has 60 queries; our count: dev 20, test 20, final 20 | supported |
| 7 | "graded relevance … 2 … 1 … 0 otherwise" | REPORT.md:519 | `Q` key `grades`; `tests/run_tests.py:565` asserts stored grades are 1 or 2; missing = 0 at `src/curator.py:120` | supported |
| 8 | "The judgments were written by hand from the paintings themselves" | REPORT.md:519 | only the assertion in `Q` key `about`; no record of who wrote them | human claim, team must confirm |
| 9 | "*before* any model was run on them" | REPORT.md:519 | only the assertion in `Q` `about` and `src/run_feature_b.py:5-6`; no dated record. `Q` has the same sha256 in every FREEZE file from `FREEZE_before_eval_attempt1.json` (2026-12-08 21:45 UTC), so all 60 queries existed by then, but that says nothing about "before any model" | human claim, team must confirm |
| 10 | "a judgment written after seeing a ranking tends to agree with it" | REPORT.md:519 | general reasoning; nothing in the repo measures it | no saved evidence |
| 11 | "the paintings' curator tags were visible while the queries were written" | REPORT.md:519, 606 | says what a person could see; nothing in the repo records it | human claim, team must confirm |
| 12 | split table: dev 20 / test 20 / final 20 | REPORT.md:521-525 | `FB` `setup.splits` | supported |
| 13 | dev: "every decision is made here" | REPORT.md:523 | §3.3 (REPORT.md:551-553) and `Q` `about` say the test split was used to detect the problem, and that led to the protocol change and the new `final` split. So at least one decision came from the test split | contradicted |
| 14 | final: "clean held-out split, scored once" / "scored once" | REPORT.md:525, 579 | no run log; git has one commit (`648b92c`). Also, within one run, `src/run_feature_b.py:189-199` scores all 5 candidates on `final` | no saved evidence |
| 15 | Metrics: P@1, P@5, nDCG@5, MRR, MAP "averaged over queries" | REPORT.md:527 | `src/curator.py:118-139` (`rank_metrics`), `:142-144` (`aggregate` = plain mean) | supported |
| 16 | Baseline: "embedded as written and scored by cosine similarity … Nothing is trained" | REPORT.md:532 | `src/run_feature_b.py:77` (`ensemble=False`); `src/curator.py:84-87, 196-197` (unit vectors, so dot product = cosine) | supported |
| 17 | "six natural-language templates" | REPORT.md:536 | `src/curator.py:45-52`: 6 templates. One of them is the bare query `"{q}"` | supported |
| 18 | "the normalised text embeddings are averaged" | REPORT.md:536 | `src/curator.py:82` (normalise each), `:87` (mean, then normalise again) | supported |
| 19 | "which reduces sensitivity to how the user happens to phrase the request" | REPORT.md:536 | no experiment in the repo rephrases queries; the only evidence is the overall score change | no saved evidence |
| 20 | prompt ensembling: "No parameters" | REPORT.md:536 | `src/curator.py:45-52` fixed strings; nothing fitted | supported |
| 21 | tag blend: tags "embedded as text and blended into the score with one weight" | REPORT.md:537 | `src/curator.py:231-233`. Note: the text is `tag_sentence` (`:105-107`) = title + artist + tags, not tags only | supported |
| 22 | "a 4-parameter fusion of four similarity features, and a 512-parameter diagonal re-weighting … both fitted with a pairwise ranking loss" | REPORT.md:538 | `src/curator.py:152` (4 features), `:289` (4 weights), `:298` and `:390` (pairwise hinge); `FB` `grids.diagonal_head_in_sample_vs_cv.n_parameters` = 512 | supported |
| 23 | CV table: 0.7745 / 0.7818 / 0.7893 / 0.7625 / 0.7731 and s.d. 0.154 / 0.159 / 0.143 / 0.103 / 0.139 | REPORT.md:540-546 | `FB` `dev_cv.<name>.ndcg_at_5` and `.ndcg_at_5_std` match to 4 decimals | supported |
| 24 | "parameters fitted": tag blend = 1 | REPORT.md:544 | the weight is not fitted by training; it is picked from a 6-value grid (`src/run_feature_b.py:44, 87-92`) by its score on all 20 dev queries (see row 30) | supported |
| 25 | "The first version of this experiment selected the improvement by its score on the development queries. That picked the 512-parameter diagonal head" | REPORT.md:551 | no results file, log or git history from a first version (one commit only). Only text says so: `src/run_feature_b.py:21-26`, `Q` `about`, `FB` `…note` | no saved evidence |
| 26 | head "reached nDCG@5 0.9752 on those queries" | REPORT.md:551 | `FB` `grids.diagonal_head_in_sample_vs_cv.in_sample_dev_ndcg_at_5` = 0.97518 (epoch 80). This comes from the corrected run's refit, not from a saved first-version run | supported |
| 27 | "512 parameters fitted to 20 queries" | REPORT.md:551 | `FB` `…n_parameters` = 512, `…n_training_queries` = 20 | supported |
| 28 | "On held-out queries that configuration scored 0.729 against the baseline's 0.791" | REPORT.md:551 | 0.791 = `FB` `heldout.test.baseline.ndcg_at_5` (0.79096). **0.729 is typed by hand into `src/build_report.py:1179`**. It is in no JSON file (grep for 0.729 / 0.7287 finds nothing) | no saved evidence |
| 29 | "Selection now uses 5-fold cross-validation inside the development split" | REPORT.md:553 | `src/run_feature_b.py:80, 89, 106, 124`; `src/curator.py:304-343` (`folds=5`); `FB` `cv_folds` = 5 | supported |
| 30 | "which scores every configuration only on development queries it was not fitted on" | REPORT.md:553 | Not for the tag blend. `cross_validate` with `no_op` fits nothing, so each fold just scores 4 dev queries. 20 queries in 5 equal folds means the "CV" score = the plain mean over all 20 dev queries. The tag weight 0.1 was then picked as the best of 6 such scores (`src/run_feature_b.py:87-92`). So 0.7893 is an in-sample, best-of-6 score, not a held-out one. It also can never be below prompt_ensemble, because weight 0.0 *is* prompt_ensemble (`FB` `grids.tag_weight."0.00"` = `dev_cv.prompt_ensemble`) | contradicted |
| 31 | "That rejects the same head automatically: 0.9752 in-sample versus 0.7731 cross-validated" | REPORT.md:553 | `FB` `grids.diagonal_head_in_sample_vs_cv`; `chosen.name` = `ensemble_tag_blend`, not the head | supported |
| 32 | "a third split of 20 freshly written queries was added" | REPORT.md:553 | `Q` has 20 `final` queries; "freshly written" (by a person, after the problem) is recorded only in `Q` `about` | human claim, team must confirm |
| 33 | the third split is "a test set that had never been scored under any protocol" | REPORT.md:553 | no run log or dated record of when `final` was first scored | no saved evidence |
| 34 | "The first is a negative control — it is the evidence that the cross-validation fix was necessary" | REPORT.md:555, 568 | The `test` table (REPORT.md:570-576, `FB` `heldout.test`) compares the CV-chosen **tag blend** with raw CLIP. It has no result for the diagonal head. The head's test score (0.729) is not saved (row 28). So the table is not evidence for the fix. Also "negative control" is the wrong term: a negative control is a case where no effect is expected | contradicted |
| 35 | "The configuration was finalised from cross-validation … **before** either split was scored under it" | REPORT.md:555 | in the code, the choice (`src/run_feature_b.py:146-155`) comes before held-out scoring (`:173`). But the test split had already been seen under the old protocol (row 13) | supported |
| 36 | Figure caption: "The star is the in-sample fit of the 512-parameter head" | REPORT.md:558 | `src/build_figures.py:384` label "diagonal head, in-sample dev fit" | supported |
| 37 | "Frozen configuration: `ensemble_tag_blend` … tag blend weight of 0.1" | REPORT.md:565 | `FB` `chosen.name`, `chosen.tag_weight` = 0.1, `grids.selected_tag_weight` = 0.1 | supported |
| 38 | "selected by cross-validated nDCG@5 on development queries" | REPORT.md:565 | code does call `cross_validate` (`src/run_feature_b.py:89`), but see row 30: for this config the "CV" score is an in-sample score | supported |
| 39 | `test` table: all 5 metrics, deltas and 95% CIs | REPORT.md:570-576 | `FB` `heldout.test.baseline/improved/delta`; `P3` `splits.test.metrics.*.bootstrap.lo/hi` all match | supported |
| 40 | test split "already used once to detect the selection problem" | REPORT.md:568 | same as rows 25 and 28: no saved first-protocol test results | no saved evidence |
| 41 | `final` table: all 5 metrics, deltas and 95% CIs | REPORT.md:581-587 | `FB` `heldout.final.*`; `P3` `splits.final.metrics.*.bootstrap` all match. Our check: nDCG@5 recomputed from the saved `top5` lists and `Q` grades gives 0 mismatches over 80 rows | supported |
| 42 | "On the first split the difference is -0.0122 and on the clean split 0.0606" | REPORT.md:594 | `P3` `splits.test/final.metrics.ndcg_at_5.bootstrap.mean` | supported |
| 43 | "Both bootstrap intervals include zero and overlap each other" | REPORT.md:594 | `P3` `excludes_zero` = false for both; `cross_split.intervals_overlap` = true | supported |
| 44 | "the two splits differ in baseline difficulty (0.7910 versus 0.7232)" | REPORT.md:594 | `P3` `cross_split.baseline_difficulty` | supported |
| 45 | "the apparent disagreement … is consistent with sampling noise at twenty queries each" | REPORT.md:594 | overlapping CIs (row 43). Overlap is an informal check, not a test | supported |
| 46 | "the effect is positive on average and too small to resolve at this sample size" | REPORT.md:594 | the mean of the two split deltas is +0.024; both CIs include 0. Note the test-split estimate itself is negative | supported |
| 47 | component table on `final` (0.7535 / 0.7838 / 0.7490 / 0.7154 with deltas and CIs) | REPORT.md:596-601 | `P3` `components_on_final_split.*` all match | supported |
| 48 | "the clean split's queries were partitioned by whether a query shares a content word with any tag of its own relevant paintings" | REPORT.md:606 | `src/analysis_part3.py:95-104`. Only tags are checked, not the title/artist words that are also in the tag text (row 21) | supported |
| 49 | partition table: 11 / 0.6552 / 0.7739 / +0.1187; 9 / 0.8063 / 0.7959 / -0.0104 | REPORT.md:608-611 | `P3` `tag_overlap.final.*` | supported |
| 50 | "The tag blend's apparent benefit is therefore largely lexical overlap" | REPORT.md:613 | The table's delta is the whole improved config (ensembling + tags) vs raw CLIP, so it does not isolate the tag blend. Our count, isolating the tag blend (tag blend minus prompt_ensemble, from `FB` `heldout.final_per_query_by_candidate`): +0.0495 on tag-word queries, +0.0068 on the others. That does point the same way. The test split's partition is saved but not reported (`P3` `tag_overlap.test`: 16 queries -0.0074, 4 queries -0.0314) | supported |
| 51 | "Prompt ensembling, which has no such confound, is the component that can be defended" | REPORT.md:613 | Our count from `FB` `heldout.final_per_query_by_candidate`: prompt ensembling alone gains **+0.0691 on the tag-word queries and -0.0172 on the others**. That is the same pattern the report treats as proof of a tag confound. So the partition mostly separates easy and hard queries (baseline 0.806 vs 0.655), not a tag effect. Ensembling's own gain on `final` has a CI of [-0.018, +0.079] (`P3` `components_on_final_split.prompt_ensemble`) | contradicted |
| 52 | "The frozen configuration was **not** changed in response to this analysis" | REPORT.md:613 | `FB` `chosen.name` is still `ensemble_tag_blend`; `src/analysis_part3.py` writes only `reports/part3_analysis.json` (`:166`) | supported |
| 53 | "Raw CLIP is already a strong retriever on this gallery" | REPORT.md:618 | raw CLIP P@1 0.85 (test), 0.60 (final); nDCG@5 0.791 / 0.723 (`FB` `heldout.*.baseline`) | supported |
| 54 | "prompt ensembling improves it consistently" | REPORT.md:618 | Our count on `final` (`FB` `heldout.final_per_query_by_candidate`): better on 7 queries, **worse on 4**, same on 9. CI of the gain includes 0. Dev gain is only +0.007 (0.7745 → 0.7818). Ensembling alone was never scored on `test` | contradicted |
| 55 | "and for free" | REPORT.md:618 | no trained parameters (row 20); the cost is 6 text encodings per query instead of 1 (`src/curator.py:85`) | supported |
| 56 | best queries include "a vase of flowers, a beach" | REPORT.md:618-619 | `FB` `heldout.test.per_query`: q04 "flowers arranged in a vase" raw nDCG@5 1.000; q14 "a sandy beach with bathers" 1.000 | supported |
| 57 | "The queries it handles best are the ones describing concrete subject matter — a nightclub …" | REPORT.md:618 | The "nightclub" query is dev q03, and per-query dev results are not saved (`cross_validate` keeps only means, `src/curator.py:334`). No file groups the queries by type. Some subject queries do badly: q53 "a dark interior lit from one side" 0.307, q57 0.434, q43 0.601 | no saved evidence |
| 58 | "Queries about technique … ('thick impasto paint with visible ridges') are much weaker" | REPORT.md:620 | That exact query is q41 (`final`): raw CLIP nDCG@5 **0.798**, above the split mean of 0.723; the improved config gets **0.978** (`FB` `heldout.final.per_query`). Other technique queries are mixed: q52 0.206, q16 0.380, q36 0.362 weak; q08 0.776 good | contradicted |
| 59 | "CLIP's training signal is captions, and captions describe subjects far more often than they describe brushwork" | REPORT.md:620 | background claim about CLIP's training data; nothing in the repo shows it | no saved evidence |
| 60 | "Queries about mood ('a melancholy, gloomy mood') are similarly unreliable" | REPORT.md:620 | that query is dev q37; per-query dev results are not saved (see row 57) | no saved evidence |
| 61 | "Twenty paintings and twenty queries per split is a small evaluation, and the confidence intervals above show it" | REPORT.md:622 | 20/20/20 (row 12); CIs are wide (rows 39, 41) | supported |
| 62 | "CLIP has almost certainly seen these canonical paintings during pretraining" | REPORT.md:622 | plausible but not tested anywhere | no saved evidence |
| 63 | "the baseline and the improvement share the same encoder, so the comparison remains internally valid" | REPORT.md:622 | one `Clip` object and one `Curator` are used for all configs (`src/run_feature_b.py:51, 59`) | supported |
| 64 | Part 3 is trained in `src/run_feature_b.py` and runs in `ArtEngine.match_style` | README.md:12 | `src/run_feature_b.py:203-217` saves the checkpoint; `student/engine.py:458` | supported |
| 65 | `curator.py`: "CLIP retrieval, ranking metrics, ranker fitting" | README.md:51 | `src/curator.py:59-87, 114-144, 273-407` | supported |
| 66 | `analysis_part3.py`: "bootstrap intervals + the tag-overlap confound check" | README.md:55 | `src/analysis_part3.py:51-63, 94-120` | supported |
| 67 | "60 hand-written queries with graded relevance" | README.md:62 | 60 graded queries in `Q`; "hand-written" says what a person did | human claim, team must confirm |
| 68 | "Reproducing everything", Part 3 = `python -m src.run_feature_b` only | README.md:98-99 | `run_all.sh:100` also runs `src.analysis_part3`, which makes `P3`. The report's CIs and §3.5 need that file (`src/build_report.py:1120`). README leaves this step out | contradicted |
| 69 | "Everything with trainable parameters is selected by 5-fold cross-validation inside the development split" | README.md:123-125 | true for the fusion weight decay (`src/run_feature_b.py:102-111`) and the head (`:124`). The tag weight goes through the same function, but for it the score is in-sample (row 30) | supported |
| 70 | "`reports/feature_b_results.json` records a protocol error … and why the third split exists" | README.md:125-126 | `FB` records the in-sample vs CV gap and a `note`. It does **not** say why the third split exists; that text is in `Q` `about` and `splits.test` | contradicted |
| 71 | CLIP is "a network that embeds images and text into the same space" | EXPLAINER.md:61-62 | `src/curator.py:75, 81` give image and text vectors of the same size, compared by dot product (`:197`) | supported |
| 72 | "Part 3 worked: retrieval improved from 0.723 to 0.784 nDCG@5" | EXPLAINER.md:72-73 | The numbers match `final` (`FB` `heldout.final`). But "worked" is too strong: on `test` the change is -0.012, both CIs include 0 (`P3`), and the report itself says the effect is "too small to resolve" (REPORT.md:594) and is largely tag overlap (REPORT.md:613) | contradicted |
| 73 | "though the confidence intervals are wide at 20 queries" | EXPLAINER.md:73 | `P3` `splits.final.metrics.ndcg_at_5.bootstrap` [-0.026, +0.151] | supported |
| 74 | `curator.py` is a library with no side effects | EXPLAINER.md:129 | no `main` / `__main__` in `src/curator.py` | supported |
| 75 | `run_feature_b.py` is an experiment that writes JSON into `reports/` | EXPLAINER.md:130 | `src/run_feature_b.py:219`. It also writes `student/checkpoints/curator.pt` (`:204-217`) | supported |
| 76 | `analysis_part3.py` reads the JSON the experiments wrote | EXPLAINER.md:131 | `src/analysis_part3.py:32-33, 67-70` | supported |
| 77 | manifest = "the 20 paintings + their curator tags" | EXPLAINER.md:244 | `materials/styles/manifest.json`: 20 items, each with `tags` | supported |
| 78 | "60 hand-written queries with graded relevance" | EXPLAINER.md:245 | as row 67 | human claim, team must confirm |
| 79 | `curator.py` holds the Clip wrapper, Curator, ranking metrics "(nDCG, MRR, MAP)", "the two learnable rankers" and `cross_validate()` | EXPLAINER.md:248-250 | `src/curator.py:59, 169, 118, 273, 346, 304` | supported |
| 80 | `run_feature_b.py` "Selects the improvement by 5-fold CV INSIDE the dev split, then scores the held-out splits once" | EXPLAINER.md:252-253 | CV part: supported (row 29). "Once": the report says `test` was scored under the old protocol too (REPORT.md:551, 568), and each run scores `final` for all 5 candidates (`src/run_feature_b.py:189-199`) | contradicted |
| 81 | `curator.pt` "← the app reads this" | EXPLAINER.md:254 | `student/engine.py:192` | supported |
| 82 | outputs `curator.pt`, `feature_b_results.json`, `part3_analysis.json` | EXPLAINER.md:254-258 | `src/curator.py:39` (`CKPT`); `src/run_feature_b.py:42` (`OUT`); `src/analysis_part3.py:34` | supported |
| 83 | `curator.pt` = "CLIP gallery embeddings plus the chosen retrieval configuration" | EXPLAINER.md:326 | **No embeddings are saved.** `src/run_feature_b.py:204-217` saves `head`, `fusion`, `config`, model names, `files`, `feature_names` and metrics. The engine recomputes embeddings on load (`student/engine.py:193-196` → `src/curator.py:178-180`). Size check: `FREEZE.json` gives 5285 bytes, while 20 image vectors of 512 float32 numbers alone would take about 40 KB | contradicted |
| 84 | `feature_b_results.json` has CV dev scores, grids, the chosen setting, both held-out splits with per-query detail, and "records the protocol error" | EXPLAINER.md:380 | `FB` keys `dev_cv`, `grids`, `chosen`, `heldout.*.per_query`, `grids.diagonal_head_in_sample_vs_cv.note` | supported |
| 85 | `part3_analysis.json` has bootstrap CIs, the component ablation and the tag-overlap test | EXPLAINER.md:381 | `P3` keys `splits`, `components_on_final_split`, `tag_overlap` | supported |
| 86 | `feature_b_queries.json` has "a note recording why the third split exists" | EXPLAINER.md:393 | `Q` `about` | supported |
| 87 | "Where is the Part-3 protocol fix? `src/curator.py` → `cross_validate()`" | EXPLAINER.md:545 | `src/curator.py:304-343`. The selection rule that uses it is in `src/run_feature_b.py:146-155` | supported |
| 88 | docstring: tag fusion "is reported as an ablation, not as the headline result" | src/curator.py:15-17 | the tag blend **is** the headline frozen config (`FB` `chosen.name` = `ensemble_tag_blend`; REPORT.md:565) | contradicted |
| 89 | docstring: improvement component 3 is the trained 512-parameter head "with … dev-based early stopping" | src/curator.py:18-20 | the head was rejected (`FB` `chosen.use_head` = false). Its "early stopping" scores the same queries it trains on (`src/curator.py:394-402`), so it is not early stopping on validation data | contradicted |
| 90 | docstring: "the held-out test queries are used exactly once" | src/curator.py:23 | the report says `test` was scored under two protocols (REPORT.md:553, 568) | contradicted |
| 91 | `train_head` docstring: "Only the 20 dev queries are used. Early stopping is on dev nDCG@5" | src/curator.py:352-353 | inside CV it gets 16 queries (`src/run_feature_b.py:118-124`), and the "early stopping" scores those same 16 training queries | contradicted |
| 92 | "Three query splits, all judged by hand from the paintings before any model was run on them" | src/run_feature_b.py:5-6 | as rows 8–9 | human claim, team must confirm |
| 93 | query file: "the test split is touched only for the final reported comparison" | eval/feature_b_queries.json `about` | the same paragraph, and `splits.test`, say `test` was scored under the flawed protocol first | contradicted |

How "our count" rows were made (python3, no torch, read-only):
- Row 41: recomputed nDCG@5 for every row of `FB` `heldout.{test,final}.per_query.{baseline,improved}` from its `top5` list and the grades in `Q`. Result: `mismatches 0`.
- Rows 50, 51, 54: compared `FB` `heldout.final_per_query_by_candidate.{baseline,prompt_ensemble,ensemble_tag_blend}` per query. Output: `shares_a_tag_word 11 ens-base 0.0691 tag-ens 0.0495`, `no_shared_tag_word 9 ens-base -0.0172 tag-ens 0.0068`, `prompt ens vs base final: better 7 worse 4 same 9`. Also, `improved` on `final` equals `ensemble_tag_blend` exactly.
- Row 30: checked that `FB` `grids.tag_weight."0.00"` is identical to `dev_cv.prompt_ensemble`. `np.array_split` of 20 into 5 folds gives 4 queries each, so the mean of the fold means is the mean over all 20.

## Counts

93 rows in total.

| Status | Count | Rows |
|---|---|---|
| supported | 59 | all rows not listed below |
| contradicted | 16 | 13, 30, 34, 51, 54, 58, 68, 70, 72, 80, 83, 88, 89, 90, 91, 93 |
| no saved evidence | 11 | 10, 14, 19, 25, 28, 33, 40, 57, 59, 60, 62 |
| human claim, team must confirm | 7 | 8, 9, 11, 32, 67, 78, 92 |
| can't check here | 0 | – (Part 3 needs no file outside the repo to check; the CLIP weights come from `open_clip` at run time) |

## Most important (worst first)

1. **The "protocol error" story has no saved evidence (rows 25, 28, 40).** The key number, the head's held-out score "0.729", is typed by hand into `src/build_report.py:1179`. No JSON, log or git history holds it, and there is no saved first-version run. The examiners will ask "show me", and right now the team cannot.
2. **The tag blend's "cross-validated" score is really an in-sample score (row 30).** Its weight was picked as the best of 6 on the same 20 dev queries. With weight 0.0 in the grid, the tag blend can never lose to prompt ensembling. So the winner was chosen by a comparison that favours it, and the report's sentence "only on development queries it was not fitted on" is false for it.
3. **§3.5's conclusion about prompt ensembling is contradicted by the saved per-query data (row 51).** Prompt ensembling alone shows the same "+ on tag-word queries, − on the rest" pattern (+0.069 / −0.017) that the report uses to blame the tag blend. So the partition mostly separates easy and hard queries, and "the component that can be defended" is not shown.
4. **The test-split table is called a "negative control" and "the evidence that the cross-validation fix was necessary" (row 34),** but it holds the tag blend's results, not the head's.
5. **§3.6's failure example is wrong (row 58).** "thick impasto paint with visible ridges" (q41) is one of the better queries: raw CLIP 0.798, improved 0.978.
6. **"Prompt ensembling improves it consistently" (row 54):** it is worse on 4 of the 20 `final` queries, its CI includes 0, and it was never scored alone on `test`.
7. **EXPLAINER says "Part 3 worked" (row 72)** and says `curator.pt` holds gallery embeddings (row 83). Both are wrong, and a student repeating them in the defense would be caught.
8. **Docstrings in `src/curator.py` describe an older design (rows 88–91):** tag blend "not the headline", head as the main improvement with "early stopping", test "used exactly once". Examiners reading the code will see that they disagree with the report.
9. Smaller: the per-query claims about "nightclub" and "melancholy" queries (rows 57, 60) refer to dev queries whose per-query results were never saved. README leaves `analysis_part3` out of the Part 3 reproduce steps (row 68), and it puts the "why a third split" note in the wrong file (row 70).
