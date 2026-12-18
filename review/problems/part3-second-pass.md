# Second pass — Part 3 problem list (Feature B, Semantic Curator)

Stage 2 ("Check"), second pass on `review/problems/part3.md`, 15 December 2026. Read-only. We reran all six `review/checks/part3_*.py` scripts: every printed number in the first-pass file reproduces. We also re-read `src/build_report.py:1117-1297`, `src/curator.py`, `src/run_feature_b.py`, `src/analysis_part3.py`, `student/engine.py`, `README.md`, `run_all.sh`, `EXPLAINER.md`, the FREEZE records, the starter kit and the assignment. No problem is deleted.

## 1. Verdict table

| ID | First-pass severity | Verdict | Final severity | One-line reason |
|---|---|---|---|---|
| P3-01 | must fix | holds, fix changed | must fix | 0.729 exists nowhere (the only near value is one query's AP, `FB` `heldout.test.per_query.baseline[13].ap` = 0.7292). The fix must also stop calling 0.9752 a first-run number, and should say "same design", not "same head". |
| P3-02 | must fix | holds, fix changed | must fix | Partition numbers reproduce. But the tag blend's own step *is* larger on tag-word queries (+0.0495 vs +0.0068), so "adds only" is slanted. The new text must say the step fits both explanations. |
| P3-03 | must fix | holds, fix changed | must fix | Tag-weight selection is in-sample, confirmed. Comparing the +0.0076 gain to the fold s.d. is not valid (unpaired s.d., no per-query dev data). The fusion decay is also best-of-5 on the same CV scores. |
| P3-04 | must fix | holds | must fix | Confirmed: the `test` table holds the tag blend, not the head. Code order (`run_feature_b.py:151` before `:173`) supports the proposed new wording. |
| P3-05 | must fix | holds | must fix | Confirmed: `Q` `about` says the `final` queries were "written later". That contradicts "before any model was run" (BR:1134-1135). |
| P3-06 | must fix | holds, fix changed | must fix | Confirmed (q41 0.798 → 0.978; q03 and q37 are dev queries). The fix's CI "[−0.019, …]" should be −0.018 (−0.01847). The mood-count sentence depends on the provisional labels (P3-11). |
| P3-07 | should fix | holds, fix changed | should fix | Gallery is byte-identical to the starter kit, confirmed. The report has no reference list, so citations go inline. The fix text never says "Post-Impressionist". |
| P3-08 | should fix | holds | should fix | Assignment line 260: "Explain what the feature does and why you chose your approach". The report has no "why". |
| P3-09 | should fix | holds, fix changed | should fix | Settings confirmed. The head's penalty is 0.02 × the *mean* of squared log-weights (`curator.py:390`), not a plain "L2 0.02". The fusion penalty is decay × the *sum*. |
| P3-10 | should fix | downgrade | nice to have | 23/40 confirmed. But a fixed 20-painting gallery is the assignment's own design, and the shipped config learns nothing painting-specific from dev. |
| P3-11 | should fix | team must confirm | should fix (provisional) | The numbers depend on the first-pass labels, which were made with scores in view. About 7 "subject" labels are arguable. |
| P3-12 | should fix | downgrade | nice to have | "held-out" is true: `final` is held out and is the split the report calls main. The 0.723 → 0.784 shown matches the report. This is an omission, not an error. |
| P3-13 | should fix | holds | should fix | Every quoted docstring line is confirmed (`curator.py:13-23`, `:352`; `analysis_part3.py:6`, `:18-19`). |
| P3-14 | should fix | holds, fix changed | should fix | The README block also lacks `build_figures` and `build_report`. Following it gives no report at all, so the fix must add all three steps. |
| P3-15 | should fix | holds, fix changed | should fix | Coverage confirmed. But the fix freezes files that P3-02, P3-05, P3-10 and P3-13 deliberately edit. Small evidence slip: with an LFS pointer, the test does not SKIP. |
| P3-16 | nice to have | holds | nice to have | No experiment in the repo backs any of the four claims. |
| P3-17 | nice to have | holds | nice to have | `-0.0000` at REPORT.md:584 is confirmed. The figure legend covers the bars, and the "5-fold cross-validated" label also covers the in-sample tag-blend bar (viewed the PNG). |
| P3-18 | nice to have | holds | nice to have | Confirmed at `EXPLAINER.md:72-73`, `:252-253`, `:326`. The plan already removes the file. |
| P3-19 | nice to have | holds | nice to have | `engine.py:196` passes only `head=`, and `Curator.__init__` accepts `fusion=` (`curator.py:172-175`). Only latent. |

**Count:** holds 8 · holds, fix changed 8 · downgrade 2 · team must confirm 1 · evidence wrong 0.

---

## 2. Details (verdicts other than "holds")

### P3-01 — holds, fix changed
**What we checked.** We searched the whole repo for 0.729 and its neighbours. The only Part 3 hit is one query's average precision, `FB` `heldout.test.per_query.baseline[13].ap` = 0.7292. That is not an nDCG and not a split mean, so the number has no innocent source. 0.791 is `heldout.test.baseline.ndcg_at_5`.

**Second problem in the same paragraph.** The surrounding text also attributes *saved-run* numbers to the unsaved first run. 0.9752 (`grids.diagonal_head_in_sample_vs_cv`) comes from `head_full`, refitted inside the saved, corrected run (`run_feature_b.py:130-141`). The figure star ("what the flawed protocol saw") has the same issue. The head's `final` score is already in the report: §3.4 component table (`P3` `components_on_final_split.diagonal_head_512`, −0.0078 [−0.0955, +0.0763]) and the figure bars.

**Corrected fix.** Replace `BR:1173-1179` from "That picked the …" through "…made retrieval worse." with this text, built with `num()` from `FB`/`P3`:
> "That picked the 512-parameter diagonal head. The first version's results were not saved. In the saved run, a head of the same design refitted on all 20 development queries scores nDCG@5 {num(in_sample)} on those queries, but {num(cv)} under 5-fold cross-validation. It does not beat raw CLIP on the `final` split either, where it was scored for the ablation only: {num(head_final)} against {num(base_final)} (component table, §3.4)."

In `src/build_figures.py:384`, change the star's label to "diagonal head, in-sample dev fit (saved run)". The team still confirms that the first run happened as told (P3-04/P3-05 questions). Severity stays must fix: an invented number breaks a main rule.

### P3-02 — holds, fix changed
**What reproduces, and what the first pass leaves out.** All the numbers reproduce. Three points:
- The tag blend's own step (tag blend − ensembling) is +0.0495 on tag-word queries and +0.0068 on the others. That *fits* the lexical-overlap worry. So "the tag blend adds only …" pushes the text the opposite way from the data.
- A median split of raw-CLIP difficulty is the same as the first-pass 0.75 cut (10/10). On that split the step is +0.0582 against +0.0023, which is just as lopsided. So the honest reading is "cannot separate", not "contradicted".
- The report's call to drop or revalidate the tag blend is still sound and should stay.

**Corrected paragraph** for `BR:1266-1279`, with every number generated by `analysis_part3.py`:
> "The gain is +0.1187 on queries that share a tag word and −0.0104 on queries that do not. This split does not isolate the tag blend. Prompt ensembling alone, which never sees the tags, shows the same pattern on the same queries (+0.0691 against −0.0172). The tag blend's own step on top of ensembling is +0.0495 on tag-word queries and +0.0068 on the others, which fits the lexical-overlap concern. But the two groups also differ in difficulty: raw CLIP scores 0.655 on the tag-word queries and 0.806 on the others. Split at raw CLIP's median instead, ensembling gains +0.066 against −0.005, and the tag blend's own step +0.058 against +0.002. On the `test` split the chosen configuration shows no gain in either group (−0.0074, n = 16; −0.0314, n = 4). With twenty queries per split, the data cannot tell a lexical-overlap effect from a difficulty effect, and neither component's overall gain is resolved (§3.4). The frozen configuration was not changed in response to this analysis. A future version should either drop the tag blend or validate it against judgments written without the tags in view."

**Other steps.**
- In `analysis_part3.py`, use the **median** of raw-CLIP nDCG@5 as the cut, not a typed 0.75.
- Keep the first-pass step 3: delete "…can be defended".
- Also update `CODE_GUIDE.md:1246` and `:1256`, which repeat the old §3.5 reading. The plan says every code fix updates the code guide.

### P3-03 — holds, fix changed
**What holds.** The in-sample selection is confirmed: `no_op` build, equal folds of 4, and `grid['0.00'] == dev_cv['prompt_ensemble']`.

**Two flaws in the proposed text.**
1. Step 4 compares the +0.0076 gain to the fold s.d. (0.143–0.159). That s.d. is the spread of one configuration's five 4-query fold means. It is not the spread of the *paired* difference between two configurations on the same queries, and per-query dev results are not saved, so the paired spread cannot be computed. The sentence "the development data does not really separate the two" is therefore unsupported as worded.
2. Step 1 calls the fusion ranker's score honest CV. But its weight decay was picked as the best of five on the same CV means (`run_feature_b.py:109`, no nested CV), so its score is also slightly optimistic. This does not change the choice, since the fusion lost.

**Corrected step 1** (`BR:1181-1184`):
> "which scores every *trained* configuration (the fusion ranker and the head) only on development queries it was not fitted on. Configurations with nothing to train (raw CLIP, prompt ensembling and each tag weight) are simply averaged over all 20 development queries. Two settings were then picked as the best of these same scores: the tag weight (best of six) and the fusion ranker's weight decay (best of five), so those two scores are slightly optimistic."

**Corrected step 4** (Limitation):
> "**How the tag weight was chosen.** The tag weight 0.1 is the best of six values on the same 20 development queries it is scored on, and weight 0 is plain prompt ensembling, so the tag blend could not score below ensembling in this comparison. Its development advantage over ensembling is small (0.7893 against 0.7818) and comes from a best-of-six pick, so it is not evidence that the tag blend helps. The configuration stays frozen; this is a limitation of the selection, not a result."

Steps 2, 3 and 5 are unchanged.

### P3-06 — holds, fix changed
**What holds.** All the examples are confirmed.

**Two corrections to the replacement text.**
- The ensembling CI lower bound is −0.01847, which rounds to **−0.018**, not −0.019. Generate it from `P3` with the same `num` precision as the other numbers.
- "Only two held-out queries describe a mood" uses the first-pass provisional `TYPE` labels (P3-11). Drop that sentence unless the team confirms the labels. The rest of the text needs no labels: it names queries and their own scores.

Severity stays must fix: the assignment asks for successes and failures, and the current failure example is a success.

### P3-07 — holds, fix changed
**What we checked.**
- `cmp` confirms that the manifest and all 20 `.jpg` files are identical to `ai-art-studio-2027-students/materials/styles/`.
- The artist counts (7/3/2/2/2 + 4 single paintings) and dates (1883–1905) in the fix match the manifest.
- The starter `DATA.md` says "You may replace or extend the gallery", so saying it was *not* changed is worth stating.

**Corrections to the fix.**
1. The report has no reference list. Part 1 cites inline ("Parkhi et al., 2012", REPORT.md:22), so cite CLIP and the AIC collection inline the same way.
2. The fix text never says "Post-Impressionist". Add it: "20 Post-Impressionist and Neo-Impressionist paintings".
3. The gallery is used by Part 2 as well, so check with the Part 2 list and state the source once (for example in "What was built" or §2.1). Then §3.1 refers back to it, so the two sections cannot disagree.

### P3-09 — holds, fix changed
**What is wrong in the fix text.** "L2 0.02" for the head is imprecise:
- The head's loss adds `0.02 * head.pow(2).mean()` (`curator.py:390`), and Adam's own weight decay is 0 (`:359`).
- The fusion ranker's loss adds `decay * w.pow(2).sum()` (`:298`).

An examiner reading `curator.py` would see the difference.

**Corrected wording** for the head:
> "a penalty of 0.02 times the mean squared log-weight (Adam's own weight decay is off)"

**Corrected wording** for the fusion ranker:
> "a penalty of the weight decay times the sum of squared weights; decay chosen from {0.01, 0.05, 0.1, 0.3, 1.0} by 5-fold CV (1.0, the largest value tried; all five scores lie within 0.011)"

Also add that the loss treats grade 1 and grade 2 alike: any grade > 0 counts as relevant (`curator.py:263`, `:366`). The rest of the fix is correct.

### P3-10 — downgrade to nice to have
**What reproduces.** The 23/40 count.

**Why the severity is lower.**
- The assignment fixes the setting itself: a gallery of about 20 paintings and "held-out queries", not held-out paintings. So target overlap cannot be avoided, and an examiner is unlikely to mark it down.
- The "why it matters" argument (trained rankers profit from painting-specific patterns) applies only to the fusion ranker and the head, which were both rejected and appear only as ablations.
- The shipped configuration fits one grid-picked weight. The tag text is fixed metadata, not learned from dev.

**The fix.** The limitation sentence is true and cheap, so keep it. Drop "the trained rankers can profit …" from the report wording, or limit it to "the two trained rankers (ablations only)".

### P3-11 — team must confirm
**Why the numbers are not settled.** They reproduce, but they rest on the first-pass `TYPE` labels, and those labels were assigned with the per-query scores printed beside them (`part3_examples.py`). Several "subject" labels are arguable:
- q10 "a quiet green forest, muted and subdued"
- q18 "a grey, cold, overcast city street"
- q28 "… lit by artificial light"
- q48 "dense foliage filling the frame"
- q51 "sunlight reflecting off the sea"
- q59 "pale sand and shallow clear water"
- q02 "a calm sunny park …"

All of these have high raw-CLIP scores (0.85–0.97). Moving them out of "subject" would shrink "23 of 40" towards about 16, and it would raise the colour/light group's mean. So both the claim "most held-out queries are subject queries" and the 0.896 vs 0.539 contrast could weaken.

**Changed fix, step 1.** Two teammates label the 40 queries independently from the query **text only**, with no scores in view. They settle disagreements and save the labels to `eval/feature_b_query_types.json`. The report then says the labels were assigned after the results were known.

Only then do steps 2–3 run. Severity stays should fix if the confirmed labels still show a clear subject vs technique gap. Otherwise it drops to nice to have.

### P3-12 — downgrade to nice to have
**Why the severity is lower.**
- The model card shows `baseline_test_metrics` → `test_metrics` = 0.723 → 0.784. `match_style` shows 0.784 / P@1 0.80. Both are the `final` split's values, which the report calls the main held-out result. So "held-out" is not false, and the numbers match the report.
- Leaving out `test` is incompleteness, not a wrong statement. It is unlikely to cost marks.

**The fix.** The fix (name the split, plus the code comment) is fine and cheap. Skip the optional idea of reading `reports/feature_b_results.json` from the engine: it adds a runtime dependency on a file that may not be in the app's folder.

### P3-14 — holds, fix changed
**What the first pass missed.** The README's "Reproducing everything" block (`README.md:73-103`) has no `build_figures` and no `build_report` step at all; `run_all.sh:105-107` runs both. So following the README produces no report, not just a report without CIs.

**Corrected step 1.** After `README.md:99`, add the steps in `run_all.sh` order:
```
python -m src.analysis_part3     # bootstrap CIs + tag-overlap check (reads JSON only; safe to rerun)

# --- report -------------------------------------------------------------
python -m src.build_figures
python -m src.build_report
```
Steps 2–3 are unchanged. If the app list has the same README gap, merge the two problems.

### P3-15 — holds, fix changed
**What holds.** Coverage is confirmed by `part3_freeze_coverage.py`.

**The conflict in the fix.** Step 1 freezes all 6 files "before Stage 3", but other fixes on this list change them on purpose:
- P3-02 and P3-10 edit `src/analysis_part3.py` and rewrite `reports/part3_analysis.json`.
- P3-05 and P3-13 edit docstrings in `src/curator.py` and `src/run_feature_b.py`.

Freezing all six would make every one of those fixes look like a breach.

**Evidence slip.** `tests/run_tests.py:847` checks `(CKPT / "curator.pt").is_file()`. That check is True for the LFS pointer, so on a machine without the real weights the test errors when it loads the file. It does not SKIP. This does not change the fix: it must PASS on the inputs machine.

**Corrected step 1.** Sort the Part 3 files into three groups:
- **(a) Frozen; never changes.** `materials/styles/manifest.json`, `reports/feature_b_results.json`, `eval/feature_b_queries.json`, and the `curator.pt` oid (the last two are already in FREEZE).
- **(b) Frozen code; only comments may change.** `src/curator.py` and `src/run_feature_b.py`. Hash them now. Any PR that touches them must show that `git diff` changes only docstring and comment lines, then record the new hash. A small check that compares `ast.dump` of each file with docstrings removed proves this mechanically.
- **(c) Derived; not frozen.** `src/analysis_part3.py` and `reports/part3_analysis.json`. Instead, after each rerun, check that the existing keys (`splits`, `tag_overlap`, `components_on_final_split`, `cross_split`) keep their values, so only new keys are added.

Steps 2–4 are unchanged.

---

## 3. Missed problems

### P3-X1
- **Title:** §3.2 says the tag blend embeds the paintings' "curator tags". The code embeds the title and artist name too.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `BR:1156-1157` (REPORT.md:537); code at `src/curator.py:105-107`, `:178`
- **Evidence:** `tag_sentence()` returns `f"{item['title']} by {item['artist']}: " + ", ".join(item["tags"])`, and `Curator.tag_emb` embeds that sentence. The report says "each painting also carries curator tags in the gallery manifest; those are embedded as text". The §3.5 partition counts tag words only. The first-pass `part3_partition.py` shows that adding title and artist words leaves the groups unchanged, so §3.5's numbers are fine. Only the method description is incomplete.
- **Why it matters:** It is a factual sentence about the frozen, shipped method. "Open `curator.py` and explain the tag blend" is a likely defense question, and the code will not match the report.
- **Exact fix:** At `BR:1156-1157`, replace the item with:
  > "*Tag blend* — for each painting, its title, artist and curator tags from the gallery manifest are joined into one sentence ("<title> by <artist>: <tag>, <tag>, …"). That sentence is embedded as text and blended into the score with one weight."
- **Status:** checked
- **Stage 1 claim IDs:** – (related: 48)

### P3-X2
- **Title:** §3.4 argues that the two splits do not really disagree from "the intervals overlap". It also never mentions that one interval, AP on `final`, excludes zero.
- **Severity:** nice to have
- **Fix type:** mechanical (new numbers come from saved per-query rows through `analysis_part3.py`, which is safe to rerun)
- **Location:** `BR:1225-1238` (REPORT.md:594); `src/analysis_part3.py:142-163`
- **Evidence:**
  - Overlapping 95% intervals are a weak test, because two intervals can overlap while the difference between them is clearly non-zero.
  - The direct check: a bootstrap of the *difference between the two splits' gains* (unpaired, 20 000 resamples, python `random`). It gives final − test = +0.0728, 95% CI [−0.030, +0.177]. So the report's conclusion survives; only the argument is weak.
  - Separately, of the 10 metric intervals in §3.4, AP on `final` excludes zero ([+0.0209, +0.1674], `P3` `splits.final.metrics.ap.bootstrap.excludes_zero` = true). The text does not comment on it. P@1 on `final` sits exactly at zero ([+0.0000, +0.4500]).
- **Why it matters:** "Overlapping intervals" is a standard statistics question an examiner may raise. An examiner who spots the AP row may ask why it is not mentioned.
- **Exact fix:**
  - In `analysis_part3.py`, add `cross_split.gain_difference` with a bootstrap CI (numpy, seed 1337, like the rest of the file).
  - In `BR:1229-1230`, replace "Both bootstrap intervals include zero and overlap each other" with text generated from it:
    > "Both nDCG@5 intervals include zero, and the difference between the two splits' gains (+0.073, 95% CI [−0.03, +0.18]) is itself not resolved"
  - Add one sentence:
    > "Of the ten intervals in the two tables, only AP on the `final` split excludes zero; nDCG@5 was the metric fixed for selection in advance, and with ten intervals one such result is not unexpected."
- **Status:** checked (python `random`, so the CI differs slightly from what numpy will give)
- **Stage 1 claim IDs:** – (related: 44)
