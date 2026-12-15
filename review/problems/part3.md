# Problems — Part 3, Feature B (Semantic Curator)

Stage 2 ("Check"), Part 3 reviewer, 15 December 2026. Read-only review of branch `review` (the draft is tag `draft`).

**Scope.** Report §3.1–3.6 (source: `src/build_report.py:1117-1297`), `src/curator.py`, `src/run_feature_b.py`, `src/analysis_part3.py`, `eval/feature_b_queries.json`, `reports/feature_b_results.json`, `reports/part3_analysis.json`, `student/checkpoints/curator.pt` (LFS pointer), and the Part 3 parts of `student/engine.py`, `README.md`, `EXPLAINER.md`.

**Short names.** `FB` = `reports/feature_b_results.json`, `P3` = `reports/part3_analysis.json`, `Q` = `eval/feature_b_queries.json`, `BR` = `src/build_report.py`, "S1 row n" = row n of `review/claims/part3.md`.

**Check scripts** (python3 only, no numpy, no torch, read-only). Run from anywhere: `python3 review/checks/part3_<name>.py`.

| Script | What it checks | Key output |
|---|---|---|
| `part3_recompute.py` | recomputes nDCG@5 / P@1 / P@5 of every saved held-out row from `top5` + grades; block identities; P@5 ceiling; looks for 0.729 | `rows recomputed 180, mismatches 0`; `nDCG values in reports/*.json that round to 0.729: none`; `build_report.py lines with 0.729: [1179]`; max P@5 = 0.540 / 0.550 / 0.470 (dev / test / final) |
| `part3_cv_insample.py` | whether the tag blend's "cross-validated" score is out-of-sample | `grid['0.00'] == dev_cv['prompt_ensemble']: True`; fold sizes `[4, 4, 4, 4, 4]`; dev gain `+0.0076` vs fold s.d. `0.159 / 0.143` |
| `part3_partition.py` | the §3.5 tag-overlap partition, per component and per split; pooled 40-query bootstrap | see P3-02 and Cheap wins |
| `part3_examples.py` | every held-out query's raw vs chosen nDCG@5; the §3.6 examples; grouping by a *provisional* query type | see P3-06, P3-11 |
| `part3_query_overlap.py` | held-out queries that target the same paintings as a dev query | `held-out queries whose grade-2 painting set equals some dev query's: 23/40` |
| `part3_freeze_coverage.py` | which Part 3 inputs the latest freeze record covers | 2 covered and matching; 6 not covered |
| `part3_common.py` | shared loaders for the scripts above | – |

Stage 1 re-verified: every numeric row I re-derived matches (S1 rows 23, 30, 41, 50, 51, 54, 58 reproduced exactly by the scripts). One Stage 1 detail is refined: S1 row 48 (partition ignores title/artist words) changes nothing. Adding title and artist words to the rule puts every query in the same group (`part3_partition.py`, "tags + title + artist words" block).

---

## Must fix

### P3-01
- **Title:** The §3.3 "protocol error" number 0.729 is typed by hand, and the first run it comes from was never saved.
- **Severity:** must fix
- **Fix type:** changes results (May approves). The story of the first run also needs **team only** confirmation.
- **Location:** `src/build_report.py:1178-1179` (REPORT.md:551); also `src/run_feature_b.py:21-26`.
- **Evidence:** `part3_recompute.py` reports `nDCG values in reports/*.json that round to 0.729: none` and `build_report.py lines with 0.729: [1179]`. The repo has one commit (`648b92c`) and no log or results file from a "first version". The saved run *does* score the same head on `final`. `FB` `heldout.final_all_candidates.diagonal_head_512.ndcg_at_5` = 0.7154 against `...baseline.ndcg_at_5` = 0.7232 (`part3_recompute.py`, last line).
- **Why it matters:** This is the plan's rule "every number in the report comes from a saved result". The whole §3.3 story rests on this number, and "show me that run" is an obvious defense question. Right now the honest answer is "we can't".
- **Exact fix:** In `BR:1178-1179`, replace "On held-out queries that configuration scored **0.729 against the baseline's 0.791** — it made retrieval worse." with text generated from `FB`:
  > "The held-out results of that first run were not saved. In the corrected run the same head, trained on all 20 development queries, was also scored on the `final` split for the ablation only: nDCG@5 {fb['heldout']['final_all_candidates']['diagonal_head_512']['ndcg_at_5']} against raw CLIP's {fb['heldout']['final_all_candidates']['baseline']['ndcg_at_5']}, so it does not beat plain CLIP on new queries."

  That gives 0.7154 against 0.7232. Optional alternative (May approves): a read-only script loads the saved head from the real `curator.pt` and scores it on `test`. It writes the number to a new JSON file, and the report cites that file. The team confirms in `review/` who ran the first version, when, and what it showed. If there is an agent transcript, save the relevant part.
- **Status:** checked (the number has no source; the replacement number is saved). The alternative is not checked (needs: torch, open_clip, the real `curator.pt`).
- **Stage 1 claim IDs:** 25, 28 (also 40)

### P3-02
- **Title:** §3.5's conclusion ("the tag blend's benefit is largely lexical overlap; prompt ensembling … can be defended") is not supported. The partition does not isolate the tag blend, the groups differ in difficulty, and the unreported `test` split shows no gain.
- **Severity:** must fix
- **Fix type:** changes results (the §3.5 conclusion and table change; new numbers come from saved per-query rows through `analysis_part3.py`, which is safe to rerun)
- **Location:** `src/build_report.py:1249-1279` (REPORT.md:604-613); `src/analysis_part3.py:94-120`
- **Evidence:** `part3_partition.py`, tags-only rule (same as the report). On `final`, with the groups "shares a tag word (n=11)" and "no shared tag word (n=9)":
  - The chosen config against raw CLIP gains +0.1187 and −0.0104. These are the report's numbers.
  - **Prompt ensembling alone**, which never sees the tags, gains +0.0691 and −0.0172: the same pattern.
  - The tag blend's own step (tag blend minus ensembling) is +0.0495 and +0.0068.
  - Raw CLIP scores **0.655 and 0.806** on the two groups. The tag-word group is simply the harder one. Split by difficulty instead (raw CLIP below 0.75 or not), ensembling alone gains +0.0659 and −0.0053.
  - **On `test`** the same partition (saved in `P3` `tag_overlap.test`, not reported) gives −0.0074 (n=16) and −0.0314 (n=4). There is no gain on tag-word queries.
- **Why it matters:** It is the report's main analysis section, and its conclusion is contradicted by the project's own saved data. The defense will ask why ensembling shows the same pattern. It also reports only the split that fits the story.
- **Exact fix:**
  1. In `src/analysis_part3.py`, add the partition per component on `final` (prompt_ensemble − baseline, ensemble_tag_blend − prompt_ensemble), using `final_per_query_by_candidate`. Also add each group's raw-CLIP mean, which is already saved. Then rerun it.
  2. In `BR` §3.5, show both splits' partition tables, and replace the paragraph at `BR:1266-1279` with (numbers generated from `P3`):
  > "The gain is +0.1187 on queries that share a tag word and −0.0104 on queries that do not. This split does not isolate the tag blend, for two reasons. First, prompt ensembling alone, which never sees the tags, shows the same pattern on the same queries (+0.0691 against −0.0172). The tag blend adds only +0.0495 and +0.0068 on top of it. Second, the groups differ in difficulty: raw CLIP scores 0.655 on the tag-word queries and 0.806 on the others, so the first group has more room to improve. On the `test` split the same partition shows no gain in either group (−0.0074 and −0.0314). At twenty queries per split, the data cannot tell a lexical-overlap effect apart from a difficulty effect. The frozen configuration was not changed in response to this analysis. A future version should check the tag blend against judgments written without the tags in view."
  3. Delete "Prompt ensembling, which has no such confound, is the component that can be defended."
  4. Fix the docstring at `src/analysis_part3.py:13-19` to match (see P3-13).
- **Status:** checked
- **Stage 1 claim IDs:** 51 (also 48, 50)

### P3-03
- **Title:** The tag weight is not chosen by cross-validation. It is the best of 6 plain means on the same 20 dev queries, and that is how `ensemble_tag_blend` beat prompt ensembling.
- **Severity:** must fix
- **Fix type:** limitation (the frozen choice stays; wording only)
- **Location:** `src/run_feature_b.py:86-96`, `:150-151`; `src/curator.py:304-343`; report text at `BR:1163`, `BR:1181-1184` (REPORT.md:553), `BR:1201-1203` (REPORT.md:565); `README.md:123-125`
- **Evidence:** `part3_cv_insample.py`:
  - `grid['0.00'] == dev_cv['prompt_ensemble']: True`. Weight 0 *is* ensembling, so the tag blend can never lose to it.
  - `no_op build used for the tag grid (fits nothing): True`, and the fold sizes are `[4, 4, 4, 4, 4]`. So the "CV" mean is the plain mean over all 20 dev queries.
  - The selection compares these in-sample, best-of-6 scores against honest CV scores for the fusion ranker and the head.
  - The winning margin is `+0.0076` against a fold s.d. of `0.143–0.159`.
- **Why it matters:** The report says selection "scores every configuration only on development queries it was not fitted on" (REPORT.md:553), and this is false for the configuration it ships. It is the obvious statistics question in the defense. The frozen choice cannot change, so the text must say what really happened.
- **Exact fix:**
  1. At `BR:1181-1184`, replace "which scores every configuration only on development queries it was not fitted on" with:
  > "which scores every *trained* configuration (the fusion ranker and the head) only on development queries it was not fitted on. Configurations with nothing to train (raw CLIP, prompt ensembling and each tag weight) have nothing to fit, so their score is simply their mean over all 20 development queries."
  2. At `BR:1163`, rename the column to "dev nDCG@5 (5-fold CV if trained, else dev mean)".
  3. At `BR:1202-1203`, replace "selected by cross-validated nDCG@5 on development queries" with "selected by the highest development nDCG@5 (see §3.3)".
  4. Add to §3.6 Limitations:
  > "**How the tag weight was chosen.** The tag weight 0.1 is the best of six values on the same 20 development queries it is scored on, and weight 0 is plain prompt ensembling, so the tag blend could not score below ensembling in this comparison. Its development advantage over ensembling (0.7893 against 0.7818) is much smaller than the spread across folds (s.d. about 0.15), so the development data does not really separate the two. The configuration stays frozen; this is a limitation of the selection, not a result."
  5. In `README.md:123-125`, add: "The single tag weight has nothing to train and is picked on all 20 dev queries."
- **Status:** checked
- **Stage 1 claim IDs:** 30, 38, 69 (also 24)

### P3-04
- **Title:** The held-out history is told wrongly: `test` is called a "negative control" and "the evidence the CV fix was necessary", `dev` is "where every decision is made", and `final` was "scored once" and "never scored under any protocol".
- **Severity:** must fix
- **Fix type:** mechanical (wording). The history itself needs **team only** confirmation (see the questions below).
- **Location:** `BR:1142-1144` (REPORT.md:521-525), `BR:1185-1192` (REPORT.md:553-555), `BR:1208-1209` (REPORT.md:568, 579)
- **Evidence:**
  - The `test` table holds the tag blend against raw CLIP (`FB` `heldout.test.per_query` has only `baseline` and `improved`; `part3_recompute.py`). The head was never scored on `test` in a saved run (P3-01), so the table cannot show that the fix was needed. "Negative control" is the wrong term: it means a case where no effect is expected.
  - `test` was used to detect the problem (REPORT.md:553), so not every decision was made in `dev`.
  - Each run of `run_feature_b.py` scores `final` for all 5 candidates (`src/run_feature_b.py:189-199`; `part3_recompute.py`: `candidates scored on 'final' … 5`).
  - Nothing records how many runs scored `final`.
  - `src/curator.py:13-20` still describes an older design, with the tag blend as "an ablation, not the headline result" and the head as the main improvement. That suggests the headline changed after the `test` split had been seen.
- **Why it matters:** These are the report's integrity claims, and the defense will test them ("which split did each decision use?"). Stated wrongly, they make the honest parts look doubtful too.
- **Exact fix:**
  - `BR:1142-1144` roles:
    - dev: "develop and select (see §3.3 for how)"
    - test: "first held-out split; already scored once under the flawed protocol"
    - final: "main held-out split, written after that run and scored after the configuration was frozen"
  - `BR:1186-1187`: replace "a third split of 20 freshly written queries was added to give a test set that had never been scored under any protocol" with "a third split of 20 new queries was written (see §3.1) to give a test set that had not been scored before the corrected configuration was frozen".
  - `BR:1188-1192`: replace the paragraph with:
  > "Both held-out splits are reported below. The `test` split is reported for transparency, but it is not a clean estimate: it had already been scored once, and the corrected protocol was designed after seeing that result. The `final` split is the main result. In the run that produced these numbers, the configuration was chosen before either held-out split was scored. In the same run, the other four candidates were also scored on `final`, for the ablation table only."
  - `BR:1208-1209` roles: test → "reported for transparency; already scored once under the flawed protocol"; final → "main held-out result".
  - **Team confirms:** were prompt ensembling and the tag blend already candidates in the first version? Was `run_feature_b.py` run more than once after the `final` queries existed?
- **Status:** checked (text against code and JSON). The history is not checked (needs: the team's account or the agent logs of the first run).
- **Stage 1 claim IDs:** 13, 14, 33, 34, 40, 80 (also 35)

### P3-05
- **Title:** Human claims about the queries ("written by hand", "before any model was run", "tags were visible", "freshly written"), plus an internal contradiction: the `final` queries were written *after* models had been run.
- **Severity:** must fix
- **Fix type:** team only
- **Location:** `BR:1132-1140` (REPORT.md:519); `BR:1186` (REPORT.md:553); `README.md:62`; `EXPLAINER.md:245`; `src/run_feature_b.py:5-6`, `:65-66`; `Q` key `about`
- **Evidence:**
  - Only assertions exist; no file records who wrote the queries or when.
  - The draft was made mostly with AI, and the plan's human-claims check applies (`review/ai-rules.md`).
  - Contradiction: §3.1 says all sixty judgments were written "*before* any model was run on them". But §3.3 and `Q` `about` ("written later … with no model output visible") say the 20 `final` queries were written after the first run had been scored. Whoever wrote them had already seen CLIP results on `dev` and `test`.
  - `Q`'s sha256 is identical in all FREEZE files from 2026-12-08 21:45 UTC (`part3_freeze_coverage.py`: `eval/feature_b_queries.json covered, MATCH`). That proves only that all 60 queries existed by then.
- **Why it matters:** The report's argument that the evaluation is not circular rests on these sentences, and "who wrote the queries?" is a near-certain defense question.
- **Exact fix:** The team writes down who wrote the queries and judgments (person or agent), when, and with what visible (images, tags, model outputs). Then, in `BR:1132-1140`, replace "The judgments were written by hand from the paintings themselves *before* any model was run on them" with the true version. Template:
  > "The queries and judgments were written by [a team member / an AI agent working from the painting images], with the gallery tags visible. The `dev` and `test` queries were written before any retrieval model was run; the `final` queries were written after the first run (§3.3), by the same procedure, without looking at any model ranking."

  Make the same change in `README.md:62` ("60 hand-written queries" → "60 queries written by …") and in the `run_feature_b.py:5-6` docstring. Do **not** edit `Q`'s `about` text: the file is hashed in every FREEZE record. State the correction in the report and in `CODE_GUIDE.md` instead. Note that `FB` `setup.judgments` keeps the old wording, because `run_feature_b.py` is never rerun.
- **Status:** not checked (needs: the team's account of who wrote the queries and when)
- **Stage 1 claim IDs:** 8, 9, 11, 32, 67, 78, 92

### P3-06
- **Title:** §3.6 successes and failures: the failure example is actually a success, two examples are dev queries with no saved results, and "improves it consistently" is false.
- **Severity:** must fix
- **Fix type:** mechanical
- **Location:** `BR:1281-1291` (REPORT.md:618-620)
- **Evidence:** `part3_examples.py`:
  - "thick impasto paint" is q41 (`final`): raw 0.798 → chosen **0.978**, above the split mean of 0.723.
  - "nightclub" (q03) and "melancholy" (q37) are `dev` queries, and no per-query dev result is saved.
  - Real weak held-out queries: q52 "tiny separated brush dots in blue and green" 0.206 → **0.000**; q36 0.362 → 0.266; q45 0.600 → 0.275.
  - Real successes: 8 held-out queries score 1.000 under raw CLIP (q04, q14, q20, q22, q40, q42, q47, q55). The improvement helps most on q58 (0.631 → 1.000), q57 (0.434 → 0.852) and q30 (0.247 → 0.639).
  - `part3_partition.py`: prompt ensembling against raw CLIP on `final` is `better 7, worse 4, same 9`, with CI [−0.0185, +0.0787] (`P3` `components_on_final_split.prompt_ensemble`). The chosen config is `better 8, worse 7` on `final` and `better 4, worse 7` on `test`.
- **Why it matters:** The assignment asks for successes and failures. An examiner who looks up q41 finds the opposite of what the report says.
- **Exact fix:** Replace `BR:1281-1291` with text whose numbers are looked up from `FB` per-query rows by query id, not typed in:
  > "**Successes.** Raw CLIP is already strong on queries about concrete subject matter. Eight of the 40 held-out queries get a perfect nDCG@5 of 1.000 from raw CLIP, for example "flowers arranged in a vase on a table" and "a small boat on calm water". The improved configuration helps most where raw CLIP is weak: "a bridge crossing over water" (0.631 → 1.000), "stylised human figures with simplified faces" (0.434 → 0.852).
  > **Failures.** The weakest queries describe technique, composition or colour rather than subject: "tiny separated brush dots in blue and green" (0.206 with raw CLIP, 0.000 improved), "strong diagonal perspective lines leading into the distance" (0.600 → 0.275), "harsh contrast between bold complementary colours" (0.362 → 0.266). The gain is not consistent: on `final` the improved configuration is better than raw CLIP on 8 queries and worse on 7, and on `test` better on 4 and worse on 7. Prompt ensembling alone is better on 7 `final` queries and worse on 4, and its 95% interval [−0.019, +0.079] includes zero. Only two held-out queries describe a mood, too few to judge."

  Remove the "nightclub" and "melancholy" examples. Optionally add the example figure (Cheap win 1).
- **Status:** checked
- **Stage 1 claim IDs:** 54, 57, 58, 60 (also 56)

---

## Should fix

### P3-07
- **Title:** Part 3 never describes the gallery or says what was reused. The 20 paintings and their tags are the course starter kit's, and there is no source, licence, list, "Post-Impressionist" statement or CLIP citation.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `BR:1125-1140` (REPORT.md:515-519)
- **Evidence:**
  - `diff ai-art-studio-2027-students/materials/styles/manifest.json materials/styles/manifest.json` gives SAME. All 20 `.jpg` files are byte-identical (`cmp`).
  - The starter `DATA.md:5` says the paintings are Art Institute of Chicago open-access images, CC0.
  - `grep -n -i "art institute\|post-impression\|Radford\|open_clip\|reuse" reports/REPORT.md` finds nothing.
  - The assignment requires "at least 20 different Post-Impressionist paintings" and says "Clearly identify what you reused and what you implemented".
- **Why it matters:** "Describe the data" is a required item in the Part 3 outline, and "what we reused" is on the plan's Stage 4 checklist. The tags are central to §3.5, yet the report never says where they came from.
- **Exact fix:** Add at the start of §3.1 (`BR:1126`):
  > "**Data and what was reused.** The gallery is the 20 paintings supplied with the course starter kit (`materials/styles/`): public-domain images from the Art Institute of Chicago open-access collection (CC0), by van Gogh (7), Cézanne (3), Seurat (2), Gauguin (2), Toulouse-Lautrec (2), Signac, Cross, Redon and Vuillard, dated 1883–1905. Each painting's title, artist and descriptive tags come from the starter kit's `manifest.json`; we did not write or change them. CLIP (Radford et al., 2021) is used through the `open_clip` library with OpenAI's pretrained weights and is never trained. We built the 60 queries and judgments (see below), the prompt ensemble, the tag blend, the two trained rankers and the evaluation."

  Add the CLIP and AIC references to the report's reference list.
- **Status:** checked
- **Stage 1 claim IDs:** –

### P3-08
- **Title:** The report never says why the team chose Feature B, or why these improvements.
- **Severity:** should fix
- **Fix type:** team only
- **Location:** `BR:1125-1129` (§3.1), `BR:1150-1160` (§3.2)
- **Evidence:** The Part 4 outline item 3 says "Explain what the feature does and why you chose your approach". The §3.1 and §3.2 text gives what and how, but no reason for choosing B over A/C/D, and none for choosing these candidates.
- **Why it matters:** The outline requires it, and "why this feature, why this approach?" is a standard defense question (plan, assumed format).
- **Exact fix:** The team writes 2–3 sentences, added after the first paragraph of §3.1. Template:
  > "We chose Feature B because [team's reason]. The candidates follow the assignment's three suggestions: adapting text prompts (prompt ensembling), combining similarity scores (the tag blend) and training a lightweight ranking component (the fusion ranker and the diagonal head)."
- **Status:** not checked (needs: the team's reasons)
- **Stage 1 claim IDs:** –

### P3-09
- **Title:** The training of the two rankers is not described: optimiser, steps, learning rate, margin, the decay grid and its edge choice, and the head's best-snapshot rule.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `BR:1158-1160` (REPORT.md:538)
- **Evidence:**
  - Settings in code: `src/curator.py:273-275` (fusion: 400 epochs, lr 0.05, margin 0.5, start 0.5 at :291) and `:346-349` (head: 300 epochs, lr 0.05, weight decay 0.02, margin 0.05).
  - The decay grid is at `src/run_feature_b.py:45`, and `FB` `grids.selected_fusion_weight_decay` = 1.0, the largest value tried. `part3_cv_insample.py`: `selected 1.0 (grid edge); range of CV scores 0.7521..0.7625`.
  - The head keeps the best of every 10th step by nDCG@5 on its **own training queries** (`src/curator.py:394-402`; `part3_cv_insample.py` line 398).
- **Why it matters:** The outline asks to "describe … any training or fine-tuning". The defense will ask about the loss and how the head was stopped.
- **Exact fix:** Append to item 3 at `BR:1158-1160`:
  > "Both are trained with Adam on a pairwise hinge loss over every (relevant, non-relevant) painting pair of each training query. Fusion ranker: 4 weights starting at 0.5, 400 steps, learning rate 0.05, margin 0.5, L2 weight decay chosen from {0.01, 0.05, 0.1, 0.3, 1.0} by 5-fold CV (1.0, the largest value tried; all five scores lie within 0.011). Diagonal head: 512 log-weights starting at 0 (plain CLIP), 300 steps, learning rate 0.05, margin 0.05, L2 0.02. The snapshot kept is the one with the best nDCG@5 on its own training queries, so this is not early stopping on validation data."

  Cite `src/curator.py:273-275, 346-349` as the source of the settings.
- **Status:** checked
- **Stage 1 claim IDs:** – (related: 89, 91)

### P3-10
- **Title:** The held-out queries are new wordings for the same 20 paintings. 23 of 40 have exactly the same grade-2 targets as some dev query, and the report never says so.
- **Severity:** should fix
- **Fix type:** limitation
- **Location:** `BR:1292-1297` (§3.6 Limitations, REPORT.md:622)
- **Evidence:** `part3_query_overlap.py`: `held-out queries whose grade-2 painting set equals some dev query's: 23/40`. For example, q42 "a small boat on calm water" and q58 "a bridge crossing over water" (final) have the same target as dev q11 "a river with a bridge and a small boat". The word overlap is low (Jaccard ≤ 0.25), so the wording is new, but the targets are not.
- **Why it matters:** "Held out" here means new phrasings, not new paintings. The trained rankers (and the tag text) can profit from painting-specific patterns learned on dev. An examiner who knows retrieval will ask about this.
- **Exact fix:** Add to `BR` §3.6 Limitations. The count is to be produced by `analysis_part3.py` (add the same-target count), not typed in:
  > "**New queries, same paintings.** The gallery is fixed, so the held-out queries describe the same 20 paintings as the development queries; 23 of the 40 have exactly the same clearly relevant paintings as some development query. The held-out splits therefore measure how well retrieval handles new descriptions of known paintings, not new paintings."
- **Status:** checked
- **Stage 1 claim IDs:** –

### P3-11
- **Title:** The feature is for describing a painting's *style*, but most held-out queries describe *subject matter*. That is exactly where CLIP is strong, so the headline numbers overstate the use case.
- **Severity:** should fix
- **Fix type:** limitation (the frozen query set stays; wording plus a team-labelled grouping)
- **Location:** §3.1 / §3.6, `BR:1126-1129`, `BR:1281-1297`
- **Evidence:**
  - The assignment's examples are style descriptions ("short, visible brushstrokes and warm colors", "geometric shapes with strong outlines").
  - `part3_examples.py` uses the reviewer's **provisional** labels of the 40 held-out queries. Raw CLIP scores **0.896** on the 23 subject queries, **0.549** on the 7 colour or light queries, **0.539** on the 8 technique queries, and 0.758 on the 2 mood queries.
- **Why it matters:** It is the true "successes and failures" finding, and it supports the report's own claim that subject queries do best and technique queries worse, with held-out data instead of dev anecdotes. It also heads off the defense question "do your queries test what the feature is for?"
- **Exact fix:**
  1. The team checks or corrects the labels in `review/checks/part3_examples.py` (`TYPE`). Then they go into a new file (for example `eval/feature_b_query_types.json`), **not** into `Q`, which is frozen.
  2. `analysis_part3.py` groups the saved per-query rows by type, and §3.6 reports the table.
  3. Add to Limitations:
  > "**What the queries test.** The curator is meant for descriptions of a painting's style, but 23 of the 40 held-out queries describe what is painted rather than how. Raw CLIP averages 0.896 nDCG@5 on those and 0.539 on the 8 technique queries, so the overall scores overstate performance on the style descriptions the feature is for."
- **Status:** checked (the numbers); the labels are not checked (needs: the team's confirmation of the query types)
- **Stage 1 claim IDs:** – (supports 57 and 58 after the fix)

### P3-12
- **Title:** The app and the Models tab show one held-out number, the `final` split's 0.784, labelled just "held-out". The checkpoint stores it under the key `test_metrics`.
- **Severity:** should fix
- **Fix type:** mechanical (display text only; `curator.pt` stays frozen)
- **Location:** `student/engine.py:250-259` (model card), `:464-476` (`match_style` method line); `src/run_feature_b.py:213-216`
- **Evidence:** `run_feature_b.py:213-216` saves `heldout.final.improved` under `"test_metrics"` (it falls back to `test` only if `final` is missing). The engine prints it as "held-out nDCG@5 … P@1 …". The `test` split's −0.012 is shown nowhere in the app.
- **Why it matters:** The demo screen shows only the better of the two splits, with a misleading label, while the report says the effect is not resolvable. An examiner will notice it during the demo. This may overlap with the app reviewer's list.
- **Exact fix:** At `student/engine.py:257-258` and `:473-475`, change "held-out nDCG@5" to "nDCG@5 on the held-out 'final' split". Optionally add the `test` result, read from `reports/feature_b_results.json` if present. Add a comment at `engine.py:254`: "`test_metrics` in curator.pt holds the 'final' split (run_feature_b.py:213)".
- **Status:** checked (code). The on-screen text is not checked (needs: the real `curator.pt`, torch, open_clip, and a run of the app).
- **Stage 1 claim IDs:** –

### P3-13
- **Title:** Stale docstrings and comments in the Part 3 code contradict the report: the tag blend "not the headline", the head as the main improvement with "early stopping", test "used exactly once", the result "clearly better", "caveat closed".
- **Severity:** should fix
- **Fix type:** mechanical (comments only; no behaviour change)
- **Location:** `src/curator.py:8-23`, `:350-354`; `src/run_feature_b.py:3-19`; `src/analysis_part3.py:5-19`; `Q` `about` (do not edit)
- **Evidence:**
  - `FB` `chosen.name` = `ensemble_tag_blend` and `chosen.use_head` = false, which contradicts `curator.py:13-20`.
  - `curator.py:398` scores the training queries for "early stopping".
  - Inside CV, `train_head` gets 16 queries (`run_feature_b.py:118-124`), not "the 20 dev queries" (`curator.py:352`).
  - `analysis_part3.py:6` says the improvement is "clearly better" on `final`, but its CI [−0.026, +0.151] includes 0 (`P3`).
  - `analysis_part3.py:18-19` says the caveat is "closed quantitatively".
- **Why it matters:** The examiners read the code, and the defense includes "open a main file and explain it". `curator.py` and `run_feature_b.py` are main files.
- **Exact fix:**
  - `curator.py:8-23` →
  > "Improvement candidates (compared in run_feature_b.py): 1. prompt ensembling … 2. tag blend — the painting's tag text is mixed into the score with one weight; this is the frozen configuration (weight 0.1). Caveat: the queries were written with the tags visible (report §3.5). 3. two trained rankers — a 4-weight fusion and a 512-weight diagonal head, both with a pairwise hinge loss; both were rejected by cross-validation and are kept as ablations. run_feature_b.py saves the chosen configuration to student/checkpoints/curator.pt and the engine loads it. The test split was scored once under an earlier, flawed protocol; the final split is the clean held-out split (report §3.3)."
  - `curator.py:350-354` →
  > "Fits on the queries it is given (16 per CV fold, or all 20 dev queries for the in-sample refit). Every 10 epochs it scores those same training queries and keeps the best snapshot. That is a training-score snapshot, not early stopping on validation data. Held-out queries are never used."
  - `run_feature_b.py:8-12` →
  > "dev: develop and select; trained candidates are scored by 5-fold CV inside this split, while parameter-free ones (including each tag weight) just get their dev mean / test: first held-out split, already scored once under the flawed protocol / final: clean held-out split; each run scores it for the chosen config and, for the ablation, every candidate".

    In `:17`, change "(1 parameter)" to "(1 weight, picked from a grid on all dev queries)".
  - `analysis_part3.py:6` → "and better on the clean one, though its 95% interval includes zero". `:18-19` → "The partition does not isolate the tag blend by itself; see the per-component split (report §3.5)."
  - Do not edit `Q` `about` (its hash is in every FREEZE record). Record its known inaccuracy in `CODE_GUIDE.md`.
  - Hash these files before and after the edit and confirm with `git diff` that only docstrings changed.
- **Status:** checked
- **Stage 1 claim IDs:** 88, 89, 90, 91, 93

### P3-14
- **Title:** The README's Part 3 reproduce steps leave out `analysis_part3`, and the README points to the wrong file for "why the third split exists".
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `README.md:98-99`, `README.md:123-126`
- **Evidence:** `run_all.sh:100` runs `src.analysis_part3`, which writes `P3`. `BR:1120` needs `P3` for every CI and for §3.5. `FB` has no text on why a third split exists; that is in `Q` `about` and `splits.test`.
- **Why it matters:** The reproduction instructions are incomplete: following the README gives a report without CIs and without §3.5. The plan requires the run order to be the same in `run_all.sh` and the README.
- **Exact fix:**
  1. After `README.md:99`, add `python -m src.analysis_part3                 # bootstrap CIs + tag-overlap check (reads the JSON only; safe to rerun)`.
  2. At `README.md:125-126`, replace the sentence with: "`reports/feature_b_results.json` records the head's in-sample versus cross-validated gap; the `about` note in `eval/feature_b_queries.json` and report §3.3 explain why a third split exists."
  3. Also mark `run_feature_b` as "never rerun: it refits and overwrites `curator.pt` and the results".
- **Status:** checked
- **Stage 1 claim IDs:** 68, 70

### P3-15
- **Title:** The freeze record does not cover most of Part 3's frozen method. The tags used at inference, the scoring code, and the results file are unhashed, and the real `curator.pt` has never been checked.
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `reports/FREEZE_after_review_fixes.json` (`files`); the team's own hash list (plan, Main rules)
- **Evidence:**
  - `part3_freeze_coverage.py`: `curator.pt` (pointer oid) and `Q` are covered and MATCH.
  - NOT covered: `materials/styles/manifest.json`, `src/curator.py`, `src/run_feature_b.py`, `src/analysis_part3.py`, `reports/feature_b_results.json`, `reports/part3_analysis.json`.
  - The manifest is byte-identical to the starter kit's (`diff` gives SAME), so the tags were not edited.
  - The engine takes its configuration (`tag_weight`, `ensemble`) from inside the real `curator.pt` (`student/engine.py:192-198`). In this repo that file is an LFS pointer.
  - `tests/run_tests.py:845-848` (`match_style`) SKIPs without `curator.pt`.
- **Why it matters:** The frozen Part 3 method includes the tags and the scoring code. A silent change to either changes what the app ranks without touching any hashed file. The plan requires the team's own hash list before Stage 3.
- **Exact fix:**
  1. Add the 6 uncovered files, with their current sha256 (printed by the script), to the team's hash list before Stage 3.
  2. On the inputs machine, check the real `curator.pt` sha256 against the LFS oid `05d5a709…`.
  3. Run a read-only check that loads it and asserts `config == {ensemble: True, tag_weight: 0.1, use_head: False, use_fusion: False, name: "ensemble_tag_blend"}` and `files` = the manifest order.
  4. Run `tests/run_tests.py` and confirm the `match_style` tests PASS, not SKIP.
- **Status:** checked (coverage). The real `curator.pt` is not checked (needs: the real `curator.pt` file, torch, open_clip with the CLIP weights).
- **Stage 1 claim IDs:** – (related: 83)

---

## Nice to have

### P3-16
- **Title:** Four general claims are stated as facts with no evidence: "tends to agree", "reduces sensitivity", "captions describe subjects far more often", "almost certainly seen".
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `BR:1136`, `BR:1154-1155`, `BR:1288-1290`, `BR:1293-1294`
- **Evidence:** There is no experiment in the repo for any of these. Nothing rephrases queries, and nothing tests CLIP's pretraining data (S1 rows 10, 19, 59, 62).
- **Why it matters:** These are small claims an examiner can ask "how do you know?" about.
- **Exact fix:**
  - `BR:1136` → "a judgment written after seeing a ranking could be pulled towards it".
  - `BR:1154-1155` → "which is meant to make the score less sensitive to the exact wording (we did not test rephrasings directly)".
  - `BR:1288-1290` → "a likely reason is that CLIP learned from web captions, which more often name what is shown than how it is painted".
  - `BR:1293` → "CLIP has probably seen these well-known paintings, or reproductions of them, during pretraining".
- **Status:** checked
- **Stage 1 claim IDs:** 10, 19, 59, 62

### P3-17
- **Title:** Presentation of tables and figures: unlabelled "± s.d.", a "parameters fitted" column that is misleading, "-0.0000", the component table with no lead-in, a hard-coded "both intervals include zero", the P@5 ceiling never stated, and a figure legend saying "5-fold cross-validated" for in-sample bars.
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `BR:1145-1146`, `:1163-1166`, `:1216`, `:1229`, `:1241-1246`, `:1196-1197`; `src/build_figures.py:377`, `:387`
- **Evidence:**
  - The s.d. is across 5 folds of 4 queries (`src/curator.py:342`).
  - The tag blend's "1 parameter" is grid-picked, not fitted.
  - REPORT.md:584 prints `-0.0000`.
  - REPORT.md:596-601 has no sentence saying the table is on `final` or for discussion only.
  - `BR:1229` prints "Both bootstrap intervals include zero" without checking `excludes_zero`.
  - `part3_recompute.py`: the max achievable P@5 is 0.540 / 0.550 / 0.470. The improved P@5 of 0.36 on `final` looks poor without that context.
  - In `reports/figures/part3_feature_b.png`, the legend covers the bars, and the "5-fold cross-validated" label also covers the in-sample tag-blend bar.
- **Why it matters:** Small clarity points that examiners notice, and they make the numbers easier to defend.
- **Exact fix:**
  - Header → "s.d. across 5 folds".
  - Tag blend "1" → "1 (picked from 6 values)".
  - Delta format: `f"{round(x, 4) + 0.0:+.4f}"`.
  - Before the component table: "On the `final` split, each candidate against raw CLIP. For discussion only; nothing was selected from this table:".
  - Make the "include zero" sentence conditional on `excludes_zero` for both splits.
  - Metrics line: add "P@5 cannot reach 1, because most queries have fewer than five relevant paintings; the best possible P@5 is {…} on `final`", computed from `Q`.
  - Figure legend → "dev (5-fold CV if trained, else dev mean)", placed outside the axes. Caption at `BR:1196` → "… against held-out `final` scores …".
- **Status:** checked
- **Stage 1 claim IDs:** –

### P3-18
- **Title:** `EXPLAINER.md` repeats wrong Part 3 claims: "Part 3 worked", `curator.pt` holds "gallery embeddings", held-out splits scored "once".
- **Severity:** nice to have (the plan already removes or replaces `EXPLAINER.md` before the zip)
- **Fix type:** mechanical
- **Location:** `EXPLAINER.md:72-73`, `:252-253`, `:326`
- **Evidence:**
  - `P3` gives −0.012 on `test` and +0.061 on `final`, and both CIs include 0.
  - `src/run_feature_b.py:204-217` saves no embeddings, and `curator.pt` is 5285 bytes (FREEZE).
  - `:189-199` scores `final` for all candidates.
  - `CODE_GUIDE.md:1237-1246` already lists these.
- **Why it matters:** A teammate studying from `EXPLAINER.md` would repeat these in the defense.
- **Exact fix:** Remove `EXPLAINER.md` from the submission and the study material, as the plan says. Until then, add a line at its top: "Superseded by CODE_GUIDE.md; contains known errors."
- **Status:** checked
- **Stage 1 claim IDs:** 72, 80, 83

### P3-19
- **Title:** A latent engine bug: the fusion weights are never passed to `Curator`, so the app would crash if `fusion_ranker` were the chosen configuration.
- **Severity:** nice to have (not active: the chosen config uses neither the head nor the fusion)
- **Fix type:** mechanical
- **Location:** `student/engine.py:196`; `src/curator.py:224-226`
- **Evidence:** `engine.py:196` passes only `head=`, while `curator.py:226` raises "fusion weights were never fitted" when `use_fusion` is set. `CODE_GUIDE.md` (run_feature_b part 6) notes the same.
- **Why it matters:** It is a code question examiners could ask ("what if CV had picked the fusion ranker?"), and the fix is one line.
- **Exact fix:** At `engine.py:196`, add `fusion=blob["fusion"].to(self.device) if blob.get("fusion") is not None else None` to the `Curator(...)` call.
- **Status:** checked (code reading). Running it is not checked (needs: torch, the real `curator.pt`).
- **Stage 1 claim IDs:** –

---

## Counts

| | must fix | should fix | nice to have | total |
|---|---|---|---|---|
| problems | 6 (P3-01 … P3-06) | 9 (P3-07 … P3-15) | 4 (P3-16 … P3-19) | 19 |

| Fix type (primary) | count | IDs |
|---|---|---|
| mechanical | 12 | 04, 06, 07, 09, 12, 13, 14, 15, 16, 17, 18, 19 |
| changes results | 2 | 01, 02 |
| team only | 2 | 05, 08 (P3-01 and P3-04 also need team confirmation of the history) |
| limitation | 3 | 03, 10, 11 |

Every Stage 1 row marked contradicted (13, 30, 34, 51, 54, 58, 68, 70, 72, 80, 83, 88, 89, 90, 91, 93), no saved evidence (10, 14, 19, 25, 28, 33, 40, 57, 59, 60, 62) or human claim (8, 9, 11, 32, 67, 78, 92) is covered above.

---

## Cheap wins

1. **A retrieval-examples figure.** For 2 successes (for example q58, q57) and 2 failures (q52, q45), show the query and the top-5 thumbnails from the saved `top5` lists in `FB`, raw CLIP above and improved below, with relevant paintings outlined by grade. This needs only matplotlib and PIL, no torch, and goes in `src/build_figures.py`. It turns §3.6 from text into the "examples of successes and failures" the assignment asks for.
2. **The query-type breakdown** (P3-11). The team confirms the 40 labels, and `analysis_part3.py` groups the saved per-query rows. Provisional result: raw CLIP 0.896 on subject queries against 0.539 on technique queries. This gives §3.6's main claim held-out evidence instead of dev anecdotes.
3. **A pooled 40-query interval** in `analysis_part3.py`, to back "positive on average, too small to resolve" with one number. `part3_partition.py` (python `random`, so slightly different from numpy) gives nDCG@5 +0.0242 [−0.0268, +0.0788], AP +0.0503 [+0.0023, +0.0989], P@1 +0.100 [−0.050, +0.250]. If it is reported, say that AP was not the pre-chosen main metric.

## For the question bank

1. *"Your tag weight was 'selected by cross-validation'. On which queries was 0.1 actually chosen, and could the tag blend have lost to prompt ensembling?"* → `src/run_feature_b.py:86-96`, `src/curator.py:304-343`; P3-03; `review/checks/part3_cv_insample.py`.
2. *"§3.5 blames the gain on tag-word overlap. Why does prompt ensembling, which never sees the tags, show the same +/− pattern, and what does the `test` split say?"* → P3-02; `review/checks/part3_partition.py`; `P3` `tag_overlap.test`.
3. *"Where does 0.729 come from? Show us the first run. Who changed the protocol, and after seeing what?"* → `src/build_report.py:1179`; P3-01, P3-04; `FB` `grids.diagonal_head_in_sample_vs_cv`, `heldout.final_all_candidates.diagonal_head_512`.
4. *"Who wrote the 60 queries and judgments, when, and with what on screen? Were the `final` queries written after you had seen CLIP rankings?"* → P3-05; `eval/feature_b_queries.json` `about`; the team's agreed answer.
5. *"Why did 512 weights overfit 20 queries, and what would a trained ranker need to work? Are your held-out queries really new, given that 23 of 40 target the same paintings as dev queries?"* → `src/curator.py:346-407`; `FB` `grids.diagonal_head_in_sample_vs_cv` (0.975 vs 0.773); P3-10; `review/checks/part3_query_overlap.py`; course ch01 §2 (overfitting).
