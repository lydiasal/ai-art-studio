# Stage 2 result: one ranked problem list

**15 December 2026.** Merged from the four first-pass lists (`part1.md`, `part2.md`, `part3.md`, `app.md`) and their second passes, plus today's duplicate check (`review/checks/stage2_duplicates.py`, `stage2_duplicate_impact.py`, outputs in `review/checks/out/`). This is the list Stage 3 ("Fix", 20–23 December) works from.

**Blinding.** This file says nothing about the results on the 20 final photos. Those problems are in `RANKED-SEALED.md`. Do not open that file until you have done the blind rating.

**How it was merged**
- The second-pass verdict wins: its final severity and its corrected fix are used. "Evidence wrong" items are kept, with the second-pass note.
- Problems that rewrite the same lines are one entry, with one combined fix and one PR (this also settles PA-X2). Every original ID is listed under "Covers", and the index at the end shows where each one went. No problem was dropped.
- "Changes results" means May approves before merging. "Limitation" means the frozen method stays and only the wording changes.
- **Frozen, never edited:** the 8 `.pt` files, `student/checkpoints/*.json`, the FREEZE records, the five frozen Part 2 files (`src/nst.py`, `src/enhance.py`, `src/style_classifier.py`, `src/run_eval20.py`, `src/metrics_style.py`) and `eval/feature_b_queries.json`. Report text changes only in `src/build_report.py` (BR below).
- **Numbers rule:** a number made only by a `review/` script never goes into the report. Each entry that adds a number says where it comes from: computed in BR from submitted files, or from a new submitted script, or left out.
- **Real-weights run: done (15 December).** The test suite and every engine method ran with the real weights (`checks/out/stage2_real_weights_summary.md`). Entries that waited on it are updated below.

Short names: BR = `src/build_report.py`; FB = `reports/feature_b_results.json`; P3 = `reports/part3_analysis.json`; Q = `eval/feature_b_queries.json`. "part2.md P2-01 step 3" points to the original text, which is used as written unless the entry says otherwise.

---

## 1. Summary

**Entries by severity and fix type** (62 entries; the fix type is the main one when an entry mixes several)

| | Mechanical | Changes results (May approves) | Team only | Limitation | Total |
|---|---|---|---|---|---|
| Must fix | 10 | 2 | 7 | 4 | **23** |
| Should fix | 16 | 0 | 7 | 4 | **27** |
| Nice to have | 8 | 0 | 2 | 2 | **12** |
| **Total** | **34** | **2** | **16** | **10** | **62** |

The 62 entries cover 106 of the 107 original problems (26 Part 1, 27 Part 2, 21 Part 3 and 33 app, each count including the second-pass additions). The 107th, PA-X2, asked for exactly this merge. The human claims H1–H9 are in "Team must answer".

**What blocks them** (an entry can be blocked in more than one way)

| Blocked by | Entries |
|---|---|
| Nothing: can start now | **29** |
| A team answer (wholly: 14, partly, e.g. one sentence: 14) | **28** |
| A missing input | **9** (R-06, R-14, R-17, R-21, R-27, R-30, R-31, R-42, R-46) |
| After the blind rating (wholly or one step) | **7** (R-02, R-03, R-04, R-15, R-28, R-29, R-42) |
| Pending: real-weights run | **0** (the run is done; R-15, R-24, R-28, R-45 updated) |

**Do first, before any other Stage 3 fix:** R-01 (protect the blind rating), R-02 (commit the scoring code before anyone scores), R-24 (our own hash list), R-25 (`run_all.sh` guard), R-26 (`.gitignore`).

---

## 2. The ranked list

### Must fix

#### R-01 · Protect the blind rating: some fixes and checks show what the baseline looks like
- **Covers:** P2-X2; P2-10 (second-pass correction 1, the `RATERS` note); the merge note on PA-06 (the Generate check)
- **Fix type:** team only (scheduling and one internal file)
- **Area:** `review/blind-rating.md`, the Stage 3 schedule
- **The fix:**
  1. `review/blind-rating.md` already lists `style_grid/`, `candidate_sheets/` and the §2.3–2.5 figures. Add: `reports/figures/optimizer_comparison.jpg` and the other §2.2 figures; `review/problems/RANKED-SEALED.md`; and "the app's Generate tab in either mode, and any saved Generate output image".
  2. Fix its "rater count" paragraph: `RATERS` only decides which blank ballots `build` writes; `score` reads every `ballots/*.csv`. With the draft's prepared folder, copy a blank ballot to `rater3.csv`. **Settled 17 December:** the raters are May and Adi (Lydia has seen the results), so the two existing ballots are enough (`review/blind-rating.md`).
  3. Everything marked "after blind rating" below waits until both ballots are in: R-02 (§2.7 text), R-03 (re-pick), R-04, R-15 (Generate check), R-28 (enhanced-caption check), R-29, R-42.
- **Blocked by:** nothing (do today)
- **Evidence:** the baseline is one fixed setting (uniform, 1e6, `style_policy.json`), and the strips, optimiser figure and candidate sheets all show it (part2-second-pass.md P2-X2). The app check in the plan includes "Generate in both modes", which labels each output on screen. The engine-run script already strips images (`checks/stage2_engine_run.py`).

#### R-02 · Preference-study scoring: fix it and commit it before anyone scores
- **Dropped 18 December (R-02c):** May removed the preference study from the report; the ballot is not scored. The scoring fix (R-02, R-02b) stays in `src/preference_study.py`, unused.
- **Covers:** P2-10; PA-17 (the §2.7 attempt-1 part)
- **Fix type:** mechanical (code); the ratings are the team's
- **Area:** `src/preference_study.py`; report text in BR §2.7
- **The fix:**
  - Agreement (`:233–244`): raw agreement for every pair of raters, and their mean. No Fleiss' kappa (not in the course).
  - Pooling (`:246–256`): per item and question, count each method's votes, ignoring ties; the method with more votes wins the item, and an equal count drops it. Sign test over items (at most 20). Keep the per-rater tests.
  - `:10`, `:128`, `:181`: "balanced: exactly half of the items have the baseline on the left, in a seeded random order".
  - `:49`: `RATERS = ("rater1", "rater2", "rater3")` (harmless; only affects `build`).
  - Merge this PR and write its commit in `review/blind-rating.md` **before** anyone runs `score`. Do not rerun `build` if the prepared folder is used.
  - BR `:894`: "three forced choices" → "three questions per pair, each answered A, B or tie".
  - BR `:888–920`: if `reports/preference_study_attempt1/` is missing, print a `!!` line instead of dropping the paragraph; `:920` "so the claim can be checked" → "(kept by the team; not in the code zip)", or add the folder to the zip (R-17). What the paragraph itself says is decided in the sealed list.
  - After the rating: rewrite BR `:945–957` with the real result, as it is.
- **Blocked by:** nothing for the code (do before scoring); after blind rating for the §2.7 text; the rating itself needs input `eval/content20/` or `reports/preference_study/`
- **Evidence:** `preference_study.py:233–236` compares `names[0]` and `names[1]` only; `:246–256` adds rater × item (part2.md P2-10, part2-second-pass.md P2-10).

#### R-03 · §2.5: the "human pick" was made during implementation, μ = 16 has no saved source, and the λ sentence is false
- **Done 18 December:** §2.5 λ sentence corrected (4 of 7); the picks are "the reference picks in `reports/human_candidate_picks.json`", with no word on who made them; μ agreement and range computed at build time and stated as a limitation. No re-pick.
- **Covers:** P2-01, P2-02, P2-12; PA-05 (README:92); H2
- **Fix type:** team only (who picked, how μ was set), then wording and a limitation
- **Area:** report text BR `:726–752`; `README.md:92`
- **The fix (final text):**
  - BR `:726–728` and caption `:751–752`: part2.md P2-12 text ("At four of the seven λ values … nearly degenerated into a global style-weight setting"; caption "at most two … only one at most λ values"). Count from `enhance_tuning.json` → `lambda_selection.*.picks`.
  - BR `:728–732`: part2.md P2-01 step 3 text ("a pick made during implementation (not an independent human rater; see `reports/human_candidate_picks.json`) …").
  - BR `:736–742`, one combined text: "…and agrees with the saved pick of the style-weight multiplier on {4} of {6} development pairs, but never on the exact candidate ({0} of {6}). That is not significantly above chance (about 1 in 10 by luck, with a 1-in-3 chance per pair), and it was measured on the same six pairs μ was set on. μ = 16 was set by hand during development [team's account]; no saved script sweeps it. Recomputing the objective on the saved development runs gives the same picks for μ = 16 to 20, and agreement on only {2} of {6} for μ = 2 to 14. With six development pairs this is weak support, so we state it as a limitation, not a tuned optimum."
  - `README.md:92`: "# uses reports/human_candidate_picks.json (picks made during implementation, see the file)".
  - Optional, **after blind rating:** each of us picks the best candidate on `candidate_sheets/` with labels covered; if done, the report says it was done after the freeze.
- **Numbers:** computed in BR at build time: argmax of log(`full_target_prob`) + μ · `ssim_content` over `enhance_tuning.json` → `pairs`, μ from `style_policy.json`, compared with `human_candidate_picks.json` → `picks`; the chance tail with `math.comb`. Not from `review/checks/mu_recompute.py`.
- **Blocked by:** team answer (H2, T4); re-pick after blind rating
- **Evidence:** `human_candidate_picks.json` → `disclosure` says the picks were not made by an independent rater; `mu_recompute.py`: 4/6 multiplier, 0/6 candidate; P(at least 4 of 6) = 73/729 ≈ 0.10 (part2-second-pass.md P2-02).

#### R-04 · §2.3: nobody has confirmed who chose the baseline weight 1e6, and the PDF shows no strip
- **Done 18 December:** §2.3 says 10⁶ "was chosen by visual inspection of the development sweep"; plain-words strip description and one strip shown; §2.2 names the beach pair.
- **Covers:** P2-05, P2-09; PA-05 (README:88, report intro); H1; H3 (the "looked less stylised" item)
- **Fix type:** team only, plus one mechanical figure line
- **Area:** report text BR `:516–520`, `:562–573`, intro in `part0`; `README.md:88`; `CODE_GUIDE.md` (the frozen `style_policy.json` note is not edited)
- **The fix:** after the blind rating, each of us opens the six `reports/figures/style_grid/strip_*_adam.jpg` and `optimizer_comparison.jpg`, and writes down our own pick and reason. If all three land on 1e6, keep the text and add "confirmed by each team member on the development strips after the draft was written". If the original choice was made another way, say so at `:563`. Rewrite `:568–571` and `:518–519` in our own words. Add after `:572`: `doc.figure("style_grid/strip_<pair we choose>_adam.jpg", "One development pair across the five style weights (1e4 to 1e8, left to right after the photo and the painting). The chosen weight is 1e6.")`. README:88 and the intro ("chosen by visual inspection") follow H1. The intro paragraph is also edited by a sealed entry, so merge these in sequence.
- **Blocked by:** after blind rating; team answer (H1, H3)
- **Evidence:** the only record is `style_policy.json` → `notes.baseline_selection`; six 2100×324 strips exist and `doc.figure` accepts the subfolder (part2.md P2-05, P2-09).

#### R-05 · §3.1: who wrote the 60 queries, and "before any model was run" contradicts the file
- **Done 18 December:** §3.1 states only what `eval/feature_b_queries.json` records (dev and test before any retrieval model, final after the first run); README and the `run_feature_b.py` docstring follow. Neutral wording, no team input.
- **Covers:** P3-05; P3-16 (BR:1136); PA-05 (README:62); H6
- **Fix type:** team only, then wording
- **Area:** report text BR `:1132–1140`; `README.md:62`; `src/run_feature_b.py:5–6` docstring; `CODE_GUIDE.md` (note on Q's `about`)
- **The fix:** the team writes who wrote the queries and grades, when, and with what on screen. Then replace BR `:1132–1140` with the template in part3.md P3-05 ("written by [who …], with the gallery tags visible. The `dev` and `test` queries were written before any retrieval model was run; the `final` queries were written after the first run …"). BR `:1136` → "a judgment written after seeing a ranking could be pulled towards it". README:62 → "60 queries written by …"; same in the docstring. Do not edit Q; record its stale `about` in `CODE_GUIDE.md` (R-49). The "freshly written" phrase at BR `:1186` is replaced in R-07.
- **Blocked by:** team answer (H6, T12)
- **Evidence:** Q → `about` says the `final` queries were "written later"; BR `:1134–1135` says all were written before any model ran.

#### R-06 · §2.3: the development set is described wrongly, and the 20 photos shaped three choices
- **Done 18 December:** parts B and C: no `PROVENANCE.json` citation; §2.3 states the three choices the photos influenced (5 of 6 development paintings shared, computed from `run_eval20.py`); "before the final evaluation was run"; §2.6 Content line points to §2.3.
- **Covers:** P2-04 (report part; the README part is in R-16), P2-08, P2-X1; H4
- **Fix type:** mechanical (part A), team only (part B), input (part C)
- **Area:** report text BR `:545–561`, `:659–661`, `:804–805`; `README.md:113–114`; `CODE_GUIDE.md:938`
- **The fix:**
  - **A (now).** BR `:545–548`: part2.md P2-08 text ("The development set is **6 fixed (photo, painting) pairs** … the other 8 were never used … include no people or animals, unlike the final photos; that is a limitation of the set."). BR `:555–559`: "several thousand pixels wide" → "632 to 1536 px on the short side, which is the side resized to 384 (most are 945×2048 phone images)", computed from `eval/content20_manifest.json`. Delete "and across both optimisers". "stable across six very different pairs" → "On the six development pairs the same style weight worked for all of them".
  - **B (after the timeline).** BR `:549–551`: part2.md P2-04 step 2 text, plus the second-pass sentence "the six development pairs use five of the paintings that were later paired with final photos of the same kind of scene." `:659–661`: keep "before the evaluation photographs were touched" only if the timeline confirms it, else "before the final evaluation was run". `:804–805`: "not used to train or tune any model or setting (see §2.3 for the choices they did influence)".
  - **C (input).** Copy `data/dev_content/PROVENANCE.json` to `reports/dev_content_provenance.json`, cite that path (BR `:548–549`, README:113–114, CODE_GUIDE:938) and list the six categories and Places365 indices in one line. If it can't be found, use part2-second-pass.md P2-X1's fallback sentence.
  - `nst.py:52–55` is frozen: record its "945x2048" comment in CODE_GUIDE (R-49).
- **Blocked by:** A nothing; B team answer (H4, T5); C input `data/dev_content/PROVENANCE.json`
- **Evidence:** only 6 of 14 photos are used (`part2_optimizer_and_dev.py`); `build_dev_content.py:26` "mirror the final evaluation photos"; 5 of 6 development paintings match the final pairing (part2-second-pass.md P2-04 table).

#### R-07 · §3.3: the 0.729 is invented, the tag weight is not "cross-validated", and the held-out history is told wrongly
- **Covers:** P3-01, P3-03, P3-04; P3-17 (dev-score column, figure legend, caption); P3-14 (README:125–126)
- **Fix type:** changes results (May approves) and limitation; the history needs the team
- **Area:** report text BR `:1142–1144`, `:1163–1166`, `:1173–1209`, one §3.6 limitation; `src/build_figures.py:377–387`; `README.md:123–126`
- **The fix:**
  - BR `:1173–1179`: part3-second-pass.md P3-01 text ("That picked the 512-parameter diagonal head. The first version's results were not saved. In the saved run, a head of the same design …"), numbers from FB/P3 with `num()`.
  - BR `:1181–1184`: part3-second-pass.md P3-03 corrected step 1 (trained configurations by CV; parameter-free ones averaged over all 20; tag weight best of six and fusion decay best of five, "so those two scores are slightly optimistic").
  - BR `:1185–1192`: part3.md P3-04 texts (the `:1186–1187` replacement and the "Both held-out splits are reported below …" paragraph). Roles at `:1142–1144` and `:1208–1209` as in P3-04.
  - BR `:1163–1166`: column "dev nDCG@5 (5-fold CV if trained, else dev mean)"; "s.d. across 5 folds"; tag blend "1 (picked from 6 values)". BR `:1202–1203`: "selected by the highest development nDCG@5 (see §3.3)". BR `:1196`: "… against held-out `final` scores …".
  - §3.6 Limitations: part3-second-pass.md P3-03 corrected step 4 ("How the tag weight was chosen …"). Merge in sequence with R-37, which adds to the same list.
  - `build_figures.py:384`: star label "diagonal head, in-sample dev fit (saved run)"; legend "dev (5-fold CV if trained, else dev mean)", outside the axes.
  - README:123–126: add "The single tag weight has nothing to train and is picked on all 20 dev queries", and replace the "why the third split exists" pointer with part3.md P3-14 step 2.
  - Optional (May approves): a read-only script scores the saved head from the real `curator.pt` on `test` and writes a new JSON.
- **Blocked by:** team answer (T12) for the history sentences only
- **Evidence:** `part3_recompute.py`: no saved nDCG rounds to 0.729, only BR:1179 has it; `part3_cv_insample.py`: `grid['0.00'] == dev_cv['prompt_ensemble']`, equal folds of 4.

#### R-08 · Graders can't get the trained models, and the README and app tell them the wrong thing
- **Done 18 December:** README only: the weights are in the repo via Git LFS (`git lfs install`, `git lfs pull`). No drive link.
- **Covers:** PA-02, PA-X3, PA-09; P1-15 (README:22/:32)
- **Fix type:** team only (the upload), then mechanical
- **Area:** `README.md:22–24`, `:32`; report `part0` and Part 4 text in BR (`:1327–1329`); engine (`student/engine.py:82–89`, `:217`, the model-card loads)
- **The fix:**
  1. Upload the 8 files from `project/inputs/weights/` to a shared drive folder and open the link from a logged-out browser.
  2. README:22–24: app.md PA-02 step 2 text. Either add `student/checkpoints/SHA256SUMS` (the 8 `oid sha256:` values from the pointer files) or drop the sentence that cites it.
  3. README:32: "trained weights (download, see above) + frozen settings (`.json`, included)". Neither line says "not committed" or "git-ignored".
  4. `part0`: a "Code and models: <drive link>" line.
  5. `engine.py:86–87` and `:217`: app-second-pass.md PA-X3 texts ("Download the trained weights (link in README.md and the report) …"). Leave `:234`.
  6. BR `:1327–1329`: app.md PA-09 step 3 text ("The networks are built lazily … the first page load does read those files.").
  7. Optional: a pointer guard (`open(path, "rb").read(40)` starts with `version https://git-lfs` → clear error), and `try/except` around each model-card load.
  8. Team decides whether the weights stay in Git LFS (feeds R-26).
- **Blocked by:** team (T15)
- **Evidence:** no drive link in the report or README (`app_report_outline.py`); all 8 `.pt` in git are LFS pointers; the starter says "share them separately, for example through a drive link in the report".

#### R-09 · The report has no cover
- **Done 18 December:** cover from an untracked `cover.json` (`cover.example.json` committed with placeholders); names and IDs are filled in before printing.
- **Covers:** PA-01
- **Fix type:** team only
- **Area:** report text BR `part0`
- **The fix:** after the title: "Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project", "Team (Moodle group 005): <name> (<ID>), …", "Submitted <date>". "Report generated" → "Built from the code on". If the repo is public, keep only the IDs in an untracked `cover.json`, and make BR stop with `SystemExit("cover.json missing")` when it is absent.
- **Blocked by:** team (T14)
- **Evidence:** `app_report_outline.py` cover block: no university, names, IDs or group.

#### R-10 · What we reused and what we built, and the missing references
- **Done 18 December:** reuse table, inline citations, References, gallery sentence, and one neutral AI-use line.
- **Covers:** PA-04, PA-15, P2-14, P3-07, P1-18
- **Fix type:** mechanical; the team writes the tools-used sentence
- **Area:** report text BR `part0`, §2.1 and §3.1 openers, §1.5 energy sentence (`:401–405`), a new `references()` section
- **The fix (one PR, one text):**
  1. In `part0`, a "What we reused and what we built" table: app.md PA-04's table with the second-pass corrections. Part 2 "Reused" adds "Places365 validation photos for the development set"; the classifier's photo class follows R-14; Part 3 "Reused" adds "the gallery's titles, artists and tags (course manifest, unchanged)".
  2. §2.1 and §3.1 each open with one line that points back to the table (no second copy). §3.1 also describes the gallery: "20 Post-Impressionist and Neo-Impressionist paintings from the course starter kit (Art Institute of Chicago open access, CC0) by van Gogh (7), Cézanne (3), Seurat (2), Gauguin (2), Toulouse-Lautrec (2), Signac, Cross, Redon and Vuillard, 1883–1905; titles, artists and tags from the kit's `manifest.json`, unchanged." Counts and dates computed from the manifest.
  3. Cite inline where first used (as Part 1 already does), and add `references(doc)` after the appendix with app.md PA-15's list, plus MSP (Hendrycks & Gimpel 2017), max-logit (Hendrycks et al. 2022), energy (Liu et al. 2020), and Places365 for the three `materials/content/` photos.
  4. Optional: the energy sentence at `:402–405` → part1-second-pass.md P1-18 wording. Second-pass note (evidence wrong): "proportional" is loose, not wrong; the first-pass replacement mixed up the two densities.
  5. One sentence on the tools used, written by the team.
- **Blocked by:** team (T17); one clause follows R-14 (T6)
- **Evidence:** no reuse/built statement and only one citation (`app_report_outline.py`); the 21 style files are byte-identical to the starter kit (`part2_gallery_vs_starter.py`).

#### R-11 · The species head is not a "second rejection signal", the report's main reason for shipping the hierarchical model
- **Covers:** P1-01, P1-12, P1-X1; P1-23 (bullet 4); P1-07 (its `:230–233` bullet)
- **Fix type:** mechanical; the team states the real reason
- **Area:** report text BR `:224–233`, `:342–345`, `:357–382`
- **The fix (final text; every number computed from `fine`, `final` and `ood["selection"]`):**
  - `:226–228`: "Validation prefers the flat model by {2} of {738} images ({93.1}% vs {92.8}%); we followed the rule and use the flat model in the graded comparison."
  - `:230–233`: "…because it adds the species level to the app's answer. It costs {0.57} points of test breed accuracy against the flat model." Add the team's real reason only once T1 is answered.
  - `:343–344`: "The species implied by the predicted breed is already correct on {val_species_acc_from_breed} of validation images, so…" (validation, not test).
  - `:362–364`: "…a little below the flat fine-tuned model ({0.57} points, about {21} test images; one run of each, so we cannot say whether the species loss causes the gap). What it adds is the species level in the app's answer. The rejection rule does not use it (see below)."
  - `:375–376`: add "({19} images)".
  - `:377–382`: "We also tested it as a second opinion for rejection. The two scores that use it beat the softmax score but not max-logit, so the shipped rule uses the breed head only." Keep `:405–408`.
- **Blocked by:** nothing for the wording; team answer (T1) for the reason sentence
- **Evidence:** `ood.json` → `maxlogit_breed`, computed from `breed_logits` only (`calibrate_ood.py:76`, `engine.py:344–345`); AUROCs 0.9845 / 0.9885 vs 0.9901 (part1-second-pass.md P1-01).

#### R-12 · §3.5's conclusion is not supported by the saved data
- **Covers:** P3-02
- **Fix type:** changes results (May approves)
- **Area:** report text BR `:1249–1279`; `src/analysis_part3.py`
- **The fix:** in `analysis_part3.py`, add the per-component partition on `final` (ensembling − raw CLIP, tag blend − ensembling), each group's raw-CLIP mean, and the same at raw CLIP's **median**; rerun it (safe; existing keys must keep their values, R-24). Show both splits' tables. Replace BR `:1266–1279` with part3-second-pass.md P3-02's corrected paragraph (every number from P3). Delete "Prompt ensembling, which has no such confound, is the component that can be defended." The docstring and CODE_GUIDE lines are in R-48 and R-49.
- **Blocked by:** nothing
- **Evidence:** `part3_partition.py`: ensembling alone shows the same +/− pattern (+0.0691 / −0.0172); `test` shows no gain in either group.

#### R-13 · §2.6: a frozen file changed after the evaluation, and the freeze story is incomplete
- **Done 18 December:** §2.6 lists four records, the 14 hashed files and no git commit; the `metrics_style.py` change is stated as a limitation of the freeze; no "external code review" phrase; README:50 says 14 files.
- **Covers:** P2-03, P2-16 (report and README parts; the hash-list part is R-24)
- **Fix type:** limitation (the SSIM code stays as it is), plus mechanical wording
- **Area:** report text BR `:768–800`, `:1108`; `README.md:50`
- **The fix:** BR `:768–769`: "…compares today's files with it. Run today, it reports the three files changed after the evaluation, explained below." `:772`: "Four freeze records exist (`FREEZE.json` is a copy of the second)", plus a bullet for `FREEZE_after_analysis.json`. `:781–782` and the new sentences after `:786–790`: part2.md P2-03. `:795–799`: part2-second-pass.md P2-03 corrected text ("…Of the code the enhancement itself runs, only `src/metrics_style.py` has changed since"). After the list: "The records hash {14} files … no git commit" (part2.md P2-16; count from the record). `:779–780` "after an external code review" stays only if the team confirms. `:1108` → "the freeze held for the evaluation run". README:50: "timestamps + digests of 14 files".
- **Blocked by:** team answer (T8) for one phrase
- **Evidence:** `part2_freeze_diff.py`: three digests of `metrics_style.py`; `enhance.py:218` imports its `ssim` into the objective.

#### R-14 · §2.4 style classifier: wrong training data, no model description, and a leaky validation split
- **Done 18 December:** §2.4: training data without the Places365 clause, a "Model and training" paragraph read from `src/style_classifier.py`, and the split overlap stated as a limitation; "reliably" dropped.
- **Covers:** P2-06, P2-07, P2-13
- **Fix type:** limitation (the split), plus mechanical
- **Area:** report text BR `:596–620`; `CODE_GUIDE.md` (`style_classifier.py` is frozen)
- **The fix:**
  - `:600–602`: stop printing `clf['negatives']`; write part2.md P2-07 text ("…crops of 600 Oxford-IIIT Pet training images and 600 Places365 validation scenes. The development photos and the 20 evaluation photos are excluded."). The Places365 clause depends on T6.
  - After it: part2.md P2-13 "Model and training" paragraph. Crop counts (3525 / 875) are read from `crop_plan` in `style_classifier.pt` by BR (fail loudly if absent), or only the code constants are printed (160 crops per painting, 600 + 600 photos).
  - `:603–607`, default without a number: "…This does not fully separate the splits: a crop can be up to 45% of the painting's side while a tile is 25%, so training crops centred next to a validation tile overlap it, and much of the validation tiles' area is also seen in training. The same split also chose the best epoch. The validation accuracy below is therefore optimistic." Only if May wants the overlap share: a new submitted script `src/check_classifier_split.py` → `reports/classifier_split_overlap.json` (part2-second-pass.md P2-06 option a). Not the 85% from `review/checks/tile_leak_sim.py`.
  - `:612–614`: "reliably distinguishes" → "distinguishes".
  - `style_classifier.py:27–28, :280`: record in CODE_GUIDE (R-49).
- **Blocked by:** team or input (T6: `data/places365` or the training log) for one clause
- **Evidence:** `style_classifier.py:81–120` takes Pets + Places365 and excludes the development photos; the second pass read `crop_plan` from the real `.pt` (3525 / 875).

#### R-15 · Nothing shows the app or the tests have run with the real models
- **Covers:** PA-06
- **Fix type:** team only
- **Area:** app check; `review/checks/out/`, `review/app-screens/`
- **The fix:** save the test output and the engine-method output (the run in progress). A person checks every tab: the Subject tab with a pet and a non-pet, the Feature panel and the Models tab now; Generate in both modes only **after the blind rating** (R-01). Save screenshots. Redo after R-08, R-28 and R-43.
- **Blocked by:** after blind rating (Generate); a person at the screen. **The real-weights run is done:** the test output and every engine method's output are saved in `checks/out/` (with the dataset in place: 13 passed, 0 failed, 4 skipped, the skips needing Lydia's files). Enhanced mode really runs the 9-candidate search, with no fallback. It took 325 s on an M5 MacBook (the report says 225 s on an M3 Pro), so the demo uses saved outputs.
- **Evidence:** `app_lfs_tests.py`: no saved test output; no screenshots in the repo.

#### R-16 · The held-out data statements are wrong (README, §1.1, Part 4 "Tests")
- **Covers:** PA-08, P1-07, PA-07; P2-04 (README part)
- **Fix type:** limitation (wording only)
- **Area:** `README.md:94–95`, `:111–122`; report text BR `:162–163`, `:1336–1340`
- **The fix (final text):**
  - README:111–122: "* The 20 photos live in `eval/content20/` (not in the zip). `src/run_eval20.py` paints and scores them. Other code also opens the folder: `src/calibrate_ood.py` runs the Part 1 analyzer on them after its score and threshold are fixed, and saves the scores in `reports/ood_calibration.json` (key `personal_photos`); `src/style_classifier.py` lists them only to check that none is a training photo; `src/preference_study.py` builds the rating sheets from them after the evaluation; `tests/run_tests.py` checks them against the development photos. The evaluation ran more than once: `reports/FREEZE_before_eval_attempt1.json` records a first attempt, and the saved results come from a later run that reused its cached paintings. The style-transfer baseline and the enhancement weight μ (`mu_ssim`) were set on the development photos [wording follows R-03 and R-06]. `python -m src.freeze_evidence --verify` currently reports three files changed since `FREEZE.json` (`src/metrics_style.py`, `src/run_eval20.py`, `student/checkpoints/ood.json`); all three match the later record `FREEZE_after_review_fixes.json`.
    * Part 1's test split (3669 images) is never used for training or tuning. It is scored only after a model and its settings are fixed: once for each saved model, and by the open-set calibration script for §1.5." Also fix README:94 ("once") and :95 (`--verify`) to match, and README:113 "lambda" → μ.
  - BR `:162–163`: "The official `test` split is left exactly as published. It is never used for training, tuning or choosing settings. It is scored only after a model and its settings are fixed: once per saved model, and by the open-set calibration script for §1.5."
  - BR `:1336–1340`: app-second-pass.md PA-07 wording ("…a file-path check against a 40-photo sample of the style classifier's photo sources (it cannot detect a copied or resized photo, so it is not proof that the 20 photos are absent from every training source)…").
- **Blocked by:** nothing (one clause follows R-03 and R-06)
- **Evidence:** `calibrate_ood.py:256–292`, `preference_study.py:76–77`, `style_classifier.py:115` all open the folder; `FREEZE.json` differs from today in 3 files (app-second-pass.md PA-08).

#### R-17 · No written list of what goes in the code zip
- **Covers:** PA-03; P1-15 (copy of the split file)
- **Fix type:** mechanical, with team decisions
- **Area:** repo housekeeping; the plan's Stage 4 checklist; `requirements.txt:4`
- **The fix:** app.md PA-03 steps 1–4, with the second-pass corrections: tag `submission` only after the final rebuild PR, so the zip's `REPORT.md`/`REPORT.pdf` match the uploaded PDF (or exclude them); `git archive` packs the pointers only on a machine without LFS, and the `.pt` exclusion covers both cases. Team decides on `CODE_GUIDE.md` (see R-47), `CHANGES.md`, and a copy of `data/pets_splits.json` as `reports/pets_splits.json` (indices only; then cite it in §1.1). The `eval20` figures show personal photos: R-27 first.
- **Blocked by:** team (T16); input `data/pets_splits.json`; input: the Moodle box's size and type limits
- **Evidence:** `app_zip_manifest.py`: 252 tracked files, 49.9 MB, 11 `review/` files and 8 pointers tracked; `requirements.txt:4` names a file that is absent.

#### R-18 · "Essentially all" of the fine-tuning gain is really 77%
- **Covers:** P1-03; H8 (the mapping)
- **Fix type:** mechanical
- **Area:** report text BR `:287–298`
- **The fix:** part1.md P1-03 text ("Most of the benefit comes from the breeds the pretrained network had never been asked to separate: 49 of the 64 net extra correct test images (77%) …"). Numbers from the group McNemar counts in `part1_analysis.json` (83 − 34 vs 68 − 53), as the second pass prefers; the "+0 vs +64" sensitivity computed in BR by moving the two mapped breeds.
- **Blocked by:** nothing (H8 only changes whether the two calls are "ours")
- **Evidence:** `part1_gain_share.py` §1–3; 3 of the 5 largest gains are ImageNet breeds.

#### R-19 · "30 completed" Optuna trials: only 13 completed; pruned trials plotted twice; raw floats in the table
- **Covers:** P1-04, P1-X2
- **Fix type:** mechanical
- **Area:** report text BR `:327–331`; `src/build_figures.py:104–114`
- **The fix:** BR `:327–328`: "30 trials of at most 12 epochs, with early stopping after 4 epochs without improvement. {13} completed and {17} were stopped by the median pruner." (counted from `trials[*].state`; the second pass removed "ran to the end"). `build_figures.py`: completed trials as dots, pruned as crosses at their own last value, best-so-far over completed only. BR `:329–331`: floats with 3 significant digits. Comment on `tune_analyzer.py:119` is in R-48.
- **Blocked by:** nothing
- **Evidence:** `part1_optuna_states.py` §1: 13 COMPLETE, 17 PRUNED, `n_completed = 30`.

#### R-20 · The transforms paragraph describes the baseline, not the final models
- **Covers:** P1-05
- **Fix type:** mechanical
- **Area:** report text BR `:165–171`
- **The fix:** part1.md P1-05 text ("Training, both strengths: random resized crop … Optuna searched the strength, chose 'light' … Evaluation: resize the short side to 255 px (224 × 1.14)…"); the strength per model read from `config.aug`.
- **Blocked by:** nothing
- **Evidence:** both fine-tuned models have `aug = light`; `int(224 * 1.14) = 255` (`data_pets.py:196`).

#### R-21 · The per-class and confusion figures show the hierarchical model, not the flat one in the table
- **Done 18 December:** code fix merged; both figures redrawn (rebuild `rebuild/2026-12-18-r21`). The figures read only `breed_names` from the split file, so the recomputed split gives the exact figures; checked against all 37 per-class accuracies in `part1_analysis.json`.
- **Covers:** P1-02
- **Fix type:** mechanical
- **Area:** `src/build_figures.py:130`, `:166`
- **The fix:** `:130` → `analyzer_finetune_test_logits.pt`; `:166` → `plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")`. Rebuild figures in the daily rebuild PR.
- **Blocked by:** input `data/pets_splits.json` to rebuild the figure (the code change can be made now)
- **Evidence:** the bars match `part1_analysis_hierarchical.json` (Birman ≈ +0.13), not the table's +18.0 (`part1_gain_share.py` §5).

#### R-22 · §3.6: the "failure" example is a success, two examples are dev queries, and "consistently" is false
- **Covers:** P3-06; P3-16 (BR:1288–1290)
- **Fix type:** mechanical
- **Area:** report text BR `:1281–1291`
- **The fix:** part3.md P3-06 replacement text, with the second-pass corrections: the ensembling interval from P3 with `num()` (lower bound −0.018, not −0.019), and drop "Only two held-out queries describe a mood" unless R-37's labels confirm it. Every per-query number looked up from FB by query id. Remove "nightclub" and "melancholy". BR `:1288–1290` → "a likely reason is that CLIP learned from web captions, which more often name what is shown than how it is painted".
- **Blocked by:** nothing
- **Evidence:** q41 "thick impasto paint" goes 0.798 → 0.978 (`part3_examples.py`); q03 and q37 are `dev` queries.

#### R-23 · Duplicates: the check was weaker than claimed, and the test split was never compared (now settled)
- **Covers:** P1-06; P1-20 (the toy-test rename is in R-48)
- **Fix type:** limitation (the test split can't change without retraining)
- **Area:** report text BR `:153–164`; a new submitted script
- **The fix:**
  1. Copy `review/checks/stage2_duplicates.py` and `stage2_duplicate_impact.py` into one read-only submitted script, e.g. `src/check_duplicates.py`, writing `reports/duplicates_all_splits.json`. Let it also union the trainval pairs and check that they reproduce the recorded 11 groups / 23 images (`pets_dataset_stats.json`), as the second pass asked.
  2. BR `:153–164`, numbers read from that JSON: "Every training/validation image was fingerprinted with an 8×8 difference hash. Pairs within a Hamming distance of 4 that share at least one 16-bit block of the hash (blocks shared by more than 400 images are skipped) were merged into groups with union-find: {11} groups covering {23} images, and the train/validation split is made over groups. The block shortcut compares every pair up to distance 3 but can miss pairs at exactly distance 4; an all-pairs check over all {7,349} images found it missed none of the {13} near-duplicate pairs inside trainval. The official test split was kept as published. The same check finds {23} test images with a near-identical copy in trainval ({20} with identical hashes, {3} at distance 1). Removing them changes test accuracy from {88.74}% to {88.70}% (baseline), {90.49}% to {90.46}% (fine-tuned) and {89.92}% to {89.88}% (hierarchical), so no comparison changes. We did not re-split, because that would mean retraining."
  3. If the team does not want a new script, keep the limitation with no numbers: "…the official test split was not part of this check."
- **Blocked by:** nothing (the dataset and test logits are on the inputs machine)
- **Evidence:** `checks/out/stage2_duplicates.json` (23 cross-split pairs: 20 at distance 0, 3 at 1; 0 of 13 trainval pairs missed); `checks/out/stage2_duplicate_impact.txt` (each model gets 22 of the 23 right; accuracies reproduce from the saved logits).

### Should fix

#### R-24 · Our own hash list before Stage 3, in three groups
- **Covers:** P3-15; P2-16 (the hash-list bullet)
- **Fix type:** mechanical
- **Area:** `review/` (hash list and its check script); process
- **The fix:** part3-second-pass.md P3-15 corrected step 1. **(a) Frozen, never changes:** every file in `FREEZE_after_review_fixes.json`, the 8 `.pt` SHA-256 (= the LFS oids), `materials/styles/` (manifest and paintings), `src/models.py`, FB. **(b) Code where only comments may change:** `src/curator.py`, `src/run_feature_b.py` (an `ast.dump` check with docstrings removed proves it). **(c) Derived:** `src/analysis_part3.py`, P3 (after a rerun, the existing keys keep their values). After every merge, check group (a). Also load the real `curator.pt` and assert its `config` and file order, and confirm the `match_style` tests PASS.
- **Blocked by:** nothing. The `match_style` tests and the app's Feature B test PASS with the real `curator.pt` (`checks/out/stage2_tests.txt`); asserting its `config` and file order is still a step of the fix.
- **Evidence:** `part3_freeze_coverage.py`: 6 Part 3 inputs not covered; the FREEZE records cover 14 files only (`part2_freeze_diff.py`).

#### R-25 · `run_all.sh` claims to stop for the human steps, but it retrains and overwrites the frozen files
- **Covers:** PA-21
- **Fix type:** mechanical
- **Area:** `run_all.sh:11–17`; the plan's never-rerun list
- **The fix:** app.md PA-21 steps 1–2 (the `ALLOW_RETRAIN` guard after line 17, and true header text). Drop step 3. Second-pass note (evidence partly wrong): `preference_study build` keeps existing ballots and rebuilds the same key, so the ballots are not at risk; the retraining and overwriting are. Add to the never-rerun list: `run_all.sh` all/part1/part2/part3, `tune_style`, `tune_enhance`, `freeze_evidence` without `--verify`, `calibrate_ood`, `run_feature_b`, `preference_study build`.
- **Blocked by:** nothing (do before other Stage 3 work)
- **Evidence:** the only stop is `[[ ! -f student/checkpoints/style_policy.json ]]` (line 69), and that file is committed.

#### R-26 · `.gitignore` protects none of the photos, data, weights or the study key
- **Covers:** PA-22
- **Fix type:** mechanical
- **Area:** `.gitignore`; `README.md:65`; `materials/content/README.md:5`
- **The fix:** app.md PA-22 steps 1, 3, 4 now; step 2 (`student/checkpoints/*.pt`) after R-08's LFS decision.
- **Blocked by:** nothing (step 2 after R-08)
- **Evidence:** `app_zip_manifest.py` part 5: `data/`, `eval/content20/`, `*.pt`, outputs and the key are not covered.

#### R-27 · Where the 20 photos came from, and consent from the people in them
- **Done 18 December:** §2.6 opens with the photos' source and consent sentence.
- **Covers:** P2-22; H9; P1-17 (consent part); PA-03 (step 4)
- **Fix type:** team only
- **Area:** report text BR §2.6 (one sentence); the appendix; the zip
- **The fix:** Lydia confirms the source. Each person shown agrees, or that photo's appendix strip is cropped or blurred (the evaluation does not change). Add to §2.6: "The 20 photos are our own (taken by <who>), used with the consent of everyone shown." Do this before any PDF or zip with the `eval20` figures leaves the team.
- **Blocked by:** nothing. **H9 answered 18 December (May):** our own photos, and everyone shown has agreed. What is left is the one §2.6 sentence: "The 20 photos are our own, used with the consent of everyone shown."
- **Evidence:** the manifest names WhatsApp images from one evening; `run_eval20.py:58–68` comments mention people, a selfie and a person holding a cat.

#### R-28 · Engine display lines: "MSP", "nan%", one paint's time, unlabelled numbers and model names
- **Done 18 December:** the `:241` val-acc caveat line ("on a split that overlaps the training crops, see report §2.4").
- **Covers:** PA-11, PA-12, PA-13, PA-23, PA-27, PA-X1, P3-12; P1-11 (engine part)
- **Fix type:** mechanical (one PR; `engine.py` is not frozen)
- **Area:** engine (`student/engine.py:225`, `:235–259`, `:309–310`, `:415`, `:473–475`); `tests/smoke_mps.py:140–142`
- **The fix:**
  - `:225`: `f", rejects non-pets when the max breed logit < {ood['threshold']:.3f} ({ood.get('score_name')})"`.
  - `:309–310`: read `tpr_at_threshold_on_validation` and `fpr_at_threshold_on_calibration_ood`; "TPR {…:.0%} on validation pets, FPR {…:.0%} on the calibration non-pets (Places365 subset A)".
  - `packed()`: `"seconds": out.get("search_seconds") or out["seconds"]`, plus `"paint_seconds": out["seconds"]`.
  - `:241`: app-second-pass.md PA-X1 text ("val acc … on a split that overlaps the training crops, see report §2.4"), once R-14's wording is approved.
  - `:242–247`: append app.md PA-23's frozen-procedure note (steps, size, trials; "other sidebar values run an unevaluated variant").
  - `:256`, `:473`: "CLIP ViT-B-32-quickgelu (OpenAI weights)"; `:257–258`, `:473–475`: "nDCG@5 on the held-out 'final' split"; comment at `:254` that `test_metrics` holds the `final` split. Do not read FB at runtime.
  - `smoke_mps.py:140,142`: `from src.curator import CLIP_MODEL, CLIP_PRETRAINED`.
- **Blocked by:** the enhanced-caption check after blind rating; the `:241` line after R-14. **Confirmed with the real weights** (`checks/out/stage2_engine_run.json`): `model_card()` says "MSP < 2.982"; a refused photo shows "TPR nan% … FPR nan%"; the enhanced result's `seconds` is one candidate's 36 s against a 325 s search.
- **Evidence:** `app_display.py` parts 1, 2, 4, 5 and `app_ckpt_keys.py` part 3 print the wrong lines with the real `ood.json` and checkpoints.

#### R-29 · §2.9 has no side-by-side example images in the main text
- **Covers:** P2-20
- **Fix type:** team only
- **Area:** report text BR §2.9
- **The fix:** after the blind rating, the team picks three pairs (one win, one loss, one trade-off) and adds `doc.figure("eval20/pair_XX.jpg", "<our caption>")`, captions written from what we see. Coordinate with the sealed caption entry.
- **Blocked by:** after blind rating; team
- **Evidence:** §2.6–2.9 have only metric charts; the assignment asks for side-by-side images (Part 2.5c).

#### R-30 · W&B: "34 runs" and "synced to the dashboard" can't be checked, and a rebuild drops the count
- **Done 18 December:** neutral W&B paragraph: no run count, no sync claim, curves re-plotted from the saved result files.
- **Covers:** P1-13, PA-24; PA-17 (the W&B part)
- **Fix type:** team only
- **Area:** report text BR `:202–214`; `README.md:71–72` (only if needed)
- **The fix:** the team counts `wandb/offline-run-*` (expected 34 = 1 baseline + 30 trials + 2 retrains + 1 style classifier) and checks the W&B project online. If synced: keep, add the link (opened logged-out) and optionally one screenshot. If not: app.md PA-24's offline wording. If `wandb/` is missing at build time, BR prints a `!!` line instead of dropping the count. Second-pass note: README:71–72 offers login *or* offline, so it only changes if one option was not used.
- **Blocked by:** team (T3); input `wandb/` (Lydia)
- **Evidence:** no `wandb.ai` link anywhere; `wandb/` is not in the repo.

#### R-31 · §1.5: the threshold keeps 92.4% of test pets, not 95%; `ood.json` was re-derived after the evaluation; no animal non-pets tested
- **Covers:** P1-10, P1-11 (report part), P1-22
- **Fix type:** limitation (the threshold is frozen)
- **Area:** report text BR `:386–393`, `:414–427`, `:456–458`
- **The fix:** part1.md P1-10 texts with the second-pass corrections: "probably because the validation split also picked the epoch and the model …", and energy's 1.4% vs 2.2% marked "on the calibration data" (optionally: the softmax score kept 93.0% of test pets). After `:393`: "The threshold file was regenerated once, after the Part 2 evaluation, to take an actual validation score as the threshold (`method="lower"`). The earlier file was not kept, so we cannot show that the earlier run drew the same Places365 subsets. The regeneration also re-scored the 20 personal photos, which played no part in either version's choice." After `:427`: part1.md P1-22 sentence. Numbers from `ood_calibration.json`.
- **Blocked by:** team (T2) for one clause; input: the old 299-byte `ood.json` (optional)
- **Evidence:** test TPR 0.92396, 279 of 3669 refused; `ood.json` hash changed between FREEZE records (part1_report_vs_sources.py §F, §G).

#### R-32 · The baseline vs fine-tuned comparison mixes unfreezing with different, untuned settings
- **Covers:** P1-09
- **Fix type:** limitation
- **Area:** report text BR, end of §1.3 (after `:318`)
- **The fix:** part1.md P1-09 limitation text, saying "completed trials" (light 0.9283 vs standard 0.9211; 9 vs 4 trials), computed in BR from `optuna_analyzer.json`.
- **Blocked by:** nothing
- **Evidence:** `part1_optuna_states.py` §3; Tutorial 6 used the same dataset and backbone and found fine-tuning adds little (notes ch05 §8b).

#### R-33 · The team must own the "why" of the dataset and the ImageNet mapping
- **Covers:** P1-14; H7, H8
- **Fix type:** team only
- **Area:** report text BR `:137–145`; `src/analysis_part1.py:36` comment
- **The fix:** the team writes who chose the dataset and why, and who checked the mapping (into `review/timeline.md`). Add a sentence after `:145` only if it is what really happened (the second pass warns against a reason written after the fact). The mapping's two judgement calls are stated as R-18's sensitivity either way.
- **Blocked by:** team (H7, H8)
- **Evidence:** notes ch05:206, Tutorial 6 on the same dataset; mapping calls at `analysis_part1.py:43,52`.

#### R-34 · The report never says how the Part 1 models were trained
- **Covers:** P1-08
- **Fix type:** mechanical
- **Area:** report text BR after `:186`, and §1.5 at `:357`
- **The fix:** part1.md P1-08: a table built from each model's `config`, the sentence on loss, AdamW, warm-up, cosine, early stopping and the 0.3 species weight, and the §1.5 sentence on the second head. Merge after R-11 (nearby §1.5 lines).
- **Blocked by:** nothing
- **Evidence:** no optimiser, schedule, patience, epochs, loss or 0.3 weight anywhere in Part 1 (`part1_report_vs_sources.py` §I).

#### R-35 · The report never says why we chose Feature B or these candidates
- **Covers:** P3-08
- **Fix type:** team only
- **Area:** report text BR §3.1 (after its first paragraph)
- **The fix:** the team writes 2–3 sentences (template in part3.md P3-08).
- **Blocked by:** team (T11)
- **Evidence:** the outline asks "why you chose your approach"; §3.1–3.2 give only what and how.

#### R-36 · §3.2: the method description is incomplete (tag sentence, ranker training)
- **Covers:** P3-09, P3-X1; P3-16 (BR:1154–1155)
- **Fix type:** mechanical
- **Area:** report text BR `:1154–1160`
- **The fix:** `:1156–1157`: part3-second-pass.md P3-X1 text (title, artist and tags joined into one sentence). `:1158–1160`: part3.md P3-09 text with the second-pass penalty wording (head: "a penalty of 0.02 times the mean squared log-weight (Adam's own weight decay is off)"; fusion: "the weight decay times the sum of squared weights …") and "any grade above 0 counts as relevant". `:1154–1155`: "which is meant to make the score less sensitive to the exact wording (we did not test rephrasings directly)".
- **Blocked by:** nothing
- **Evidence:** `curator.py:105–107` (tag sentence), `:273–298`, `:346–402` (training settings).

#### R-37 · §3.6 limitations: what the held-out queries really test
- **Covers:** P3-11 (provisional), P3-10; P3-16 (BR:1293)
- **Fix type:** limitation
- **Area:** report text BR `:1292–1297`; `src/analysis_part3.py`; a new `eval/feature_b_query_types.json`
- **The fix:** two teammates label the 40 held-out queries from the **text only**, with no scores in view, settle disagreements and save the labels (not in Q). `analysis_part3.py` groups the saved per-query rows by type and counts the queries whose clearly relevant paintings equal a dev query's. Then add part3.md P3-11's limitation (numbers from P3) and P3-10's limitation without "the trained rankers can profit …" (or limited to "the two trained rankers, ablations only"). The report says the labels were made after the results were known. `:1293` → "CLIP has probably seen these well-known paintings, or reproductions of them, during pretraining". If the confirmed labels show no clear subject vs technique gap, the P3-11 part drops to nice to have. Merge in sequence with R-07 (same list).
- **Blocked by:** team (T13) for the P3-11 part
- **Evidence:** `part3_examples.py` (provisional labels, made with scores in view); `part3_query_overlap.py`: 23/40.

#### R-38 · Resolution, steps, initialisation and learning rate were never varied, and no reason is given
- **Covers:** P2-15
- **Fix type:** team only, then wording
- **Area:** report text BR `:576–590`
- **The fix:** part2.md P2-15 paragraph with the team's reason (the 25 s per image read in BR from `optimizer_comparison.json`), and the corrected resolution row ("384 px on the short side; the long side is centre-cropped to at most 614 px (1.6 × 384); the painting is resized the same way").
- **Blocked by:** team (T10)
- **Evidence:** `style_baseline_grid.json`: 30 runs, all Adam, 300 steps, 384 px; only the style weight varies.

#### R-39 · §2.2: "L-BFGS stalls near its initialisation" is contradicted by its own numbers
- **Covers:** P2-11
- **Fix type:** mechanical (wording)
- **Area:** report text BR `:515–543`; CODE_GUIDE notes
- **The fix:** part2.md P2-11 replacement, with the second-pass softening: "The logged losses do not show a stall: at the largest weight L-BFGS's logged content loss is as large as Adam's or larger." `:538`: stop printing `optcmp['conclusion']` (hard-coded at `compare_optimizers.py:134–138`) and write the first-pass sentence. Drop "and it was the first one tried" unless the team confirms. Optional rerun only with May's approval; the no-clamp variant needs a separate loop (the clamp is in the frozen `nst.py`).
- **Blocked by:** team (T7) for one phrase
- **Evidence:** at 1e8 the L-BFGS content losses are 0.278 / 0.285 / 0.449 (`part2_optimizer_and_dev.py`).

#### R-40 · "Normalising by C·H·W keeps layers comparable" is unsupported
- **Covers:** P2-17
- **Fix type:** limitation (the loss is frozen)
- **Area:** report text BR `:486–489`
- **The fix:** part2-second-pass.md P2-17 corrected wording ("…each layer's term here carries an extra factor 4/C², so relative to that formula the 512-channel layers are down-weighted 64 times more than `conv1_1`. We did not measure the actual per-layer loss sizes. This is part of the frozen method.").
- **Blocked by:** nothing
- **Evidence:** algebra in `part2_optimizer_and_dev.py` and part2-second-pass.md P2-17.

#### R-41 · Errors in §2.6's description of the metrics protocol
- **Covers:** P2-21
- **Fix type:** mechanical
- **Area:** report text BR `:811–822`, `:852–856`
- **The fix:** "seven metrics and six significance tests" (counted from the `sign_test` entries); `:854–855`: part2-second-pass.md P2-21 wording ("the artefact ratio, the style-transfer loop's own two losses, and the classifier probability the search maximises …"); reword or suppress the win count on the SSIM row so the text and table agree; "nominated in advance" only if the team confirms.
- **Blocked by:** team (T9) for one phrase
- **Evidence:** `eval20_results.json` key names: six `sign_test` entries; `tv_ratio` has none.

#### R-42 · §1.5's descriptions of two personal photos are typed text, attached by score rank
- **Covers:** P1-17 (consent part is R-27)
- **Fix type:** team only
- **Area:** report text BR `:436–459`
- **The fix:** after the blind rating, the team looks at the two photos and confirms or rewrites the two descriptions and the set summary. Key them by file name, not `ranked[0]` / `ranked[1]` (part1.md P1-17). The garbled print at `calibrate_ood.py:265` is in R-48.
- **Blocked by:** after blind rating; team (T21); input `eval/content20/`
- **Evidence:** BR `:447–448` attaches the captions to whatever ranks first and second.

#### R-43 · "The screen always gets a picture" is false: the baseline and the fallback need the style classifier
- **Covers:** PA-10
- **Fix type:** mechanical
- **Area:** engine (`student/engine.py:427–443`); report text BR `:1318–1320`
- **The fix:** app.md PA-10: a `_baseline()` helper that paints with `self.transfer` (same image, no classifier load), used in both places; the new Part 4 cell text.
- **Blocked by:** nothing
- **Evidence:** both paths call `self.enhancer.baseline_paint`, which builds `self.scorer` and loads `style_classifier.pt`.

#### R-44 · One run order: README, `run_all.sh` and `notebooks/README.md` disagree, and part of the Part 2 pipeline can't run
- **Covers:** PA-20, P1-15 (run order, Flowers102, calibration comment), P2-19, P3-14 (except README:125–126, which is in R-07)
- **Fix type:** mechanical
- **Area:** `README.md:47`, `:56`, `:73–103`; `run_all.sh`; `notebooks/README.md`; `src/tune_enhance.py`
- **The fix (one command list, in `run_all.sh` order, written the same in all three files):**
  - Above the list: "These commands retrain and overwrite the frozen files. To rebuild only the report: `./run_all.sh report`."
  - Part 1: add `python -m src.analysis_part1` (README only; `run_all.sh:47` has it) and `python -m src.analysis_part1 --finetuned analyzer_final --out reports/part1_analysis_hierarchical.json` (both). Comment at `run_all.sh:43` and README: "the reported run had `data/dev_content_reserved.json` present (built by `src.build_dev_content`); without it a different Places365 subset is drawn". Note the Flowers102 download.
  - Part 2: rename the step "first design: λ and screening (historical; overwrites a frozen file)", add `validate_screening` and `tune_enhance select`, and a line that μ = 16 is set by hand in `tune_style freeze`. `tune_enhance.py:199` → `EnhancementPolicy()`, and at the start of `main()` refuse to run if `reports/enhance_tuning.json` exists unless `--force`.
  - Part 3: `python -m src.analysis_part3` (reads JSON only; safe); mark `run_feature_b` "never rerun".
  - Report: `python -m src.build_figures`, `python -m src.build_report`, then print `reports/REPORT.html` to PDF.
  - README:47 → "Part 2 image metrics (its SSIM is also used inside the search objective)"; README:56 → app.md PA-20 step 4; `run_all.sh:6` usage adds `setup`; the two manual steps as comments.
- **Blocked by:** nothing
- **Evidence:** README omits `analysis_part1`, `analysis_part3`, `build_figures`, `build_report`; `tune_enhance.py:199` passes `screen_steps`, which `EnhancementPolicy` doesn't have.

#### R-45 · The tests FAIL where they promise SKIP, and the README doesn't say what a full run needs
- **Covers:** PA-16
- **Fix type:** mechanical
- **Area:** `tests/run_tests.py`; `README.md`
- **The fix:** app.md PA-16 steps 1, 2, 4, 5 (`_have()` that rejects LFS pointers, using `open(p, "rb").read(40)`; guard `recorded_stats_match_the_actual_splits` on `data/pets_splits.json`; "runs without pytest"; README note). Step 3 is R-43. Check the FAIL/SKIP list against the saved real-weights test output.
- **Blocked by:** nothing. **Real-weights run:** the only FAIL was `recorded_stats_match_the_actual_splits` ("Dataset not found") when the dataset was missing, a FAIL where a SKIP is promised. With the dataset in place, 0 FAIL. The static "10 FAIL" applies only when LFS pointer files are on disk.
- **Evidence:** static reading in `app_lfs_tests.py` part 3; with no `.pt` files, 2 tests still FAIL.

#### R-46 · Environment statements: the metrics excuse is false, versions are unrecorded, and the README misses Windows and internet
- **Covers:** PA-18, PA-19
- **Fix type:** mechanical (PA-18), team for the versions (PA-19)
- **Area:** report text BR `:110–118`; `README.md:14–20`, `:128–139`; `requirements.txt`
- **The fix:** BR `:113–118` and README:136–139: app.md PA-18 text ("Only packages from the course environment were used. The Part 2 image metrics … are written in `src/metrics_style.py` …"). PA-19 steps 1–4: add `scipy` (tidying only; `scikit-learn` already brings it), record torch and torchvision versions, the README sentence on the machine, the course environment (tested or not), internet on first run, the Windows command; confirm "trained on a single Apple Silicon laptop".
- **Blocked by:** team (T18) for PA-19; input: a course environment (Windows, CPython 3.14.8) to say "tested"
- **Evidence:** scikit-image, torchmetrics and pytest are in the course file (lines 121, 183, 245); no file records the torch version.

#### R-47 · `EXPLAINER.md` contradicts the code and must not reach the zip or our study
- **Covers:** PA-14, P1-16, P3-18
- **Fix type:** mechanical
- **Area:** repo housekeeping; `CODE_GUIDE.md`
- **The fix:** after the team checks `CODE_GUIDE.md`, `git rm EXPLAINER.md` in its own PR; until then exclude it from the zip (R-17). If `CODE_GUIDE.md` goes in the zip, cut its EXPLAINER sections (`CODE_GUIDE.md:4, 205, 628–632, 942–944, 1237–1242`) from the submitted copy. Optional header: "Superseded by CODE_GUIDE.md; contains known errors."
- **Blocked by:** team (T16: is `CODE_GUIDE.md` in the zip?)
- **Evidence:** about 20 contradicted claims (Stage 1); `CODE_GUIDE.md` points to `EXPLAINER.md` in at least 5 places.

#### R-48 · Stale comments, docstrings and a test name in code that may be edited
- **Covers:** P1-20, P3-13, P2-18 (non-frozen files); P1-17 (`calibrate_ood.py:265`)
- **Fix type:** mechanical (comments only)
- **Area:** code comments in `src/data_pets.py`, `calibrate_ood.py`, `analysis_part1.py`, `tune_analyzer.py`, `tests/run_tests.py:467`, `src/curator.py`, `run_feature_b.py`, `analysis_part3.py`, `tune_enhance.py`, `compare_optimizers.py`, `preference_study.py:10`
- **The fix:** part1.md P1-20 list (add the skipped >400 buckets to the `data_pets.py:75` comment); part3.md P3-13 texts (prove comment-only with R-24's AST check); part2.md P2-18 for the non-frozen files, plus the `tune_enhance.py` header line "This script belongs to the first design (λ, screening). The final objective's μ was not chosen here." Merge after R-02, R-12 and R-44, which touch other lines of the same files.
- **Blocked by:** nothing
- **Evidence:** each line checked in the second passes (part1-second-pass P1-20, part2-second-pass P2-18, part3-second-pass P3-13).

#### R-49 · `CODE_GUIDE.md`: wrong pointers, and the stale comments in frozen files
- **Covers:** P1-24; P2-18 (frozen files); P3-02 (CODE_GUIDE:1246, 1256); notes from P2-07, P2-11, P3-05, P3-13
- **Fix type:** mechanical
- **Area:** code guide
- **The fix:** part1.md P1-24 bullets. A "Known stale comments" table for the five frozen files (`enhance.py:1–24, 51–54, 73–74, 79`; `style_classifier.py:19–28, 280`; `metrics_style.py:1–8, 78`; `run_eval20.py:44–45`; `nst.py:52–55, 154–156`), Q's `about` and `style_policy.json` → `notes`, each with the correct statement. Update the §3.5 reading at `:1246`, `:1256`. Add R-21, R-31 and R-44 to "Known gaps". From then on, every code fix updates the guide (plan).
- **Blocked by:** nothing
- **Evidence:** `run_all.sh` command lines are 35/38/41/44 (part1-second-pass P1-24); the frozen files can't be edited.

#### R-50 · "Every number comes from a file" is false, and the build says so in two places
- **Covers:** PA-17 (docstring and rebuild parts; its W&B and §2.7 parts are R-30 and R-02)
- **Fix type:** mechanical
- **Area:** BR docstring line 9; `notebooks/README.md:23–25`
- **The fix:** "Most numbers are read from the JSON results; a few are written into the text of `src/build_report.py`." Update it to the true state once the typed-number fixes have merged. Rebuild only on the inputs machine.
- **Blocked by:** nothing
- **Evidence:** `app_report_rebuild.py`: 11 diff lines on rebuild; typed numbers listed in Stage 1 (app#94).

### Nice to have

#### R-51 · Ambiguous labels in Part 1 figures and tables
- **Covers:** P1-19
- **Fix type:** mechanical
- **Area:** report text BR `:190`, `:416–420`; `src/build_figures.py:49–71`, `:119–124`, `:199–209`
- **The fix:** part1.md P1-19 (display key "MSP, same model (Places B)"; a legend saying which colour is 1 and which is 2 unfrozen stages; loss panel title; "fine-tuned + hierarchy (app model, extension)"). Merge after R-31 (same table).
- **Blocked by:** nothing
- **Evidence:** "baseline msp breed" is the hierarchical model's MSP (`calibrate_ood.py:241–247`).

#### R-52 · Typed numbers and one loose phrase in Part 1
- **Covers:** P1-23 (bullets 1–3)
- **Fix type:** mechanical
- **Area:** report text BR `:139–140`, `:250–251`, `:297`
- **The fix:** part1.md P1-23 bullets 1–3 ("where exactly one of the two models is right"; compute "about 80" and "two thirds"). Bullet 4 is in R-11.
- **Blocked by:** nothing
- **Evidence:** 238 = only-one-correct; 2942/37 = 79.5; 2483/3669 = 67.7%.

#### R-53 · The app can show a species that contradicts the breed
- **Covers:** P1-21, PA-26
- **Fix type:** limitation (an engine change only if May decides)
- **Area:** report text BR after `:382`; optional engine (`engine.py:283–289`)
- **The fix:** part1.md P1-21 limitation sentence, adding that the ~1% is measured before the open-set filter. Optional (May decides): app.md PA-26's note or the species implied by the breed. Merge after R-11.
- **Blocked by:** nothing for the wording
- **Evidence:** test `hierarchy_consistency` 0.991; the engine picks species and breed independently.

#### R-54 · Seven sentences with no saved evidence in Part 2
- **Covers:** P2-24
- **Fix type:** mechanical
- **Area:** report text BR `:508`, `:640`, `:679–681`, `:687`, `:734–736`, `:971–980`
- **The fix:** part2.md P2-24 list, with the second-pass change for `:687`: "which costs a similar number of pixel-steps (we did not time it)". The border colours at `:971–972`: compute them in BR from the painting file in `materials/styles/`, or delete them.
- **Blocked by:** nothing
- **Evidence:** no script or JSON produces these (Stage 1 R14, R57, R65, R67, R77, R86, R90).

#### R-55 · The screening tests used the first objective, not the final one
- **Covers:** P2-25
- **Fix type:** mechanical
- **Area:** report text BR `:698`
- **The fix:** add "(measured with the first objective; we did not repeat it for the final SSIM objective)".
- **Blocked by:** nothing
- **Evidence:** `validate_screening.py:41–42`, `tune_enhance.py:249–252` rank with log p − λ · content distance only.

#### R-56 · "A unit test asserts both": no test checks eval mode
- **Covers:** P2-23
- **Fix type:** mechanical
- **Area:** `tests/run_tests.py` after line 322
- **The fix:** `assert not vgg.features.training, "VGG must be in eval mode"` (it will pass: `nst.py:104` calls `.eval()`).
- **Blocked by:** nothing
- **Evidence:** the test checks `requires_grad` only.

#### R-57 · §3.4 statistics: overlapping intervals, the AP interval, "-0.0000", the P@5 ceiling
- **Covers:** P3-X2; P3-17 (the §3.4 parts)
- **Fix type:** mechanical
- **Area:** report text BR `:1216`, `:1225–1246`; `src/analysis_part3.py`
- **The fix:** part3-second-pass.md P3-X2 (a bootstrap of the difference between the two splits' gains in `analysis_part3.py`, seed 1337; the two new sentences, numbers from P3). From part3.md P3-17: delta format `f"{round(x, 4) + 0.0:+.4f}"`; lead-in before the component table; the "include zero" sentence conditional on `excludes_zero`; the P@5 ceiling computed from Q.
- **Blocked by:** nothing
- **Evidence:** REPORT.md:584 prints `-0.0000`; AP on `final` excludes zero (P3 `splits.final.metrics.ap.bootstrap.excludes_zero`).

#### R-58 · A latent engine bug: fusion weights are never passed to `Curator`
- **Covers:** P3-19
- **Fix type:** mechanical
- **Area:** engine (`student/engine.py:196`)
- **The fix:** add `fusion=blob["fusion"].to(self.device) if blob.get("fusion") is not None else None` to the `Curator(...)` call.
- **Blocked by:** nothing (not active: the chosen configuration uses neither ranker)
- **Evidence:** `curator.py:226` raises when `use_fusion` is set and no weights were passed.

#### R-59 · Part 4 says "per-class scores"; the engine returns the top 5
- **Covers:** PA-25
- **Fix type:** limitation (wording)
- **Area:** report text BR `:1309–1310`
- **The fix:** "returns the species/breed hierarchy and the five most likely breeds with their probabilities".
- **Blocked by:** nothing
- **Evidence:** `engine.py:320,329`; `app_contract.py`.

#### R-60 · The Generate caption never shows the chosen candidate, its classifier score or the trial count
- **Covers:** PA-28
- **Fix type:** team only
- **Area:** `student/app.py:246–256` (optional TODO), or the demo
- **The fix:** team decides (app.md PA-28): extend `_result_caption` and change "unmodified" in BR `:90`, `:1304` and README:4, :30; or keep `app.py` as it is and show the candidate from saved outputs.
- **Blocked by:** team (T20)
- **Evidence:** `generate()` returns `candidate`, `target_prob`, `trials`, `search_seconds`; the caption prints none.

#### R-61 · The app's only sample photos are three non-pets
- **Covers:** PA-29
- **Fix type:** team only
- **Area:** `materials/content/`
- **The fix:** add one or two pet photos we own, or a cited Oxford-IIIT Pet test image. The Places365 citation is in R-10.
- **Blocked by:** team (T20)
- **Evidence:** the three `dev_*.jpg` are 256×256 non-pets, so "Use a sample photo" can only show a rejection.

#### R-62 · `curator.load_gallery` reads the UTF-8 manifest without an encoding
- **Covers:** PA-30
- **Fix type:** mechanical (May approves: `curator.py` is in R-24's comment-only group)
- **Area:** `src/curator.py:95,102`
- **The fix:** `read_text(encoding="utf-8")`. No change on macOS; record the new hash.
- **Blocked by:** nothing
- **Evidence:** the manifest has non-ASCII titles; on Windows `read_text()` uses the locale code page.

---

## 3. Team must answer

Only the three of us can settle these. Each answer unblocks the entries listed.

| # | Question | Unblocks |
|---|---|---|
| H1 | Who chose the baseline style weight 1e6, and how? (After the blind rating, each of us also writes down our own pick from the strips.) **(18 Dec: the team.)** | R-04 |
| H2 | Who made the "human" candidate picks? The file says it was not an independent rater. **(18 Dec: the team; the picks file says otherwise.)** | R-03 |
| H3 | Who saw the visual observations ("looked less stylised", "a cathedral facade needs a quarter of the baseline weight …")? One more H3 item is in the sealed list. | R-04, R-03 |
| H4 | Who paired each final photo with a painting, and when? Is "no parameter was chosen by looking at them" true? | R-06, R-16 |
| H5 | ~~Who was the rater of the first, discarded preference study? Do we have its folder? ~~ Dropped with the study (R-02c). | R-02 (and the sealed list) |
| H6 | Who wrote the 60 queries and grades, when, and with what on screen? **(18 Dec: not pursued; R-05 uses neutral wording.)** | R-05 |
| H7 | Who chose the Oxford-IIIT Pet dataset, and why (Tutorial 6 used the same one)? | R-33 |
| H8 | Who checked the breed → ImageNet mapping, and do we stand by its two judgement calls? | R-33, R-18 |
| H9 | Whose photos are the 20, and does everyone shown agree to appear? | R-27, R-17, R-42 |
| T1 | What is the real reason the app ships the hierarchical model? **(18 Dec: not known; the report keeps the neutral sentence.)** | R-11 |
| T2 | Did `data/dev_content_reserved.json` exist when calibration first ran? Is the old `ood.json` kept anywhere? | R-31, R-44 |
| T3 | Where is `wandb/`? Were the runs synced, and what is the project link? **(18 Dec: not pursued; R-30 keeps neutral wording.)** | R-30 |
| T4 | How was μ = 16 chosen, by whom, and after seeing what? | R-03 |
| T5 | The real timeline: photos received → development set built → second design → μ set → freeze → evaluation. Was the development set built after seeing the 20 photos (5 of its 6 paintings match the final pairing)? | R-06, R-16, `review/timeline.md` |
| T6 | Was `data/places365` present when the style classifier was trained (training log or W&B run `part2-style-classifier`)? | R-14, R-10 |
| T7 | Was L-BFGS really the first optimiser tried? | R-39 |
| T8 | Who did the "external code review" before the last freeze record? | R-13 |
| T9 | When were the two primary metrics chosen, and is it recorded anywhere? | R-41 |
| T10 | Why 384 px, 300 steps, content initialisation and learning rate 0.02? | R-38 |
| T11 | Why Feature B, and why these candidates? | R-35 |
| T12 | Part 3's first run: who ran it, which candidates did it have, what did it show (any log)? How many runs scored `final`? | R-07, R-05 |
| T13 | Two of us label the 40 held-out queries (subject / colour or light / technique / mood) from the text only. | R-37, R-22 |
| T14 | Names, IDs and Moodle group for the cover. Is the GitHub repo public? | R-09 |
| T15 | Which drive folder holds the weights? Do the weights stay in Git LFS? | R-08, R-26 |
| T16 | Zip decisions: `CODE_GUIDE.md`, `CHANGES.md`, a copy of the split file, `REPORT.md`/`REPORT.pdf`. | R-17, R-47 |
| T17 | One honest sentence on the tools used, agreed by all three. | R-10 |
| T18 | Which torch and torchvision versions and which machine were used? Was the course environment tested? | R-46 |
| T19 | Species/breed disagreement on screen: keep and state it, or change the engine rule (May decides)? | R-53 |
| T20 | Extend the Generate caption in `app.py`? Add a pet sample photo? | R-60, R-61 |
| T21 | What do the two photos described in §1.5 show, and which breed did the app give the pet? (after the blind rating) | R-42 |

Also before Stage 3 ends: fill in every blank row of `review/human-claims.md` and `review/timeline.md`, and agree on one "who did what" answer.

---

## 4. Cheap wins

At most five (the plan's limit), after the must-fix items. Fastest and most valuable first. None needs training.

1. **What the Optuna search learned, in two sentences in §1.4** (part1.md cheap win 2). Light augmentation beat standard over completed trials, and unfreezing one or two stages tied at the best value, so "unfreeze = 1" is a tie-break. Computed in BR from `optuna_analyzer.json`. Goes in the same PR as R-19. Answers "did Optuna really prefer one stage?".
2. **One "shared vs automatic" table in §2.4** (part2.md cheap win 2), built in BR from `style_policy.json`: what is fixed for every image, what the search picks per image, and what we chose per image before the run (the painting). The Part 4 outline asks for exactly this.
3. **Show that the classifier responds to stylised images** (part2.md cheap win 1). On the development pairs the target-painting probability rose with the style weight in every (pair, profile) series. Compute it in BR from `enhance_tuning.json`, not from `review/checks/part2_classifier_numbers.py`. Answers "why trust a classifier trained on real paintings?".
4. **Paired flat vs hierarchical test** (part1.md cheap win 1): `python -m src.analysis_part1 --baseline analyzer_finetune --finetuned analyzer_final --out reports/part1_flat_vs_hier.json`. It reads only the saved test logits (now on the inputs machine) and writes a new file. Turns R-11's "we cannot say" into a McNemar p-value. May approves before it goes in.
5. **A retrieval-examples figure for §3.6** (part3.md cheap win 1): two successes and two failures, query plus top-5 thumbnails from FB's saved `top5`, raw CLIP above and improved below, relevant paintings outlined. Matplotlib and PIL only, in `src/build_figures.py`. Goes with R-22.

Not picked (still possible later): the two Subject-tab screenshots (part1.md 3; they come out of R-15 anyway), the one-off compute sentence (part2.md 3), the query-type breakdown (part3.md 2; it is R-37), the pooled 40-query interval (part3.md 3), and app.md's three cheap wins (they are R-28, R-08 + R-45, and R-10).

---

## 5. Not checked

A check whose input is missing is "not checked", never a pass.

| Check | Waiting for | Entries |
|---|---|---|
| The blind rating; captions; side-by-side examples | the 20 photos (`eval/content20/`) or the prepared `reports/preference_study/` (Lydia) | R-02, R-29, sealed list |
| The photos' SHA-1 against the manifest; a search for resized copies of them in other folders | `eval/content20/` (Lydia) | R-06, R-16 |
| What the two §1.5 photos show; consent | `eval/content20/` and the team | R-42, R-27 |
| The first preference study's numbers and rater | `reports/preference_study_attempt1/` (Lydia) | R-02, sealed list |
| Figure rebuild (per-class, confusion and other split-based figures); the split-file copy; `recorded_stats_match_the_actual_splits` | `data/pets_splits.json` (Lydia) | R-21, R-17, R-45 |
| Development-set provenance; whether it was built before the photos (file dates); whether the app's sample photos are development photos; per-layer style-loss sizes; an L-BFGS re-measure | `data/dev_content/` with `PROVENANCE.json` (Lydia) | R-06, R-61, R-40, R-39 |
| "34 runs" and "synced" | `wandb/` or the W&B site (Lydia) | R-30 |
| Whether the old `ood.json` chose the same score and the same Places365 subsets | the old 299-byte `ood.json` (training machine or backup) and T2 | R-31 |
| Whether the classifier's photo class used Places365 | `data/places365` or the classifier's training log / W&B run | R-14 |
| Whether the zip fits | the Moodle box's size and type limits | R-17 |
| Tests and app in the course environment; Windows behaviour of the manifest read | a Windows setup with CPython 3.14.8 and torch 2.14.1 (ours is macOS, Python 3.13) | R-46, R-62 |
| On-screen text in the real app, seen by a person (the test suite and every engine method are **done**, `checks/out/stage2_real_weights_summary.md`) | a person at the inputs machine | R-15, R-28, R-43, R-58 |
| Every app tab by a person, with screenshots; Generate only after the blind rating | a person at the inputs machine | R-15, R-28 |
| Part 3's first run (the source of the story in §3.3) | run logs, if any, and T12 | R-07 |
| Whether today's hashes reproduce the recorded 11 groups / 23 images | **done 17 December:** yes, exactly (11 groups, 23 images, split sizes 2942 / 738 / 3669), with Pillow 13.0 (`review/safe-to-rerun.md`) | R-23 |
| The border colour numbers in §2.9 | nothing missing (PIL and the paintings are here); not run yet | R-54 |

The duplicate check across trainval and the official test split is now **done** (R-23). Whether any trainval pair straddles train and validation would need `data/pets_splits.json`, but the shortcut missed none of the 13 pairs, so the recorded groups already hold them.

---

## Index: where each original ID went

| Original | R-ID | | Original | R-ID | | Original | R-ID | | Original | R-ID |
|---|---|---|---|---|---|---|---|---|---|---|
| P1-01 | R-11 | | P2-01 | R-03 | | P3-01 | R-07 | | PA-01 | R-09 |
| P1-02 | R-21 | | P2-02 | R-03 | | P3-02 | R-12 | | PA-02 | R-08 |
| P1-03 | R-18 | | P2-03 | R-13 | | P3-03 | R-07 | | PA-03 | R-17 (step 4: R-27) |
| P1-04 | R-19 | | P2-04 | R-06 (README: R-16) | | P3-04 | R-07 | | PA-04 | R-10 |
| P1-05 | R-20 | | P2-05 | R-04 | | P3-05 | R-05 | | PA-05 | R-03, R-04, R-05 |
| P1-06 | R-23 | | P2-06 | R-14 | | P3-06 | R-22 | | PA-06 | R-15 |
| P1-07 | R-16 (one bullet: R-11) | | P2-07 | R-14 | | P3-07 | R-10 | | PA-07 | R-16 |
| P1-08 | R-34 | | P2-08 | R-06 | | P3-08 | R-35 | | PA-08 | R-16 |
| P1-09 | R-32 | | P2-09 | R-04 | | P3-09 | R-36 | | PA-09 | R-08 |
| P1-10 | R-31 | | P2-10 | R-02 (RATERS note: R-01) | | P3-10 | R-37 | | PA-10 | R-43 |
| P1-11 | R-31 (engine: R-28) | | P2-11 | R-39 | | P3-11 | R-37 | | PA-11 | R-28 |
| P1-12 | R-11 | | P2-12 | R-03 | | P3-12 | R-28 | | PA-12 | R-28 |
| P1-13 | R-30 | | P2-13 | R-14 | | P3-13 | R-48 | | PA-13 | R-28 |
| P1-14 | R-33 | | P2-14 | R-10 | | P3-14 | R-44 (README:125–126: R-07) | | PA-14 | R-47 |
| P1-15 | R-44 (README:22/32: R-08; split file: R-17) | | P2-15 | R-38 | | P3-15 | R-24 | | PA-15 | R-10 |
| P1-16 | R-47 | | P2-16 | R-13 (hash list: R-24) | | P3-16 | R-05, R-22, R-36, R-37 | | PA-16 | R-45 |
| P1-17 | R-42 (consent: R-27; print: R-48) | | P2-17 | R-40 | | P3-17 | R-07, R-57 | | PA-17 | R-50 (W&B: R-30; §2.7: R-02) |
| P1-18 | R-10 | | P2-18 | R-48, R-49 | | P3-18 | R-47 | | PA-18 | R-46 |
| P1-19 | R-51 | | P2-19 | R-44 | | P3-19 | R-58 | | PA-19 | R-46 |
| P1-20 | R-48 | | P2-20 | R-29 | | P3-X1 | R-36 | | PA-20 | R-44 |
| P1-21 | R-53 | | P2-21 | R-41 | | P3-X2 | R-57 | | PA-21 | R-25 |
| P1-22 | R-31 | | P2-22 | R-27 | | | | | PA-22 | R-26 |
| P1-23 | R-52 (bullet 4: R-11) | | P2-23 | R-56 | | | | | PA-23 | R-28 |
| P1-24 | R-49 | | P2-24 | R-54 | | | | | PA-24 | R-30 |
| P1-X1 | R-11 | | P2-25 | R-55 | | | | | PA-25 | R-59 |
| P1-X2 | R-19 | | P2-X1 | R-06 | | | | | PA-26 | R-53 |
| | | | P2-X2 | R-01 | | | | | PA-27 | R-28 |
| | | | | | | | | | PA-28 | R-60 |
| | | | | | | | | | PA-29 | R-61 |
| | | | | | | | | | PA-30 | R-62 |
| | | | | | | | | | PA-X1 | R-28 |
| | | | | | | | | | PA-X2 | settled by this merge |
| | | | | | | | | | PA-X3 | R-08 |
