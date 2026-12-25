# Changes after the first draft

The first draft is the commit tagged `draft` (10 December 2026). Every fix made after it is listed here, one line per merged pull request. Each line gives the problem ID (from the team's review), what changed and why, the old and new number if a number changed, and who approved it. `git diff draft` shows every change in full.

| ID | What changed | Why | Old → new number | Approved by |
|---|---|---|---|---|
| R-25 | run_all.sh refuses to retrain (all, part1, part2, part3) once the project is frozen, unless ALLOW_RETRAIN=1; header rewritten | the header promised to stop for the human steps, but it would retrain and overwrite the frozen files | – | May |
| R-44 | run_all.sh, README.md and notebooks/README.md list one run order; tune_enhance.py: EnhancementPolicy() fix and a --force guard on enhance_tuning.json | the three files disagreed and tune_enhance render crashed; the guard keeps the frozen file safe | – | May |
| R-26 | .gitignore covers data/, eval/content20/, app outputs, REPORT.html, the study key and sheets, *.pth/*.ckpt; README and materials/content/README.md say what is ignored | one git add . would have committed the 20 personal photos | – | May |
| R-02 (dropped by R-02c) | preference-study scoring pooled by item; agreement for every pair; reads spreadsheet-saved ballots | pooling counted an item once per rater; only two raters compared | – | May |
| R-28 | engine display lines: max-logit name, real TPR/FPR, search time, CLIP model and 'final' split, frozen-procedure note; smoke_mps uses the curator's CLIP | the app showed "MSP", "nan%", one paint's time and a different model name | "MSP < 2.982" → "max breed logit < 2.982"; "TPR nan%, FPR nan%" → "TPR 95%, FPR 2%"; enhanced seconds one paint → whole search | May |
| R-43 | baseline and fallback paint via ArtEngine._baseline, without the style classifier; Part 4 fallback sentence | "the screen always gets a picture" was false when the classifier is missing | – | May |
| R-58 | engine passes the saved fusion weights to Curator | a fusion-ranker configuration would have crashed the app (latent; not the chosen one) | – | May |
| R-45 | test guards reject LFS pointers; the stats test SKIPs without data/pets_splits.json instead of writing one; README Tests note | tests FAILed or wrote a split file where they promise SKIP | no-weights run: 1 FAIL → 0 from this entry (generate_falls_back is R-43) | May |
| R-56 | the VGG frozen-backbone test also asserts eval mode | the report's "a unit test asserts both" was half true | – | May |
| R-18 | §1.3 gain-share sentence computed from part1_analysis.json, with the mapping sensitivity | "essentially all" was false | "essentially all" → 49 of 64 (77%); "two thirds" → 68% | May |
| R-19 | §1.4 budget from trial states, floats to 3 significant digits; Optuna figure draws each trial once | n_completed counts pruned trials; pruned plotted twice | 30 completed → 13 completed, 17 pruned | May |
| R-20 | §1.1 transforms: both strengths, each model's strength from config.aug, eval resize 255 px | described the baseline's augmentation for all models | 256 px → 255 px | May |
| R-21 | per-class and confusion figures load the flat fine-tuned model's logits; constrained layout | figures showed the hierarchical model under the flat model's table | – | May |
| R-34 | §1.2 training paragraph + settings table from each model's config; §1.5 second-head sentence | the report never said how the models were trained | – | May |
| R-51 | Part 1 labels: "MSP, same model (Places B)", "app model, extension", loss-panel title, unfrozen-stages legend | labels confused which model is which | – | May |
| R-52 | §1.1 "about 80" computed from the split stats; §1.3 "where exactly one of the two models is right" | typed number; "disagree on" was loose | – | May |
| R-36 | §3.2 tag-blend sentence and ranker training settings added; rephrasing claim softened | method description was incomplete and the penalty wording imprecise | – | May |
| R-55 | §2.5: '(measured with the first objective; we did not repeat it for the final SSIM objective)' | the screening tests never used the final objective | – | May |
| R-54 | five §2.1–2.5 sentences reworded (pooling, confound, convergence, pixel-steps, SSIM) | stated as facts with no saved evidence | – | May |
| R-41 | §2.6 protocol text: six significance tests; last-four-rows wording; SSIM win-count note; 'nominated in advance' dropped | the description did not match the results file | seven → six significance tests | May |
| R-50 | build_report.py docstring and notebooks/README.md: "every number comes from a file" → "most numbers are read from the JSON results; a few are written into build_report.py" | the claim was false | – | May |
| R-59 | Part 4 Subject row: "per-class scores" → "the five most likely breeds with their probabilities" | the engine returns the top 5 only | – | May |
| R-11 | §1.2/§1.5: no "second rejection signal"; validation 2 of 738; gap 21 test images; 99% → validation; (19 images); species scores beat softmax not max-logit | false claim was the reason given for shipping the hierarchical model | "about 99% of test" → 99.7% of validation | May |
| R-39 | §2.2 'stalls' explanation replaced by the softened, logged-loss wording; JSON 'conclusion' no longer printed | contradicted by the report's own losses | – | May |
| R-06 | §2.3 part A: development set = 6 fixed pairs; real photo sizes; 'both optimisers' removed | the set and the photo sizes were described wrongly | 14 photos → 6 pairs; 'several thousand px' → 632–1536 px short side | May |
| R-22 | §3.6 successes/failures rewritten from saved held-out rows; nightclub/melancholy and 'consistently' removed | failure example was a success, two examples were dev queries | ensembling CI lower bound – → -0.018 | May |
| R-16 | README held-out section, §1.1 test-split sentence, Part 4 "Tests" | "read by exactly one script", "used once" and "absent from every training source" were false | – | May |
| R-32 | §1.3 limitation: baseline vs fine-tuned also differ in augmentation and smoothing | the comparison was presented as unfreezing alone | – → light 92.83% vs standard 92.11% (completed trials, 9 vs 4; unmatched groups, a hint only) | May |
| R-40 | Part 2 style-loss bullet: "keeps layers comparable" → the 4/C² factor, not measured | the claim was unsupported | – | May |
| R-31 | §1.5: validation vs test acceptance, ood.json regeneration, score rule, no animal non-pets | "keeps 95%" held only on validation; the regeneration was not mentioned | 95% → 92.4% on test (279 of 3669 refused) | May |
| R-12 | §3.5 conclusion and table (both splits); analysis_part3.py adds per-component partition | the old conclusion was not supported by the saved data | "largely lexical overlap" → cannot tell overlap from difficulty; new: ensembling +0.0691/-0.0172, tag-blend step +0.0495/+0.0068, median split +0.0659/-0.0053 and +0.0582/+0.0023 | May |
| R-57 | §3.4: gain-difference bootstrap, AP-interval sentence, P@5 ceiling, lead-in, delta format | overlapping intervals were a weak argument; '-0.0000'; P@5 ceiling unstated | – → final-minus-test gain +0.073 [-0.031, +0.177]; P@5 ceiling 0.550 / 0.470 | May |
| R-48 | stale comments/docstrings in data_pets, calibrate_ood, analysis_part1, tune_analyzer, curator, run_feature_b, analysis_part3, tune_enhance, compare_optimizers; toy test renamed | they misdescribed the code and results | – | May |
| R-49 | CODE_GUIDE.md: stale-comments table for the frozen files, analysis_part1 pointer and --out caveat, Part 1 known gaps, §3.5 reading | the guide pointed wrongly and the frozen files' comments can't be edited | – | May |
| R-07 | §3.3 first-run numbers, selection wording, split roles, dev table labels; §3.6 tag-weight limitation; Part 3 figure labels; README | 0.729 had no source; the tag weight was not cross-validated | 0.729 vs 0.791 → 0.7154 vs 0.7232 (saved run, `final`); 0.9752 relabelled in-sample refit (CV 0.7731, below raw CLIP's 0.7745) | May |
| R-23 | §1.1 duplicate text; new src/check_duplicates.py and reports/duplicates_check.json | shortcut and missing test comparison were not stated | – → 0 of 13 trainval pairs missed; 23 test images duplicated; test acc 88.74→88.70, 90.49→90.46, 89.92→89.88; each model 22 of 23 right | May |
| guide | CODE_GUIDE.md line references redone after the Stage 3 merges | merges left stale line numbers | – | May |
| R-02b (dropped by R-02c) | preference-study caveat without a rater count | May's decision not to state the number of raters | – | May |
| R-02c | report §2.7 (blinded preference study) removed; §2.8–2.9 renumbered to §2.7–2.8 | optional in the brief; May's decision | – | May |
| R-03 | §2.5: λ sentence corrected; the candidate picks are called the reference picks in their file; μ support computed and stated as a limitation | the λ claim was false and μ had no saved source | – | May |
| R-04 | §2.2/§2.3: "chosen by visual inspection of the development sweep"; plain description of the strips; one style-weight strip in the report | unconfirmed wording; no strip in the report | – | May |
| R-05 | §3.1/§3.5 and README: only what the query file records about when the queries were written | unconfirmed claims about the queries | – | May |
| R-06 | §2.3 parts B and C: no PROVENANCE.json citation; the three choices the final photos influenced are stated | unverifiable provenance and "untouched" claims | – | May |
| R-08 | README: the trained weights are in the repo via Git LFS | the old "not committed / git-ignored" wording was false | – | May |
| R-09 | report cover (university, course, team, Moodle group, date) from an untracked cover.json | the report had no cover | – | May |
| R-10 | "What we reused and what we built" table, inline citations, References, one neutral AI-use line | the assignment asks what was reused; almost nothing was cited | – | May |
| R-13 | §2.6: the full freeze-record story; the metrics_style.py change stated as a limitation | the old text said no frozen part changed | – | May |
| R-14 | §2.4: training data, model and training paragraph; the overlapping validation split as a limitation | wrong data description, no model description | – | May |
| R-27 | §2.6: the photos are our own, used with the consent of everyone shown | source and consent were not stated | – | May |
| R-28 | Models tab: the style classifier's validation accuracy carries the overlap caveat | match report §2.4 | – | May |
| R-30 | W&B paragraph without a run count or sync claim | neither could be checked | – | May |
| R-17 | requirements.txt stands alone and lists scipy | it pointed to a file not in the repo; scipy was missing | – | May |
| RS-01 | intro and §2.8 headline: edges slightly better (not significant after correction), no change on content, colour significantly worse; "proposes a cause" | "significantly improves structural fidelity" rested on one secondary measure with no correction for six tests | "significantly" → better on 15 of 20, p = 0.04, threshold 0.05 / 6 = 0.0083 | May |
| RS-02 | §2.8 cause stated as our explanation; development picks shown; search numbers described correctly; counts computed | the cause was presented as proven, the development data already showed the problem, and "the probability behaves as intended" was false | "did not surface" → coarse on 5 of 6 dev pairs, colour worse on all 5; probability 0.166 → 0.159, higher on 10 of 20 | May |
| RS-03 | appendix caption notes from a stated rule, numbers only; §2.7 speckle and §2.8 "visually convincing" removed | the notes were visual judgements picked by a rule on two numbers | – | May |
| R-09 | cover: IDs optional | the team's names are enough for the cover | – | May |
| notes-1 | cover: 'Team 005: …'; the 'Submitted' and 'Built from the code on' lines removed | May's notes on the report | – | May |
| trim-2 | §2.2 optimiser choice cut; §2.5 shortened | May's decision | – | May |
| trim | report trimmed to what the brief requires: What was built; §1.1 licence; §1.2 test-comparison figure; §1.3 per-class figure, confusion figure and table; §1.5 ood.json paragraph, personal-photo figure; §2.1 Gram-matrix paragraph; §2.3 Places365 resolution paragraph, style-weight plot; §2.6 freeze-record history, metrics figure, candidate-choice figure; §2.7 painted frames; §3.4 held-out figure; §3.5 tag-blend confound; Part 4 Tests; appendix table | May's decision | – | May |
| trim-3 | §1.1: 'That matters' sentence cut; duplicate-search method and the 23 test duplicates shortened | May's decision: more detail than the brief requires | none; same results, fewer numbers quoted | May |
| photos-1 | The 20 evaluation photos replaced (9 of the first 20 had black screenshot bars, two showed the same scene); pairs approved and frozen before painting; first results summarised in reports/eval20_first_evaluation.json | May's decision | all of §2.5, §2.6, the appendix, and the own-photos check in §1.5 | May |
| cut-1, 11 | §3.3 protocol error shortened; the tag-weight paragraph moved here from §3.5 | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-2 | §2.4: μ = 16 stated as a limitation; the comparison with the reference picks dropped | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-3 | §2.4: the first design in one paragraph; its figure dropped | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-4 | §1.5: why max-logit, in plain words | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-5 | §3.2: the two rankers in four sentences | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-6, B, C | §3.4: `test` table became one line; candidate table dropped; bootstrap and nDCG@5 explained | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-7 | §2.2: development set shortened; names the first photo set | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-8 | §1.3: baseline limitation shortened | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-9 | §2.3: profile totals in two sentences; SSIM explained | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-10, 13 | §1.3: ImageNet explanation shortened; breed table dropped; McNemar in plain words | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-12 | §2.3: classifier splits shortened | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-14, A | §1.5: species head and accept-everything baseline shortened; figure dropped | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-15 | §1.2 W&B and Part 4 integration notes shortened | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-16 | §2.1: style-loss difference in one sentence | May's decision (report-cuts-plan.md) | none; same results | May |
| cut-D | §1.2: which model is which | May's decision (report-cuts-plan.md) | none; same results | May |
| photos-2 | §2.5 and §2.6 written for the new photos' results and shortened; appendix rebuilt | the first evaluation's numbers no longer apply; same conclusion (negative result) | CLIP content better on 10/20 → 10/20; colour distance better on 2/20 → 2/20; edges better on 15/20 (p = 0.041) → 13/20 (p = 0.263) | May (photos and pairs); text to be read |
| comments-1 | src/enhance.py: comments corrected after the evaluation (old screening and λ score; "at every lambda" → 4 of 7; "a third" → about half); the code is identical | they described the first design | – | May |
| code-notes | src/style_classifier.py and src/metrics_style.py: notes and one descriptive string corrected after the evaluation; src/calibrate_ood.py saves the species-head answer for the personal photos; README and CODE_GUIDE updated to match | the notes named the wrong training photos and called SSIM independent of the search; rerunning calibrate_ood would have dropped values the report reads | none; nothing was retrained or rerun | May |
| zip-match | src/tune_enhance.py, src/run_feature_b.py and the description in eval/feature_b_queries.json now use the same wording as the submitted code zip | the submitted zip and the `submission` tag should match | none; the queries, judgments and logic are identical. eval/feature_b_queries.json no longer matches its digest in the FREEZE files, because its description changed | May |
