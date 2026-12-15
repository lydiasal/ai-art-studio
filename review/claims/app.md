# Claims: the app, the engine and the project as a whole

**Stage 1, checked 15 December 2026, against the `review` branch (draft commit `648b92c`).**

**Scope:**
- `REPORT.md` "What was built" and the environment paragraph (lines 6–14)
- `REPORT.md` Part 4, Application integration (lines 625–640)
- all of `README.md`
- the general sections of `EXPLAINER.md` (§1 app table, §2, §3, the app part of §4.6, Quick reference)

**How it was checked:** files were only read. Hashes were computed with python3, and the report was regenerated in memory with `src/build_report.py`'s own functions, without writing anything. torch was not used. The `.pt` files are Git LFS pointers, so their recorded `oid sha256` was compared with the FREEZE records.

**Blinding:** item 2 of "What was built" (`REPORT.md:11`, from "The enhancement turns out…" to the end of the item) describes the result on the 20 final photos. It is **left out on purpose** and is checked in `claims/part2-eval20-SEALED.md`.

| # | Claim (short quote) | Where (file:line) | Evidence (file:line, JSON key, or command and output) | Status |
|---|---|---|---|---|
| **A** | **REPORT.md: introduction** | | | |
| 1 | "Report generated 2026-12-09" | REPORT.md:3 | `build_report.py:86` writes `date.today()`. `REPORT.pdf` has `/CreationDate D:20261209011958` | supported |
| 2 | "plugged into the assignment's unmodified Streamlit UI" | REPORT.md:8 | `diff` starter `student/app.py` against team `student/app.py`: no output. `shasum` gives `0140d8f0…` for both | supported |
| 3 | "through the `ArtEngine` class" | REPORT.md:8 | `app.py:23` `from engine import ArtEngine`. Every model call in `app.py` goes through `engine.*` | supported |
| 4 | "a 37-class cat and dog breed classifier on Oxford-IIIT Pet" | REPORT.md:10 | `pets_dataset_stats.json` `splits.*.n_classes` = 37, `meta.source` = Oxford-IIIT Pet | supported |
| 5 | "frozen-backbone baseline against an Optuna-tuned fine-tuned model on the same held-out test set" | REPORT.md:10 | `analyzer_baseline_result.json` `config.unfreeze` = 0. `analyzer_finetune_result.json` `config.unfreeze` = 1. Both are scored on `dl["test"]` (`train_analyzer.py:251`) | supported |
| 6 | "hierarchical classification (species → breed) with open-set rejection" | REPORT.md:10 | `analyzer_final_result.json` `config.hierarchical` = true. `student/checkpoints/ood.json` `enabled` = true. `engine.py:283-318` | supported |
| 7 | "Gatys neural style transfer implemented from scratch with PyTorch forward hooks on VGG-19" | REPORT.md:11 | `src/nst.py:5` (register_forward_hook), `nst.py:24` (torchvision `vgg19`), `nst.py:73` `gram_matrix` | supported |
| 8 | "a baseline chosen by visual inspection" | REPORT.md:11 | Only the text `style_policy.json` `notes.baseline_selection`. Nothing records who looked or what they saw | human claim, team must confirm |
| 9 | "on a separate development set" | REPORT.md:11 | `style_policy.json` `notes.development_content` = `data/dev_content`. `data/` is not in the repo | can't check here |
| 10 | "a classifier-guided enhancement that searches a fixed candidate set per image" | REPORT.md:11 | `enhance.py:91-117` `candidates()`. `style_policy.json` `enhancement.max_candidates` = 9 (3 multipliers × 3 layer profiles) | supported |
| 11 | "CLIP text-to-painting retrieval over the 20-painting gallery" | REPORT.md:12 | `materials/styles/manifest.json` has 20 entries. `curator.py:41` `CLIP_MODEL = "ViT-B-32-quickgelu"` | supported |
| 12 | "an improvement evaluated against raw CLIP on held-out queries" | REPORT.md:12 | `feature_b_results.json` `heldout.test` and `heldout.final` each hold `baseline` and `improved` | supported |
| 13 | "Everything was trained and evaluated on a single Apple Silicon laptop" | REPORT.md:14 | Only `eval20_results.json` `compute.device` records a device. FREEZE*.json `platform` = "Darwin 25.6.0 arm64". The training device is logged only to W&B (`train_analyzer.py:180`) | can't check here |
| 14 | "(mps — Apple M3 Pro (36 GiB unified memory))" | REPORT.md:14 | `eval20_results.json` `compute.device`, copied in by `build_report.py:110-113` | supported |
| 15 | "there was no CUDA GPU" | REPORT.md:14 | `device.py:17-20` prefers CUDA over MPS, and the eval run used MPS, so that machine had no CUDA. There is no record for the training runs | supported |
| 16 | "MPS does not support float64, so all computation is float32" | REPORT.md:14 | `grep float64` finds no torch float64 in `src/`. The only hit is a NumPy rank array on the CPU (`calibrate_ood.py:93`). `smoke_mps.py:126-132` tests float64, but its output is not saved | supported |
| 17 | "Only packages from the course environment were used" | REPORT.md:14 | Every third-party import (torch, torchvision, PIL, numpy, scipy, sklearn, cv2, open_clip, optuna, wandb, matplotlib, streamlit) is listed in the starter's `requirements-TAU-Compute-2026-27-with-tools.txt` | supported |
| 18 | "which is why the perceptual metrics … are implemented directly rather than taken from `scikit-image` or `torchmetrics`" | REPORT.md:14 | `grep -iE "^scikit-image\|^torchmetrics"` on the TAU environment file finds **both**. The stated reason is false | contradicted |
| **B** | **REPORT.md: Part 4, Application integration** | | | |
| 19 | "The UI is the file supplied with the assignment, unmodified" | REPORT.md:627 | Same check as #2 | supported |
| 20 | "All inference lives in `ArtEngine` … it never trains" | REPORT.md:627 | `engine.py` never updates model weights. NST optimises only the output pixels (`src/nst.py`). The CLIP gallery embeddings are recomputed when the curator loads (`curator.py:178`) | supported |
| 21 | Subject: "returns the species/breed hierarchy and per-class scores, or a rejection with a reason when the open-set score is below the calibrated threshold" | REPORT.md:631 | `engine.py:297-330`. "Per-class scores" means the **top 5** only (`engine.py:320`) | supported |
| 22 | Generate (manual): "one style transfer with the weights set in the sidebar; no search" | REPORT.md:632 | `app.py:266-274` calls `engine.stylize` (`engine.py:357-386`). There is no loop over candidates | supported |
| 23 | Generate (baseline): "one paint with the frozen baseline" | REPORT.md:633 | `engine.py:400-429`. Steps and size come from the sidebar (`app.py:264`), which defaults to the frozen 300 / 384 | supported |
| 24 | Generate (enhanced): "on any failure it returns the baseline image and sets `fallback_reason`" | REPORT.md:634 | The fallback at `engine.py:441` uses `self.enhancer`, and building it loads `style_classifier.pt` (`engine.py:176,184`). If that file is missing or is an LFS pointer, the fallback raises the same error and no image comes back | contradicted |
| 25 | Feature B: "ranks the gallery … the user picks one and the normal Generate path paints it" | REPORT.md:635 | `engine.py:458-478`. `app.py:356-382` (`_ranked_picker`) leads to the shared `_generation_block` | supported |
| 26 | Models tab: "names the checkpoints actually loaded and their measured scores" | REPORT.md:636 | `engine.py:215-261` reads `analyzer_final.pt`, `style_classifier.pt`, `curator.pt` and their saved metrics. Display bug: the threshold is labelled "MSP" (see the guide) | supported |
| 27 | "Models load lazily, so the first screen draws immediately and a tab only pays for the models it needs" | REPORT.md:638 | The networks are built lazily (`engine.py:135-200`). But `app.py:685` calls `model_card()` on the first draw, which `torch.load`s three checkpoints (~90 MB; `engine.py:220,238,251`). Generate in baseline mode also loads the style classifier (`engine.py:428`, then `enhancer`, then `scorer`) | contradicted |
| 28 | "loading VGG-19, CLIP and two ResNets at import time made startup unpleasant" | REPORT.md:638 | This describes an earlier version. git has one commit, so that version is not saved. (The "two ResNets" part is true: `style_classifier.py:207` is also resnet18) | no saved evidence |
| 29 | "The engine declares `style_policy['enhancement']['uses_search'] = True`" | REPORT.md:638 | `engine.py:119` | supported |
| 30 | "which is what makes the sidebar show a trials control and pass `trials=` through" | REPORT.md:638 | `app.py:410-416` and `app.py:276` | supported |
| 31 | "the UI hands `generate` the painting's *title* rather than its filename" | REPORT.md:638 | `app.py:264` `"style_name": style_item["title"]` | supported |
| 32 | "the engine maps titles back to gallery filenames" | REPORT.md:638 | `engine.py:445-452`. All 20 titles in the manifest are unique | supported |
| 33 | "falls back to the baseline when a painting is not one the style classifier knows" | REPORT.md:638 | `engine.py:432-436`. Test at `run_tests.py:830-842` | supported |
| 34 | Tests cover "the mathematics (Gram matrices, ranking metrics, the image metrics, the open-set statistics)" | REPORT.md:640 | `run_tests.py:85-300`: 12 tests in the `math` group | supported |
| 35 | Tests cover NST: "hooks fire, the backbone stays frozen, gradient reaches the pixels, losses fall, a zero style weight leaves the photo alone, repeat runs match" | REPORT.md:640 | `run_tests.py:303-400` | supported |
| 36 | Tests cover "splits disjoint, duplicate groups intact" | REPORT.md:640 | `run_tests.py:451-476` | supported |
| 37 | Tests cover "evaluation photos absent from every training source" | REPORT.md:640 | Only `run_tests.py:507-525` checks this, and only for the style classifier's negatives. It calls `_photo_sources(n_pets=20, n_places=20)`, a different 40-photo sample from the 600 + 600 used in training (`style_classifier.py:81,146`). It compares file paths, not contents, and it SKIPs when `eval/content20` or `data/` is missing | contradicted |
| 38 | Tests cover "the engine's API contract" | REPORT.md:640 | 10 tests in the `engine` group, `run_tests.py:716-880` | supported |
| 39 | Tests cover "the Streamlit app driven headlessly end to end" | REPORT.md:640 | 3 tests in the `app` group using `streamlit.testing.v1.AppTest`, `run_tests.py:884-950` | supported |
| 40 | "`tests/smoke_mps.py` separately checks every MPS-dependent operation" | REPORT.md:640 | 9 `@check` blocks, `smoke_mps.py:33-155` | supported |
| **C** | **README.md** | | | |
| 41 | "all of the work lives in `student/engine.py` … and `src/`" | README:4-6 | Also `tests/` and `run_all.sh`. The team also added `materials/content/dev_{church,vineyard,waterfall}.jpg`, which are not in the starter (`diff -rq` on `materials/`) | supported |
| 42 | Part 1 is trained in `train_analyzer`, `tune_analyzer`, `calibrate_ood` and runs in `analyze_subject` | README:10 | `train_analyzer.py:255` writes `analyzer_final.pt`. `calibrate_ood.py:268` writes `ood.json`. `engine.py:140,157` read them | supported |
| 43 | Part 2 is trained in `tune_style`, `style_classifier`, `tune_enhance` and runs in `stylize` and `generate` | README:11 | `tune_style.py:171` writes `style_policy.json`. `style_classifier.py:271` writes `style_classifier.pt`. `tune_enhance` writes only `enhance_tuning.json` (`:281,321`) | supported |
| 44 | Part 3 is trained in `run_feature_b` and runs in `match_style` | README:12 | `run_feature_b.py:204` writes `curator.pt`. `engine.py:188-200,458` | supported |
| 45 | Quick start: venv, then `pip install -r requirements.txt`, then `streamlit run student/app.py`, then localhost:8501 | README:16-20 | Valid commands, and 8501 is Streamlit's default port. Note: `requirements.txt` omits `scipy`, which `analysis_part1.py:102`, `run_eval20.py:96` and `preference_study.py:154` import. It only arrives as a scikit-learn dependency | supported |
| 46 | "The app needs the checkpoints in `student/checkpoints/` (not committed …)" | README:22 | `git ls-files student/checkpoints` lists all 10 files. The JSONs are committed in full, and the `.pt` files are Git LFS pointers (`.gitattributes`) | contradicted |
| 47 | "Without them each tab shows a clear message instead of crashing" | README:23-24 | When a file is missing, the card says "Not trained yet" (`engine.py:217`), and `_call` turns errors into messages (`app.py:152-163`). Risk not covered by the claim: if the `.pt` files are LFS pointers, the unguarded `model_card()` at `app.py:685` crashes the whole page | supported |
| 48 | "`checkpoints/` trained weights + frozen settings (git-ignored)" | README:32 | `.gitignore` has 6 lines and none of them covers checkpoints. The starter's `.gitignore` did ignore them, but the team replaced it | contradicted |
| 49 | "`metrics_style.py`: Part 2 metrics that sit OUTSIDE the search objective" | README:47 | `metrics_style.py:77` `ssim()` is used **inside** the objective (`enhance.py:218,246-247`: log p + 16·SSIM). `ssim_content` is also listed in `METRIC_BETTER` (`metrics_style.py:245`) | contradicted |
| 50 | "`preference_study.py`: blinded 2-rater preference study" | README:49 | `preference_study.py:49` `RATERS = ("rater1", "rater2")` | supported |
| 51 | "`build_figures.py`: every figure in the report, from the JSON results" | README:56 | It writes 15 of the 16 top-level figures. `optimizer_comparison.jpg` comes from `compare_optimizers.py:125`, `style_grid/` from `tune_style.py`, `candidate_sheets/` from `tune_enhance.py:106`, and `eval20/` from `run_eval20.py:172-274`. `per_class_delta` also reads `*_test_logits.pt` with torch (`build_figures.py:133`) | contradicted |
| 52 | "`build_report.py`: assembles `reports/REPORT.md` and `REPORT.html`" | README:57 | `build_report.py:1515-1516`. `REPORT.html` is not committed | supported |
| 53 | "`split_sheet.py`: cuts wide comparison sheets up for close inspection" | README:58 | `split_sheet.py:20-38`. It writes to `/tmp/sheet_pieces` | supported |
| 54 | "`eval/content20/`: the 20 personal evaluation photos (frozen)" | README:60 | Not in the repo | can't check here |
| 55 | "`content20_manifest.json`: their sizes and SHA-1 digests" | README:61 | 20 rows with keys `bytes`, `width`, `height`, `sha1` | supported |
| 56 | "`feature_b_queries.json`: 60 … queries with graded relevance" | README:62 | `queries` has 60 items with `rel` grades 2/1 | supported |
| 57 | "hand-written queries" | README:62 | Only the file's own `about` text says so | human claim, team must confirm |
| 58 | "`data/` datasets (git-ignored)" | README:65 | `.gitignore` has no `data/` rule. The folder is simply absent | contradicted |
| 59 | "Each step writes its results to `reports/` and its artefacts to `student/checkpoints/`" | README:70-71 | True for the training and eval scripts. Exceptions: `build_dev_content` writes to `data/`, and `split_sheet` writes to `/tmp` | supported |
| 60 | "Reproducing everything" (the command list) | README:74-103 | The list omits `analysis_part1`, `analysis_part3`, `build_figures` and `build_report` (`run_all.sh:47,100,105,107`), so it cannot rebuild the report. `run_all.sh`, in turn, omits `tune_style freeze` and `tune_enhance select` | contradicted |
| 61 | The flags and modes in that list exist | README:77-99 | Each argparse definition has them, for example `tune_enhance.py:307` (render/select) and `preference_study.py:273` (build/score) | supported |
| 62 | "`--style-weight 1e6 …` # chosen by eye" | README:88 | Records a person's visual choice | human claim, team must confirm |
| 63 | "`tune_enhance select` # uses `human_candidate_picks.json`" | README:92 | `tune_enhance.py:58,117`. Whose picks they are is a human claim (see part2.md) | supported |
| 64 | "`run_eval20` # the 20 photos, once" | README:94 | `FREEZE_before_eval_attempt1.json` records an earlier run. `eval20_results.json` `compute.pairs_reused_from_cache` = 20 and `this_process_wall_clock_minutes` = 0.12, so the saved file comes from a later re-run that reused cached results. The script ran more than once | contradicted |
| 65 | "`freeze_evidence --verify` # nothing changed meanwhile" | README:95 | Recomputed sha256 against `reports/FREEZE.json`: `src/metrics_style.py`, `src/run_eval20.py` and `student/checkpoints/ood.json` differ (all match `FREEZE_after_review_fixes.json`). `--verify` would exit 1 today | contradicted |
| 66 | "The 20 photos … are read by exactly one script, `src/run_eval20.py`" | README:111-112 | Also read by `calibrate_ood.py:256` (it scores them: `ood_calibration.json` key `personal_photos`), `preference_study.py:77` and `style_classifier.py:115` (to exclude them), and by tests | contradicted |
| 67 | "All visual tuning … and the choice of lambda happen on `data/dev_content/`" | README:112-113 | `data/` is not in the repo. Also, the code's weight is now `mu_ssim` (`enhance.py:85`), not "lambda" | can't check here |
| 68 | "(Places365 photographs, provenance in `data/dev_content/PROVENANCE.json`)" | README:114 | `data/` is not in the repo | can't check here |
| 69 | "A test … asserts that no evaluation photo appears among the style classifier's training negatives" | README:114-116 | Same problem as #37: the test samples 40 photos with other sizes, not the real 1200 negatives | contradicted |
| 70 | "… and that the development and evaluation sets share no files" | README:117 | `run_tests.py:528-546` (SHA-1 comparison; SKIPs without `data/`) | supported |
| 71 | "Part 1's test split (3669 images)" | README:118 | `pets_dataset_stats.json` `splits.test.n_images` = 3669 | supported |
| 72 | "is used once, for the final baseline-versus-fine-tuned comparison" | README:118-119 | The test split is scored in every saved run: baseline, flat and hierarchical (`train_analyzer.py:251`). It is also the held-out set for open-set rejection (`ood_calibration.json` `protocol.in_distribution_heldout`). None of these uses chooses anything, but it is not "once" | contradicted |
| 73 | "Optuna optimises validation accuracy only" | README:119 | `tune_analyzer.py:79` returns `best.val_breed_acc`. `optuna_analyzer.json` `objective` | supported |
| 74 | "calibrated on the validation split against one Places365 subset and reported on the test split against a disjoint subset plus Flowers102" | README:119-122 | `ood_calibration.json` `protocol` (subset A for calibration; subset B + Flowers102 for held-out). `ood.json` `calibrated_on` | supported |
| 75 | "Part 3's queries are split 20 development / 20 test / 20 final" | README:123 | Counting the `split` field gives dev 20, test 20, final 20 | supported |
| 76 | "Everything with trainable parameters is selected by 5-fold cross-validation inside the development split" | README:124-125 | `feature_b_results.json` `setup.selection_rule` | supported |
| 77 | "`feature_b_results.json` records a protocol error … and why the third split exists" | README:125-126 | `dev_cv.diagonal_head_in_sample_vs_cv.note` ("the first, flawed protocol"). `feature_b_queries.json` `splits.test` / `splits.final` | supported |
| 78 | "macOS, Apple Silicon (M3 Pro, 36 GB)" | README:130 | FREEZE `platform` = Darwin arm64. `eval20_results.json` `compute.device` | supported |
| 79 | "Python 3.11" | README:130 | FREEZE*.json `python` = "3.11.12". (The course environment is CPython 3.14.8) | supported |
| 80 | "PyTorch 2.15" | README:130 | No file records the torch version (FREEZE stores only python and platform). The course environment pins `torch==2.14.1` | no saved evidence |
| 81 | "with the MPS backend; no CUDA" | README:130-131 | As #14 and #15 | supported |
| 82 | "MPS has no float64, so everything is float32" | README:131 | As #16 | supported |
| 83 | `smoke_mps.py` checks "VGG-19 forward hooks, Gram matrices with gradients reaching the input pixels, LBFGS and Adam on pixels, CLIP encoding" and timings | README:132-134 | `smoke_mps.py:49,72,91,110,135,155`. Note: it loads `ViT-B-32`, not the project's `ViT-B-32-quickgelu` | supported |
| 84 | "Only packages from the course environment are used; no extra libraries were added" | README:136-137 | As #17 | supported |
| 85 | "which is why … SSIM, Canny edge IoU, colour earth-mover distance are implemented directly rather than taken from `scikit-image` or `torchmetrics`" | README:137-139 | As #18: both packages **are** in the course environment. (Canny itself comes from cv2, `metrics_style.py:103`) | contradicted |
| **D** | **EXPLAINER.md: general sections** | | | |
| 86 | "method signatures are already fixed by a UI you are not allowed to change" | EXPLAINER:25-26 | The signatures do match the starter. But the starter allows editing the UI: `app.py:3` says "you normally do not need to edit it", and the starter `engine.py` says "or extend _show_subject in app.py" | contradicted |
| 87 | "a Havanese — a dog — 79% confident" | EXPLAINER:35 | An illustration. No saved app output shows it | no saved evidence |
| 88 | "Nothing in `src/` is imported by the running app" | EXPLAINER:85 | `engine.py:32-33` imports `src.device` at load. It later imports `src.enhance` (:103), `src.models` (:138), `src.nst` (:166), `src.style_classifier` (:174), `src.curator` (:190) and `src.data_pets` (:274) | contradicted |
| 89 | "The app reads those artefacts and runs them. That is the entire interface between the two halves." | EXPLAINER:86-87 | The app also runs library code from `src/` (see #88), so editing `src/nst.py` changes what the app paints | contradicted |
| 90 | "if the procedure lives in files, you can hash the files" | EXPLAINER:89-90 | FREEZE*.json sha256 records. Today's files match `FREEZE_after_review_fixes.json` (recomputed, 14/14) | supported |
| 91 | The diagram: the app calls `analyze_subject / stylize / generate / match_style / model_card / describe_device` | EXPLAINER:100-101 | True, but incomplete: `app.py` also reads `style_policy`, `styles`, `style_by_file`, `materials`, `gallery_dir` and calls the placeholder features | supported |
| 92 | "Library — imported by others, no side effects" includes `data_pets.py` and `style_classifier.py` | EXPLAINER:129 | `style_classifier.py` has a training `main` that overwrites `style_classifier.pt` (`:271`; README:89 runs it). `data_pets.py` `main` writes the splits and stats (`:173,283`) | contradicted |
| 93 | "Reporting — … reads the JSON the experiments wrote" | EXPLAINER:131 | `analysis_part1.py:144,240` and `build_figures.py:133` read `.pt` files. `freeze_evidence` hashes code and checkpoints. `split_sheet` reads JPEGs | contradicted |
| 94 | "no number in the report is typed by hand. `build_report.py` reads `reports/*.json` and formats it" | EXPLAINER:133-134 | `build_report.py` has numbers written into its prose, for example `:545` "14 Places365 validation photographs", `:666` "100 of the 300 steps", `:738-739` "4 of 6 development pairs", "μ was set to 16 … 8–24", `:139-140` "about 80 training images each". Its own docstring (`:9`) makes the same false claim | contradicted |
| 95 | "If an experiment is re-run, the report changes automatically" | EXPLAINER:134-135 | Not for the numbers in #94. Also, two passages need files not in the repo: "34 runs in total" needs `wandb/` (`build_report.py:202-208`), and the §2.7 first-attempt paragraph needs `reports/preference_study_attempt1/` (`:888-920`). Regenerated from this repo, the report differs from `REPORT.md` in 16 diff lines: the date plus both passages dropped | contradicted |
| 96 | "Each model is behind a `@property` that loads on first use" | EXPLAINER:269 | `engine.py:124-200` | supported |
| 97 | "Open the Subject tab and only the classifier loads. Never press Generate and VGG-19 is never read from disk." | EXPLAINER:280-281 | The VGG-19 part is true (`engine.py:163-169`). But at startup `model_card()` also loads `style_classifier.pt` and `curator.pt` (`engine.py:238,251`) | contradicted |
| 98 | "`app.py` draws its number inputs from `engine.style_policy`, so the UI's defaults *are* our frozen baseline" | EXPLAINER:283-284 | `app.py:395-425`. `style_policy.json` baseline: steps 300, size 384, content 1, style 1e6 | supported |
| 99 | "`uses_search = True` … show a 'Search trials' slider and pass `trials=`" | EXPLAINER:285-286 | `app.py:410-416,276` | supported |
| 100 | `NotImplementedError` gives a polite message, `ValueError` gives "check the input", anything else gives a traceback | EXPLAINER:289-291 | `app.py:152-163` | supported |
| 101 | "on any failure returns the **baseline image** … The user always gets a picture." | EXPLAINER:291-293 | As #24: no picture if the style classifier cannot load | contradicted |
| 102 | "A test asserts this by passing in a painting the classifier has never seen" | EXPLAINER:293 | `run_tests.py:830-842` | supported |
| 103 | "`tests/run_tests.py` — 49 tests … six groups" | EXPLAINER:297 | `grep -c '^@test('` gives 49. Groups: math 12, nst 10, data 7, model 7, engine 10, app 3 | supported |
| 104 | "no pytest (not in the course environment)" | EXPLAINER:297 | The TAU environment file lists `pytest` (line 245), `pytest-xdist` and `pytest-cov`. Same false claim in `run_tests.py:3` | contradicted |
| 105 | The math group checks "that the engine's open-set score equals the calibration script's for all five variants" | EXPLAINER:301 | `run_tests.py:260`. `engine.py:340-353` handles 5 score names | supported |
| 106 | The data group checks "that none of your 20 photos can reach any training path" | EXPLAINER:303 | As #37 | contradicted |
| 107 | The model group checks "the candidate set being the documented nine, and the search returning the candidate with the best objective" | EXPLAINER:304 | `run_tests.py:622,649` | supported |
| 108 | The engine group checks "every key `app.py` reads, the rejection shape, the fallback path" | EXPLAINER:305 | `run_tests.py:716-880` | supported |
| 109 | The app group: "starts, renders every tab, and the Subject and Curator flows run end to end" | EXPLAINER:306 | `run_tests.py:884-950` | supported |
| 110 | "`smoke_mps.py` … checks the nine Apple-GPU operations … and prints measured timings" | EXPLAINER:308-309 | 9 `@check` blocks, `smoke_mps.py:16-27` timing | supported |
| 111 | `analyzer_baseline.pt` is "not used by the app" | EXPLAINER:319 | `engine.py` loads only `analyzer_final.pt` | supported |
| 112 | `analyzer_finetune.pt` is "the one the graded comparison uses" | EXPLAINER:320 | `analysis_part1.py:141` default `finetuned="analyzer_finetune"` | supported |
| 113 | `analyzer_final.pt` "is the one the app loads … at a cost of 0.57 points of breed accuracy" | EXPLAINER:321 | `engine.py:140`. Test `breed_acc`: finetune 0.9049 vs final 0.8992, a difference of 0.572 points | supported |
| 114 | `*_test_logits.pt` are written by `train_analyzer.py` for McNemar | EXPLAINER:322 | `train_analyzer.py:266`. `analysis_part1.py:144` | supported |
| 115 | `ood.json` holds "which score, and the threshold", written by `calibrate_ood.py` | EXPLAINER:323 | `ood.json` `score_name` = maxlogit_breed, `threshold` = 2.982. `calibrate_ood.py:268` | supported |
| 116 | `style_classifier.pt` is the "21-way painting/photograph patch classifier" | EXPLAINER:324 | `style_classifier.json` `task`, 21 `classes`. `style_classifier.py:271` | supported |
| 117 | `style_policy.json`: "300 Adam steps, 384 px, style weight 1e6, conv4_2 … 9 candidates, μ=16", written by `tune_style.py freeze` | EXPLAINER:325 | `style_policy.json`. `tune_style.py:171` (`policy.save()`) | supported |
| 118 | `curator.pt` is "CLIP gallery embeddings plus the chosen retrieval configuration" | EXPLAINER:326 | `run_feature_b.py:204-217` saves `head`, `fusion`, `config`, `files`, metrics, and **no embeddings**. The LFS size is 5285 bytes, but 20 × 512 float32 embeddings alone take ~41 KB. The engine recomputes the embeddings with CLIP (`curator.py:178`) | contradicted |
| 119 | `REPORT.pdf`: "44 pages, generated from `REPORT.html`" | EXPLAINER:334 | 44 `/Type /Page` objects. Producer `Skia/PDF` (Chrome print), dated 2026-12-09 | supported |
| 120 | `REPORT.html`: "all 36 figures embedded as base64" | EXPLAINER:335 | `REPORT.md` has 36 image links. `build_report.py:1425-1429` embeds them. (The HTML file itself is not committed) | supported |
| 121 | "`FREEZE*.json` — Four timestamped SHA-256 records" | EXPLAINER:361 | There are 5 files, and `FREEZE.json` is identical to `FREEZE_before_eval.json`, so 4 distinct records | supported |
| 122 | Attempt 1 "painted all 20 photos, then crashed in its own summary code" | EXPLAINER:369 | The record exists (21:45Z). No log or file shows the crash | no saved evidence |
| 123 | "`FREEZE_before_eval.json` … Only `run_eval20.py` differs from the record above" | EXPLAINER:370 | Recomputed: only `src/run_eval20.py` differs | supported |
| 124 | "`FREEZE_after_analysis.json` — After the summary was fixed" | EXPLAINER:371 | It differs in `metrics_style.py` and `run_eval20.py`. (Its `purpose` field still says "recorded before that evaluation was run") | supported |
| 125 | "`FREEZE_after_review_fixes.json` … Three files differ — all reporting or Part-1 — and every artefact Part 2 depends on is byte-identical" | EXPLAINER:372 | The three are `metrics_style.py`, `run_eval20.py` and `ood.json`. `metrics_style.py` holds `ssim()`, which the enhancement objective imports (`enhance.py:218`), so a Part 2 dependency changed. The old versions are not in the repo, so what changed cannot be seen | contradicted |
| 126 | "`--verify` re-checks the current state against `FREEZE.json`" | EXPLAINER:374 | `freeze_evidence.py:24,90-110`. It would report 3 changed files today (#65) | supported |
| 127 | `preference_study/` holds "sheets, blank ballots, instructions, hidden key. Not yet run." | EXPLAINER:362 | Not in the repo | can't check here |
| 128 | `preference_study_attempt1/` is "kept as evidence" | EXPLAINER:363 | Not in the repo | can't check here |
| 129 | `eval20_pairs/*.json`: "One file per photograph … 83 minutes of painting" | EXPLAINER:360 | 20 files. `run_eval20.py:145,192`. `eval20_results.json` `compute.total_compute_minutes` = 83.16 | supported |
| 130 | Figures: "16 top-level plus three folders" | EXPLAINER:383 | `ls reports/figures`: 16 files plus `candidate_sheets/`, `eval20/`, `style_grid/` | supported |
| 131 | "All generated by `build_figures.py` from the JSON. None drawn by hand." | EXPLAINER:385 | As #51 | contradicted |
| 132 | `content20/`: "Read by exactly one script, `run_eval20.py`" | EXPLAINER:391 | As #66 | contradicted |
| 133 | `content20/`: "Git-ignored, because they are personal" | EXPLAINER:391 | `.gitignore` has no `eval/` rule. The photos are simply not committed | contradicted |
| 134 | `content20_manifest.json` has "sizes, dimensions and SHA-1 digests" | EXPLAINER:392 | Keys `bytes`, `width`, `height`, `sha1` | supported |
| 135 | `feature_b_queries.json`: "60 queries … split dev / test / final, plus a note recording why the third split exists" | EXPLAINER:393 | `queries` (60), `splits`, `about` | supported |
| 136 | §4.6: the engine "paints nine candidates" | EXPLAINER:527 | The trials slider defaults to 9 (`engine.py:120`). The user can lower it | supported |
| 137 | §4.6: "Tick 'also run the baseline' and it does the whole thing twice" | EXPLAINER:528 | It runs the enhanced search (9 paints) and then one baseline paint (`app.py:278-288`), not the search twice | contradicted |
| 138 | Quick reference: every named function exists where it says | EXPLAINER:536-546 | `data_pets.py:114`, `nst.py:88`, `nst.py:73`, `enhance.py:202`, `metrics_style.py:243`, `calibrate_ood.py:104`, `curator.py:304` | supported |
| 139 | Quick reference: "Which metrics are 'outside the objective'? → `METRIC_BETTER`" | EXPLAINER:543 | As #49: `ssim_content` is in `METRIC_BETTER` and in the objective | contradicted |
| 140 | Quick reference: "How do I re-run everything? `./run_all.sh`" | EXPLAINER:546 | The script exists. Warning: it retrains and overwrites every frozen file (see the guide) | supported |

**Not claimed anywhere, but worth knowing:** no saved test output exists. Nothing in the repo shows that `run_tests.py` or `smoke_mps.py` ever passed.

## Totals

| Status | Count |
|---|---|
| supported | 92 |
| contradicted | 34 |
| no saved evidence | 4 |
| human claim, team must confirm | 3 |
| can't check here | 7 |
| **total** | **140** |

## Most important (worst first)

**Contradicted:**

1. **The held-out photo test does not test what it says** (#37, #69, #106). It checks a different 40-photo sample, by file path, for the style classifier only. So "evaluation photos absent from every training source" has no test behind it.
2. **The 20 final photos are read by more than one script** (#66, #132). `calibrate_ood.py` scores them and saves the scores in `ood_calibration.json`. `preference_study.py` and `style_classifier.py` also open that folder.
3. **The freeze record does not show "nothing changed"** (#65, #125). `metrics_style.py`, which holds the SSIM used inside the enhancement objective, changed after `FREEZE.json`. So did `run_eval20.py` and `ood.json`. `--verify` fails today.
4. **The report is not fully generated from the repo's JSON** (#94, #95). Several numbers are written into `build_report.py`'s prose. Rebuilding from this repo silently drops the "34 runs" W&B count and the §2.7 first-attempt paragraph, because they need `wandb/` and `reports/preference_study_attempt1/`.
5. **The stated reason for hand-written metrics is false** (#18, #85). `scikit-image` and `torchmetrics` are both in the course environment. So is `pytest` (#104).
6. **"Not committed / git-ignored" is false** (#46, #48, #58, #133). The checkpoints are committed: the JSONs in full and the `.pt` files as Git LFS pointers. The `.gitignore` ignores none of the folders named.
7. **EXPLAINER says `src/` is not imported by the app** (#88, #89). `engine.py` imports seven `src` modules. Also, `style_classifier.py` and `data_pets.py` are not side-effect-free "library" files (#92), and the "reporting" files read more than JSON (#93).
8. **`curator.pt` does not contain the gallery embeddings** (#118). They are recomputed from the images at every app start.
9. **SSIM is called a metric "outside the objective", but it is inside it** (#49, #139).
10. **README's "Reproducing everything" cannot rebuild the report** (#60). The analysis, figure and report steps are missing.
11. **`run_eval20` did not run "once"** (#64). There is an earlier attempt, and the saved results come from a re-run that reused cached results.
12. **`build_figures.py` does not make "every figure"** (#51, #131). Four groups of figures come from experiment scripts.
13. **The enhanced fallback does not cover a broken style classifier** (#24, #101).
14. **Lazy loading is only partly lazy** (#27, #97). The first page load reads three checkpoints, and baseline mode loads the classifier.
15. **The test split is used more than "once"** (#72). It is never used for a choice, but it is scored in several runs.
16. **The UI is not "not allowed to change"** (#86). The starter allows edits.
17. **"Also run the baseline" does not redo the whole search** (#137).

**No saved evidence:**

18. **"PyTorch 2.15"** (#80). Not recorded anywhere, and it differs from the course environment's 2.14.1.
19. **The attempt-1 crash story** (#122).
20. **"Startup was unpleasant" in an earlier version** (#28).
21. **The "Havanese, 79%" app example** (#87).
