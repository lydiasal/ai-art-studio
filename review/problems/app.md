# Problems: the app, the whole report and submission readiness

**Stage 2 ("Check"), app and submission reviewer, 15 December 2026.** Branch `review`, draft tag `draft` (`648b92c`).

**Blinding:** nothing here says how the baseline and enhanced outputs compared on the 20 final photos. Timing problems are taken from the code and from the development timing in §2.2. They do not come from the 20-photo results.

**What was run:** only the read-only scripts in `review/checks/app_*.py` (python3 3.13, stdlib only, no torch, no network). Each script takes the repo root, plus the starter root or the weights folder where it needs one. Rerun them with:

```
python3 review/checks/app_contract.py . ../ai-art-studio-2027-students
python3 review/checks/app_display.py .
python3 review/checks/app_lfs_tests.py .
python3 review/checks/app_secrets_paths.py .
python3 review/checks/app_zip_manifest.py .
python3 review/checks/app_report_rebuild.py .
python3 review/checks/app_report_outline.py .
python3 review/checks/app_requirements.py . ../ai-art-studio-2027-students
python3 review/checks/app_ckpt_keys.py . ../inputs/weights
```

**Inputs:** the real weights are now in `project/inputs/weights/`, and all 8 match their LFS pointer hashes (`app_ckpt_keys.py`, part 1). `app_ckpt_keys.py` reads their metadata with a restricted unpickler that runs no pickled code. It never loads a network. Torch, the course packages, `data/`, `eval/content20/`, `wandb/` and the preference-study folders are still missing, so anything that runs a model is **not checked**.

**What passed** (and so is not a problem):
- `student/app.py` is byte-identical to the starter.
- Every engine method keeps the starter's signature and returns every key the starter's docstrings ask for (`app_contract.py`).
- With the real weights, every key the engine reads is present, and the Models tab text builds without error (`app_ckpt_keys.py`, parts 2–3).
- The scan found no secrets, emails, personal names or absolute user paths outside `review/` (`app_secrets_paths.py`).
- All 36 figure links in `REPORT.md` resolve, and the appendix has 20 image blocks.

---

## Must fix

### PA-01: The report has no cover: no names, IDs, Moodle group or university
- **Severity:** must fix
- **Fix type:** team only
- **Location:** `src/build_report.py:85-86` (`part0`); `reports/REPORT.md:1-3`
- **Evidence:** `app_report_outline.py`, "cover" block. Not found: Tel Aviv University, student names, 9-digit IDs, Moodle group. Found: the course name in the title and the date line ("Report generated 2026-12-09").
- **Why it matters:** Graders cannot tell whose report this is. Plan Stage 4 makes the cover the first checklist item. A missing cover also looks careless.
- **Exact fix:** In `part0` in `src/build_report.py`, after the `#` title, add:
  `Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project`
  `Team (Moodle group 005): <name> (<ID>), <name> (<ID>), <name> (<ID>)`
  `Submitted <date>`
  Change "Report generated" to "Built from the code on". The team supplies the names and IDs. If the GitHub repo is public, keep the IDs out of git: have `part0` read them from an untracked `cover.json`.
- **Status:** checked
- **Stage 1 claim IDs:** none

### PA-02: Graders have no way to get the trained models, and the README says the wrong thing about them
- **Severity:** must fix
- **Fix type:** team only
- **Location:**
  - `README.md:22-24` ("not committed — see *Reproducing everything*")
  - `README.md:32` ("git-ignored")
  - `reports/REPORT.md` (no link)
  - `student/checkpoints/*.pt`
- **Evidence:**
  - No URL other than the Oxford-IIIT Pet page appears anywhere in the report (`app_report_outline.py`, "links": drive link MISSING).
  - No drive link appears in the README either.
  - `app_lfs_tests.py`, part 1: all 8 `.pt` files are 129–133-byte Git LFS pointers, about 181 MB of real weights in total.
  - `.gitignore` has 6 lines and none of them covers checkpoints (`app_zip_manifest.py`, part 5).
  - The starter's rule: "share them separately, for example through a drive link in the report" (`ai-art-studio-2027-students/student/checkpoints/README.md`).
- **Why it matters:** Without the weights, the app cannot show any trained model. The starter's checklist requires the app to run "from a fresh clone plus your checkpoints". Today the README sends the reader to *Reproducing everything*, which means retraining on data that is not in the zip.
- **Exact fix:**
  1. Upload the 8 files from `project/inputs/weights/` to a shared drive folder. Open the link from a logged-out browser.
  2. Add to `README.md`, replacing lines 22-24:
     > "The trained weights are not in this zip. Download the 8 `.pt` files from <drive link> into `student/checkpoints/`. Their SHA-256 values are listed in `student/checkpoints/SHA256SUMS`. The settings files the app also needs (`style_policy.json`, `ood.json`) are already in `student/checkpoints/`."
  3. Change line 32 to "trained weights (download, see above) + frozen settings (`.json`, included)".
  4. Add the same link to the report, in a new "Code and models" line in `part0` of `build_report.py`.
  5. The team decides whether to keep the weights in git LFS.
- **Status:** checked
- **Stage 1 claim IDs:** app#46, app#48

### PA-03: Nobody has defined what goes in the code zip; a zip of the tracked files would be wrong
- **Severity:** must fix
- **Fix type:** mechanical (the in/out list for `CODE_GUIDE.md`, `CHANGES.md` and the split record needs a team decision)
- **Location:** the repo as a whole; `requirements.txt:4`
- **Evidence:** `app_zip_manifest.py`:
  - 252 tracked files, 49.9 MB.
  - Tracked but must stay out: 11 `review/` files (including `claims/part2-eval20-SEALED.md`) and 8 LFS pointer `.pt` files. Note that `git archive` packs the pointers, not the weights.
  - Also tracked, needing a decision: `EXPLAINER.md` (see PA-14), `CODE_GUIDE.md`, `.gitattributes`.
  - `requirements.txt:4` says the course environment file is "in this folder". It is ABSENT.
  - `data/pets_splits.json`, the only record of which image is in which Part 1 split, is ABSENT.
  - `reports/figures` is 38.8 MB (122 files), including the `eval20/` sheets that show the 20 personal photos.
- **Why it matters:**
  - Shipping `review/` hands graders our own list of the draft's weak points and the sealed results.
  - Shipping the pointers crashes the app on its first page (PA-09).
  - The plan's Stage 4 checklist requires a written list, and "`requirements.txt` doesn't point to a file that isn't in the zip".
- **Exact fix:**
  1. Write the list into the plan's Stage 4 checklist.
     - **In:** `src/`, `tests/`, `student/app.py`, `student/engine.py`, `student/checkpoints/*.json`, `materials/`, `eval/*.json`, `reports/*.json`, `reports/eval20_pairs/`, `reports/figures/`, `README.md`, `requirements.txt`, `run_all.sh`, `notebooks/README.md`.
     - **Team decides:** `CODE_GUIDE.md`, `CHANGES.md`, and a copy of `data/pets_splits.json` (for example as `reports/pets_splits.json`).
     - **Out:** `review/`, `*.pt`, `EXPLAINER.md`, `.gitattributes`, `data/`, `eval/content20/`.
  2. Build the zip from the `submission` tag:
     `git archive --format=zip -o code.zip submission -- . ':(exclude)review' ':(exclude)student/checkpoints/*.pt' ':(exclude)EXPLAINER.md' ':(exclude).gitattributes'`
  3. In `requirements.txt` line 4, change "in this folder" to "in the course starter repository (`requirements-TAU-Compute-2026-27-with-tools.txt`)". Or copy that file into the repo.
  4. The `eval20` figures show the personal photos, so confirm consent first (`review/human-claims.md` H9).
- **Status:** checked (contents). Not checked: whether 49.9 MB fits Moodle's limit (needs: the Moodle submission box's file-size and file-type limits).
- **Stage 1 claim IDs:** app#54

### PA-04: The report never says what was reused and what was built, as the assignment requires
- **Severity:** must fix
- **Fix type:** mechanical (draft); the team adds the sentence on AI use
- **Location:** `src/build_report.py` `part0` (after the "What was built" list, about line 104)
- **Evidence:**
  - `app_report_outline.py`, "statement of what was reused and what was built": no reuse statement and no built statement found.
  - The pretrained models are only mentioned in passing (ResNet-18 at REPORT.md:45, CLIP at :517).
  - The assignment: "Clearly identify what you reused and what you implemented and evaluated for each task".
- **Why it matters:** This is a stated requirement for every part. It is also the first defense question about ownership.
- **Exact fix:** In `part0`, add a subsection "What we reused and what we built" with this table:

  | Part | Reused | Built and evaluated by us |
  |---|---|---|
  | 1 | Oxford-IIIT Pet and its official test split; ResNet-18 ImageNet weights (torchvision); Optuna; W&B | splits with duplicate grouping, the frozen baseline, fine-tuning and its Optuna search, the species head, the open-set score and its threshold (Places365 and Flowers102 as non-pet sets) |
  | 2 | Gatys et al.'s method; VGG-19 ImageNet weights; the 20 course paintings (Art Institute of Chicago, CC0); ResNet-18 ImageNet weights and Oxford-IIIT Pet / Places365 photos for the style classifier | the hook-based NST, baseline tuning, the 21-way style classifier, the candidate search and its objective, the evaluation |
  | 3 | CLIP ViT-B-32-quickgelu with OpenAI weights (open_clip, not fine-tuned); the same 20 paintings | the 60 queries and grades, prompt ensembling, the tag blend, the evaluation |
  | App | the course's `app.py` (unmodified) and the `ArtEngine` method contracts | `student/engine.py` |

  Add one sentence on AI use, which the team writes (see `review/ai-rules.md`).
- **Status:** checked
- **Stage 1 claim IDs:** none

### PA-05: In my area, the claims that "a person chose" something are unconfirmed, and one is known to be false
- **Severity:** must fix
- **Fix type:** team only
- **Location:**
  - `reports/REPORT.md:11` ("a baseline chosen by visual inspection")
  - `README.md:62` ("hand-written queries")
  - `README.md:88` ("# chosen by eye")
  - `README.md:92` ("uses human_candidate_picks.json")
- **Evidence:**
  - `student/checkpoints/style_policy.json` `notes.baseline_selection` is only text.
  - `reports/human_candidate_picks.json` itself says the picks "were made by the agent that implemented the project" (`review/human-claims.md` H2).
  - The full list is in `review/human-claims.md` (H1, H2, H6).
- **Why it matters:** "Who chose this?" is a near-certain defense question, and a wrong answer there hurts more than any number. The draft was made mostly by AI.
- **Exact fix:** The team fills in `review/human-claims.md` H1, H2 and H6. For each claim an agent made, change the text in its source:
  - **Report intro:** `build_report.py` `part0`.
  - **README line 92:** for example "`# uses reports/human_candidate_picks.json (picks made by the implementing agent, see the file)`".
  - **README lines 62 and 88:** follow H6 and H1.

  May approves the wording.
- **Status:** not checked (needs: the team's answers to `review/human-claims.md`)
- **Stage 1 claim IDs:** app#8, app#57, app#62, app#63

### PA-06: Nothing shows that the app or the tests have ever run with the real models
- **Severity:** must fix
- **Fix type:** team only
- **Location:** the whole app; `tests/run_tests.py`
- **Evidence:**
  - `app_lfs_tests.py`: "No saved test output exists in the repo: True".
  - The repo has no screenshots.
  - The starter's CHECKLIST: "From a fresh clone plus your checkpoints, `python -m streamlit run student/app.py` starts and the Subject tab, the Generate tab, and your Feature panel all work".
- **Why it matters:** The demo is part of the defense, and the app is the integration grade for Parts 1–3. Every display bug below was found by reading code, not by looking at the screen.
- **Exact fix:**
  1. On the inputs machine, install the course packages into a separate venv.
  2. Copy `project/inputs/weights/*.pt` into `student/checkpoints/`. Do not commit them.
  3. Run `python tests/run_tests.py > review/checks/out/run_tests_<date>.txt`.
  4. Do the plan's person check of every tab (a pet photo, a non-pet photo, Generate in both modes, Feature B, Models), with screenshots in `review/app-screens/`.
  5. Redo the check after the engine fixes (PA-09 to PA-13).
- **Status:** not checked (needs: torch and the course packages, internet for the VGG-19, ResNet-18 and CLIP downloads, and a person at the screen. The weights are already in `project/inputs/weights/`)
- **Stage 1 claim IDs:** none (Stage 1's "not claimed anywhere" note)

### PA-07: The report says the tests check that the 20 photos are absent from every training source; they don't
- **Severity:** must fix
- **Fix type:** limitation (wording only)
- **Location:**
  - `src/build_report.py:1336-1340` (REPORT.md:640)
  - `README.md:114-117`
  - `EXPLAINER.md:303`
- **Evidence:**
  - `tests/run_tests.py:507-525` calls `_photo_sources(n_pets=20, n_places=20)`. That is a 40-photo sample, not the 600 + 600 training negatives (`style_classifier.py:81,146`).
  - It compares file paths, not file contents.
  - It covers only the style classifier.
  - It SKIPs here (`app_lfs_tests.py`, line 516: no evaluation photos).
- **Why it matters:** Part 2 requires that the 20 photos "were never used for classifier training, tuning, or method development". The report presents this test as proof of that.
- **Exact fix:** In `build_report.py` part4, replace "evaluation photos absent from every training source" with:
  > "the development photos and the 20 evaluation photos share no file (SHA-1); a second test compares file paths for a 40-photo sample of the style classifier's photo sources, so it is a partial check, not proof that the 20 photos are absent from every training source"

  In `README.md:114-117`, replace "A test … asserts that no evaluation photo appears among the style classifier's training negatives" with the same sentence. Optionally (mechanical, a second PR), make the test hash all 1,200 real negatives.
- **Status:** checked
- **Stage 1 claim IDs:** app#37, app#69, app#106

### PA-08: README "How the held-out data is protected" is wrong on five points
- **Severity:** must fix
- **Fix type:** limitation (wording only)
- **Location:** `README.md:111-122`; report intro `REPORT.md:11` ("on a separate development set")
- **Evidence:**
  - **"Read by exactly one script" (README:111-112) is false.** `calibrate_ood.py:47,292` scores the photos (`ood_calibration.json` key `personal_photos`). `preference_study.py:76-77` and `style_classifier.py:115` also open the folder.
  - **"Once" (README:94) is false.** `FREEZE_before_eval_attempt1.json` exists, and `eval20_results.json` has `compute.pairs_reused_from_cache` = 20.
  - **`--verify` (README:95) would fail today.** It differs in 3 files (claims app#65; `review/checks/part2_freeze_diff.py`).
  - **"lambda" is now `mu_ssim`.** See `enhance.py:85`.
  - **"used once" for the test split (README:118) is false.** It is scored in every saved run (`train_analyzer.py:251`) and in the open-set evaluation.
  - **`data/dev_content/PROVENANCE.json` (README:114) is not in the repo.**
- **Why it matters:** This section is the team's evidence of data discipline. Each false sentence is an easy follow-up in the defense ("you wrote exactly one script; what does `calibrate_ood` do with them?").
- **Exact fix:** Replace README lines 111-122 with:
  > "* The 20 photos live in `eval/content20/` (not in the zip). `src/run_eval20.py` paints and scores them. Three other scripts also open the folder: `src/calibrate_ood.py` runs the analyzer on them and saves the scores in `reports/ood_calibration.json` (key `personal_photos`); `src/style_classifier.py` reads it to exclude them from training; `src/preference_study.py` uses them to build the rating sheets. The evaluation ran more than once: `reports/FREEZE_before_eval_attempt1.json` records the first attempt, and the saved results come from a later run that reused the cached paintings. The style-transfer baseline and the enhancement weight μ (`mu_ssim`) were set on the development photos in `data/dev_content/` (not in the zip). `python -m src.freeze_evidence --verify` currently reports three files changed since `FREEZE.json` (`src/metrics_style.py`, `src/run_eval20.py`, `student/checkpoints/ood.json`); all three match the later record `FREEZE_after_review_fixes.json`.
  > * Part 1's test split (3669 images) is scored for every saved model (baseline, flat and hierarchical) and is the held-out set for open-set rejection. No choice was made on it. Optuna optimises validation accuracy only."

  If the Part 1 or Part 2 reviewer turns the `calibrate_ood` use into a leakage problem, their fix wins and this text follows it.
- **Status:** checked
- **Stage 1 claim IDs:** app#9, app#64, app#65, app#66, app#67, app#68, app#72, app#132

---

## Should fix

### PA-09: Without the real weights (LFS pointers), the app crashes on its first page; "models load lazily" is only partly true
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:**
  - `student/engine.py:215-261` (`_build_model_card`), `:82-89` (`_ckpt`)
  - `student/app.py:685`
  - Report text in `src/build_report.py:1327-1329` (REPORT.md:638)
- **Evidence:**
  - `app_lfs_tests.py`, part 2: `model_card` calls `torch.load` at `engine.py:220,238,251`, guarded only by `.is_file()`, and a pointer passes that check.
  - `app.py:685` calls `engine.model_card()` outside `_call()`, so an unreadable file stops the whole page.
  - That startup read covers `analyzer_final.pt` and `style_classifier.pt` (about 45 MB each) plus `curator.pt`.
  - May's Mac has no git LFS, so any clone there holds pointers.
- **Why it matters:**
  - A teammate or grader whose copy contains pointers sees a traceback, not the README's promised "clear message".
  - REPORT.md:638 claims "the first screen draws immediately".
  - The sentence "loading VGG-19, CLIP and two ResNets at import time made startup unpleasant" describes an earlier version that git never saved.
- **Exact fix:**
  1. In `engine.py`, add a helper and use it for all five `torch.load` calls:
     `def _torch_load(path): if path.read_bytes()[:40].startswith(b"version https://git-lfs"): raise RuntimeError(f"{path.name} is a Git LFS pointer, not the weights; download them (README) or run git lfs pull"); return torch.load(path, map_location="cpu", weights_only=False)`
  2. In `_build_model_card`, wrap each load in `try/except RuntimeError` and put the message in that card line instead of raising.
  3. In `build_report.py:1327-1329`, replace the first sentence with:
     > "The networks are built lazily: the analyzer on the first Subject click, VGG-19 and the style classifier on the first Generate, CLIP on the first curator search. The Models-tab text is built once at start-up from the metadata stored in three checkpoints, so the first page load does read those files."
- **Status:** checked by reading the code and the pointer files. The crash itself is not checked (needs: torch)
- **Stage 1 claim IDs:** app#27, app#28, app#47, app#97

### PA-10: "The screen always gets a picture" is false: baseline mode and the fallback both need the style classifier
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `student/engine.py:427-429,440-443`; `src/build_report.py:1318-1320` (REPORT.md:634); `EXPLAINER.md:291-293`
- **Evidence:**
  - `mode="baseline"` and the `except` fallback both call `self.enhancer.baseline_paint`.
  - `self.enhancer` builds `self.scorer`, which loads `style_classifier.pt` (`engine.py:176,184`), although painting the baseline never uses the classifier (`enhance.py:193-200`).
  - `app_lfs_tests.py`, part 3: `generate_falls_back_instead_of_crashing_on_an_unknown_painting` FAILs both with pointers and with the `.pt` files removed.
- **Why it matters:**
  - A wrong statement in Part 4.
  - The baseline, which has no classifier in the method, cannot run without one.
  - It is a defense question: "what if the search fails?"
- **Exact fix:**
  1. In `engine.py`, replace both `self.enhancer.baseline_paint(content_image, style_image, cfg, progress=progress)` calls with `self._baseline(content_image, style_image, cfg, progress)`, where
     `def _baseline(self, c, s, cfg, progress): out = self.transfer.paint(c, s, cfg, progress=progress); out["candidate"] = "baseline"; return out`.
     This paints the same image as `Enhancer.baseline_paint`, minus the classifier load.
  2. In `build_report.py:1318-1320`, replace the cell text with:
     > "the classifier-guided candidate search; if the search fails (for example, the painting is not one the classifier knows, or the classifier cannot be loaded) it paints the frozen baseline instead and sets `fallback_reason`; only if that also fails does the app show the error"
- **Status:** checked by reading the code. Not run (needs: torch)
- **Stage 1 claim IDs:** app#24, app#101

### PA-11: The Models tab says "rejects non-pets at MSP < 2.982", but the score is the max logit
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `student/engine.py:225`
- **Evidence:**
  - `app_ckpt_keys.py`, part 3, with the real `analyzer_final.pt`, prints: "analyzer_final.pt — resnet18 fine-tuned (species -> breed, 37 breeds), test top-1 89.9%, macro-F1 89.7%, rejects non-pets at MSP < 2.982".
  - `ood.json` has `score_name` = `maxlogit_breed`.
  - `app_display.py`, part 2: an MSP (maximum softmax probability) is between 0 and 1, so this threshold would reject every photo.
- **Why it matters:**
  - The starter's checklist says `model_card` must "describe what is actually running".
  - An examiner who knows MSP will ask about it straight away.
- **Exact fix:** At `engine.py:225`, change the f-string to `f", rejects non-pets when the max breed logit < {ood['threshold']:.3f} ({ood.get('score_name')})"`.
- **Status:** checked
- **Stage 1 claim IDs:** app#26

### PA-12: A rejected photo shows "TPR nan% … FPR nan%"
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `student/engine.py:309-310`
- **Evidence:** `app_display.py`, part 1, evaluates the engine's own f-string with the real `ood.json`, and gets: "(maxlogit_breed, calibrated on validation; TPR nan% on held-in pets, FPR nan% on non-pets)". The engine reads `tpr_at_threshold` and `fpr_at_threshold`, but `ood.json` names them `tpr_at_threshold_on_validation` (0.951) and `fpr_at_threshold_on_calibration_ood` (0.022).
- **Why it matters:** "nan" on the Subject tab is visible in any demo with a non-pet photo, which is the extension's showcase. The plan's Stage 4 makes "no nan on screen" a pass condition.
- **Exact fix:** In `engine.py:309-310`, read `ood.get('tpr_at_threshold_on_validation', float('nan'))` and `ood.get('fpr_at_threshold_on_calibration_ood', float('nan'))`. Reword them as "TPR {…:.0%} on validation pets, FPR {…:.0%} on the calibration non-pets (Places365 subset A)".
- **Status:** checked
- **Stage 1 claim IDs:** none (from `CODE_GUIDE.md` "Known display bugs" 2)

### PA-13: The enhanced caption shows one paint's time, not the 9-paint search
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:**
  - `student/engine.py:415` (`"seconds": out["seconds"]`)
  - `src/enhance.py:277,282`
  - `student/app.py:254-255`
- **Evidence:**
  - `app_display.py`, part 4: the caption can print only `mode`, `fallback_reason`, `content_weight`, `style_weight` and `seconds`.
  - The enhanced result's `seconds` is the winning candidate's single paint (`enhance.py:277`). The whole search time is only in `search_seconds`, which the app never shows.
  - The frozen search paints 9 candidates at full settings. The development timing is "25 s per image" for Adam (REPORT.md:257, §2.2).
- **Why it matters:**
  - Part 2 requires reporting "any extra computation", and the app understates it about ninefold.
  - The defense demo would show it.
- **Exact fix:** In `packed()` in `engine.py`, set `"seconds": out.get("search_seconds") or out["seconds"]` and add `"paint_seconds": out["seconds"]`. This changes no frozen file: `run_eval20.py` times the search itself and never calls the engine (`run_eval20.py:160-166`).
- **Status:** checked
- **Stage 1 claim IDs:** none (plan's known problem 1)

### PA-14: `EXPLAINER.md` contradicts the code in about 20 places and is still in the repo
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `EXPLAINER.md` (whole file)
- **Evidence:**
  - Stage 1 found these EXPLAINER claims contradicted or unsupported: app#86, #88, #89, #92, #93, #104, #118, #125, #131, #137 and #139, plus #87 and #122 with no saved evidence.
  - Examples: "Nothing in `src/` is imported by the running app" (line 85), when `engine.py` imports 7 `src` modules. And `curator.pt` "CLIP gallery embeddings" (line 326): `app_ckpt_keys.py` part 2 shows the real `curator.pt` keys, and it holds no embeddings.
  - `app_zip_manifest.py` lists the file as tracked.
- **Why it matters:** A grader or examiner reading it gets wrong answers, and a teammate who revises from it will repeat them in the defense. The plan says it is removed or replaced before the zip.
- **Exact fix:** In its own PR, after the team has checked `CODE_GUIDE.md`, run `git rm EXPLAINER.md`. Until then, exclude it from the zip (PA-03). Fix any README or report text that points to it (none found today).
- **Status:** checked
- **Stage 1 claim IDs:** app#86, app#87, app#88, app#89, app#92, app#93, app#104 (EXPLAINER part), app#118, app#122, app#125, app#131, app#137, app#139

### PA-15: The report cites almost nothing: one dataset and no models
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py` (no references section); REPORT.md:22 has the only citation
- **Evidence:**
  - `app_report_outline.py`, "citations": only Parkhi et al. and its URL are found.
  - MISSING: a References section and full citations for Gatys et al., ResNet (He et al.), VGG (Simonyan & Zisserman), ImageNet, CLIP (Radford et al.), OpenCLIP, Places365 (Zhou et al.) and Flowers102 (Nilsback & Zisserman).
  - The paintings' source and licence are in `materials/styles/manifest.json` (`source.license` = "CC0 1.0 … Art Institute of Chicago open access") but not in the report.
  - The starter's `DATA.md`: "Read each dataset's license and terms before you use it, and cite it in your report."
- **Why it matters:** The plan's Stage 4 requires that every dataset, pretrained model and the paintings be cited. Missing citations can cost marks in each part.
- **Exact fix:** Add `def references(doc)` to `build_report.py`, called in `main()` after `appendix`. It writes a "References" section with:
  - Parkhi et al. 2012 (Oxford-IIIT Pet)
  - Deng et al. 2009 (ImageNet)
  - He et al. 2016 (ResNet)
  - Simonyan & Zisserman 2015 (VGG)
  - Gatys, Ecker & Bethge 2016 (CVPR, *Image Style Transfer Using Convolutional Neural Networks*)
  - Radford et al. 2021 (CLIP)
  - Ilharco et al. 2021 (OpenCLIP)
  - Zhou et al. 2018 (Places365, TPAMI)
  - Nilsback & Zisserman 2008 (Flowers102)
  - Akiba et al. 2019 (Optuna)
  - Weights & Biases
  - the Art Institute of Chicago open-access collection, CC0 1.0, for the 20 paintings, with a pointer to `materials/styles/manifest.json` for each painting's page

  Cite them inline where first used. For Places365, also cite the 3 photos in `materials/content/`.
- **Status:** checked
- **Stage 1 claim IDs:** none

### PA-16: The tests report FAIL where they promise SKIP, and the README never says what a pass needs
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `tests/run_tests.py:16` (docstring promise), `:481` (stats guard), the `.is_file()` guards on `CKPT` (`:658,692,759,778,813,848,906,934`), `:3` (pytest claim)
- **Evidence:** `app_lfs_tests.py`, part 3, a line-checked reading of the code (not a run):
  - **This repo** (pointers, no data): 10 FAIL and 10 SKIP among the 21 tests that need inputs. Every guard that checks a `.pt` file passes for a pointer, and `torch.load` then fails.
  - **A zip without the `.pt` files:** still 2 FAIL.
    - `recorded_stats_match_the_actual_splits` is guarded on the committed `reports/pets_dataset_stats.json`, but `build_splits()` needs `data/` (`data_pets.py:110` has `download=False`).
    - `generate_falls_back_…` hits PA-10.
  - The docstring promises: "Tests whose checkpoints do not exist yet report SKIP rather than failing."
  - The app test `streamlit_app_runs_the_subject_tab_end_to_end` clicks the first sample photo, which is a non-pet (`materials/content/dev_church.jpg`), so it never exercises a breed prediction.
- **Why it matters:** The plan's Stage 4 says that in the course environment, `tests/run_tests.py` has no FAIL. A grader who runs the tests on the zip sees FAILs. SKIP also counts as "not checked", so the README should say which inputs a full run needs.
- **Exact fix:**
  1. In `run_tests.py`, add `def _have(name): p = CKPT / name; return p.is_file() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")` and use it in every checkpoint guard.
  2. Guard `recorded_stats_match_the_actual_splits` on `(ROOT / "data" / "pets_splits.json").is_file()`.
  3. Apply PA-10.
  4. Change line 3 to "Deliberately dependency-free: it runs without pytest."
  5. Add to the README: "A full test run needs the weights, `data/` and `eval/content20/`; without them those tests SKIP."
- **Status:** not checked by running (needs: torch, the course packages and the real weights). The static reading is checked.
- **Stage 1 claim IDs:** app#104 (run_tests.py part)

### PA-17: The report cannot be fully rebuilt from the repo, and it names folders the zip won't have
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:**
  - `src/build_report.py:9` ("every number comes from a file")
  - `:202-213` (W&B run count)
  - `:888-920` (§2.7 first-attempt passage)
  - `notebooks/README.md:23-25`
- **Evidence:**
  - `app_report_rebuild.py` regenerates the report in memory and compares it with the committed version. It found 11 diff lines in three places: the date (line 3), the W&B sentence (line 56, §1.2), and 7 lines dropped from §2.7 (committed lines 457-463).
  - It found no "Not produced yet", "nan" or "n/a" in either version, so the drop is silent.
  - `wandb/`, `reports/preference_study/` and `reports/preference_study_attempt1/` are absent, and the dropped passage tells the reader to check `reports/preference_study_attempt1/` (build_report.py:920).
  - Numbers typed into the prose: claims app#94 (e.g. `build_report.py:545,666,738-739`).
- **Why it matters:**
  - A rebuild on the wrong machine quietly loses evidence.
  - The report points graders to folders that are not in the zip.
  - "No number typed by hand" is false and is repeated in `notebooks/README.md`.
- **Exact fix:**
  1. In `build_report.py`, when `wandb/` or `reports/preference_study_attempt1/` is missing, print a `!!` line (as `build_figures` does) instead of dropping the passage silently.
  2. Change line 920's "so the claim can be checked" to "(kept by the team; not in the code zip)", or put the folder in the zip (PA-03).
  3. Change docstring line 9 and `notebooks/README.md:23-25` to: "Most numbers are read from the JSON results; a few are written into the text of `src/build_report.py`." The part reviewers list which ones.
  4. Rebuild only on the inputs machine (plan, Stage 4).
- **Status:** checked
- **Stage 1 claim IDs:** app#94, app#95, app#127, app#128

### PA-18: The stated reason for writing the metrics by hand is false (and the same for pytest)
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `src/build_report.py:113-118` (REPORT.md:14); `README.md:136-139`; `tests/run_tests.py:3`
- **Evidence:** `app_requirements.py` and a grep of the course file: `scikit-image` (line 121), `torchmetrics` (183) and `pytest` (245) are all in `requirements-TAU-Compute-2026-27-with-tools.txt`.
- **Why it matters:** It is false and easy to check, so it costs credibility on the "only course packages" statement, which is otherwise true (`app_requirements.py`: every import is in the course environment).
- **Exact fix:**
  - In `build_report.py:113-118`, replace "Only packages from the course environment were used, which is why … `torchmetrics`." with:
    > "Only packages from the course environment were used. The Part 2 image metrics (SSIM, edge IoU, colour distance) are written in `src/metrics_style.py`; Canny edges come from OpenCV."
  - Use the same text in `README.md:136-139`.
  - For `run_tests.py:3`, see PA-16.
- **Status:** checked
- **Stage 1 claim IDs:** app#18, app#85, app#104

### PA-19: The environment the team used differs from the course's and was never tested; the README misses Windows, internet and scipy
- **Severity:** should fix
- **Fix type:** team only
- **Location:** `README.md:14-20,128-134`; `requirements.txt`; `src/build_report.py:110-118` (REPORT.md:14)
- **Evidence** (`app_requirements.py`):
  - **The course environment is different:** CPython 3.14.8 on Windows (`C:\ProgramData\TAU\Compute\2026-27`), torch==2.14.1.
  - **The torch version is not recorded:** the freeze records Python 3.11.12, and no file in `reports/` records a torch version. README says "PyTorch 2.15".
  - **The README's commands are POSIX only:** `./.venv/bin/python`.
  - **`scipy` is missing from `requirements.txt`,** though `analysis_part1.py`, `preference_study.py` and `run_eval20.py` import it.
  - **The app downloads pretrained weights on first use,** so it needs internet: ResNet-18 (`models.py:41`, even before the state dict is loaded), VGG-19 (`nst.py:97`) and CLIP (`curator.py:64`).
  - **The training device is unknown:** nothing records it (claim app#13).
- **Why it matters:**
  - The plan's Stage 4 requires either "no FAIL in a clean course setup" or a plain README statement of the versions actually used.
  - A grader on Windows or offline cannot follow the README.
- **Exact fix:**
  1. Add `scipy` to `requirements.txt`.
  2. On the team machine, run `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"`.
  3. Replace `README.md:130-131` with:
     > "Developed and run on macOS (Apple M3 Pro, MPS backend) with Python 3.11.12, torch <X>, torchvision <Y>. The course environment (Windows, CPython 3.14.8, torch 2.14.1) was <tested: tests pass / not tested>. The first run needs internet: torchvision downloads the ResNet-18 and VGG-19 ImageNet weights and open_clip downloads CLIP ViT-B-32-quickgelu. On Windows use `.venv\Scripts\python -m streamlit run student\app.py`."
  4. Confirm REPORT.md:14's "trained … on a single Apple Silicon laptop".
- **Status:** not checked (needs: a clean venv built from the course file, and the team's torch version)
- **Stage 1 claim IDs:** app#13, app#45, app#80

### PA-20: README "Reproducing everything" can't rebuild the report and disagrees with `run_all.sh` and `notebooks/README.md`
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `README.md:47,56,74-103`; `run_all.sh:6`; `notebooks/README.md:12-21`
- **Evidence:**
  - The README omits `analysis_part1`, `analysis_part3`, `build_figures`, `build_report` and the print-to-PDF step (`run_all.sh:47,100,105,107-108`).
  - `run_all.sh` omits `tune_style freeze` and `tune_enhance select` (README:87,92).
  - `notebooks/README.md` maps `analysis_part1` to "04_extension", but the README never runs it.
  - README:47 says `metrics_style.py` sits "OUTSIDE the search objective", but `enhance.py:218,246-247` uses its `ssim`.
  - README:56 says `build_figures.py` makes "every figure", but 4 figure groups come from other scripts.
  - `run_all.sh:6`'s usage line omits `setup`.
- **Why it matters:** Plan Stage 4: "the run order is written the same way in `run_all.sh`, README and `notebooks/README.md`". The README is also what graders read first.
- **Exact fix:**
  1. In the `README.md` command list, add after Part 1: `python -m src.analysis_part1`. After Part 3: `python -m src.analysis_part3`. Then a `# --- report ---` block with `python -m src.build_figures`, `python -m src.build_report` and "open `reports/REPORT.html` and print to PDF".
  2. Above the list, add: "These commands retrain and overwrite the frozen files. To rebuild only the report: `./run_all.sh report`."
  3. Change README:47 to "Part 2 image metrics (its SSIM is also used inside the search objective)".
  4. Change README:56 to "15 report figures, from the JSON results and saved test logits; the rest come from `compare_optimizers`, `tune_style`, `tune_enhance` and `run_eval20`".
  5. In `run_all.sh`, add the two manual steps as commented lines, and add `setup` to line 6.
- **Status:** checked
- **Stage 1 claim IDs:** app#49, app#51, app#60

### PA-21: `run_all.sh` claims to stop for the human steps but doesn't, so it would overwrite the frozen files and the blank ballots
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `run_all.sh:11-13,69-71,90-92`; `src/preference_study.py:109,112-116`
- **Evidence:**
  - The header says two steps "will stop and tell you so".
  - The only stop is `if [[ ! -f student/checkpoints/style_policy.json ]]` (line 69). That file is committed, so `./run_all.sh` and `./run_all.sh part2` continue: they retrain `style_classifier.pt`, overwrite `FREEZE.json`, rerun `run_eval20`, and run `preference_study build`.
  - `preference_study build` opens `ballots/<rater>.csv` with `"w"`, which blanks filled ballots, and rewrites the key (`preference_study.py:109,116`).
  - `EXPLAINER.md:546` answers "How do I re-run everything?" with `./run_all.sh`.
- **Why it matters:** The plan's "never rerun" list exists because of this. A teammate following the draft's own guide during Stage 3 could destroy frozen files or the blind-rating ballots.
- **Exact fix:**
  1. At the top of `run_all.sh`, after line 17, add:
     `if [[ "$SECTION" =~ ^(all|part1|part2|part3)$ && -f student/checkpoints/style_policy.json && "${ALLOW_RETRAIN:-0}" != 1 ]]; then echo "This retrains and overwrites the frozen files. Use './run_all.sh report' or 'tests', or set ALLOW_RETRAIN=1."; exit 1; fi`
  2. Change lines 11-13 to describe what really happens.
  3. In `preference_study.build`, refuse to run if any ballot CSV has a filled row.
- **Status:** checked
- **Stage 1 claim IDs:** app#140 (supported, with this warning)

### PA-22: `.gitignore` does not protect personal photos, data, app outputs or the study key, and README says it does
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `.gitignore:1-6`; `README.md:65`; `EXPLAINER.md:391`; `materials/content/README.md:5`
- **Evidence:**
  - `app_zip_manifest.py`, part 5: `data/`, `eval/content20/`, `*.pt`, `student/outputs/` (written by `app.py:194`) and the preference-study folders are all NOT covered.
  - The starter's `.gitignore` covered `data/*`, `student/checkpoints/*`, `materials/content/*`, `outputs/` and `*.pt`. The team's replaced it.
  - `materials/content/README.md` still says everything there is ignored, yet 3 photos in it are committed.
- **Why it matters:** One `git add .` on the inputs machine would commit the 20 personal photos, the datasets, the about 181 MB of weights (plan, Main rules) or the unopened study key.
- **Exact fix:**
  1. Append to `.gitignore`: `data/`, `eval/content20/`, `outputs/`, `student/outputs/`, `reports/REPORT.html`, `reports/preference_study/_key_do_not_open_before_rating.json`, `reports/preference_study_attempt1/`, `*.pth`, `*.ckpt`.
  2. After the PA-02 decision, add `student/checkpoints/*.pt`.
  3. Change README:65 to "datasets (not in the repo; git-ignored)".
  4. Change `materials/content/README.md:5` to "The three `dev_*.jpg` development photos are committed as sample photos; anything else you add here is ignored by git."
- **Status:** checked
- **Stage 1 claim IDs:** app#58, app#133

### PA-23: The sidebar can take the app off the frozen method without saying so
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `student/app.py:402-415` (unmodified); `student/engine.py:400-404`; `src/enhance.py:223-224`; `engine.py:242-247` (the Generate tab's model line)
- **Evidence:** From `app_display.py`, parts 3 and 6:
  - Steps run 1–5000 and sizes 128–512; `generate()` uses whatever the sidebar sends.
  - "Search trials" runs 1–50, but there are only 9 candidates. `enhance.py` keeps the first `trials` candidates, so more than 9 silently runs 9, and fewer than 9 runs a smaller search that was never evaluated.
  - A trials value of 1 runs only the first candidate, which is the baseline itself (`enhance.py:97-98`), yet the result is still labelled "enhanced".
- **Why it matters:**
  - In a demo, one slider change means the app shows a method that is not the one in the report.
  - Examiners like to ask "is what the app runs exactly what you evaluated?"
- **Exact fix:**
  - Append to the `style` sentence in `_build_model_card` (`engine.py:242-247`), which the Generate tab shows at `app.py:470`:
    `f" · frozen procedure: {base.get('steps')} steps, {base.get('size')} px, {self.style_policy['enhancement']['trials']} trials; other sidebar values run an unevaluated variant"`
  - Keep `app.py` unmodified. In the demo, never touch the sidebar (plan, Stage 5).
- **Status:** checked
- **Stage 1 claim IDs:** none (plan's known problem 4)

### PA-24: The report says the W&B runs "are synced to the dashboard", gives no link, and nobody has checked
- **Severity:** should fix
- **Fix type:** team only
- **Location:** `src/build_report.py:204-213` (REPORT.md:56)
- **Evidence:**
  - `app_report_outline.py`, "links": no `wandb.ai` link.
  - The "34 runs in total" count comes from a local `wandb/` folder (`build_report.py:202`), which is absent here.
  - No file records a sync.
- **Why it matters:** Part 1 requires W&B logging for both models. The plan's Stage 4 says that if the runs can't be found online, the report must not claim they were synced.
- **Exact fix:**
  - The team opens the W&B project `ai-art-studio-analyzer`.
  - If both models' runs are there, keep the sentence, and optionally add the project link, opened from a logged-out browser.
  - If they are not, replace "and are synced to the dashboard with `wandb sync wandb/offline-run-*`" with "and kept as offline run folders (`wandb/offline-run-*`), not synced".
- **Status:** not checked (needs: W&B account access or the `wandb/` folder from Lydia)
- **Stage 1 claim IDs:** none (Part 1 owns the W&B content; this covers the link and the sync claim)

---

## Nice to have

### PA-25: Part 4 says "per-class scores"; the engine returns the top 5
- **Severity:** nice to have
- **Fix type:** limitation (wording only)
- **Location:** `src/build_report.py:1309-1310`; `student/engine.py:320,329`
- **Evidence:** `app_contract.py`, "worded contract points": `scores` is top-k only. The starter's docstring says "one value in [0, 1] per class".
- **Why it matters:** It is a small overstatement, and the starter's key description differs.
- **Exact fix:** Change the cell text to "returns the species/breed hierarchy and the five most likely breeds with their probabilities".
- **Status:** checked
- **Stage 1 claim IDs:** app#21

### PA-26: The species and breed shown can contradict each other
- **Severity:** nice to have
- **Fix type:** team only
- **Location:** `student/engine.py:283-289,325-328`
- **Evidence:**
  - The species comes from the species head, and the breed from the breed head, with no consistency check.
  - `reports/part1_analysis_hierarchical.json` `consistency_head_vs_breed` = 0.991, so about 1 test photo in 110 would show, for example, "species: cat" above a dog breed.
- **Why it matters:** It looks like a bug on screen, and "what if the two heads disagree?" is a natural hierarchy question.
- **Exact fix (team decides):** Either add " (species head and breed disagree)" to `detail` when `int(b2s[breed_idx]) != species_idx`, or show the species implied by the breed. The saved results are unaffected either way.
- **Status:** checked (code). How often it happens on real uploads is not checked.
- **Stage 1 claim IDs:** none

### PA-27: The CLIP model is named "ViT-B-32"; the app loads "ViT-B-32-quickgelu", and `smoke_mps.py` tests a different model
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `student/engine.py:256,473`; `tests/smoke_mps.py:135,140,142`
- **Evidence:**
  - `app_display.py`, part 5: the name appears 2 times in `engine.py`, while `curator.py:41` loads `CLIP_MODEL = "ViT-B-32-quickgelu"`.
  - The real `curator.pt` has `clip_model` = "ViT-B-32-quickgelu" (`app_ckpt_keys.py`, keys).
  - `smoke_mps.py` creates "ViT-B-32".
- **Why it matters:** The Models tab should name what is running. The MPS smoke test doesn't test the model the app uses.
- **Exact fix:** In `engine.py:256,473`, write `CLIP ViT-B-32-quickgelu (OpenAI weights)`. In `smoke_mps.py:140,142`, use `from src.curator import CLIP_MODEL, CLIP_PRETRAINED`.
- **Status:** checked
- **Stage 1 claim IDs:** app#83

### PA-28: The Generate caption never shows the chosen candidate, the classifier score or the trial count
- **Severity:** nice to have
- **Fix type:** team only
- **Location:** `student/app.py:246-256` (`_result_caption`, marked "TODO(student), optional")
- **Evidence:** `app_display.py`, part 4: `generate()` returns `candidate`, `target_prob`, `trials` and `search_seconds`, but the caption prints none of them.
- **Why it matters:** The demo cannot show what the classifier did. Keeping `app.py` unmodified is a choice the report states, not a rule: the starter says "you normally do not need to edit it".
- **Exact fix (team decides):**
  - Either extend `_result_caption` with `candidate`, `target_prob` and `trials`, and change "unmodified" in `build_report.py:90,1304` and `README.md:4,30` to "unmodified except the optional result caption".
  - Or keep `app.py` as it is and show the candidate from saved outputs in the demo.
- **Status:** checked
- **Stage 1 claim IDs:** none

### PA-29: The app's only sample photos are 3 non-pet development photos, uncited
- **Severity:** nice to have
- **Fix type:** team only
- **Location:** `materials/content/dev_church.jpg`, `dev_vineyard.jpg`, `dev_waterfall.jpg`
- **Evidence:**
  - "Use a sample photo" on the Subject tab can only show a rejection.
  - The app test clicks the first sample (PA-16).
  - The photo names match the `dev_*` development set, which the report says is Places365. Whether they are the same files is not checked (needs `data/dev_content/`).
- **Why it matters:** For a quick check without uploads, a grader sees only rejections. Redistributed Places365 images should also be cited.
- **Exact fix (team decides):** Add one or two pet photos the team owns, or an Oxford-IIIT Pet test image (cited), to `materials/content/`. Cite Places365 for the `dev_*` photos (PA-15).
- **Status:** checked (contents). Whether they match the development set is not checked (needs: `data/dev_content/`).
- **Stage 1 claim IDs:** none

### PA-30: `curator.load_gallery` reads the UTF-8 manifest without an encoding (mojibake on Windows)
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/curator.py:95,102`
- **Evidence:**
  - `materials/styles/manifest.json` has non-ASCII titles and artists ("Asnières", "Côte", "Édouard").
  - On Windows with CPython 3.14, `read_text()` with no encoding uses the locale code page, not UTF-8.
  - The app is unaffected, because `engine.py:57` reads the manifest as UTF-8 and passes it to `Curator` (`engine.py:196`). `run_feature_b.py` and the tests use `load_gallery()`, and its title embeddings would differ on Windows.
- **Why it matters:** Part 3 results could not be reproduced exactly in the course environment.
- **Exact fix:** At `src/curator.py:95,102`, use `read_text(encoding="utf-8")`. This changes nothing on macOS.
- **Status:** checked (static). The Windows run is not checked.
- **Stage 1 claim IDs:** none

---

## Counts

| | must fix | should fix | nice to have | total |
|---|---|---|---|---|
| mechanical | 2 (PA-03, 04) | 14 (PA-09 to 18, 20 to 23) | 2 (PA-27, 30) | 18 |
| team only | 4 (PA-01, 02, 05, 06) | 2 (PA-19, 24) | 3 (PA-26, 28, 29) | 9 |
| limitation | 2 (PA-07, 08) | 0 | 1 (PA-25) | 3 |
| changes results | 0 | 0 | 0 | 0 |
| **total** | **8** | **16** | **6** | **30** |

**Stage 1 coverage:** every contradicted claim in `claims/app.md` (34), every claim with no saved evidence (#28, #80, #87, #122), every human claim (#8, #57, #62, plus #63's file) and every "can't check here" claim (#9, #13, #54, #67, #68, #127, #128) is covered by a problem above.

## Cheap wins

1. **One engine PR fixes four on-screen problems:** PA-11 (MSP), PA-12 (nan%), PA-13 (search time) and PA-23 (frozen-procedure note). About 10 lines in `student/engine.py`, which is not a frozen file (`FREEZE_after_review_fixes.json` does not list it). No result changes.
2. **README "Getting the weights" section plus the LFS-pointer guard** (PA-02 + PA-09 + PA-16 step 1). Graders and teammates get a clear message instead of a crash, and the tests SKIP instead of FAIL.
3. **References and the reused/built table in `build_report.py`** (PA-15 + PA-04). These are two new text blocks, and they close two explicit requirements.

## For the question bank

1. **"Walk me through pressing Generate: how many paintings are made, how long does it take, and what happens if the classifier can't load?"**
   The answer is in `engine.py:388-443`, `enhance.py:202-288` and `style_policy.json` (9 candidates, μ = 16). Before PA-10, the fallback gap is real; after it, the baseline needs no classifier.
2. **"Your threshold is 2.98. How can that be a probability? On which data did you pick it, and what do TPR and FPR mean here?"**
   The score is the max breed logit, not MSP; the threshold was chosen for 95% TPR on validation pets. See `ood.json`, `engine.py:332-353` and `calibrate_ood.py:268`.
3. **"Is the app running exactly the method you evaluated?"**
   `run_eval20.py:160-166` calls `Enhancer` directly, not the engine. The engine takes steps, size and trials from the sidebar (`engine.py:400-404`, `enhance.py:223-224`). Same code, same defaults, but the sidebar can change it (PA-23).
4. **"What does the app show when the species head and the breed head disagree, and why keep the species head at all?"**
   See `engine.py:283-289`, `part1_analysis_hierarchical.json` (`consistency_head_vs_breed` = 0.991) and REPORT §1.5.
5. **"What did you reuse, what did you build, and which parts did an AI write?"**
   See PA-04's table, `review/human-claims.md` and `review/timeline.md`. All three of us must give the same answer.

## Passed to other reviewers (outside my area, not counted)

- **Part 2:** the docstring of `load_tensor` at `src/nst.py:52-55` explains its aspect-ratio cap with "most of the evaluation photographs are 945x2048". This is a code rule described in terms of the 20 photos' size, which is one of the plan's Stage 2 checks.
- **Part 1:** `calibrate_ood.py:292` saves analyzer scores for the 20 photos (`personal_photos`). Whether that matters is Part 1's call. PA-08 only fixes the README wording.
