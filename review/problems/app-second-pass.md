# Second pass: app, whole report and submission readiness

**Stage 2 ("Check"), second pass on `review/problems/app.md`, 15 December 2026.** Branch `review`.

**Blinding:** nothing here says how the baseline and enhanced outputs compared on the 20 final photos.

**What was run (read-only):** all nine `review/checks/app_*.py` scripts, plus `review/checks/part2_freeze_diff.py`. `git status` shows no tracked file changed. We read the cited lines in `student/engine.py`, `student/app.py`, `src/enhance.py`, `src/style_classifier.py`, `src/preference_study.py`, `src/data_pets.py`, `src/build_report.py`, `tests/run_tests.py`, `run_all.sh`, `README.md` and the starter kit. We also ran one `git archive … | tar t` to list the files only. It wrote nothing, and it showed that the `:(exclude)` pathspecs in PA-03 work on git 2.50. `app_ckpt_keys.py` was rerun after we checked that its unpickler maps every class to an inert stub (`find_class` always returns `Stub`/`ODict`), so it runs no pickled code.

---

## 1. Verdict table

| ID | First-pass severity | Verdict | Final severity | One-line reason |
|---|---|---|---|---|
| PA-01 | must fix | holds, fix changed | must fix | No cover, confirmed. If the IDs come from an untracked `cover.json`, a rebuild without that file must fail loudly, not drop the cover. |
| PA-02 | must fix | holds, fix changed | must fix | Confirmed. The proposed README text cites `student/checkpoints/SHA256SUMS`, which does not exist. The engine's own "train it first" messages also need changing (PA-X3). |
| PA-03 | must fix | holds, fix changed | must fix | Confirmed, and the `git archive` command works. The in/out list says nothing about `reports/REPORT.md` / `REPORT.pdf`, which the command would ship. |
| PA-04 | must fix | holds, fix changed | must fix | No reuse/built statement, confirmed. The table leaves out two reused inputs and must be merged with P2-14 and P3-07. |
| PA-05 | must fix | team must confirm | must fix | The claims are unconfirmed. In the app area nothing is shown to be false: the disclosure is in the JSON, and README:92 only names the file. |
| PA-06 | must fix | holds | must fix | No test output and no screenshots in the repo, confirmed. |
| PA-07 | must fix | downgrade | should fix | The overclaim is real, but it sits in the optional Part 4 "Tests" paragraph and the underlying fact is not in doubt. The README half is superseded by PA-08. |
| PA-08 | must fix | holds, fix changed | must fix | All points confirmed. Merge with P1-07, which rewrites the same README lines, and drop the new unverified sentence "No choice was made on it". |
| PA-09 | should fix | downgrade | nice to have | The crash needs LFS pointer files on disk. The zip excludes `.pt` (PA-03), and with the files absent `model_card` is guarded. |
| PA-10 | should fix | holds | should fix | Confirmed: the baseline and the fallback both build `self.scorer`, which loads `style_classifier.pt`. The proposed `_baseline` paints the same image. |
| PA-11 | should fix | holds | should fix | Confirmed: `engine.py:225` says "MSP" while `ood.json` has `score_name` = `maxlogit_breed`. |
| PA-12 | should fix | holds | should fix | Confirmed: the engine reads key names that `ood.json` does not have, so the screen shows "nan%". |
| PA-13 | should fix | holds | should fix | Confirmed: `seconds` is the winner's single paint (`enhance.py:277`). The fix changes no frozen file. |
| PA-14 | should fix | holds, fix changed | should fix | Confirmed. But `CODE_GUIDE.md` points to `EXPLAINER.md` in at least 5 places, so the "none found" note is wrong. |
| PA-15 | should fix | holds | should fix | Confirmed: REPORT.md has no "Art Institute", "CC0", Gatys year, ResNet, VGG, CLIP or Places365 citation. |
| PA-16 | should fix | holds | should fix | The static reading is confirmed, including the 2 FAILs in a zip with no `.pt`. The `pets_splits.json` guard works: `build_splits` reads that file first. |
| PA-17 | should fix | holds | should fix | Confirmed: 11 diff lines, and the §2.7 passage is dropped silently. The "nothing typed by hand" docstring is false. |
| PA-18 | should fix | holds | should fix | Confirmed: scikit-image (l.121), torchmetrics (l.183) and pytest (l.245) are in the course file. |
| PA-19 | should fix | holds, fix changed | should fix | The main points hold. The scipy point is weak: `scikit-learn` already installs scipy. |
| PA-20 | should fix | holds | should fix | Confirmed against `run_all.sh`, `README.md` and `notebooks/README.md`. |
| PA-21 | should fix | evidence wrong | should fix | Partly wrong: `preference_study build` keeps existing ballots and rebuilds the same key (fixed seed). The retraining and overwriting part holds. |
| PA-22 | should fix | holds | should fix | Confirmed: the 6-line `.gitignore` covers none of data/, photos, `*.pt`, outputs or the key. |
| PA-23 | should fix | downgrade | nice to have | The sidebar starts at the frozen values (300 / 384 / 9 trials), and it is the course's own UI. The demo rule in Stage 5 already covers this. |
| PA-24 | should fix | team must confirm | should fix | Whether the runs were synced is known only to the team (Lydia). It is the same issue as P1-13. |
| PA-25 | nice to have | holds | nice to have | Confirmed: the engine returns the top 5 scores; the starter's optional key is "one value per class". |
| PA-26 | nice to have | holds | nice to have | Confirmed. It is a duplicate of P1-21, so merge them. |
| PA-27 | nice to have | holds | nice to have | Confirmed in `engine.py:256,473`, `curator.py:41` and `smoke_mps.py:140,142`. |
| PA-28 | nice to have | holds | nice to have | Confirmed. The starter itself marks `_result_caption` "TODO(student), optional" and invites "classifier score, trials". |
| PA-29 | nice to have | holds | nice to have | Confirmed: the 3 sample photos are non-pets, 256×256 (the Places365 "small" size), and uncited. |
| PA-30 | nice to have | holds | nice to have | Confirmed: the manifest decodes under cp1252/cp1255 without error but gives mojibake. The tag sentences (title + artist) feed the chosen `ensemble_tag_blend`. |

---

## 2. Details (verdicts other than "holds")

**PA-01 (holds, fix changed).** The evidence is right. The fix's untracked `cover.json` creates the same silent-drop risk as PA-17: whoever rebuilds the report on the inputs machine without that file gets a PDF with no cover. Corrected fix: if `part0` reads `cover.json`, it must `raise SystemExit("cover.json missing")` when the file is absent. Or put the names and the Moodle group in `build_report.py` directly, and keep only the IDs in the untracked file. The rest of the fix is unchanged.

**PA-02 (holds, fix changed).** Everything checked out: 8 pointer files, about 181 MB; `.gitignore` has no `*.pt`; README:22 says "not committed" and README:32 says "git-ignored", and both are false; the starter's checkpoint README says "share them separately, for example through a drive link in the report". But the proposed README sentence says the SHA-256 values "are listed in `student/checkpoints/SHA256SUMS`", and that file does not exist (`ls student/checkpoints/`). Corrected fix: either add a `SHA256SUMS` file (the 8 `oid sha256:` values are already in the pointer files, and `app_ckpt_keys.py` part 1 has verified them) or drop that sentence. Also see PA-X3: the engine's own missing-file messages tell the reader to retrain, which contradicts the new README text.

**PA-03 (holds, fix changed).** `git archive --format=tar HEAD -- . ':(exclude)review' ':(exclude)student/checkpoints/*.pt' …` (listed with `tar t`, nothing written) excludes `review/` and the `.pt` files as intended. Two corrections:
1. The in/out list does not mention `reports/REPORT.md` and `reports/REPORT.pdf`, which the command ships. Either exclude them, or tag `submission` only after the final rebuild PR, so the zip's copy matches the uploaded PDF.
2. "`git archive` packs the pointers" is true only on a machine without Git LFS. On a machine with LFS, git applies the LFS smudge filter and may pack the real weights. The `.pt` exclusion covers both cases, so only the explanation changes.

Also: `requirements.txt` is the starter's file byte for byte, so "in this folder" is the course's own wording, true in the starter repo. It still needs the change in our zip.

**PA-04 (holds, fix changed).** The report has no explicit reuse/built statement (the outline check, plus a grep). Two corrections to the table:
- **Part 2:** the development photos are Places365 validation photos (`style_policy.json` → `notes.development_content`), so Places365 belongs under "Reused" for the development set too, not only for the classifier.
- **Part 3:** the tags that the chosen `ensemble_tag_blend` embeds come from the course's `materials/styles/manifest.json`. It is byte-identical to the starter's, so add "the gallery's tags and titles (course manifest)" under Reused.

For the style classifier's photo sources, follow P2-07: the code takes Places365 only if `data/places365` existed at training time. P2-14 and P3-07 propose overlapping text, so write one table in one PR.

**PA-05 (team must confirm).** The problem is real: the human claims need the team's answers. But the title's "one is known to be false" is not shown for any sentence in the app list's area:
- README:92 only names `human_candidate_picks.json`.
- The file's own `about` field says "A human pick", and its `disclosure` field says they were not made by an independent rater. That contradiction is inside the JSON (Part 2's area, P2-01).

Keep it as a must-fix, but drop "known to be false" from the title until H1, H2 and H6 are answered.

**PA-07 (downgrade to should fix).** The evidence is correct, and slightly worse than stated. `evaluation_photos_are_never_training_data` compares resolved paths, and the negatives live in `data/oxford_pet` and `data/places365`, never in `eval/content20/`. So the test can only fail if a dataset folder points into the evaluation folder; it can never catch a copied file. The underlying fact (the negatives are Oxford-IIIT Pet train images and Places365 validation images, with an exclusion assert at `style_classifier.py:115-118`) is not in doubt. The sentence sits in the optional Part 4 "Tests" paragraph, so "must fix" overstates the mark risk. Two fix changes:
- The README:114-117 part is replaced anyway by PA-08's rewrite of README:111-122. Do it there, not as a separate edit.
- Because no test run is saved (PA-06), word it as what the test checks, not as a result: "…duplicate groups intact, a SHA-1 check that the development and evaluation photos share no file, and a file-path check against a 40-photo sample of the style classifier's photo sources (it cannot detect a copied or resized photo, so it is not proof that the 20 photos are absent from every training source)…".

**PA-08 (holds, fix changed).** Every point checked out:
- `calibrate_ood.py:256-292` scores the photos.
- `preference_study.py:77` opens them.
- `style_classifier.py:115` globs the folder.
- `eval20_results.json` → `compute.pairs_reused_from_cache` = 20.
- `FREEZE.json` (the file `--verify` compares against) is byte-identical to `FREEZE_before_eval.json`, and today's files differ from it in exactly `ood.json`, `run_eval20.py` and `metrics_style.py`. They are identical to `FREEZE_after_review_fixes.json`.
- `enhance.py:85` has `mu_ssim`.

Three fix changes:
1. P1-07 rewrites README:111-112 and :118-119 with different text. Write one merged text in one PR, or the two PRs conflict.
2. The new sentence "No choice was made on it" is a fresh, unverified claim. `build_report.py:225-233` uses the test-set gap when it explains the app's model choice (P1-01 and P1-07 are changing that). Use P1-07's verifiable wording instead: "It is never used for training or tuning. It is scored once for each saved model and once for the open-set report."
3. "The baseline and μ were set on the development photos" has to follow P2-02 and P2-04's outcome. The first-pass hedge already says so; keep it.

**PA-09 (downgrade to nice to have).** The code reading is right: `model_card()` runs outside `_call()` (`app.py:685`), and `torch.load` on a pointer fails. But this happens only when pointer files are on disk, which means a git clone without LFS. The planned zip leaves out `*.pt` (PA-03), and with the files absent `_build_model_card` is guarded by `.is_file()` and shows text. A grader who downloads from the drive link (PA-02) gets real files. The plan already says teammates copy the real weights in from outside the repo. So the "traceback for a grader" case needs two other mistakes first. Keep step 3, the Part 4 wording ("draws immediately", the unsaved "import time" history). It is cheap, and it can go in the same `part4` edit as PA-10. Steps 1-2 (the pointer guard) are optional robustness. Note: `path.read_bytes()[:40]` reads the whole 45 MB file only to look at 40 bytes; `open(path, "rb").read(40)` does the same check without that.

**PA-14 (holds, fix changed).** The fix says "Fix any README or report text that points to it (none found today)". `git grep EXPLAINER` (excluding `review/`) finds `CODE_GUIDE.md:4, 205, 628-632, 942-944, 1237-1242`: whole sections titled "Where `EXPLAINER.md` is wrong…". If `CODE_GUIDE.md` goes in the zip (a PA-03 team decision), those sections point to a file that isn't there, and they hand the grader a list of the draft's errors (the same harm as shipping `review/`). Corrected fix: when `EXPLAINER.md` is removed, also cut those sections from the copy of `CODE_GUIDE.md` that is submitted, or keep `CODE_GUIDE.md` out of the zip.

**PA-19 (holds, fix changed).** Everything else holds:
- the course environment (Windows, CPython 3.14.8, torch 2.14.1) against README's "Python 3.11, PyTorch 2.15";
- the POSIX-only `./.venv/bin/python` commands;
- the internet downloads on first use (`models.py:41`, `nst.py:97`, `curator.py:64`).

The scipy point is weak: `requirements.txt` lists `scikit-learn`, which depends on scipy, so installing the short list already brings it. Keep step 1 (it is harmless and in the course file) but call it tidying, not a defect. Steps 2-4 are unchanged.

**PA-21 (evidence wrong, in part).** `src/preference_study.py:111-115`: `for rater in RATERS: … if path.is_file(): print("-- keeping existing ballot …"); continue`. So `build` never opens an existing ballot with `"w"`, and filled ballots are not blanked. The key is rewritten, but `build(seed=20270108)` shuffles a sorted pair list with `random.Random(seed)`, so the same outputs give the same key. The rating sheets are rewritten from the then-current `reports/figures/eval20/*` images, so they would only change if `run_eval20` had repainted them.

The main danger holds. The only stop in `run_all.sh` is `[[ ! -f student/checkpoints/style_policy.json ]]`, and that file is committed. So `./run_all.sh` and `./run_all.sh part2` retrain `style_classifier.pt`, and run `freeze_evidence` without `--verify`, which overwrites `reports/FREEZE.json` (`OUT`, `freeze_evidence.py:24`). Part 1 retrains every analyzer, and `calibrate_ood` rewrites `ood.json`.

Fix: keep steps 1-2. Drop step 3 (the ballot guard already exists), and remove "and the blank ballots" from the title.

**PA-23 (downgrade to nice to have).** The sidebar defaults come from the frozen policy: steps = `baseline.steps` (300), size = `baseline.size` (384), trials = `len(enh.candidates(base))` (9) (`engine.py:108-121`, `app.py:403-413`). So the app runs the frozen method unless someone moves a control. The sidebar is the course's own design for exploring settings, and Stage 5 already says "never touch the sidebar". The proposed Models/Generate line is still a good cheap addition. The "trials = 1 is labelled enhanced" point is real but minor.

**PA-24 (team must confirm).** The `wandb/` folder is absent, and no file records a sync. Only the team (Lydia) can say whether the runs are online. If they are, the problem shrinks to adding the optional link. If not, the first-pass replacement sentence applies. Merge with P1-13.

---

## 3. Missed problems

### PA-X1: The Models and Generate tabs quote the style classifier's leaky "val acc 99.7%" with no caveat
- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `student/engine.py:235-242` (`_build_model_card`, the `style` line, shown at `app.py:470` and `:661`)
- **Evidence:**
  - `app_ckpt_keys.py` part 3 prints: "style_classifier.pt (21-way painting/photo patch classifier, val acc 99.7%)".
  - P2-06 shows that this validation split overlaps the training crops (about 85% of the validation-tile area), and turns the number into a stated limitation in the report.
- **Why it matters:** The plan's Stage 4 says "Report, code and app give the same numbers and describe the same method". After P2-06, the report will call 99.7% optimistic while the app shows it bare, and the demo has the Models tab on screen.
- **Exact fix:** At `engine.py:241`, change the f-string to `f"{clf} (21-way painting/photo patch classifier; val acc {acc:.1%} on a split that overlaps the training crops, see report §2.4)"`. Do it after P2-06's wording is approved, so the two match.
- **Status:** checked (code and checkpoint metadata)
- **Stage 1 claim IDs:** none

### PA-X2: Several problems across the four lists rewrite the same lines with different texts
- **Severity:** should fix
- **Fix type:** mechanical (process: one owner per text block)
- **Location:**
  - `README.md:111-122`: PA-07, PA-08, P1-07
  - `README.md:62`: PA-05, P3-05
  - `README.md:98-99`, `run_all.sh`: PA-20, P3-14, P1-15
  - `src/build_report.py` reuse and citation text: PA-04, PA-15, P2-14, P3-07, P1-18
  - `student/engine.py:225, 309-310`: PA-11, PA-12, P1-11
  - species and breed shown together: PA-26, P1-21
  - W&B sync: PA-24, P1-13
- **Evidence:** we read each pair of fixes. For example, PA-08 and P1-07 give different replacement sentences for README:111-112 and :118-119. PA-04 and P2-14 each propose their own Part 2 reuse text.
- **Why it matters:** The plan's rule is one PR per problem. Two PRs that replace the same lines conflict, and whichever merges last silently undoes the other's approved wording.
- **Exact fix:** When the ranked list is merged, give each block above one ID (keep the lowest, and list the others under "Stage 1 claim IDs / merged"). One PR then carries the merged text, and the other IDs are closed as "merged into …".
- **Status:** checked (fix texts compared)
- **Stage 1 claim IDs:** none

### PA-X3: Without the weights, the app tells graders to retrain the models
- **Severity:** should fix
- **Fix type:** mechanical
- **Location:** `student/engine.py:86-87` (`_ckpt`: "Missing checkpoint … Train it first with the scripts in src/ (see README)"); `:217` (`subject = "Not trained yet — run python -m src.train_analyzer."`); `:234` ("No frozen baseline yet — run python -m src.tune_style.")
- **Evidence:** The zip leaves out the `.pt` files (PA-03), so a grader who opens the app before downloading the weights sees these lines:
  - on the Models tab and the Subject tab's model line;
  - and, through `_call()`, on every tab that needs a model.
  
  Running `src.train_analyzer` needs `data/` and overwrites the frozen checkpoints. That is the opposite of what PA-02's new README says.
- **Why it matters:** "Not trained yet" on the Models tab reads as if the project has no trained models, and the instruction it gives contradicts the README and the drive link.
- **Exact fix:**
  - `engine.py:86-87`: "Missing checkpoint {path.name}. Download the trained weights (link in README.md and the report) into student/checkpoints/. Expected at {path}."
  - `:217`: "analyzer_final.pt not found: download the trained weights (see README)."
  - Leave `:234` as it is: `style_policy.json` is committed, so it cannot be missing.
  - Do this in the same PR as PA-02.
- **Status:** checked (code)
- **Stage 1 claim IDs:** none
