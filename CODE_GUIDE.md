# Code guide: AI Art Studio

**Status:** first draft, 15 December 2026, written from the draft's code.
It replaces `EXPLAINER.md`, which has errors (each section ends with a list of them).

**Blinding:** this guide says nothing about how the baseline and enhanced outputs compared on the 20 final photos. Those results are sealed in `review/claims/part2-eval20-SEALED.md` until we have done the blind rating.

## How to use this guide

- **Main files.** Each of us knows these line by line: `student/engine.py`, `src/models.py`, `src/train_analyzer.py`, `src/tune_analyzer.py`, `src/calibrate_ood.py`, `src/nst.py`, `src/enhance.py`, `src/style_classifier.py`, `src/curator.py`, `src/run_feature_b.py`.
- **Other files.** For the rest, knowing the purpose, inputs and outputs is enough.
- **For each main file:** what it does, where it sits in the process, whether it is safe to rerun, the parts that matter most (with line numbers), and likely defense questions.
- **Safe to rerun.** Never rerun a script that trains, refits or overwrites a frozen file. The full list is in "How the project fits together" below.

## Contents

1. The app, the engine and the project as a whole
2. Part 1: Smart Subject Analyzer
3. Part 2: Generative Engine
4. Part 3: Semantic Curator

## The app, the engine and the project as a whole: code guide

### How the project fits together

1. **Two halves.** The training scripts in `src/` train the models and save them as files in `student/checkpoints/`: weights (`.pt`) and frozen settings (`.json`). The app (`student/app.py`, the course's UI) never trains. It calls `student/engine.py`, and the engine loads those files and runs them. This is called **inference**: using a trained model to make a prediction.
2. **The engine also imports code from `src/`.** For example, it uses `src/nst.py` to paint and `src/models.py` to rebuild the classifier. So the link between the halves is the saved files *plus* the shared code. If you edit `src/nst.py`, you change what the app paints.
3. **Results flow one way.** Experiments write JSON into `reports/`. `src/build_figures.py` and some experiment scripts draw the figures. `src/build_report.py` turns the JSON into `reports/REPORT.md` and `REPORT.html`, and a browser prints the HTML to `REPORT.pdf`.
4. **`run_all.sh` runs in this order:**
   - setup: `tests/smoke_mps.py`
   - part 1: data splits, frozen baseline, Optuna search, the flat and hierarchical retrains, `calibrate_ood`, `analysis_part1` (flat, then `--finetuned analyzer_final` for the hierarchical file)
   - part 2: dev photos, optimiser comparison, style-weight grid, (it stops here only if there is no `style_policy.json`), style classifier, `tune_enhance render --force`, `validate_screening`, `freeze_evidence`, `run_eval20`, `freeze_evidence --verify`, `preference_study build`
   - part 3: `run_feature_b`, `analysis_part3`
   - report: `build_figures`, `build_report`
   - tests: `run_tests.py`
5. **Safe to rerun** (they read, or write only to `/tmp` or the screen): `tests/run_tests.py`, `tests/smoke_mps.py` (may download pretrained weights into the torch cache), `python -m src.freeze_evidence --verify`, `src/split_sheet.py`, and the app itself.
6. **Rerun only on purpose, in a "rebuild" pull request:** `build_report` (it overwrites `REPORT.md` and `REPORT.html`, and see the warning below) and `build_figures` (it overwrites 15 figures and needs torch plus the real `*_test_logits.pt`).
7. **Never rerun:** `./run_all.sh` with no argument or with `part1`, `part2` or `part3`, and every script that trains, refits or freezes: `data_pets`, `train_analyzer`, `tune_analyzer`, `calibrate_ood` (overwrites `ood.json`), `tune_style` (`grid` rewrites frozen evidence, `freeze` overwrites `style_policy.json`), `style_classifier` (overwrites `style_classifier.pt`), `tune_enhance`, `validate_screening`, `compare_optimizers`, `build_dev_content`, `run_eval20`, `run_feature_b` (overwrites `curator.pt`), `preference_study build`, and `freeze_evidence` **without** `--verify` (it overwrites `FREEZE.json`).
8. **Warning about `build_report`:** it changes the date line every time, and without `cover.json` the cover shows a "Not produced yet" line instead of the names and IDs. Only `./run_all.sh report`, `./run_all.sh tests` and `./run_all.sh setup` leave the frozen files alone.

---

### Main file: `student/engine.py`

#### What it does and why it exists

The course gave us `app.py` (the screens and buttons) and an empty class, `ArtEngine`. The app calls the methods of `ArtEngine` and shows whatever dictionary they return. Our job was to fill in those methods.

`engine.py` is the **adapter**: a thin layer that turns "the user pressed a button" into "load this model, run it, and pack the answer the way the app expects". It contains no training. Each method maps to one screen:

| Screen in the app | Engine method | Project part |
|---|---|---|
| Subject | `analyze_subject` | Part 1 |
| Generate, manual weights ticked | `stylize` | Part 2 |
| Generate | `generate(mode="enhanced")`, plus `mode="baseline"` if you tick the comparison box | Part 2 |
| Feature panel B | `match_style` | Part 3 |
| Models tab and the grey line above each tab | `model_card` | all |
| Sidebar | `style_policy`, `describe_device` | Part 2 |

The other features (`encode_image`, `decode_image`, `match_vibe`, `advise_styles`, `custom_feature`) stay as placeholders that raise `NotImplementedError`. The app shows a polite "not implemented" message for those.

#### What it reads

All paths are relative to the repo root.

| File | When it is read | What for |
|---|---|---|
| `materials/styles/manifest.json` | at startup (`__init__`, line 56) | the 20 paintings: file, title, artist, tags |
| `student/checkpoints/style_policy.json` | at startup (line 93) | the frozen Part 2 settings, which fill the sidebar |
| `student/checkpoints/analyzer_final.pt` | at startup by `model_card` (line 220), and again on the first Subject click (line 140) | the Part 1 model and its test scores |
| `student/checkpoints/ood.json` | at startup by `model_card`, and on Subject (line 157) | the "not a pet" rule: score name and threshold |
| `student/checkpoints/style_classifier.pt` | at startup by `model_card` (line 238), and on the first Generate (line 176) | the Part 2 painting/photo classifier |
| `student/checkpoints/curator.pt` | at startup by `model_card` (line 254), and on the first curator search (line 192) | the Part 3 settings and held-out scores |
| `materials/styles/*.jpg` | on the first curator search, via `src/curator.py` line 178 | CLIP turns each painting into a vector at load time |

The VGG-19 and CLIP **pretrained weights** come from the torchvision and open_clip caches, or are downloaded on first use. They are not in the repo.

Words used above:
- **Checkpoint**: a saved model file. It holds the weights plus the settings needed to rebuild the model.
- **Git LFS pointer**: in this repo the `.pt` files are not the weights. They are tiny text stubs that point to the real files stored elsewhere (Git Large File Storage). `git lfs pull` swaps in the real files.

#### The parts that matter most

**1. `__init__` and `_load_style_policy`, lines 53–122: set up, and tell the sidebar our frozen settings.**

- Lines 55–62 read the painting list and fix the folders. Line 64 picks the device: CUDA if present, else Apple's GPU (**MPS**, Metal Performance Shaders), else the CPU (`src/device.py`).
- Lines 65–74 set every model to `None`. Nothing heavy is loaded yet.
- `_load_style_policy` reads `style_policy.json` and copies the frozen baseline into a plain dictionary: 300 Adam steps, 384 px, content weight 1, style weight 1e6, content layer conv4_2. The app's sidebar reads this dictionary for its default values (`app.py` lines 395–425).
- Line 119 sets `uses_search: True` and line 120 sets `trials` to the number of candidates (9). Because of this, the app shows a "Search trials" slider and passes `trials=` to `generate`.
- **Why:** the app's defaults should *be* the frozen baseline, so a user who changes nothing gets exactly the frozen procedure. If the file is missing, a placeholder (lines 95–102) keeps the sidebar working.

**2. The lazy properties, lines 124–200: load each model only when it is first needed.**

- A `@property` is a method that you read like a variable. Each one checks "is the model still `None`?". If it is, it loads the model once and keeps it.
- `analyzer` (lines 135–151) rebuilds the network from the settings saved inside the checkpoint (backbone, hierarchical, unfreeze, dropout), loads the weights, moves the model to the device and calls `.eval()`. `.eval()` switches off dropout and freezes the BatchNorm statistics, as taught in the course.
- `transfer` (163–169) builds the VGG-19 style-transfer engine. `scorer` (171–177) loads the style classifier. `enhancer` (179–185) combines the two with the frozen policy. `curator` (187–200) loads CLIP and the chosen Part 3 settings.
- **Why:** loading VGG-19, CLIP and two ResNets at once is slow, so each tab should pay only for what it uses.
- **Not fully true in practice:** `model_card` (part 6) reads three checkpoint files on the first page load. The baseline and the fallback paint through `_baseline` (part 5), so they never load the style classifier.

**3. `analyze_subject` and `_ood_score`, lines 269–359: classify a photo, or refuse it.**

- Lines 278–282 apply the same evaluation transform as in training (resize, centre-crop 224, normalise) and run the model without gradients.
- Line 283 turns the 37 breed **logits** (raw scores) into probabilities with softmax, as in lecture 1:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{37} e^{z_j}}
$$

  Here the z values are the 37 logits and p is the probability of breed k. The predicted breed is the one with the largest p.
- Lines 287–293 compute the species. The final model has its own species head, so the species comes from that head.
- Lines 301–324 handle **open-set rejection**: refusing a photo that is not one of the 37 classes. `ood.json` says which score to use and the threshold. The saved choice is the **max-logit** score: the largest raw score before softmax.

$$
s = \max_{k} z_k
$$

  If s is below the threshold, the photo is refused:

$$
s < 2.982 \;\Rightarrow\; \text{"not a cat or dog"}
$$

  The threshold was picked on validation photos so that about 95% of real pets pass (`ood.json` key `target_tpr`). **TPR** (true-positive rate) is the share of real pets accepted. **FPR** (false-positive rate) is the share of non-pets wrongly accepted.
- `_ood_score` (338–359) can compute five scores. It must match `src/calibrate_ood.py` exactly, or the threshold would mean nothing, and a test checks this (`run_tests.py` line 270).
- Lines 326–336 return the label, the confidence, a two-level `hierarchy` (species, then breed) and the top-5 breeds.
- **Why:** an app that accepts any upload should not call a waterfall a Sphynx cat. This is the Part 1 extension, as the user sees it.

**4. `stylize`, lines 363–392: one paint with exactly the weights the user typed.**

- It copies the frozen baseline (`policy.baseline.replace(...)`) and changes only the steps, size and the two weights from the sidebar. Then `self.transfer.paint` runs Gatys style transfer.
- **Gatys style transfer** starts from the photo and changes its *pixels* (not any network weights) with Adam. The goal is that VGG-19 sees the photo's content in layer conv4_2 and the painting's textures in five style layers. The texture is compared with **Gram matrices**: correlations between feature channels.

$$
L = w_c \, L_{\text{content}} + w_s \, L_{\text{style}}
$$

  The first weight is the content weight and the second is the style weight, both from the sidebar.
- **Why:** the assignment requires a manual mode for tuning by eye, with no search. The baseline itself was chosen by visual inspection of the development sweep (`python -m src.tune_style grid`, strips in `reports/figures/style_grid/`; recorded in `style_policy.json` → `notes.baseline_selection`) (R-04).

**5. `generate`, `_style_file_for` and `_baseline`, lines 394–466: the Generate button.**

- Lines 406–410 take the frozen baseline. Steps and size come from the sidebar, which defaults to the frozen values.
- Line 411 looks up the painting's file name. The app passes the painting's *title*, but the style classifier knows paintings by *file name*, so `_style_file_for` (451–458) maps the title back.
- `mode="baseline"` (434–436) paints once with the frozen settings, through `_baseline` (460–466). `_baseline` calls `self.transfer.paint` directly: the same image as `Enhancer.baseline_paint`, but it does not build the enhancer, so it needs no style classifier.
- `mode="enhanced"` (438–446) runs the **classifier-guided candidate search** in `src/enhance.py`. There are 9 candidates: the style weight times 0.25, 1 or 4, combined with three ways to weight the style layers (uniform, fine, coarse). Each candidate is painted in full and scored, and the best score wins:

$$
J = \log p(\text{target painting} \mid \text{output}) + 16 \cdot \text{SSIM}(\text{output}, \text{photo})
$$

  The first term is the style classifier's probability that the output comes from the chosen painting. **SSIM** (structural similarity) measures how much of the photo's structure survives, from 0 to 1. The number 16 is `mu_ssim` in `style_policy.json`.
- Lines 447–449 are the **fallback**: if the search raises any error (including a style classifier that is missing or an LFS pointer), the engine paints the plain baseline through `_baseline` and sets `mode="baseline_fallback"` and `fallback_reason`. Only if that paint also fails does the app show the error.
- `packed` (413–432) gives both modes the same dictionary shape, which is the shape the app expects. Its `seconds` is the whole time the user waited: for enhanced mode the whole 9-paint search (`search_seconds`), not the winning candidate's single paint; `paint_seconds` keeps the single paint.
- **Why:** the assignment says that only automatic, pre-fixed choices may vary per image. The candidate set, the 16 and the tie-break are all fixed in `style_policy.json`.

**6. `model_card`, lines 209–265, and `match_style`, lines 472–492: what the app says is running, and Part 3.**

- `model_card` builds three sentences (subject, style, features) from what is saved *inside* the checkpoints and `ood.json`: test top-1 and macro-F1, the open-set rule (the max breed logit and its threshold), the classifier's validation accuracy, the frozen procedure (steps, size, trials; other sidebar values run a variant we did not evaluate), and **nDCG@5** on the held-out `final` split (`curator.pt` stores it under `test_metrics`). nDCG@5 is a ranking score from 0 to 1 that rewards putting the relevant paintings in the top 5. It is cached (`self._card`), because Streamlit reruns the whole page after every click.
- `match_style` gives the curator the user's text and returns the top 5 paintings with their scores. The app then lets the user pick one and paint it through the normal Generate path.
- **Why:** the Models tab proves which files are really running. Feature B is our Part 3 choice.

#### Known display bugs

All of these are in `engine.py`. `app.py` must stay unmodified.

Fixed in R-28: the rejection rule is now called the max breed logit (it said "MSP"), a refused photo shows the real TPR and FPR from `ood.json` (it showed "nan%"), the enhanced result's `seconds` is the whole search (it was one paint), and the CLIP model is named `ViT-B-32-quickgelu` (OpenAI weights).

1. **The trials slider goes to 50, but there are only 9 candidates.** Any value above 9 silently runs 9 (`enhance.py` lines 223–224). The Models tab's style line now says which values are the frozen procedure.

Not display bugs, but worth knowing:
- **An LFS pointer crashes the whole app at startup.** `app.py` line 685 calls `model_card()` outside the app's error guard, and `model_card` uses `torch.load` on any `.pt` file that exists. A pointer is a small text file, so `torch.load` fails and the page does not draw.
- **The curator gets both saved learned rankers** (lines 194–196): `head` and `fusion` go to `Curator`, so the app could run either one. The chosen setting uses neither (`feature_b_results.json`, `chosen.use_head` and `chosen.use_fusion` = false). Before R-58 only `head` was passed.

#### Likely defense questions

1. *"What happens, step by step, when I press Generate, and what if the search fails?"* See `engine.py` lines 394–466 and `src/enhance.py` lines 202–288. Know the 9 candidates, the score, and that the fallback needs no style classifier.
2. *"How does the app decide a photo is not a pet, and why is the threshold 2.98 and not a probability?"* See `engine.py` lines 301–359, `student/checkpoints/ood.json` and `src/calibrate_ood.py` line 268. The score is the max logit, not a probability.
3. *"Which files does the app need, and how do you know they are the frozen ones?"* See `engine.py` lines 56, 93, 140, 157, 176, 192 and `reports/FREEZE_after_review_fixes.json`. `python -m src.freeze_evidence --verify` compares the files with `FREEZE.json`, and three files differ from it today.

---

### Other files

**`student/app.py`.** This is the course's Streamlit UI. **Streamlit** is a Python library that draws a web page from a script. It is byte-identical to the starter's `student/app.py` (same SHA-1, `0140d8f0…`). It reads the engine's return dictionaries and the photos in `materials/content/`, and writes nothing except downloads the user asks for. It is safe to run with `python -m streamlit run student/app.py`, but it needs the real `.pt` files (see the LFS bug above).

**`src/build_report.py`.** It reads `reports/*.json` (and, for the Optuna trials' early-stopping patience, which no JSON records, the `suggest()` call in `src/tune_analyzer.py`) and writes `reports/REPORT.md` and `reports/REPORT.html` (figures embedded). Several numbers are typed into its text rather than read from JSON (for example lines 1003 and 1124). §2.2's development-set counts are read from `style_baseline_grid.json`, the `WANTED` list in `src/build_dev_content.py` (parsed with `ast`) and the gallery manifest, and the photo sizes from `eval/content20_manifest.json`. §2.2 also shows one style-weight strip, `reports/figures/style_grid/strip_dev_church__cezanne-bay-of-marseille_adam.jpg` (R-04), and its weights and the chosen weight are read from `style_baseline_grid.json` and `style_policy.json`. The report no longer reads `optimizer_comparison.json` (its optimiser section was cut on 18 December); the Adam learning rate in §2.2's settings table is read from `src/nst.py`. `pow10()` prints a power of ten as 10⁶. §2.5's opening sentence (the photos are our own, used with consent) reads the photo count from `eval/content20_manifest.json` (R-27). The rankers' training settings in §3.2 are read from the default arguments of `train_fusion` and `train_head` in `src/curator.py` (parsed with `ast`, so no torch is needed). The cover's names, IDs, Moodle group and submission date come from `cover.json` in the repo root, which is git-ignored (`read_cover`; the template is `cover.example.json`, R-09). If that file is missing or still holds the template's `<…>` placeholders, the cover prints a "Not produced yet" line instead, so the rebuild check flags it. The "What we reused and what we built" table and the AI-use sentence are written by `reuse_table`, called at the end of `part0`; `gallery` counts the paintings per artist and their years from `materials/styles/manifest.json` for that table and §3.1; the reference list is `REFERENCES`, printed by `references` after the appendix (R-10). §2.4's λ and μ sentences are computed at build time (R-03): the multiplier counts from `enhance_tuning.json` → `lambda_selection`, and the μ check by recomputing log p(target) + μ·SSIM over `enhance_tuning.json` → `pairs` for whole-number μ from 0 to 32 (μ itself from `style_policy.json`), compared with the reference picks in `reports/human_candidate_picks.json`; the chance tail uses `math.comb`. Rerun it only in the rebuild pull request. It always changes the date line. Since R-30 the W&B paragraph gives no run count and no longer reads `wandb/`.

**`src/build_figures.py`.** It reads the result JSON and also `student/checkpoints/*_test_logits.pt` (with torch). It writes 15 PNG figures into `reports/figures/`. The other figures come from `compare_optimizers`, `tune_style`, `tune_enhance` and `run_eval20`. It is rerunnable only with torch and the real weights, and it overwrites those 15 files. A failing figure prints `!!` and the old file stays. In `part2_enhancement_failures.png` the dotted line is the number of different multipliers in `reports/human_candidate_picks.json`, labelled "reference picks" (R-03); the PNG in the repo keeps its old label until the next rebuild. The per-class and confusion figures (`per_class_delta`) compare the frozen baseline with the flat fine-tuned model (`analyzer_finetune_test_logits.pt`), the model in the §1.3 table; before R-21 they read the hierarchical model's logits, and the PNGs in the repo still show that until the rebuild.

**`src/split_sheet.py`.** It reads one wide candidate-sheet JPEG and cuts it into overlapping pieces, so you can judge brushwork at full size. It writes only to `/tmp/sheet_pieces`. Safe.

**`tests/run_tests.py`.** It holds 49 tests in six groups (math, nst, data, model, engine, app) and needs no pytest. It reads the code, the checkpoints, `data/` and `eval/content20/`, skips tests whose files are missing (`_have`, lines 48–54, also treats a Git LFS pointer as missing), and writes nothing to the repo. Without `data/pets_splits.json`, `recorded_stats_match_the_actual_splits` now skips instead of recomputing the split and writing a new split file. Safe, but without the real weights and data most tests SKIP. The "evaluation photos are never training data" test checks a different 40-photo sample, not the real training negatives.

**`tests/smoke_mps.py`.** It runs 9 quick checks that the Apple GPU (MPS) can do what the project needs: ResNet and VGG-19 forward and backward, hooks, the Gram gradient reaching the pixels, L-BFGS and Adam on pixels, float64 behaviour, CLIP, and one timing. It writes nothing to the repo, but it may download pretrained weights. Safe.

**`run_all.sh`.** It runs the whole pipeline in the order given at the top, using `./.venv/bin/python`. A section name (`setup`, `part1`, `part2`, `part3`, `report`, `tests`) runs one part. Only `setup`, `report` and `tests` are safe. The others retrain and overwrite the frozen files, so since R-25 they refuse to run (lines 27–32) once `student/checkpoints/style_policy.json` exists, unless `ALLOW_RETRAIN=1` is set. It does not run `tune_style freeze` or `tune_enhance select`, which are separate steps; they are listed as commented lines (88 and 103). README and `notebooks/README.md` list the same run order (R-44).

**`requirements.txt`.** It is identical to the starter's: 14 unpinned packages. It omits `scipy`, which three scripts import, and which only arrives as a scikit-learn dependency. It does not list the torch version. README says PyTorch 2.15, but nothing in the repo records it, and the course environment pins 2.14.1.

---

### Where `EXPLAINER.md` is wrong about how the code fits together

1. **Line 85, "Nothing in `src/` is imported by the running app."** False. `engine.py` imports `src.device` at load, and later `src.enhance`, `src.models`, `src.nst`, `src.style_classifier`, `src.curator` and `src.data_pets`. Line 87's "the entire interface" is therefore false too. The diagram on line 109 even says "imports".
2. **Line 129, `data_pets.py` and `style_classifier.py` are "Library … no side effects".** Importing them has no side effects. But running them writes the splits (`data_pets`) or retrains and overwrites `style_classifier.pt` (`style_classifier`).
3. **Lines 133–135: no number in the report is typed into the text, and the report changes automatically.** False. See `build_report.py` lines 1003 and 1124.
4. **Lines 280–281, "only the classifier loads".** `model_card` reads three checkpoints on the first page load.
5. **Lines 291–293, "The user always gets a picture."** Not if the style classifier cannot load.
6. **Line 297, "no pytest (not in the course environment)".** pytest is in the course environment file.
7. **Line 326, `curator.pt` holds "CLIP gallery embeddings".** It does not. They are recomputed from the images every time the curator loads.
8. **Line 372, after the review fixes "every artefact Part 2 depends on is byte-identical".** `src/metrics_style.py` changed, and it contains the SSIM used inside the enhancement score.
9. **Line 385, all figures come from `build_figures.py`.** Four groups of figures come from experiment scripts.
10. **Lines 391 and 543.** The 20 photos are read by more than `run_eval20.py`: `calibrate_ood.py` scores them. They were not "git-ignored" in the draft, only uncommitted; R-26 added `eval/content20/` to `.gitignore`. And `METRIC_BETTER` is not a list of metrics "outside the objective", because SSIM is in both.

---

## Part 1 — Smart Subject Analyzer: code guide

### The big picture first

Part 1 is a photo classifier for 37 cat and dog breeds. The data is Oxford-IIIT Pet: about 7,400 photos, each labelled with a breed and a species (cat or dog).

The assignment asks for two models built on the same pretrained network:

- a **baseline**, where the pretrained network is frozen and only a small new output layer learns;
- a **fine-tuned** model, where part of the pretrained network learns too.

Both are compared on the same test photos. On top of that comes an **extension**: the model also predicts the species, and it can say "this is not a pet at all".

Some words used everywhere below:

- **Backbone**: the big pretrained network (here ResNet-18, trained on ImageNet). It turns a photo into 512 numbers, called **features**.
- **Head**: the small layer on top of the backbone that turns the 512 features into one score per class.
- **Logit**: the raw score the head gives each class, before softmax.
- **Softmax**: turns the logits into probabilities that add up to 1.
- **Checkpoint**: a saved model file (`.pt`). It holds the weights (the `state_dict`) and the settings used to build the model.
- **Validation set**: photos used to make choices (settings, thresholds). **Test set**: photos used only to report the final score.

The order the scripts run in (from `run_all.sh` lines 41–66):

```
data_pets.py        → builds the splits and the dataset statistics
train_analyzer.py   → frozen baseline
tune_analyzer.py    → Optuna search (30 trials)
tune_analyzer.py    → retrain the best settings, flat (analyzer_finetune)
tune_analyzer.py    → retrain the best settings + species head (analyzer_final, the app's model)
calibrate_ood.py    → choose the "not a pet" rule
analysis_part1.py   → statistics for the report (run twice: flat, then hierarchical)
```

**A warning before you rerun anything.** The `.pt` files in the repo are Git LFS pointers (small text stubs), not real weights. `data/` and `wandb/` are not in the repo. Most scripts below cannot run on a fresh clone. Several of them would overwrite frozen files if they did run.

---

### Main file 1: `src/models.py`

#### What it does and why it exists

It defines one class, `Analyzer`: a ResNet backbone plus one or two heads. One setting, `unfreeze`, decides how much of the backbone may learn: 0 for the baseline, 1 or 2 for fine-tuning. Every other Part 1 script, and the app, builds its model from this class. That way all models share exactly the same structure.

#### Where it sits in the process

- **Reads:** nothing from disk. torchvision downloads the ImageNet weights the first time a model is built, if they are not cached.
- **Writes:** nothing.
- **Run by:** no script runs it directly. It is imported by `train_analyzer.py`, `calibrate_ood.py`, `student/engine.py` and `tests/run_tests.py`.

#### Safe to rerun?

**Yes.** It only defines a class and writes no file. The one catch is that building a model may download the ImageNet weights.

#### The parts that matter most

**1. The backbone and heads: `__init__` and `_make_head`, lines 17–63.**

- Line 41 loads ResNet-18 with ImageNet weights.
- Line 47 replaces ResNet's own 1000-class output layer (`fc`) with `nn.Identity()`, a layer that passes its input through unchanged. So the backbone now outputs the 512 features.
- `_make_head` (lines 57–63) builds the new head: dropout, then one linear layer from 512 to 37. If `head_hidden` is 256, it adds a hidden layer; Optuna chose 0, so the final model has no hidden layer.
- If `hierarchical=True`, a second head of the same shape predicts the species (2 outputs) from the same 512 features (lines 51–53).

*Why:* only the head depends on the number of classes, so a new task needs only a new head. The breed head has this many trainable numbers:

$$
512 \cdot 37 + 37 = 18{,}981
$$

That is 512 weights for each of the 37 breeds, plus one bias per breed.

*Course:* Lecture 5 (CNN Architectures) §8 "Transfer learning and finetuning", and Tutorial 6 (the same `fc` replacement, on the same dataset). Dropout: Lecture 2 §4 and Tutorial 4. The **species head is not from the course**. It is a second output layer that reads the same features and is trained with its own loss. The idea is that one shared backbone can serve two related questions at once.

**2. Freezing: `set_unfreeze`, lines 67–76, and the stage list at line 23.**

- First, every backbone weight gets `requires_grad = False`, so no gradient is computed for it and the optimiser never changes it.
- Then the last `unfreeze` stages in `RESNET_STAGES = ["layer4", "layer3", "layer2", "layer1"]` are switched back on.
- `unfreeze=1` trains only `layer4`, the last residual stage. `unfreeze=2` adds `layer3`.

*Why the last stages:* early layers learn generic things like edges and colours, and late layers learn task-specific shapes. So the late layers are the ones worth adapting. Unfreezing `layer4` alone adds about 8.4 million trainable numbers, against about 19 thousand for the head.

*Course:* Lecture 5 §8 ("early layers are generic, late layers are specific"; "freeze them"). ResNet's four stages: Lecture 5 §4 and Tutorial 6.

**3. Keeping frozen BatchNorm frozen: the `train()` override, lines 78–95.**

**BatchNorm** normalises each channel with a mean and variance. In training mode it updates a running average of these statistics from every batch. In eval mode it only uses the saved averages.

Calling `model.train()` normally switches *every* layer to training mode. So a "frozen" backbone would still change its BatchNorm statistics to fit the pet photos. This override puts the BatchNorm layers of all frozen stages (plus the stem, `conv1`/`bn1`) back into eval mode. For the baseline (`unfreeze == 0`), it puts the whole backbone in eval mode (line 94).

*Why:* without this, the frozen baseline is not really frozen, and the baseline-vs-fine-tuned comparison is unfair. The test at `tests/run_tests.py:613-620` checks it.

*Course:* Lecture 4 (CNNs) §6 "Normalization layers" (running averages at test time), and the Tutorial 6 practical rule "Frozen backbone ⇒ `eval()` mode", in the notes at ch05 §8b.

**4. `features` and `forward`, lines 97–108.**

For the baseline, the backbone runs inside `torch.no_grad()`. No gradient is ever needed there, so this saves memory and time. `forward` returns a dictionary: `"breed"` logits, `"species"` logits (hierarchical only), and the `"features"`.

**5. Two learning rates: `param_groups`, lines 110–120.**

This makes two groups for the optimiser: the heads with `head_lr`, and the unfrozen backbone weights with `backbone_lr`. If no backbone rate is given, it uses one tenth of the head rate.

*Why:* the backbone already holds useful ImageNet knowledge, and a big step would erase it. The new head starts from random numbers and needs bigger steps.

*Course:* Tutorial 6, "two parameter groups in one optimizer", backbone 1e-4 against head 1e-3 (notes ch05 §8b). Lecture 5 §8: "1/10 of the original LR is a good starting point."

#### Likely defense questions

1. *"What exactly is frozen in your baseline, and how do you know BatchNorm did not drift?"* → `set_unfreeze` (lines 67–76), the `train()` override (lines 78–95), and the test at `tests/run_tests.py:613-620`.
2. *"How many parameters does each model train?"* → The head is 18,981; `layer4` adds about 8.4 million. `n_trainable()` (line 122) computes it, and W&B logs it as `n_trainable_params` (`train_analyzer.py:179`).
3. *"Why does the backbone get a smaller learning rate?"* → `param_groups` (lines 110–120); Tutorial 6.

---

### Main file 2: `src/train_analyzer.py`

#### What it does and why it exists

It is the one training loop for every Part 1 model: the baseline, each Optuna trial, and the two retrained finalists. It trains, checks validation after every epoch, keeps the best epoch, and logs everything to W&B. When asked to save, it also scores the test set once and writes the model and its results to disk.

#### Where it sits in the process

- **Reads:** the Oxford-IIIT Pet images and `data/pets_splits.json`, through `data_pets.py`.
- **Writes, only with `--save-as NAME`:** `student/checkpoints/NAME.pt`, `student/checkpoints/NAME_test_logits.pt` and `reports/NAME_result.json` (lines 255–269). It also creates W&B runs in the project `ai-art-studio-analyzer`.
- **Run by:** `run_all.sh` line 46 for the baseline:

  ```
  python -m src.train_analyzer --preset baseline --save-as analyzer_baseline
  ```

  `tune_analyzer.py` also calls its `train()` function for every trial and for both retrains.

#### Safe to rerun?

**No.** It trains a new model. It overwrites the checkpoint and the result JSON, and it scores the test set again. For `analyzer_baseline` this replaces the graded baseline, so the report's numbers would change. (`analyzer_final.pt` is in the `FREEZE` records.)

#### The parts that matter most

**1. The settings: `TrainConfig`, lines 36–61, and `PRESETS`, lines 280–289.**

`TrainConfig` is a dataclass: a plain record holding every setting. The whole record is saved into the checkpoint and into W&B, so every run says exactly how it was made.

The baseline preset is a fixed choice, not tuned: head lr 3e-3, 15 epochs, label smoothing 0.05, "standard" augmentation, dropout 0.2. An examiner may ask whether that is fair, since the fine-tuned model got 30 Optuna trials.

**2. The loss and the optimiser, lines 167–171 and 199–203.**

The loss is cross-entropy on the breed. For the hierarchical model, a species cross-entropy is added with weight 0.3 (`species_loss_weight`):

$$
L = \text{CE}(\text{breed logits}, \text{breed}) + 0.3 \cdot \text{CE}(\text{species logits}, \text{species})
$$

In words: the model is punished for a wrong breed, and a little for a wrong species.

**Label smoothing** (line 167) trains toward "mostly the right class, plus a little on the others" instead of 100% on the right class. That discourages over-confidence. It is **not from the course**. Optuna chose 0.0 for the final models, so only the baseline uses it (0.05).

The optimiser is **AdamW**: Adam with weight decay applied directly to the weights. Weight decay is a pull of every weight toward zero, which works against over-fitting.

*Course:* cross-entropy and softmax, Lecture 1 §3; `nn.CrossEntropyLoss` takes raw logits, Tutorial 2; AdamW and weight decay, Tutorial 4 (notes ch03 §5b).

**3. The learning-rate schedule: `_make_scheduler`, lines 135–147.**

For the first epoch the rate climbs from almost 0 up to its full value (**warm-up**). After that it falls along a cosine curve. Let t be the fraction of the post-warm-up steps done so far, from 0 to 1. The multiplier on the learning rate is:

$$
m(t) = \frac{1}{2}\left(1 + \cos(\pi t)\right)
$$

At t = 0 this is 1 (full rate). At t = 1 it is 0. Note that `sched.step()` runs after every **batch** (line 204), not every epoch as in the tutorial. That is why the schedule counts steps.

*Course:* Tutorial 4, "warm-up then cosine" (notes ch03 §5b).

**4. The epoch loop, early stopping and keeping the best epoch, lines 191–245.**

- Each epoch trains on all training batches, then runs `evaluate()` on validation.
- If validation accuracy improves, a copy of all weights is kept (lines 225–228).
- If it does not improve for `patience` epochs in a row, training stops early (lines 229–233).
- At the end, the best copy is loaded back (line 245).

*Why:* the model you keep is the one that did best on validation, not the last one, which may have over-fitted.

*Course:* early stopping and "keep the best snapshot", Lecture 2 §4 and Tutorial 2.

**5. The Optuna hook, lines 235–242.**

During a search, after each epoch the validation accuracy is reported to Optuna (`trial.report`). If Optuna says this trial is doing worse than the median trial at the same epoch, the function raises `TrialPruned` and the trial stops.

*Course:* Optuna's pruner, Tutorial 4.

**6. Test once, and save: `evaluate()` (lines 100–128) and lines 250–272.**

The test set is scored only when `save_as` is given, which never happens inside the Optuna search. `evaluate` computes several metrics:

- **top-1**: the right breed is the top guess;
- **top-5**: the right breed is among the 5 top guesses;
- **macro-F1**: the F1 score averaged over the 37 breeds equally, so a weak breed counts as much as a strong one;
- the species-level numbers.

The raw test logits are saved too, so `analysis_part1.py` can run statistics later without the GPU.

*Course:* top-5 is used in Lecture 5 (the ILSVRC results). **Macro-F1 is not from the course.** It balances precision (how many predictions of a breed are right) and recall (how many photos of a breed are found), then averages over breeds. That way a breed the model handles badly is not hidden by the strong ones.

#### Likely defense questions

1. *"How did you make sure the test set did not influence training?"* → The test is scored only at line 250 (`if save_as`), and Optuna calls with `save_as=None` (`tune_analyzer.py:72`).
2. *"Which epoch's weights did you keep, and why?"* → The best validation epoch, lines 225–228 and 245. For example, the baseline's best was epoch 13 (`analyzer_baseline_result.json` best.epoch).
3. *"Why is the learning rate not constant?"* → `_make_scheduler`, lines 135–147: warm-up, then cosine.

---

### Main file 3: `src/tune_analyzer.py`

#### What it does and why it exists

It runs the Optuna search over the fine-tuning settings that the assignment asks for. Each **trial** is one full fine-tuning run with one set of settings, scored by its best validation accuracy. A second mode, `--retrain-best`, takes the winning settings and trains the final model with them, this time saving it and scoring the test set.

#### Where it sits in the process

- **Reads:** the Optuna study database `data/optuna_analyzer.db` (study name `part1-finetune`, lines 26–27). It is not in the repo.
- **Writes:**
  - the search mode writes `reports/optuna_analyzer.json` (lines 119–138) and adds its trials to the database;
  - `--retrain-best` writes everything `train()` writes. That is `student/checkpoints/analyzer_finetune.pt` (flat), or with `--hierarchical` `student/checkpoints/analyzer_final.pt`, the app's model. The `_test_logits.pt` and `reports/*_result.json` files come with them.
- **Run by:** `run_all.sh` lines 50, 53 and 56:

  ```
  --trials 30 --epochs 12
  --retrain-best --save-as analyzer_finetune
  --retrain-best --hierarchical --save-as analyzer_final
  ```

#### Safe to rerun?

**No.**

- The search uses `load_if_exists=True` (line 97). Running it again adds 30 *more* trials to the old study and overwrites `optuna_analyzer.json`.
- `--retrain-best` retrains and overwrites `analyzer_finetune.pt` or `analyzer_final.pt`. The second is the frozen app model in the `FREEZE` records.

#### The parts that matter most

**1. The search space: `SEARCH_SPACE` and `suggest()`, lines 31–62.**

Nine settings are searched: head lr, backbone lr, batch size, weight decay, dropout, how many stages to unfreeze (1 or 2), label smoothing, augmentation strength, and head size. The learning rates and weight decay are drawn on a **log scale** (`log=True`). That way each power of ten gets the same share of trials.

*Course:* Tutorial 4, "sample α on a log scale", the Optuna vocabulary, and `trial.suggest_float(..., log=True)` (notes ch03 §5b).

**2. The objective: `make_objective`, lines 65–81.**

The objective builds the settings for this trial, calls `train()` with `save_as=None` (no test set, nothing saved), stores the best validation numbers on the trial, and returns the best validation accuracy. Optuna tries to make that number as large as possible.

*Course:* Tutorial 4, "objective returns the metric".

**3. The study: lines 95–100.**

- `direction="maximize"`.
- **TPE sampler** with seed 1337. TPE first tries random settings, then uses past trials to pick promising ones. `multivariate=True` lets it model how the settings work together.
- **Median pruner**: it stops a trial that is worse than the median of earlier trials at the same epoch. It only does this after 5 trials have finished (`n_startup_trials=5`) and after epoch 3 (`n_warmup_steps=3`).

*Course:* Tutorial 4 (TPE, MedianPruner). The tutorial's own search also ended with 17 pruned trials, out of 40.

**4. Retraining the winner: lines 102–114.**

This mode takes `study.best_trial.params` and trains once more with them. It saves the model and scores the test set. Two things to know:

- The retrain uses **18 epochs and patience 6** (`args.epochs + 6`, line 108). The search used 12 epochs and patience 4. So the saved model is a new run, not the trial itself.
- The hierarchical model reuses the *flat* model's best settings. There was no separate search for it.

**5. The summary JSON: lines 119–138.**

It writes the space, the sampler, the pruner, and every trial's state, value and settings. **Known bug:** `n_completed` (line 119) counts trials that have a value. But Optuna also stores a value for pruned trials (their last reported score). So the JSON says 30 completed, while the real count is **13 completed, 17 pruned**. The report and the search-history figure count the `state` fields instead (R-19).

**Also worth knowing:** trials 23, 27 and 29 all tied at the best value, 0.93089 (= 687 of 738 validation photos). Optuna returns the first one, trial 23. The three differ by nothing measurable.

#### Likely defense questions

1. *"What did Optuna search, and what did it pick?"* → `SEARCH_SPACE` (lines 31–41); `optuna_analyzer.json` `best_params`.
2. *"What does the pruner do, and how many trials did it stop?"* → `MedianPruner` (line 99); 17 pruned, 13 completed (count the `state` fields in `optuna_analyzer.json`, not `n_completed`).
3. *"Is your final model the best trial itself?"* → No. It is retrained with 18 epochs (lines 106–113). Its validation score happens to equal the best trial's 93.1%.

---

### Main file 4: `src/calibrate_ood.py`

#### What it does and why it exists

The app accepts any photo, but the classifier only knows 37 breeds. This script chooses a rule for saying "not a pet": compute a confidence score from the model's outputs, and reject the photo if the score is below a threshold. This is called **open-set rejection** or **out-of-distribution (OOD) detection**. "In-distribution" means pet photos like the training data; "out-of-distribution" means anything else. The script compares 5 scores, picks one, sets its threshold, and reports how well the rule works on data it never saw.

#### Where it sits in the process

- **Reads:**
  - `student/checkpoints/analyzer_final.pt`;
  - Oxford-IIIT Pet validation and test photos;
  - `data/places365/` (scene photos);
  - `data/flowers102/` (it **downloads Flowers102** if missing: `download=True`, line 165);
  - `data/dev_content_reserved.json`, to skip Places365 photos used in Part 2;
  - the 20 personal photos in `eval/content20/` (line 256).
- **Writes:** `student/checkpoints/ood.json` (the rule the app reads, lines 267–277) and `reports/ood_calibration.json` (lines 278–293).
- **Run by:** `run_all.sh` line 61, `python -m src.calibrate_ood`. The comment above it (lines 59–60) says the reported run had `data/dev_content_reserved.json` present.

#### Safe to rerun?

**No.** It overwrites `student/checkpoints/ood.json`, a frozen file listed in the `FREEZE` records. It may also download a dataset, and it reads the 20 held-out photos.

#### The parts that matter most

**1. The five scores: `compute_scores`, lines 71–85.**

Higher always means "more like a pet". For one photo, call the 37 breed logits z1, …, z37 and the softmax probabilities p1, …, p37.

- `msp_breed`, the **maximum softmax probability**, is the usual baseline:

$$
\text{MSP} = \max_k p_k
$$

- `maxlogit_breed`, the largest raw logit. **This is the one selected and used by the app.**

$$
\text{MaxLogit} = \max_k z_k
$$

- `energy_breed`, the **negative energy** (Liu et al., 2020). It is a smooth version of the max-logit:

$$
-E = \log \sum_{k=1}^{37} e^{z_k}
$$

- `msp_species`: the top softmax probability of the species head.
- `hierarchy_prod`: MSP times `msp_species`, so both levels must be confident.

*Why max-logit can beat MSP:* softmax only keeps how the logits compare with each other, not how big they are. A waterfall can get one logit slightly larger than the rest, which makes a high MSP, while all its logits are small. Max-logit and energy keep the size of the evidence.

**Not from the course.** The course covers softmax (Lecture 1 §3) but not OOD detection. OOD detection asks whether an input looks like the training data at all. These scores answer it using only the trained classifier's outputs, with no extra training.

Small note: the docstring at line 15 used to say "-logsumexp"; R-48 corrected it to match the code at line 79, which computes +logsumexp. The comment at lines 77–78 explains the code is right.

**2. Measuring a score: `auroc`, lines 88–101.**

**AUROC** is the chance that a random pet photo scores higher than a random non-pet photo:

$$
\text{AUROC} = P(\text{score of a pet} > \text{score of a non-pet})
$$

An AUROC of 1.0 is perfect separation. An AUROC of 0.5 is a coin flip. The code computes it from ranks (the Mann–Whitney formula), giving ties half credit. **Not from the course.** It measures how well a score separates two groups at every possible threshold at once, so it does not depend on one chosen threshold.

**3. Setting the threshold: `threshold_at_tpr` and `rates`, lines 104–117.**

The goal is to keep 95% of real pet photos. This share is the **true positive rate (TPR)**. So the threshold is the lower 5% point of the validation pets' scores:

$$
\text{threshold} = \text{the } 5\% \text{ quantile of the validation pet scores}
$$

A photo is accepted if its score is at least the threshold. The **false positive rate (FPR)** is the share of non-pet photos wrongly accepted. `method="lower"` picks a real score value, so at least 95% of validation pets are kept (95.1% here).

**Not from the course.** It is the standard way to turn a score into a yes/no rule: fix how many good cases you are willing to lose, then see how many bad cases still get through.

**4. The protocol: `main()`, lines 175–248.** Choosing and reporting use separate data.

- **Choosing** (lines 205–223): pet *validation* photos against 1,000 Places365 photos (subset A). The score with the highest AUROC wins (line 220); that was `maxlogit_breed`, 0.990. Its threshold comes from validation.
- **Reporting, once** (lines 225–248): pet *test* photos against a different 1,000 Places365 photos (subset B, line 158) and 500 Flowers102 photos (a source never used for choosing). MSP is also reported at its own threshold, as the baseline.

*Course:* "choose on validation, touch the test set once" is Tutorial 4's rule (notes ch03 §5b). The OOD datasets and scores are not from the course.

**5. The 20 personal photos and the output files, lines 255–293.**

The 20 Part 2 photos are scored *after* the rule is fixed, so they cannot change it. Note that this file reads `eval/content20/`. README's "How the held-out data is protected" lists it among the scripts that open that folder. The print at lines 264–265 used to add a garbled expectation ("expected ~15 of 20 …"); R-48 removed it.

`ood.json` stores the score name, the threshold (2.982) and the rates. **The app reads this file** (`engine.py:154-161`).

#### Likely defense questions

1. *"Why max-logit and not softmax probability?"* → It has the highest AUROC on the selection data (`ood_calibration.json` selection; line 220), and the "size of the evidence" argument above.
2. *"How did you avoid tuning the threshold on the data you report?"* → Choosing uses validation + Places A (lines 205–223). Reporting uses test + Places B + Flowers102 (lines 225–248). The held-out row `baseline_msp_breed_places_subset_b` is the softmax score of the same model, not the frozen baseline; the report and the figure show it as "MSP, same model (Places B)".
3. *"Does the species head help rejection?"* → **Honest answer: not in the shipped rule.** `maxlogit_breed` uses only the breed head, and the two species-based scores had lower AUROC (0.9845 and 0.9885 against 0.9901). Since R-11 the report says so too (the two species-based scores beat softmax but not max-logit); see the claims file, #33 and #58.

---

### Other files in Part 1

**`src/data_pets.py`** builds the splits. It keeps the official test split as it is and takes a 20% validation set out of the official trainval split, class by class. Near-duplicate photos are found with a 64-bit **difference hash** (a fingerprint of brightness changes) and grouped with **union-find** (a fast way to merge items into groups), so a group never spans train and validation. It also defines the train and eval transforms and the data loaders.

- **Reads:** the Oxford-IIIT Pet images in `data/oxford_pet/`.
- **Writes:** `data/pets_splits.json` (whenever it is missing) and, when run as a script, `reports/pets_dataset_stats.json`.
- **Safe to rerun?** **No** as a script. `python -m src.data_pets` forces a rebuild of the split file every model depends on. Importing it is safe once the split file exists.
- **Known gaps:**
  - The bucket shortcut (lines 73–85) can miss pairs at distance 4, and it skips buckets bigger than 400. `src/check_duplicates.py` shows it missed none here (below).
  - Test photos are never hashed against trainval. `src/check_duplicates.py` does that check separately (below).
  - The eval resize is 255 px, not 256 (the report says 255 since R-20).
  - The "light" augmentation used by the final models is crop + flip only (the report says so since R-20).

**`src/check_duplicates.py`** is a read-only check, added in the review (R-23). It hashes all 7,349 images with `data_pets.dhash`, reruns `data_pets.duplicate_groups` on trainval to confirm today's hashes give the recorded 11 groups / 23 images, and then compares **every** pair with no shortcut. Result: the shortcut missed no trainval pair, and 23 test images have a near-identical copy in trainval. From the saved test logits it recomputes each model's test accuracy without those 23 images. Report §1.1 reads its numbers.

- **Reads:** `annotations/{trainval,test}.txt` and `images/` of the official Oxford-IIIT Pet download (`--data`), `reports/pets_dataset_stats.json`, and the three real `*_test_logits.pt` (`--weights`).
- **Writes:** only `reports/duplicates_check.json`.
- **Safe to rerun?** Yes. It trains nothing and changes no split. Run: `python -m src.check_duplicates --data <oxford-iiit-pet folder> --weights <folder with the real logits>`.

**`src/analysis_part1.py`** computes the report's statistics: the McNemar test, per-class changes, the most-confused breed pairs, and the split into breeds that do or do not have an ImageNet class. **McNemar's test is not from the course.** It looks only at the photos where exactly one of the two models is right, and asks whether that split is too lopsided to be chance.

- **Reads:** `student/checkpoints/*_test_logits.pt`, `student/checkpoints/<finetuned>.pt`, i.e. `analyzer_final.pt` in the hierarchical run (`analysis_part1.py:240`), and `data/pets_splits.json`. It does **not** read report JSON.
- **Writes:** `reports/part1_analysis.json`, or the file given with `--out`. Rerun only with `--out` to a new file; the default overwrites `reports/part1_analysis.json`, which is evidence.
- **Safe to rerun?** **Yes.** It is deterministic and rewrites only that report file. It needs the real LFS logits, though.
- **Missing step:** `reports/part1_analysis_hierarchical.json` comes from the same script with `--finetuned analyzer_final --out reports/part1_analysis_hierarchical.json`. `run_all.sh` (line 65), README and `notebooks/README.md` run it after the flat analysis.
- **Fixed mapping:** the ImageNet mapping (lines 40–78) is a fixed, typed list. Be ready to defend Egyptian Mau → "Egyptian cat" and American Pit Bull Terrier → "American Staffordshire terrier".

**`src/device.py`** has three helpers:

- `pick_device` picks CUDA, then Apple's MPS, then CPU;
- `describe` builds the device line shown in the app;
- `seed_everything` seeds the random number generators of Python, NumPy and torch.

It reads and writes no files. **Safe to rerun: yes.**

### Known gaps in Part 1 (open review items)

These are open problems from the review (`review/problems/RANKED.md`). Delete a line once its fix is merged.


---

### Where `EXPLAINER.md` is wrong about these files

| EXPLAINER says | What the code shows |
|---|---|
| "Nothing in `src/` is imported by the running app" (line 85) | `engine.py:138` imports `src.models.Analyzer`. EXPLAINER's own diagram (line 109) says the engine imports `src/`. |
| `data_pets.py` is a library with "no side effects" (line 129) | `build_splits()` writes `data/pets_splits.json` when it is missing (lines 172–176). `run_all.sh` runs the file as a script. |
| `analysis_part1.py` "reads the JSON the experiments wrote" (line 131) | It reads the saved test logits (`.pt`) and `data/pets_splits.json` (lines 144–151). |
| `data_pets.py` "perceptual-hashes every image" (line 148) | Only the trainval images (line 127). Test images are never compared. |
| Data tests protect "duplicate groups intact" (line 303) | `tests/run_tests.py:476-483` only checks two made-up hashes, not the real split. |
| `analyzer_final.pt` gives "a second rejection signal" (line 321) | The rejection score in `ood.json` is `maxlogit_breed`, which uses the breed head only. |
| "cut false accepts from 16.2% to 2.0%" (lines 71–72) | `ood_calibration.json`: 17.0% → 2.1% on held-out data (16.5% → 2.2% on calibration data). |
| "essentially all the improvement is on the 12 breeds ImageNet lacks" (lines 70–71) | 49 of 64 net extra correct photos, which is 77%. |
| no number in the report is typed into the text (line 133) | Part 1 has typed text: the descriptions of the 20 photos (`build_report.py` lines 735–748). |
| Quick reference: threshold via `threshold_at_tpr()` (line 544) | Correct for the threshold. But the *score* is chosen in `main()` at line 220, by the highest AUROC. |

### Final takeaway

- The model code (`models.py`, `train_analyzer.py`) follows the course's transfer-learning recipe closely, and it is sound. Freezing, BatchNorm in eval mode, two learning rates, early stopping and validation-only tuning are all done right.
- The weak spots are in what the report *says*, not in the training. The species head is not used for rejection. The Optuna "completed" count is wrong. "Used once" and "essentially all" are too strong. Learn the honest versions of these before the defense.

---

## Part 2: the Generative Engine (code guide)

> **Blinding note.** This section explains the method and the code only. It says nothing about the results on the 20 final photographs. Those are sealed in `review/claims/part2-eval20-SEALED.md` until the blind rating is done.

### The big picture

Part 2 turns a photo into a painting, using two methods.

1. **The baseline.** Gatys style transfer with one fixed setting. Gatys style transfer is the method from the Style Transfer lecture (course notes Ch5 §9). We start from the photo and change its pixels, step by step, until a frozen image network "sees" the photo's content and the painting's style in it.
2. **The enhancement.** The baseline is painted with 9 different settings. A small trained classifier, plus a structure score, picks the best of the 9. This is the "use a classifier to improve the pipeline" step that the assignment asks for (assignment Part 2.4).

The scripts run in this order (`run_all.sh`, section `part2`, lines 68–119):

1. `build_dev_content`: builds a separate set of development photos.
2. `compare_optimizers`: decides between the Adam and L-BFGS optimisers.
3. `tune_style grid`: renders a sweep of style weights for visual inspection.
4. `tune_style freeze`: writes the chosen settings to `student/checkpoints/style_policy.json`. This step is run **separately**: `run_all.sh` only prints it as a note (lines 77–88) and stops if the file is missing (lines 89–91).
5. `style_classifier`: trains the classifier.
6. `tune_enhance render` and `validate_screening`: the first design's λ and screening tests on the development set (historical; `tune_enhance select` is a separate step).
7. `freeze_evidence`: records file fingerprints before the final run.
8. `run_eval20`: runs both methods on the 20 photos.
9. `freeze_evidence --verify`: checks that nothing changed during the run.
10. `preference_study build`: makes the blinded rating sheets.

#### Words you will need

| Word | Plain meaning |
|---|---|
| **activation / feature map** | The output of one layer of a network for one image. A conv layer outputs C feature maps, one per filter, each H × W in size. |
| **VGG-19** | A 19-layer image classifier trained on ImageNet (lecture Ch5 §2). Here it is used only as a fixed "measuring instrument", never trained. |
| **conv4_2, conv1_1, …** | Names of VGG-19's conv layers: block 4, layer 2, and so on. Early layers see small details; deep layers see bigger shapes. |
| **forward hook** | A small function that PyTorch calls automatically every time a layer runs. We use it to copy the layer's output aside. |
| **Gram matrix** | A C × C table that says how strongly each pair of feature maps fires together, averaged over all positions. It is the "style" summary. |
| **content loss / style loss** | Two error numbers. One measures how far the generated image is from the photo's content; the other, from the painting's style. |
| **style weight** | The number that sets how much the style loss counts compared with the content loss. |
| **optimiser** | The rule that turns gradients into pixel updates. Here: Adam or L-BFGS (lecture Ch3). |
| **development set** | Photos used for tuning, kept apart from the 20 final photos so the final test stays fair. |
| **candidate** | One of the 9 settings the enhancement tries, for example `coarsex4`. |
| **SSIM** | Structural similarity: a 0-to-1 score for how well an image keeps another image's local structure (edges, contrast), computed on brightness only. Not from the course. |
| **softmax / probability** | Turns a classifier's raw scores into probabilities that sum to 1 (lecture Ch2). |
| **freeze / FREEZE record** | Fixing every setting before the final test. The FREEZE JSON files store a SHA-256 fingerprint of each file, so any later change can be detected. |
| **Git LFS pointer** | The `.pt` weight files in this repo are tiny text stubs (a fingerprint and a size), not the real weights. The real weights live on the LFS server. |

---

### Main file 1: `src/nst.py` (the style-transfer engine)

**What it does and why.** It implements Gatys style transfer from scratch. It wraps a frozen VGG-19 with forward hooks, computes the content and style losses, and changes only the pixels of the generated image. Every other Part-2 script and the app call this file to paint.

**Where it sits.**

- **Reads:** the content photo and the painting as PIL images, given by the caller. It also reads VGG-19's ImageNet weights through torchvision (they are downloaded to the torch cache on first use).
- **Writes:** nothing. It returns the image and the losses to the caller.
- **Who runs it:** it is imported by `compare_optimizers.py`, `tune_style.py`, `tune_enhance.py`, `validate_screening.py`, `run_eval20.py`, `metrics_style.py` (for the held-out Gram metric), `enhance.py` and `student/engine.py`. So it is used in every `run_all.sh` Part-2 step from "which optimiser?" on.

**Safe to rerun?** **Yes.** It is a library with no `main` and it writes no files. The only side effect is the one-time VGG-19 weight download.

#### The parts that matter most

**1. The layer map and Gatys' defaults (lines 28–41).**

- `VGG19_LAYERS` turns names like `conv4_2` into positions inside torchvision's `vgg19().features` list. For example, conv1_1 is 0 and conv4_2 is 21.
- The defaults are content layer `conv4_2` and style layers `conv1_1, conv2_1, conv3_1, conv4_1, conv5_1`.
- **Course:** these are exactly Gatys' choices in the Style Transfer lecture. The course's code tutorial uses the same indices (0, 5, 10, 19, and 21 for content). See Ch5 §9.

**2. `load_tensor` (lines 48–66): photo → tensor.**

- It resizes the short side to `size` (384) and keeps the aspect ratio.
- If the long side is more than 1.6 times the short side, it centre-crops the long side down to that limit (lines 63–65).
- It returns a 1 × 3 × H × W tensor with values in [0, 1].
- **Not from the course.** The course tutorial squashes everything to 224 × 224. Here the aspect ratio is kept so that tall phone photos are not distorted, and the 1.6 cap keeps each step's cost bounded.

**3. `gram_matrix` (lines 73–81): the style summary.** Each of the C feature maps (size H × W) is flattened into a row of length H·W. That gives a C × (H·W) matrix F. Then:

$$
G_{ij} = \frac{1}{C\,H\,W}\sum_{k=1}^{H W} F_{ik}\,F_{jk}
$$

In words: entry (i, j) says how often filters i and j fire *together*, summed over all positions. The sum over positions throws away *where* things are. So G keeps texture (which strokes and colours occur together) and loses layout.

- **Course:** Ch5 §9. The lecture's "shuffle the positions and G does not change" example is exactly this property. The course tutorial also divides by d·h·w, as line 81 does.
- **A detail worth knowing.** The style loss later takes the *mean* squared error over the C × C entries (line 249), which divides by C² once more. So, compared with the lecture formula, each layer's error is scaled by a factor that depends on its channel count:

$$
\text{this code's } E_l = \frac{4}{C_l^{2}} \times \text{lecture's } E_l
$$

So a 512-channel layer (conv4_1, conv5_1) is scaled down 64 times more than the 64-channel conv1_1. "Equal" per-layer weights are therefore not equal in effect. An examiner may ask about this.

**4. `VGGFeatures` (lines 88–135): the frozen, hooked network.**

- **Line 97:** load VGG-19 with ImageNet weights.
- **Lines 98–102:** replace every max-pooling layer with average pooling. Gatys suggests this (Ch5 §9, "Average pooling instead of max pooling").
- **Lines 103–104:** keep the network only up to the deepest layer we need, because the rest would be wasted computation. Then `.eval()`.
- **Lines 105–106:** `requires_grad_(False)` on every weight, so the network can never learn. This is the "frozen backbone" from the lecture.
- **Lines 110–114, 118–121:** register a **forward hook** on each named layer. When the image passes through, each hook stores that layer's output in `self._captured`.
- **Lines 123–130:** `forward` normalises with the ImageNet mean and standard deviation (the same normalisation as the course tutorials), runs one pass, and returns the captured outputs as a dictionary. If a hook did not fire, it raises an error.
- **Why hooks.** One forward pass gives every activation we need, without cutting the network into pieces or writing our own layer loop. The assignment requires hooks (assignment Part 2.1). The course tutorial instead loops over `model.features` by index, so the hook mechanism itself is **not from the lectures**. A hook is just a callback that PyTorch runs after a layer computes its output.
- **Subtle point.** The hook sits on the *conv* module. But torchvision's next layer is `ReLU(inplace=True)`, which overwrites that same tensor. So the stored value ends up being the post-ReLU activation, the one Gatys used. The exception is the deepest hooked layer, which has no ReLU after it because of the cut at line 104. This is reasoning from torchvision's definition; it is not tested in the repo.

**5. `StyleTransfer._targets` (lines 198–207): fixed targets, computed once.**

- The photo's conv4_2 activation and the painting's Gram matrices are computed once, under `torch.no_grad()`, and detached.
- **Course:** Ch5 §9, "Compute once (fixed): the content activations of p; the style Gram matrices of a." Only the generated image changes after this.

**6. `StyleTransfer.run` (lines 209–282): the optimisation loop.**

- **Lines 221–227:** the canvas starts as a copy of the photo (`init="content"`). Only the canvas has `requires_grad=True`.
- **Lines 229–236:** the optimiser is Adam (learning rate 0.02) or L-BFGS (one iteration per step, with a strong-Wolfe line search).
- **Lines 241–259:** the `closure` computes the loss and calls `backward()`. The total loss is:

$$
L_{\text{total}} = \alpha \cdot \operatorname{MSE}\big(F^{\text{conv4\_2}}(x),\,F^{\text{conv4\_2}}(p)\big) \;+\; \beta \cdot \sum_{l} w_l \cdot \operatorname{MSE}\big(G^{l}(x),\,G^{l}(a)\big)
$$

  Here x is the canvas, p is the photo and a is the painting. Alpha is `content_weight` (1), beta is `style_weight` (1e6), and the per-layer weights w come from `style_layer_weights`. In words: stay close to the photo's content at conv4_2, and close to the painting's texture statistics at the five style layers.

- **Why a closure.** L-BFGS's line search needs to recompute the loss several times within one step. Adam calls it once. Both accept the same closure.
- **Lines 262–265:** take 300 steps. After each step, clamp the pixels to [0, 1] so the canvas stays a valid image.
- **Course:** Ch5 §9 (the loop: forward, combined loss, backprop to the pixels, update; the ratio of alpha to beta trades content against style). The course tutorial also starts from the content photo and uses Adam. Adam's update rule is in Ch3.

#### Likely defense questions

1. *"How do you make sure VGG does not learn, and what does get gradients?"* → nst.py:104–106 (eval mode, no gradients on weights), 227 (the canvas needs gradients), 234 (the optimiser gets only `[canvas]`). The test `backbone_is_frozen_but_pixels_receive_gradient` (`tests/run_tests.py:325–336`) checks all three: frozen weights, eval mode, and a gradient on the pixels.
2. *"What is a forward hook and why use it?"* → nst.py:110–121 and 123–130. Hooks copy each layer's output in one pass; the assignment requires them.
3. *"Why does a Gram matrix capture style but not layout, and why divide by C·H·W?"* → nst.py:73–81; lecture Ch5 §9 shuffle example. Also know the extra division by C² at line 249.

---

### Main file 2: `src/enhance.py` (the classifier-guided enhancement)

**What it does and why.** It holds the enhancement procedure and the "frozen policy" file format. For one photo and one painting, it paints 9 candidate settings at full quality, scores each with the style classifier plus SSIM, and returns the best. It exists because the assignment asks for a classifier that improves the pipeline. Here the classifier's role is to *rank outputs*, which the assignment lists as an allowed role.

**Where it sits.**

- **Reads:** `student/checkpoints/style_policy.json` (`StylePolicy.load`, lines 144–157). It uses `StyleTransfer` from `nst.py`, `StyleScorer` from `style_classifier.py` and the `ssim` function from `metrics_style.py`.
- **Writes:** `style_policy.json`, but only when `StylePolicy.save` is called (lines 135–142). That happens in `tune_style freeze`, a separate step (the note at `run_all.sh` lines 77–88).
- **Who runs it:** `run_eval20.py` (the "final evaluation" step), `tune_enhance.py`, `validate_screening.py`, and the app's Generate button (`student/engine.py:444`).

**Safe to rerun?** **Yes** for importing it and calling `Enhancer.enhance()`, which only paints and returns. **No** for anything that calls `StylePolicy.save()`, because that overwrites the frozen `style_policy.json`. Note also that `enhance()` gets its SSIM from `metrics_style.py`, which was edited after the freeze. A rerun today is therefore not byte-for-byte the frozen procedure (see `review/claims/part2.md`, E28).

#### The parts that matter most

**1. Read the module docstring with care (lines 1–24): it is out of date.** It still describes the *first* design: a short "screening" run, and a content distance divided by the baseline's. The code and the class docstring (lines 60–84) describe the final design: no screening, and absolute SSIM. If an examiner quotes lines 12–16, explain that they describe the rejected first version.

**2. The candidate grid (lines 46–55).**

- `STYLE_WEIGHT_MULTIPLIERS = (0.25, 1.0, 4.0)` scale the baseline style weight (1e6).
- `LAYER_PROFILES` re-weight the five style layers. `fine` gives more weight to conv1_1 and conv2_1 (small strokes). `coarse` gives more weight to conv4_1 and conv5_1 (bigger shapes). `uniform` is the baseline.
- 3 multipliers × 3 profiles = 9 candidates. The profile weights add up to 5, 5.25 and 5.25, so `fine` and `coarse` are also 5% stronger overall. This known confound is recorded in the tests (tests/run_tests.py:649–657).
- **Course:** Ch5 §9. The per-layer weights are the lecture's w_l, and "matching higher layers reproduces larger structures" is the reason the profiles exist.

**3. `EnhancementPolicy.candidates` (lines 91–117): the 9 settings, in a fixed order.** It builds every (profile, multiplier) pair by copying the baseline config with a new style weight and new layer weights. Then it orders them round-robin: all ×1 first (so the baseline `uniformx1` is first), then ×0.25, then ×4. That way, if the app's slider asks for fewer trials, any prefix still covers all three profiles.

- **Not from the course.** It is a small, fixed grid search, like trying a few fixed hyperparameter values. Being fixed before the test means nothing is chosen per image except which of the 9 wins.

**4. `StylePolicy` (lines 128–157): the frozen settings file.** `save` writes `{"status": "frozen", "baseline": …, "enhancement": …, "notes": …}` to `style_policy.json`. `load` reads it back into a `StyleConfig` and an `EnhancementPolicy`. The app's sidebar defaults also come from this file.

- **Not from the course.** It is the "freeze everything first" contract (assignment Part 2.5) written to disk. Because the settings live in a file, the FREEZE records can fingerprint it.

**5. `Enhancer.enhance` (lines 202–288): the search itself.**

- **Lines 220–228:** read the candidates; load the photo and painting once.
- **Lines 240–259:** for each candidate, run `transfer.run` at the full 300 steps. Then score the output in two ways: the classifier's probability that it is the target painting (`target_prob`, line 244), and SSIM against the resized photo (line 245). Combine them (lines 246–247):

$$
J = \log p(\text{target painting} \mid \text{output}) \;+\; \mu \cdot \operatorname{SSIM}(\text{output},\ \text{photo}), \qquad \mu = 16
$$

  In words: the first term rewards "looks like this painting to the classifier". The second rewards "kept the photo's structure". The log turns small probabilities into a scale that can be added to SSIM. To feel what the weight 16 means: losing 0.1 of SSIM costs

$$
16 \times 0.1 = 1.6 \text{ in } J, \qquad e^{1.6} \approx 5
$$

  so the search accepts that loss only if the target probability rises about five-fold.

- **Lines 261–264:** take the candidate with the highest J (`max` over the trace) and return its image, which is already fully painted. The `trace` (lines 249–259) keeps every candidate's scores, so the choice can be audited.
- **Why two terms.** The classifier alone would reward destroying the photo. The assignment warns that "higher classifier confidence alone doesn't prove better style transfer". The SSIM term is the brake.
- **Not from the course:** SSIM and the scoring rule are new here. Softmax and log-probability are from Ch2.

**6. Leftovers (lines 164–180).** `content_distance` is used only by the old-design scripts (`tune_enhance.py`, `validate_screening.py`). `style_gram_distance` is never called. They are safe to ignore, but don't present them as part of the method.

#### Likely defense questions

1. *"Where does 16 come from?"* → The default at enhance.py:85 and tune_style.py:198. **No script in the repo sweeps it.** See `review/claims/part2.md` R79–R80 for what the saved development data does and does not support. Agree an honest answer as a team before the defense.
2. *"Why not just take the candidate the classifier likes most?"* → enhance.py:246–247 and the class docstring at lines 65–75; the assignment's warning about classifier confidence.
3. *"Why is there no cheap screening stage?"* → enhance.py:76–83; `reports/screening_validation.json`. Short runs and low-resolution runs did not pick the same winner as the full run.

---

### Main file 3: `src/style_classifier.py` (the Part-2 classifier)

**What it does and why.** It trains a 21-class *patch* classifier. A patch is a small cropped piece of an image. The question it answers is: "which of the 20 gallery paintings is this patch from, or is it an ordinary photograph?" At paint time, `StyleScorer` turns this into one number, the probability that a stylised output looks like the target painting. That number is the first term of J in `enhance.py`. The "photograph" class matters: without it, the model could only say which painting is closest, never "no style was applied".

**Where it sits.**

- **Reads:** `materials/styles/*.jpg` and `materials/styles/manifest.json` (the 20 paintings). It also reads Oxford-IIIT Pet *training* images (through `src/data_pets.py`) and Places365 validation scenes from `data/places365`, skipping the indices in `data/dev_content_reserved.json`. It lists `eval/content20/` and `data/dev_content/` only to make sure none of their files is used.
- **Writes:** `student/checkpoints/style_classifier.pt` (weights, class list, crop plan, history) and `reports/style_classifier.json`. With `--wandb`, it also logs to the W&B project `ai-art-studio-analyzer`.
- **Who runs it:** `run_all.sh` line 94, `python -m src.style_classifier --epochs 6 --wandb`. `StyleScorer` is then imported by `enhance.py`, `run_eval20.py`, `tune_enhance.py`, `validate_screening.py` and `student/engine.py`.

**Safe to rerun?** **No** for `python -m src.style_classifier`. It retrains and overwrites the frozen `style_classifier.pt`, whose fingerprint is in every FREEZE record, and the JSON the report cites. **Yes** for importing `StyleScorer`, which only reads the checkpoint. In this clone the `.pt` is an LFS pointer, so it cannot be loaded until the real file is pulled.

#### The parts that matter most

**1. The crop plan and the tile split (lines 123–144).**

- Each painting is cut into a 4 × 4 grid of tiles, and 3 random tiles are set aside for validation (lines 132–134, fixed seed 1337).
- 160 random crops are taken per painting, each 18–45% of the painting's width and height (line 136).
- A crop goes to the validation split if its *centre* falls in a validation tile (lines 141–144).
- **Course link:** the project notes' rule "keep near-duplicates of the same image in the same split" (Part 1 data). This is the same idea applied to crops.
- **Know the weakness.** A tile is 25% of the side, but a crop can be 45%. So training crops centred next to a validation tile spill into it. A simulation of this exact scheme finds about 85% of validation-tile area inside some training crop (`review/claims/part2.md`, R48). The validation accuracy is therefore optimistic, and the report's "never trained on" is wrong.

**2. Where the "photograph" crops come from (lines 81–120, 146–161).**

- 600 Pet training images and 600 Places365 validation scenes, so that "photograph" does not simply mean "animal".
- Line 119 asserts that no evaluation or development photo slipped in. The check compares file paths.
- About 1600 photo crops in total, each 30–80% of the photo. Every 5th photo goes to validation, and all of its crops go with it.
- **Watch out:** the module docstring (lines 27–28) and the JSON text at line 280 say the *development* photos were used. The function says the opposite (lines 84–89, 116–117). Trust the function, and fix the text.
- **Not from the course.** It is an ordinary "negative class" built from two photo sources.

**3. `CropDataset` (lines 169–187): turning a crop into a tensor.**

- Resize to 224 × 224.
- For training only: a random horizontal flip and a mild colour jitter (brightness, contrast and saturation 0.15, hue 0.02).
- Normalise with the ImageNet mean and standard deviation.
- **Course:** data augmentation (flips, colour jitter) in Ch2's regularisation table; ImageNet normalisation in Tutorial 6 / Ch5 §8. Because the colour jitter is mild, the model was never trained to ignore colour.

**4. Model, optimiser and loss (lines 207–210).**

- `Analyzer(backbone="resnet18", unfreeze=1, dropout=0.2)` is the Part-1 model class: an ImageNet ResNet-18 with a new 21-way head, with only the last residual stage (`layer4`) unfrozen.
- **AdamW** with two learning rates: 1e-3 for the head and 1e-4 for the backbone.
- **Cross-entropy** with `label_smoothing=0.05`.
- **Course:** Ch5 §8 and Tutorial 6 (fine-tuning with two parameter groups at exactly 1e-3 and 1e-4; unfreeze one block); AdamW in Ch3; `nn.CrossEntropyLoss` in Ch2.
- **Label smoothing is not from the course.** Instead of a target of 100% on the true class, it uses 95%, spread over the other classes. This stops the model from becoming over-confident, which matters because its probabilities are used as a score.

**5. The training loop and the "best epoch" (lines 228–269).**

- Each epoch trains, then measures validation loss, accuracy and photo recall.
- The weights from the epoch with the best validation accuracy are kept (lines 263–269).
- **Course:** Ch2, "keep the best epoch". Note that there is no separate test split for this classifier. Validation both picks the epoch and reports the accuracy.

**6. `StyleScorer` (lines 295–346): the score used by the enhancement.**

- It takes 5 fixed crops of the output: the centre and the 4 corners, each 55% of the size (lines 315–328). Each crop is resized to 224.
- It averages the 5 softmax outputs (lines 330–333):

$$
p(c \mid \text{image}) = \frac{1}{5}\sum_{v=1}^{5}\operatorname{softmax}\big(z_v\big)_c
$$

  Here z for each view is the classifier's raw scores for that crop, and c is a class. In words: the average belief over five views of the picture.

- `score` (lines 335–346) returns `target_prob` (the painting asked for), `photo_prob`, and `painting_prob` (1 minus `photo_prob`).
- The crops are fixed rather than random, so the same image always gets the same score.
- **Course:** Ch2's table lists "average a fixed set of crops" as the test-time partner of crop augmentation.

#### Likely defense questions

1. *"What does your classifier predict, and on what data?"* → style_classifier.py:5–17 (task), 81–120 (negatives), 123–162 (crop plan). Say Pet training images (plus Places365 scenes when `data/places365` is present; the saved files do not record which), not development photos. The report states the validation split's overlap as a limitation (R-14).
2. *"How do you know the validation accuracy is honest?"* → Lines 132–144. Be ready to admit the overlap (part2.md R48) and that train accuracy reached 1.0 by epoch 3 (`reports/style_classifier.json` → `history`).
3. *"How is one probability for a 384-px painting produced?"* → `StyleScorer._views` and `probabilities`, lines 315–333 (5 fixed crops, average of softmax).

---

### The other Part-2 files (purpose, inputs and outputs only)

**`src/metrics_style.py`** (library). It measures the outputs with quantities the search does not optimise: CLIP similarity to the photo and to the painting, edge IoU, held-out-layer Gram distance, colour earth-mover distance, and total-variation ratio. It also has `ssim()`. Careful: that SSIM *is* used inside the enhancement objective (enhance.py:218), so "outside the objective" is not true for SSIM. It reads images passed in and writes nothing. **Safe:** yes (no `main`). But editing it changes the frozen search.

**`src/compare_optimizers.py`.** It paints 3 development pairs × 3 style weights × {L-BFGS, Adam} and checks whether the style loss falls as the weight rises. It reads `data/dev_content/` and `materials/styles/`, and writes `reports/optimizer_comparison.json` and `reports/figures/optimizer_comparison.jpg`. **Safe:** yes by the rule (no frozen file), but it overwrites evidence the report cites. It also needs torch, `data/` and a long run.

**`src/tune_style.py`.**

- `grid` paints 6 development pairs × 5 style weights. It writes `reports/figures/style_grid/` and *appends* to `reports/style_baseline_grid.json`.
- `remetrics` rewrites that JSON's metrics.
- `freeze` writes `student/checkpoints/style_policy.json`, including the enhancement and its default weight of 16 for SSIM.
- **Safe:** **no.** `freeze` overwrites the frozen policy, and `grid` and `remetrics` change `style_baseline_grid.json`, which the FREEZE records fingerprint.

**`src/tune_enhance.py`.** This is the *old* design's tuning. It paints all 9 candidates at 100 and 300 steps on the 6 development pairs, measures whether the short run predicts the full run, and picks **λ** (lambda, the weight of the old relative content term) using `reports/human_candidate_picks.json`. It writes `reports/enhance_tuning.json` and `reports/figures/candidate_sheets/`. It never chooses the final SSIM weight. **Safe:** **no.** Both `render` and `select` rewrite `enhance_tuning.json`, a FREEZE-tracked file, so since R-44 both refuse to run while that file exists unless `--force` is given (`_refuse_to_overwrite`, lines 61–65, called at the start of `main()` and before `select`). R-44 also fixed the `TypeError` that stopped `render` (line 207 now builds `EnhancementPolicy()`; it used to pass `screen_steps`, which the class no longer has).

**`src/validate_screening.py`.** It tests whether a cheaper "screening" run (full steps at 192 or 256 px) ranks the candidates like the full 384-px run. It reads `reports/enhance_tuning.json` and `data/dev_content/`, and writes `reports/screening_validation.json`. It uses the old λ objective. **Safe:** yes by the rule (no frozen file), but it overwrites cited evidence and needs the real classifier weights.

**`src/run_eval20.py`.** The final evaluation. For each of the 20 photos, it paints the baseline and the enhancement with the frozen policy, measures both with `metrics_style.py`, and runs sign tests. It reads `eval/content20/`, `style_policy.json` and `style_classifier.pt`. It writes `reports/eval20_results.json`, `reports/eval20_pairs/*.json` and `reports/figures/eval20/`. **Safe:** **no.** It is the one-time final run and it rewrites the result files. Cached pairs are reused unless `--force` is given, and `--remetrics` rewrites the metrics.

**`src/preference_study.py`.** **Not used in the report since R-02c (18 December): the study was dropped.** `build` makes 20 blinded sheets (photo, painting, A, B) with exactly 10 baseline-left items, a hidden key, and blank ballots for 2 raters. `score` reads every `ballots/*.csv` and the key and writes `reports/preference_study_results.json`: counts per rater; raw agreement for every pair of raters and their mean; and a **pooled result by item**. For each item and question, the method with more votes (ties ignored) wins the item, and an equal count drops it, so each item counts once in the sign test, however many raters there are. (Before R-02 it compared only the first two raters and added up rater × item answers, which counted an item once per rater.) `build` reads `reports/figures/eval20/`, `eval/content20/` and `reports/eval20_results.json`. **Safe:** `score` yes; `build` is never rerun (it uses a fixed seed and keeps existing ballots, but it rewrites the sheets, the key and the instructions). The instructions it writes now describe the balanced order, not a "coin flip per item".

**`src/freeze_evidence.py`.** Without `--verify`, it writes `reports/FREEZE.json`: a timestamp plus the SHA-256 of 14 listed files. With `--verify`, it compares the current files with that record and exits 1 if any changed. **Safe:** `--verify` is safe (read-only). The plain run is **not**: it overwrites the frozen record. Today `--verify` would report three changed files, and in this clone also the LFS-pointer `.pt` files.

**`src/build_dev_content.py`.** It picks one Places365 validation photo from each of 14 scene categories (seed 1337) and copies them to `data/dev_content/`. It writes `PROVENANCE.json` there and `data/dev_content_reserved.json`, which the classifier uses to avoid these photos. **Safe:** yes in principle (it is deterministic), but it needs the Places365 data locally. Only 6 of the 14 photos are used by any later script.

---

### Known stale comments in frozen files

These files are in the FREEZE records (or are frozen data), so even a comment edit would change their fingerprint. Their wrong text stays unless the row says it was corrected, and this table gives the correct statement.

| Where | What it says | What is true |
|---|---|---|
| `enhance.py:1–24` (module docstring) | The first design: a short screening run, then the score log p − λ · (content distance ÷ the baseline's). | The final design (`EnhancementPolicy`, lines 58–89; `enhance()`, lines 245–247): all 9 candidates are painted at full settings, with no screening, and scored by log p(target painting) + μ · SSIM(output, photo), with μ = 16. |
| `enhance.py:51–54` | Narrower multipliers (half and double) "produced candidates that were hard to tell apart on the development set". | No saved run with 0.5 or 2 exists, so the repo has no evidence for this. |
| `enhance.py:73–74` | Absolute SSIM is said to double agreement with the reference picks of the best candidate (4/6 against a 1/3 chance rate). | 4 of 6 is agreement on the multiplier only; on the exact candidate it is 0 of 6. The report calls them the reference picks in `reports/human_candidate_picks.json` and states the result as a limitation (R-03). |
| `enhance.py:79` | The short run "agreed with the full run's winner on only a third of the pairs". | `reports/enhance_tuning.json` → `screening_validity`: top-1 agreement ranges from 1/6 to 5/6 (mean 0.52) over the 7 λ values. |
| `style_classifier.py:19–25` | A crop takes the split of the tile its centre is in, "so no validation crop region was ever trained on". | **Corrected on 23 December 2026.** Crops are 18–45% of the painting's side and tiles 25%, so training crops centred next to a validation tile overlap it. The same split also chose the best epoch, so the validation accuracy is optimistic (R-14). |
| `style_classifier.py:27–28`, and `:280` (the `negatives` text saved in `reports/style_classifier.json`) | The photograph class is Pet training images plus "Part-2 development photos". | **Corrected on 23 December 2026.** (The saved JSON keeps the old text.) The code (lines 81–120) takes 600 Oxford-IIIT Pet training images and 600 Places365 validation scenes, and skips the development photos by their Places365 index. If `data/places365` was missing at training time, it silently used Pets only (lines 105–106); the saved files do not record which, and the report states this as a limitation (R-14). |
| `metrics_style.py:1–8` | "Every metric here is deliberately disjoint from the objective." | **Corrected on 23 December 2026.** Not SSIM: `ssim()` is inside the final objective (`enhance.py:218`, `245–247`). The other metrics are outside it. |
| `metrics_style.py:78` | SSIM is said to be implemented directly because scikit-image is not allowed. | scikit-image is in the course environment file. SSIM is implemented directly by choice (R-46). |
| `run_eval20.py:44–45` | "Eight different paintings are used." | `ASSIGNMENT` uses 11 different paintings (still at least 5). |
| `nst.py:52–55` | The aspect cap exists because "most of the evaluation photographs are 945x2048". | True (15 of the 20, `eval/content20_manifest.json`). But it shows that the 1.6 cap was set with the final photos' format in mind, one of the choices that took them into account (R-06). |
| `nst.py:154–156` | L-BFGS's "line search stalls at large weights". | The logged losses do not show a stall: at the largest weight L-BFGS's logged content loss is on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs) (`reports/optimizer_comparison.json` → `runs`). The line search was not logged, so the cause is not known (R-39). |
| `eval/feature_b_queries.json` → `about` | All judgments were written "BEFORE any CLIP model was run"; "the test split is touched only for the final reported comparison". | The `final` queries were "written later", after the first run (the same text says so). `test` was scored under the earlier, flawed protocol and again in the saved run. The report states only what the file records (R-05). |
| `student/checkpoints/style_policy.json` → `notes` | `evaluation_content`: the 20 photos were "never used for tuning, classifier training or method development". `baseline_selection`: "chosen by visual inspection". | No model or setting was trained or tuned on the 20 photos, but three choices took them into account: the development scene types (`build_dev_content.py:26`), the aspect cap (`nst.py:52–55`) and the photo–painting pairing (`run_eval20.py:44–47`) (R-06). The report says the weight was chosen by visual inspection of the development sweep (R-04). |

---

### Where `EXPLAINER.md` is wrong about these files

| EXPLAINER says | What the code shows |
|---|---|
| Line 212–215: the 4×4 tile split means "validation crops are from regions never trained on" | Crops are larger than tiles, so training crops cover most of the validation tiles (style_classifier.py:136, 141–144). |
| Line 223: "`tune_enhance.py` fixes μ on the DEV set" | It picks λ for the old relative objective (`enhance_tuning.json` → `chosen_lambda 2.0`). The SSIM weight 16 is a hard-coded default (enhance.py:85, tune_style.py:198). |
| Line 356: `enhance_tuning.json` is "the basis for choosing μ" | The file has no μ, only the λ selection. |
| Line 358: `human_candidate_picks.json` is described as an independent pick | Nothing in the repo records how the picks were made; the report calls them the reference picks (R-03). |
| Line 227: `freeze_evidence.py` hashes "everything" | It hashes 14 listed files (freeze_evidence.py:26–41). `tune_enhance.py`, `human_candidate_picks.json`, `screening_validation.json` and the tests are not included, and there is no git commit. |
| Lines 371–372: after the review "every artefact Part 2 depends on is byte-identical" | `metrics_style.py` changed, and its `ssim()` is inside the enhancement objective (enhance.py:218, 245–247). `FREEZE_after_analysis.json` holds yet another `metrics_style.py` version. |
| Line 355: `style_classifier.json` holds "training data, splits" | It has no split information, and its `negatives` text is wrong (it says development photos). |
| Lines 383–385: all figures come from `build_figures.py` | `style_grid/`, `candidate_sheets/`, `eval20/` and `optimizer_comparison.jpg` are written by `tune_style.py`, `tune_enhance.py`, `run_eval20.py` and `compare_optimizers.py`. |
| Line 391 (and, before R-16, README line 111): the 20 photos are "read by exactly one script" | `preference_study.py:80–82` and `calibrate_ood.py:47` read them too. |

Three code comments are also wrong in the same way:

- `enhance.py:1–24` describes the old design.
- `nst.py:154–156` says L-BFGS "stalls" at large weights. The saved losses show it moved far from the starting photo (`optimizer_comparison.json` → `runs`).
- `compare_optimizers.py:7–10` (docstring) used to give the same "stalls" explanation; R-48 rewrote it. Its `conclusion` string (134–138), saved into `optimizer_comparison.json`, is typed text written whatever the data; the report no longer prints it (its optimiser section was cut on 18 December).

---

## Part 3 — Feature B, the Semantic Curator (`src/curator.py`, `src/run_feature_b.py`)

### The big picture first

The user types a description, such as "a calm sunny park with people relaxing". The app sorts the 20 paintings from best match to worst match. That sorting is called **retrieval**: finding the items that match a request.

The project does this with **CLIP**. CLIP is a pretrained network with two parts, called a **dual encoder**:
- an **image encoder** turns a picture into a list of 512 numbers;
- a **text encoder** turns a sentence into a list of 512 numbers.

Such a list of numbers is called an **embedding**. CLIP was trained so that a picture and a sentence that describes it get embeddings that point in a similar direction. To rank the paintings, we compare the query's embedding with each painting's embedding and sort by the result.

The project compares two things:
- **the baseline**: raw CLIP, with nothing changed;
- **the improvement**: small changes on top of CLIP, measured on queries that were held back.

Course link: the course notes name CLIP only twice. The loss table in ch01 §3 lists it under the InfoNCE loss ("contrastive learning"). The project notes (Part 3, option B) say to use a pretrained CLIP dual encoder. The "embedding output" idea, vectors compared by distance, is in ch01 §3. How CLIP itself works is **not from the course**: it was trained on a very large set of web images and their captions, so that matching image–caption pairs get similar embeddings. We use it as a frozen, ready-made tool, like the frozen pretrained backbone in Part 1 (ch05 §8).

The data:
- **Gallery**: the 20 paintings in `materials/styles/`. `materials/styles/manifest.json` lists each one with its title, artist and a few **curator tags** (short words such as "bedroom", "yellow", "calm").
- **Queries**: `eval/feature_b_queries.json` has 60 text queries. Each one lists the paintings that match it and a **relevance grade** for each: 2 = clearly matches, 1 = partly matches. A painting that is not listed gets 0.
- **Splits**: 20 `dev` queries, used to build and choose the method; 20 `test` and 20 `final` queries, held back for the final comparison. This is the same idea as train / validation / test in ch01 §2.

---

### `src/curator.py`

**What it does and why it exists.** This is the toolbox for Part 3. It wraps CLIP and scores the gallery for one query under a chosen setting. It also computes the ranking metrics, trains the two small learned rankers and runs cross-validation. It exists so that the experiment script and the app (`student/engine.py`) use exactly the same scoring code.

**Where it sits in the process.**
- Reads: `materials/styles/manifest.json` and the image files next to it (`load_gallery`, lines 94–98); `eval/feature_b_queries.json` (`load_queries`, lines 101–102).
- Writes: nothing itself. Line 39 sets the path `student/checkpoints/curator.pt`, but the save happens in `run_feature_b.py`.
- Run by: nobody runs it directly. It is a library (it has no `main`). `run_feature_b.py` imports it (step "Part 3" in `run_all.sh`, line 124), and so does `student/engine.py` (line 190).

**Safe to rerun?** Yes. Importing it trains nothing and writes nothing. Its training functions (`train_fusion`, `train_head`) only run when `run_feature_b.py` calls them. It needs `torch` and `open_clip`.

#### The parts that matter most

**1. The CLIP wrapper and prompt ensembling — `Clip`, lines 59–87; templates at lines 45–52.**

What it does:
- Lines 61–68 load CLIP (`ViT-B-32-quickgelu` with the OpenAI weights, lines 41–42) and put it in `eval()` mode. "ViT-B-32" is the image encoder type: a Vision Transformer that cuts the image into 32×32-pixel patches.
- `embed_images` (70–76) and `embed_texts` (78–82) run the two encoders under `torch.no_grad()`, so no gradients are kept and CLIP's weights never change. Each embedding is then **normalised**: divided by its length, so it becomes a unit vector (length 1).
- `embed_query` (84–87) does **prompt ensembling**. It puts the query into 6 sentence templates, for example "a painting of {q}" and "a post-impressionist oil painting of {q}". It embeds all 6, averages them, and normalises the average again. One of the 6 templates is just the bare query.

For two unit vectors, the dot product equals the **cosine similarity**: the cosine of the angle between them.

$$
\text{sim}(q, x) = \frac{q \cdot x}{\lVert q \rVert \, \lVert x \rVert} = q \cdot x \quad \text{when both have length 1}
$$

In words: 1 means "pointing the same way" (a strong match), 0 means unrelated. Normalising first lets the code use a plain matrix product (`a @ b.t()`, line 197) to get cosines.

The prompt-ensemble query vector is:

$$
q_{\text{ens}} = \text{normalise}\left( \frac{1}{6} \sum_{t=1}^{6} \text{normalise}\big(\text{TextEncoder}(\text{template}_t(\text{query}))\big) \right)
$$

In words: say the request six slightly different ways, then use the average meaning.

Why it is done this way: CLIP learned from captions, and captions often look like "a painting of …". So wrapping the user's words in caption-like sentences may match CLIP's training data better. Averaging should also make the result less dependent on one exact wording.

Course link: cosine similarity and prompt ensembling are **not from the course**.
- *Cosine similarity* measures how similar two vectors are by the angle between them, ignoring their length. It is the standard way to compare CLIP embeddings.
- *Prompt ensembling* averages the embeddings of several phrasings of the same text. It is a cheap trick from the CLIP paper that needs no training.

The averaging idea is close to the "ensembles" remedy in ch01 §2 and the model ensembling in ch05 §5, but here the averaging is over input wordings, not over models.

**2. Scoring the gallery — `Curator.__init__` 172–183, `_weighted` 193–199, `scores` 223–234, `rank` 236–241.**

What it does:
- `__init__` embeds the 20 paintings once and keeps three tables: the image embeddings, the embeddings of a **tag sentence** for each painting, and the embeddings of "title by artist". The tag sentence (`tag_sentence`, 105–107) is the title, the artist and the tags joined into one string, for example "The Bedroom by Vincent van Gogh: bedroom, interior, bright, …". Note: it holds the title and artist too, not only the tags.
- `scores` picks the scoring rule from the `CuratorConfig` (155–166):
  - *baseline*: cosine of the bare query with each image.
  - *prompt ensemble*: the same, with the ensembled query.
  - *tag blend*: a weighted mix of the image score and the tag-sentence score (lines 231–233).
  - *head* or *fusion*: the two learned rankers (parts 4 and 6).
- `rank` sorts the paintings by score, highest first (`torch.argsort`, line 238).

The tag-blend score for painting i, with blend weight w (the frozen choice is 0.1):

$$
s_i = (1 - w)\,\cos(q, \text{image}_i) + w\,\cos(q, \text{tagtext}_i)
$$

In words: 90% "does the picture match the words" plus 10% "do the painting's tags match the words".

Why it is done this way: the images are embedded once at start-up, because CLIP is slow and the gallery never changes. Each query is embedded once and stored (`_query_cache`, 183–191). The tag blend adds text-to-text matching, which is easier for CLIP than text-to-image matching. The cost is a known risk: the queries were written while the tags were visible, so they may share words with the tags (report §3.1; the test of this is not in the report since 18 December).

Course link: mixing two scores with a fixed weight is **not from the course**. It is a weighted average of two similarity scores, and the weight is a hyperparameter. The course idea it uses is that hyperparameters are tuned on validation data (ch01 §2).

**3. Ranking metrics — `dcg` 114–115, `rank_metrics` 118–139, `aggregate` 142–144.**

What it does: given the ranked list for one query and the grades, it computes the metrics below. `aggregate` then takes their plain mean over the queries.
- **P@1**: is the top painting relevant (1 or 0)?
- **P@5**: what fraction of the top 5 are relevant?
- **nDCG@5**, the main metric: rewards putting high-grade paintings near the top.
- **MRR** (mean reciprocal rank): 1 divided by the position of the first relevant painting.
- **AP** (average precision): the precision measured at each relevant painting's position, averaged.
- It also computes R@5 and `top1_grade`, which the report does not show.

nDCG@5 for one query. Let g_k be the grade (2, 1 or 0) of the painting at position k:

$$
\text{DCG@5} = \sum_{k=1}^{5} \frac{g_k}{\log_2(k+1)}
$$

$$
\text{nDCG@5} = \frac{\text{DCG@5 of our ranking}}{\text{DCG@5 of the best possible ranking}}
$$

In words: a relevant painting at position 1 counts fully, at position 2 it counts about 0.63, at position 5 about 0.39. Dividing by the best possible ranking puts the score between 0 and 1, where 1 is a perfect order. This lets queries with many matches and queries with one match be averaged fairly. The code uses the grade itself as the gain (line 115), not the "2 to the power of the grade, minus 1" version some books use.

MRR for one query:

$$
\text{RR} = \frac{1}{\text{position of the first relevant painting}}
$$

In words: 1 if the first result is relevant, 0.5 if the first relevant one is second, and so on.

Why it is done this way: the assignment asks for "relevance judgments", and grades 2/1/0 carry more information than yes/no. nDCG uses the grades; P@k and MRR do not. The 5 matches the app's default `k=5` (`student/engine.py:472`). `tests/run_tests.py` lines 129–154 check these formulas against worked examples.

Course link: **not from the course**. nDCG, MRR and AP are standard ways to score a ranked list, used in search engines. They reward putting the right items near the top, which plain accuracy cannot measure.

**4. The 4-feature fusion ranker — `feature_matrix` 203–219, `_pairs` 259–270, `train_fusion` 273–301.**

What it does:
- For one query, `feature_matrix` builds 4 similarity numbers for each painting: bare query vs image, ensembled query vs image, ensembled query vs tag sentence, and ensembled query vs "title by artist". Each column is then **standardised within the query**: subtract its mean over the 20 paintings and divide by its standard deviation (line 219).
- `_pairs` lists every (query, relevant painting, irrelevant painting) triple.
- `train_fusion` learns 4 weights, one per feature. It starts all of them at 0.5 (line 291) and uses Adam for 400 steps with a **pairwise hinge loss** plus an L2 penalty (line 298).

The fusion score and the loss. For painting i, x_i is its row of 4 standardised features, and w holds the 4 weights:

$$
s_i = w \cdot x_i
$$

$$
L = \frac{1}{|\text{pairs}|} \sum_{(p,\,n)} \max\big(0,\; m - (s_p - s_n)\big) \;+\; \lambda \sum_{j=1}^{4} w_j^2
$$

Here p is a relevant painting, n is an irrelevant one for the same query, the margin m is 0.5, and λ is the weight-decay strength.

In words: for every pair, the relevant painting should beat the irrelevant one by at least the margin. Pairs that already do so add 0 to the loss. The second term keeps the weights small.

Why it is done this way:
- Standardising per query removes each query's overall similarity level. The weights then only learn how to *combine* the evidence, which is realistic with only 4 numbers and 16–20 training queries.
- A pairwise loss fits the task. Only the *order* of the paintings matters, not their exact scores.
- There is no early stopping (docstring, 276–278). Model size is controlled only by λ, and λ is chosen by cross-validation in `run_feature_b.py`.

Course link:
- The loss is the course's **hinge loss** (ch01 §3, "zero once correct by a margin") and is very close to the **triplet loss** (ch01 §3: the anchor must be closer to the positive than to the negative by a margin; "only relative order matters"). Here the query is the anchor, and similarity replaces distance.
- **Weight decay / L2** is ch03 §5b: add λ times the squared weights to the loss.
- **Adam** is ch03 §3.
- Standardising is the "normalize inputs with mean and std" rule from ch02 §5, done per query instead of over the whole dataset.
- Defense point: the code adds L2 to the loss and uses plain Adam. ch03 §3 ("Why AdamW") says this makes the decay uneven and recommends AdamW. With 4 weights it hardly matters, but be ready to say so.

**5. Cross-validation — `cross_validate` 304–343.**

What it does: it shuffles the dev queries with a fixed seed and splits them into 5 **folds** of 4 queries. For each fold, it trains on the other 16 queries (through the `build` function it is given), scores the 4 left-out queries, then restores the old fitted state (lines 323, 332, 336, 338). It returns the mean metric over the 5 folds and the standard deviation of nDCG@5 across folds.

Why it is done this way: with only 20 dev queries, a separate validation split would be tiny. Cross-validation lets every dev query serve as unseen data exactly once. The save-and-restore of `head` and `fusion` stops one fold's trained weights from leaking into the next evaluation. The docstring (312–316) explains this.

**Important limit to understand.** For a setting with nothing to train (baseline, prompt ensemble, each tag weight), `build` does nothing. Then "cross-validation" just scores all 20 dev queries in 5 groups of 4. The mean over 5 equal groups equals the plain mean over all 20 queries. So when `run_feature_b.py` picks the tag weight as the best of 6 such scores, it picks on the same queries it reports. The tag blend's "cross-validated" 0.7893 is therefore an in-sample number (see the claims file, row 30).

Course link: **not from the course** (the notes never mention k-fold). K-fold cross-validation splits the data into k parts and, k times, trains on k−1 parts and scores the remaining one. Averaging those k scores estimates performance on unseen data without giving up a separate validation set. The goal is the course's train / validation / test discipline (ch01 §2): never choose a model by its score on the data it was trained on.

**6. The 512-weight diagonal head — `_weighted` 193–199, `train_head` 346–407.**

What it does: it learns one positive weight for each of CLIP's 512 embedding dimensions. Both the query and the image vectors are multiplied by these weights, normalised again, and compared by cosine. The weights are stored as logs and passed through `exp` (lines 198, 384), so they stay positive. They start at log-weight 0, so every weight starts at 1 and training starts exactly at plain CLIP. Training uses Adam with the pairwise hinge loss (margin 0.05) plus an L2 penalty on the log-weights (line 390). Every 10 epochs it scores the training queries and keeps the best snapshot (394–402).

$$
\text{sim}_w(q, x) = \cos\big(q \odot e^{h},\; x \odot e^{h}\big)
$$

Here h holds the 512 learned log-weights, and the circle-dot sign means element-by-element multiplication.

In words: turn some of CLIP's "meaning directions" up and others down, so that the matching paintings come out on top.

Why it is done this way: it is the smallest change to CLIP's space that can still learn something. In the end it was **rejected**. 512 weights learned from 16–20 queries memorise those queries: nDCG@5 is 0.975 on its own training queries but 0.773 under cross-validation (`reports/feature_b_results.json`, key `grids.diagonal_head_in_sample_vs_cv`). That is textbook **overfitting** (ch01 §2: low training error, high test error).

Course link:
- **Early stopping** is in ch02 §4: keep the snapshot with the best *validation* score. Lines 394–402 keep the best snapshot, but they score the *training* queries. So this is not real early stopping, as the docstring (350–354) now says.
- Hinge/triplet loss: ch01 §3. Adam and L2: ch03 §3 and §5b.

#### Likely defense questions (`curator.py`)

1. *Why do you normalise the embeddings, and what does `a @ b.t()` then compute?* → lines 76, 82, 87 and 197: unit vectors, so the dot product is the cosine similarity.
2. *Walk me through nDCG@5 for one query. Why divide by the ideal DCG?* → `rank_metrics` lines 114–139; the worked-example test in `tests/run_tests.py:129-143`.
3. *How is your ranking loss related to what we learned in class, and why a pairwise loss?* → line 298 / line 390; ch01 §3 hinge and triplet loss; only the order matters.

---

### `src/run_feature_b.py`

**What it does and why it exists.** This is the Part 3 experiment. It scores the baseline and four candidate improvements on the dev queries with 5-fold cross-validation. It picks the best improvement, refits it on all dev queries, and compares it with raw CLIP on the held-out `test` and `final` queries. It also saves the chosen setting for the app.

**Where it sits in the process.**
- Reads: the gallery and the 60 queries (through `curator.py`). It also needs the CLIP weights, which `open_clip` fetches the first time.
- Writes: `reports/feature_b_results.json` (line 219) and `student/checkpoints/curator.pt` (lines 203–217).
- Run by: `run_all.sh part3`, line 124 (`python -m src.run_feature_b`, marked "never rerun" there). After it, line 127 runs `src.analysis_part3`.
- `curator.pt` is read by `student/engine.py:192` (the app's `match_style`) and by `ArtEngine`'s model card (`engine.py:253-264`).

**Safe to rerun? No.**
- It refits the fusion weights and the head.
- It overwrites `student/checkpoints/curator.pt`. That file is recorded with its SHA-256 hash in every `reports/FREEZE*.json`.
- It overwrites `reports/feature_b_results.json`, which the report is built from.
- It scores the held-out `test` and `final` queries again.
- It also needs `torch`, `open_clip` and a download of CLIP's weights.

#### The parts that matter most

**1. Setup and splits — lines 44–71.**
`TAG_GRID` (44) holds the six tag weights to try (0 to 0.5). `DECAY_GRID` (45) holds the five weight-decay values for the fusion ranker. Lines 54–56 split the queries by their `split` field. Line 59 embeds the gallery once. The `setup` block (60–71) records the model, the split sizes and the selection rule into the results JSON.

Why: everything the report says about the setup is written into the JSON by the same run, so the report never types these facts into its text. (The draft's typed "0.729" in §3.3 had no saved source; R-07 replaced it with the saved run's numbers.)

**2. Candidates with no training, and the tag-weight grid — lines 73–96.**
`no_op` (73–74) is a `build` function that does nothing. Lines 77–83 score the baseline and the prompt ensemble. Lines 86–96 score each tag weight and pick the best (`best_tw`, line 92). The winner was 0.1.

Why: this is the "adapting text prompts" and "combining similarity scores" options from the assignment.

Watch out: as explained in `curator.py` part 5, for these settings "CV" is the plain mean over the 20 dev queries. So the tag weight is chosen on the same data it is scored on. Weight 0.0 *is* the prompt ensemble (the JSON entries are identical), so the tag blend can never score below it.

**3. The fusion ranker with weight decay chosen by CV — lines 98–112.**
For each decay value, `build` (103–105) trains `train_fusion` on the 16 training queries of each fold. `cross_validate` then scores the 4 left-out queries. The best decay was 1.0.

Why: here cross-validation is real. The 4 weights are fitted inside each fold and scored outside it, so λ is chosen fairly.

Details to know:
- `decay=decay` in the `def` line (103) freezes the current loop value inside the function. Without it, every `build` would use the last value of the loop.
- The chosen 1.0 is the *largest* value in the grid, and all five scores lie between 0.752 and 0.762. So the grid may be too narrow, and the choice barely matters.

**4. The diagonal head and the overfitting gap — lines 114–143.**
Line 124 cross-validates the 512-weight head (CV nDCG@5 0.773). Lines 130–133 then train it on all 20 dev queries and score those *same* queries (0.975). Both numbers go into `grids.diagonal_head_in_sample_vs_cv`.

Why: it shows the size of the gap between a training score and a validation score. The report says this gap is what fooled an earlier version of the experiment. That earlier run is not saved in the repo.

Course link: overfitting and why validation must be separate from training (ch01 §2).

**5. Choosing and refitting the winner — lines 145–170.**
Line 151 picks the candidate with the highest dev CV nDCG@5, leaving out the baseline (line 150). The result is `ensemble_tag_blend` (0.7893), just ahead of `prompt_ensemble` (0.7818). The fusion weights are then refitted on all dev queries (161), even though fusion was not chosen, so that the ablation can show it.

Why: the choice is made **before** any held-out query is scored (held-out scoring starts at line 173). That is the course rule: "test is used once, for the final unbiased estimate" (ch01 §2).

**6. Held-out evaluation and saving — lines 172–220.**
- For `test` and `final`, lines 176–182 score the baseline and the chosen setting and save the per-query rows.
- Lines 189–201 score *every* candidate on `final`, for the ablation table in report §3.4.
- Lines 204–217 save `curator.pt`. It holds: the head weights (saved even though unused), the fusion weights, the chosen config, the CLIP model names, the painting file list, the feature names, and the dev and held-out metrics. It does **not** hold image embeddings; the app recomputes them when it loads.

Why: the app needs only the config (and weights, if a learned ranker were chosen) to rank exactly as the experiment did.

Fixed latent bug (R-58): `student/engine.py:195-196` used to pass `head` to `Curator` but never `fusion`, so if `fusion_ranker` had been chosen, the app would have crashed with "fusion weights were never fitted" (`curator.py:226`). It now passes both. It never mattered for the submitted app, because the chosen setting uses neither.

#### Likely defense questions (`run_feature_b.py`)

1. *Your tag weight is "selected by cross-validation". Was it really scored on queries it was not chosen on?* → lines 86–96 together with `cross_validate` and `no_op`: no. For no-training settings, the CV mean equals the plain dev mean, so it is an in-sample choice from 6 values.
2. *Why is the head 0.975 on dev but 0.773 under cross-validation, and why does that matter?* → lines 114–143 and the JSON key `grids.diagonal_head_in_sample_vs_cv`: overfitting with 512 weights and 20 queries.
3. *Which setting does the app use, where is it stored, and when was it fixed?* → lines 146–155 (chosen before line 173), lines 203–217 (`curator.pt`), and `student/engine.py:188-198` (loaded on first use).

---

### Other file

**`src/analysis_part3.py`** — It reads `reports/feature_b_results.json`, `eval/feature_b_queries.json` and `materials/styles/manifest.json`, and writes `reports/part3_analysis.json`. It computes **bootstrap** 95% confidence intervals for the per-query difference "improved minus baseline" on each held-out split (lines 51–63). It also splits the queries by whether they share a word with their relevant paintings' tags (lines 114–140), scores each candidate against the baseline on `final` (142–160), splits the tag-word groups and a raw-CLIP median split into the ensembling step and the tag blend's own step (`components_by_query_group_on_final`, 162–187; not in the report since 18 December), and checks whether the two splits' intervals overlap (189–210). It also bootstraps the difference between the two splits' gains directly (`bootstrap_gain_difference`, lines 66–81; unpaired, seed 1337), saved as `cross_split.gain_difference`, because overlapping intervals are a weak test.

A bootstrap resamples the 20 queries with replacement 20,000 times, and the spread of the resampled means gives the interval. This is not from the course; the nearest course idea is the "±0.011 uncertainty with 1,000 validation points" remark in ch03 §5b.

**Safe to rerun: yes.** It uses no torch, trains nothing, uses a fixed seed (1337), and rewrites only `part3_analysis.json`, which is not a FREEZE file. It does need `numpy`.

---

### Where `EXPLAINER.md` is wrong about these files

- **EXPLAINER.md:326** says `curator.pt` holds "CLIP gallery embeddings plus the chosen retrieval configuration". Wrong: no embeddings are saved (`run_feature_b.py:204-217`). The engine recomputes them at load time. The file is only 5,285 bytes (`FREEZE.json`), far too small for 20 vectors of 512 numbers.
- **EXPLAINER.md:252–253** says `run_feature_b.py` "scores the held-out splits once". Wrong: each run scores `final` for all 5 candidates (lines 189–199), and the report says `test` was also scored under the earlier, flawed protocol.
- **EXPLAINER.md:72–73** says "Part 3 worked". Too strong: the gain is −0.012 on `test` and +0.061 on `final`, and both 95% intervals include zero. An earlier report §3.5 (cut on 18 December) blamed most of it on tag-word overlap, but the saved data cannot separate that from query difficulty (R-12).
- **EXPLAINER.md:257–260**: the diagram draws `ArtEngine.match_style()` below `analysis_part3.py`, as if the app used the analysis. It does not; the app reads only `curator.pt`.

Code comments the examiners may read that also disagree with the results:
- `curator.py` lines 8–23 used to call the tag blend "an ablation, not the headline result", the 512-weight head the main improvement, and the test queries "used exactly once". R-48 rewrote that docstring to match the results (the tag blend is the frozen configuration, both trained rankers were rejected, `test` was scored under the earlier protocol), with the same number of lines.
- The `about` text in `eval/feature_b_queries.json` still says the test queries are used "only for the final reported comparison". The report says otherwise. The file is frozen, so the text stays.

### Takeaway

The method is simple and in line with the assignment: frozen CLIP, plus prompt ensembling and a small tag blend, with ranking metrics on held-out queries. The parts to understand deeply are:
- why cosine similarity on unit vectors works;
- how nDCG rewards good order;
- how the pairwise hinge loss links to the course's triplet loss;
- where cross-validation is real (fusion, head) and where it is not (the tag weight).

The weakest points to prepare for are the unsaved "0.729" number, and the tag-word confound argument (not in the report since 18 December). The tag-word split does not isolate the tag blend: prompt ensembling, which never sees the tags, shows the same pattern, and the tag-word queries are also the harder ones for raw CLIP. With 20 queries per split, the data cannot tell a lexical-overlap effect from a difficulty effect (R-12).
