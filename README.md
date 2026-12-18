# AI Art Studio — Introduction to Deep Learning, final project

Backend inference engine for the AI Art Studio app. The Streamlit UI in
`student/app.py` is the one supplied with the assignment and is **unmodified**;
all of the work lives in `student/engine.py` (inference) and `src/` (training,
tuning and evaluation).

| Part | What it is | Where it is trained | Where it runs |
| --- | --- | --- | --- |
| 1 | Smart Subject Analyzer — 37 cat/dog breeds, hierarchical (species → breed) with open-set rejection of non-pets | `src/train_analyzer.py`, `src/tune_analyzer.py`, `src/calibrate_ood.py` | `ArtEngine.analyze_subject` |
| 2 | Generative Engine — Gatys neural style transfer with a classifier-guided enhancement | `src/tune_style.py`, `src/style_classifier.py`, `src/tune_enhance.py` | `ArtEngine.stylize`, `ArtEngine.generate` |
| 3 | Feature **B**, Semantic Curator — CLIP text→painting retrieval with an evaluated improvement | `src/run_feature_b.py` | `ArtEngine.match_style` |

## Quick start

```bash
python -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run student/app.py      # http://localhost:8501
```

The app needs the trained weights in `student/checkpoints/`. They are in the
repo, stored with Git LFS: run `git lfs install`, then `git lfs pull`, to get
them. Without that step the `.pt` files are small pointer files, not the
weights. The settings files the app also needs (`style_policy.json`,
`ood.json`) are ordinary JSON files in the same folder.

## Repository layout

```text
student/
  app.py                   the assignment's UI, unmodified
  engine.py                ArtEngine: all inference, no training
  checkpoints/             trained weights (Git LFS) + frozen settings (.json)
src/
  device.py                device selection, seeding, MPS notes
  data_pets.py             Part 1 data: splits, duplicate grouping, EDA record
  models.py                backbone + head, freezing / unfreezing, hierarchy
  train_analyzer.py        Part 1 training loop with W&B logging
  tune_analyzer.py         Part 1 Optuna search over the fine-tuning space
  calibrate_ood.py         Part 1 extension: open-set rejection calibration
  nst.py                   Part 2 Gatys NST (forward hooks, Gram loss)
  compare_optimizers.py    Part 2 evidence that L-BFGS is not monotonic here
  tune_style.py            Part 2 visual-inspection grid + freezing the baseline
  style_classifier.py      Part 2 classifier: 20 paintings vs photograph
  enhance.py               Part 2 frozen enhancement procedure + style policy
  tune_enhance.py          Part 2 dev-set choice of the objective's weight
  validate_screening.py    Part 2 evidence that no cheap screening stage works
  metrics_style.py         Part 2 image metrics (its SSIM is also used inside the search objective)
  run_eval20.py            Part 2 final evaluation on the 20 personal photos
  preference_study.py      Part 2 blinded 2-rater preference study
  freeze_evidence.py       timestamps + digests of 14 files the eval depends on
  curator.py               Part 3 CLIP retrieval, ranking metrics, ranker fitting
  run_feature_b.py         Part 3 experiment: baseline vs improvement
  build_dev_content.py     builds the Part-2 development content set
  analysis_part1.py        McNemar, per-class deltas, ImageNet-overlap split
  analysis_part3.py        bootstrap intervals + the tag-overlap confound check
  build_figures.py         15 report figures, from the JSON results and saved test logits; the rest come from `compare_optimizers`, `tune_style`, `tune_enhance` and `run_eval20`
  build_report.py          assembles reports/REPORT.md and REPORT.html
  split_sheet.py           cuts wide comparison sheets up for close inspection
eval/
  content20/               the 20 personal evaluation photos (frozen)
  content20_manifest.json  their sizes and SHA-1 digests
  feature_b_queries.json   60 queries with graded relevance
reports/                   every result as JSON, plus figures/
tests/run_tests.py         unit, contract and headless end-to-end tests
data/                      datasets (not in the repo; git-ignored)
```

## Tests

`python tests/run_tests.py` runs without pytest. A full test run needs the
weights, `data/` and `eval/content20/`; without them those tests SKIP (a Git
LFS pointer file counts as a missing weight).

## Reproducing everything

Each step writes its results to `reports/` and its artefacts to
`student/checkpoints/`. W&B: run `wandb login` first, or prefix a command with
`WANDB_MODE=offline` and `wandb sync` later. This is the order `run_all.sh` uses,
and `notebooks/README.md` lists the same.

These commands retrain and overwrite the frozen files. To rebuild only the
report: `./run_all.sh report`.

```bash
# --- setup --------------------------------------------------------------
python tests/smoke_mps.py                                 # environment check

# --- Part 1 -------------------------------------------------------------
python -m src.data_pets                                   # splits + EDA record
python -m src.train_analyzer --preset baseline --save-as analyzer_baseline
python -m src.tune_analyzer --trials 30 --epochs 12       # Optuna search
python -m src.tune_analyzer --retrain-best --save-as analyzer_finetune
python -m src.tune_analyzer --retrain-best --hierarchical --save-as analyzer_final
# calibrate_ood: the reported run had data/dev_content_reserved.json present (built by
# src.build_dev_content); without it a different Places365 subset is drawn.
# It also downloads Flowers102 on the first run.
python -m src.calibrate_ood                               # open-set threshold
python -m src.analysis_part1                              # McNemar, per-class, ImageNet overlap
python -m src.analysis_part1 --finetuned analyzer_final \
        --out reports/part1_analysis_hierarchical.json

# --- Part 2 -------------------------------------------------------------
python -m src.build_dev_content                           # development photos
python -m src.compare_optimizers                          # why Adam, not L-BFGS
python -m src.tune_style grid --metrics                   # visual inspection
python -m src.tune_style freeze --steps 300 --size 384 \
        --style-weight 1e6 --optimizer adam               # chosen by visual inspection of the development sweep
python -m src.style_classifier --epochs 6 --wandb
# first design: λ and screening (historical; overwrites a frozen file).
# tune_enhance refuses to overwrite reports/enhance_tuning.json without --force.
python -m src.tune_enhance render --style-weight 1e6      # all 9 candidates on dev
python -m src.validate_screening                          # can screening be cheap? (no)
python -m src.tune_enhance select                         # picks λ; compares with the reference picks in reports/human_candidate_picks.json
# The final objective's SSIM weight μ = 16 is a fixed setting of tune_style freeze
# (--mu-ssim, default 16); no script here tunes it.
python -m src.freeze_evidence                             # digests, before the 20 photos
python -m src.run_eval20                                  # paints and scores the 20 photos
python -m src.freeze_evidence --verify                    # compares today's files with FREEZE.json
python -m src.preference_study build                      # then rate, then: score

# --- Part 3 -------------------------------------------------------------
python -m src.run_feature_b                               # never rerun: refits curator.pt
python -m src.analysis_part3                              # reads the JSON only; safe

# --- report -------------------------------------------------------------
python -m src.build_figures
python -m src.build_report                                # then open reports/REPORT.html and print to PDF

# --- checks -------------------------------------------------------------
python tests/run_tests.py
```

## How the held-out data is protected

The assignment requires that the 20 final content photos were "never used for
classifier training, tuning, or method development", and that Part 3's
improvement is compared "on held-out queries". Concretely:

* **The 20 photos** live in `eval/content20/` (not in the zip).
  `src/run_eval20.py` paints and scores them. Other code also opens the folder:
  `src/calibrate_ood.py` runs the Part 1 analyzer on them after its score and
  threshold are fixed, and saves the scores in `reports/ood_calibration.json`
  (key `personal_photos`); `src/style_classifier.py` lists them only to check
  that none is a training photo; `src/preference_study.py` builds the rating
  sheets from them after the evaluation; `tests/run_tests.py` checks them
  against the development photos and against a 40-photo sample of the style
  classifier's photo sources. The evaluation ran more than once:
  `reports/FREEZE_before_eval_attempt1.json` records a first attempt, and the
  saved results come from a later run that reused its cached paintings. The
  style-transfer baseline weight was chosen on the development photos; report
  §2.5 states what the saved files show about the enhancement weight μ
  (`mu_ssim`), and §2.3 lists three design choices that took the 20 photos into
  account. With the real weights in
  place, `python -m src.freeze_evidence --verify` currently reports three files
  changed since `FREEZE.json` (`src/metrics_style.py`,
  `src/run_eval20.py`, `student/checkpoints/ood.json`); all three match the
  later record `FREEZE_after_review_fixes.json`.
* **Part 1's test split** (3669 images) is never used for training or tuning.
  It is scored only after a model and its settings are fixed: once for each
  saved model, and by the open-set calibration script for §1.5. Optuna
  optimises validation accuracy only. The open-set threshold is calibrated on
  the validation split against one Places365 subset and reported on the test
  split against a disjoint subset plus Flowers102.
* **Part 3's queries** are split 20 development / 20 test / 20 final. Everything
  with trainable parameters is selected by 5-fold cross-validation *inside* the
  development split. The single tag weight has nothing to train and is picked on
  all 20 dev queries. `reports/feature_b_results.json` records the head's
  in-sample versus cross-validated gap; report §3.3 describes the three splits
  and why `test` is not a clean estimate.

## Environment

Developed on macOS, Apple Silicon (M3 Pro, 36 GB), Python 3.11, PyTorch 2.15
with the **MPS** backend; no CUDA. MPS has no float64, so everything is float32.
`tests/smoke_mps.py` checks every MPS-dependent operation the project needs
(VGG-19 forward hooks, Gram matrices with gradients reaching the input pixels,
LBFGS and Adam on pixels, CLIP encoding) and reports measured step timings.

Only packages from the course environment are used; no extra libraries were
added, which is why the perceptual metrics in `src/metrics_style.py` (SSIM,
Canny edge IoU, colour earth-mover distance) are implemented directly rather
than taken from `scikit-image` or `torchmetrics`.
