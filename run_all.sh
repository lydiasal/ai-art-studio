#!/usr/bin/env bash
# Reproduce the whole project, in order. Each step writes its results to reports/
# and its artefacts to student/checkpoints/, so steps can be re-run individually.
#
#   ./run_all.sh            run everything
#   ./run_all.sh part1      run one section (setup | part1 | part2 | part3 | report | tests)
#
# W&B: run `wandb login` first for online logging, or export WANDB_MODE=offline
# and `wandb sync wandb/offline-*` later.
#
# Sections all, part1, part2 and part3 RETRAIN the models and OVERWRITE the frozen files
# (student/checkpoints/, reports/FREEZE.json, the evaluation results). The project is
# frozen, so once student/checkpoints/style_policy.json exists those sections refuse to
# run unless you set ALLOW_RETRAIN=1. The sections that are safe to rerun are `report`
# and `tests`.
#
# Two steps are done outside the script, and it does not wait for them:
#   * choosing the style weight by looking at reports/figures/style_grid/ (part2 stops
#     only if student/checkpoints/style_policy.json does not exist yet)
#   * filling in the blinded preference study ballots (part2 builds them; scoring is a
#     separate command)
set -euo pipefail
cd "$(dirname "$0")"
PY=./.venv/bin/python
SECTION="${1:-all}"

if [[ "$SECTION" =~ ^(all|part1|part2|part3)$ && -f student/checkpoints/style_policy.json \
      && "${ALLOW_RETRAIN:-0}" != 1 ]]; then
  echo "run_all.sh $SECTION retrains the models and overwrites the frozen files."
  echo "Use './run_all.sh report' or './run_all.sh tests', or set ALLOW_RETRAIN=1 if you really mean it."
  exit 1
fi

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

if [[ "$SECTION" == "all" || "$SECTION" == "setup" ]]; then
  step "environment check (MPS capabilities and measured step timings)"
  $PY tests/smoke_mps.py
fi

if [[ "$SECTION" == "all" || "$SECTION" == "part1" ]]; then
  step "Part 1 — data: splits, duplicate grouping, class distribution"
  $PY -m src.data_pets

  step "Part 1 — frozen-backbone baseline"
  $PY -m src.train_analyzer --preset baseline --save-as analyzer_baseline \
      --name part1-baseline-frozen-resnet18

  step "Part 1 — Optuna search over the fine-tuning hyperparameters"
  $PY -m src.tune_analyzer --trials 30 --epochs 12

  step "Part 1 — retrain the best configuration (flat 37-way)"
  $PY -m src.tune_analyzer --retrain-best --save-as analyzer_finetune

  step "Part 1 — retrain the best configuration with the species head (final model)"
  $PY -m src.tune_analyzer --retrain-best --hierarchical --save-as analyzer_final

  step "Part 1 extension — calibrate open-set rejection"
  # The reported run had data/dev_content_reserved.json present (built by src.build_dev_content);
  # without it a different Places365 subset is drawn. Downloads Flowers102 on the first run.
  $PY -m src.calibrate_ood

  step "Part 1 — analysis: McNemar, per-class deltas, ImageNet overlap"
  $PY -m src.analysis_part1
  $PY -m src.analysis_part1 --finetuned analyzer_final --out reports/part1_analysis_hierarchical.json
fi

if [[ "$SECTION" == "all" || "$SECTION" == "part2" ]]; then
  step "Part 2 — build the development content set (Places365 photographs)"
  $PY -m src.build_dev_content

  step "Part 2 — which optimiser? (L-BFGS is not monotonic in the style weight)"
  $PY -m src.compare_optimizers

  step "Part 2 — visual-inspection grid over the style weight"
  $PY -m src.tune_style grid --size 384 --steps 300 --optimizer adam --metrics
  cat <<'NOTE'

  Now LOOK at reports/figures/style_grid/strip_*.jpg and choose the style weight
  that keeps the subject legible while clearly showing the painting's character,
  then freeze it, for example:

      ./.venv/bin/python -m src.tune_style freeze \
          --steps 300 --size 384 --style-weight 1e6 --optimizer adam

NOTE
  # Separate step (run after looking at the strips):
  #   $PY -m src.tune_style freeze --steps 300 --size 384 --style-weight 1e6 --optimizer adam
  if [[ ! -f student/checkpoints/style_policy.json ]]; then
    echo "  (no frozen baseline yet — stopping here)"; exit 0
  fi

  step "Part 2 — train the style classifier (20 paintings vs photograph)"
  $PY -m src.style_classifier --epochs 6 --wandb

  step "Part 2 — first design: λ and screening (historical; overwrites a frozen file)"
  SW=$($PY -c "import json;print(json.load(open('student/checkpoints/style_policy.json'))['baseline']['style_weight'])")
  # tune_enhance refuses to overwrite reports/enhance_tuning.json without --force;
  # ALLOW_RETRAIN=1 was set to get here, so it is passed.
  $PY -m src.tune_enhance render --style-weight "$SW" --force
  $PY -m src.validate_screening
  # Separate step (needs reports/human_candidate_picks.json):
  #   $PY -m src.tune_enhance select --force
  # The final objective's SSIM weight μ = 16 is a fixed setting of tune_style freeze
  # (--mu-ssim, default 16); no script here tunes it.

  step "Part 2 — record what is frozen, before the 20 photographs are touched"
  $PY -m src.freeze_evidence

  step "Part 2 — final evaluation on the 20 personal photographs (runs once)"
  $PY -m src.run_eval20

  step "Part 2 — verify nothing changed during the evaluation"
  $PY -m src.freeze_evidence --verify

  step "Part 2 — build the blinded preference study"
  $PY -m src.preference_study build
  echo "  fill in reports/preference_study/ballots/*.csv, then: $PY -m src.preference_study score"
fi

if [[ "$SECTION" == "all" || "$SECTION" == "part3" ]]; then
  step "Part 3 — Feature B experiment (CLIP retrieval, baseline vs improvement)"
  # never rerun: it refits and overwrites student/checkpoints/curator.pt and the results
  $PY -m src.run_feature_b

  step "Part 3 — bootstrap intervals and the tag-overlap confound check"
  $PY -m src.analysis_part3   # reads the JSON only; safe to rerun
fi

if [[ "$SECTION" == "all" || "$SECTION" == "report" ]]; then
  step "figures"
  $PY -m src.build_figures
  step "report"
  $PY -m src.build_report
  echo "  open reports/REPORT.html and print to PDF"
fi

if [[ "$SECTION" == "all" || "$SECTION" == "tests" ]]; then
  step "tests"
  $PY tests/run_tests.py
fi

step "done"
