# notebooks/

This project keeps its training, tuning and evaluation code in `../src/` as
plain `.py` modules rather than notebooks. The assignment allows either
(“Submit … your code as `.py` scripts or `.ipynb` notebooks”), and modules were
chosen because every experiment here is re-run several times and shares code —
the data splits, the style-transfer engine and the metrics are imported by
several scripts, which is awkward to do from notebooks.

The mapping from the suggested notebook order to the modules that do the work:

| suggested notebook | module here |
| --- | --- |
| `01_data_split` | `src/data_pets.py` — splits, duplicate grouping, class distribution |
| `02_analyzer_baseline` | `src/train_analyzer.py --preset baseline` |
| `03_analyzer_finetune` | `src/tune_analyzer.py` (Optuna) then `--retrain-best` |
| `04_extension` | `src/calibrate_ood.py`, `src/analysis_part1.py` |
| `05_style_transfer` | `src/nst.py`, `src/compare_optimizers.py`, `src/tune_style.py` |
| `06_style_classifier` | `src/style_classifier.py`, `src/tune_enhance.py` |
| `07_final_evaluation` | `src/run_eval20.py`, `src/preference_study.py` |
| `08_feature_b` | `src/run_feature_b.py`, `src/analysis_part3.py` |

The run order, from the repository root, is the same as in `../run_all.sh` and
`../README.md`. These commands retrain and overwrite the frozen files. To rebuild
only the report: `./run_all.sh report`.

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
        --style-weight 1e6 --optimizer adam               # chosen by eye
python -m src.style_classifier --epochs 6 --wandb
# first design: λ and screening (historical; overwrites a frozen file).
# tune_enhance refuses to overwrite reports/enhance_tuning.json without --force.
python -m src.tune_enhance render --style-weight 1e6      # all 9 candidates on dev
python -m src.validate_screening                          # can screening be cheap? (no)
python -m src.tune_enhance select                         # picks λ; compares with the reference picks in reports/human_candidate_picks.json
# The final objective's SSIM weight μ = 16 is a fixed setting of tune_style freeze
# (--mu-ssim, default 16); no script here tunes it.
python -m src.freeze_evidence                             # digests, before the 20 photos
python -m src.run_eval20                                  # the 20 photos, once
python -m src.freeze_evidence --verify                    # nothing changed meanwhile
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

`../run_all.sh` runs them in order. Every script writes its results as JSON into
`../reports/`, which is what `src/build_report.py` reads to assemble the report.
Most numbers are read from the JSON results; a few are written into the text of
`src/build_report.py`.
