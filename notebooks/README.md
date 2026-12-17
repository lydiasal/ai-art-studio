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

`../run_all.sh` runs them in order. Every script writes its results as JSON into
`../reports/`, which is what `src/build_report.py` reads to assemble the report.
Most numbers are read from the JSON results; a few are written into the text of
`src/build_report.py`.
