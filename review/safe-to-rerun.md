# Which scripts are safe to rerun (written before Stage 3)

The plan's rule: **no retraining**, and never rerun a script that overwrites a frozen file. Before running anything not on this list, read what it writes. After every merge, run `python3 review/checks/frozen_hashes.py verify` (our own fingerprint list, `review/frozen-hashes.json`, recorded 17 December).

## Never rerun

| Script | Why |
|---|---|
| `run_all.sh` with `all`, `part1`, `part2` or `part3` | retrains every model and overwrites the frozen files (R-25) |
| `src.train_analyzer`, `src.tune_analyzer` | train Part 1 models; overwrite `analyzer_*.pt` and their results |
| `src.data_pets` (run as a script) | rewrites `data/pets_splits.json` with `force=True` and the stats file |
| `src.calibrate_ood` | rewrites `student/checkpoints/ood.json` (the threshold) |
| `src.build_dev_content` | rebuilds the development set |
| `src.compare_optimizers` | reruns the optimiser study; overwrites its result and figure |
| `src.tune_style` (any mode) | `freeze` overwrites `style_policy.json`; `grid` overwrites the style-weight strips |
| `src.style_classifier` | trains the style classifier; overwrites `style_classifier.pt` |
| `src.tune_enhance`, `src.validate_screening` | overwrite `reports/enhance_tuning.json` (frozen) |
| `src.freeze_evidence` without `--verify` | overwrites `reports/FREEZE.json` |
| `src.run_eval20` | reruns the final evaluation on the 20 photos and overwrites its results |
| `src.run_feature_b` | refits the curator; overwrites `curator.pt` and the Feature B results |
| `src.preference_study build` | rebuilds the sheets and the key (it keeps existing ballots) |

## Safe to rerun

| Script | Writes | Note |
|---|---|---|
| `src.build_figures` | `reports/figures/*` | some figures need `data/pets_splits.json` |
| `src.build_report` | `reports/REPORT.md`, `REPORT.html` | figures and the report are rebuilt only in the daily rebuild PR |
| `src.analysis_part1`, `src.analysis_part3` | `reports/part1_analysis.json`, `part3_analysis.json` | the numbers they print may change only with May's approval; `frozen_hashes.py` checks that `part3_analysis.json` keeps its existing values |
| `src.preference_study score` | `reports/preference_study_results.json` | **only after R-02 is merged**, and only once both ballots are in |
| `src.freeze_evidence --verify` | nothing | |
| `tests/run_tests.py` | **careful:** with no `data/pets_splits.json`, the `data` tests recompute the split and write that file | run on a copy, or with the real split file in place |
| everything in `review/checks/` | `review/checks/out/` at most | |

## Inputs we have (outside the repo, `project/inputs/`)

- the 8 real `.pt` files (hash-checked), the course Python environment and Oxford-IIIT Pet
- `data/pets_splits.recomputed-2026-12-15.json`: a split recomputed today by the tests. It reproduces the recorded duplicate grouping exactly (11 groups, 23 images) and the split sizes (2942 / 738 / 3669). It is **probably** the training split, but this isn't proven. Use it only to rebuild figures, and say so, until Lydia sends the original. **18 Dec:** used to redraw the two R-21 figures, which read only its `breed_names` (order checked against `part1_analysis.json`).
- the real `curator.pt` config (checked 17 December): `ensemble_tag_blend`, ensemble on, tag weight 0.1, no head, no fusion; CLIP `ViT-B-32-quickgelu` with OpenAI weights. This matches the report and `CODE_GUIDE.md`.
