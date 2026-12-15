# Stage 2: the run with the real weights (15 December 2026)

**Setup.** A separate copy of the repo, outside git, with the 8 real `.pt` files, all hash-verified. The course packages were installed: Python 3.13, torch 2.14.1, torchvision 0.29.1. The machine was a MacBook (Apple M5, MPS). The Oxford-IIIT Pet dataset was in place. Missing: `data/pets_splits.json`, `data/dev_content/` and the 20 photos.

## Test suite (`tests/run_tests.py`)

- **Full run, without the dataset:** 37 passed, 1 failed, 11 skipped. The one FAIL was "dataset not found", a missing input that should have been reported as SKIP.
- **Data and engine groups again, with the dataset in place:** 13 passed, **0 failed**, 4 skipped.
- **The 4 remaining skips** need `data/pets_splits.json`, the 20 photos (`eval/content20/`) or the development photos (`data/dev_content/`).

Logs: `stage2_tests.txt`, `stage2_tests_with_dataset.txt`.

## Every engine method the app calls (`stage2_engine_run.py`)

Only a pet photo from the dataset and the repo's development photos were used. None of the 20 final photos.

| Method | Result |
|---|---|
| `ArtEngine()` | loads in 0.9 s |
| `describe_device()` | "mps — Apple M5 (24 GiB unified memory)" |
| `model_card()` | works. **Bug confirmed:** says "rejects non-pets at MSP < 2.982", but the score is the max-logit |
| `analyze_subject` (pet) | Abyssinian, 100% |
| `analyze_subject` (non-pet, `dev_church.jpg`) | correctly refused. **Bug confirmed:** the detail reads "TPR nan% on held-in pets, FPR nan% on non-pets" |
| `match_style("a dark gloomy nightclub")` | At the Moulin Rouge first. 0.14 s |
| `generate(mode="baseline")` | runs, 300 steps at 384 px, 36 s |
| `generate(mode="enhanced")` | **really runs the search** (mode "enhanced", no fallback, 9 trials). Whole search: 325 s. **Bug confirmed:** the result's `seconds` field shows one candidate's 36 s, not the 325 s search |

**For the demo:** on this M5, enhanced generation took about **5.5 minutes**, not the report's 225 s (M3 Pro). Show it from saved outputs.

Output: `stage2_engine_run.json`.
