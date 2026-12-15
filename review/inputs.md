# Stage 2, step 0: the inputs the checks need

These are not in the repo. Until an input is here, every check that needs it is reported as **"not checked"**, never as a pass.

| Input | Needed for | Who has it / where from | Size | Status |
|---|---|---|---|---|
| **The 20 original photos** (`eval/content20/`) | the blind rating (Stage 1), the "photos used earlier" check (resized copies), photo consent | **Lydia** | small | missing |
| **The prepared preference-study folders** (`reports/preference_study/`, `reports/preference_study_attempt1/`) | the blind rating (optional, since the script can rebuild it), §2.7's cited evidence, the report rebuild | **Lydia** | small | missing |
| **The real weights** (8 `.pt` files) | the app check, the tests, the figure rebuild | the team's GitHub repo, through Git LFS. They can be downloaded without installing Git LFS. Each file is checked against the hash in its pointer file | 181 MB | **here** (15 Dec): `project/inputs/weights/`, all 8 match their pointer hashes |
| **A Python setup with the course packages** (torch, torchvision, open_clip, streamlit…) | the app check, the tests, the report and figure rebuild | install from the course requirements file into a separate folder | about 1–2 GB | **here** (15 Dec): `project/inputs/.venv-course/` (Python 3.13, torch 2.14.1, torchvision 0.29.1, as the course pins) |
| **Oxford-IIIT Pet** (images and annotations) | the duplicate check across train, validation and test | the dataset's official site | 811 MB | **here** (15 Dec): `project/inputs/data/oxford-iiit-pet/`, 3680 trainval + 3669 test, as in the report |
| **`data/pets_splits.json`** | the figure rebuild, the split checks | **Lydia** (written by `src/data_pets.py`; re-making it means downloading the dataset) | tiny | missing |
| **`data/dev_content/`** (14 Places365 photos plus `PROVENANCE.json`) | the "development set built before the photos" check, the report's cited provenance | **Lydia** | small | missing |
| **The offline W&B runs** (`wandb/offline-run-*`) | the "W&B runs really exist online" check, the report's "34 runs" sentence | **Lydia** (or the W&B dashboard, if they were synced) | small | missing |
| **Places365 and Flowers102 subsets** | only to re-check the open-set rejection numbers. Not needed: the saved results are enough | Lydia, or a large download | large | skip |

## What to ask Lydia for (one message)

1. `eval/content20/`, the 20 photos
2. `reports/preference_study/` and `reports/preference_study_attempt1/`
3. `data/pets_splits.json` and `data/dev_content/` (with `PROVENANCE.json`)
4. the `wandb/` folder, and whether the runs were ever synced to the W&B website (and the link if so)

Put them in a shared drive folder, not in git. The photos are personal.
