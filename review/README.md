# review/ — internal, never submitted

This folder holds our review of the draft. It is for the three of us only and **never goes in the submission zip**.

## What is the draft and what is ours

| | Where | How to see it |
|---|---|---|
| **The draft** | Lydia's commit `648b92c` (10 Dec 2026), made mostly with AI | tag `draft` |
| **Our review work** | the `review` branch | `git diff draft` shows everything we changed |
| **Each fix** | one pull request per problem, one line each in `CHANGES.md` | `CHANGES.md` |

The plan we follow is `review-workflow-plan.md` in our course folder (not in this repo).

## Rules in one line each

- Check and review files go here, not in `src/` or `reports/`.
- Exception: the blind-rating ballots stay in `reports/preference_study/`, because the scoring script reads them there and the report cites them.
- No retraining, and no script that overwrites frozen files (models, `style_policy.json`, `ood.json`).
- Fix pull requests change sources only. The report is rebuilt in its own daily "rebuild" pull request.

## What is in this folder

| File | What it is | Stage |
|---|---|---|
| `README.md` | this file | – |
| `ai-rules.md` | what the course says about using AI, and what is still unknown | 1 |
| `blind-rating.md` | how to do the blind preference rating, and what it needs | 1 |
| `claims/part1.md`, `part2.md`, `part3.md`, `app.md` | every claim in the report, each next to its evidence or marked as missing evidence | 1 |
| `claims/part2-eval20-SEALED.md` | Part 2 claims about the 20 final photos. **Do not open until you have done the blind rating.** | 1 |
| `stage1-summary.md` | the worst problems found in Stage 1, on one page (no 20-photo results) | 1 |
| `checks/` | small read-only scripts the claims and problem files cite as evidence | 1–2 |
| `checks/out/` | saved outputs of the Stage 2 runs: the all-pairs duplicate check, the test suite and every engine method with the real weights (summary: `stage2_real_weights_summary.md`) | 2 |
| `problems/RANKED.md` | **the one ranked problem list (R-01 …) that Stage 3 works from**, with "Team must answer", the cheap wins and what is not checked | 2 |
| `problems/RANKED-SEALED.md` | the ranked problems about the 20 final photos. **Do not open until you have done the blind rating.** | 2 |
| `problems/part1.md` … `app.md`, `*-skeptic.md` | each reviewer's list and the skeptic's verdicts on it; `RANKED.md` merges them | 2 |
| `problems/part2-SEALED.md`, `part2-SEALED-skeptic.md` | the sealed reviewer and skeptic lists. **Do not open until you have done the blind rating.** | 2 |
| `human-claims.md` | every "a person did/saw/chose this" claim in the report, for us to fill in | 2 |
| `timeline.md` | the draft's dates as recorded, for us to complete | 2 |
| `inputs.md` | the inputs the checks need, where they are, and what to ask Lydia for | 2 |
| `question-bank-seeds.md` | defense questions found while reviewing (no 20-photo results) | 2 |
| `safe-to-rerun.md` | which scripts are safe to rerun and which are never rerun, written before Stage 3 | 3 |
| `frozen-hashes.json`, `checks/frozen_hashes.py` | our own fingerprints of the frozen files; run `python3 review/checks/frozen_hashes.py verify` after every merge | 3 |
| `checks/fix_R-*.py` / `.sh` | the check that shows a fix works; someone other than the fixer reruns it before merging | 3 |

The code guide is `CODE_GUIDE.md` at the repo root, not here, because it may be submitted once checked.
