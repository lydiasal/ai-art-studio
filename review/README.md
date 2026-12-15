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
| `checks/` | small read-only scripts the claims files cite as evidence | 1 |

The code guide is `CODE_GUIDE.md` at the repo root, not here, because it may be submitted once checked.
