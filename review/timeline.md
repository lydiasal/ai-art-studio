# Timeline: what happened when, and who did it

**Draft, 15 December 2026.** The dates below are all the repo records. The "who" column is for the three of us to fill in. Agents can't know it.

| When (Israel time) | What | Recorded in | Who (us / AI agent / which of us) |
|---|---|---|---|
| ? | Dataset chosen (Oxford-IIIT Pet), Part 1 trained, Optuna run, open-set rejection calibrated | not timestamped | |
| ? | Development photos built (Places365), baseline style weight frozen, style classifier trained | not timestamped | |
| ? | Feature B queries and relevance grades written | not timestamped. The file is unchanged in every freeze record from 8 Dec 23:45 on | |
| 8 Dec, 19:49 | The 20 final photos received (WhatsApp images) | `eval/content20_manifest.json` → `original_name` | |
| 8 Dec, 23:45 | First freeze record, then the first 20-photo evaluation run (it crashed in its summary step) | `reports/FREEZE_before_eval_attempt1.json` | |
| 9 Dec, 01:16 | Second freeze record, before the evaluation the report uses | `reports/FREEZE_before_eval.json` (= `FREEZE.json`) | |
| 9 Dec, 02:51 | Freeze record after the analysis fix | `reports/FREEZE_after_analysis.json` | |
| 9 Dec, 03:18 | Freeze record after "review fixes". `ood.json`, `run_eval20.py` and `metrics_style.py` changed after the evaluation | `reports/FREEZE_after_review_fixes.json` | |
| 9 Dec, 01:19 or 03:19 (the PDF doesn't record its time zone) | Report PDF printed | `REPORT.pdf` metadata, `REPORT.md` "Report generated 2026-12-09" | |
| 10 Dec, 21:36 | Everything committed to GitHub as one commit, by Lydia | git, tag `draft` | |

## What this shows

- The 20 photos arrived about four hours before the first freeze. So the method was finished, or nearly finished, before or around the time the photos arrived. The team must be able to say which.
- The freeze records cover the evening of 8 December and the night after it. The rest of the project has no dates in the repo.

## Our one honest answer (all three agree)

"Which parts did you do, and which did AI do?" Fill this in once the table is done.
