# Old checks that fail on purpose (19 December 2026)

Each `fix_*` check was written for one fix in the long report and looks for that fix's exact sentences. The report was then shortened (`report-cuts-plan.md`) and the 20 photos were replaced, so the checks below no longer find their sentences. We keep them for the record and do not run them as tests.

What to run now:

| Check | What it shows |
|---|---|
| `report_cuts.py` | every number in the new texts, including §2.5 and §2.6, recomputed from the saved results; the cut passages are gone |
| `personal_photo_check.py` | the 20 photos' pet scores (needs `eval/content20/` and the real weights) |
| `enhance_comments_only.py` | `src/enhance.py` changed in comments only after the freeze |
| `frozen_hashes.py verify` | no frozen file changed since it was last recorded |
| `tests/run_tests.py` | the code and the app |

| Failing check | Why |
|---|---|
| R-02, R-02b | the preference study was removed from the code |
| R-03, R-07, R-10, R-11, R-14, R-18, R-30, R-32, R-36, R-40, R-52, R-54, R-55, R-57 | the passage was cut or rewritten shorter |
| R-06, R-13, R-16, R-31 | the text about the development set, the freeze, the README or the rejection test was rewritten for the new photos |
| R-41, RS-01, RS-02, RS-03 | §2.5, §2.6 and the first photos' results were replaced |
| R-23 | the duplicate-search text was shortened (trim-3) |
| R-44 | the README line on figures was reworded; its other parts pass |
| R-45 | needs the Git LFS pointer files; it passes in a checkout without the real weights |
| R-49, `fix_guide_lines.py` | `CODE_GUIDE.md` still has the old line numbers and quotes; it is not in the zip and is updated separately |
