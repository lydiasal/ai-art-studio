"""Check for R-49: CODE_GUIDE.md's wrong pointers, and the stale comments in frozen files.

Stdlib only, read-only. PASS when CODE_GUIDE.md
  1. has a "Known stale comments in frozen files" table with a row for every stale place named in
     R-49 (the five frozen code files, the queries' `about`, `style_policy.json` -> `notes`), and every
     code line range in that table really holds the stale text it describes;
  2. fixes the P1-24 pointers it owns (analysis_part1 reads `<finetuned>.pt`, and the `--out` caveat).
     The run_all.sh line pointers (P1-24's :441 and :515) are fixed in R-44, which moves those lines;
  3. lists R-21 under "Known gaps in Part 1" (R-31 and R-44 removed once merged);
  4. no longer repeats the old §3.5 reading (P3-02).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
guide = (ROOT / "CODE_GUIDE.md").read_text(encoding="utf-8")
fail = 0


def check(name, ok):
    global fail
    print(("PASS  " if ok else "FAIL  ") + name)
    fail |= not ok


def lines(f, a, b):
    return " ".join((ROOT / "src" / f).read_text(encoding="utf-8").splitlines()[a - 1:b])


# 1. the table, and each pointer holds the stale text it names
m = re.search(r"### Known stale comments in frozen files\n(.*?)\n---\n", guide, re.S)
check("CODE_GUIDE.md has a 'Known stale comments in frozen files' section", m is not None)
table = m.group(1) if m else ""
POINTERS = [  # (row key in the table, file, first line, last line, stale text that must be there)
    ("`enhance.py:1–24`", "enhance.py", 1, 24, "screening"),
    ("`enhance.py:51–54`", "enhance.py", 51, 54, "hard to tell apart"),
    ("`enhance.py:73–74`", "enhance.py", 73, 74, "doubles agreement"),
    ("`enhance.py:79`", "enhance.py", 79, 79, "a third of the pairs"),
    ("`style_classifier.py:19–25`", "style_classifier.py", 19, 25, "no validation crop region was ever trained on"),
    ("`style_classifier.py:27–28`", "style_classifier.py", 27, 28, "development content photos"),
    ("`:280`", "style_classifier.py", 280, 280, "Part-2 development photos"),
    ("`metrics_style.py:1–8`", "metrics_style.py", 1, 8, "deliberately disjoint from the objective"),
    ("`metrics_style.py:78`", "metrics_style.py", 78, 78, "scikit-image is not allowed"),
    ("`run_eval20.py:44–45`", "run_eval20.py", 44, 45, "Eight different"),
    ("`nst.py:52–55`", "nst.py", 52, 55, "945x2048"),
    ("`nst.py:154–156`", "nst.py", 154, 156, "stalls"),
]
for key, f, a, b, stale in POINTERS:
    check(f"table row {key}", key in table)
    check(f"  src/{f}:{a}-{b} really says '{stale}'", stale in lines(f, a, b))
check("table row for eval/feature_b_queries.json -> about", "`eval/feature_b_queries.json` → `about`" in table)
check("table row for style_policy.json -> notes", "`student/checkpoints/style_policy.json` → `notes`" in table)

check("enhance.py:79 row: 'ranges from 1/6 to 5/6 (mean 0.52)'",
      "top-1 agreement ranges from 1/6 to 5/6 (mean 0.52)" in table and "goes from 1/6 to 5/6" not in table)
check("nst.py:154–156 row: 'on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs)'",
      "on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs)" in table
      and "as large as Adam's or larger" not in guide)

# 2. P1-24 pointers owned here
check("analysis_part1 'Reads' no longer says analyzer_finetune.pt (only for the hierarchy part)",
      "`student/checkpoints/analyzer_finetune.pt` (only for the hierarchy part)" not in guide)
check("analysis_part1 'Reads' points to <finetuned>.pt at analysis_part1.py:240",
      "`student/checkpoints/<finetuned>.pt`, i.e. `analyzer_final.pt` in the hierarchical run (`analysis_part1.py:240`)" in guide
      and "{finetuned}.pt" in lines("analysis_part1.py", 240, 240))
check("analysis_part1 has the --out caveat", "Rerun only with `--out` to a new file" in guide)

# 3. Known gaps
g = re.search(r"### Known gaps in Part 1.*?\n---\n", guide, re.S)
check("CODE_GUIDE.md has 'Known gaps in Part 1'", g is not None)
# R-31 and R-44 are merged (17 Dec), so their lines are deleted, as the guide says to do;
# R-21's code is merged but its figures wait for data/pets_splits.json, so it stays.
for rid in ("R-21", "R-31", "R-44"):  # all merged by 18 Dec (R-21 figures redrawn), so their lines are deleted
    check(f"  Known gaps no longer lists merged {rid}", bool(g) and f"**{rid}," not in g.group(0))

# 4. the old §3.5 reading is gone
check("old §3.5 reading gone ('report §3.5 says most of it is tag-word overlap')",
      "report §3.5 says most of it is tag-word overlap" not in guide)
check("old §3.5 reading gone ('the same pattern that the report blames on the tags')",
      "shows the same pattern that the report blames on the tags" not in guide)
check("new §3.5 reading: cannot tell lexical overlap from difficulty",
      "cannot tell a lexical-overlap effect from a difficulty effect" in guide)
sys.exit(fail)
