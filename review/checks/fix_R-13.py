"""Check for R-13 (18 December): §2.6 tells the freeze story as the records show it, with the
metrics_style.py change as a limitation and no "external code review" phrase.

Renders Part 2 in memory; the record count and file count are recomputed from reports/FREEZE*.json.

    <course python> -I review/checks/fix_R-13.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

recs = sorted(p.name for p in (ROOT / "reports").glob("FREEZE*.json"))
n_distinct = len(recs) - ((ROOT / "reports/FREEZE.json").read_bytes() == (ROOT / "reports/FREEZE_before_eval.json").read_bytes())
n_files = len(json.loads((ROOT / "reports/FREEZE_before_eval.json").read_text())["files"])
doc = br.Doc()
br.part2(doc)
text = " ".join("\n".join(doc.parts).split())
check("external code review" not in text, "no 'external code review' phrase")
# cut 18 Dec: not required by the brief. The record-by-record history (the first attempt, the
# after-analysis record, the run_eval20.py and ood.json bullets) is gone; the metrics_style.py
# limitation and the coverage caveat stay.
check(f"{n_distinct} freeze records exist" not in text and "FREEZE_before_eval_attempt1.json" not in text,
      f"the {n_distinct}-record history is gone")
check("`FREEZE_after_analysis.json` — after the first analysis" not in text, "the FREEZE_after_analysis.json bullet is gone")
check("Of those three files, only `src/metrics_style.py` is part of the frozen procedure" in text
      and "none of them is part of the frozen procedure" not in text, "metrics_style.py named as part of the frozen procedure")
check("This is a limitation of the freeze." in text, "stated as a limitation")
check(f"The freeze records hash {n_files} files" in text and "no git commit" in text, f"{n_files} hashed files, no git commit (recomputed)")
check("only `src/metrics_style.py` has changed since" in text and "every artefact the evaluation actually depends on" not in text,
      "skeptic's corrected closing sentence")
check("the freeze held for the evaluation run" in text and "freeze discipline held" not in text, "§2.9 wording")
readme = (ROOT / "README.md").read_text()
check(f"timestamps + digests of {n_files} files" in readme, "README:50 says the file count")
sys.exit(0 if ok else 1)
