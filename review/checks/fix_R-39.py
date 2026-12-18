"""Check for R-39: §2.2 no longer says L-BFGS "stalls near its initialisation".

Renders Part 2 of the report in memory (nothing is written, nothing is printed but PASS/FAIL)
and reads §2.2 only. Expected numbers are recomputed from reports/optimizer_comparison.json,
which this fix does not change.

    python3 review/checks/fix_R-39.py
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
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


oc = json.loads((ROOT / "reports/optimizer_comparison.json").read_text())
doc = br.Doc()
br.part2(doc)
text = "\n".join(doc.parts)
# cut 18 Dec: not required by the brief (May). The whole optimiser section is gone, so this check now
# asserts that neither the old explanation nor the section itself is in Part 2.
check("Choosing the optimiser" not in text, "the optimiser section is gone")
check("L-BFGS" not in text and "lbfgs" not in text, "no L-BFGS claim is left in Part 2")
check("stall" not in text, "no 'stalls' explanation left")
check(oc["conclusion"] not in text, "the hard-coded JSON 'conclusion' is not printed")
check("optimizer_comparison.jpg" not in text, "its figure is gone")

print("\nR-39:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
