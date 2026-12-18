"""Check for RS-03: the appendix captions make no visual claims and the report says plainly that
each caption's note is chosen by a rule from two numbers.

Recomputes each pair's Δ CLIP content and Δ colour distance from reports/eval20_results.json and
applies the stated rule independently, then builds the report in a temporary copy of the repo
(no .git, review/, *.pt or data/) and reads §2.7, §2.8 and the visual appendix.

    python3 -I review/checks/fix_RS-03.py
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def build_report() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
        subprocess.run([sys.executable, "-m", "src.build_report"], cwd=dst, check=True,
                       stdout=subprocess.DEVNULL)
        return (dst / "reports" / "REPORT.md").read_text()


def rule(dc, dk):
    if dk < 0 and dc > 0:
        return "better on both primary measures"
    if dc > 0.02 and dk > 0:
        return "the trade-off: better on content, worse on colour"
    if dc < -0.02:
        return "worse on content by more than 0.02"
    if abs(dc) <= 0.02 and dk > 0:
        return "content within ±0.02, worse on colour"
    return "content within ±0.02, colour not worse"


ev = json.loads((ROOT / "reports" / "eval20_results.json").read_text())
notes = {}
for r in ev["pairs"]:
    e, b = r["enhanced"], r["baseline"]
    notes[r["content"].split("_")[1]] = rule(e["clip_content_sim"] - b["clip_content_sim"],
                                            e["colour_emd_style"] - b["colour_emd_style"])
groups = {}
for k, v in notes.items():
    groups.setdefault(v, []).append(k)
check(groups.get("worse on content by more than 0.02") == ["01", "09", "10", "13", "19"]
      and groups.get("better on both primary measures") == ["11", "15"]
      and groups.get("the trade-off: better on content, worse on colour") == ["03", "05", "07", "08", "14", "18", "20"]
      and groups.get("content within ±0.02, worse on colour") == ["02", "04", "06", "12", "16", "17"],
      "rule groups match the second pass (P2S-03)")

md = build_report()
for gone in ("visibly", "over-stylised", "little visible difference", "paid its cost for nothing",
             "red speckle", "visually convincing", "wins on both axes", "barely mattered",
             "failure mode to look for"):
    check(gone not in md, f"gone: '{gone}'")
check("The short note at the end of each caption is chosen by a fixed rule from these two numbers, "
      "not by looking at the images." in md, "appendix says the notes come from a rule")
found = dict(re.findall(r"\n\*\d+\. content_(\d+) × [^*\n]* — ([^—*\n]+)\.\*\n", md))
check(len(found) == len(ev["pairs"]), f"found {len(found)} of {len(ev['pairs'])} captions")
check(all(found.get(k) == v for k, v in notes.items()), "every caption's note equals the rule applied to the JSON")
# cut 18 Dec: not required by the brief (§2.7 "painted frames"; Part 4's Tests paragraph, so §2.6's
# "What survives" no longer points to Part 4)
check("Fishing painting" not in md and "painted frames" not in md, "the painted-frames section is gone")
check("covered by unit tests, the freeze held" in md and "visually convincing" not in md
      and "(Part 4)" not in md, "§2.6: 'visually convincing' replaced, no pointer to the cut Tests paragraph")
print("RS-03:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
