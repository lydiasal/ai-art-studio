"""Can the report be rebuilt from this repo? Regenerates REPORT.md in memory with
src/build_report.py's own functions (nothing is written) and compares it with the
committed reports/REPORT.md. Read-only, stdlib only.

BLINDING: this prints only counts, line numbers and section headings, never the text of
a changed line, because some passages describe the 20-photo results.

Usage: python3 review/checks/app_report_rebuild.py <team repo root>
"""
import difflib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ in the repo
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import src.build_report as br  # noqa: E402  (stdlib-only module; main() is NOT called)

doc = br.Doc()
for part in (br.part0, br.part1, br.part2, br.part3, br.part4, br.appendix):
    part(doc)
fresh = ("\n".join(doc.parts) + "\n").splitlines()
saved = (root / "reports" / "REPORT.md").read_text(encoding="utf-8").splitlines()


def section_of(lines: list[str], idx: int) -> str:
    for j in range(min(idx, len(lines) - 1), -1, -1):
        if lines[j].startswith("#"):
            return lines[j].strip()[:70]
    return "(top)"


print(f"committed REPORT.md: {len(saved)} lines; rebuilt in memory: {len(fresh)} lines")
sm = difflib.SequenceMatcher(a=saved, b=fresh, autojunk=False)
changed = 0
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    changed += (i2 - i1) + (j2 - j1)
    where = section_of(saved, i1)
    print(f"   {tag:7s} committed lines {i1 + 1}-{i2} -> rebuilt {j1 + 1}-{j2}  in section: {where}")
print(f"diff lines (removed + added): {changed}")

print("\n== placeholders in each version (line numbers and sections only) ==")
for name, lines in (("committed", saved), ("rebuilt", fresh)):
    for pat in ("Not produced yet", r"\bnan\b", r"\bn/a\b", "_no data_"):
        idx = [i for i, l in enumerate(lines) if re.search(pat, l)]
        secs = sorted({section_of(lines, i) for i in idx})
        print(f"   {name:9s} {pat:18s} {len(idx):3d} lines  sections: {secs}")

print("\n== folders the builder reads that are not in the repo ==")
src = (root / "src" / "build_report.py").read_text()
for folder in ("wandb", "reports/preference_study_attempt1", "reports/preference_study"):
    print(f"   {folder:36s} exists: {(root / folder).exists()}  "
          f"mentioned in build_report.py: {folder.split('/')[-1] in src}")
print("\nThe date line always changes: build_report.py writes date.today():", "date.today()" in src)
print("REPORT.html (the file printed to PDF) is tracked:", (root / "reports" / "REPORT.html").exists())
