"""Check for R-59: Part 4 says the engine returns the top five breeds, not "per-class scores".

Confirms in student/engine.py that analyze_subject returns torch.topk with k = min(5, ...), then
builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and reads the
Part 4 "Subject" row.

    python3 -I review/checks/fix_R-59.py
"""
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


engine = (ROOT / "student" / "engine.py").read_text()
check("top = torch.topk(breed_probs, k=min(5, len(breed_names)))" in engine, "engine returns the top 5 breeds")
md = build_report()
row = next((line for line in md.splitlines() if line.startswith("| Subject | `analyze_subject`")), "")
check(bool(row), "found the Subject row")
check("per-class" not in row, "'per-class scores' is gone")
check("the five most likely breeds with their probabilities" in row, "says the five most likely breeds")
print("R-59:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
