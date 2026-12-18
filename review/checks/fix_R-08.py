"""Check for R-08 (May's decision, 18 December: no drive link for now).

README must say that the trained weights are in the repo, stored with Git LFS, and how to get them
(`git lfs install`, then `git lfs pull`). It must no longer say the checkpoints are "not committed"
or "git-ignored", and no drive-link placeholder is added anywhere.

    python3 review/checks/fix_R-08.py
"""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
readme = (ROOT / "README.md").read_text()
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

ckpt_line = next((l for l in readme.splitlines() if l.strip().startswith("checkpoints/")), "")
check("git-ignored" not in ckpt_line, "layout line for checkpoints/ no longer says git-ignored")
check("Git LFS" in ckpt_line, "layout line says the weights are in Git LFS")
check("not committed" not in readme, "README no longer says the checkpoints are not committed")
check("git lfs install" in readme and "git lfs pull" in readme, "README says how to get the weights (git lfs install, git lfs pull)")
check(re.search(r"in the\s+repo, stored with Git LFS", readme) is not None, "README says the weights are in the repo, stored with Git LFS")
for f in ("README.md", "src/build_report.py", "student/engine.py"):
    check(not re.search(r"drive link", (ROOT / f).read_text(), re.I), f"no drive-link placeholder in {f}")
sys.exit(0 if ok else 1)
