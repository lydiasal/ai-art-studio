"""Check for R-20: the transforms paragraph describes the final models' augmentation, not only
the baseline's, and gives the real evaluation resize.

Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and compares
§1.1's "Transforms" paragraph with each model's config.aug (reports/analyzer_*_result.json) and
with the transform constants in src/data_pets.py.

    <course python> -I review/checks/fix_R-20.py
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


cfg = {k: json.loads((ROOT / "reports" / f"analyzer_{k}_result.json").read_text())["config"]
       for k in ("baseline", "finetune", "final")}
dp = (ROOT / "src" / "data_pets.py").read_text()
mult = float(re.search(r"Resize\(int\(size \* ([\d.]+)\)", dp).group(1))
lo, hi = re.search(r"RandomResizedCrop\(size, scale=\(([\d.]+), ([\d.]+)\)", dp).groups()
jitter = re.search(r"ColorJitter\(([^)]*)\)", dp).group(1)
rot = re.search(r"RandomRotation\((\d+)\)", dp).group(1)
erase = re.search(r"RandomErasing\(p=([\d.]+)", dp).group(1)
size = cfg["finetune"]["image_size"]

md = build_report()
para = next(l for l in md.splitlines() if l.startswith("**Transforms.**"))
print("   " + para)
check(f"resize the short side to {int(size * mult)} px" in para,
      f"evaluation resize is int({size} × {mult}) = {int(size * mult)} px")
check(f"scale {lo}–{hi}" in para and f"({jitter})" in para and f"±{rot}°" in para
      and f"p = {erase}" in para, "training constants match data_pets.py")
check(f"The frozen baseline used '{cfg['baseline']['aug']}'" in para,
      f"baseline strength = config.aug = {cfg['baseline']['aug']}")
fine, final = cfg["finetune"]["aug"], cfg["final"]["aug"]
check(f"chose '{fine}'" in para and ("both fine-tuned models use it" in para) == (fine == final),
      f"fine-tuned strengths = config.aug = {fine} / {final}")
check(fine != "light" or "(crop and flip only)" in para,
      "says 'light' is crop and flip only, so jitter/rotation/erasing are not claimed for the final models")
print("R-20:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
