"""Check for R-40: the report no longer says that normalising by C·H·W keeps the layers comparable.

Confirms the algebra in the frozen code (src/nst.py: the Gram matrix is divided by c*h*w and the
style loss is F.mse_loss over the Gram matrices, i.e. a second division by C²), then builds the
report in a temporary copy of the repo (no .git, review/, *.pt or data/) and looks only at the
Part 2 "Style loss" bullet.

    python3 -I review/checks/fix_R-40.py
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


nst = (ROOT / "src" / "nst.py").read_text()
check("return (flat @ flat.t()) / (c * h * w)" in nst, "nst.py divides the Gram matrix by C·H·W")
check("F.mse_loss(\n                    gram_matrix(feats[name])" in nst, "nst.py then takes the MSE over the C×C entries")

md = build_report()
bullet = next((line for line in md.splitlines() if line.startswith("* **Style loss.**")), "")
check(bool(bullet), "found the Style loss bullet")
check("keeps the magnitude comparable" not in bullet and "one style weight works for all of them" not in bullet,
      "the unsupported claim is gone")
check("carries an extra factor 4/C². So, compared with that formula, the two 512-channel layers (`conv4_1`, "
      "`conv5_1`) get 64 times less weight than `conv1_1`, which has 64 channels." in bullet,
      "states the 4/C² factor relative to the lecture's formula")
check("We did not measure the actual per-layer loss sizes. This is part of the frozen method." in bullet,
      "says it was not measured and is frozen")
print("R-40:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
