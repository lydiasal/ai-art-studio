"""Check for R-52 (bullets 1-2 of P1-23): no typed "about 80" in §1.1, and the McNemar sentence
counts the images where exactly one of the two models is right (not "disagree on").

Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/), checks the
two sentences against reports/pets_dataset_stats.json and part1_analysis.json, and checks that
the build_report.py source no longer types the number.
(Bullet 3, the typed "two thirds", is replaced in the same sentence by R-18; see fix_R-18.py.)

    <course python> -I review/checks/fix_R-52.py
"""
import json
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


tr = json.loads((ROOT / "reports" / "pets_dataset_stats.json").read_text())["splits"]["train"]
mc = json.loads((ROOT / "reports" / "part1_analysis.json").read_text())["mcnemar"]
src = (ROOT / "src" / "build_report.py").read_text()
check('"80 training images each' not in src and "about {tr['n_images'] / tr['n_classes']:.0f} training images" in src,
      "build_report.py computes 'about 80' instead of typing it")
md = build_report()
per = tr["n_images"] / tr["n_classes"]
check(f"{tr['n_classes']} visually similar cat and dog breeds with about {per:.0f} training "
      f"images each" in md, f"§1.1 computes {tr['n_images']} / {tr['n_classes']} = {per:.1f}")
check(mc["discordant_pairs"] == mc["only_finetuned_correct"] + mc["only_baseline_correct"],
      "discordant_pairs = only-fine-tuned-right + only-baseline-right (both-wrong not counted)")
check("images the two models disagree on" not in md
      and f"{mc['discordant_pairs']} images where exactly one of the two models is right" in md,
      "McNemar sentence: 'where exactly one of the two models is right'")
print("R-52:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
