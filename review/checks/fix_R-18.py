"""Check for R-18: the report states the real share of the fine-tuning gain (not "essentially all").

Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and compares
the §1.3 sentence with numbers recomputed here from reports/part1_analysis.json:
the net extra correct images per ImageNet group (group McNemar counts), the top-5 gains that
are ImageNet breeds, the effect of moving the two judgement-call breeds, and the test share.

    <course python> -I review/checks/fix_R-18.py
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


a = json.loads((ROOT / "reports" / "part1_analysis.json").read_text())
g = a["imagenet_overlap"]["groups"]
net = {k: v["mcnemar"]["only_finetuned_correct"] - v["mcnemar"]["only_baseline_correct"]
       for k, v in g.items()}
n_no, n_all = net["no_imagenet_class"], sum(net.values())
top5_in = sum(r["has_imagenet_class"] for r in a["largest_gains"][:5])
moved = {"American Pit Bull Terrier", "Egyptian Mau"}
n_alt = n_no + round(sum(r["delta"] * r["n"] for r in a["per_class"] if r["breed"] in moved))
share_test = g["has_imagenet_class"]["n_images"] / a["test_set_size"]

md = build_report()
check("Essentially all of the" not in md, "'Essentially all' is gone")
check("two thirds of the test" not in md.lower(), "'two thirds' is no longer typed")
want = f"{n_no} of the {n_all} net extra correct test images ({n_no / n_all * 100:.0f}%)"
check(want in md, f"states '{want}'")
check(f"although {top5_in} of the 5 largest per-class gains are ImageNet breeds" in md,
      f"says {top5_in} of the 5 largest gains are ImageNet breeds")
alt = f"all {n_all}" if n_alt == n_all else f"{n_alt} of the {n_all}"
check(f"Counting those as 'no class' would put {alt} in the no-class group" in md,
      f"mapping sensitivity: moving the two calls gives {alt}")
check("American Pit Bull Terrier → 'American Staffordshire terrier'" in md
      and "Egyptian Mau → 'Egyptian cat'" in md, "names both judgement calls")
check(f"{share_test * 100:.0f}% of the test set ({g['has_imagenet_class']['n_images']} of "
      f"{a['test_set_size']} images)" in md, "test share of ImageNet breeds computed")
print("R-18:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
