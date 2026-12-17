"""Check for R-32: §1.3 states that the baseline vs fine-tuned comparison mixes unfreezing with
different, untuned settings.

Recomputes, from reports/optuna_analyzer.json and the two result JSONs, the mean validation accuracy
of the COMPLETED trials per augmentation and the two models' settings, then builds the report in a
temporary copy of the repo (no .git, review/, *.pt or data/) and looks for the limitation with
those numbers.

    python3 -I review/checks/fix_R-32.py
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


rep = ROOT / "reports"
o = json.loads((rep / "optuna_analyzer.json").read_text())
bc = json.loads((rep / "analyzer_baseline_result.json").read_text())["config"]
fc = json.loads((rep / "analyzer_finetune_result.json").read_text())["config"]
groups = {}
for t in o["trials"]:
    if t["state"] == "COMPLETE":
        groups.setdefault(t["params"]["aug"], []).append(t["value"])
mf = sum(groups[fc["aug"]]) / len(groups[fc["aug"]])
mb = sum(groups[bc["aug"]]) / len(groups[bc["aug"]])

md = build_report()
sec = md.split("### 1.3")[1].split("### 1.4")[0] if "### 1.3" in md else ""
check("**Limitation.**" in sec, "§1.3 has a limitation paragraph")
check(f"The baseline used fixed settings ({bc['aug']} augmentation, label smoothing {bc['label_smoothing']})"
      in sec, "baseline settings read from its config")
check(f"chosen by {o['n_trials']} Optuna trials and use {fc['aug']} augmentation and no label smoothing"
      in sec and fc["label_smoothing"] == 0, "fine-tuned settings read from its config")
check(f"averaged {(mf - mb) * 100:.1f} points higher" in sec
      and f"({mf * 100:.2f}% against {mb * 100:.2f}%; {len(groups[fc['aug']])} and "
          f"{len(groups[bc['aug']])} trials)" in sec, "completed-trial means and counts")
std = [t for t in o["trials"] if t["state"] == "COMPLETE" and t["params"]["aug"] == bc["aug"]]
ls = {t["params"]["label_smoothing"] for t in std}
check(sorted(t["number"] for t in std) == list(range(len(std))) and len(ls) == 1
      and f"The two groups are not matched: the {len(std)} {bc['aug']} trials are the search's first {len(std)} "
          f"(random, never pruned), and all used label smoothing {ls.pop()}, so this is a hint, not a controlled "
          f"comparison." in sec, "says the two groups are not matched (trial numbers and smoothing from the JSON)")
check("A baseline trained with the same augmentation and label smoothing would separate the two." in sec,
      "separating baseline: same augmentation and label smoothing")
check("We did not run it." in sec, "says the separating baseline was not run")
print("R-32:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
