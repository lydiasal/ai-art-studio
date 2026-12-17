"""Check for R-19: the Optuna budget counts trial states, the table rounds floats, and the
search-history figure draws each trial once.

1. Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and
   compares §1.4 with reports/optuna_analyzer.json (states counted here) and the search
   patience in src/tune_analyzer.py.
2. Runs build_figures.optuna_figures() with its _save replaced, so no figure is written, and
   checks the left panel: every trial appears once, at its own value, and "best so far" is the
   running maximum over COMPLETE trials only.

    <course python> -I review/checks/fix_R-19.py      (needs matplotlib and torch)
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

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


o = json.loads((ROOT / "reports" / "optuna_analyzer.json").read_text())
states = [t["state"] for t in o["trials"]]
n_done, n_pruned = states.count("COMPLETE"), states.count("PRUNED")
src = (ROOT / "src" / "tune_analyzer.py").read_text()
patience = int(re.search(r"def suggest\(.*?patience=(\d+)", src, re.S).group(1))

md = build_report()
sec = md.split("### 1.4 Optuna search")[1].split("### 1.5")[0]
check(f"{o['n_completed']} completed" not in sec or o["n_completed"] == n_done,
      f"no longer says '{o['n_completed']} completed'")
check(f"{o['n_trials']} trials of at most {o['epochs_per_trial']} epochs, with early stopping "
      f"after {patience} epochs without improvement. {n_done} completed and {n_pruned} were "
      f"stopped by the median pruner." in sec,
      f"budget sentence: {n_done} completed, {n_pruned} pruned, patience {patience}")
raw = [repr(v) for v in o["best_params"].values()
       if isinstance(v, float) and f"| {v!r} |" in sec and f"{v:.3g}" != repr(v)]
check(not raw, f"no raw floats in the table (found {raw})")
for k, v in o["best_params"].items():
    if isinstance(v, float):
        check(f"| {v:.3g} |" in sec, f"{k} shown as {v:.3g}")

# --- the figure ---------------------------------------------------------------
sys.path.insert(0, str(ROOT))
from src import build_figures as bf  # noqa: E402

captured = []
bf._save = lambda fig, name: captured.append(fig)
bf.optuna_figures()
ax = captured[0].axes[0]
points = [tuple(p) for c in ax.collections for p in c.get_offsets()]
numbers = [int(round(x)) for x, _ in points]
value = {t["number"]: t["value"] for t in o["trials"]}
check(sorted(numbers) == sorted(value), f"each of the {len(value)} trials drawn exactly once "
                                         f"(drawn {len(numbers)} points)")
check(all(abs(y - value[int(round(x))]) < 1e-9 for x, y in points),
      "every point sits at its own trial's value")
done = [t for t in o["trials"] if t["state"] == "COMPLETE"]
line = ax.lines[0].get_ydata()
check(len(line) == len(done) and np.allclose(line, np.maximum.accumulate([t["value"] for t in done])),
      "best-so-far line is the running max over completed trials only")
print("R-19:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
