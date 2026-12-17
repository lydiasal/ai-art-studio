"""Check for R-51: unambiguous labels in the Part 1 figures and tables.

1. Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/): the
   hierarchical model is not called "(final)", and the held-out row for the softmax score of the
   same model is not called "baseline".
2. Runs build_figures.training_curves / optuna_figures / ood_figures with _save replaced (nothing
   is written) and reads the labels off the matplotlib objects: loss-panel title, legend names,
   the unfrozen-stages legend, and the open-set tick label.

    <course python> -I review/checks/fix_R-51.py      (needs matplotlib and torch)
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


md = build_report()
check("hierarchy (final)" not in md and "| fine-tuned + hierarchy (app model, extension) |" in md,
      "§1.2 table: hierarchical model labelled 'app model, extension', not 'final'")
check("baseline msp breed" not in md and "| MSP, same model (Places B) |" in md,
      "§1.5 held-out table: 'MSP, same model (Places B)', not 'baseline msp breed'")

sys.path.insert(0, str(ROOT))
from src import build_figures as bf  # noqa: E402

figs = {}
bf._save = lambda fig, name: figs.setdefault(name, fig)
bf.training_curves()
bf.optuna_figures()
bf.ood_figures()

tc = figs["part1_training_curves.png"].axes
title = tc[0].get_title()
check("label smoothing" in title and "species term" in title,
      f"loss panel title says what each loss includes ({title!r})")
names = [t.get_text() for ax in tc for t in ax.get_legend().get_texts()]
check(not any("(final)" in n for n in names) and any("app model, extension" in n for n in names),
      "training-curve legends: no '(final)'; hierarchical = 'app model, extension'")

leg = figs["part1_optuna.png"].axes[1].get_legend()
entries = [t.get_text() for t in leg.get_texts()] if leg else []
check(leg is not None and leg.get_title().get_text() == "unfrozen stages"
      and any("1" in e for e in entries) and any("2" in e for e in entries),
      f"Optuna LR panel has an 'unfrozen stages' legend with 1 and 2 ({entries})")

ticks = [t.get_text() for t in figs["part1_ood.png"].axes[1].get_xticklabels()]
check(not any("baseline" in t for t in ticks) and "MSP, same\nmodel\n(Places B)" in ticks,
      f"open-set figure tick labels: {[t.replace(chr(10), ' ') for t in ticks]}")
print("R-51:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
