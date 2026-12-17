"""Check for R-31: §1.5 says the threshold keeps 95% of VALIDATION pets but fewer test pets, that
ood.json was regenerated after the Part 2 evaluation, how the score was chosen, and that no other
animals were tested.

Numbers are recomputed from reports/ood_calibration.json and reports/pets_dataset_stats.json.
The report is built in a temporary copy of the repo (no .git, review/, *.pt or data/); only the
§1.5 text before the personal-photo paragraph and the "operating point" sentence are read.

    python3 -I review/checks/fix_R-31.py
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


ood = json.loads((ROOT / "reports" / "ood_calibration.json").read_text())
n_test = json.loads((ROOT / "reports" / "pets_dataset_stats.json").read_text())["splits"]["test"]["n_images"]
tpr = ood["heldout"]["places_subset_b"]["tpr"]
sel = ood["selection"]
low = min(sel, key=lambda k: sel[k]["calib_fpr"])
chosen = sel[ood["selected"]["score"]]

md = build_report()
sec = md.split("### 1.5")[1].split("## Part 2")[0] if "### 1.5" in md else ""
check("keep 95% of genuine pet photos" not in sec, "'keep 95% of genuine pet photos' is gone")
check("so that 95% of *validation* pet photos are accepted" in sec, "threshold described on validation")
check(f"keeps only {tpr * 100:.1f}% of pet photos ({round((1 - tpr) * n_test)} of {n_test} refused)" in sec,
      f"test TPR {tpr * 100:.1f}% and refused count from the JSON")
check("This is probably because the validation split also picked the epoch and the model" in sec,
      "cause stated as probable, not as fact")
check("The threshold file `ood.json` changed after the Part 2 evaluation (between the last two freeze records). "
      "The current file takes an actual validation score as the threshold (`method=\"lower\"`)." in sec
      and "regenerated once" not in sec, "change after the evaluation stated, without 'once' or a purpose")
check("re-scored the 20 personal photos; the script scores them only after the score and threshold are fixed." in sec
      and "either version" not in sec, "personal photos: what the script does, no claim about the old run")
check("The earlier file was not kept" not in sec, "the T2 clause is left out")
check("highest AUROC on the selection data (validation pets against Places365 subset A)" in sec, "selection rule stated")
check(low != ood["selected"]["score"] and f"`{low}` would have given a lower false-accept rate on the calibration "
      f"data at this operating point ({sel[low]['calib_fpr'] * 100:.1f}% against {chosen['calib_fpr'] * 100:.1f}%)"
      in sec, "lower-FPR score named, marked as calibration data")
check("we did not test other animals, which are probably the most likely false accepts" in sec, "no animal non-pets limitation")
check("keeps 95% of clean pet photographs" not in sec
      and f"keeps 95% of validation pet photographs ({tpr * 100:.1f}% on test)" in sec,
      "operating-point sentence says validation, with the test rate")
print("R-31:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
